// Validation tests of the light particles (plans/hybrid-particles.md part 1, section 7).
// Registered in tests.ts after the others.
import type { Gpu } from '../gpu/device';
import { configFor, Sim, type SimConfig, type Simulation } from '../sim';
import { AmrSim } from '../amr/amr_sim';
import { all, type PointMass, type Problem } from '../problems/types';
import { OUTFLOW, PERIODIC } from '../problems/boundaries';
import type { ParticleData } from '../particles/particles';
import type { TestDef } from './tests';
import { problemById } from '../presets/index';
import { buildCluster } from '../setup/parts/cluster';
import { capture, restartFrom } from '../io/capture';
import { readAthdf, writeAthdf } from '../io/athdf';

// (tests.ts imports this file, so its helpers are not imported back: these are their few lines.)
async function withSim<T>(gpu: Gpu, problem: Problem, n: number, over: Partial<SimConfig>, fn: (s: Simulation) => Promise<T>) {
  const cfg = configFor(problem, n, over);
  const sim: Simulation = cfg.amrLevels > 0 ? await AmrSim.create(gpu, cfg) : await Sim.create(gpu, cfg);
  try {
    return await fn(sim);
  } finally {
    sim.destroy();
  }
}

const emptyGas = (over: Partial<Problem>): Problem => ({
  id: 'particles', label: 'Particles', blurb: '', eos: 'ideal', eosParams: { gamma: 5 / 3 },
  bcLo: all(OUTFLOW), bcHi: all(OUTFLOW), gravity: 'off', G: 1, box: 4, tEnd: 1, supports2d: true,
  init: () => () => ({ rho: 1e-6, vx: 0, vy: 0, vz: 0, p: 1e-9, s: 0 }),
  ...over,
});

/** Run to time t (exactly). */
async function runTo(sim: Simulation, t: number) {
  sim.cfg.tEnd = t;
  sim.writeParams();
  await sim.runToEnd();
}

/** A ring of `n` tracers at radius r in the plane z = 0, on circular orbits about a softened mass. */
function ring(n: number, r: number, gm: number, soft: number): ParticleData {
  const pos = new Float32Array(3 * n);
  const vel = new Float32Array(3 * n);
  const v = Math.sqrt((gm * r * r) / (r * r + soft * soft) ** 1.5);
  for (let i = 0; i < n; i++) {
    const a = (2 * Math.PI * i) / n;
    pos.set([r * Math.cos(a), r * Math.sin(a), 0], 3 * i);
    vel.set([-v * Math.sin(a), v * Math.cos(a), 0], 3 * i);
  }
  return { pos, vel, mass: 0 };
}

/**
 * A ring of tracers about one point mass, for one period: the radius each keeps and how far
 * along its orbit it is against the circular orbit's.
 */
async function tracerOrbit(gpu: Gpu, ndim: 2 | 3, n: number, amrLevels = 0, refine = false) {
  const gm = 1;
  const soft = 0.05;
  const r = 1;
  const period = 2 * Math.PI * Math.sqrt((r * r + soft * soft) ** 1.5 / gm);
  const problem = emptyGas({
    masses: (): PointMass[] => [{ gm, pos: [0, 0, 0], vel: [0, 0, 0], soft, sinkRadius: 0, fixed: true }],
    particles: () => ring(64, r, gm, soft),
    // On blocks: the mass's neighborhood at the finest level, so the ring crosses changes of level.
    refineMasses: refine,
  });
  return withSim(gpu, problem, n, { ndim, amrLevels, tEnd: 0 }, async (sim) => {
    await runTo(sim, period);
    const p = await sim.particles!.read();
    let radius = 0;
    let phase = 0;
    for (let i = 0; i < 64; i++) {
      const x = p.pos[3 * i];
      const y = p.pos[3 * i + 1];
      radius = Math.max(radius, Math.abs(Math.hypot(x, y) - r));
      const a0 = (2 * Math.PI * i) / 64;
      let da = Math.atan2(y, x) - a0;
      da = Math.atan2(Math.sin(da), Math.cos(da));
      phase = Math.max(phase, Math.abs(da));
    }
    const d = await sim.diagnostics();
    return { radius, phase, live: d.particles?.count ?? 0, steps: d.steps };
  });
}

/**
 * The exact orbit of a test particle released at rest at x0 on the x axis of an n = 1 polytrope
 * of radius R and central density rho_c (G = 1): x'' = -G M(|x|) / x^2, with
 * M(r) = 4 pi rho_c (R / pi)^3 (sin(k r) - k r cos(k r)), k = pi / R. RK4 in small steps.
 */
function polytropeOrbit(x0: number, R: number, rhoc: number, times: number[]): number[] {
  const k = Math.PI / R;
  const accel = (x: number) => {
    const r = Math.max(Math.abs(x), 1e-9);
    const m = 4 * Math.PI * rhoc * (R / Math.PI) ** 3 * (Math.sin(k * r) - k * r * Math.cos(k * r));
    return (-m / (r * r)) * Math.sign(x);
  };
  const out: number[] = [];
  let x = x0;
  let v = 0;
  let t = 0;
  const h = 1e-4;
  for (const T of times) {
    while (t < T - 1e-12) {
      const dt = Math.min(h, T - t);
      const k1x = v, k1v = accel(x);
      const k2x = v + 0.5 * dt * k1v, k2v = accel(x + 0.5 * dt * k1x);
      const k3x = v + 0.5 * dt * k2v, k3v = accel(x + 0.5 * dt * k2x);
      const k4x = v + dt * k3v, k4v = accel(x + dt * k3x);
      x += (dt / 6) * (k1x + 2 * k2x + 2 * k3x + k4x);
      v += (dt / 6) * (k1v + 2 * k2v + 2 * k3v + k4v);
      t += dt;
    }
    out.push(x);
  }
  return out;
}

/**
 * A tracer released at rest at half the radius of the n = 1 polytrope (radius 0.3, central
 * density 1), falling through its center: against the exact orbit in the star's potential, and
 * against a massless point mass released at the mirror point (which feels the gas by a direct
 * sum over the cells, each pull softened over two cells).
 */
async function tracerInStar(gpu: Gpu, n: number, amrLevels: number) {
  const star = problemById('polytrope');
  const x0 = 0.15;
  const problem: Problem = {
    ...star,
    symmetry: undefined,
    masses: (): PointMass[] => [{ gm: 1e-9, pos: [-x0, 0, 0], vel: [0, 0, 0], massless: true, sinkRadius: 0 }],
    particles: () => ({ pos: new Float32Array([x0, 0, 0]), vel: new Float32Array(3), mass: 0 }),
  };
  return withSim(gpu, problem, n, { ndim: 3, amrLevels, tEnd: 0 }, async (sim) => {
    // About half an oscillation (omega^2 = 4 pi G rho_c / 3 at the center).
    const half = Math.PI / Math.sqrt((4 * Math.PI) / 3);
    const times = Array.from({ length: 8 }, (_, i) => (half * (i + 1)) / 8);
    const exact = polytropeOrbit(x0, 0.3, 1, times);
    let worst = 0;
    let mirror = 0;
    for (let i = 0; i < times.length; i++) {
      await runTo(sim, times[i]);
      const p = await sim.particles!.read();
      const m = (await sim.diagnostics()).masses[0];
      worst = Math.max(worst, Math.abs(p.pos[0] - exact[i]), Math.hypot(p.pos[1], p.pos[2]));
      mirror = Math.max(mirror, Math.abs(p.pos[0] + m.pos[0]));
    }
    return { worst: worst / x0, mirror: mirror / x0, end: exact[exact.length - 1] / x0 };
  });
}

/** Two particles on a circular orbit about their center: separation d, masses m each (G = 1). */
function pair(m: number, d: number): ParticleData {
  const v = 0.5 * Math.sqrt((2 * m) / d);
  return { pos: new Float32Array([-d / 2, 0, 0, d / 2, 0, 0]), vel: new Float32Array([0, -v, 0, 0, v, 0]), mass: m };
}

/** Lagrangian radii (the radii holding these fractions of the mass) about the center of mass. */
function lagrangian(pos: Float32Array, flags: Uint32Array, fractions: number[]): number[] {
  const n = flags.length;
  let cx = 0, cy = 0, cz = 0, k = 0;
  for (let i = 0; i < n; i++) {
    if (flags[i] & 1) continue;
    cx += pos[3 * i]; cy += pos[3 * i + 1]; cz += pos[3 * i + 2]; k++;
  }
  cx /= k; cy /= k; cz /= k;
  const r: number[] = [];
  for (let i = 0; i < n; i++) if (!(flags[i] & 1)) r.push(Math.hypot(pos[3 * i] - cx, pos[3 * i + 1] - cy, pos[3 * i + 2] - cz));
  r.sort((a, b) => a - b);
  return fractions.map((f) => r[Math.min(r.length - 1, Math.floor(f * r.length))]);
}

/** Near-empty gas with isolated self-gravity: what the particles alone do. */
const selfGravityVoid = (over: Partial<Problem>): Problem =>
  emptyGas({ gravity: 'isolated', box: 2, init: () => () => ({ rho: 1e-7, vx: 0, vy: 0, vz: 0, p: 1e-10, s: 0 }), ...over });

/**
 * A singular isothermal sphere, rho = cs^2 / (2 pi G r^2) (Shu 1977), out to r = 0.45 in a closed
 * box (isolated self-gravity, cs = 0.1, G = 1; outside, gas at a tenth of its edge's density), sinks
 * on (their threshold the Jeans density at four finest cells). The two cells about the center hold
 * a sink with the mass the sphere has inside them, 2 cs^2 r / G, and the gas there is held to the
 * threshold: Shu's collapse starts from such a point mass and goes on from the inside out.
 */
const CS2 = 0.01;
const SIS_R = 0.45;
const sis = (dx: number): Problem => {
  const core = 2 * dx;
  const thr = (Math.PI * CS2) / (16 * dx * dx);
  return {
    ...emptyGas({}),
    id: 'sink-collapse', box: 1, gravity: 'isolated', eos: 'barotropic', eosParams: { gamma: 1, K: CS2 },
    bcLo: all(2), bcHi: all(2), rhoFloor: 1e-8,
    init: () => (x, y, z) => {
      const r = Math.hypot(x, y, z);
      const rho = r < SIS_R ? Math.min(thr, CS2 / (2 * Math.PI * r * r)) : (0.1 * CS2) / (2 * Math.PI * SIS_R * SIS_R);
      return { rho, vx: 0, vy: 0, vz: 0, p: 0, s: 0 };
    },
    particles: () => ({ pos: new Float32Array(3), vel: new Float32Array(3), mass: new Float32Array([(2 * CS2 * core) / 1]), flags: new Uint32Array([4]) }),
    sinks: {},
  };
};

export const PARTICLE_TESTS: TestDef[] = [
  {
    id: 'tracer-orbit',
    name: 'Particles: tracers keep a circular orbit about a point mass (uniform grid and blocks)',
    criterion:
      'A ring of 64 massless particles at r = 1 about a fixed softened mass, over one period: every one stays within 0.5% of r = 1 and within 0.02 rad of where it started, and none is lost, in 2D and in 3D, on the uniform grid and on blocks (3D with the mass refined twice, 2D with one level)',
    async run(gpu) {
      const a = await tracerOrbit(gpu, 2, 128);
      const b = await tracerOrbit(gpu, 3, 64);
      // On blocks: 3D, the mass's neighborhood refined twice, and 2D without refinement.
      const c = await tracerOrbit(gpu, 3, 128, 2, true);
      const e = await tracerOrbit(gpu, 2, 128, 1);
      const ok = (q: { radius: number; phase: number; live: number }) => q.radius < 0.005 && q.phase < 0.02 && q.live === 64;
      return {
        pass: ok(a) && ok(b) && ok(c) && ok(e),
        metrics: {
          radius_2d: a.radius, phase_2d: a.phase, live_2d: a.live, steps_2d: a.steps, radius_3d: b.radius, phase_3d: b.phase, live_3d: b.live, steps_3d: b.steps,
          radius_blocks_3d: c.radius, phase_blocks_3d: c.phase, live_blocks_3d: c.live, radius_blocks_2d: e.radius, phase_blocks_2d: e.phase, live_blocks_2d: e.live,
        },
      };
    },
  },
  {
    id: 'tracer-faces',
    name: 'Particles: periodic faces wrap tracers around, open faces take them out',
    criterion:
      'Tracers moving at a uniform velocity through gas at rest, without gravity, for a time in which each crosses 1.25 boxes: in a periodic box all 16 are where uniform motion wrapped into the box puts them (to 1e-4 of the box), and with open faces all 16 have left and are counted as lost',
    async run(gpu) {
      const n = 16;
      const pos = new Float32Array(3 * n);
      const vel = new Float32Array(3 * n);
      for (let i = 0; i < n; i++) {
        pos.set([-0.3 + 0.04 * i, 0.1 - 0.01 * i, 0.05], 3 * i);
        vel.set([0.5, 0.25, -0.2], 3 * i);
      }
      const data: ParticleData = { pos, vel, mass: 0 };
      const T = 1.25 * 4 / 0.5;
      const wrap = (x: number) => ((((x + 2) % 4) + 4) % 4) - 2;
      const periodic = await withSim(gpu, emptyGas({ bcLo: all(PERIODIC), bcHi: all(PERIODIC), particles: () => data }), 32, { ndim: 3, tEnd: 0 }, async (sim) => {
        await runTo(sim, T);
        const p = await sim.particles!.read();
        let err = 0;
        for (let i = 0; i < n; i++) for (let k = 0; k < 3; k++) err = Math.max(err, Math.abs(p.pos[3 * i + k] - wrap(pos[3 * i + k] + vel[3 * i + k] * T)));
        return err;
      });
      const open = await withSim(gpu, emptyGas({ particles: () => data }), 32, { ndim: 3, tEnd: 0 }, async (sim) => {
        await runTo(sim, T);
        return (await sim.diagnostics()).particles!;
      });
      return {
        pass: periodic < 4e-4 && open.count === 0 && open.lost === n,
        metrics: { periodic_error: periodic, open_live: open.count, open_lost: open.lost },
      };
    },
  },
  {
    id: 'tracer-in-star',
    name: 'Particles: a tracer falls through a polytrope on its exact orbit (64^3, and blocks)',
    criterion:
      'A tracer released at rest at half the radius of the n = 1 polytrope, over about half an oscillation through its center: within 2% of the starting distance of the exact orbit in the star’s potential throughout, on the uniform grid and on blocks with one level. (Reported, not judged: how far a massless point mass released at the mirror point strays from the mirror image; its pull from each cell is softened over two cells.)',
    async run(gpu) {
      const a = await tracerInStar(gpu, 64, 0);
      const b = await tracerInStar(gpu, 128, 1);
      return {
        pass: a.worst < 0.02 && b.worst < 0.02,
        metrics: { error_uniform: a.worst, error_blocks: b.worst, point_mass_mirror_uniform: a.mirror, point_mass_mirror_blocks: b.mirror, exact_end: a.end },
      };
    },
  },
  {
    id: 'particles-two-body',
    name: 'Particles: two particles orbit one another through the mesh (64^3)',
    criterion:
      'Two particles of mass 0.5, 16 cells apart, on the circular orbit of their pull, in near-empty gas with isolated self-gravity, over one period: their separation stays within 2% of where it started, their energy (kinetic plus half their mass times the potential) within 1%, and their total momentum below 1e-3 of either one\u2019s',
    async run(gpu) {
      const d = 0.5;
      const m = 0.5;
      const period = 2 * Math.PI * Math.sqrt(d ** 3 / (2 * m));
      const orbit = (vcycles?: number) => withSim(gpu, selfGravityVoid({ particles: () => pair(m, d) }), 64, { ndim: 3, tEnd: 0, ...(vcycles ? { vcycles } : {}) }, async (sim) => {
        // The orbit's energy, from the positions and velocities (the mesh's own energy includes each
        // particle's potential in its own cloud, which changes as it crosses cells).
        const energyOf = (p: { pos: Float32Array; vel: Float32Array }) => {
          const ke = 0.5 * m * (p.vel[0] ** 2 + p.vel[1] ** 2 + p.vel[2] ** 2 + p.vel[3] ** 2 + p.vel[4] ** 2 + p.vel[5] ** 2);
          return ke - (m * m) / Math.hypot(p.pos[3] - p.pos[0], p.pos[4] - p.pos[1], p.pos[5] - p.pos[2]);
        };
        const E0 = energyOf(await sim.particles!.read());
        let sep = 0;
        let energy = 0;
        let mom = 0;
        for (let i = 1; i <= 16; i++) {
          await runTo(sim, (period * i) / 16);
          const p = await sim.particles!.read();
          const t = (await sim.diagnostics()).particles!;
          sep = Math.max(sep, Math.abs(Math.hypot(p.pos[3] - p.pos[0], p.pos[4] - p.pos[1], p.pos[5] - p.pos[2]) / d - 1));
          energy = Math.max(energy, Math.abs(energyOf(p) / E0 - 1));
          mom = Math.max(mom, Math.hypot(...t.momentum) / (m * 0.5 * Math.sqrt((2 * m) / d)));
        }
        return { sep, energy, mom };
      });
      // (Two V-cycles a step, as runs with particles of mass take: src/sim.ts vcycles.)
      const a = await orbit();
      return { pass: a.sep < 0.02 && a.energy < 0.01 && a.mom < 1e-3, metrics: { separation: a.sep, energy: a.energy, momentum: a.mom } };
    },
  },
  {
    id: 'particles-plummer',
    name: 'Particles: a Plummer sphere of 20,000 particles stays in equilibrium (128^3)',
    criterion:
      'A Plummer sphere (mass 1, scale radius 0.1, 6.4 cells) of 20,000 particles with velocities from its own equilibrium, in near-empty gas with isolated self-gravity, for ten crossing times (t = 0.8): the radii holding 10%, 50% and 90% of the mass change by less than 10%, and the energy by less than 2%',
    async run(gpu) {
      const cluster = buildCluster({ kind: 'cluster', count: 20000, mass: 1, radius: 0.1, velocities: 'virial', seed: 7 }, { G: 1, ndim: 3 });
      return withSim(gpu, selfGravityVoid({ particles: () => cluster }), 128, { ndim: 3, tEnd: 0 }, async (sim) => {
        const p0 = await sim.particles!.read();
        const r0 = lagrangian(p0.pos, p0.flags, [0.1, 0.5, 0.9]);
        const d0 = (await sim.diagnostics()).particles!;
        await runTo(sim, 0.8);
        const p1 = await sim.particles!.read();
        const r1 = lagrangian(p1.pos, p1.flags, [0.1, 0.5, 0.9]);
        const d1 = (await sim.diagnostics()).particles!;
        const change = r0.map((r, i) => Math.abs(r1[i] / r - 1));
        const energy = Math.abs((d1.eKin + d1.eGrav) / (d0.eKin + d0.eGrav) - 1);
        return {
          pass: Math.max(...change) < 0.1 && energy < 0.02,
          metrics: { r10: change[0], r50: change[1], r90: change[2], energy, virial: (2 * d0.eKin) / Math.abs(2 * d0.eGrav), lost: d1.lost, steps: (await sim.diagnostics()).steps },
        };
      });
    },
  },
  {
    id: 'particles-heavy-light',
    name: 'Particles: a point mass and a particle of equal mass orbit one another (64^3)',
    criterion:
      'A point mass and a particle, each of mass 0.5 and 16 cells apart, on their circular orbit, in near-empty gas with isolated self-gravity, over one period: their separation stays within 2%, their total momentum below 1e-3 of either one\u2019s, and each returns to within 2% of the separation of where it started',
    async run(gpu) {
      const d = 0.5;
      const m = 0.5;
      // The pair's pull is softened by the point mass's length (0.0625, two cells): the circular orbit of that pull.
      const soft = 0.0625;
      const pull = (2 * m * d) / (d * d + soft * soft) ** 1.5;
      const v = 0.5 * Math.sqrt(pull * d);
      const period = (2 * Math.PI * d) / (2 * v);
      const problem = selfGravityVoid({
        masses: (): PointMass[] => [{ gm: m, pos: [-d / 2, 0, 0], vel: [0, -v, 0], sinkRadius: 0, soft }],
        particles: () => ({ pos: new Float32Array([d / 2, 0, 0]), vel: new Float32Array([0, v, 0]), mass: m }),
      });
      const run = (vcycles?: number) => withSim(gpu, problem, 64, { ndim: 3, tEnd: 0, ...(vcycles ? { vcycles } : {}) }, async (sim) => {
        let sep = 0;
        let mom = 0;
        let back = 0;
        for (let i = 1; i <= 16; i++) {
          await runTo(sim, (period * i) / 16);
          const p = await sim.particles!.read();
          const h = (await sim.diagnostics()).masses[0];
          sep = Math.max(sep, Math.abs(Math.hypot(p.pos[0] - h.pos[0], p.pos[1] - h.pos[1], p.pos[2] - h.pos[2]) / d - 1));
          mom = Math.max(mom, Math.hypot(...[0, 1, 2].map((a) => m * p.vel[a] + h.gm * h.vel[a])) / (m * v));
          if (i === 16) back = Math.max(Math.hypot(p.pos[0] - d / 2, p.pos[1], p.pos[2]), Math.hypot(h.pos[0] + d / 2, h.pos[1], h.pos[2])) / d;
        }
        return { sep, mom, back };
      });
      const a = await run();
      return { pass: a.sep < 0.02 && a.mom < 1e-3 && a.back < 0.02, metrics: { separation: a.sep, momentum: a.mom, return_offset: a.back } };
    },
  },
  {
    id: 'particles-momentum',
    name: 'Particles: gas and particles falling together keep their total momentum (64^3)',
    criterion:
      'A cold ball of gas and a Plummer cluster of 5,000 particles of the same mass, at rest 0.6 apart with isolated self-gravity, falling together until they meet: the total momentum of gas and particles stays below 1% of the momentum either has gained',
    async run(gpu) {
      const cluster = buildCluster({ kind: 'cluster', count: 5000, mass: 0.05, radius: 0.08, pos: [0.3, 0, 0], seed: 3 }, { G: 1, ndim: 3 });
      const problem = selfGravityVoid({
        box: 1.5,
        init: () => (x, y, z) => {
          const inside = Math.hypot(x + 0.3, y, z) < 0.1;
          return { rho: inside ? 0.05 / ((4 / 3) * Math.PI * 0.001) : 1e-6, vx: 0, vy: 0, vz: 0, p: inside ? 1e-4 : 1e-9, s: 0 };
        },
        particles: () => cluster,
      });
      return withSim(gpu, problem, 64, { ndim: 3, tEnd: 0 }, async (sim) => {
        // About the time they take to meet.
        await runTo(sim, 2.2);
        const d = await sim.diagnostics();
        const pg = d.momentum;
        const pp = d.particles!.momentum;
        const total = Math.hypot(pg[0] + pp[0], pg[1] + pp[1], pg[2] + pp[2]);
        const gained = Math.min(Math.hypot(...pg), Math.hypot(...pp));
        return { pass: total < 0.01 * gained && gained > 0, metrics: { total, gas: Math.hypot(...pg), particles: Math.hypot(...pp), ratio: total / gained, lost: d.particles!.lost } };
      });
    },
  },
  {
    id: 'particles-blocks',
    name: 'Particles: a Plummer sphere across refinement levels, and a particle pair on blocks',
    criterion:
      'The Plummer sphere of particles-plummer on blocks (128 finest, one level), its inner part (r < 0.15) refined by a faint gas ball and its outer part not, for t = 0.8: the radii holding 10%, 50% and 90% of the mass change by less than 10%; and the particle pair of particles-two-body on blocks with the pair inside the refined level: separation within 2% and momentum below 1e-3 over a period',
    async run(gpu) {
      // A faint gas ball, its density 100 times the background but its mass negligible, marks where the mesh is refined.
      const faint = (r: number) => (x: number, y: number, z: number) => ({ rho: Math.hypot(x, y, z) < r ? 1e-5 : 1e-7, vx: 0, vy: 0, vz: 0, p: 1e-10, s: 0 });
      const cluster = buildCluster({ kind: 'cluster', count: 20000, mass: 1, radius: 0.1, velocities: 'virial', seed: 7 }, { G: 1, ndim: 3 });
      // (The near-empty gas, thinner than refineRho, asks for no refinement of its own as it falls into the particles' pull.)
      const levelsOf = (sim: Simulation) => new Set((sim as AmrSim).tree.leaves().map((b) => b.level)).size;
      const plummer = await withSim(gpu, selfGravityVoid({ particles: () => cluster, init: () => faint(0.15), refineDense: 1e-6, refineRho: 2e-6 }), 128, { ndim: 3, amrLevels: 1, tEnd: 0 }, async (sim) => {
        const start = levelsOf(sim);
        const p0 = await sim.particles!.read();
        const r0 = lagrangian(p0.pos, p0.flags, [0.1, 0.5, 0.9]);
        await runTo(sim, 0.8);
        const p1 = await sim.particles!.read();
        const r1 = lagrangian(p1.pos, p1.flags, [0.1, 0.5, 0.9]);
        return { change: r0.map((r, i) => Math.abs(r1[i] / r - 1)), levels: start, levelsEnd: levelsOf(sim) };
      });
      const d = 0.5;
      const m = 0.5;
      const period = 2 * Math.PI * Math.sqrt(d ** 3 / (2 * m));
      const two = await withSim(gpu, selfGravityVoid({ particles: () => pair(m, d), init: () => faint(0.5), refineDense: 1e-6, refineRho: 2e-6 }), 128, { ndim: 3, amrLevels: 1, tEnd: 0 }, async (sim) => {
        let sep = 0;
        let mom = 0;
        for (let i = 1; i <= 8; i++) {
          await runTo(sim, (period * i) / 8);
          const p = await sim.particles!.read();
          const t = (await sim.diagnostics()).particles!;
          sep = Math.max(sep, Math.abs(Math.hypot(p.pos[3] - p.pos[0], p.pos[4] - p.pos[1], p.pos[5] - p.pos[2]) / d - 1));
          mom = Math.max(mom, Math.hypot(...t.momentum) / (m * 0.5 * Math.sqrt((2 * m) / d)));
        }
        return { sep, mom };
      });
      return {
        pass: Math.max(...plummer.change) < 0.1 && plummer.levels === 2 && two.sep < 0.02 && two.mom < 1e-3,
        metrics: { r10: plummer.change[0], r50: plummer.change[1], r90: plummer.change[2], levels: plummer.levels, levels_end: plummer.levelsEnd, pair_separation: two.sep, pair_momentum: two.mom },
      };
    },
  },
  {
    id: 'particles-self-force',
    name: 'Particles: a particle at rest beside a change of refinement level stays put',
    criterion:
      'A particle of mass 1 at rest in near-empty gas, one coarse cell outside a refined region (a faint gas ball marks it; 128 finest, one level), with isolated self-gravity, for a time in which a pull of G m / (4 dx_coarse^2) would carry it a coarse cell: it moves less than a tenth of a coarse cell',
    async run(gpu) {
      const box = 2;
      const dxc = box / 64;
      const x0 = 0.25 + 1.5 * dxc;
      const faint = (x: number, y: number, z: number) => ({ rho: Math.hypot(x, y, z) < 0.25 ? 1e-5 : 1e-7, vx: 0, vy: 0, vz: 0, p: 1e-10, s: 0 });
      // The time a pull of G m / (2 dx)^2 takes to move it one coarse cell: sqrt(2 dx / a).
      const T = Math.sqrt((2 * dxc) / (1 / (4 * dxc * dxc)));
      const problem = selfGravityVoid({ box, init: () => faint, refineDense: 1e-6, refineRho: 2e-6, particles: () => ({ pos: new Float32Array([x0, 0, 0]), vel: new Float32Array(3), mass: 1 }) });
      return withSim(gpu, problem, 128, { ndim: 3, amrLevels: 1, tEnd: 0 }, async (sim) => {
        const levels = new Set((sim as AmrSim).tree.leaves().map((b) => b.level)).size;
        await runTo(sim, T);
        const p = await sim.particles!.read();
        const moved = Math.hypot(p.pos[0] - x0, p.pos[1], p.pos[2]) / dxc;
        return { pass: moved < 0.1 && levels === 2, metrics: { moved_coarse_cells: moved, levels, time: T, accel_over_scale: Math.hypot(p.acc[0], p.acc[1], p.acc[2]) * 4 * dxc * dxc } };
      });
    },
  },
  {
    id: 'particles-restart',
    name: 'Particles: saved to an .athdf file and started again from it',
    criterion:
      'A Plummer cluster of 2,000 particles with mass (and two that have left the box) run to t = 0.1, saved to an .athdf file and started again from it, on the uniform grid and on blocks: the live particles come back with the same positions, velocities, masses and flags, bit for bit, and the dead ones are not kept; continued to t = 0.2, the two runs\u2019 particles agree to 1e-4 of the cluster\u2019s radius',
    async run(gpu) {
      const cluster = buildCluster({ kind: 'cluster', count: 2000, mass: 1, radius: 0.1, velocities: 'virial', seed: 11 }, { G: 1, ndim: 3 });
      // Two more, on their way out of the box.
      const pos = new Float32Array([...cluster.pos, 0.95, 0, 0, -0.95, 0, 0]);
      const vel = new Float32Array([...cluster.vel!, 3, 0, 0, -3, 0, 0]);
      const mass = new Float32Array([...new Float32Array(2000).fill(1 / 2000), 0, 0]);
      const problem = selfGravityVoid({ particles: () => ({ pos, vel, mass }) });
      const metrics: Record<string, number> = {};
      let pass = true;
      for (const amrLevels of [0, 1]) {
        const tag = amrLevels ? 'blocks' : 'uniform';
        const n = amrLevels ? 128 : 64;
        await withSim(gpu, problem, n, { ndim: 3, amrLevels, tEnd: 0 }, async (a) => {
          await runTo(a, 0.1);
          if (a instanceof AmrSim) a.flush();
          const snap = await readAthdf(await writeAthdf(await capture(a, { program: 'shaderous', build: 'test', query: '' })));
          const cfg = { ...configFor(problem, n, { ndim: 3, amrLevels, tEnd: 0 }), ...restartFrom(snap, problem, amrLevels > 0, n >> amrLevels) };
          const b: Simulation = amrLevels ? await AmrSim.create(gpu, cfg) : await Sim.create(gpu, cfg);
          try {
            const pa = await a.particles!.read();
            const pb = await b.particles!.read();
            const live = [...pa.flags.keys()].filter((i) => !(pa.flags[i] & 1));
            let same = live.length === pb.mass.length;
            if (same) {
              live.forEach((i, j) => {
                for (let k = 0; k < 3; k++) same &&= pa.pos[3 * i + k] === pb.pos[3 * j + k] && pa.vel[3 * i + k] === pb.vel[3 * j + k];
                same &&= pa.mass[i] === pb.mass[j] && pa.flags[i] === pb.flags[j];
              });
            }
            await runTo(a, 0.2);
            await runTo(b, 0.2);
            const qa = await a.particles!.read();
            const qb = await b.particles!.read();
            const liveA = [...qa.flags.keys()].filter((i) => !(qa.flags[i] & 1));
            const liveB = [...qb.flags.keys()].filter((i) => !(qb.flags[i] & 1));
            let later = 0;
            if (liveA.length === liveB.length) liveA.forEach((i, j) => { for (let k = 0; k < 3; k++) later = Math.max(later, Math.abs(qa.pos[3 * i + k] - qb.pos[3 * liveB[j] + k])); });
            else later = Infinity;
            later /= 0.1;
            Object.assign(metrics, { [`${tag}_live_saved`]: pb.mass.length, [`${tag}_live_before`]: live.length, [`${tag}_same`]: same ? 1 : 0, [`${tag}_later`]: later });
            pass &&= same && live.length === 2000 && later < 1e-4;
          } finally {
            b.destroy();
          }
        });
      }
      return { pass, metrics };
    },
  },
  {
    id: 'sink-collapse',
    name: 'Sinks: a singular isothermal sphere collapses onto one sink at the Shu rate (64^3, and blocks)',
    criterion:
      'A singular isothermal sphere (cs = 0.1, out to r = 0.45, in a closed box) with a sink at its center holding the mass of its inner two cells, sinks at the Jeans density of four finest cells, to t = 3: the central sink holds over 90% of the sinks\u2019 mass and stays within two finest cells of the center; its accretion rate from t = 1 to 3 is between 0.8 and 1.4 times Shu\u2019s 0.975 cs^3 / G (Shu 1977, ApJ 214, 488; measured 1.33 at 64^3 and 1.22 on blocks, falling with resolution); gas plus particles keep their mass to 1e-4 and their momentum below 3e-2 of the mass times the sound speed (measured 1.5e-2; the gas a sink takes leaves before its second half kick, as a point mass\u2019s sink takes it); on the uniform grid (64^3) and on blocks (128 finest, the inner part refined)',
    async run(gpu) {
      const metrics: Record<string, number> = {};
      let pass = true;
      const shu = 0.975 * CS2 ** 1.5;
      for (const amrLevels of [0, 1]) {
        const tag = amrLevels ? 'blocks' : 'uniform';
        const n = amrLevels ? 128 : 64;
        const dx = 1 / n;
        const problem = amrLevels ? { ...sis(dx), refineDense: CS2 / (2 * Math.PI * 0.2 ** 2) } : sis(dx);
        await withSim(gpu, problem, n, { ndim: 3, amrLevels, tEnd: 0 }, async (sim) => {
          const d0 = await sim.diagnostics();
          const m0 = d0.mass + (d0.particles?.mass ?? 0);
          const heaviest = async () => {
            const p = await sim.particles!.read();
            let best = -1;
            for (let i = 0; i < p.mass.length; i++) if (p.flags[i] & 4 && (best < 0 || p.mass[i] > p.mass[best])) best = i;
            return best < 0 ? { m: 0, r: Infinity } : { m: p.mass[best], r: Math.hypot(p.pos[3 * best], p.pos[3 * best + 1], p.pos[3 * best + 2]) };
          };
          await runTo(sim, 1);
          const h1 = await heaviest();
          await runTo(sim, 3);
          const h3 = await heaviest();
          const d = await sim.diagnostics();
          const pt = d.particles!;
          const m1 = d.mass + pt.mass;
          const rate = (h3.m - h1.m) / 2;
          const mom = Math.hypot(...[0, 1, 2].map((a) => d.momentum[a] + pt.momentum[a])) / (m0 * Math.sqrt(CS2));
          Object.assign(metrics, {
            [`${tag}_sinks`]: pt.sinks, [`${tag}_heaviest_share`]: h3.m / pt.sinkMass, [`${tag}_heaviest_r_cells`]: h3.r / dx,
            [`${tag}_rate_over_shu`]: rate / shu, [`${tag}_mass_change`]: Math.abs(m1 / m0 - 1), [`${tag}_momentum`]: mom, [`${tag}_steps`]: d.steps,
          });
          pass &&= h3.m / pt.sinkMass > 0.9 && h3.r < 2 * dx && rate / shu > 0.8 && rate / shu < 1.4 && Math.abs(m1 / m0 - 1) < 1e-4 && mom < 3e-2;
        });
      }
      return { pass, metrics };
    },
  },
  {
    id: 'sink-luminosity',
    name: 'Sinks: the accretion luminosity heats the gas by f G M dm / R (64^3)',
    criterion:
      'The singular isothermal sphere of sink-collapse as an ideal gas (gamma 5/3), its sink accreting (the threshold half the inner density, so that its cells give gas at once), one step of 1e-5 with and without an accretion luminosity (f_acc = 1, R_* = 0.25): the gas gains, in kinetic and internal energy, f G M0 dM / R_* more with it than without, to 1% (dM the mass the sink takes, M0 its mass before), and the sink takes the same mass either way (to 1e-4). (Over longer runs without radiation, heat left in a cell goes into the sink with the next gas it takes: the luminosity is meant for gas that radiates it.)',
    async run(gpu) {
      const m: Record<string, number> = {};
      const one = async (luminosity: number) => {
        const base = sis(1 / 64);
        const problem: Problem = {
          ...base, eos: 'ideal', eosParams: { gamma: 5 / 3 },
          init: () => {
            const f = base.init(64, undefined as never, 3, {});
            return (x, y, z) => {
              const w = f(x, y, z);
              return { ...w, p: w.rho * CS2 };
            };
          },
          // (Half the barotropic sphere's threshold, which its inner cells hold: they give gas from the start.)
          sinks: { density: (0.5 * Math.PI * CS2) / (16 / 64 ** 2), ...(luminosity > 0 ? { luminosity, starRadius: 0.25 } : {}) },
        };
        return withSim(gpu, problem, 64, { ndim: 3, tEnd: 0 }, async (sim) => {
          const d0 = await sim.diagnostics();
          const p0 = await sim.particles!.read();
          const sink0 = p0.mass[0];
          // One short step: the sink takes every cell's gas above the threshold at once, whatever the step.
          await runTo(sim, 1e-5);
          const d1 = await sim.diagnostics();
          const p1 = await sim.particles!.read();
          return { de: d1.eKin + d1.eInt - (d0.eKin + d0.eInt), m0: sink0, dm: p1.mass[0] - sink0, steps: d1.steps };
        });
      };
      const on = await one(1);
      const off = await one(0);
      // (One step: the sink's mass as the step started is the M of every cell's dm.)
      const expected = (1 * 1 * on.m0 * on.dm) / 0.25;
      m.heat = on.de - off.de;
      m.expected = expected;
      m.ratio = m.heat / expected;
      m.sink_mass = on.m0;
      m.taken_on = on.dm;
      m.taken_off = off.dm;
      m.steps = on.steps;
      const pass = on.dm > 0 && Math.abs(m.ratio - 1) < 0.01 && Math.abs(on.dm / off.dm - 1) < 1e-4;
      return { pass, metrics: m };
    },
  },
  {
    id: 'cloud-sfe',
    name: 'Sinks: the molecular cloud preset forms stars (blocks, 128 finest)',
    criterion:
      'The molecular-cloud preset on a smaller mesh (128 finest, one level): without turbulence (alpha = 0) its first sink appears between 0.7 and 1.4 of the uniform sphere\u2019s free-fall time; with alpha = 1, sinks appear within one free-fall time and hold between 10% and 95% of the cloud\u2019s mass by two, while gas plus sinks keep their mass to 1% (the faces let gas out, and their ghosts, at rest, can feed back a little: measured +0.12%); and the same seed run again to one free-fall time makes the same sinks (their masses, sorted, to 1e-5)',
    async run(gpu) {
      const base = problemById('molecular-cloud');
      const tff = 1.52;
      const cloudMass = 4.3;
      const metrics: Record<string, number> = {};
      // The first sink's time without turbulence: sampled every tenth of a free-fall time.
      const first = await withSim(gpu, base, 128, { ndim: 3, amrLevels: 1, tEnd: 0, params: { ...configFor(base, 128, {}).params, alpha: 0 } }, async (sim) => {
        for (let i = 1; i <= 16; i++) {
          await runTo(sim, (tff * i) / 10);
          if ((await sim.diagnostics()).particles!.sinks > 0) return (i / 10);
        }
        return Infinity;
      });
      const turbulent = async (until: number) =>
        withSim(gpu, base, 128, { ndim: 3, amrLevels: 1, tEnd: 0 }, async (sim) => {
          const d0 = await sim.diagnostics();
          const m0 = d0.mass;
          await runTo(sim, tff);
          const d1 = await sim.diagnostics();
          const p1 = await sim.particles!.read();
          const masses = [...p1.mass].filter((_, i) => p1.flags[i] & 4).sort((a, b) => a - b);
          let d2 = d1;
          if (until > tff) {
            await runTo(sim, until);
            d2 = await sim.diagnostics();
          }
          return { m0, sinks1: d1.particles!.sinks, masses, sfe: d2.particles!.sinkMass / cloudMass, total: d2.mass + d2.particles!.mass, sinks2: d2.particles!.sinks };
        });
      const a = await turbulent(2 * tff);
      const b = await turbulent(tff);
      let same = a.masses.length === b.masses.length;
      if (same) a.masses.forEach((m, i) => { same &&= Math.abs(m - b.masses[i]) <= 1e-5 * Math.max(m, 1e-12); });
      Object.assign(metrics, {
        first_sink_tff: first, sinks_at_tff: a.sinks1, sinks_at_2tff: a.sinks2, sfe_at_2tff: a.sfe,
        mass_change: a.total / a.m0 - 1, same_sinks: same ? 1 : 0, sinks_again: b.masses.length,
      });
      return {
        pass: first >= 0.7 && first <= 1.4 && a.sinks1 > 0 && a.sfe > 0.1 && a.sfe < 0.95 && Math.abs(a.total / a.m0 - 1) < 0.01 && same,
        metrics,
      };
    },
  },
];
