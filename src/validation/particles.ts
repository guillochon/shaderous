// Validation tests of the light particles (plans/hybrid-particles.md part 1, section 7).
// Registered in tests.ts after the others.
import type { Gpu } from '../gpu/device';
import { configFor, Sim, type SimConfig, type Simulation } from '../sim';
import { AmrSim } from '../amr/amr_sim';
import { all, type PointMass, type Problem } from '../problems/types';
import { OUTFLOW, PERIODIC } from '../problems/boundaries';
import type { ParticleData } from '../particles/particles';
import type { TestDef } from './tests';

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
async function tracerOrbit(gpu: Gpu, ndim: 2 | 3, n: number, amrLevels = 0) {
  const gm = 1;
  const soft = 0.05;
  const r = 1;
  const period = 2 * Math.PI * Math.sqrt((r * r + soft * soft) ** 1.5 / gm);
  const problem = emptyGas({
    masses: (): PointMass[] => [{ gm, pos: [0, 0, 0], vel: [0, 0, 0], soft, sinkRadius: 0, fixed: true }],
    particles: () => ring(64, r, gm, soft),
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

export const PARTICLE_TESTS: TestDef[] = [
  {
    id: 'tracer-orbit',
    name: 'Particles: tracers keep a circular orbit about a point mass (2D 128^2, 3D 64^3)',
    criterion:
      'A ring of 64 massless particles at r = 1 about a fixed softened mass, over one period: every one stays within 0.5% of r = 1 and within 0.02 rad of where it started, and none is lost, in 2D and in 3D',
    async run(gpu) {
      const a = await tracerOrbit(gpu, 2, 128);
      const b = await tracerOrbit(gpu, 3, 64);
      return {
        pass: a.radius < 0.005 && a.phase < 0.02 && a.live === 64 && b.radius < 0.005 && b.phase < 0.02 && b.live === 64,
        metrics: { radius_2d: a.radius, phase_2d: a.phase, live_2d: a.live, steps_2d: a.steps, radius_3d: b.radius, phase_3d: b.phase, live_3d: b.live, steps_3d: b.steps },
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
];
