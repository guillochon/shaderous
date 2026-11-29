// A galaxy's static potential and its gas disk (plans/hybrid-particles.md G4.4).
import { all, OUTFLOW, PERIODIC, type Problem } from '../problems/types';
import { AmrSim } from '../amr/amr_sim';
import { configFor, Sim, type SimConfig, type Simulation } from '../sim';
import type { Gpu } from '../gpu/device';
import type { ParticleData } from '../particles/particles';
import { galaxyVc2, type GalaxySpec } from '../gravity/galaxy';
import { presetSpec } from '../presets/index';
import { compileSetup } from '../setup/compile';
import { cloneSetup } from '../setup/spec';
import type { TestDef } from './tests';
import { diskRings as ringStats, ringToomre, type RingCells } from '../gravity/rings';
import { buildCluster, seeded } from '../setup/parts/cluster';

/** The reference galaxy of the galaxy presets (kpc, 10 km/s, G = 1). */
const MW: GalaxySpec = { halo: { v0: 22, rc: 6, q: 1 }, disk: { gm: 1720, a: 3, b: 0.3 }, bulge: { gm: 430, a: 0.5 } };

async function withSim<T>(gpu: Gpu, problem: Problem, n: number, over: Partial<SimConfig>, fn: (s: Simulation) => Promise<T>) {
  const cfg = configFor(problem, n, over);
  const sim: Simulation = cfg.amrLevels > 0 ? await AmrSim.create(gpu, cfg) : await Sim.create(gpu, cfg);
  try {
    return await fn(sim);
  } finally {
    sim.destroy();
  }
}

async function runTo(sim: Simulation, t: number) {
  sim.cfg.tEnd = t;
  sim.writeParams();
  await sim.runToEnd();
}

/** Rings of `n` tracers at each radius, in the plane, on the potential's circular orbits. */
function rings(radii: number[], n: number): ParticleData {
  const pos = new Float32Array(3 * n * radii.length);
  const vel = new Float32Array(3 * n * radii.length);
  radii.forEach((r, k) => {
    const v = Math.sqrt(galaxyVc2(MW, r));
    for (let i = 0; i < n; i++) {
      const a = (2 * Math.PI * i) / n;
      const o = 3 * (k * n + i);
      pos.set([r * Math.cos(a), r * Math.sin(a), 0], o);
      vel.set([-v * Math.sin(a), v * Math.cos(a), 0], o);
    }
  });
  return { pos, vel, mass: 0 };
}

/** The galaxy-disk preset at a mesh, in 2D or 3D. */
function galaxyDisk(ndim: 2 | 3): Problem {
  const spec = cloneSetup(presetSpec('galaxy-disk')!);
  spec.domain = { ...spec.domain, ndim };
  return compileSetup(spec).problem;
}

/**
 * The gas's angular momentum about z inside radius rMax, and its surface density averaged over
 * rings of width w centered at each radius: the mass in the ring over its area (2D: the density
 * is the surface density). On the uniform grid or on blocks (their leaf cells).
 */
async function diskRings(sim: Simulation, rMax: number, at: number[], w: number) {
  let cells: { n: number; x: (q: number) => number; y: (q: number) => number; dv: (q: number) => number; u1: Float32Array };
  if (sim instanceof AmrSim) {
    const c = await sim.readLeaves();
    const three = sim.cfg.ndim === 3;
    cells = { n: c.count, x: (q) => c.x[q], y: (q) => c.y[q], dv: (q) => c.dx[q] ** (three ? 3 : 2), u1: c.u1 };
  } else {
    const s = sim as Sim;
    const { u1 } = await s.readState();
    const dx = s.dx;
    const half = (s.nx * dx) / 2;
    const dv = dx ** s.cfg.ndim;
    cells = { n: s.nx * s.ny * s.nz, x: (q) => ((q % s.nx) + 0.5) * dx - half, y: (q) => ((Math.floor(q / s.nx) % s.ny) + 0.5) * dx - half, dv: () => dv, u1 };
  }
  let L = 0;
  const mass = at.map(() => 0);
  for (let q = 0; q < cells.n; q++) {
    const x = cells.x(q);
    const y = cells.y(q);
    const R = Math.hypot(x, y);
    const u = cells.u1;
    if (R < rMax) L += (x * u[4 * q + 2] - y * u[4 * q + 1]) * cells.dv(q);
    at.forEach((r, k) => {
      if (Math.abs(R - r) < w / 2) mass[k] += u[4 * q] * cells.dv(q);
    });
  }
  return { L, sigma: mass.map((m, k) => m / (2 * Math.PI * at[k] * w)) };
}

/** A run's gas cells for the ring diagnostics (gravity/rings.ts): the leaf cells on blocks. */
async function ringCells(sim: Simulation): Promise<RingCells> {
  if (sim instanceof AmrSim) {
    const c = await sim.readLeaves();
    const three = sim.cfg.ndim === 3;
    return { count: c.count, x: (q) => c.x[q], y: (q) => c.y[q], dv: (q) => c.dx[q] ** (three ? 3 : 2), u1: c.u1 };
  }
  const s = sim as Sim;
  const { u1 } = await s.readState();
  const dx = s.dx;
  const half = (s.nx * dx) / 2;
  const dv = dx ** s.cfg.ndim;
  return { count: s.nx * s.ny * s.nz, x: (q) => ((q % s.nx) + 0.5) * dx - half, y: (q) => ((Math.floor(q / s.nx) % s.ny) + 0.5) * dx - half, dv: () => dv, u1 };
}

/**
 * The self-gravitating gas disk (galaxy-gas) on a small mesh that the default GPU memory holds:
 * 256 finest cells across its 40 kpc (156 pc), three levels, at Toomre Q `toomre` at 8 kpc.
 */
function gasDisk(toomre: number, perturb: number): Problem {
  const spec = cloneSetup(presetSpec('galaxy-gas')!);
  spec.domain = { ...spec.domain, n: 256, amr: 3 };
  const flow = spec.parts![1] as Record<string, unknown>;
  flow.toomre = toomre;
  flow.perturb = perturb;
  return compileSetup(spec).problem;
}

/** The rings' mean non-axisymmetric amplitude, sqrt(sum of |a_m|^2 for m = 1..6), between 5 and 11 kpc. */
const armPower = (r: ReturnType<typeof ringStats>) => r.reduce((s, k) => s + Math.hypot(...k.modes), 0) / r.length;

/**
 * A stellar disk of `n` particles for timing (gate C): exponential in radius (scale 3 kpc, from
 * 0.5 to 15), sech^2 in height (0.3 kpc), on the reference galaxy's circular orbits with a
 * dispersion of 2 (20 km/s); `m` each.
 */
function stellarDisk(n: number, m: number): ParticleData {
  const rnd = seeded(11);
  const pos = new Float32Array(3 * n);
  const vel = new Float32Array(3 * n);
  const gauss = () => Math.sqrt(-2 * Math.log(1 - rnd())) * Math.cos(2 * Math.PI * rnd());
  for (let i = 0; i < n; i++) {
    let R = 0;
    do R = -3 * Math.log((1 - rnd()) * (1 - rnd())); while (R < 0.5 || R > 15);
    const a = 2 * Math.PI * rnd();
    const z = 0.3 * Math.atanh(2 * rnd() - 1);
    const v = Math.sqrt(galaxyVc2(MW, R));
    pos.set([R * Math.cos(a), R * Math.sin(a), Math.max(-5, Math.min(5, z))], 3 * i);
    vel.set([-v * Math.sin(a) + 2 * gauss(), v * Math.cos(a) + 2 * gauss(), 2 * gauss()], 3 * i);
  }
  return { pos, vel, mass: m };
}

/** Milliseconds a step, over `k` steps after `warm`, the run synchronized by a readback at each end. */
async function msPerStep(sim: Simulation, warm: number, k: number) {
  const st = sim as Sim | AmrSim;
  st.step(warm);
  const d0 = await sim.diagnostics();
  const t0 = performance.now();
  st.step(k);
  const d1 = await sim.diagnostics();
  return (performance.now() - t0) / Math.max(1, d1.steps - d0.steps);
}

/**
 * The galaxy-gas disk at Q = 3 (stable gas, no seeds) on 256 finest cells, three levels (156 pc),
 * with live stars: a stellar disk of `count` particles at Toomre Q `toomre` and a bulge of a quarter
 * as many.
 */
function liveDisk(toomre: number, count: number): Problem {
  const spec = cloneSetup(presetSpec('galaxy-gas')!);
  spec.domain = { ...spec.domain, n: 256, amr: 3 };
  const flow = spec.parts![1] as Record<string, unknown>;
  flow.toomre = 3;
  flow.perturb = 0;
  (spec.parts![0] as Record<string, unknown>).live = { count, bulgeCount: count / 4, toomre, seed: 2 };
  return compileSetup(spec).problem;
}

/**
 * The stellar disk's rings (its first `nDisk` particles): at each radius (rings of width w) its
 * surface density, mean |z|, radial dispersion and mean rotation; its angular momentum inside
 * rMax; and the amplitude of its azimuthal modes m = 2 to 6 between 5 and 11, sqrt(sum |a_m|^2).
 */
function starRings(p: { pos: Float32Array; vel: Float32Array; mass: Float32Array; flags: Uint32Array }, nDisk: number, at: number[], w: number, rMax: number) {
  const m = at.map(() => 0), z = at.map(() => 0), vr2 = at.map(() => 0), vp = at.map(() => 0), k = at.map(() => 0);
  let L = 0;
  const re = [0, 0, 0, 0, 0], im = [0, 0, 0, 0, 0];
  let mAnn = 0;
  for (let i = 0; i < Math.min(nDisk, p.mass.length); i++) {
    if (p.flags[i] & 1) continue;
    const x = p.pos[3 * i], y = p.pos[3 * i + 1];
    const R = Math.hypot(x, y);
    const vx = p.vel[3 * i], vy = p.vel[3 * i + 1];
    const mi = p.mass[i];
    if (R < rMax) L += mi * (x * vy - y * vx);
    if (R > 5 && R < 11) {
      const phi = Math.atan2(y, x);
      for (let q = 0; q < 5; q++) {
        re[q] += mi * Math.cos((q + 2) * phi);
        im[q] += mi * Math.sin((q + 2) * phi);
      }
      mAnn += mi;
    }
    at.forEach((r, j) => {
      if (Math.abs(R - r) >= w / 2) return;
      m[j] += mi;
      z[j] += Math.abs(p.pos[3 * i + 2]);
      vr2[j] += ((x * vx + y * vy) / R) ** 2;
      vp[j] += (x * vy - y * vx) / R;
      k[j]++;
    });
  }
  return {
    sigma: m.map((v, j) => v / (2 * Math.PI * at[j] * w)),
    z: z.map((v, j) => v / k[j]),
    sR: vr2.map((v, j) => Math.sqrt(v / k[j])),
    vphi: vp.map((v, j) => v / k[j]),
    L,
    modes: Math.hypot(...re.map((r, q) => Math.hypot(r, im[q]) / mAnn)),
  };
}

export const GALAXY_TESTS: TestDef[] = [
  {
    id: 'galaxy-field',
    name: 'Galaxy: tracers keep the potential’s circular orbits (uniform grid and blocks)',
    criterion:
      'Rings of 32 massless tracers at R = 2, 8 and 14 kpc in the reference galaxy (halo, stellar disk and bulge), each on the circular orbit the float64 potential gives, for one orbit at 8 kpc: every tracer keeps its radius to 0.3% and its angle to 0.01 rad of uniform circular motion, in 2D on the uniform grid (256 cells) and in 3D on blocks (128 finest, one level)',
    async run(gpu) {
      const radii = [2, 8, 14];
      const T = (2 * Math.PI * 8) / Math.sqrt(galaxyVc2(MW, 8));
      const m: Record<string, number> = {};
      let pass = true;
      for (const [tag, ndim, amrLevels, n] of [['uniform_2d', 2, 0, 256], ['blocks_3d', 3, 1, 128]] as const) {
        const problem: Problem = {
          id: 'galaxy-field', label: 'Galaxy field', blurb: '', eos: 'ideal', eosParams: { gamma: 5 / 3 },
          bcLo: all(OUTFLOW), bcHi: all(OUTFLOW), gravity: 'off', G: 1, box: 30, tEnd: 1, supports2d: true,
          init: () => () => ({ rho: 1e-6, vx: 0, vy: 0, vz: 0, p: 1e-9, s: 0 }),
          galaxy: MW,
          particles: () => rings(radii, 32),
        };
        await withSim(gpu, problem, n, { ndim, amrLevels, tEnd: 0 }, async (sim) => {
          await runTo(sim, T);
          const p = await sim.particles!.read();
          let dr = 0;
          let da = 0;
          radii.forEach((r, k) => {
            const om = Math.sqrt(galaxyVc2(MW, r)) / r;
            for (let i = 0; i < 32; i++) {
              const o = 3 * (k * 32 + i);
              const x = p.pos[o];
              const y = p.pos[o + 1];
              dr = Math.max(dr, Math.abs(Math.hypot(x, y) / r - 1));
              let a = Math.atan2(y, x) - ((2 * Math.PI * i) / 32 + om * T);
              a = Math.atan2(Math.sin(a), Math.cos(a));
              da = Math.max(da, Math.abs(a));
            }
          });
          m[`${tag}_radius`] = dr;
          m[`${tag}_angle`] = da;
          pass &&= dr < 3e-3 && da < 0.01;
        });
      }
      return { pass, metrics: m };
    },
  },
  {
    id: 'galaxy-hold',
    name: 'Galaxy: the gas disk keeps its angular momentum and surface density (2D, 256 and 512 cells; 3D on blocks)',
    criterion:
      'The galaxy-disk preset (8 km/s gas in the reference galaxy, 30 kpc box) for two orbits at 8 kpc, on 256 and 512 cells (117 and 59 pc): the gas inside 12 kpc keeps its angular momentum to 1% at 512 cells, and the surface density at 4, 8 and 12 kpc (rings 0.5 kpc wide) changes by under 5%; the drifts at 256 cells are reported; and the galaxy-disk-3d preset in 3D on blocks (256 finest, three levels: 117 pc in the disk; the preset itself runs at 59 pc) keeps its angular momentum to 2% and its surface density to 10%',
    async run(gpu) {
      const m: Record<string, number> = {};
      const T = 2 * 2.35;
      const at = [4, 8, 12];
      let pass = true;
      for (const n of [256, 512]) {
        await withSim(gpu, galaxyDisk(2), n, { ndim: 2, tEnd: 0 }, async (sim) => {
          const a = await diskRings(sim, 12, at, 0.5);
          await runTo(sim, T);
          const b = await diskRings(sim, 12, at, 0.5);
          const d = await sim.diagnostics();
          m[`n${n}_L_change`] = b.L / a.L - 1;
          at.forEach((r, k) => (m[`n${n}_sigma_change_R${r}`] = b.sigma[k] / a.sigma[k] - 1));
          m[`n${n}_steps`] = d.steps;
          if (n === 512) pass &&= Math.abs(m.n512_L_change) < 0.01 && at.every((r) => Math.abs(m[`n512_sigma_change_R${r}`]) < 0.05);
        });
      }
      // 3D on blocks: the galaxy-disk-3d preset at half its resolution (256 finest, three levels: 117 pc
      // in the disk), to keep the test short.
      {
        const spec = cloneSetup(presetSpec('galaxy-disk-3d')!);
        const problem = compileSetup(spec).problem;
        await withSim(gpu, problem, 256, { ndim: 3, amrLevels: 3, tEnd: 0 }, async (sim) => {
          const a = await diskRings(sim, 12, at, 0.5);
          await runTo(sim, T);
          const b = await diskRings(sim, 12, at, 0.5);
          const d = await sim.diagnostics();
          m.blocks3d_L_change = b.L / a.L - 1;
          at.forEach((r, k) => (m[`blocks3d_sigma_change_R${r}`] = b.sigma[k] / a.sigma[k] - 1));
          m.blocks3d_steps = d.steps;
          pass &&= Math.abs(m.blocks3d_L_change) < 0.02 && at.every((r) => Math.abs(m[`blocks3d_sigma_change_R${r}`]) < 0.1);
        });
      }
      return { pass, metrics: m };
    },
  },
  {
    id: 'galaxy-shocks',
    name: 'Galaxy: a spiral potential shocks the gas into arms (2D, 512 cells)',
    criterion:
      'The galaxy-shocks preset (two arms of pitch 15 degrees, 5% of the radial pull, pattern speed 22 km/s/kpc, run in the pattern’s frame) on 512 cells to two turns of the pattern (5.7): around the ring at 6 kpc, inside corotation, the density’s m = 2 Fourier amplitude over its mean is over 0.1 (measured 0.20) and a thousand times its m = 1 and m = 3 (the two arms alike: measured 1e-5), and its largest is over 1.5 times its least (measured 2.1); in the axisymmetric preset at the same time the ring’s density varies by under 2% (nearest cells sampled: measured 0.9%); the box keeps its gas to 2% (some leaves through the faces)',
    async run(gpu) {
      const m: Record<string, number> = {};
      const ring = async (sim: Simulation, R: number) => {
        const s = sim as Sim;
        const { u1 } = await s.readState();
        const dx = s.dx;
        const half = (s.nx * dx) / 2;
        const N = 256;
        const vals: number[] = [];
        for (let k = 0; k < N; k++) {
          const a = (2 * Math.PI * k) / N;
          const i = Math.floor((R * Math.cos(a) + half) / dx);
          const j = Math.floor((R * Math.sin(a) + half) / dx);
          vals.push(u1[4 * (j * s.nx + i)]);
        }
        const mean = vals.reduce((x, y) => x + y, 0) / N;
        const mode = (n: number) => Math.hypot(...[Math.cos, Math.sin].map((f) => vals.reduce((acc, v, k) => acc + v * f((2 * Math.PI * n * k) / N), 0) / N)) * 2 / mean;
        return { max: Math.max(...vals), min: Math.min(...vals), m1: mode(1), m2: mode(2), m3: mode(3) };
      };
      const T = (2 * 2 * Math.PI) / 2.2;
      for (const id of ['galaxy-shocks', 'galaxy-disk']) {
        const problem = compileSetup(cloneSetup(presetSpec(id)!)).problem;
        await withSim(gpu, problem, 512, { ndim: 2, tEnd: 0 }, async (sim) => {
          const d0 = await sim.diagnostics();
          await runTo(sim, T);
          const r = await ring(sim, 6);
          const d = await sim.diagnostics();
          const tag = id === 'galaxy-shocks' ? 'spiral' : 'axisymmetric';
          m[`${tag}_contrast`] = r.max / r.min;
          m[`${tag}_m2`] = r.m2;
          m[`${tag}_m1`] = r.m1;
          m[`${tag}_m3`] = r.m3;
          m[`${tag}_mass_change`] = d.mass / d0.mass - 1;
          m[`${tag}_steps`] = d.steps;
        });
      }
      const pass = m.spiral_contrast > 1.5 && m.spiral_m2 > 0.1 && m.spiral_m2 > 1000 * Math.max(m.spiral_m1, m.spiral_m3) && m.axisymmetric_contrast < 1.02 && Math.abs(m.spiral_mass_change) < 0.02;
      return { pass, metrics: m };
    },
  },
  {
    id: 'galaxy-sg-hold',
    name: 'Galaxy: a stable self-gravitating gas disk holds its rotation and surface density (3D, blocks)',
    criterion:
      'The galaxy-gas preset at Toomre Q = 3 (no seed perturbations) on 256 finest cells of its 40 kpc box (156 pc, three levels), with self-gravity, for one orbit at 8 kpc: its angular momentum inside 12 kpc is kept to 2%, its surface density at 5 to 11 kpc (1 kpc rings) to 10%, and its rotation speed there to 3% (the initial balance, with the gas\u2019s pull from Freeman\u2019s thin disk, against the solved potential); its Q from the rings is near 3 at the start (2.5 to 3.5 at 8 kpc)',
    async run(gpu) {
      const m: Record<string, number> = {};
      const T = 2.35;
      let pass = false;
      await withSim(gpu, gasDisk(3, 0), 256, { ndim: 3, amrLevels: 3, tEnd: 0 }, async (sim) => {
        const a0 = await diskRings(sim, 12, [], 1);
        const r0 = ringStats(await ringCells(sim), 5, 11, 1);
        await runTo(sim, T);
        const a1 = await diskRings(sim, 12, [], 1);
        const r1 = ringStats(await ringCells(sim), 5, 11, 1);
        const d = await sim.diagnostics();
        m.L_change = a1.L / a0.L - 1;
        m.sigma_change_max = Math.max(...r1.map((r, k) => Math.abs(r.sigma / r0[k].sigma - 1)));
        m.vphi_change_max = Math.max(...r1.map((r, k) => Math.abs(r.vphi / r0[k].vphi - 1)));
        const q0 = ringToomre(r0, 0.8, 1);
        m.Q_at_8 = q0[3];
        m.steps = d.steps;
        pass = Math.abs(m.L_change) < 0.02 && m.sigma_change_max < 0.1 && m.vphi_change_max < 0.03 && m.Q_at_8 > 2.5 && m.Q_at_8 < 3.5;
      });
      return { pass, metrics: m };
    },
  },
  {
    id: 'galaxy-toomre',
    name: 'Galaxy: a self-gravitating gas disk grows arms faster below Toomre Q = 1 than at Q = 2 (3D, blocks)',
    criterion:
      'The galaxy-gas preset with 1% seed perturbations on 256 finest cells (156 pc, three levels), for one orbit at 8 kpc: at Q = 0.7 the surface density\u2019s non-axisymmetric amplitude (m = 1 to 6, rings at 5 to 11 kpc) grows at least 2.5-fold (measured 3.2), and at least 1.5 times as much as at Q = 2 (measured 1.8: the shear\u2019s swing amplifies some even there, and this mesh barely resolves the unstable wavelengths, 2 cs^2 / G Sigma, some 5 cells at Q = 0.7)',
    async run(gpu) {
      const m: Record<string, number> = {};
      const T = 2.35;
      for (const Q of [0.7, 2]) {
        await withSim(gpu, gasDisk(Q, 0.01), 256, { ndim: 3, amrLevels: 3, tEnd: 0 }, async (sim) => {
          const p0 = armPower(ringStats(await ringCells(sim), 5, 11, 1));
          await runTo(sim, T);
          const p1 = armPower(ringStats(await ringCells(sim), 5, 11, 1));
          const tag = `Q${Q}`;
          m[`${tag}_power_start`] = p0;
          m[`${tag}_power_end`] = p1;
          m[`${tag}_growth`] = p1 / p0;
          m[`${tag}_steps`] = (await sim.diagnostics()).steps;
        });
      }
      return { pass: m['Q0.7_growth'] > 2.5 && m['Q0.7_growth'] > 1.5 * m.Q2_growth, metrics: m };
    },
  },
  {
    id: 'sf-uniform',
    name: 'Stars by the Schmidt law: a uniform box makes stars at eps rho / t_ff, and their supernovae give their energy (64^3)',
    criterion:
      'A periodic box of uniform gas (rho = 1, T = 0.1, G = 1, contracting slowly so that it converges) above the threshold, efficiency 0.1 per free-fall time, star particles of a tenth of a cell\u2019s mass, for 0.01 (about 4000 stars expected): the stars\u2019 mass is eps M t / t_ff to 5% (in the interior: the flow collides at the periodic seam, and the two layers of cells on either side, not converging, make none); and with supernovae of 10 per unit mass formed, heating cells by 1 in temperature (with probability 2/3), the gas\u2019s internal and kinetic energy gains 10 times the stars\u2019 mass less the share of the energy the stars took with their gas, to 5%',
    async run(gpu) {
      const m: Record<string, number> = {};
      const n = 64;
      const cell = 1 / n ** 3;
      const box = (sn: number): Problem => ({
        id: 'sf-uniform', label: 'Star formation', blurb: '', eos: 'ideal', eosParams: { gamma: 5 / 3 },
        bcLo: all(PERIODIC), bcHi: all(PERIODIC), gravity: 'periodic', G: 1, box: 1, tEnd: 1,
        init: () => (x, y, z) => ({ rho: 1, vx: -0.01 * x, vy: -0.01 * y, vz: -0.01 * z, p: 0.1, s: 0 }),
        stars: { density: 0.5, tMax: 1, efficiency: 0.1, mass: 0.1 * cell, snEnergy: sn, snHeat: 1 },
        particleCapacity: 1 << 16,
      });
      const T = 0.01;
      const tff = Math.sqrt((3 * Math.PI) / 32);
      for (const sn of [0, 10]) {
        await withSim(gpu, box(sn), n, { ndim: 3, tEnd: 0 }, async (sim) => {
          const d0 = await sim.diagnostics();
          await runTo(sim, T);
          const d = await sim.diagnostics();
          const ms = d.particles?.sinkMass ?? 0;
          const tag = sn ? 'sn' : 'plain';
          m[`${tag}_star_mass`] = ms;
          m[`${tag}_stars`] = d.particles?.sinks ?? 0;
          m[`${tag}_steps`] = d.steps;
          if (!sn) {
            // The stars in the interior: the flow collides at the periodic seam, whose two layers of
            // cells on either side are not converging and rightly make none.
            const p = await sim.particles!.read();
            const ok = (q: number) => { const k = Math.floor((q + 0.5) * n); return k >= 2 && k < n - 2; };
            let inner = 0;
            for (let i = 0; i < p.mass.length; i++) if (p.mass[i] > 0 && ok(p.pos[3 * i]) && ok(p.pos[3 * i + 1]) && ok(p.pos[3 * i + 2])) inner += p.mass[i];
            m.inner_star_mass = inner;
          }
          if (!sn) m.expected_star_mass = (0.1 * d0.mass * ((n - 4) / n) ** 3 * T) / tff;
          else {
            const gained = d.eInt + d.eKin - (d0.eInt + d0.eKin);
            m.sn_energy_gained = gained;
            m.sn_energy_expected = 10 * ms - (ms / d0.mass) * (d0.eInt + d0.eKin);
          }
        });
      }
      m.star_mass_ratio = m.inner_star_mass / m.expected_star_mass;
      m.sn_energy_ratio = m.sn_energy_gained / m.sn_energy_expected;
      return { pass: Math.abs(m.star_mass_ratio - 1) < 0.05 && Math.abs(m.sn_energy_ratio - 1) < 0.05, metrics: m };
    },
  },
  {
    id: 'galaxy-live',
    name: 'Live stars: a stable stellar disk holds its shape, and a cool one grows spiral structure (3D, blocks, 500,000 particles)',
    criterion:
      'The galaxy-gas disk (stable gas, Q = 3) with live stars (500,000 disk particles and 125,000 in the bulge, from the static presets’ disk and bulge) on 256 finest cells of its 40 kpc box (156 pc, three levels), for one orbit at 8 kpc. At the stars’ Toomre Q = 2: the stars inside 15 kpc keep their angular momentum to 2%; at 4, 8 and 12 kpc (rings 1 kpc wide) their surface density to 10%, their mean height to 25% and their radial dispersion to 25% (the heating by the particles’ noise and the mesh); their rotation at 8 kpc is within 5% of what it was. At Q = 1.2: the amplitude of the stellar disk’s azimuthal modes m = 2 to 6 between 5 and 11 kpc (from the particles’ noise at the start) grows by more than 2, and by more than 1.5 times as much as at Q = 2 (swing amplification)',
    async run(gpu) {
      const m: Record<string, number> = {};
      const at = [4, 8, 12];
      const N = 500000;
      let hold = false;
      for (const Q of [2, 1.2]) {
        await withSim(gpu, liveDisk(Q, N), 256, { ndim: 3, amrLevels: 3, tEnd: 0 }, async (sim) => {
          const a = starRings(await sim.particles!.read(), N, at, 1, 15);
          await runTo(sim, 2.35);
          const b = starRings(await sim.particles!.read(), N, at, 1, 15);
          m[`Q${Q}_growth`] = b.modes / a.modes;
          if (Q !== 2) return;
          m.L_change = b.L / a.L - 1;
          at.forEach((r, j) => {
            m[`sigma_change_R${r}`] = b.sigma[j] / a.sigma[j] - 1;
            m[`z_change_R${r}`] = b.z[j] / a.z[j] - 1;
            m[`sR_change_R${r}`] = b.sR[j] / a.sR[j] - 1;
          });
          m.vphi_change_R8 = b.vphi[1] / a.vphi[1] - 1;
          const d = await sim.diagnostics();
          m.steps = d.steps;
          m.lost = d.particles?.lost ?? 0;
          hold = Math.abs(m.L_change) < 0.02 && Math.abs(m.vphi_change_R8) < 0.05 && at.every((r) => Math.abs(m[`sigma_change_R${r}`]) < 0.1 && Math.abs(m[`z_change_R${r}`]) < 0.25 && Math.abs(m[`sR_change_R${r}`]) < 0.25);
        });
      }
      const swing = m['Q1.2_growth'] > 2 && m['Q1.2_growth'] > 1.5 * m.Q2_growth;
      return { pass: hold && swing, metrics: m };
    },
  },
  {
    id: 'sf-delay',
    name: 'Delayed supernovae: stars release their energy at an even rate over a window after their birth (64^3)',
    criterion:
      'The sf-uniform box with supernovae of 10 per unit mass formed spread evenly from 0.002 to 0.006 after each star’s birth, in steps of about 4e-4 (CFL 0.1): by t = 0.0018 no star is old enough and the gas has gained none of their energy (it has lost only the share the stars took, to 1% of the energy due by the end); by t = 0.008 it has gained, to 5%, the sum over the stars of 10 m times the part of the window each star’s age has covered (from its birth, which its flags hold), less the share the stars took',
    async run(gpu) {
      const m: Record<string, number> = {};
      const n = 64;
      const cell = 1 / n ** 3;
      const [t1, t2] = [0.002, 0.006];
      const problem: Problem = {
        id: 'sf-delay', label: 'Delayed supernovae', blurb: '', eos: 'ideal', eosParams: { gamma: 5 / 3 },
        bcLo: all(PERIODIC), bcHi: all(PERIODIC), gravity: 'periodic', G: 1, box: 1, tEnd: 1,
        init: () => (x, y, z) => ({ rho: 1, vx: -0.01 * x, vy: -0.01 * y, vz: -0.01 * z, p: 0.1, s: 0 }),
        stars: { density: 0.5, tMax: 1e9, efficiency: 0.1, mass: 0.1 * cell, snEnergy: 10, snHeat: 1, snDelay: [t1, t2] },
        particleCapacity: 1 << 17,
      };
      // The energy the stars should have released by time t: each from its birth, read from its flags.
      const due = async (sim: Simulation, t: number) => {
        const p = await sim.particles!.read();
        const tick = t2 / 2 ** 20;
        let e = 0;
        for (let i = 0; i < p.mass.length; i++) {
          if (!(p.mass[i] > 0) || !(p.flags[i] & 32)) continue;
          const born = (p.flags[i] >>> 8) * tick;
          const age = t - born;
          e += (10 * p.mass[i] * Math.max(0, Math.min(age, t2) - t1)) / (t2 - t1);
        }
        return e;
      };
      await withSim(gpu, problem, n, { ndim: 3, tEnd: 0, cfl: 0.1 }, async (sim) => {
        const d0 = await sim.diagnostics();
        const e0 = d0.eInt + d0.eKin;
        const gained = (d: Awaited<ReturnType<Simulation['diagnostics']>>) => d.eInt + d.eKin - e0 + ((d.particles?.sinkMass ?? 0) / d0.mass) * e0;
        await runTo(sim, 0.0018);
        const da = await sim.diagnostics();
        m.early_stars = da.particles?.sinks ?? 0;
        m.early_gained = gained(da);
        await runTo(sim, 0.008);
        const db = await sim.diagnostics();
        m.stars = db.particles?.sinks ?? 0;
        m.steps = db.steps;
        m.gained = gained(db);
        m.due = await due(sim, db.t);
        m.ratio = m.gained / m.due;
        m.early_share = Math.abs(m.early_gained) / m.due;
      });
      return { pass: Math.abs(m.ratio - 1) < 0.05 && m.early_share < 0.01 && m.steps >= 10, metrics: m };
    },
  },
  {
    id: 'sn-return',
    name: 'Supernova mass return: stars in near-empty gas give back their ejecta, which caps the temperature where their energy lands (32^3)',
    criterion:
      'Eight star particles of mass 1e-6 in a periodic box of gas at 1e-4 (each cell holding 3e-9), their supernovae (10 per unit mass) spread from birth to 0.004, run to 0.004, with 10% of their mass returned and without: with it, in steps of CFL 0.02 the gas gains exactly what the stars lose (to 1e-3 of it), between 1 - exp(-0.1) and 0.1 of their mass (to 2%: each step returns 0.1 of the share of the window it covers, of the mass then), and the hottest gas stays at or below the ejecta’s own temperature, (gamma - 1) 10 / 0.1 = 66.7; without it the hottest gas is at least ten times hotter; in both the gas gains the energy released (to 5%)',
    async run(gpu) {
      const m: Record<string, number> = {};
      const n = 32;
      const mStar = 1e-6;
      const T = 0.004;
      const stars = (): ParticleData => {
        const pos = new Float32Array(24);
        let k = 0;
        for (const dx of [-0.5, 0.5]) for (const dy of [-0.5, 0.5]) for (const dz of [-0.5, 0.5]) pos.set([dx / n, dy / n, dz / n], 3 * k++);
        return { pos, vel: new Float32Array(24), mass: mStar, flags: new Uint32Array(8).fill(32) };
      };
      const box = (ret: number): Problem => ({
        id: 'sn-return', label: 'Supernova mass return', blurb: '', eos: 'ideal', eosParams: { gamma: 5 / 3 },
        bcLo: all(PERIODIC), bcHi: all(PERIODIC), gravity: 'periodic', G: 1e-6, box: 1, tEnd: 1,
        init: () => () => ({ rho: 1e-4, vx: 0, vy: 0, vz: 0, p: 1e-5, s: 0 }),
        particles: stars,
        stars: { density: 1e30, tMax: 0, efficiency: 0, mass: mStar, snEnergy: 10, snHeat: 1, snDelay: [0, T], snReturn: ret },
        particleCapacity: 1024,
      });
      for (const ret of [0.1, 0]) {
        const tag = ret ? 'return' : 'none';
        await withSim(gpu, box(ret), n, { ndim: 3, tEnd: 0, cfl: 0.02 }, async (sim) => {
          const d0 = await sim.diagnostics();
          await runTo(sim, T);
          const d = await sim.diagnostics();
          m[`${tag}_gas_gained`] = d.mass - d0.mass;
          m[`${tag}_stars_lost`] = (d0.particles?.mass ?? 0) - (d.particles?.mass ?? 0);
          m[`${tag}_Tmax`] = d.ranges[1][1];
          m[`${tag}_energy_ratio`] = (d.eInt + d.eKin - d0.eInt - d0.eKin) / (8 * mStar * 10);
          m[`${tag}_steps`] = d.steps;
        });
      }
      m.return_fraction = m.return_stars_lost / (8 * mStar);
      m.return_balance = Math.abs(m.return_gas_gained - m.return_stars_lost) / m.return_stars_lost;
      const pass =
        m.return_balance < 1e-3 && m.return_fraction > 0.98 * (1 - Math.exp(-0.1)) && m.return_fraction < 0.1 * 1.02 && m.return_steps >= 5 &&
        m.return_Tmax <= 66.7 * 1.02 && m.none_Tmax > 10 * m.return_Tmax &&
        Math.abs(m.return_energy_ratio - 1) < 0.05 && Math.abs(m.none_energy_ratio - 1) < 0.05;
      return { pass, metrics: m };
    },
  },
  {
    id: 'particles-throughput',
    name: 'Gate C: step time against particle count (256^3 uniform grid; the galaxy disk on blocks with 4 million particles)',
    criterion:
      'A benchmark (not in the GPU suite): milliseconds a step with self-gravity on a 256^3 periodic grid of uniform gas, with 0 to 4 million particles of mass spread through the box, and with 1 and 4 million packed in a Plummer sphere of radius 0.05 (the deposit’s atomics contending); and the galaxy-gas disk at 78 pc (512 finest, four levels, as the GPU memory set allows) with no particles and with a stellar disk of 4 million. Gate C passes if 4 million particles add less than the gas’s own step time on the grid, packed or spread, and on the galaxy’s blocks',
    async run(gpu) {
      const m: Record<string, number> = {};
      const box = (data?: ParticleData, n = 0): Problem => ({
        id: 'throughput', label: 'Throughput', blurb: '', eos: 'ideal', eosParams: { gamma: 5 / 3 },
        bcLo: all(PERIODIC), bcHi: all(PERIODIC), gravity: 'periodic', G: 1, box: 1, tEnd: 1,
        init: () => () => ({ rho: 1, vx: 0, vy: 0, vz: 0, p: 1, s: 0 }),
        ...(data ? { particles: () => data, particleCapacity: n } : {}),
      });
      const spread = (n: number): ParticleData => {
        const rnd = seeded(3);
        const pos = new Float32Array(3 * n);
        for (let i = 0; i < 3 * n; i++) pos[i] = rnd() - 0.5;
        return { pos, vel: new Float32Array(3 * n), mass: 0.1 / n };
      };
      for (const n of [0, 1e3, 1e4, 1e5, 1e6, 4e6]) {
        await withSim(gpu, box(n ? spread(n) : undefined, n), 256, { ndim: 3, tEnd: 1e9 }, async (sim) => {
          m[`uniform_spread_${n}`] = await msPerStep(sim, 5, 30);
        });
      }
      for (const n of [1e6, 4e6]) {
        const c = buildCluster({ kind: 'cluster', count: n, mass: 0.1, radius: 0.05, velocities: 'virial', seed: 5 }, { G: 1, ndim: 3 });
        await withSim(gpu, box(c, n), 256, { ndim: 3, tEnd: 1e9 }, async (sim) => {
          m[`uniform_packed_${n}`] = await msPerStep(sim, 5, 30);
        });
      }
      const spec = cloneSetup(presetSpec('galaxy-gas')!);
      for (const n of [0, 4e6]) {
        const problem = compileSetup(spec).problem;
        if (n) {
          const disk = stellarDisk(n, 1720 / n);
          problem.particles = () => disk;
          problem.particleCapacity = n;
        }
        await withSim(gpu, problem, 512, { ndim: 3, amrLevels: 4, tEnd: 1e9 }, async (sim) => {
          m[`galaxy_${n}`] = await msPerStep(sim, 10, 40);
        });
      }
      const base = m.uniform_spread_0;
      m.uniform_added_spread_4e6 = m.uniform_spread_4000000 - base;
      m.uniform_added_packed_4e6 = m.uniform_packed_4000000 - base;
      m.galaxy_added_4e6 = m.galaxy_4000000 - m.galaxy_0;
      const pass = m.uniform_added_spread_4e6 < base && m.uniform_added_packed_4e6 < base && m.galaxy_added_4e6 < m.galaxy_0;
      return { pass, metrics: m };
    },
  },
];
