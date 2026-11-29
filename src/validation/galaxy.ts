// A galaxy's static potential and its gas disk (plans/hybrid-particles.md G4.4).
import { all, OUTFLOW, type Problem } from '../problems/types';
import { AmrSim } from '../amr/amr_sim';
import { configFor, Sim, type SimConfig, type Simulation } from '../sim';
import type { Gpu } from '../gpu/device';
import type { ParticleData } from '../particles/particles';
import { galaxyVc2, type GalaxySpec } from '../gravity/galaxy';
import { presetSpec } from '../presets/index';
import { compileSetup } from '../setup/compile';
import { cloneSetup } from '../setup/spec';
import type { TestDef } from './tests';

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
    name: 'Galaxy: the gas disk keeps its angular momentum and surface density (2D, 512 and 1024 cells; 3D on blocks)',
    criterion:
      'The galaxy-disk preset (8 km/s gas in the reference galaxy, 30 kpc box) for two orbits at 8 kpc, on 512 and 1024 cells (59 and 29 pc): the gas inside 12 kpc keeps its angular momentum to 1% at 1024 cells, and the surface density at 4, 8 and 12 kpc (rings 0.5 kpc wide) changes by under 5%; the drifts at 512 cells are reported, for the resolution the later stages need (gate A); and the galaxy-disk-3d preset in 3D on blocks (59 pc in the disk) keeps its angular momentum to 2% and its surface density to 10%',
    async run(gpu) {
      const m: Record<string, number> = {};
      const T = 2 * 2.35;
      const at = [4, 8, 12];
      let pass = true;
      for (const n of [512, 1024]) {
        await withSim(gpu, galaxyDisk(2), n, { ndim: 2, tEnd: 0 }, async (sim) => {
          const a = await diskRings(sim, 12, at, 0.5);
          await runTo(sim, T);
          const b = await diskRings(sim, 12, at, 0.5);
          const d = await sim.diagnostics();
          m[`n${n}_L_change`] = b.L / a.L - 1;
          at.forEach((r, k) => (m[`n${n}_sigma_change_R${r}`] = b.sigma[k] / a.sigma[k] - 1));
          m[`n${n}_steps`] = d.steps;
          if (n === 1024) pass &&= Math.abs(m.n1024_L_change) < 0.01 && at.every((r) => Math.abs(m[`n1024_sigma_change_R${r}`]) < 0.05);
        });
      }
      // 3D on blocks: the galaxy-disk-3d preset (512 finest, three levels: 59 pc in the disk).
      {
        const spec = cloneSetup(presetSpec('galaxy-disk-3d')!);
        const problem = compileSetup(spec).problem;
        await withSim(gpu, problem, 512, { ndim: 3, amrLevels: 3, tEnd: 0 }, async (sim) => {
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
];
