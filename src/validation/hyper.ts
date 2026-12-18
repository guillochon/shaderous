// Validation tests for the D-dimensional solver (src/hyper/sim_n.ts, plans/four-dimensional.md
// section 8): at D = 1, 2 and 3 it takes the uniform grid's steps, so the two runs from one
// initial state agree to rounding; at D = 4 to 6 it conserves mass and momentum and stays finite.
// Registered in tests.ts.
import { readTexture, type Gpu } from '../gpu/device';
import { all, PERIODIC, type Problem } from '../problems/types';
import { configFor, Sim } from '../sim';
import { SimN } from '../hyper/sim_n';
import { hyperOfSetup } from '../hyper/init';
import type { TestDef } from './tests';
import type { DriveParams } from '../hydro/drive';
import { hyperDriveModes, packHyperDrive } from '../hyper/drive';

/**
 * Isothermal gas (cs = 1) in a periodic unit box of D dimensions: random solenoidal velocity
 * modes at an rms Mach number of 1, and a density wave of 20% along x on top.
 */
function turbulentBox(D: number): Problem {
  const modes = hyperOfSetup({ dims: D, init: { kind: 'modes', amp: 1, kMin: 1, kMax: 2, count: 8, seed: 3 } }, { rho0: 1, cs: 1, box: 1 }).init!({});
  const at = (x: readonly number[]) => {
    const m = modes(x);
    return { rho: 1 + 0.2 * Math.cos(2 * Math.PI * x[0]), v: m.v };
  };
  return {
    id: `hyper-box-${D}`, label: `${D}D box`, blurb: '', eos: 'barotropic', eosParams: { gamma: 1, K: 1 },
    bcLo: all(PERIODIC), bcHi: all(PERIODIC), gravity: 'off', G: 0, box: 1, tEnd: Infinity, supports2d: true, supports1d: true,
    init: () => (x, y, z) => {
      const w = at([x, y, z].slice(0, Math.min(D, 3)));
      return { rho: w.rho, vx: w.v[0] ?? 0, vy: w.v[1] ?? 0, vz: w.v[2] ?? 0, p: w.rho, s: 0 };
    },
    hyper: { dims: D, init: () => at },
  };
}

/**
 * Largest differences of density and momentum (over the density) between the uniform grid of
 * `D` dimensions and the D-dimensional solver of `dims` >= D, after `steps` steps from the
 * uniform grid's initial state, copied along the solver's axes past D with no velocity along
 * them. With `dtMax`, both take that step (the solver's own would be shorter past three
 * dimensions: its signal speed counts every axis).
 */
async function compareWithSim(gpu: Gpu, D: 1 | 2 | 3, n: number, steps: number, dims: number = D, nw = n, dtMax?: number, driving?: Partial<DriveParams>) {
  const p = { ...turbulentBox(D), ...(driving ? { driving } : {}) };
  const over = { ndim: D, tEnd: Infinity, ...(dtMax ? { dtMax } : {}) };
  // (The solver first: it leaves the device's driving buffer without modes, which the uniform
  // grid then fills with its own.)
  const simN = await SimN.create(gpu, configFor({ ...p, hyper: { dims, nw } }, n, over));
  const sim = await Sim.create(gpu, configFor({ ...p, hyper: undefined }, n, over));
  try {
    const u0 = await readTexture(sim.device, sim.state[sim.cur][0], sim.nx, 4, sim.nz, sim.ny);
    const cells = sim.nx * sim.ny * sim.nz;
    const all = simN.grid.cells;
    const fields = [...Array(dims + 1).keys()].map((f) => Float32Array.from({ length: all }, (_, i) => (f <= D ? u0[4 * (i % cells) + f] : 0)));
    simN.loadState(fields);
    for (const s of [sim, simN]) {
      const enc = gpu.device.createCommandEncoder();
      s.encodeSteps(enc, steps);
      gpu.device.queue.submit([enc.finish()]);
      s.submitted();
    }
    const [dS, dN] = [await sim.diagnostics(), await simN.diagnostics()];
    const a = await readTexture(sim.device, sim.state[sim.cur][0], sim.nx, 4, sim.nz, sim.ny);
    const b = await simN.readState();
    let rho = 0;
    let mom = 0;
    for (let i = 0; i < all; i++) {
      const j = i % cells;
      const r = a[4 * j];
      rho = Math.max(rho, Math.abs(b[0][i] - r) / r);
      for (let k = 0; k < dims; k++) mom = Math.max(mom, Math.abs(b[1 + k][i] - (k < D ? a[4 * j + 1 + k] : 0)) / r);
    }
    return { rho, mom, t: Math.abs(dN.t - dS.t) / dS.t, steps: dN.steps };
  } finally {
    sim.destroy();
    simN.destroy();
  }
}

/** A nonlinear sound wave along axis `axis` of a box of `dims` dimensions, n cells on every side. */
const waveAlong = (dims: number, axis: number): Problem => ({
  ...turbulentBox(Math.min(dims, 3)),
  id: `hyper-wave-${dims}-${axis}`,
  hyper: {
    dims,
    init: () => (x) => {
      const s = 2 * Math.PI * x[axis];
      return { rho: 1 + 0.3 * Math.cos(s), v: x.map((_, a) => (a === axis ? 0.6 * Math.sin(s) : 0)) };
    },
  },
});

/**
 * The same wave along each of the `dims` axes in turn, `steps` steps: the largest difference of
 * the density and of the momentum along the wave from the run along x, cell for cell.
 */
async function axesAlike(gpu: Gpu, dims: number, n: number, steps: number) {
  const runs: Float32Array[][] = [];
  const grids: number[][] = [];
  for (let a = 0; a < dims; a++) {
    const sim = await SimN.create(gpu, configFor(waveAlong(dims, a), n, { ndim: Math.min(dims, 3) as 1 | 2 | 3, tEnd: Infinity }));
    try {
      const enc = gpu.device.createCommandEncoder();
      sim.encodeSteps(enc, steps);
      gpu.device.queue.submit([enc.finish()]);
      runs.push(await sim.readState());
      grids.push(sim.grid.strides);
    } finally {
      sim.destroy();
    }
  }
  let rho = 0;
  let mom = 0;
  let other = 0;
  const [s0, strides] = [runs[0], grids[0]];
  for (let a = 1; a < dims; a++) {
    for (let i = 0; i < n; i++) {
      // Cell i along the wave, at the origin of the other axes.
      const r0 = s0[0][i];
      const ra = runs[a][0][i * strides[a]];
      rho = Math.max(rho, Math.abs(ra - r0) / r0);
      mom = Math.max(mom, Math.abs(runs[a][1 + a][i * strides[a]] - s0[1][i]) / r0);
    }
    // Every cell of the run along axis a: no momentum across the wave.
    for (let k = 0; k < dims; k++) if (k !== a) for (const m of runs[a][1 + k]) other = Math.max(other, Math.abs(m));
  }
  return { rho, mom, other };
}

/** A run of D dimensions: its mass and momentum drift and the change of its kinetic energy over `steps` steps. */
async function higher(gpu: Gpu, D: number, n: number, steps: number) {
  const p = turbulentBox(D);
  const sim = await SimN.create(gpu, configFor(p, n, { ndim: 3, tEnd: Infinity }));
  try {
    const d0 = await sim.diagnostics();
    const enc = gpu.device.createCommandEncoder();
    sim.encodeSteps(enc, steps);
    gpu.device.queue.submit([enc.finish()]);
    const d1 = await sim.diagnostics();
    // (The density wave on the velocity modes carries a momentum: its drift, over the rms momentum.)
    const p0 = [...d0.momentum, ...(d0.momentumExtra ?? [])];
    const p1 = [...d1.momentum, ...(d1.momentumExtra ?? [])];
    const mom = Math.hypot(...p1.slice(0, D).map((v, i) => v - p0[i])) / Math.sqrt(2 * d0.eKin * d0.mass);
    return { mass: Math.abs(d1.mass / d0.mass - 1), mom, kinetic: d1.eKin / d0.eKin, mach: d1.machRms ?? NaN, t: d1.t, finite: Number.isFinite(d1.eKin) && d1.steps === steps };
  } finally {
    sim.destroy();
  }
}

/**
 * Gas at rest in a box of D dimensions, stirred by modes held still (a correlation time of 1e6):
 * for a short time the velocity is a t, so the kinetic energy is <|a|^2> t^2 / 2, with <|a|^2>
 * the box mean of the modes' own amplitudes, half the sum of |ar|^2 + |ai|^2. Gives the kinetic
 * energy over that, and the largest density change.
 */
async function stirred(gpu: Gpu, D: number, n: number, steps: number, zeta: number) {
  const driving: DriveParams = { accel: 2, tau: 1e6, kMin: 1, kMax: 2, zeta, seed: 7 };
  const p: Problem = {
    ...turbulentBox(Math.min(D, 3)),
    id: `hyper-stirred-${D}`,
    driving,
    hyper: { dims: D, init: () => (x) => ({ rho: 1, v: x.map(() => 0) }) },
  };
  const sim = await SimN.create(gpu, configFor(p, n, { ndim: Math.min(D, 3) as 1 | 2 | 3, tEnd: Infinity, dtMax: 1e-3 }));
  try {
    const enc = gpu.device.createCommandEncoder();
    sim.encodeSteps(enc, steps);
    gpu.device.queue.submit([enc.finish()]);
    const d = await sim.diagnostics();
    const f = new Float32Array(packHyperDrive(driving, new Array<number>(D).fill(1)));
    const count = hyperDriveModes(D, 1, 2).length;
    let a2 = 0;
    for (let m = 0; m < count; m++) for (let i = 8; i < 24; i++) a2 += 0.5 * f[8 + 24 * m + i] ** 2;
    const state = await sim.readState();
    const drho = state[0].reduce((s, r) => Math.max(s, Math.abs(r - 1)), 0);
    return { ratio: d.eKin / (0.5 * a2 * d.t * d.t), drho, modes: count, t: d.t };
  } finally {
    sim.destroy();
  }
}

export const HYPER_TESTS: TestDef[] = [
  {
    id: 'hyper-vs-sim',
    name: 'D-dimensional solver against the uniform grid (D = 1, 2, 3)',
    criterion: 'from one turbulent initial state, 20 steps of each agree to rounding: density and momentum within 1e-5, the clock within 1e-6',
    async run(gpu) {
      const m: Record<string, number> = {};
      let pass = true;
      for (const [D, n] of [[1, 256], [2, 64], [3, 32]] as const) {
        const r = await compareWithSim(gpu, D, n, 20);
        m[`d${D}_density`] = r.rho;
        m[`d${D}_momentum`] = r.mom;
        m[`d${D}_clock`] = r.t;
        pass &&= r.rho < 1e-5 && r.mom < 1e-5 && r.t < 1e-6 && r.steps === 20;
      }
      return { pass, metrics: m };
    },
  },
  {
    id: 'hyper-higher',
    name: 'D-dimensional solver in 4, 5 and 6 dimensions',
    criterion:
      'a 3D state copied along the axes past z takes the uniform grid\'s 20 steps (density and momentum within 1e-5); a wave along each axis gives the run along x (within 1e-6, and no momentum across it); a turbulent box conserves mass to 1e-6 and momentum to 1e-5 (of the rms momentum), stays finite and loses kinetic energy over 40 steps',
    async run(gpu) {
      const m: Record<string, number> = {};
      let pass = true;
      for (const D of [4, 5, 6]) {
        // (A fixed step under either solver's own: rms Mach 1, cfl 0.3, at most six axes.)
        const e = await compareWithSim(gpu, 3, 16, 20, D, 4, 5e-4);
        m[`d${D}_embedded_density`] = e.rho;
        m[`d${D}_embedded_momentum`] = e.mom;
        m[`d${D}_embedded_clock`] = e.t;
        pass &&= e.rho < 1e-5 && e.mom < 1e-5 && e.t < 1e-6 && e.steps === 20;
      }
      for (const [D, n] of [[4, 16], [6, 8]] as const) {
        const r = await axesAlike(gpu, D, n, 20);
        m[`d${D}_axes_density`] = r.rho;
        m[`d${D}_axes_momentum`] = r.mom;
        m[`d${D}_axes_cross_momentum`] = r.other;
        pass &&= r.rho < 1e-6 && r.mom < 1e-6 && r.other === 0;
      }
      for (const [D, n] of [[4, 16], [5, 8], [6, 8]] as const) {
        const r = await higher(gpu, D, n, 40);
        m[`d${D}_mass_drift`] = r.mass;
        m[`d${D}_momentum`] = r.mom;
        m[`d${D}_kinetic_ratio`] = r.kinetic;
        m[`d${D}_mach_rms`] = r.mach;
        m[`d${D}_t`] = r.t;
        pass &&= r.finite && r.mass < 1e-6 && r.mom < 1e-5 && r.kinetic < 1;
      }
      return { pass, metrics: m };
    },
  },
  {
    id: 'hyper-driving',
    name: 'D-dimensional solver: turbulence driving',
    criterion:
      'at D = 3 a stirred turbulent box takes the uniform grid\'s 20 steps (density and momentum within 1e-5, solenoidal and the natural mix); at D = 4 and 5 gas at rest stirred by modes held still gains <|a|^2> t^2 / 2 of kinetic energy within 1% by t = 0.005, and a solenoidal stir changes the density less than a twentieth as much as a compressive one',
    async run(gpu) {
      const m: Record<string, number> = {};
      let pass = true;
      for (const zeta of [1, 0.5]) {
        const r = await compareWithSim(gpu, 3, 32, 20, 3, 32, undefined, { accel: 2, tau: 0.5, kMin: 1, kMax: 2, zeta, seed: 5 });
        m[`d3_zeta${zeta}_density`] = r.rho;
        m[`d3_zeta${zeta}_momentum`] = r.mom;
        pass &&= r.rho < 1e-5 && r.mom < 1e-5 && r.steps === 20;
      }
      for (const [D, n] of [[4, 16], [5, 8]] as const) {
        // (Short, t = 0.005: the pressure a compressive stir builds pushes back as (k c_s t)^2.)
        const sol = await stirred(gpu, D, n, 5, 1);
        const comp = await stirred(gpu, D, n, 5, 0);
        m[`d${D}_modes`] = sol.modes;
        m[`d${D}_energy_ratio`] = sol.ratio;
        m[`d${D}_energy_ratio_compressive`] = comp.ratio;
        m[`d${D}_density_change_solenoidal`] = sol.drho;
        m[`d${D}_density_change_compressive`] = comp.drho;
        pass &&= Math.abs(sol.ratio - 1) < 0.01 && Math.abs(comp.ratio - 1) < 0.01 && sol.drho < comp.drho / 20;
      }
      return { pass, metrics: m };
    },
  },
];
