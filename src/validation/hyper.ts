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
  const modes = hyperOfSetup({ dims: D, init: { kind: 'modes', amp: 1, kMin: 1, kMax: 2, count: 8, seed: 3 } }, { rho0: 1, p0: 1, cs: 1, box: 1 }).init!({});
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
 * An ideal gas (gamma = 5/3) in a periodic unit box of D dimensions: the turbulent box's velocity
 * modes (rms 1, Mach 0.8) and density wave, and a pressure bump seven times the background's,
 * 0.08 wide, whose blast sets the predictor's shock flags (HLL beside them, HLLC elsewhere).
 */
function idealBox(D: number): Problem {
  const box = turbulentBox(D);
  const at0 = box.hyper!.init!({});
  const pres = (x: readonly number[]) => 1 + 6 * Math.exp(-x.reduce((s, xi) => s + (xi - 0.1) ** 2, 0) / (2 * 0.08 ** 2));
  const at = (x: readonly number[]) => ({ ...at0(x), p: pres(x) });
  return {
    ...box,
    id: `hyper-ideal-${D}`,
    eos: 'ideal',
    eosParams: { gamma: 5 / 3 },
    init: () => (x, y, z) => {
      const w = at([x, y, z].slice(0, Math.min(D, 3)));
      return { rho: w.rho, vx: w.v[0] ?? 0, vy: w.v[1] ?? 0, vz: w.v[2] ?? 0, p: w.p, s: 0 };
    },
    hyper: { dims: D, init: () => at },
  };
}

/** What a comparison runs: stirred, an ideal gas, the solver's state at half precision. */
interface CompareOpts {
  driving?: Partial<DriveParams>;
  ideal?: boolean;
  half?: boolean;
}

/**
 * Largest differences of density and momentum (over the density), and with an ideal gas of the
 * total energy (over itself), between the uniform grid of
 * `D` dimensions and the D-dimensional solver of `dims` >= D, after `steps` steps from the
 * uniform grid's initial state, copied along the solver's axes past D with no velocity along
 * them. With `dtMax`, both take that step (the solver's own would be shorter past three
 * dimensions: its signal speed counts every axis).
 */
async function compareWithSim(gpu: Gpu, D: 1 | 2 | 3, n: number, steps: number, dims: number = D, nw = n, dtMax?: number, opts: CompareOpts = {}) {
  const { driving, ideal, half } = opts;
  const p = { ...(ideal ? idealBox(D) : turbulentBox(D)), ...(driving ? { driving } : {}) };
  // (The uniform grid's density along the adiabat is for stratified gas, which the solver has
  // no gravity to hold: it reconstructs the plain density, as the uniform grid does without it.)
  const over = { ndim: D, tEnd: Infinity, ...(dtMax ? { dtMax } : {}), ...(ideal ? { isentropicRecon: false } : {}) };
  // (The solver first: it leaves the device's driving buffer without modes, which the uniform
  // grid then fills with its own.)
  const simN = await SimN.create(gpu, configFor({ ...p, hyper: { dims, nw, ...(half ? { precision: 'f16' as const } : {}) } }, n, over));
  const sim = await Sim.create(gpu, configFor({ ...p, hyper: undefined }, n, over));
  try {
    const u0 = await readTexture(sim.device, sim.state[sim.cur][0], sim.nx, 4, sim.nz, sim.ny);
    const e0 = ideal ? await readTexture(sim.device, sim.state[sim.cur][1], sim.nx, 4, sim.nz, sim.ny) : null;
    const cells = sim.nx * sim.ny * sim.nz;
    const all = simN.grid.cells;
    // (Density, momenta along the solver's axes, those past D zero, and the total energy.)
    const fields = [...Array(dims + 1).keys()].map((f) => Float32Array.from({ length: all }, (_, i) => (f <= D ? u0[4 * (i % cells) + f] : 0)));
    if (e0) fields.push(Float32Array.from({ length: all }, (_, i) => e0[4 * (i % cells)]));
    // (At half precision both start from the state rounded to it.)
    if (half) {
      simN.loadState(fields);
      const r = await simN.readState();
      const tex = (f: (j: number) => number[]) => {
        const out = new Float32Array(4 * cells);
        for (let j = 0; j < cells; j++) out.set(f(j), 4 * j);
        return out;
      };
      gpu.device.queue.writeTexture({ texture: sim.state[sim.cur][0] }, tex((j) => [r[0][j], ...[0, 1, 2].map((k) => (k < D ? r[1 + k][j] : 0))]), { bytesPerRow: 16 * sim.nx, rowsPerImage: sim.ny }, [sim.nx, sim.ny, sim.nz]);
      if (e0) {
        const u2 = tex((j) => {
          const rho = Math.max(r[0][j], 1e-30);
          const ke = (0.5 * [0, 1, 2].reduce((s, k) => s + (k < D ? r[1 + k][j] ** 2 : 0), 0)) / rho;
          return [r[dims + 1][j], r[dims + 1][j] - ke, e0[4 * j + 2], e0[4 * j + 3]];
        });
        gpu.device.queue.writeTexture({ texture: sim.state[sim.cur][1] }, u2, { bytesPerRow: 16 * sim.nx, rowsPerImage: sim.ny }, [sim.nx, sim.ny, sim.nz]);
      }
    } else simN.loadState(fields);
    for (const s of [sim, simN]) {
      const enc = gpu.device.createCommandEncoder();
      s.encodeSteps(enc, steps);
      gpu.device.queue.submit([enc.finish()]);
      s.submitted();
    }
    const [dS, dN] = [await sim.diagnostics(), await simN.diagnostics()];
    const a = await readTexture(sim.device, sim.state[sim.cur][0], sim.nx, 4, sim.nz, sim.ny);
    const e = ideal ? await readTexture(sim.device, sim.state[sim.cur][1], sim.nx, 4, sim.nz, sim.ny) : null;
    const b = await simN.readState();
    let rho = 0;
    let mom = 0;
    let energy = 0;
    for (let i = 0; i < all; i++) {
      const j = i % cells;
      const r = a[4 * j];
      rho = Math.max(rho, Math.abs(b[0][i] - r) / r);
      for (let k = 0; k < dims; k++) mom = Math.max(mom, Math.abs(b[1 + k][i] - (k < D ? a[4 * j + 1 + k] : 0)) / r);
      if (e) energy = Math.max(energy, Math.abs(b[dims + 1][i] - e[4 * j]) / e[4 * j]);
    }
    return { rho, mom, energy, t: Math.abs(dN.t - dS.t) / dS.t, steps: dN.steps, mass: Math.abs(dN.mass / dS.mass - 1) };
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

/**
 * The 4D preset's stirred isothermal box (rms acceleration 8, solenoidal) on n^4 cells, stored at
 * f32 or f16, from t = 1 to 3: at each half unit of time the rms Mach number and, over every
 * cell, the log-density's mean and width and the volume beyond ten times the mean density and
 * below a tenth of it; and the mass at the end, over the start's.
 */
async function stirredPdf(gpu: Gpu, n: number, half: boolean) {
  const driving: DriveParams = { accel: 8, tau: 0.5, kMin: 1, kMax: 2, zeta: 1, seed: 1 };
  const p: Problem = {
    ...turbulentBox(3),
    id: `hyper-pdf-${half ? 'f16' : 'f32'}`,
    driving,
    hyper: { dims: 4, ...(half ? { precision: 'f16' as const } : {}), init: () => (x) => ({ rho: 1, v: x.map(() => 0) }) },
  };
  const sim = await SimN.create(gpu, configFor(p, n, { ndim: 3, tEnd: Infinity }));
  try {
    const m0 = (await sim.diagnostics()).mass;
    const snaps: { t: number; mach: number; mean: number; width: number; above10: number; below01: number }[] = [];
    for (const target of [1, 1.5, 2, 2.5, 3]) {
      for (;;) {
        const d = await sim.diagnostics();
        if (d.t >= target) break;
        const enc = gpu.device.createCommandEncoder();
        sim.encodeSteps(enc, 32);
        gpu.device.queue.submit([enc.finish()]);
      }
      const d = await sim.diagnostics();
      const rho = (await sim.readState())[0];
      let s1 = 0;
      let s2 = 0;
      let above = 0;
      let below = 0;
      for (const r of rho) {
        const l = Math.log(r);
        s1 += l;
        s2 += l * l;
        if (r > 10) above++;
        if (r < 0.1) below++;
      }
      const N = rho.length;
      const mean = s1 / N;
      snaps.push({ t: d.t, mach: d.machRms ?? NaN, mean, width: Math.sqrt(s2 / N - mean * mean), above10: above / N, below01: below / N });
    }
    const mass = (await sim.diagnostics()).mass / m0 - 1;
    return { snaps, mass };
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
        const r = await compareWithSim(gpu, 3, 32, 20, 3, 32, undefined, { driving: { accel: 2, tau: 0.5, kMin: 1, kMax: 2, zeta, seed: 5 } });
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
  {
    id: 'hyper-energy',
    name: 'D-dimensional solver: an ideal gas, and storage at half precision',
    criterion:
      'an ideal gas with a pressure bump that sets the shock flags: from one state the solver and the uniform grid agree over 20 steps to rounding at D = 1, 2, 3 (density, momentum and energy within 1e-5, the clock within 1e-6), stirred at D = 3, and with the state copied along w, v at D = 4, 5; stored at half precision, a 3D isothermal and an ideal box stay within 2% of the uniform grid in density, momentum and energy over 20 steps from the same rounded state (cell by cell: the update rounds stochastically), with mass conserved to 3e-5',
    async run(gpu) {
      const m: Record<string, number> = {};
      let pass = true;
      const ok = (r: { rho: number; mom: number; energy: number; t: number; steps: number }, tol: number) => r.rho < tol && r.mom < tol && r.energy < tol && r.t < 1e-6 && r.steps === 20;
      for (const [D, n] of [[1, 256], [2, 64], [3, 32]] as const) {
        const r = await compareWithSim(gpu, D, n, 20, D, n, undefined, { ideal: true });
        m[`d${D}_density`] = r.rho;
        m[`d${D}_momentum`] = r.mom;
        m[`d${D}_energy`] = r.energy;
        m[`d${D}_clock`] = r.t;
        pass &&= ok(r, 1e-5);
      }
      {
        const r = await compareWithSim(gpu, 3, 32, 20, 3, 32, undefined, { ideal: true, driving: { accel: 2, tau: 0.5, kMin: 1, kMax: 2, zeta: 0.5, seed: 5 } });
        m.d3_driven_density = r.rho;
        m.d3_driven_momentum = r.mom;
        m.d3_driven_energy = r.energy;
        pass &&= ok(r, 1e-5);
      }
      for (const D of [4, 5]) {
        const r = await compareWithSim(gpu, 3, 16, 20, D, 4, 4e-4, { ideal: true });
        m[`d${D}_embedded_density`] = r.rho;
        m[`d${D}_embedded_momentum`] = r.mom;
        m[`d${D}_embedded_energy`] = r.energy;
        pass &&= ok(r, 1e-5);
      }
      for (const ideal of [false, true]) {
        const r = await compareWithSim(gpu, 3, 32, 20, 3, 32, undefined, { ideal, half: true });
        const k = ideal ? 'ideal' : 'isothermal';
        m[`f16_${k}_density`] = r.rho;
        m[`f16_${k}_momentum`] = r.mom;
        if (ideal) m[`f16_${k}_energy`] = r.energy;
        m[`f16_${k}_mass`] = r.mass;
        pass &&= r.rho < 0.02 && r.mom < 0.02 && r.energy < 0.02 && r.mass < 3e-5 && r.steps === 20;
      }
      return { pass, metrics: m };
    },
  },
  {
    id: 'hyper-half',
    name: 'D-dimensional solver: driven 4D turbulence stored at half precision',
    criterion:
      'the 4D preset\'s stirred isothermal box on 64^4 cells, stored at f16 and at f32, averaged over five states from t = 1 to 3: the rms Mach number and the width of the log-density PDF within 5%, the volume beyond ten times and below a tenth of the mean density within 25%; the f16 run\'s mass within 1e-4 of its start (stochastic rounding: 3e-4 low, rounded to nearest)',
    async run(gpu) {
      const m: Record<string, number> = {};
      const [a, b] = [await stirredPdf(gpu, 64, false), await stirredPdf(gpu, 64, true)];
      const avg = (r: typeof a, k: 'mach' | 'mean' | 'width' | 'above10' | 'below01') => r.snaps.reduce((s, x) => s + x[k], 0) / r.snaps.length;
      for (const [name, r] of [['f32', a], ['f16', b]] as const) {
        for (const k of ['mach', 'mean', 'width', 'above10', 'below01'] as const) m[`${name}_${k}`] = avg(r, k);
        m[`${name}_mass`] = r.mass;
        r.snaps.forEach((x, i) => {
          m[`${name}_t${i}_width`] = x.width;
        });
      }
      const rel = (k: 'mach' | 'width' | 'above10' | 'below01') => Math.abs(avg(b, k) / avg(a, k) - 1);
      const pass = rel('mach') < 0.05 && rel('width') < 0.05 && rel('above10') < 0.25 && rel('below01') < 0.25 && Math.abs(b.mass) < 1e-4;
      return { pass, metrics: m };
    },
  },
];
