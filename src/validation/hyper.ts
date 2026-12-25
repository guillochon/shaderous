// Validation tests for the D-dimensional solver (src/hyper/sim_n.ts, plans/four-dimensional.md
// section 8): at D = 1, 2 and 3 it takes the uniform grid's steps, so the two runs from one
// initial state agree to rounding; at D = 4 to 6 it conserves mass and momentum and stays finite.
// Registered in tests.ts.
import { readTexture, type Gpu } from '../gpu/device';
import { all, PERIODIC, REFLECT, type Bc3, type HyperSpec, type Problem } from '../problems/types';
import { configFor, Sim, type BrushOp } from '../sim';
import { SimN } from '../hyper/sim_n';
import { hyperOfSetup } from '../hyper/init';
import type { TestDef } from './tests';
import type { DriveParams } from '../hydro/drive';
import { hyperDriveModes, packHyperDrive } from '../hyper/drive';
import { exactRiemann } from '../reference/riemann_exact';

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
 * The gas converges on the bump along x. The modes alone have no divergence: the shock flag's test
 * for converging flow then took the sign of a rounding error, and on an Apple M4 Pro the two
 * solvers' flags differed in 158 of 32^3 cells, their densities by 3e-3 after 20 steps.
 */
function idealBox(D: number): Problem {
  const box = turbulentBox(D);
  const at0 = box.hyper!.init!({});
  const pres = (x: readonly number[]) => 1 + 6 * Math.exp(-x.reduce((s, xi) => s + (xi - 0.1) ** 2, 0) / (2 * 0.08 ** 2));
  const at = (x: readonly number[]) => {
    const w = at0(x);
    return { ...w, v: w.v.map((v, a) => (a === 0 ? v - 0.3 * Math.sin(2 * Math.PI * x[0]) : v)), p: pres(x) };
  };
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
  // (And without an energy the solver takes HLL, where the uniform grid takes HLLC unless told.)
  const over = { ndim: D, tEnd: Infinity, ...(dtMax ? { dtMax } : {}), ...(ideal ? { isentropicRecon: false } : { riemann: 'hll' as const }) };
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
async function stirredPdf(gpu: Gpu, n: number, half: boolean, accel = 8, times = [1, 1.5, 2, 2.5, 3]) {
  const driving: DriveParams = { accel, tau: 0.5, kMin: 1, kMax: 2, zeta: 1, seed: 1 };
  const p: Problem = {
    ...turbulentBox(3),
    id: `hyper-pdf-${half ? 'f16' : 'f32'}-${accel}`,
    driving,
    hyper: { dims: 4, ...(half ? { precision: 'f16' as const } : {}), init: () => (x) => ({ rho: 1, v: x.map(() => 0) }) },
  };
  const sim = await SimN.create(gpu, configFor(p, n, { ndim: 3, tEnd: Infinity }));
  try {
    const m0 = (await sim.diagnostics()).mass;
    const snaps: { t: number; mach: number; mean: number; width: number; above10: number; below01: number }[] = [];
    for (const target of times) {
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

/** Each cell's center, relative to the box's (a unit box of side n along every axis), by its index. */
function centers(D: number, n: number, cell: number): number[] {
  const x = new Array<number>(D);
  for (let a = 0; a < D; a++) {
    x[a] = ((cell % n) + 0.5) / n - 0.5;
    cell = Math.floor(cell / n);
  }
  return x;
}

/**
 * An isothermal sound wave along (1, ..., 1) in a periodic unit box of D dimensions, n cells a
 * side, run for one period (its wavelength along the diagonal is 1 / sqrt(D), its speed 1): the
 * mean of |rho - rho_0| over the cells, over the wave's amplitude.
 */
async function diagonalWave(gpu: Gpu, D: number, n: number, amp = 1e-3) {
  const T = 1 / Math.sqrt(D);
  const spec = hyperOfSetup({ dims: D, init: { kind: 'wave', amp } }, { rho0: 1, p0: 1, cs: 1, box: 1 });
  const p: Problem = { ...turbulentBox(Math.min(D, 3)), id: `hyper-diag-wave-${D}`, tEnd: T, hyper: spec };
  const at = spec.init!({});
  const sim = await SimN.create(gpu, configFor(p, n, { ndim: Math.min(D, 3) as 1 | 2 | 3, tEnd: T }));
  try {
    const steps = await sim.runToEnd();
    const rho = (await sim.readState())[0];
    let err = 0;
    for (let c = 0; c < rho.length; c++) err += Math.abs(rho[c] - at(centers(D, n, c)).rho);
    return { err: err / rho.length / amp, steps };
  } finally {
    sim.destroy();
  }
}

/**
 * Sod's shock tubes along (1, ..., 1) in a periodic unit box of D dimensions (hyper/init.ts
 * 'tube', gamma = 1.4), n cells a side, at time t: the L1 errors of density, pressure and the
 * velocity along the diagonal against the exact solution (sum |run - exact| over sum |exact|).
 * Each cell is measured from the nearer tube, along the diagonal.
 */
async function diagonalTube(gpu: Gpu, D: number, n: number, t: number) {
  const gamma = 1.4;
  const spec = hyperOfSetup({ dims: D, init: { kind: 'tube' } }, { rho0: 1, p0: 1, cs: 1, box: 1 });
  const p: Problem = { ...idealBox(Math.min(D, 3)), id: `hyper-diag-tube-${D}`, eosParams: { gamma }, tEnd: t, hyper: spec };
  const exact = exactRiemann({ rho: 1, u: 0, p: 1 }, { rho: 0.125, u: 0, p: 0.1 }, gamma);
  const sim = await SimN.create(gpu, configFor(p, n, { ndim: Math.min(D, 3) as 1 | 2 | 3, tEnd: t }));
  try {
    const steps = await sim.runToEnd();
    const st = await sim.readState();
    const rq = Math.sqrt(D);
    const sums = { rho: [0, 0], p: [0, 0], u: [0, 0] };
    for (let c = 0; c < st[0].length; c++) {
      const s = centers(D, n, c).reduce((a, b) => a + b, 0);
      const u = s - Math.floor(s);
      // The tube at s = 1/2 has Sod's left state below it; the one at s = 0 (or 1) above it.
      const near = u >= 0.25 && u < 0.75;
      const dist = (near ? u - 0.5 : u < 0.25 ? -u : 1 - u) / rq;
      const e = exact(dist / t);
      const ue = near ? e.u : -e.u;
      const rho = st[0][c];
      let m2 = 0;
      let mn = 0;
      for (let a = 0; a < D; a++) {
        m2 += st[1 + a][c] ** 2;
        mn += st[1 + a][c];
      }
      const pr = (gamma - 1) * (st[1 + D][c] - (0.5 * m2) / rho);
      const un = mn / rq / rho;
      sums.rho[0] += Math.abs(rho - e.rho);
      sums.rho[1] += e.rho;
      sums.p[0] += Math.abs(pr - e.p);
      sums.p[1] += e.p;
      sums.u[0] += Math.abs(un - ue);
      sums.u[1] += Math.abs(ue);
    }
    return { rho: sums.rho[0] / sums.rho[1], p: sums.p[0] / sums.p[1], u: sums.u[0] / sums.u[1], steps };
  } finally {
    sim.destroy();
  }
}

/**
 * An ideal gas (gamma = 5/3) in a box of D dimensions on the solver, its faces along x, y, z
 * `lo` and `hi`, its spec `h` (faces past z, obstacles, the initial state), a uniform field `g`.
 */
function boundedBox(D: number, h: HyperSpec, lo: Bc3 = all(PERIODIC), hi: Bc3 = lo, g?: [number, number, number]): Problem {
  return {
    id: `hyper-bounded-${D}`, label: `${D}D box with faces`, blurb: '', eos: 'ideal', eosParams: { gamma: 5 / 3 },
    bcLo: lo, bcHi: hi, gravity: 'off', G: 0, box: 1, tEnd: Infinity, supports2d: true, supports1d: true,
    ...(g ? { gext: () => g } : {}),
    init: () => () => ({ rho: 1, vx: 0, vy: 0, vz: 0, p: 1, s: 0 }),
    hyper: h,
  };
}

/** Run a box on the solver to time t: its state cell by cell, its first and last diagnostics, its steps. */
async function runBox(gpu: Gpu, p: Problem, n: number, t: number) {
  const D = p.hyper!.dims;
  const sim = await SimN.create(gpu, configFor(p, n, { ndim: Math.min(D, 3) as 1 | 2 | 3, tEnd: t }));
  try {
    const d0 = await sim.diagnostics();
    const steps = await sim.runToEnd();
    const d1 = await sim.diagnostics();
    return { state: await sim.readState(), d0, d1, steps };
  } finally {
    sim.destroy();
  }
}

/**
 * A state with planes of mirror symmetry at w = 0 and w = 1/2 (the box's face along w, periodic):
 * a pressure bump in two Gaussians at w = +-0.15, a shear along x varying across y and even in w,
 * and a velocity along w odd in w, for a box of D >= 4 dimensions.
 */
function mirrorState(x: readonly number[]) {
  const w = x[3];
  const r2 = (x[0] - 0.1) ** 2 + x[1] ** 2 + x[2] ** 2;
  const gw = Math.exp(-((w - 0.15) ** 2) / 0.005) + Math.exp(-((w + 0.15) ** 2) / 0.005);
  const v = new Array<number>(x.length).fill(0);
  v[0] = 0.2 * Math.sin(2 * Math.PI * x[1]) * Math.cos(2 * Math.PI * w);
  v[3] = 0.3 * Math.sin(2 * Math.PI * w);
  return { rho: 1 + 0.2 * Math.cos(2 * Math.PI * x[2]), v, p: 1 + 3 * gw * Math.exp(-r2 / 0.02) };
}

/** Largest difference over the cells between two states of D + 2 fields (the walled one's cells `wn` along w, its w offset `k0` cells into the other's). */
function stateDiff(a: Float32Array[], b: Float32Array[], n: number, wn: number, bn: number, k0: number): number {
  const slab = n * n * n;
  let most = 0;
  for (let f = 0; f < a.length; f++) {
    for (let k = 0; k < wn; k++) {
      for (let i = 0; i < slab; i++) most = Math.max(most, Math.abs(a[f][k * slab + i] - b[f][(k + k0) * slab + i]));
    }
  }
  void bn;
  return most;
}

export const HYPER_TESTS: TestDef[] = [
  {
    id: 'hyper-vs-sim',
    name: 'D-dimensional solver against the uniform grid (D = 1, 2, 3)',
    criterion: 'from one turbulent initial state, 20 steps of each agree to rounding (both with HLL, the solver\'s flux for a gas without an energy): density and momentum within 1e-5, the clock within 1e-6',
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
      'an ideal gas that converges on a pressure bump, which sets the shock flags: from one state the solver and the uniform grid agree over 20 steps to rounding at D = 1, 2, 3 (density, momentum and energy within 1e-5, the clock within 1e-6), stirred at D = 3, and with the state copied along w, v at D = 4, 5; stored at half precision, a 3D isothermal and an ideal box stay within 2% of the uniform grid in density, momentum and energy over 20 steps from the same rounded state (cell by cell: the update rounds stochastically), with mass conserved to 3e-5',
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
  {
    id: 'hyper-convergence',
    name: 'D-dimensional solver: a sound wave along the diagonal converges at second order',
    criterion:
      'an isothermal sound wave of relative amplitude 1e-3 along (1, ..., 1), run for one period: the mean density error, over the amplitude, falls at an order above 1.85 between the two finest grids, at D = 4 (16, 32, 64 cells a side: measured 1.97 and 1.98), 5 (8, 16, 32: 1.76 and 1.98) and 6 (8, 12, 16: 1.69 and 1.91)',
    async run(gpu) {
      const m: Record<string, number> = {};
      let pass = true;
      for (const [D, ns] of [[4, [16, 32, 64]], [5, [8, 16, 32]], [6, [8, 12, 16]]] as const) {
        const errs: number[] = [];
        for (const n of ns) {
          const r = await diagonalWave(gpu, D, n);
          m[`d${D}_n${n}_err`] = r.err;
          m[`d${D}_n${n}_steps`] = r.steps;
          errs.push(r.err);
        }
        for (let i = 1; i < ns.length; i++) {
          const order = Math.log(errs[i - 1] / errs[i]) / Math.log(ns[i] / ns[i - 1]);
          m[`d${D}_order_${ns[i - 1]}_${ns[i]}`] = order;
        }
        pass &&= m[`d${D}_order_${ns[ns.length - 2]}_${ns[ns.length - 1]}`] > 1.85;
      }
      return { pass, metrics: m };
    },
  },
  {
    id: 'hyper-shock-tube',
    name: 'D-dimensional solver: Sod\'s shock tube along the diagonal against the exact solution',
    criterion:
      'Sod\'s tubes along (1, ..., 1), gamma = 1.4, at t = 0.05, against the exact solution (L1 of density, pressure and the velocity along the diagonal): under 0.05 in density and pressure at D = 4, 64 cells a side (measured 0.035 and 0.032), and under 0.08 at D = 5, 32 a side (0.066 and 0.069); and each of the three within twice the error of the same tubes along x at the same spacing along the tube (measured 1.3 times at D = 4, up to 1.6 at D = 5)',
    async run(gpu) {
      const m: Record<string, number> = {};
      let pass = true;
      for (const [D, n] of [[4, 64], [5, 32]] as const) {
        const t = 0.05;
        const r = await diagonalTube(gpu, D, n, t);
        // The same tubes along x, at the same spacing along the tube and the same time scaled.
        const r1 = await diagonalTube(gpu, 1, n, t * Math.sqrt(D));
        for (const [k, v] of Object.entries(r)) m[`d${D}_${k}`] = v;
        for (const [k, v] of Object.entries(r1)) m[`d${D}_line_${k}`] = v;
        const most = D === 4 ? 0.05 : 0.08;
        pass &&= r.rho < most && r.p < most && r.rho < 2 * r1.rho && r.p < 2 * r1.p && r.u < 2 * r1.u;
      }
      return { pass, metrics: m };
    },
  },
  {
    id: 'hyper-walls',
    name: 'D-dimensional solver: walls, obstacles and a uniform field',
    criterion:
      'in 4D, 16 cells a side: (1) reflecting faces along w, 8 cells across, agree with the periodic box twice as long whose state is mirror symmetric about them, to 1e-6 at t = 0.05 (measured 1.2e-7, a rounding); (2) an obstacle filling half of a periodic box along w gives the walled box\'s run, to 1e-6 (measured: the same bits); (3) a closed 4D and 5D box (reflecting and no-slip faces) with a ball in it and a blast keeps its mass and energy to 1e-6 (measured 2e-8 and 4e-8); (4) heavy gas at rest on light gas between walls in a downward field of 0.5 (24^4) stays near rest to t = 1, the largest Mach number under 0.002 (measured 6.6e-4, at the interface) and its total energy with the potential kept to 1e-6 (2e-7), and an isothermal atmosphere under 2e-4 (4.6e-5); (5) uniform gas in a periodic box falls freely, its velocity -g t to 1e-5',
    async run(gpu) {
      const m: Record<string, number> = {};
      let pass = true;
      const n = 16;
      const t = 0.05;
      // (1) Mirror: the walled box's cells are the periodic one's from w = 0 to 1/2.
      const dx = 1 / n;
      const periodic = await runBox(gpu, boundedBox(4, { dims: 4, nw: 16, init: () => mirrorState }), n, t);
      const walled = await runBox(gpu, boundedBox(4, { dims: 4, nw: 8, bc: { lo: [REFLECT], hi: [REFLECT] }, init: () => (x) => mirrorState([x[0], x[1], x[2], x[3] + 4 * dx]) }), n, t);
      m.mirror_diff = stateDiff(walled.state, periodic.state, n, 8, 16, 8);
      m.mirror_steps = walled.steps;
      pass &&= m.mirror_diff < 1e-6 && walled.steps === periodic.steps;
      // (2) An obstacle filling w > 0 of a periodic box is a pair of walls for the gas below it.
      const at = (x: readonly number[]) => mirrorState([x[0], x[1], x[2], x[3] + 0.1]);
      const slab = await runBox(gpu, boundedBox(4, { dims: 4, nw: 16, obstacles: [{ shape: 'box', min: [null, null, null, 0] }], init: () => at }), n, t);
      const walls = await runBox(gpu, boundedBox(4, { dims: 4, nw: 8, bc: { lo: [REFLECT], hi: [REFLECT] }, init: () => (x) => at([x[0], x[1], x[2], x[3] - 4 * dx]) }), n, t);
      m.slab_diff = stateDiff(walls.state, slab.state, n, 8, 16, 0);
      m.slab_mass = Math.abs(slab.d1.mass / walls.d1.mass - 1);
      pass &&= m.slab_diff < 1e-6 && m.slab_mass < 1e-6;
      // (3) Closed boxes with a ball and a blast.
      for (const [D, nn, kind] of [[4, 16, REFLECT], [5, 12, 4]] as const) {
        const blast = (x: readonly number[]) => ({ rho: 1, v: new Array(D).fill(0), p: 0.1 + 20 * Math.exp(-((x[0] + 0.2) ** 2 + x.slice(1).reduce((s, xi) => s + xi * xi, 0)) / 0.01) });
        const p = boundedBox(D, { dims: D, bc: { lo: new Array(D - 3).fill(kind), hi: new Array(D - 3).fill(kind) }, obstacles: [{ shape: 'ball', center: [0.15], radius: 0.15 }], init: () => blast }, all(kind), all(kind));
        const r = await runBox(gpu, p, nn, 0.08);
        m[`closed${D}_mass`] = Math.abs(r.d1.mass / r.d0.mass - 1);
        m[`closed${D}_energy`] = Math.abs(r.d1.eTot / r.d0.eTot - 1);
        m[`closed${D}_steps`] = r.steps;
        pass &&= m[`closed${D}_mass`] < 1e-6 && m[`closed${D}_energy`] < 1e-6;
      }
      // (4) Heavy gas at rest on light gas, between walls along z, in a field of 0.5 down.
      const g: [number, number, number] = [0, 0, -0.5];
      const layers = hyperOfSetup({ dims: 4, init: { kind: 'layers', amp: 0 } }, { rho0: 1, p0: 2.5, cs: 1, box: 1, g });
      const lp = { ...boundedBox(4, { ...layers }, [PERIODIC, PERIODIC, REFLECT], [PERIODIC, PERIODIC, REFLECT], g), eosParams: { gamma: 1.4 } };
      const rest = await runBox(gpu, lp, 24, 1);
      m.rest_mach = rest.d1.maxMach;
      m.rest_energy = Math.abs(rest.d1.eTot / rest.d0.eTot - 1);
      m.rest_mass = Math.abs(rest.d1.mass / rest.d0.mass - 1);
      m.rest_steps = rest.steps;
      pass &&= m.rest_mach < 0.002 && m.rest_energy < 1e-6 && m.rest_mass < 1e-6;
      // (4b) An isothermal atmosphere (cs = 1) at rest between the same walls: rho = exp(-0.5 z).
      const iso = { ...boundedBox(4, { dims: 4, init: () => (x) => ({ rho: Math.exp(-0.5 * x[2]), v: [0, 0, 0, 0] }) }, [PERIODIC, PERIODIC, REFLECT], [PERIODIC, PERIODIC, REFLECT], g), eos: 'barotropic' as const, eosParams: { gamma: 1, K: 1 } };
      const isoRun = await runBox(gpu, iso, 24, 1);
      m.iso_mach = isoRun.d1.maxMach;
      m.iso_mass = Math.abs(isoRun.d1.mass / isoRun.d0.mass - 1);
      pass &&= m.iso_mach < 2e-4 && m.iso_mass < 1e-6;
      // (5) Free fall: uniform gas in a periodic box, the field along w's neighbor z.
      const fall = await runBox(gpu, boundedBox(4, { dims: 4, init: () => () => ({ rho: 1, v: [0, 0, 0, 0], p: 1 }) }, all(PERIODIC), all(PERIODIC), g), n, 0.5);
      const vz = fall.state[3].reduce((s, x) => s + x, 0) / fall.state[3].length;
      m.fall_vz = vz;
      pass &&= Math.abs(vz / -0.25 - 1) < 1e-5;
      return { pass, metrics: m };
    },
  },
  {
    id: 'hyper-tools',
    name: 'D-dimensional solver: the page\'s tools in four dimensions',
    criterion:
      'in 4D, 16 cells a side, uniform gas: (1) the mass tool, a hard-edged ball of radius 1/4 about the cut\'s center, adds 0.5 times the volume of the cells whose centers it holds, to 1e-5; (2) the velocity tool gives those cells the velocity set and their momentum, to 1e-5; (3) a drawn disc through z and every w makes its cells solid, at rest, and a flow along x past it keeps its mass to 1e-6 for 20 steps, the solid cells unchanged; (4) a tracer let go with the gas in a uniform flow moves by the velocity times the time along x and w, to 1e-4 of a cell',
    async run(gpu) {
      const m: Record<string, number> = {};
      let pass = true;
      const n = 16;
      const D = 4;
      const flow = (v: number[]) => boundedBox(D, { dims: D, init: () => () => ({ rho: 1, v, p: 1 }) });
      const make = async (v: number[]) => SimN.create(gpu, configFor(flow(v), n, { ndim: 3, tEnd: Infinity }));
      const dx = 1 / n;
      const vol = dx ** D;
      // The cells whose centers lie within r cells of (8, 8, 8, 8.5) (the cut's center: x, y, z the drawn box's, w the cut's cell).
      const inBall = (r: number) => {
        const out: number[] = [];
        for (let id = 0; id < n ** D; id++) {
          let r2 = 0;
          let k = id;
          for (let a = 0; a < D; a++) {
            const c = (k % n) + 0.5 - (a === 3 ? 8.5 : 8);
            k = Math.floor(k / n);
            r2 += c * c;
          }
          if (r2 < r * r * 0.999 * 0.999) out.push(id);
        }
        return out;
      };
      const ball = inBall(4);
      const op = (o: Partial<BrushOp>): BrushOp => ({ kind: 'mass', pos: [0.5, 0.5, 0.5], radius: 0.25, softness: 0, amount: 0, vel: [0, 0, 0], ...o });
      // (1), (2): mass and velocity.
      {
        const sim = await make([0, 0, 0, 0]);
        try {
          const d0 = await sim.diagnostics();
          sim.encodeBrush(gpu.device.createCommandEncoder(), op({ kind: 'mass', amount: 0.5 }));
          const d1 = await sim.diagnostics();
          m.mass_added = (d1.mass - d0.mass) / (0.5 * ball.length * vol);
          sim.encodeBrush(gpu.device.createCommandEncoder(), op({ kind: 'velocity', vel: [0.3, 0, 0] }));
          const st = await sim.readState();
          let px = 0;
          let worst = 0;
          for (const id of ball) {
            px += st[1][id];
            worst = Math.max(worst, Math.abs(st[1][id] / st[0][id] - 0.3));
          }
          m.vel_worst = worst;
          m.mom_x = (await sim.diagnostics()).momentum[0] / (px * vol);
          m.ball_cells = ball.length;
          pass &&= Math.abs(m.mass_added - 1) < 1e-5 && worst < 1e-5 && Math.abs(m.mom_x - 1) < 1e-5;
        } finally {
          sim.destroy();
        }
      }
      // (3): a drawn disc (x, y within 0.2 of the center), through z and every w, in a flow along x.
      {
        const sim = await make([0.5, 0, 0, 0]);
        try {
          const ident = [1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1];
          sim.encodeBrush(gpu.device.createCommandEncoder(), op({ kind: 'obstacle', amount: 1, outline: { matrix: ident, ellipse: [0.5, 0.5, 0.2, 0.2] } }));
          await sim.stepsResume();
          const st0 = await sim.readState();
          const d0 = await sim.diagnostics();
          const solid = (id: number) => {
            const x = ((id % n) + 0.5) / n - 0.5;
            const y = ((Math.floor(id / n) % n) + 0.5) / n - 0.5;
            return x * x + y * y <= 0.04;
          };
          let held = 0;
          let solids = 0;
          for (let id = 0; id < n ** D; id++) if (solid(id)) {
            solids++;
            held = Math.max(held, Math.abs(st0[1][id]));
          }
          m.solid_cells = solids;
          m.solid_momentum = held;
          const enc = gpu.device.createCommandEncoder();
          sim.encodeSteps(enc, 20);
          gpu.device.queue.submit([enc.finish()]);
          const d1 = await sim.diagnostics();
          const st1 = await sim.readState();
          let moved = 0;
          for (let id = 0; id < n ** D; id++) if (solid(id)) moved = Math.max(moved, Math.abs(st1[0][id] - st0[0][id]));
          m.solid_changed = moved;
          // (Gas mass: the diagnostics skip the solid cells.)
          m.mass_drift = Math.abs(d1.mass / d0.mass - 1);
          m.gas_mass = d0.mass / ((n ** D - solids) * vol);
          pass &&= solids > 0 && held === 0 && moved === 0 && m.mass_drift < 1e-6 && Math.abs(m.gas_mass - 1) < 1e-6;
        } finally {
          sim.destroy();
        }
      }
      // (4): a tracer in a uniform flow.
      {
        const v = [0.2, 0, 0, 0.3];
        const sim = await make(v);
        try {
          const slot = await sim.tools.addTool([0, 0, 0]);
          const start = await sim.tools.readSlot(slot);
          sim.tools.setToolFixed(slot, false, true);
          const t = 0.5;
          sim.cfg = { ...sim.cfg, tEnd: t };
          sim.writeParams();
          await sim.runToEnd();
          const end = await sim.tools.readSlot(slot);
          m.tracer_dx = (end!.pos[0] - start!.pos[0]) / dx;
          m.tracer_dw = (end!.past[0] - start!.past[0]) / dx;
          m.tracer_vx = end!.vel[0];
          pass &&= Math.abs(m.tracer_dx - (v[0] * t) / dx) < 1e-4 && Math.abs(m.tracer_dw - (v[3] * t) / dx) < 1e-4;
        } finally {
          sim.destroy();
        }
      }
      return { pass, metrics: m };
    },
  },
  {
    id: 'hyper-hypervolume',
    name: 'D-dimensional solver: the hypervolume view in four and five dimensions',
    criterion:
      'gas at rest of density 1 with a ball of extra mass about a point off the center along x and w (16 cells a side): each texel of the hypervolume holds the largest density along w (and v in 5D) of its column, to 1e-6, and the peak\'s place along w; turned 90 degrees in the x-w plane, the texel at drawn x holds the column along grid x at w = that x; with a box over the upper half of w and a Clifford torus, each texel\'s solid share is the share of its column\'s cells solid, to 2e-3',
    async run(gpu) {
      const m: Record<string, number> = {};
      let pass = true;
      const n = 16;
      for (const D of [4, 5]) {
        const p = boundedBox(D, { dims: D, init: () => () => ({ rho: 1, v: new Array(D).fill(0), p: 1 }) });
        const sim = await SimN.create(gpu, configFor(p, n, { ndim: 3, tEnd: Infinity }));
        try {
          // The ball: about cell (4, 8, 8, 12[, 8]), 2.5 cells across, half the gas again.
          sim.setCut([12.5 / n, 0.5]);
          sim.encodeBrush(gpu.device.createCommandEncoder(), { kind: 'mass', pos: [4.5 / n, 0.5, 0.5], radius: 2.5 / n, softness: 0, amount: 0.5, vel: [0, 0, 0] });
          const st = await sim.readState();
          const id = (c: number[]) => c.reduce((a, x, j) => a + x * n ** j, 0);
          // The largest density over w (and v) at (x, y, z), and the first w it is at.
          const column = (x: number, y: number, z: number, w?: number) => {
            let best = -Infinity;
            let at = 0;
            for (let k = 0; k < n; k++) for (let v = 0; v < (D > 4 ? n : 1); v++) {
              const r = st[0][id(w === undefined ? [x, y, z, k, v].slice(0, D) : [k, y, z, w, v].slice(0, D))];
              if (r > best) {
                best = r;
                at = w === undefined ? k : w;
              }
            }
            return { best, at };
          };
          sim.setHypervolume({ on: true, rotation: [0, 0, 0], peak: 'density' });
          let worst = 0;
          let wrongW = 0;
          for (const [x, y, z] of [[4, 8, 8], [5, 8, 8], [4, 9, 7], [3, 8, 8], [8, 8, 8], [0, 0, 0], [12, 8, 8]]) {
            const c = column(x, y, z);
            const q = (await sim.probe([(x + 0.5) / n, (y + 0.5) / n, (z + 0.5) / n]))!;
            worst = Math.max(worst, Math.abs(q.u1[0] - c.best));
            if (Math.abs(q.u2[2] - (c.at + 0.5) / n) > 1e-6) wrongW++;
          }
          m[`d${D}_rho_err`] = worst;
          m[`d${D}_wrong_w`] = wrongW;
          m[`d${D}_peak`] = column(4, 8, 8).best;
          // Turned 90 degrees in x-w: drawn x is w; the column runs along grid x.
          sim.setHypervolume({ rotation: [90, 0, 0] });
          let turned = 0;
          for (const [x, y, z] of [[12, 8, 8], [4, 8, 8], [12, 9, 8], [0, 8, 8]]) {
            const c = column(0, y, z, x);
            const q = (await sim.probe([(x + 0.5) / n, (y + 0.5) / n, (z + 0.5) / n]))!;
            turned = Math.max(turned, Math.abs(q.u1[0] - c.best));
          }
          m[`d${D}_turned_err`] = turned;
          pass &&= worst < 1e-6 && wrongW === 0 && turned < 1e-6 && m[`d${D}_peak`] > 1.4;
        } finally {
          sim.destroy();
        }
      }
      // The share of each line that is solid: a box over the upper half of w (a half everywhere),
      // and a Clifford torus (counted from the cell centers here).
      {
        const D = 4;
        const torus = { shape: 'torus' as const, center: [0.1, 0, 0, 0], radius: 0.2, tube: 0.08, axes: [0, 1] as [number, number], radius2: 0.2, axes2: [2, 3] as [number, number] };
        const p = boundedBox(D, { dims: D, obstacles: [{ shape: 'box', min: [null, null, null, 0] }, torus], init: () => () => ({ rho: 1, v: [0, 0, 0, 0], p: 1 }) });
        const sim = await SimN.create(gpu, configFor(p, n, { ndim: 3, tEnd: Infinity }));
        try {
          sim.setHypervolume({ on: true, rotation: [0, 0, 0], peak: 'density' });
          let worst = 0;
          const at = (i: number) => (i + 0.5) / n - 0.5;
          for (const [x, y, z] of [[0, 0, 0], [8, 8, 8], [3, 8, 8], [8, 11, 4], [12, 5, 10], [7, 3, 11]]) {
            let solid = 0;
            for (let k = 0; k < n; k++) {
              const w = at(k);
              const ring = (Math.hypot(at(x) - 0.1, at(y)) - 0.2) ** 2 + (Math.hypot(at(z), w) - 0.2) ** 2 < 0.08 ** 2;
              if (w > 0 || ring) solid++;
            }
            const hue = await sim.readHue([x, y, z]);
            worst = Math.max(worst, Math.abs(hue[2] - solid / n));
          }
          m.share_err = worst;
          // (Half precision holds a share to about 1e-3.)
          pass &&= worst < 2e-3;
        } finally {
          sim.destroy();
        }
      }
      return { pass, metrics: m };
    },
  },
  {
    id: 'hyper-pdf-mach',
    name: 'D-dimensional solver: the width of the log-density PDF against the Mach number, in 4D',
    criterion:
      'isothermal gas at rest in a periodic 64^4 box stirred by solenoidal modes (k from 1 to 2, correlation time 0.5) at an rms acceleration of 2, 8 and 24, its log-density PDF width and rms Mach number averaged at t = 1, 1.5 and 2: in sigma_s^2 = ln(1 + b^2 M^2), b between 0.25 and 0.45 at the two supersonic runs (measured 0.340 at Mach 2.18, 0.344 at Mach 3.73; Federrath et al. 2010 give about 1/3 for solenoidal stirring in 3D). The transonic run (Mach 1.08) is reported, not judged: b = 0.25',
    async run(gpu) {
      const m: Record<string, number> = {};
      let pass = true;
      for (const accel of [2, 8, 24]) {
        const r = await stirredPdf(gpu, 64, false, accel, [1, 1.5, 2]);
        const mach = r.snaps.reduce((s, x) => s + x.mach, 0) / r.snaps.length;
        const width = r.snaps.reduce((s, x) => s + x.width, 0) / r.snaps.length;
        m[`a${accel}_mach`] = mach;
        m[`a${accel}_width`] = width;
        const b = Math.sqrt(Math.exp(width * width) - 1) / mach;
        m[`a${accel}_b`] = b;
        if (accel > 2) pass &&= b > 0.25 && b < 0.45;
      }
      return { pass, metrics: m };
    },
  },
];
