// Verification against exact solutions (reference/linear.ts): the linear waves of ideal MHD and of
// radiation hydrodynamics, measured as orders of convergence, and the structure of a radiative
// shock (precursor, embedded shock and Zel'dovich spike) in the diffusion limit. Registered in
// tests.ts: mhd-linear-waves after the Alfven wave, the radiation ones after RAD_TESTS.
import { all, OUTFLOW, PERIODIC, REFLECT, type Prim, type Problem } from '../problems/types';
import type { Sim, SimConfig } from '../sim';
import { cellField } from '../mhd/mhd';
import { mhdEigenvector, profileAt, radLinearEvolve, radShockProfile, type MhdBackground, type MhdWaveKind, type RadLinearBackground } from '../reference/linear';
import { withSim, type TestDef } from './tests';

const GAMMA = 5 / 3;

/** Unit wave vector and transverse unit vectors of the oblique waves: along (1,1) in 2D, (1,1,1) in 3D. */
function waveFrame(ndim: 2 | 3) {
  if (ndim === 2) {
    const s = Math.SQRT1_2;
    return { n: [s, s, 0], t1: [-s, s, 0], t2: [0, 0, 1], k: [2 * Math.PI, 2 * Math.PI, 0], lambda: Math.SQRT1_2 };
  }
  const a = 1 / Math.sqrt(3);
  const b = Math.SQRT1_2;
  const c = 1 / Math.sqrt(6);
  return { n: [a, a, a], t1: [-b, b, 0], t2: [-c, -c, 2 * c], k: [2 * Math.PI, 2 * Math.PI, 2 * Math.PI], lambda: a };
}

const comb = (u: number[], x: number, v: number[], y: number, w: number[], z: number) => [0, 1, 2].map((i) => u[i] * x + v[i] * y + w[i] * z);
const cross = (u: number[], v: number[]) => [u[1] * v[2] - u[2] * v[1], u[2] * v[0] - u[0] * v[2], u[0] * v[1] - u[1] * v[0]];

/**
 * Gardiner & Stone (2005)'s background: rho = 1, p = 1/gamma, B = (1, sqrt 2, 1/2) in the wave's
 * frame, so the fast, Alfven and slow speeds are 2, 1 and 1/2; the entropy wave moves with the
 * gas at 1.
 */
const mhdBackground = (kind: MhdWaveKind): MhdBackground => ({ rho: 1, p: 1 / GAMMA, gamma: GAMMA, vn: kind === 'entropy' ? 1 : 0, bn: 1, bt1: Math.SQRT2, bt2: 0.5 });

/** A linear MHD wave of amplitude eps across the periodic unit box, run for one period. */
function mhdWaveProblem(kind: MhdWaveKind, ndim: 2 | 3, eps: number): { problem: Problem; period: number } {
  const bg = mhdBackground(kind);
  const { speed, w } = mhdEigenvector(bg, kind);
  const f = waveFrame(ndim);
  const B0 = comb(f.n, bg.bn, f.t1, bg.bt1, f.t2, bg.bt2);
  const dB = comb(f.n, 0, f.t1, eps * w[5], f.t2, eps * w[6]);
  const k2 = f.k[0] ** 2 + f.k[1] ** 2 + f.k[2] ** 2;
  // curl(a sin phi) = (k x a) cos phi = dB cos phi for a = (dB x k) / |k|^2 (dB is across k).
  const aAmp = cross(dB, f.k).map((x) => x / k2);
  const phase = (x: number, y: number, z: number) => f.k[0] * x + f.k[1] * y + f.k[2] * z;
  const period = f.lambda / speed;
  const problem: Problem = {
    id: `mhd-wave-${kind}`, label: `Linear ${kind} wave`, blurb: '', eos: 'ideal', eosParams: { gamma: GAMMA },
    bcLo: all(PERIODIC), bcHi: all(PERIODIC), gravity: 'off', G: 1, box: 1, tEnd: period, supports2d: true,
    mhd: {
      face: () => (axis) => B0[axis],
      potential: () => (x, y, z) => {
        const s = Math.sin(phase(x, y, ndim === 3 ? z : 0));
        return [aAmp[0] * s, aAmp[1] * s, aAmp[2] * s];
      },
    },
    init: () => (x, y, z): Prim => {
      const c = Math.cos(phase(x, y, ndim === 3 ? z : 0));
      const v = comb(f.n, bg.vn + eps * w[1] * c, f.t1, eps * w[2] * c, f.t2, eps * w[3] * c);
      return { rho: bg.rho + eps * w[0] * c, vx: v[0], vy: v[1], vz: v[2], p: bg.p + eps * w[4] * c, s: 0 };
    },
  };
  return { problem, period };
}

/** The conserved state and the cell-centered field of every cell, in double precision. */
async function mhdCells(sim: Sim): Promise<Float64Array[]> {
  const { u1, u2 } = await sim.readState();
  const faces = await sim.mhd!.readFaces(sim.cur);
  const n = sim.nx;
  const nz = sim.nz;
  const N = sim.nx * sim.ny * sim.nz;
  const out = [...Array(8)].map(() => new Float64Array(N));
  for (let k = 0; k < nz; k++)
    for (let j = 0; j < sim.ny; j++)
      for (let i = 0; i < n; i++) {
        const q = (k * sim.ny + j) * n + i;
        for (let v = 0; v < 4; v++) out[v][q] = u1[4 * q + v];
        out[4][q] = u2[4 * q];
        const b = cellField(sim.cfg, faces, n, nz, i, j, k);
        out[5][q] = b[0];
        out[6][q] = b[1];
        out[7][q] = b[2];
      }
  return out;
}

/** Gardiner & Stone's error: the root of the sum over the 8 variables of their squared mean |q - q0|. */
function l1Norm(a: Float64Array[], b: Float64Array[]): number {
  let s = 0;
  for (let v = 0; v < a.length; v++) {
    let e = 0;
    for (let q = 0; q < a[v].length; q++) e += Math.abs(a[v][q] - b[v][q]);
    s += (e / a[v].length) ** 2;
  }
  return Math.sqrt(s);
}

const KINDS: MhdWaveKind[] = ['fast', 'alfven', 'slow', 'entropy'];
/**
 * Amplitude of the waves, run at +eps and -eps: half the difference keeps the linear response to
 * third order in eps, and at 1e-2 it stands 1e4 times above float32's round-off of the background
 * (at 1e-4 alone, the energy's round-off over a period was an error of 1e-2 of the amplitude).
 */
const MHD_EPS = 1e-2;
const MHD_RES: Record<2 | 3, number[]> = { 2: [32, 64, 128], 3: [16, 32, 64] };

/** Orders of convergence between successive resolutions. */
const orders = (errs: number[]) => errs.slice(1).map((e, i) => Math.log2(errs[i] / e));
/** The order of a least-squares line through log error against log resolution (each grid twice the last). */
const fitOrder = (errs: number[]) => {
  const k = errs.length;
  const xm = (k - 1) / 2;
  const ym = errs.reduce((a, e) => a + Math.log2(e), 0) / k;
  let sxy = 0;
  let sxx = 0;
  errs.forEach((e, i) => {
    sxy += (i - xm) * (Math.log2(e) - ym);
    sxx += (i - xm) ** 2;
  });
  return -sxy / sxx;
};

/** Mean |a - b| over a field's cells, divided by the amplitude. */
const meanAbs = (a: ArrayLike<number>, b: (q: number) => number, n: number, scale: number) => {
  let e = 0;
  for (let q = 0; q < n; q++) e += Math.abs(a[q] - b(q));
  return e / n / scale;
};

// ---------------------------------------------------------------------------------------------
// The radiation-hydro wave

/** The background of the linear radiation wave: radiation a fifth of the energy, diffusion and exchange both acting within a period. */
const RAD_BG: RadLinearBackground = { rho: 1, T: 1, gamma: GAMMA, a: 0.3, c: 30, kappaP: 10, kappaR: 30 };
/** Amplitude, run at + and - (as the MHD waves, MHD_EPS). */
const RAD_EPS = 1e-2;
/** The initial mode at amplitude eps: an adiabatic sound wave in the gas, the radiation in equilibrium with it (E = a T^4), F = 0. */
const radQ0 = (eps: number) => {
  const cs = Math.sqrt(GAMMA * RAD_BG.T);
  const dT = (GAMMA - 1) * RAD_BG.T;
  return [1, cs, dT, 4 * RAD_BG.a * RAD_BG.T ** 3 * dT, 0].map((re) => ({ re: re * eps, im: 0 }));
};
const RAD_T = 1 / Math.sqrt(GAMMA);

function radWaveProblem(ndim: 1 | 2, eps: number): Problem {
  const k = ndim === 1 ? [2 * Math.PI, 0] : [2 * Math.PI, 2 * Math.PI];
  const kk = Math.hypot(k[0], k[1]);
  const nx = k[0] / kk;
  const ny = k[1] / kk;
  const q0 = radQ0(eps);
  return {
    id: 'rad-linear-wave', label: 'Linear radiation-hydro wave', blurb: '', eos: 'ideal', eosParams: { gamma: GAMMA, R: 1, arad: RAD_BG.a },
    bcLo: all(PERIODIC), bcHi: all(PERIODIC), gravity: 'off', G: 1, box: 1, tEnd: RAD_T, supports2d: true,
    radiation: 'm1', radC: RAD_BG.c, radChat: RAD_BG.c, opacity: 'constant', opacityParams: { absorption: RAD_BG.kappaP, scattering: RAD_BG.kappaR - RAD_BG.kappaP },
    init: () => (x, y): Prim => {
      const c = Math.cos(k[0] * x + k[1] * y);
      const rho = RAD_BG.rho + q0[0].re * c;
      const u = q0[1].re * c;
      const T = RAD_BG.T + q0[2].re * c;
      const F = q0[4].re * c;
      return { rho, vx: u * nx, vy: u * ny, vz: 0, p: rho * T, s: 0, erad: RAD_BG.a * RAD_BG.T ** 4 + q0[3].re * c, frad: [F * nx, F * ny, 0] };
    },
  };
}

/**
 * The radiation wave's errors at one resolution, over the amplitude: density, velocity, gas
 * temperature, E and F / c, from half the difference of the runs at + and - the amplitude
 * against the exact linear mode.
 */
async function radWaveErrors(gpu: Parameters<TestDef['run']>[0], ndim: 1 | 2, n: number) {
  const q = radLinearEvolve(RAD_BG, 2 * Math.PI * (ndim === 1 ? 1 : Math.SQRT2), radQ0(RAD_EPS), RAD_T);
  const ny = ndim === 1 ? 1 : n;
  const N = n * ny;
  const kx = 2 * Math.PI;
  const ky = ndim === 1 ? 0 : 2 * Math.PI;
  const nx = kx / Math.hypot(kx, ky);
  const nyv = ky / Math.hypot(kx, ky);
  let steps = 0;
  /** rho, u, T, E and F / c of every cell. */
  const fields: Float64Array[][] = [];
  for (const sgn of [1, -1]) {
    fields.push(await withSim(gpu, radWaveProblem(ndim, sgn * RAD_EPS), n, { ndim }, async (sim) => {
      sim.cfg.tEnd = RAD_T;
      sim.writeParams();
      steps = await sim.runToEnd();
      const { u1, u2 } = await sim.readState();
      const R = await sim.rad!.read();
      const f = [...Array(5)].map(() => new Float64Array(N));
      for (let qq = 0; qq < N; qq++) {
        const rho = u1[4 * qq];
        f[0][qq] = rho;
        f[1][qq] = (u1[4 * qq + 1] * nx + u1[4 * qq + 2] * nyv) / rho;
        f[2][qq] = ((GAMMA - 1) * u2[4 * qq + 1]) / rho;
        f[3][qq] = R[4 * qq];
        f[4][qq] = (R[4 * qq + 1] * nx + R[4 * qq + 2] * nyv) / RAD_BG.c;
      }
      return f;
    }));
  }
  const dx = 1 / n;
  const at = (j: number, qq: number) => {
    const i = qq % n;
    const jj = Math.floor(qq / n);
    // Cell centers relative to the box center (the domain is [-1/2, 1/2]).
    const ph = kx * ((i + 0.5) * dx - 0.5) + ky * (ndim === 1 ? 0 : (jj + 0.5) * dx - 0.5);
    return q[j].re * Math.cos(ph) - q[j].im * Math.sin(ph);
  };
  const err = (v: number, scale = 1) => meanAbs(fields[0][v].map((x, qq) => 0.5 * (x - fields[1][v][qq])), (qq) => at(v, qq) / scale, N, RAD_EPS);
  return { rho: err(0), u: err(1), T: err(2), E: err(3), F: err(4, RAD_BG.c), steps };
}

// ---------------------------------------------------------------------------------------------
// The radiative shock

/**
 * A Mach 3 shock (upstream rho = 1, T = 1, gamma 5/3) whose radiation carries enough energy to
 * preheat a precursor a fifth of the box long, with absorption weak against scattering so the gas
 * shocked ahead of the radiation relaxes over about 20 cells of 1024: a Zel'dovich spike of 9%.
 */
const SHOCK = { mach: 3, a: 0.01, c: 300, kappaP: 0.3, kappaR: 400 };

export const WAVE_MHD_TESTS: TestDef[] = [
  {
    id: 'mhd-linear-waves',
    name: 'MHD: linear fast, Alfven, slow and entropy waves, one period, oblique (2D at 32 to 128, 3D at 16 to 64)',
    criterion:
      'Gardiner & Stone (2005) linear waves (rho = 1, p = 3/5, B = (1, sqrt 2, 1/2) in the wave frame) along the diagonal of a periodic box, run for one period at amplitudes +-1e-2 and +-2e-2 and combined to cancel the nonlinear terms up to the cube: the root of the summed squared mean errors of the 8 conserved variables against the start, over the amplitude, converges at second order (order fitted over the three grids above 1.9, for every wave in 2D and 3D) and is below 0.02 at the finest; max |div B| dx / max |B| below 1e-6',
    async run(gpu) {
      const m: Record<string, number> = {};
      let pass = true;
      let div = 0;
      for (const ndim of [2, 3] as const)
        for (const kind of KINDS) {
          const errs: number[] = [];
          for (const n of MHD_RES[ndim]) {
            // The wave at +-eps and +-2 eps: (8 (q(eps) - q(-eps)) - (q(2 eps) - q(-2 eps))) / 12 is
            // the linear response eps L alone, its steepening (eps^2) and the next term (eps^3)
            // cancelled, at an amplitude far above float32's round-off. (With +-eps alone the eps^3
            // term left the slow wave a floor of 3e-3 of its amplitude at 256^2, nine times that at
            // 3 eps.)
            const runs: Float64Array[][][] = [];
            for (const mult of [1, -1, 2, -2]) {
              const { problem, period } = mhdWaveProblem(kind, ndim, mult * MHD_EPS);
              runs.push(await withSim(gpu, problem, n, { ndim }, async (sim) => {
                const q0 = await mhdCells(sim);
                sim.cfg.tEnd = period;
                sim.writeParams();
                await sim.runToEnd();
                div = Math.max(div, (await sim.diagnostics()).magnetic!.divB);
                return [q0, await mhdCells(sim)];
              }));
            }
            const lin = (t: 0 | 1) => runs[0][t].map((v, i) => v.map((x, q) => (8 * (x - runs[1][t][i][q]) - (runs[2][t][i][q] - runs[3][t][i][q])) / 12));
            const e = l1Norm(lin(1), lin(0)) / MHD_EPS;
            errs.push(e);
            m[`${kind}_${ndim}d_${n}`] = e;
          }
          const o = orders(errs);
          m[`${kind}_${ndim}d_order`] = o[o.length - 1];
          m[`${kind}_${ndim}d_order_coarse`] = o[0];
          m[`${kind}_${ndim}d_fit`] = fitOrder(errs);
          pass &&= m[`${kind}_${ndim}d_fit`] > 1.9 && errs[errs.length - 1] < 0.02;
        }
      m.divB = div;
      return { pass: pass && div < 1e-6, metrics: m };
    },
  },
];

export const WAVE_RAD_TESTS: TestDef[] = [
  {
    id: 'rad-linear-wave',
    name: 'Radiation: a linear radiation-hydro wave against the exact linear solution (1D and 2D diagonal, 32 to 128)',
    criterion:
      'A sound wave of amplitude 1e-2 (run at + and - that, half the difference taken) in gas (rho = 1, T = 1, gamma 5/3) with radiation a fifth of its energy (a = 0.3, c = 30 at r = 1, kappa_P = 10, kappa_R = 30), radiation in equilibrium at the start: at t = 1 / c_s, when exchange and diffusion have damped the density to 0.57 of its amplitude and turned its phase by 0.44, the mean errors of rho, u, T, E and F / c against the matrix exponential of the linear M1 equations, over the amplitude, converge (order fitted over the three grids above 1.4 for each, the sweep being first order in time) and are below 1e-3 at the finest',
    async run(gpu) {
      const m: Record<string, number> = {};
      let pass = true;
      for (const [ndim, ns] of [[1, [32, 64, 128]], [2, [32, 64, 128]]] as const) {
        const rows: Record<string, number[]> = { rho: [], u: [], T: [], E: [], F: [] };
        for (const n of ns) {
          const e = await radWaveErrors(gpu, ndim, n);
          for (const v of Object.keys(rows)) {
            rows[v].push(e[v as keyof typeof e]);
            m[`${v}_${ndim}d_${n}`] = e[v as keyof typeof e];
          }
          m[`steps_${ndim}d_${n}`] = e.steps;
        }
        for (const v of Object.keys(rows)) {
          const o = orders(rows[v]);
          m[`${v}_${ndim}d_order`] = o[o.length - 1];
          m[`${v}_${ndim}d_fit`] = fitOrder(rows[v]);
        }
        pass &&= Object.keys(rows).every((v) => m[`${v}_${ndim}d_fit`] > 1.4 && rows[v][rows[v].length - 1] < 1e-3);
      }
      return { pass, metrics: m };
    },
  },
  {
    id: 'rad-shock-profile',
    name: 'Radiation: the structure of a Mach 3 radiative shock (precursor, embedded shock, Zel’dovich spike) against the semi-analytic diffusion solution (1D, 512 to 2048 cells)',
    criterion:
      'Gas (rho = 1, T = 1, gamma 5/3) driven into a wall so the shock runs at Mach 3 into it (a = 0.01, c = 300 at r = 1, kappa_P = 0.3, kappa_R = 400): aligned on its density jump, the gas and radiation temperatures from 0.25 ahead of the shock to 0.1 behind it match the steady nonequilibrium diffusion solution (Lowrie & Edwards 2008 method, its embedded shock a jump of the gas alone; reference/linear.ts) to a mean relative error below 0.5% at 2048 cells, falling with resolution; the spike’s peak gas temperature within 1% of the solution’s at 2048 and nearer it than at 512; the shock within 1% of where its speed puts it',
    async run(gpu) {
      const cs = Math.sqrt(GAMMA);
      const u0 = SHOCK.mach * cs;
      const prof = radShockProfile({ rho0: 1, T0: 1, u0, gamma: GAMMA, a: SHOCK.a, c: SHOCK.c, kappaP: SHOCK.kappaP, kappaR: SHOCK.kappaR });
      // In the wall's frame the shocked gas is at rest: the shock moves at the downstream speed
      // of its own frame, and the upstream gas toward the wall at u0 minus that.
      const D = prof.down.u;
      const ug = u0 - D;
      const m: Record<string, number> = { spike_T_exact: prof.spike.T, T_down_exact: prof.down.T, rho_down_exact: prof.down.rho };
      const errT: number[] = [];
      const errTr: number[] = [];
      const peaks: number[] = [];
      const reach = 0.55;
      const t = reach / D;
      for (const n of [512, 1024, 2048]) {
        const p: Problem = {
          id: 'rad-shock-profile', label: 'Radiative shock', blurb: '', eos: 'ideal', eosParams: { gamma: GAMMA, R: 1, arad: SHOCK.a },
          bcLo: [REFLECT, PERIODIC, PERIODIC], bcHi: [OUTFLOW, PERIODIC, PERIODIC], gravity: 'off', G: 1, box: 1, tEnd: t, supports2d: true,
          radiation: 'm1', radC: SHOCK.c, radChat: SHOCK.c, opacity: 'constant', opacityParams: { absorption: SHOCK.kappaP, scattering: SHOCK.kappaR - SHOCK.kappaP },
          init: () => () => ({ rho: 1, vx: -ug, vy: 0, vz: 0, p: 1, s: 0 }),
        };
        await withSim(gpu, p, n, { ndim: 1 }, async (sim) => {
          sim.cfg.tEnd = t;
          sim.writeParams();
          const steps = await sim.runToEnd();
          const { u1, u2 } = await sim.readState();
          const R = await sim.rad!.read();
          const dx = 1 / n;
          const rho = (i: number) => u1[4 * i];
          const T = (i: number) => ((GAMMA - 1) * u2[4 * i + 1]) / rho(i);
          const Tr = (i: number) => Math.max(R[4 * i], 0) ** 0.25 / SHOCK.a ** 0.25;
          // The shock: where the density crosses the middle of its jump in the solution, from
          // the upstream side; then interpolated to a fraction of a cell.
          const mid = 0.5 * (profileAt(prof, prof.rho, -1e-9) + prof.spike.rho);
          let s = n - 1;
          while (s > 0 && rho(s) < mid) s--;
          const xs = (s + 0.5 + (rho(s) - mid) / (rho(s) - rho(s + 1))) * dx;
          m[`shock_${n}`] = xs / (D * t);
          // Lab x to the solution's xi: upstream (x > xs) is xi < 0.
          let eT = 0;
          let eTr = 0;
          let k = 0;
          let peak = 0;
          for (let i = 0; i < n; i++) {
            const xi = xs - (i + 0.5) * dx;
            if (xi < -0.25 || xi > 0.1) continue;
            eT += Math.abs(T(i) / profileAt(prof, prof.T, xi) - 1);
            eTr += Math.abs(Tr(i) / (profileAt(prof, prof.E, xi) / SHOCK.a) ** 0.25 - 1);
            k++;
            if (xi > 0) peak = Math.max(peak, T(i));
          }
          // Run over solution at stations through the structure (the nearest cell).
          for (const xi of [-0.2, -0.1, -0.05, -0.02, -0.005, 0.005, 0.02, 0.05, 0.1]) {
            const i = Math.round((xs - xi) / dx - 0.5);
            m[`T_at_${xi}_${n}`] = T(i) / profileAt(prof, prof.T, xi);
            m[`Trad_at_${xi}_${n}`] = Tr(i) / (profileAt(prof, prof.E, xi) / SHOCK.a) ** 0.25;
          }
          errT.push(eT / k);
          errTr.push(eTr / k);
          peaks.push(peak / prof.spike.T);
          m[`T_err_${n}`] = eT / k;
          m[`Trad_err_${n}`] = eTr / k;
          m[`spike_${n}`] = peak / prof.spike.T;
          m[`steps_${n}`] = steps;
          m[`too_fast_${n}`] = (await sim.diagnostics()).radiation!.tooFast;
        });
      }
      const last = errT.length - 1;
      const falling = errT[last] < errT[0] && errTr[last] < errTr[0];
      const pass = errT[last] < 0.005 && errTr[last] < 0.005 && falling && Math.abs(peaks[last] - 1) < 0.01 && Math.abs(peaks[last] - 1) <= Math.abs(peaks[0] - 1) && Math.abs(m.shock_2048 - 1) < 0.01;
      return { pass, metrics: m };
    },
  },
];
