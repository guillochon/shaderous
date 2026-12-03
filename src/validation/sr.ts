// Special-relativistic hydrodynamics on the GPU (docs/numerics.md section 29): the
// relativistic shock tubes and blast waves against their exact solutions
// (reference/riemann_exact_sr.ts), the recovery against its float64 mirror (reference/sr.ts), the
// Newtonian limit, order, conservation, symmetry, walls, and the whole step against the float64
// reference step (reference/sr_hydro.ts). Registered through validation/frames.ts.
import { assemble } from '../gpu/shaders';
import { bindGroup, computePipeline, type Gpu } from '../gpu/device';
import { exactRiemannSr, type SrState1D } from '../reference/riemann_exact_sr';
import { closedForm, guessZ, lorentz, primToCons, recover, type SrPrim, type V3 } from '../reference/sr';
import { RefSr } from '../reference/sr_hydro';
import { OUTFLOW } from '../problems/boundaries';
import { all, PERIODIC, REFLECT, type Prim, type Problem } from '../problems/types';
import { problemById } from '../presets/index';
import { leafCells } from './sph';
import { sphGrid } from '../spherical';
import { PARAM_BYTES, type Sim, type SimConfig } from '../sim';
import { withAmr, withSim, type TestDef } from './tests';
import type { AmrSim, LeafCells } from '../amr/amr_sim';

const G53 = 5 / 3;

/** A relativistic problem in a unit box centered on the origin, from its initial state. */
const srProblem = (id: string, tEnd: number, init: (x: number, y: number, z: number) => Prim, bc: 'outflow' | 'periodic' | 'reflect' = 'outflow'): Problem => {
  const b = bc === 'outflow' ? OUTFLOW : bc === 'periodic' ? PERIODIC : REFLECT;
  return {
    id, label: id, blurb: '', eos: 'ideal', eosParams: { gamma: G53 }, bcLo: all(b), bcHi: all(b),
    gravity: 'off', G: 0, box: 1, tEnd, supports2d: true, supports1d: true,
    init: () => init,
  } as Problem;
};
// (HLLE, the flux these tests' thresholds and the float64 reference were set with; sr-hllc takes HLLC.)
const SR: Partial<SimConfig> = { relativity: 'special', riemann: 'hll', limiter: 'mc', cfl: 0.4, rhoFloor: 1e-10, pFloor: 1e-12 };

/** A spherical (r, theta) problem from r = rMin to rMin + box: its init takes (r, theta). */
const sphProblem = (id: string, tEnd: number, rMin: number, box: number, init: (r: number, theta: number) => Prim, log = false): Problem =>
  ({
    ...srProblem(id, tEnd, (r, th) => init(r, th)),
    box, geometry: 'spherical', sphere: { rMin, log },
    bcLo: [REFLECT, REFLECT, PERIODIC], bcHi: [OUTFLOW, REFLECT, PERIODIC],
    bc2d: { lo: [REFLECT, REFLECT, PERIODIC], hi: [OUTFLOW, REFLECT, PERIODIC] },
  }) as Problem;

/** An axisymmetric (R, z) problem, R from 0 to box, z across it: its init takes (R, z), velocities (v_R, v_z, v_phi). */
const cylProblem = (id: string, tEnd: number, init: (R: number, z: number) => Prim, wallR = false): Problem =>
  ({
    ...srProblem(id, tEnd, (R, z) => init(R, z)),
    geometry: 'cylindrical',
    bcLo: [REFLECT, PERIODIC, PERIODIC], bcHi: [wallR ? REFLECT : OUTFLOW, PERIODIC, PERIODIC],
  }) as Problem;

/** Ring totals of a uniform (R, z) run: D, R S_phi and tau, each weighed by R (the ring's volume). */
async function cylTotals(sim: Sim): Promise<number[]> {
  const { u1, u2 } = await sim.readState();
  const n = sim.cfg.n;
  const t = [0, 0, 0];
  for (let q = 0; q < u1.length / 4; q++) {
    const R = ((q % n) + 0.5) / n;
    t[0] += R * u1[4 * q];
    t[1] += R * R * u1[4 * q + 3];
    t[2] += R * u2[4 * q];
  }
  return t;
}

/** The radius of the density's peak, from cells (or leaves) at (R, z) binned in r = hypot(R, z). */
function shellOf(R: ArrayLike<number>, z: ArrayLike<number>, rho: number[], bin: number, rMax: number): number {
  const nb = Math.floor(rMax / bin);
  const sum = new Float64Array(nb);
  const cnt = new Float64Array(nb);
  for (let q = 0; q < rho.length; q++) {
    const b = Math.floor(Math.hypot(R[q], z[q]) / bin);
    if (b < nb) {
      sum[b] += rho[q];
      cnt[b]++;
    }
  }
  const prof = Array.from(sum, (v, b) => (cnt[b] ? v / cnt[b] : 0));
  return (prof.indexOf(Math.max(...prof)) + 0.5) * bin;
}

/** A state of the setup: proper density, velocity (not u) and pressure. */
const at = (rho: number, p: number, vx = 0, vy = 0, vz = 0): Prim => ({ rho, vx, vy, vz, p, s: 0 });

/** Primitives of every cell of a run, from its stored state (the closed form, in float64). */
async function primsOf(sim: Sim): Promise<SrPrim[]> {
  const { u1, u2 } = await sim.readState();
  const out: SrPrim[] = [];
  for (let o = 0; o < u1.length; o += 4) out.push(closedForm({ D: u1[o], S: [u1[o + 1], u1[o + 2], u1[o + 3]], tau: u2[o] }, u2[o + 1], sim.cfg.eosParams.gamma));
  return out;
}

/** Totals of D, S and tau over the grid (float64 sums of the stored state). */
async function totals(sim: Sim, gasOnly = false): Promise<number[]> {
  const { u1, u2 } = await sim.readState();
  const t = [0, 0, 0, 0, 0];
  for (let o = 0; o < u1.length; o += 4) {
    if (gasOnly && u2[o + 3] > 0.5) continue; // an obstacle's cells (the solid flag is U2.w)
    t[0] += u1[o];
    t[1] += u1[o + 1];
    t[2] += u1[o + 2];
    t[3] += u1[o + 3];
    t[4] += u2[o];
  }
  return t;
}

/** Proper density of each leaf cell of a block grid. */
const leafRho = (c: LeafCells) => Array.from({ length: c.count }, (_, q) => closedForm({ D: c.u1[4 * q], S: [c.u1[4 * q + 1], c.u1[4 * q + 2], c.u1[4 * q + 3]], tau: c.u2[4 * q] }, c.u2[4 * q + 1], G53).rho);

/** Step a run exactly n times. */
async function stepN(sim: Sim, n: number) {
  const enc = sim.device.createCommandEncoder();
  sim.encodeSteps(enc, n);
  sim.device.queue.submit([enc.finish()]);
  await sim.device.queue.onSubmittedWorkDone();
}

/** A tube along x: the two states at x < 0 and x > 0 (velocities along x and y). */
const tubeInit = (L: SrState1D, R: SrState1D) => (x: number) => (x < 0 ? at(L.rho, L.p, L.vx, L.vt) : at(R.rho, R.p, R.vx, R.vt));
const st = (rho: number, p: number, vx = 0, vt = 0): SrState1D => ({ rho, vx, vt, p });

/** Mean |rho - exact| over the cells of a profile sampled at x (the box's coordinates), at time t. */
function l1Of(rho: number[], x: number[], ex: (xi: number) => SrState1D, t: number): number {
  let s = 0;
  rho.forEach((r, i) => (s += Math.abs(r - ex(x[i] / t).rho)));
  return s / rho.length;
}

/** Where the density last crosses `level` coming in from the right: a shock running right. */
function rightCrossing(rho: number[], x: number[], level: number): number {
  for (let i = rho.length - 1; i > 0; i--)
    if (rho[i - 1] >= level && rho[i] < level) return x[i - 1] + ((rho[i - 1] - level) / (rho[i - 1] - rho[i])) * (x[i] - x[i - 1]);
  return NaN;
}

/** A 1D tube at n cells: proper density along x, the exact solution, the run's diagnostics. */
async function tube1d(gpu: Gpu, id: string, L: SrState1D, R: SrState1D, n: number, t: number) {
  return withSim(gpu, srProblem(id, t, tubeInit(L, R)), n, { ...SR, ndim: 1 }, async (sim) => {
    const steps = await sim.runToEnd();
    const q = await primsOf(sim);
    const d = await sim.diagnostics();
    const x = q.map((_, i) => (i + 0.5) / n - 0.5);
    const rho = q.map((c) => c.rho);
    const ex = exactRiemannSr(L, R, G53);
    return { rho, x, ex, steps, floored: d.floored, maxW: d.maxMach, l1: l1Of(rho, x, ex, t) };
  });
}

const BLAST1 = { L: st(10, 40 / 3), R: st(1, 1e-6) };
const BLAST2 = { L: st(1, 1000), R: st(1, 0.01) };

export const SR_TESTS: TestDef[] = [
  {
    id: 'sr-recovery',
    name: 'Special relativity: recovery and closed form against float64',
    criterion: 'Over rho 1e-3 to 1e3, eps 1e-6 to 1e3, W 1 to 40 and four directions, states rounded to f32: wherever eps is above the single-precision limit measured in stage 1, the WGSL recovery gives W and rho within 2e-3 of the float64 recovery of the same state (the float64 code with every operation rounded to f32: 8e-4, hot gas at W = 40) and p within 1%, with no floored state; below it (cold fast gas, whose heat rounds away), W and rho within 1%; the closed form gives W and rho within 1e-3 of the exact primitives',
    async run(gpu) {
      const d = gpu.device;
      const states: { q: SrPrim; eps: number; W: number }[] = [];
      const dirs: V3[] = [[1, 0, 0], [0.6, 0.8, 0], [0.48, -0.6, 0.64], [-0.36, 0.48, 0.8]];
      for (const rho of [1e-3, 1, 1e3]) for (let le = -6; le <= 3; le++) for (const W of [1, 1.001, 2, 10, 40]) for (const dv of dirs) {
        const u = Math.sqrt(W * W - 1);
        states.push({ q: { rho, u: [u * dv[0], u * dv[1], u * dv[2]], p: (G53 - 1) * rho * 10 ** le }, eps: 10 ** le, W });
      }
      const n = states.length;
      const inData = new Float32Array(n * 8);
      states.forEach((s, i) => {
        const c = primToCons(s.q, G53);
        inData.set([c.D, c.S[0], c.S[1], c.S[2], c.tau, c.e, c.e * 1.3, 0], i * 8);
      });
      const inBuf = d.createBuffer({ size: inData.byteLength, usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST });
      d.queue.writeBuffer(inBuf, 0, inData);
      const outBytes = n * 16 * 4;
      const outBuf = d.createBuffer({ size: outBytes, usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_SRC });
      const readBuf = d.createBuffer({ size: outBytes, usage: GPUBufferUsage.COPY_DST | GPUBufferUsage.MAP_READ });
      const params = d.createBuffer({ size: PARAM_BYTES, usage: GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST });
      const pb = new Float32Array(PARAM_BYTES / 4);
      pb[8] = G53;
      pb[44] = 1e-30; // rho_floor
      pb[45] = 1e-30; // p_floor
      d.queue.writeBuffer(params, 0, pb);
      const pipe = await computePipeline(d, assemble('hydro/sr_test.wgsl', { relativity: 'const SR = true;\n' }), 'sr test');
      const enc = d.createCommandEncoder();
      const pass = enc.beginComputePass();
      pass.setPipeline(pipe);
      pass.setBindGroup(0, bindGroup(d, pipe, { 0: params, 1: inBuf, 2: outBuf }));
      pass.dispatchWorkgroups(Math.ceil(n / 64));
      pass.end();
      enc.copyBufferToBuffer(outBuf, 0, readBuf, 0, outBytes);
      d.queue.submit([enc.finish()]);
      await readBuf.mapAsync(GPUMapMode.READ);
      const out = new Float32Array(readBuf.getMappedRange().slice(0));
      readBuf.unmap();
      [inBuf, outBuf, readBuf, params].forEach((b) => b.destroy());

      // The least eps the recovery keeps to 1% in f32 at each W (stage 1's table, gamma = 5/3), with room.
      const limit = (W: number) => (W < 1.01 ? 1e-8 : W < 2.5 ? 1e-4 : W < 15 ? 3e-3 : 1e-1);
      let recW = 0, recRho = 0, recP = 0, coldW = 0, cfW = 0, cfRho = 0, floored = 0;
      const rel = (a: number, b: number) => Math.abs(a / b - 1);
      states.forEach((s, i) => {
        const c32 = { D: inData[i * 8], S: [inData[i * 8 + 1], inData[i * 8 + 2], inData[i * 8 + 3]] as V3, tau: inData[i * 8 + 4] };
        const ref = recover(c32, G53, { iters: 60, rhoFloor: 1e-30, pFloor: 1e-30, guess: guessZ(c32, inData[i * 8 + 6], G53) });
        const o = out.subarray(i * 16, i * 16 + 16);
        const Wg = lorentz([o[1], o[2], o[3]]);
        const ew = Math.max(rel(Wg, lorentz(ref.u)), rel(o[0], ref.rho));
        if (s.eps >= limit(s.W)) {
          recW = Math.max(recW, rel(Wg, lorentz(ref.u)));
          recRho = Math.max(recRho, rel(o[0], ref.rho));
          recP = Math.max(recP, rel(o[4], s.q.p));
          floored += o[5];
        } else coldW = Math.max(coldW, ew);
        cfW = Math.max(cfW, rel(lorentz([o[9], o[10], o[11]]), s.W));
        cfRho = Math.max(cfRho, rel(o[8], s.q.rho));
      });
      return {
        pass: recW < 2e-3 && recRho < 2e-3 && recP < 0.01 && coldW < 0.01 && cfW < 1e-3 && cfRho < 1e-3 && floored === 0,
        metrics: { states: n, recovery_W_vs_float64: recW, recovery_rho_vs_float64: recRho, recovery_p_above_limit: recP, below_limit_W_rho: coldW, closed_form_W: cfW, closed_form_rho: cfRho, floored },
      };
    },
  },
  {
    id: 'sr-sod',
    name: 'Special relativity: Sod tube along x, y and z',
    criterion: 'Gamma 5/3, (rho, p) = (1, 1) against (0.125, 0.1), 64^3, t = 0.4: L1 density error < 0.015 against the exact solution along each axis (the float64 reference: 0.0096 at 64 cells), and the three runs equal to 1e-6',
    async run(gpu) {
      const n = 64;
      const ex = exactRiemannSr(st(1, 1), st(0.125, 0.1), G53);
      const runs: number[][] = [];
      for (const axis of [0, 1, 2]) {
        const init = (x: number, y: number, z: number) => ([x, y, z][axis] < 0 ? at(1, 1) : at(0.125, 0.1));
        runs.push(await withSim(gpu, srProblem(`sr-sod-${axis}`, 0.4, init), n, SR, async (sim) => {
          await sim.runToEnd();
          const q = await primsOf(sim);
          // Along the axis through the middle of the other two.
          const m = n >> 1;
          return Array.from({ length: n }, (_, i) => {
            const c = [m, m, m];
            c[axis] = i;
            return q[(c[2] * n + c[1]) * n + c[0]].rho;
          });
        }));
      }
      const x = Array.from({ length: n }, (_, i) => (i + 0.5) / n - 0.5);
      const l1 = runs.map((r) => l1Of(r, x, ex, 0.4));
      const perm = Math.max(...runs[0].map((v, i) => Math.max(Math.abs(v - runs[1][i]), Math.abs(v - runs[2][i]))));
      return { pass: Math.max(...l1) < 0.015 && perm < 1e-6, metrics: { l1_x: l1[0], l1_y: l1[1], l1_z: l1[2], permutation_max_diff: perm } };
    },
  },
  {
    id: 'sr-blast-1',
    name: 'Special relativity: first blast wave (Martí & Müller)',
    criterion: '(rho, p) = (10, 13.33) against (1, 1e-6), 512 cells, t = 0.4: L1 density error < 0.03 (the float64 reference: 0.022); shock within a cell of the exact 0.3312 (the reference: 0.58 cells); no floored cells',
    async run(gpu) {
      const r = await tube1d(gpu, 'sr-blast-1', BLAST1.L, BLAST1.R, 512, 0.4);
      const shock = rightCrossing(r.rho, r.x, 0.5 * (r.ex.rhoStarR + 1));
      const exact = 0.4 * r.ex.speeds.rHead;
      return {
        pass: r.l1 < 0.03 && Math.abs(shock - exact) < 1 / 512 && r.floored === 0,
        metrics: { l1: r.l1, shock, shock_exact: exact, shock_error_cells: (shock - exact) * 512, floored: r.floored, max_lorentz: r.maxW, steps: r.steps },
      };
    },
  },
  {
    id: 'sr-blast-2',
    name: 'Special relativity: second blast wave (shell at W = 3.6)',
    criterion: '(rho, p) = (1, 1000) against (1, 0.01), 512 cells, t = 0.4: L1 density error < 0.1 (the float64 reference: 0.076); shock (the half height of the shell’s front) within 2.5 cells of the exact 0.3947 (the float64 reference: 1.9 cells ahead; HLLE spreads the 5-cell shell); the shell peaks above 7 of its 10.42 (the float64 reference: 8.17); no floored cells',
    async run(gpu) {
      const r = await tube1d(gpu, 'sr-blast-2', BLAST2.L, BLAST2.R, 512, 0.4);
      const peak = Math.max(...r.rho);
      const shock = rightCrossing(r.rho, r.x, 0.5 * (peak + 1));
      const exact = 0.4 * r.ex.speeds.rHead;
      return {
        pass: r.l1 < 0.1 && Math.abs(shock - exact) < 2.5 / 512 && peak > 7 && r.floored === 0,
        metrics: { l1: r.l1, shell_peak: peak, shock, shock_exact: exact, shock_error_cells: (shock - exact) * 512, floored: r.floored, max_lorentz: r.maxW, steps: r.steps },
      };
    },
  },
  {
    id: 'sr-diagonal',
    name: 'Special relativity: first blast wave along the (1, 1) diagonal',
    criterion: '2D, 256^2: L1 density error along the diagonal within 2x that of the same run along x at the same resolution',
    async run(gpu) {
      const n = 256;
      const err = async (diag: boolean) => {
        const init = (x: number, y: number) => ((diag ? (x + y) / Math.SQRT2 : x) < 0 ? at(10, 40 / 3) : at(1, 1e-6));
        return withSim(gpu, srProblem('sr-diagonal', 0.4, init), n, { ...SR, ndim: 2 }, async (sim) => {
          await sim.runToEnd();
          const q = await primsOf(sim);
          const ex = exactRiemannSr(BLAST1.L, BLAST1.R, G53);
          let s = 0;
          let k = 0;
          for (let i = 0; i < n; i++) {
            const j = diag ? i : n >> 1;
            const x = (i + 0.5) / n - 0.5;
            const y = (j + 0.5) / n - 0.5;
            const xi = diag ? (x + y) / Math.SQRT2 : x;
            if (Math.abs(xi) > 0.45) continue;
            s += Math.abs(q[j * n + i].rho - ex(xi / 0.4).rho);
            k++;
          }
          return s / k;
        });
      };
      const ax = await err(false);
      const dg = await err(true);
      return { pass: dg < 2 * ax, metrics: { l1_axis: ax, l1_diagonal: dg, ratio: dg / ax } };
    },
  },
  {
    id: 'sr-transverse',
    name: 'Special relativity: second blast wave with tangential velocity (Pons et al.)',
    criterion: 'Tangential speed 0.9 on the right, 512 cells, t = 0.4: L1 density error < 0.13 (the float64 reference: 0.098); the shock within 1% of its exact speed (the float64 reference: 0.5%)',
    async run(gpu) {
      const R = st(1, 0.01, 0, 0.9);
      const r = await tube1d(gpu, 'sr-transverse', BLAST2.L, R, 512, 0.4);
      const peak = Math.max(...r.rho);
      const shock = rightCrossing(r.rho, r.x, 0.5 * (peak + 1));
      const speed = shock / 0.4;
      const exact = r.ex.speeds.rHead;
      return {
        pass: r.l1 < 0.13 && Math.abs(speed / exact - 1) < 0.01 && r.floored === 0,
        metrics: { l1: r.l1, shock_speed: speed, shock_speed_exact: exact, shell_peak: peak, shell_exact: r.ex.rhoStarR, floored: r.floored },
      };
    },
  },
  {
    id: 'sr-newtonian',
    name: 'Special relativity: the Newtonian limit',
    criterion: 'Sod with pressures scaled by 1e-4 (sound speeds near 0.01), 256 cells, gamma 5/3, against the Newtonian scheme with the same plain reconstruction: the densities differ by < 3e-4 on average over the cells (measured: 1.2e-4) and < 3e-3 in any cell (measured: 1.5e-3, at the contact, where the two predictors smear it differently; the exact solutions put the shocks 0.02 cells apart)',
    async run(gpu) {
      const n = 256;
      const pr = srProblem('sr-newtonian', 20, tubeInit(st(1, 1e-4), st(0.125, 1e-5)));
      const run = (sr: boolean) => withSim(gpu, pr, n, { ...SR, ndim: 1, relativity: sr ? 'special' : 'off', riemann: 'hll', isentropicRecon: false }, async (sim) => {
        await sim.runToEnd();
        const { u1, u2 } = await sim.readState();
        return Array.from({ length: n }, (_, i) => (sr ? closedForm({ D: u1[4 * i], S: [u1[4 * i + 1], 0, 0], tau: u2[4 * i] }, u2[4 * i + 1], G53).rho : u1[4 * i]));
      });
      const a = await run(true);
      const b = await run(false);
      const d = a.map((v, i) => Math.abs(v - b[i]));
      const diff = Math.max(...d);
      const mean = d.reduce((x, y) => x + y, 0) / n;
      const at = d.indexOf(diff);
      return { pass: mean < 3e-4 && diff < 3e-3, metrics: { max_density_difference: diff, mean_density_difference: mean, where: (at + 0.5) / n - 0.5 } };
    },
  },
  {
    id: 'sr-advection',
    name: 'Special relativity: a density pulse carried at 0.9 and 0.99',
    criterion: 'Uniform pressure, once round a periodic box, 64 and 128 cells: second order (rate > 1.8), L1 < 3e-3 at 128, pressure uniform to 2e-3 (the float64 reference: 1e-4 to 1e-3)',
    async run(gpu) {
      const metrics: Record<string, number> = {};
      let pass = true;
      const r0 = (x: number) => 1 + 0.5 * Math.sin(2 * Math.PI * x) ** 2;
      for (const v of [0.9, 0.99]) {
        const e: number[] = [];
        let pdev = 0;
        for (const n of [64, 128]) {
          const pr = srProblem('sr-advection', 1 / v, (x) => at(r0(x), 1, v), 'periodic');
          await withSim(gpu, pr, n, { ...SR, ndim: 1 }, async (sim) => {
            await sim.runToEnd();
            const q = await primsOf(sim);
            let s = 0;
            q.forEach((c, i) => {
              s += Math.abs(c.rho - r0((i + 0.5) / n - 0.5)) / n;
              pdev = Math.max(pdev, Math.abs(c.p - 1));
            });
            e.push(s);
          });
        }
        const order = Math.log2(e[0] / e[1]);
        metrics[`order_${v}`] = order;
        metrics[`l1_128_${v}`] = e[1];
        metrics[`pressure_deviation_${v}`] = pdev;
        pass &&= order > 1.8 && e[1] < 3e-3 && pdev < 2e-3;
      }
      return { pass, metrics };
    },
  },
  {
    id: 'sr-conservation',
    name: 'Special relativity: conservation at W = 5',
    criterion: 'A periodic 2D flow at W = 5 with density and pressure perturbations, 64^2, 1000 steps: totals of D, S and tau each change by < 1e-5 of their size; and both cells of every face compute the same flux to the bit (DEBUG_FLUX, Sim.fluxMismatch), at the start and after the 1000 steps',
    async run(gpu) {
      const v = Math.sqrt(1 - 1 / 25) / Math.SQRT2;
      const pr = srProblem('sr-conservation', 1e9, (x, y) => at(1 + 0.5 * Math.sin(2 * Math.PI * x) * Math.cos(4 * Math.PI * y), 1 + 0.5 * Math.cos(2 * Math.PI * (x + y)), v, v), 'periodic');
      return withSim(gpu, pr, 64, { ...SR, ndim: 2 }, async (sim) => {
        const a = await totals(sim);
        const f0 = await sim.fluxMismatch();
        await stepN(sim, 1000);
        const b = await totals(sim);
        const d = await sim.diagnostics();
        const f1 = await sim.fluxMismatch();
        const scale = [a[0], Math.hypot(a[1], a[2], a[3]), Math.hypot(a[1], a[2], a[3]), Math.hypot(a[1], a[2], a[3]), a[4]];
        const drift = a.map((x, k) => Math.abs(b[k] - x) / scale[k]);
        return { pass: Math.max(...drift) < 1e-5 && d.floored === 0 && f0.mismatched === 0 && f1.mismatched === 0 && f1.faces > 0, metrics: { D: drift[0], Sx: drift[1], Sy: drift[2], Sz: drift[3], tau: drift[4], max_lorentz: d.maxMach, t: d.t, floored: d.floored, faces: f1.faces, mismatched_start: f0.mismatched, mismatched_end: f1.mismatched } };
      });
    },
  },
  {
    id: 'sr-reference',
    name: 'Special relativity: the GPU step against the float64 reference',
    criterion: 'A 2D blast (p = 100 inside radius 0.15, 0.01 outside), 32^2, 20 steps at the GPU’s own timesteps: density, u and pressure equal to the float64 step (reference/sr_hydro.ts) to 1e-5 of each one’s largest value (measured: 3e-6, 9e-6 and 3e-6)',
    async run(gpu) {
      const n = 32;
      const init = (x: number, y: number) => at(1, Math.hypot(x, y) < 0.15 ? 100 : 0.01);
      const ref = new RefSr({ nx: n, ny: n, dx: 1 / n, gamma: G53, cfl: 0.4, bc: ['periodic', 'periodic'], predictor: 'conserved', limiter: 'mc', rhoFloor: 1e-10, pFloor: 1e-12 });
      ref.init((x, y) => {
        const s = init(x - 0.5, y - 0.5);
        return { rho: s.rho, u: [0, 0, 0], p: s.p };
      });
      return withSim(gpu, srProblem('sr-reference', 1e9, init, 'periodic'), n, { ...SR, ndim: 2 }, async (sim) => {
        // The density's largest difference after 1, 2, 5, 10 and 15 steps too: how it grows.
        const growth: Record<string, number> = {};
        for (let k = 0; k < 20; k++) {
          await stepN(sim, 1);
          const d = await sim.diagnostics();
          ref.step(d.dt);
          if ([0, 1, 4, 9, 14].includes(k)) {
            const qk = await primsOf(sim);
            let e = 0;
            qk.forEach((c, m) => (e = Math.max(e, Math.abs(c.rho - ref.prim(m % n, Math.floor(m / n)).rho))));
            growth[`rho_diff_step${k + 1}`] = e;
          }
        }
        const q = await primsOf(sim);
        let mr = 0, mu = 0, mp = 0, er = 0, eu = 0, ep = 0;
        for (let j = 0; j < n; j++)
          for (let i = 0; i < n; i++) {
            const a = q[j * n + i];
            const b = ref.prim(i, j);
            mr = Math.max(mr, b.rho);
            mp = Math.max(mp, b.p);
            mu = Math.max(mu, Math.hypot(...b.u));
            er = Math.max(er, Math.abs(a.rho - b.rho));
            ep = Math.max(ep, Math.abs(a.p - b.p));
            eu = Math.max(eu, Math.hypot(a.u[0] - b.u[0], a.u[1] - b.u[1]));
          }
        const m = { rho: er / mr, u: eu / mu, p: ep / mp };
        return { pass: m.rho < 1e-5 && m.u < 1e-5 && m.p < 1e-5, metrics: { rho_diff: m.rho, u_diff: m.u, p_diff: m.p, t: ref.t, ...growth } };
      });
    },
  },
  {
    id: 'sr-blast-2d',
    name: 'Special relativity: 2D blast symmetry',
    criterion: 'The same in a 3D grid, 64^3, the blast a cylinder along z: every layer equal to the first to 1e-5 of the largest density, the layer’s mirror images in x and y and across the diagonal equal to 1e-5, no floored cell, the layer within 0.02 (mean density difference) of the 2D run at 64^2. p = 1000 inside radius 0.1, 0.01 outside, 128^2, t = 0.15 (later the center empties to 1e-6 of the density and its gas reaches W = 40, where even the float64 reference loses its symmetry): the mirror images in x and y and the image across the diagonal equal to 1e-5 of the largest density (measured: all three equal to the bit; across the diagonal 3e-3 before the sums of squares were made independent of the order of their terms, hydro/common.wgsl sum3); no floored cells',

    async run(gpu) {
      const n = 128;
      const pr = srProblem('sr-blast-2d', 0.15, (x, y) => at(1, Math.hypot(x, y) < 0.1 ? 1000 : 0.01));
      return withSim(gpu, pr, n, { ...SR, ndim: 2 }, async (sim) => {
        const steps = await sim.runToEnd();
        const q = await primsOf(sim);
        const d = await sim.diagnostics();
        const rho = (i: number, j: number) => q[j * n + i].rho;
        let big = 0;
        // Each symmetry apart: mirror in x, mirror in y, and the diagonal; and where the largest is.
        const asym = [0, 0, 0];
        const at = ['', '', ''];
        for (let j = 0; j < n; j++)
          for (let i = 0; i < n; i++) {
            const r = rho(i, j);
            big = Math.max(big, r);
            [rho(n - 1 - i, j), rho(i, n - 1 - j), rho(j, i)].forEach((o, k) => {
              if (Math.abs(r - o) > asym[k]) (asym[k] = Math.abs(r - o)), (at[k] = `${i},${j}`);
            });
          }
        const worst = Math.max(...asym);
        // The same blast, a cylinder, in a 3D grid: every layer along z equals the first (to the bit),
        // and the layer keeps the mirror images; the 2D run's own timesteps differ (a third axis's sound
        // speed enters the step), so it is compared by its mean density difference, not cell by cell.
        const n3 = 64;
        const layers = await withSim(gpu, pr, n3, { ...SR, ndim: 3 }, async (s3) => {
          await s3.runToEnd();
          const q3 = await primsOf(s3);
          const d3 = await s3.diagnostics();
          const r3 = (i: number, j: number, k: number) => q3[(k * n3 + j) * n3 + i].rho;
          let peak = 0;
          let zdiff = 0;
          let mirror = 0;
          for (let k = 0; k < n3; k++)
            for (let j = 0; j < n3; j++)
              for (let i = 0; i < n3; i++) {
                const r = r3(i, j, k);
                peak = Math.max(peak, r);
                zdiff = Math.max(zdiff, Math.abs(r - r3(i, j, 0)));
                mirror = Math.max(mirror, Math.abs(r - r3(n3 - 1 - i, j, k)), Math.abs(r - r3(i, n3 - 1 - j, k)), Math.abs(r - r3(j, i, k)));
              }
          const flat = await withSim(gpu, pr, n3, { ...SR, ndim: 2 }, async (s2) => {
            await s2.runToEnd();
            const q2 = await primsOf(s2);
            let diff = 0;
            for (let j = 0; j < n3; j++) for (let i = 0; i < n3; i++) diff += Math.abs(q2[j * n3 + i].rho - r3(i, j, 0));
            return diff / (n3 * n3);
          });
          return { peak, zdiff: zdiff / peak, mirror: mirror / peak, versus_2d: flat, floored: d3.floored };
        });
        return {
          pass: worst < 1e-5 * big && d.floored === 0 && layers.zdiff < 1e-5 && layers.mirror < 1e-5 && layers.floored === 0 && layers.versus_2d < 0.02,
          metrics: { layers_3d_z_difference: layers.zdiff, layers_3d_mirror: layers.mirror, layers_3d_floored: layers.floored, layers_3d_mean_difference_from_2d: layers.versus_2d, asymmetry: worst / big, mirror_x: asym[0] / big, mirror_y: asym[1] / big, diagonal: asym[2] / big, at_x: at[0], at_y: at[1], at_diagonal: at[2], peak_density: big, max_lorentz: d.maxMach, floored: d.floored, steps } as Record<string, number | string>,
        };
      });
    },
  },
  {
    id: 'sr-cold-beam',
    name: 'Special relativity: a cold beam at W = 10 (stage 3)',
    criterion: 'eps = 1e-6 (single precision resolves eps to about 1.5e-5 at W = 10) with a density pulse at uniform pressure, once round a periodic box, 128 cells: pressure uniform to 1% (the f32 reference: 3.5e-4; without the entropy, 100 times off); the blast waves take no entropy cell (sr-blast-1, sr-blast-2)',
    async run(gpu) {
      const W = 10;
      const v = Math.sqrt(1 - 1 / (W * W));
      const p0 = (G53 - 1) * 1e-6;
      const r0 = (x: number) => 1 + 0.5 * Math.sin(2 * Math.PI * x) ** 2;
      const pr = srProblem('sr-cold-beam', 1 / v, (x) => at(r0(x), p0, v), 'periodic');
      return withSim(gpu, pr, 128, { ...SR, ndim: 1, pFloor: 1e-14 }, async (sim) => {
        const steps = await sim.runToEnd();
        const q = await primsOf(sim);
        let dev = 0;
        let l1 = 0;
        q.forEach((c, i) => {
          dev = Math.max(dev, Math.abs(c.p / p0 - 1));
          l1 += Math.abs(c.rho - r0((i + 0.5) / 128 - 0.5)) / 128;
        });
        return { pass: dev < 0.01, metrics: { pressure_deviation: dev, l1_density: l1, steps } };
      });
    },
  },
  {
    id: 'sr-hllc',
    name: 'Special relativity: HLLC (Mignone & Bodo)',
    criterion: 'A contact at rest ((rho, p) = (1, 1) against (0.1, 1)), 0.5 time units on 256 cells: held to 1e-5 (measured 1.1e-6, the rounding of each half step’s pressure; to the bit in float64), where HLLE spreads it over 10 cells; with tangential velocities +-0.5 across it to 1e-4, +-0.9 to 1e-5 (measured 5e-8) and +-0.99 to 1e-4 (2e-6) (a contact slower than 2e-6 (1 + u^2) is held at rest, SR_CONTACT_SNAP; before that rounding noise grew across a sheared contact into a pressure error of 1% at 0.9, from 1e-6, and to NaN at 0.99, in the f32 reference as on the GPU; HLLE at 0.9: 0.6); the first blast wave at 512 cells within 5% of HLLE’s L1 error (its contact rides with the shock: the float64 reference gives the same error with either)',
    async run(gpu) {
      const HLLC = { ...SR, ndim: 1 as const, riemann: 'hllc' as const };
      const contact = (riemann: 'hll' | 'hllc', vt: number) =>
        withSim(gpu, srProblem('sr-hllc-contact', 0.5, (x) => (x < 0 ? at(1, 1, 0, vt) : at(0.1, 1, 0, -vt))), 256, { ...HLLC, riemann }, async (sim) => {
          await sim.runToEnd();
          const q = await primsOf(sim);
          let spread = 0;
          let worst = 0;
          q.forEach((c, i) => {
            const want = i < 128 ? 1 : 0.1;
            worst = Math.max(worst, Math.abs(c.rho - want));
            if (Math.abs(c.rho - want) > 1e-3) spread++;
          });
          return { spread, worst };
        });
      const c0 = await contact('hllc', 0);
      const ch = await contact('hllc', 0.5);
      const ct = await contact('hllc', 0.9);
      const c99 = await contact('hllc', 0.99);
      const ce = await contact('hll', 0);
      const blast = async (riemann: 'hll' | 'hllc') => (await withSim(gpu, srProblem('sr-hllc-blast', 0.4, tubeInit(BLAST1.L, BLAST1.R)), 512, { ...HLLC, riemann }, async (sim) => {
        await sim.runToEnd();
        const q = await primsOf(sim);
        const ex = exactRiemannSr(BLAST1.L, BLAST1.R, G53);
        return l1Of(q.map((c) => c.rho), q.map((_, i) => (i + 0.5) / 512 - 0.5), ex, 0.4);
      }));
      const lc = await blast('hllc');
      const le = await blast('hll');
      return {
        pass: c0.worst < 1e-5 && ch.worst < 1e-4 && ct.worst < 1e-5 && c99.worst < 1e-4 && ce.spread > 0 && lc < 1.05 * le,
        metrics: { contact_worst: c0.worst, contact_tangential_05_worst: ch.worst, contact_tangential_09_worst: ct.worst, contact_tangential_099_worst: c99.worst, hlle_contact_cells_spread: ce.spread, blast_l1_hllc: lc, blast_l1_hlle: le },
      };
    },
  },
  {
    id: 'sr-cooling',
    name: 'Special relativity: optically thin cooling, at rest and at 0.9',
    criterion: 'Uniform periodic gas (rho 1, p 1, gamma 5/3) with Lambda = rho^2 T^(1/2), 32^2, to t = 1.2: at rest its internal energy follows the Newtonian decay T^(1/2) = 1 - t / 3 to 0.1% (uniform grid and blocks); moving at 0.9 (W 2.29) its proper internal energy and u follow a float64 integration of d(tau, S)/dt = -Lambda (W, u) (the loss -Lambda u^mu of gas radiating isotropically in its own frame: dilated by W, and taking momentum with the energy) to 1% and 1e-3, with D unchanged to 1e-6',
    async run(gpu) {
      const m: Record<string, number> = {};
      let pass = true;
      const cool = { cooling: 'power', coolParams: { rate: 1, alpha: 0.5, heat: 0, tFloor: 0 } } as Partial<Problem>;
      const tEnd = 1.2;
      const mean = (a: number[]) => a.reduce((x, y) => x + y, 0) / a.length;
      // At rest: the Newtonian law (validation/tests.ts 'cooling').
      const expected = 1.5 * (1 - tEnd / 3) ** 2;
      const rest = { ...srProblem('sr-cooling-rest', tEnd, () => at(1, 1), 'periodic'), ...cool } as Problem;
      await withSim(gpu, rest, 32, { ...SR, ndim: 2 }, async (sim) => {
        await sim.runToEnd();
        const { u2 } = await sim.readState();
        const e: number[] = [];
        for (let o = 0; o < u2.length; o += 4) e.push(u2[o + 1]);
        m.rest_decay_error = Math.abs(mean(e) / expected - 1);
      });
      await withAmr(gpu, rest, 32, { ...SR, ndim: 2, amrLevels: 1 }, async (sim) => {
        await sim.runToEnd();
        const c = await sim.readLeaves();
        const e: number[] = [];
        for (let q = 0; q < c.count; q++) e.push(c.u2[4 * q + 1]);
        m.rest_decay_error_blocks = Math.abs(mean(e) / expected - 1);
      });
      pass &&= m.rest_decay_error < 1e-3 && m.rest_decay_error_blocks < 1e-3;
      // At 0.9: the float64 integration, RK4 in lab time.
      const v = 0.9;
      const s0 = primToCons({ rho: 1, u: [v / Math.sqrt(1 - v * v), 0, 0], p: 1 }, G53);
      const rate = (tau: number, S: number) => {
        const r = recover({ D: s0.D, S: [S, 0, 0], tau }, G53);
        const W = Math.sqrt(1 + r.u[0] * r.u[0]);
        const edot = -r.rho * r.rho * Math.sqrt(Math.max(r.p / r.rho, 0));
        return [W * edot, r.u[0] * edot];
      };
      let tau = s0.tau;
      let S = s0.S[0];
      const nSteps = 20000;
      const h = tEnd / nSteps;
      for (let k = 0; k < nSteps; k++) {
        const k1 = rate(tau, S);
        const k2 = rate(tau + 0.5 * h * k1[0], S + 0.5 * h * k1[1]);
        const k3 = rate(tau + 0.5 * h * k2[0], S + 0.5 * h * k2[1]);
        const k4 = rate(tau + h * k3[0], S + h * k3[1]);
        tau += (h / 6) * (k1[0] + 2 * k2[0] + 2 * k3[0] + k4[0]);
        S += (h / 6) * (k1[1] + 2 * k2[1] + 2 * k3[1] + k4[1]);
      }
      const ref = recover({ D: s0.D, S: [S, 0, 0], tau }, G53);
      const moving = { ...srProblem('sr-cooling-moving', tEnd, () => at(1, 1, v), 'periodic'), ...cool } as Problem;
      await withSim(gpu, moving, 32, { ...SR, ndim: 2 }, async (sim) => {
        await sim.runToEnd();
        const q = await primsOf(sim);
        const { u1 } = await sim.readState();
        const e = mean(q.map((c) => c.p / (G53 - 1)));
        const ux = mean(q.map((c) => c.u[0]));
        let dD = 0;
        for (let o = 0; o < u1.length; o += 4) dD = Math.max(dD, Math.abs(u1[o] / s0.D - 1));
        Object.assign(m, { moving_e: e, moving_e_float64: ref.e, moving_e_error: Math.abs(e / ref.e - 1), moving_u: ux, moving_u_float64: ref.u[0], moving_u_error: Math.abs(ux - ref.u[0]), moving_u_start: v / Math.sqrt(1 - v * v), D_change: dD, proper_time_decay_at_fixed_u: 1.5 * (1 - tEnd / Math.sqrt(1 / (1 - v * v)) / 3) ** 2 });
      });
      pass &&= m.moving_e_error < 0.01 && m.moving_u_error < 1e-3 && m.D_change < 1e-6;
      return { pass, metrics: m };
    },
  },
  {
    id: 'sr-amr-unrefined',
    name: 'Special relativity: blocks without refinement against the uniform grid (stage 4)',
    criterion: 'The Sod tube of sr-sod in 2D on 128^2 cells: the stored D of every cell within 1e-5 of the uniform grid’s, relative, in the same number of steps (as amr-unrefined: two sets of shaders, so not to the bit)',
    async run(gpu) {
      const n = 128;
      const pr = srProblem('sr-amr-unrefined', 0.4, (x) => (x < 0 ? at(1, 1) : at(0.125, 0.1)));
      const uni = await withSim(gpu, pr, n, { ...SR, ndim: 2 }, async (sim) => ({ steps: await sim.runToEnd(), u1: (await sim.readState()).u1 }));
      const blk = await withAmr(gpu, pr, n, { ...SR, ndim: 2, amrLevels: 0 }, async (sim) => ({ steps: await sim.runToEnd(), cells: await sim.readLeaves() }));
      let rel = 0;
      for (let q = 0; q < blk.cells.count; q++) {
        const at2 = (v: number) => Math.round((v + 0.5) * n - 0.5);
        const u = uni.u1[(at2(blk.cells.y[q]) * n + at2(blk.cells.x[q])) * 4];
        rel = Math.max(rel, Math.abs(blk.cells.u1[q * 4] - u) / Math.abs(u));
      }
      return { pass: rel < 1e-5 && blk.steps === uni.steps && blk.cells.count === n * n, metrics: { max_relative_difference: rel, steps_blocks: blk.steps, steps_uniform: uni.steps } };
    },
  },
  {
    id: 'sr-amr-blast',
    name: 'Special relativity: the second blast wave on three levels of refinement (stage 4)',
    criterion: '1D, 512 cells at the finest of 3 levels, t = 0.4: L1 density error < 0.1 (the uniform 512 grid: 0.076), the shell peaking above 7 of its 10.42 (uniform: 8.2), shock within 2.5 finest cells of the exact 0.3947 (measured: the uniform grid’s numbers, 0.076, 8.17 and 1.9 cells), on fewer than 90% of the uniform grid’s cells (the rarefaction and the shell span three quarters of the box by t = 0.4: measured 84%); D and tau drift < 1e-6 (none leaves the box by t = 0.4); no floored cells; the mesh rebuilt as the shell moves',
    async run(gpu) {
      return withAmr(gpu, srProblem('sr-amr-blast', 0.4, tubeInit(BLAST2.L, BLAST2.R)), 512, { ...SR, ndim: 1, amrLevels: 3 }, async (sim) => {
        const d0 = await sim.diagnostics();
        const steps = await sim.runToEnd();
        const d1 = await sim.diagnostics();
        const c = await sim.readLeaves();
        const rho = leafRho(c);
        const ex = exactRiemannSr(BLAST2.L, BLAST2.R, G53);
        let err = 0;
        let len = 0;
        const pts: [number, number][] = [];
        for (let q = 0; q < c.count; q++) {
          err += Math.abs(rho[q] - ex(c.x[q] / 0.4).rho) * c.dx[q];
          len += c.dx[q];
          pts.push([c.x[q], rho[q]]);
        }
        pts.sort((a, b) => a[0] - b[0]);
        const peak = Math.max(...rho);
        const shock = rightCrossing(pts.map((p) => p[1]), pts.map((p) => p[0]), 0.5 * (peak + 1));
        const exact = 0.4 * ex.speeds.rHead;
        const dm = Math.abs(d1.mass / d0.mass - 1);
        const de = Math.abs(d1.eTot / d0.eTot - 1);
        const l1 = err / len;
        const frac = c.count / 512;
        return {
          pass: l1 < 0.1 && peak > 7 && Math.abs(shock - exact) < 2.5 / 512 && frac < 0.9 && dm < 1e-6 && de < 1e-6 && d1.floored === 0 && sim.regrids >= 1,
          metrics: { l1, shell_peak: peak, shock_error_finest_cells: (shock - exact) * 512, fraction_of_uniform_cells: frac, D_drift: dm, tau_drift: de, floored: d1.floored, regrids: sim.regrids, steps },
        };
      });
    },
  },
  {
    id: 'sr-amr-bins',
    name: 'Special relativity: per-block timesteps on the adaptive mesh',
    criterion: 'With blocks stepping up to 8 times less often than the fastest (timeBins 3): the second blast wave on 3 levels (1D, 512 finest, t = 0.4) with L1 < 0.1, the shell above 7 and the shock within 2.5 finest cells, as with one timestep; D and tau to 1e-6; the 2D blast (sr-blast-2d, 1024 finest, 3 levels, t = 0.3) with no cell in its emptied center (r < 0.1) above 20 times the median pressure and D to 1e-5; the spherical blast on 2 levels (256^2 finest) with its shell within a finest cell of the one-timestep run’s on 64 rays, D to 1e-6; the sr-jet-amr preset (W = 7, 2048 finest, 4 levels) to t = 0.5 with no floored cell (a slower neighbor’s ghosts, rebuilt from its half-step prediction as Newtonian gas, were far off in tau for fast gas: 419 cells floored); slow blocks in a bin above 0 in all four, and fewer block updates than with one timestep',
    async run(gpu) {
      const bins = { timeBins: 3, timeBinsAlways: true };
      const m: Record<string, number> = {};
      let pass = true;
      const topBin = async (sim: AmrSim) => {
        const b = await sim.readBins();
        return Math.max(...sim.tree.leaves().map((l) => b[l.slot]));
      };
      // 1D: the second blast wave.
      await withAmr(gpu, srProblem('sr-amr-bins-1d', 0.4, tubeInit(BLAST2.L, BLAST2.R)), 512, { ...SR, ndim: 1, amrLevels: 3, ...bins }, async (sim) => {
        const d0 = await sim.diagnostics();
        await sim.runToEnd();
        const d1 = await sim.diagnostics();
        const c = await sim.readLeaves();
        const rho = leafRho(c);
        const ex = exactRiemannSr(BLAST2.L, BLAST2.R, G53);
        let err = 0;
        let len = 0;
        const pts: [number, number][] = [];
        for (let q = 0; q < c.count; q++) {
          err += Math.abs(rho[q] - ex(c.x[q] / 0.4).rho) * c.dx[q];
          len += c.dx[q];
          pts.push([c.x[q], rho[q]]);
        }
        pts.sort((a, b) => a[0] - b[0]);
        const peak = Math.max(...rho);
        const shock = rightCrossing(pts.map((x) => x[1]), pts.map((x) => x[0]), 0.5 * (peak + 1));
        const work = await sim.binWork();
        Object.assign(m, {
          blast_l1: err / len, blast_shell_peak: peak, blast_shock_error_finest_cells: (shock - 0.4 * ex.speeds.rHead) * 512,
          blast_D_drift: Math.abs(d1.mass / d0.mass - 1), blast_tau_drift: Math.abs(d1.eTot / d0.eTot - 1), blast_floored: d1.floored,
          blast_top_bin: await topBin(sim), blast_share_of_updates: work.updates / work.single,
        });
      });
      pass &&= m.blast_l1 < 0.1 && m.blast_shell_peak > 7 && Math.abs(m.blast_shock_error_finest_cells) < 2.5 && m.blast_D_drift < 1e-6 && m.blast_tau_drift < 1e-6 && m.blast_floored === 0 && m.blast_top_bin > 0 && m.blast_share_of_updates < 1;
      // 2D: the emptied center of sr-blast-2d.
      await withAmr(gpu, problemById('sr-blast-2d'), 1024, { relativity: 'special', limiter: 'mc', cfl: 0.4, ndim: 2, amrLevels: 3, tEnd: 0.3, ...bins }, async (sim) => {
        const d0 = await sim.diagnostics();
        await sim.runToEnd();
        const d1 = await sim.diagnostics();
        const c = await sim.readLeaves();
        const ps: number[] = [];
        for (let q = 0; q < c.count; q++) if (Math.hypot(c.x[q], c.y[q]) < 0.1) ps.push((G53 - 1) * c.u2[4 * q + 1]);
        ps.sort((a, b) => a - b);
        const work = await sim.binWork();
        Object.assign(m, {
          blast2d_center_max_over_median_pressure: ps[ps.length - 1] / ps[ps.length >> 1], blast2d_D_drift: Math.abs(d1.mass / d0.mass - 1),
          blast2d_max_lorentz: d1.maxMach, blast2d_top_bin: await topBin(sim), blast2d_share_of_updates: work.updates / work.single,
        });
      });
      pass &&= m.blast2d_center_max_over_median_pressure < 20 && m.blast2d_D_drift < 1e-5 && m.blast2d_max_lorentz <= 50.1 && m.blast2d_top_bin > 0 && m.blast2d_share_of_updates < 1;
      // Spherical (r, theta): the shell along 64 rays, with and without bins.
      const pr = sphProblem('sr-amr-bins-sph', 0.2, 0.005, 0.5, (r) => at(1, r < 0.1 ? 100 : 0.01));
      const n = 256;
      const dxf = 0.5 / n;
      const shellOn = async (over: Partial<SimConfig>) =>
        withAmr(gpu, pr, n, { ...SR, riemann: 'hllc', ndim: 2, amrLevels: 2, ...over }, async (sim) => {
          const total = async () => {
            const { c, cells } = await leafCells(sim);
            return cells.reduce((t, { g, i, j, q }) => t + c.u1[4 * q] * g.volume(i, j), 0);
          };
          const m0 = await total();
          await sim.runToEnd();
          const m1 = await total();
          const { c, cells } = await leafCells(sim);
          const rhoOf = (q: number) => closedForm({ D: c.u1[4 * q], S: [c.u1[4 * q + 1], c.u1[4 * q + 2], c.u1[4 * q + 3]], tau: c.u2[4 * q] }, c.u2[4 * q + 1], G53).rho;
          const radii: number[] = [];
          for (let k = 0; k < 64; k++) {
            const th = ((k + 0.5) / 64) * Math.PI + 1e-7;
            const ray = cells.filter(({ g, j }) => g.thetaFace(j) <= th && th < g.thetaFace(j + 1));
            let best = ray[0];
            for (const cell of ray) if (rhoOf(cell.q) > rhoOf(best.q)) best = cell;
            radii.push(best.g.r(best.i));
          }
          return { radii, dm: Math.abs(m1 / m0 - 1), top: await topBin(sim), share: (await sim.binWork()).updates / (await sim.binWork()).single };
        });
      const one = await shellOn({});
      const binned = await shellOn(bins);
      const worst = Math.max(...binned.radii.map((r, k) => Math.abs(r - one.radii[k])));
      Object.assign(m, { sph_shell_difference_finest_cells: worst / dxf, sph_D_drift: binned.dm, sph_top_bin: binned.top, sph_share_of_updates: binned.share });
      pass &&= worst <= dxf + 1e-9 && binned.dm < 1e-6 && binned.top > 0 && binned.share < 1;
      // The W = 7 jet, whose fast beam borders slower blocks.
      await withAmr(gpu, problemById('sr-jet-amr'), 2048, { relativity: 'special', limiter: 'mc', cfl: 0.4, ndim: 2, amrLevels: 3, tEnd: 0.5, ...bins }, async (sim) => {
        await sim.runToEnd();
        const d = await sim.diagnostics();
        const work = await sim.binWork();
        Object.assign(m, { jet_floored: d.floored, jet_max_lorentz: d.maxMach, jet_top_bin: await topBin(sim), jet_share_of_updates: work.updates / work.single });
      });
      pass &&= m.jet_floored === 0 && m.jet_top_bin > 0 && m.jet_share_of_updates < 1;
      return { pass, metrics: m };
    },
  },
  {
    id: 'sr-amr-conservation',
    name: 'Special relativity: conservation across refinement boundaries (stage 4)',
    criterion: 'A dense square (rho 10 in 1, p = 1) moving at 0.8 c along the diagonal of a periodic 2D box, 256 finest cells, 2 levels, to t = 0.5: D, S and tau conserved to 1e-6 of their size; fluxes equal to the bit between same-level blocks and to 1e-6 across refinement boundaries; the mesh rebuilt as the square moves',
    async run(gpu) {
      const v = 0.8 / Math.SQRT2;
      const pr = srProblem('sr-amr-conservation', 0.5, (x, y) => at(Math.abs(x) < 0.15 && Math.abs(y) < 0.15 ? 10 : 1, 1, v, v), 'periodic');
      return withAmr(gpu, pr, 256, { ...SR, ndim: 2, amrLevels: 2 }, async (sim) => {
        const d0 = await sim.diagnostics();
        const steps = await sim.runToEnd();
        const d1 = await sim.diagnostics();
        const flux = await sim.fluxMismatch();
        const ps = Math.hypot(...d0.momentum);
        const drift = { D: Math.abs(d1.mass / d0.mass - 1), Sx: Math.abs(d1.momentum[0] - d0.momentum[0]) / ps, Sy: Math.abs(d1.momentum[1] - d0.momentum[1]) / ps, tau: Math.abs(d1.eTot / d0.eTot - 1) };
        const worst = Math.max(drift.D, drift.Sx, drift.Sy, drift.tau);
        return {
          pass: worst < 1e-6 && flux.mismatched === 0 && flux.worstCoarseFine < 1e-6 && sim.regrids >= 1 && d1.floored === 0,
          metrics: { ...drift, same_level_faces: flux.faces, same_level_mismatched: flux.mismatched, coarse_fine_faces: flux.coarseFine, coarse_fine_worst: flux.worstCoarseFine, regrids: sim.regrids, leaf_blocks: sim.tree.stats().leaves, floored: d1.floored, steps },
        };
      });
    },
  },
  {
    id: 'sr-amr-blast-2d',
    name: 'Special relativity: the 2D blast on three levels of refinement, its emptied center',
    criterion: 'The sr-blast-2d preset at 2048 finest cells, 3 levels, to t = 0.3: within r = 0.1, where the gas has run out at the speed limit, no cell above 20 times the median pressure (before prolongation was checked, single cells reached 30 to 90 times their neighbors’ pressure, the center’s largest up to 38,000 times its median by t = 0.24, and went off as small blasts; the uniform grid has none); D conserved to 1e-5; no cell faster than the speed limit',
    async run(gpu) {
      const pr = problemById('sr-blast-2d');
      return withAmr(gpu, pr, 2048, { relativity: 'special', limiter: 'mc', cfl: 0.4, ndim: 2, amrLevels: 3, tEnd: 0.3 }, async (sim) => {
        const d0 = await sim.diagnostics();
        const steps = await sim.runToEnd();
        const d1 = await sim.diagnostics();
        const c = await sim.readLeaves();
        const ps: number[] = [];
        for (let q = 0; q < c.count; q++) {
          if (Math.hypot(c.x[q], c.y[q]) >= 0.1) continue;
          ps.push((G53 - 1) * c.u2[4 * q + 1]);
        }
        ps.sort((a, b) => a - b);
        const med = ps[ps.length >> 1];
        const worst = ps[ps.length - 1] / med;
        const dm = Math.abs(d1.mass / d0.mass - 1);
        return {
          pass: worst < 20 && dm < 1e-5 && d1.maxMach <= 50.1,
          metrics: { center_max_over_median_pressure: worst, center_median_pressure: med, D_drift: dm, max_lorentz: d1.maxMach, regrids: sim.regrids, steps },
        };
      });
    },
  },
  {
    id: 'sr-sph-rest',
    name: 'Special relativity: gas at rest in spherical coordinates',
    criterion: 'Uniform gas at rest (rho 1, p 1) on a 2D (r, theta) grid from r = 0.05 to 1.05, 128^2 cells, uniform and logarithmic in r, 200 steps: the largest |u| stays below 1e-6 (the geometric pressure source balances the faces’ pressures)',
    async run(gpu) {
      const metrics: Record<string, number> = {};
      let pass = true;
      for (const log of [false, true]) {
        await withSim(gpu, sphProblem('sr-sph-rest', 1e9, 0.05, 1, () => at(1, 1), log), 128, { ...SR, ndim: 2 }, async (sim) => {
          await stepN(sim, 200);
          const q = await primsOf(sim);
          const u = Math.max(...q.map((c) => Math.hypot(...c.u)));
          metrics[log ? 'max_u_logarithmic' : 'max_u_uniform'] = u;
          pass &&= u < 1e-6;
        });
      }
      return { pass, metrics };
    },
  },
  {
    id: 'sr-sph-blast',
    name: 'Special relativity: a spherical blast in (r), (r, theta) and 3D Cartesian',
    criterion: 'p = 100 inside r = 0.1 in gas at rho 1, p 0.01, to t = 0.2: the shell (the density’s peak) at the same radius in a 1D spherical run (512 cells in r from 0.005 to 0.505), a 2D (r, theta) run (256^2) and a 3D Cartesian one (128^3, radial average), to 2 Cartesian cells; the 2D run’s shell at one radius on every ray to half a cell; no cell above the speed limit (W = 50). (The center empties to 1e-7 of the density, and its gas reaches the limit in all three: their floored counts are reported, not judged)',
    async run(gpu) {
      const blast = (r: number) => at(1, r < 0.1 ? 100 : 0.01);
      const peakAt = (r: number[], rho: number[]) => r[rho.indexOf(Math.max(...rho))];
      const r1 = await withSim(gpu, sphProblem('sr-sph-blast', 0.2, 0.005, 0.5, (r) => blast(r)), 512, { ...SR, ndim: 1 }, async (sim) => {
        await sim.runToEnd();
        const q = await primsOf(sim);
        const d = await sim.diagnostics();
        return { r: peakAt(q.map((_, i) => 0.005 + (i + 0.5) * (0.5 / 512)), q.map((c) => c.rho)), floored: d.floored, w: d.maxMach, pmin: Math.min(...q.map((c) => c.p)), rmin: Math.min(...q.map((c) => c.rho)) };
      });
      const r2 = await withSim(gpu, sphProblem('sr-sph-blast', 0.2, 0.005, 0.5, (r) => blast(r)), 256, { ...SR, ndim: 2 }, async (sim) => {
        await sim.runToEnd();
        const q = await primsOf(sim);
        const d = await sim.diagnostics();
        const rs: number[] = [];
        for (let j = 0; j < 256; j++) {
          const row = q.slice(j * 256, j * 256 + 256);
          rs.push(peakAt(row.map((_, i) => 0.005 + (i + 0.5) * (0.5 / 256)), row.map((c) => c.rho)));
        }
        return { r: rs.reduce((a, b) => a + b, 0) / rs.length, spread: Math.max(...rs) - Math.min(...rs), floored: d.floored, w: d.maxMach, pmin: Math.min(...q.map((c) => c.p)), rmin: Math.min(...q.map((c) => c.rho)) };
      });
      const n3 = 128;
      const r3o = await withSim(gpu, srProblem('sr-sph-blast-3d', 0.2, (x, y, z) => blast(Math.hypot(x, y, z))), n3, { ...SR, ndim: 3 }, async (sim) => {
        await sim.runToEnd();
        const q = await primsOf(sim);
        const nb = 64;
        const sum = new Float64Array(nb);
        const cnt = new Float64Array(nb);
        for (let k = 0; k < n3; k++)
          for (let j = 0; j < n3; j++)
            for (let i = 0; i < n3; i++) {
              const rr = Math.hypot((i + 0.5) / n3 - 0.5, (j + 0.5) / n3 - 0.5, (k + 0.5) / n3 - 0.5);
              const b = Math.floor(rr / (0.5 / nb));
              if (b < nb) {
                sum[b] += q[(k * n3 + j) * n3 + i].rho;
                cnt[b]++;
              }
            }
        const prof = Array.from(sum, (v, b) => (cnt[b] ? v / cnt[b] : 0));
        const d = await sim.diagnostics();
        return { r: peakAt(prof.map((_, b) => (b + 0.5) * (0.5 / nb)), prof), floored: d.floored, w: d.maxMach };
      });
      const dx3 = 1 / n3;
      const r3 = r3o.r;
      return {
        pass: Math.abs(r1.r - r3) < 2 * dx3 && Math.abs(r2.r - r3) < 2 * dx3 && Math.abs(r1.r - r2.r) < 2 * dx3 && r2.spread <= 0.5 * (0.5 / 256) + 1e-9 && Math.max(r1.w, r2.w, r3o.w) <= 50.1,
        metrics: { shell_1d_spherical: r1.r, shell_2d_spherical: r2.r, shell_3d_cartesian: r3, shell_2d_spread_over_rays: r2.spread, floored_1d: r1.floored, floored_2d: r2.floored, floored_3d: r3o.floored, max_lorentz_1d: r1.w, max_lorentz_2d: r2.w, max_lorentz_3d: r3o.w, min_p_1d: r1.pmin, min_rho_1d: r1.rmin, min_p_2d: r2.pmin, min_rho_2d: r2.rmin },
      };
    },
  },
  {
    id: 'sr-jet-axisymmetric',
    name: 'Special relativity: the axisymmetric jet (preset)',
    criterion: 'The sr-jet-axisymmetric preset on 256^2 cells to t = 1: the head of the beam (the furthest cell on the axis holding the beam’s gas, the passive scalar above 1/2) advances at the speed of one-dimensional momentum balance, beta_j / (1 + 1 / sqrt(eta h_b W^2 / h_a)) for these densities (0.42), to 15%; the beam keeps W = 7 to 1% just past the nozzle; no cell above the speed limit',
    async run(gpu) {
      const pr = problemById('sr-jet-axisymmetric');
      const n = 256;
      return withSim(gpu, pr, n, { relativity: 'special', limiter: 'mc', cfl: 0.4, ndim: 2, tEnd: 1 }, async (sim) => {
        const steps = await sim.runToEnd();
        const { u1, u2 } = await sim.readState();
        const q = await primsOf(sim);
        const d = await sim.diagnostics();
        const dx = 1 / n;
        let head = -0.5;
        for (let j = 0; j < n; j++) if (u2[4 * (j * n) + 2] / u1[4 * (j * n)] > 0.5) head = (j + 0.5) * dx - 0.5;
        // The 1D estimate: h = 1 + Gamma / (Gamma - 1) p / rho in the beam and around it.
        const G = 5 / 3;
        const hb = 1 + (G / (G - 1)) * 0.0006 / 0.01;
        const ha = 1 + (G / (G - 1)) * 0.0006;
        const vj = 0.989743318611;
        const W = 1 / Math.sqrt(1 - vj * vj);
        const vh = vj / (1 + 1 / Math.sqrt((0.01 * hb * W * W) / ha));
        const speed = (head + 0.48) / 1;
        const jn = Math.floor((-0.48 + 0.5) / dx) + 3;
        const Wb = Math.sqrt(1 + q[jn * n].u[1] ** 2);
        return {
          pass: Math.abs(speed / vh - 1) < 0.15 && Math.abs(Wb / W - 1) < 0.01 && d.maxMach <= 50.1,
          metrics: { head_speed: speed, momentum_balance_speed: vh, beam_lorentz: Wb, max_lorentz: d.maxMach, steps },
        };
      });
    },
  },
  {
    id: 'sr-jet-breakout-cooling',
    name: 'Special relativity: the jet breaking out of a star with a cooling cocoon and three species (preset)',
    criterion: 'The sr-jet-breakout-cooling preset and the standard one on 256^2 (r, theta) cells to t = 3.5: the species jet, star and medium sum to 1 within 1e-5 and lie in [-1e-4, 1 + 1e-4] at every cell; the medium’s species mass (X D over the cells’ volumes) kept to 1e-4 (none has reached the outer boundary), the star’s to 1e-3 (star gas the cocoon pushes into the nozzle’s held cells leaves the grid there: 1.7e-4 with the cooling off, 4e-4 with it); the jet’s gas (the passive scalar above 1/2) out of the star within 10 degrees of both poles (taken over the cone: the cocoon is turbulent, and the reach on the axis alone varied from 1.1 to 2.7 with the cooling rate, not in order); the gas inside the star holding under 0.8 of the heat it has without cooling (the cocoon radiates; measured 0.68, 0.65 and 0.67 at rates of 0.03, 0.3 and 1); no cell above the speed limit; no cell at a floor (cooled shocked gas at Mach 20 lost its heat to the energy’s errors at its radiative shocks and reached the pressure floor, until the update took the carried entropy there where the recovery gave less: hydro/advance.wgsl sr_advance)',
    async run(gpu) {
      const n = 256;
      const over = { relativity: 'special' as const, limiter: 'mc' as const, cfl: 0.4, ndim: 2 as const, tEnd: 3.5 };
      // Heat (proper internal energy e, weighed by W for the lab volume) inside the star, outside the nozzle.
      const heatIn = (sim: Sim, u1: Float32Array, u2: Float32Array) => {
        const g = sphGrid(sim.cfg);
        let h = 0;
        for (let j = 0; j < n; j++)
          for (let i = 0; i < n; i++) {
            const r = g.r(i);
            if (r < 0.1 || r > 1) continue;
            const q = j * n + i;
            const pr = closedForm({ D: u1[4 * q], S: [u1[4 * q + 1], u1[4 * q + 2], u1[4 * q + 3]], tau: u2[4 * q] }, u2[4 * q + 1], 4 / 3);
            h += u2[4 * q + 1] * Math.sqrt(1 + pr.u[0] ** 2 + pr.u[1] ** 2 + pr.u[2] ** 2) * g.volume(i, j);
          }
        return h;
      };
      // The jet's reach: the outermost cell within 10 degrees of a pole (north: theta near 0) holding its gas.
      const reachOf = (sim: Sim, u1: Float32Array, u2: Float32Array, north: boolean) => {
        const g = sphGrid(sim.cfg);
        let r = 0;
        for (let j = 0; j < n; j++) {
          const th = ((j + 0.5) / n) * Math.PI;
          if ((north ? th : Math.PI - th) > Math.PI / 18) continue;
          for (let i = 0; i < n; i++) if (u2[4 * (j * n + i) + 2] / u1[4 * (j * n + i)] > 0.5) r = Math.max(r, g.r(i));
        }
        return r;
      };
      const plain = await withSim(gpu, problemById('sr-jet-breakout'), n, over, async (sim) => {
        await sim.runToEnd();
        const { u1, u2 } = await sim.readState();
        return heatIn(sim, u1, u2);
      });
      return withSim(gpu, problemById('sr-jet-breakout-cooling'), n, over, async (sim) => {
        const g = sphGrid(sim.cfg);
        const vol = (q: number) => g.volume(q % n, Math.floor(q / n));
        const mass = (X: Float32Array[], u1: Float32Array) => X.map((x) => x.reduce((t, v, q) => t + v * u1[4 * q] * vol(q), 0));
        const a = mass(await sim.readSpecies(), (await sim.readState()).u1);
        const steps = await sim.runToEnd();
        const { u1, u2 } = await sim.readState();
        const X = await sim.readSpecies();
        const b = mass(X, u1);
        let sum = 0;
        let lo = Infinity;
        let hi = -Infinity;
        for (let q = 0; q < X[0].length; q++) {
          sum = Math.max(sum, Math.abs(X[0][q] + X[1][q] + X[2][q] - 1));
          for (const x of X) {
            lo = Math.min(lo, x[q]);
            hi = Math.max(hi, x[q]);
          }
        }
        const d = await sim.diagnostics();
        const heat = heatIn(sim, u1, u2);
        const m = {
          sum_error: sum, min: lo, max: hi,
          star_mass_drift: Math.abs(b[1] / a[1] - 1), medium_mass_drift: Math.abs(b[2] / a[2] - 1), jet_mass_growth: b[0] / a[0],
          reach_north: reachOf(sim, u1, u2, true), reach_south: reachOf(sim, u1, u2, false),
          heat_in_star: heat, heat_in_star_without_cooling: plain, heat_ratio: heat / plain, max_lorentz: d.maxMach, floored: d.floored, steps,
        };
        return {
          pass: sum < 1e-5 && lo > -1e-4 && hi < 1 + 1e-4 && m.star_mass_drift < 1e-3 && m.medium_mass_drift < 1e-4 && m.jet_mass_growth > 1 && m.reach_north > 1 && m.reach_south > 1 && m.heat_ratio < 0.8 && d.maxMach <= 50.1 && d.floored === 0,
          metrics: m,
        };
      });
    },
  },
  {
    id: 'sr-jet-breakout',
    name: 'Special relativity: the jet breaking out of a star (preset)',
    criterion: 'The sr-jet-breakout preset on 256^2 (r, theta) cells to t = 2: the jet’s gas (the passive scalar above 1/2) has left the star (r > 1) along both poles, the two jets’ reaches agree to 10% (not cell by cell: the cocoon is turbulent, and the last-bit differences of theta and pi - theta grow into different eddies; sr-sph-blast checks the smooth case, the same shell on every ray), and no cell is faster than the speed limit (W <= 50.1)',
    async run(gpu) {
      const pr = problemById('sr-jet-breakout');
      const n = 256;
      return withSim(gpu, pr, n, { relativity: 'special', limiter: 'mc', cfl: 0.4, ndim: 2, tEnd: 2 }, async (sim) => {
        const steps = await sim.runToEnd();
        const { u1, u2 } = await sim.readState();
        const q = await primsOf(sim);
        const d = await sim.diagnostics();
        const box = pr.box;
        const rMin = pr.sphere!.rMin;
        const dl = Math.log((rMin + box) / rMin) / n;
        const rOf = (i: number) => rMin * Math.exp((i + 0.5) * dl);
        // The jet's reach along each pole: the outermost cell of the first theta row (and the last) holding its gas.
        const reach = (j: number) => {
          let r = 0;
          for (let i = 0; i < n; i++) if (u2[4 * (j * n + i) + 2] / u1[4 * (j * n + i)] > 0.5) r = rOf(i);
          return r;
        };
        let big = 0;
        let asym = 0;
        for (let j = 0; j < n; j++)
          for (let i = 0; i < n; i++) {
            const a = q[j * n + i].rho;
            big = Math.max(big, a);
            asym = Math.max(asym, Math.abs(a - q[(n - 1 - j) * n + i].rho));
          }
        const north = reach(0);
        const south = reach(n - 1);
        return {
          pass: north > 1 && south > 1 && Math.abs(north / south - 1) < 0.1 && d.maxMach <= 50.1,
          metrics: { reach_north: north, reach_south: south, hemisphere_asymmetry: asym / big, max_lorentz: d.maxMach, floored: d.floored, steps },
        };
      });
    },
  },
  {
    id: 'sr-sph-amr-blast',
    name: 'Special relativity: a spherical blast on blocks',
    criterion: 'The blast of sr-sph-blast in 2D (r, theta) on an adaptive mesh of 2 levels, 256^2 finest, to t = 0.2: along 64 rays the shell (the density’s peak) within a finest cell of the uniform 256^2 grid’s mean radius, the rays within a finest cell of each other; D conserved to 1e-6 (none leaves by then); no cell faster than the speed limit; the mesh rebuilt as the shell moves',
    async run(gpu) {
      const blast = (r: number) => at(1, r < 0.1 ? 100 : 0.01);
      const pr = sphProblem('sr-sph-amr-blast', 0.2, 0.005, 0.5, (r) => blast(r));
      const n = 256;
      const dxf = 0.5 / n;
      const uni = await withSim(gpu, pr, n, { ...SR, riemann: 'hllc', ndim: 2 }, async (sim) => {
        await sim.runToEnd();
        const q = await primsOf(sim);
        let sum = 0;
        for (let j = 0; j < n; j++) {
          let ip = 0;
          for (let i = 0; i < n; i++) if (q[j * n + i].rho > q[j * n + ip].rho) ip = i;
          sum += 0.005 + (ip + 0.5) * dxf;
        }
        return sum / n;
      });
      return withAmr(gpu, pr, n, { ...SR, riemann: 'hllc', ndim: 2, amrLevels: 2 }, async (sim) => {
        const total = async () => {
          const { c, cells } = await leafCells(sim);
          return cells.reduce((m, { g, i, j, q }) => m + c.u1[4 * q] * g.volume(i, j), 0);
        };
        const m0 = await total();
        const steps = await sim.runToEnd();
        const m1 = await total();
        const d = await sim.diagnostics();
        const { c, cells } = await leafCells(sim);
        const radii: number[] = [];
        for (let k = 0; k < 64; k++) {
          const th = ((k + 0.5) / 64) * Math.PI + 1e-7;
          const ray = cells.filter(({ g, j }) => g.thetaFace(j) <= th && th < g.thetaFace(j + 1));
          let best = ray[0];
          for (const cell of ray) {
            const rho = (x: typeof cell) => closedForm({ D: c.u1[4 * x.q], S: [c.u1[4 * x.q + 1], c.u1[4 * x.q + 2], c.u1[4 * x.q + 3]], tau: c.u2[4 * x.q] }, c.u2[4 * x.q + 1], G53).rho;
            if (rho(cell) > rho(best)) best = cell;
          }
          radii.push(best.g.r(best.i));
        }
        const mean = radii.reduce((a, b) => a + b, 0) / radii.length;
        const spread = Math.max(...radii) - Math.min(...radii);
        const dm = Math.abs(m1 / m0 - 1);
        return {
          pass: Math.abs(mean - uni) <= dxf && spread <= dxf + 1e-9 && dm < 1e-6 && d.maxMach <= 50.1 && sim.regrids >= 1,
          metrics: { shell_blocks: mean, shell_uniform: uni, difference_finest_cells: (mean - uni) / dxf, spread_finest_cells: spread / dxf, D_drift: dm, max_lorentz: d.maxMach, regrids: sim.regrids, steps },
        };
      });
    },
  },
  {
    id: 'sr-jet-breakout-amr',
    name: 'Special relativity: the jet breaking out of a star, on blocks',
    criterion: 'The sr-jet-breakout preset on an adaptive mesh of 2 levels, 512^2 finest (logarithmic in r), to t = 2: the jet’s gas (the passive scalar above 1/2) has left the star along both poles, the two reaches within 25% of each other (measured 9%: the cocoon is turbulent, and the two hemispheres’ eddies differ, more on blocks, whose re-meshes follow each), no cell faster than the speed limit',
    async run(gpu) {
      const pr = problemById('sr-jet-breakout');
      return withAmr(gpu, pr, 512, { relativity: 'special', limiter: 'mc', cfl: 0.4, ndim: 2, amrLevels: 2, tEnd: 2 }, async (sim) => {
        const steps = await sim.runToEnd();
        const d = await sim.diagnostics();
        const { c, cells } = await leafCells(sim);
        let north = 0;
        let south = 0;
        for (const { g, i, j, q } of cells) {
          if (c.u2[4 * q + 2] / c.u1[4 * q] <= 0.5) continue;
          if (g.thetaFace(j) === 0) north = Math.max(north, g.r(i));
          if (Math.abs(g.thetaFace(j + 1) - Math.PI) < 1e-9) south = Math.max(south, g.r(i));
        }
        return {
          pass: north > 1 && south > 1 && Math.abs(north / south - 1) < 0.25 && d.maxMach <= 50.1,
          metrics: { reach_north: north, reach_south: south, max_lorentz: d.maxMach, leaf_blocks: sim.tree.stats().leaves, regrids: sim.regrids, floored: d.floored, steps },
        };
      });
    },
  },
  {
    id: 'sr-wall',
    name: 'Special relativity: a blast wave reflected off walls',
    criterion: 'The first blast wave between reflecting walls, 512 cells, to t = 1.0 (the shock reflects at t = 0.6): D and tau conserved to 1e-5 (none through the walls); no floored cells',
    async run(gpu) {
      const pr = srProblem('sr-wall', 1.0, tubeInit(BLAST1.L, BLAST1.R), 'reflect');
      return withSim(gpu, pr, 512, { ...SR, ndim: 1 }, async (sim) => {
        const a = await totals(sim);
        const steps = await sim.runToEnd();
        const b = await totals(sim);
        const d = await sim.diagnostics();
        const dD = Math.abs(b[0] / a[0] - 1);
        const dT = Math.abs(b[4] / a[4] - 1);
        return { pass: dD < 1e-5 && dT < 1e-5 && d.floored === 0, metrics: { D: dD, tau: dT, floored: d.floored, max_lorentz: d.maxMach, steps } };
      });
    },
  },
  {
    id: 'sr-wall-obstacle',
    name: 'Special relativity: a blast wave reflected off an obstacle',
    criterion: 'The first blast wave in a 1D box with reflecting walls and a solid slab (0.2 < x < 0.3) in its way, 512 cells, to t = 1.0 (the shock meets the slab at t = 0.24 and the wall behind it never feels it); the same blast in a 2D box (128^2, p = 100 inside radius 0.1) with a solid square, to t = 0.4: D and tau of the gas cells conserved to 1e-5 (none through the obstacle or the walls), the slab’s cells and the gas shut off behind it unchanged (1D: density within 1e-6 of 1), no floored cell',
    async run(gpu) {
      const metrics: Record<string, number> = {};
      let pass = true;
      // 1D: the slab; the gas right of it is a closed pocket that the blast never reaches.
      const slab = (x: number) => x > 0.2 && x < 0.3;
      const one = srProblem('sr-wall-obstacle-1d', 1.0, (x) => ({ ...(x < 0 ? at(BLAST1.L.rho, BLAST1.L.p) : at(BLAST1.R.rho, BLAST1.R.p)), ...(slab(x) ? { solid: true } : {}) }), 'reflect');
      await withSim(gpu, one, 512, { ...SR, ndim: 1 }, async (sim) => {
        const a = await totals(sim, true);
        const start = await sim.readState();
        await sim.runToEnd();
        const b = await totals(sim, true);
        const d = await sim.diagnostics();
        const q = await primsOf(sim);
        const { u1, u2 } = await sim.readState();
        let solidCells = 0;
        let pocket = 0;
        let slabD = 0;
        q.forEach((c, i) => {
          const x = (i + 0.5) / 512 - 0.5;
          if (u2[4 * i + 3] > 0.5) {
            solidCells++;
            slabD = Math.max(slabD, Math.abs(u1[4 * i] - start.u1[4 * i]));
          } else if (x > 0.3) pocket = Math.max(pocket, Math.abs(c.rho - 1));
        });
        const dD = Math.abs(b[0] / a[0] - 1);
        const dT = Math.abs(b[4] / a[4] - 1);
        metrics.d1_D = dD;
        metrics.d1_tau = dT;
        metrics.d1_pocket_density = pocket;
        metrics.d1_solid_cells = solidCells;
        metrics.d1_floored = d.floored;
        pass &&= dD < 1e-5 && dT < 1e-5 && pocket < 1e-6 && solidCells > 40 && d.floored === 0 && slabD === 0;
      });
      // 2D: a square obstacle off center, a blast from the center in a closed box.
      const sq = (x: number, y: number) => Math.abs(x - 0.25) < 0.08 && Math.abs(y - 0.05) < 0.08;
      const two = srProblem('sr-wall-obstacle-2d', 0.4, (x, y) => ({ ...at(1, Math.hypot(x, y) < 0.1 ? 100 : 0.01), ...(sq(x, y) ? { solid: true } : {}) }), 'reflect');
      await withSim(gpu, two, 128, { ...SR, ndim: 2 }, async (sim) => {
        const a = await totals(sim, true);
        await sim.runToEnd();
        const b = await totals(sim, true);
        const d = await sim.diagnostics();
        const dD = Math.abs(b[0] / a[0] - 1);
        const dT = Math.abs(b[4] / a[4] - 1);
        metrics.d2_D = dD;
        metrics.d2_tau = dT;
        metrics.d2_floored = d.floored;
        metrics.d2_max_lorentz = d.maxMach;
        pass &&= dD < 1e-5 && dT < 1e-5 && d.floored === 0;
      });
      return { pass, metrics };
    },
  },
  {
    id: 'sr-wave',
    name: 'Special relativity: the isentropic simple wave (Zhang & MacFadyen 2006)',
    criterion: 'rho = 1 + ((x/0.3)^2 - 1)^4 for |x| < 0.3, p = 100 rho^(5/3), v from the Riemann invariant (0 where rho = 1), gamma = 5/3, -0.35 < x < 1, t = 0.8, at 128, 256, 512 and 1024 cells: the exact density by characteristics (no shock has formed); the L1 error falls at second order between 256 and 1024 (rate > 1.8) and is under 2e-3 at 1024',
    async run(gpu) {
      const G = G53;
      const K = 100;
      const L = 0.3;
      const sg = Math.sqrt(G - 1);
      const g = (c: number) => Math.log((sg + c) / (sg - c)) / sg;
      const state = (rho: number) => {
        const p = K * rho ** G;
        const h = 1 + (G / (G - 1)) * (p / rho);
        const c = Math.sqrt((G * p) / (rho * h));
        return { p, c };
      };
      const c0 = state(1).c;
      const rho0 = (x: number) => (Math.abs(x) < L ? 1 + ((x / L) ** 2 - 1) ** 4 : 1);
      const v0 = (x: number) => {
        const { c } = state(rho0(x));
        return Math.tanh(g(c) - g(c0));
      };
      // The characteristic speed of the profile at x0: (v + c) / (1 + v c).
      const lam = (x0: number) => {
        const v = v0(x0);
        const { c } = state(rho0(x0));
        return (v + c) / (1 + v * c);
      };
      const tEnd = 0.8;
      // x = x0 + lam(x0) t is monotonic in x0 (checked below): invert by bisection.
      const exact = (x: number) => {
        let lo = -1;
        let hi = 1.5;
        for (let i = 0; i < 80; i++) {
          const mid = 0.5 * (lo + hi);
          if (mid + lam(mid) * tEnd < x) lo = mid;
          else hi = mid;
        }
        return rho0(0.5 * (lo + hi));
      };
      let mono = true;
      for (let i = 0, prev = -Infinity; i <= 2000; i++) {
        const x0 = -0.5 + i / 2000;
        const xt = x0 + lam(x0) * tEnd;
        if (xt <= prev) mono = false;
        prev = xt;
      }
      const shift = 0.325; // the domain's center
      const metrics: Record<string, number> = { characteristics_monotonic: mono ? 1 : 0 };
      const errs: number[] = [];
      for (const n of [128, 256, 512, 1024]) {
        const pr = { ...srProblem('sr-wave', tEnd, (x) => {
          const xp = x + shift;
          const rho = rho0(xp);
          return at(rho, state(rho).p, v0(xp));
        }), box: 1.35 } as Problem;
        const err = await withSim(gpu, pr, n, { ...SR, ndim: 1 }, async (sim) => {
          await sim.runToEnd();
          const q = await primsOf(sim);
          const d = await sim.diagnostics();
          let s = 0;
          q.forEach((c, i) => (s += Math.abs(c.rho - exact((i + 0.5) * (1.35 / n) - 0.35))));
          metrics[`floored_${n}`] = d.floored;
          return s / n;
        });
        metrics[`l1_${n}`] = err;
        errs.push(err);
      }
      const r1 = Math.log2(errs[1] / errs[2]);
      const r2 = Math.log2(errs[2] / errs[3]);
      metrics.rate_256_512 = r1;
      metrics.rate_512_1024 = r2;
      return { pass: mono && r1 > 1.8 && r2 > 1.8 && errs[3] < 2e-3, metrics };
    },
  },
  {
    id: 'sr-species',
    name: 'Special relativity: species carried at 0.9, on the uniform grid and on blocks',
    criterion: 'Two species, a pulse and the rest, in hot gas (p = 1, so h near 3.5; a velocity taken as S / D would carry them 3.5 times too far) moving at 0.9 once round a periodic 1D box of 128 cells: the pulse L1 < 3e-3 of the start and within 1e-3 of the passive scalar carrying the same profile; the 2D blast (sr-blast-2d, 256^2, and on two levels at 256^2 finest) with a third species in a ring: on both, each species keeps its mass (summed X D) to 1e-5, the fractions sum to 1 within 1e-5 and lie in [-1e-4, 1 + 1e-4]',
    async run(gpu) {
      const m: Record<string, number> = {};
      let pass = true;
      const prof = (x: number) => 0.5 + 0.4 * Math.sin(2 * Math.PI * x);
      const tube: Problem = { ...srProblem('sr-species-1d', 1 / 0.9, (x) => ({ ...at(1, 1, 0.9), s: prof(x), X: [prof(x), 1 - prof(x)] }), 'periodic'), species: ['a', 'b'] };
      await withSim(gpu, tube, 128, { ...SR, ndim: 1 }, async (sim) => {
        await sim.runToEnd();
        const X = await sim.readSpecies();
        const { u1, u2 } = await sim.readState();
        let l1 = 0;
        let vs = 0;
        for (let i = 0; i < 128; i++) {
          l1 += Math.abs(X[0][i] - prof((i + 0.5) / 128 - 0.5)) / 128;
          vs = Math.max(vs, Math.abs(X[0][i] - u2[4 * i + 2] / u1[4 * i]));
        }
        Object.assign(m, { tube_l1: l1, tube_vs_scalar: vs });
        pass &&= l1 < 3e-3 && vs < 1e-3;
      });
      const base = problemById('sr-blast-2d');
      const blast: Problem = {
        ...base, id: 'sr-species-blast', species: ['a', 'b', 'c'],
        init: (cells, eos, ndim, params) => {
          const f = base.init(cells, eos, ndim, params);
          return (x, y, z) => {
            const ring = 0.5 * (1 - Math.tanh((Math.abs(Math.hypot(x, y) - 0.25) - 0.05) / 0.01));
            return { ...f(x, y, z), X: [0.7 * (1 - ring), 0.3, 0.7 * ring] };
          };
        },
      };
      const judge = (tag: string, X0: Float32Array[], X1: Float32Array[], D0: (q: number) => number, D1: (q: number) => number, dv0: (q: number) => number, dv1: (q: number) => number) => {
        const mass = (X: Float32Array[], D: (q: number) => number, dv: (q: number) => number) => X.map((x) => x.reduce((t, v, q) => t + v * D(q) * dv(q), 0));
        const a = mass(X0, D0, dv0);
        const b = mass(X1, D1, dv1);
        let sum = 0;
        let lo = Infinity;
        let hi = -Infinity;
        for (let q = 0; q < X1[0].length; q++) {
          sum = Math.max(sum, Math.abs(X1[0][q] + X1[1][q] + X1[2][q] - 1));
          for (const x of X1) {
            lo = Math.min(lo, x[q]);
            hi = Math.max(hi, x[q]);
          }
        }
        const drift = Math.max(...b.map((v, i) => Math.abs(v / a[i] - 1)));
        Object.assign(m, { [`${tag}_sum_error`]: sum, [`${tag}_min`]: lo, [`${tag}_max`]: hi, [`${tag}_species_mass_drift`]: drift });
        pass &&= sum < 1e-5 && lo > -1e-4 && hi < 1 + 1e-4 && drift < 1e-5;
      };
      await withSim(gpu, blast, 256, { relativity: 'special', limiter: 'mc', cfl: 0.4, ndim: 2, tEnd: 0.3 }, async (sim) => {
        const s0 = await sim.readState();
        const X0 = await sim.readSpecies();
        await sim.runToEnd();
        const s1 = await sim.readState();
        judge('uniform', X0, await sim.readSpecies(), (q) => s0.u1[4 * q], (q) => s1.u1[4 * q], () => 1, () => 1);
      });
      await withAmr(gpu, blast, 256, { relativity: 'special', limiter: 'mc', cfl: 0.4, ndim: 2, amrLevels: 2, tEnd: 0.3 }, async (sim) => {
        const c0 = await sim.readLeaves();
        const X0 = await sim.readLeafSpecies();
        await sim.runToEnd();
        const c1 = await sim.readLeaves();
        const leaf = (c: typeof c0) => (q: number) => c.dx[q] * c.dx[q];
        judge('blocks', X0, await sim.readLeafSpecies(), (q) => c0.u1[4 * q], (q) => c1.u1[4 * q], leaf(c0), leaf(c1));
        m.blocks_levels = new Set(Array.from(c1.dx)).size;
      });
      pass &&= m.blocks_levels > 1;
      return { pass, metrics: m };
    },
  },
  {
    id: 'sr-cyl-rest',
    name: 'Special relativity: gas at rest in axisymmetric (R, z) coordinates',
    criterion: 'Uniform gas at rest (rho 1, p 1) in (R, z), 128^2 cells, 200 steps: the largest |u| stays below 1e-6 (the source p / R balances the radial faces’ weighed pressures)',
    async run(gpu) {
      return withSim(gpu, cylProblem('sr-cyl-rest', 1e9, () => at(1, 1)), 128, { ...SR, ndim: 2 }, async (sim) => {
        await stepN(sim, 200);
        const q = await primsOf(sim);
        const umax = Math.max(...q.map((c) => Math.hypot(...c.u)));
        return { pass: umax < 1e-6, metrics: { max_u: umax } };
      });
    },
  },
  {
    id: 'sr-cyl-blast',
    name: 'Special relativity: a spherical blast in (R, z), on the grid and on blocks',
    criterion: 'The blast of sr-sph-blast (p = 100 inside r = 0.1 in gas at rho 1, p 0.01, to t = 0.2) centered on the axis in (R, z), 512^2 over R in [0, 1] (z periodic; the shell stays clear of the boundaries), and on two levels at 512^2 finest: the shell (the peak of the density binned in r) within 2 cells of the 1D spherical run’s (512 cells in r from 0.005 to 0.505); the blocks’ shell within a cell of the grid’s; D conserved to 1e-5 on both; no cell above the speed limit',
    async run(gpu) {
      const blast = (r: number) => at(1, r < 0.1 ? 100 : 0.01);
      const n = 512;
      const dx = 1 / n;
      const r1 = await withSim(gpu, sphProblem('sr-sph-blast', 0.2, 0.005, 0.5, (r) => blast(r)), 512, { ...SR, ndim: 1 }, async (sim) => {
        await sim.runToEnd();
        const q = await primsOf(sim);
        const rho = q.map((c) => c.rho);
        return 0.005 + (rho.indexOf(Math.max(...rho)) + 0.5) * (0.5 / 512);
      });
      const pr = cylProblem('sr-cyl-blast', 0.2, (R, z) => blast(Math.hypot(R, z)));
      const m: Record<string, number> = { shell_1d_spherical: r1 };
      await withSim(gpu, pr, n, { ...SR, ndim: 2 }, async (sim) => {
        const a = await cylTotals(sim);
        await sim.runToEnd();
        const b = await cylTotals(sim);
        const q = await primsOf(sim);
        const Rs = q.map((_, k) => ((k % n) + 0.5) * dx);
        const zs = q.map((_, k) => (Math.floor(k / n) + 0.5) * dx - 0.5);
        const d = await sim.diagnostics();
        Object.assign(m, { shell_grid: shellOf(Rs, zs, q.map((c) => c.rho), dx, 0.45), grid_D_drift: Math.abs(b[0] / a[0] - 1), grid_max_lorentz: d.maxMach });
      });
      await withAmr(gpu, pr, n, { ...SR, ndim: 2, amrLevels: 2 }, async (sim) => {
        const tot = (c: LeafCells) => { let t = 0; for (let q = 0; q < c.count; q++) t += c.u1[4 * q] * c.x[q] * c.dx[q] * c.dx[q]; return t; };
        const c0 = await sim.readLeaves();
        await sim.runToEnd();
        const c1 = await sim.readLeaves();
        const d = await sim.diagnostics();
        Object.assign(m, { shell_blocks: shellOf(c1.x, c1.y, leafRho(c1), dx, 0.45), blocks_D_drift: Math.abs(tot(c1) / tot(c0) - 1), blocks_max_lorentz: d.maxMach, blocks_levels: new Set(Array.from(c1.dx)).size });
      });
      const pass = Math.abs(m.shell_grid - r1) < 2 * dx && Math.abs(m.shell_blocks - m.shell_grid) <= dx + 1e-9 && m.grid_D_drift < 1e-5 && m.blocks_D_drift < 1e-5 && Math.max(m.grid_max_lorentz, m.blocks_max_lorentz) <= 50.1 && m.blocks_levels > 1;
      return { pass, metrics: m };
    },
  },
  {
    id: 'sr-cyl-swirl',
    name: 'Special relativity: a swirl at v_phi up to 0.9 in (R, z), conserved',
    criterion: 'Gas rotating at v_phi = 0.9 sin^2(pi R) (W up to 2.3), varying along z, between the axis and a wall at R = 1, z periodic, 128^2, 300 steps: D, the angular momentum R S_phi and tau summed over the rings each to 1e-5; no floored cells',
    async run(gpu) {
      const pr = cylProblem('sr-cyl-swirl', 1e9, (R, z) => at(1 + 0.3 * Math.cos(2 * Math.PI * z), 1, 0, 0, 0.9 * Math.sin(Math.PI * Math.min(R, 1)) ** 2), true);
      return withSim(gpu, pr, 128, { ...SR, ndim: 2 }, async (sim) => {
        const a = await cylTotals(sim);
        await stepN(sim, 300);
        const b = await cylTotals(sim);
        const d = await sim.diagnostics();
        const drift = a.map((x, k) => Math.abs(b[k] / x - 1));
        return { pass: Math.max(...drift) < 1e-5 && d.floored === 0, metrics: { D: drift[0], angular_momentum: drift[1], tau: drift[2], floored: d.floored, max_lorentz: d.maxMach, t: d.t } };
      });
    },
  },
  {
    id: 'sr-cyl-balance',
    name: 'Special relativity: a rotating column in balance in (R, z)',
    criterion: 'rho 1, p = 1 + 2 R^2, and u_phi = 2 R / sqrt(h) (so that dp/dR = S_phi v_phi / R; v_phi 0.57 at the wall, W 1.2), between the axis and a wall at R = 1, z periodic, 128^2, to t = 1: the largest |u_R| stays below 1e-3 and u_phi within 1e-3 of its start, inside R = 0.9 (without the S_phi v_phi term the gas falls toward the axis at u_phi^2 / R)',
    async run(gpu) {
      const G = G53;
      const uphi = (R: number) => 2 * R / Math.sqrt(1 + (G / (G - 1)) * (1 + 2 * R * R));
      const pr = cylProblem('sr-cyl-balance', 1, (R) => { const u = uphi(R); return at(1, 1 + 2 * R * R, 0, 0, u / Math.sqrt(1 + u * u)); }, true);
      return withSim(gpu, pr, 128, { ...SR, ndim: 2 }, async (sim) => {
        await sim.runToEnd();
        const q = await primsOf(sim);
        let ur = 0;
        let dphi = 0;
        q.forEach((c, k) => {
          const R = ((k % 128) + 0.5) / 128;
          if (R > 0.9) return;
          ur = Math.max(ur, Math.abs(c.u[0]));
          dphi = Math.max(dphi, Math.abs(c.u[2] - uphi(R)));
        });
        const d = await sim.diagnostics();
        return { pass: ur < 1e-3 && dphi < 1e-3 && d.floored === 0, metrics: { max_u_R: ur, max_u_phi_change: dphi, t: d.t, floored: d.floored } };
      });
    },
  },
];
