// Special-relativistic MHD on the GPU (docs/numerics.md section 31; mhd/rel.wgsl): the
// first shock tube of Balsara (2001) against the float64 step on a line
// (reference/srmhd_1d.ts), an exact Alfven wave of large amplitude at second order, and a
// relativistic Orszag-Tang vortex for conservation and the field's divergence.
// Registered through validation/frames.ts.
import { OUTFLOW, REFLECT } from '../problems/boundaries';
import { all, PERIODIC, type Prim, type Problem } from '../problems/types';
import { FLAT } from '../reference/gr_metric';
import { primToCons, recover, type GrPrim } from '../reference/grmhd';
import { alfvenWave, balsara1, runSrmhd1d } from '../reference/srmhd_1d';
import type { Sim, SimConfig } from '../sim';
import { withAmr, withSim, type TestDef } from './tests';

type Face = (axis: number, x: number, y: number, z: number) => number;

/** A relativistic magnetized problem in a unit box centered on the origin. */
const relProblem = (id: string, tEnd: number, gamma: number, init: (x: number, y: number, z: number) => Prim, face: Face, periodic = false): Problem =>
  ({
    id, label: id, blurb: '', eos: 'ideal', eosParams: { gamma }, bcLo: all(periodic ? PERIODIC : OUTFLOW), bcHi: all(periodic ? PERIODIC : OUTFLOW),
    gravity: 'off', G: 0, box: 1, tEnd, supports2d: true, supports1d: true,
    mhd: { face: () => face },
    init: () => init,
  }) as Problem;

/** The refinement threshold of srmhd-amr-alfven's second run. */
const REFINE = 0.06;

const REL: Partial<SimConfig> = { relativity: 'special', riemann: 'hll', limiter: 'mc', cfl: 0.4, rhoFloor: 1e-10, pFloor: 1e-12 };
/** The solver the tests here run with: HLLE, or HLLD ('hllc') while srmhd-hlld reruns them. */
let RIEMANN: SimConfig['riemann'] = 'hll';
const ref1d = (): 'hlle' | 'hlld' => (RIEMANN === 'hll' ? 'hlle' : 'hlld');

/** A cell's setup state from the reference's primitives (v = u / W). */
function cellOf(q: GrPrim, s = 0): Prim {
  const W = Math.sqrt(1 + q.u[0] ** 2 + q.u[1] ** 2 + q.u[2] ** 2);
  return { rho: q.rho, vx: q.u[0] / W, vy: q.u[1] / W, vz: q.u[2] / W, p: q.p, s };
}

/** Every cell's primitives, recovered in float64 from the stored state and the mean of its faces. */
async function primsOf(sim: Sim): Promise<GrPrim[]> {
  const { u1, u2 } = await sim.readState();
  const f = await sim.mhd!.readFaces(sim.cur);
  const { n, ny, nz } = sim;
  const fx = n + 1;
  // (A periodic axis's upper face is cell 0's lower one: mhd/bcell.wgsl.)
  const per = [0, 1, 2].map((ax) => sim.cfg.bcLo[ax] === PERIODIC);
  const texel = (i: number, j: number, k: number) => 4 * ((k * (ny + 1) + j) * fx + i);
  const up = (i: number, m: number, ax: number) => (per[ax] && i + 1 >= m ? 0 : i + 1);
  const out: GrPrim[] = [];
  for (let k = 0; k < nz; k++)
    for (let j = 0; j < ny; j++)
      for (let i = 0; i < n; i++) {
        const o = 4 * ((k * ny + j) * n + i);
        const B: [number, number, number] = [
          0.5 * (f[texel(i, j, k)] + f[texel(up(i, n, 0), j, k)]),
          ny === 1 ? f[texel(i, j, k) + 1] : 0.5 * (f[texel(i, j, k) + 1] + f[texel(i, up(j, ny, 1), k) + 1]),
          nz === 1 ? f[texel(i, j, k) + 2] : 0.5 * (f[texel(i, j, k) + 2] + f[texel(i, j, up(k, nz, 2)) + 2]),
        ];
        const r = recover({ D: u1[o], S: [u1[o + 1], u1[o + 2], u1[o + 3]], E: u2[o], B }, FLAT, sim.cfg.eosParams.gamma);
        out.push({ rho: r.rho, u: r.u, p: r.p, B });
      }
  return out;
}

/**
 * A z-pinch moving along its axis, in (R, z): in its rest frame B_phi = k R held by the pressure
 * p0 - k^2 R^2, with a uniform B_z; seen moving at v along z the gas has that pressure, the
 * field W k R about the axis and the same B_z, and is in balance still. After t = 0.3 over
 * R < 0.6 (the open edge at R = 1 has not been heard from): the mean changes of the pressure and
 * of B_phi as shares of their own sizes, and the largest radial u.
 */
async function pinchRun(gpu: Parameters<TestDef['run']>[0], n: number, v = 0.5) {
  const k = 0.8;
  const W = 1 / Math.sqrt(1 - v * v);
  const gamma = 5 / 3;
  const pOf = (R: number) => 1 - k * k * R * R;
  const pr = {
    ...relProblem('srmhd-rz-pinch', 0.3, gamma, (R) => ({ rho: 1, vx: 0, vy: v, vz: 0, p: pOf(R), s: 0 }), (axis, R) => (axis === 0 ? 0 : axis === 1 ? 0.5 : W * k * R)),
    geometry: 'cylindrical', bcLo: [REFLECT, PERIODIC, PERIODIC], bcHi: [OUTFLOW, PERIODIC, PERIODIC],
  } as Problem;
  return withSim(gpu, pr, n, { ...REL, riemann: RIEMANN, ndim: 2 }, async (sim) => {
    const steps = await sim.runToEnd();
    const q = await primsOf(sim);
    const d = await sim.diagnostics();
    let dp = 0;
    let db = 0;
    let cnt = 0;
    let ur = 0;
    for (let j = 0; j < n; j++)
      for (let i = 0; i < n; i++) {
        const R = (i + 0.5) / n;
        if (R > 0.6) continue;
        const c = q[j * n + i];
        dp += R * Math.abs(c.p / pOf(R) - 1);
        db += R * Math.abs(c.B[2] / (W * k * R) - 1);
        cnt += R;
        ur = Math.max(ur, Math.abs(c.u[0]));
      }
    return { p: dp / cnt, b: db / cnt, ur, steps, floored: d.floored, divB: d.magnetic!.divB };
  });
}

export const RELMHD_TESTS: TestDef[] = [
  {
    id: 'srmhd-rz-pinch',
    name: 'Relativistic MHD in (R, z): a z-pinch moving along its axis',
    criterion: 'Axisymmetric (R, z): a pinch in balance between its pressure and the hoop stress of its field about the axis (B_phi = 0.8 R in its rest frame, p = 1 - 0.64 R^2, with a uniform B_z = 0.5), moving at 0.5 c along z, where its field about the axis is W times stronger and an electric field stands beside it. To t = 0.3: over R < 0.6 the pressure and B_phi keep to their start within 0.1% in the mean at 128 cells, B_phi\'s error falling at least 3 times from 64 (measured 3.8; the pressure\'s, 7e-7 at 128, is near float32\'s rounding over the run: 3.9, 2.9 and 1.8 times less from 32 to 256 cells on Apple metal-3); the radial u below 1e-3; no floors',
    async run(gpu) {
      const lo = await pinchRun(gpu, 64);
      const hi = await pinchRun(gpu, 128);
      return {
        pass: hi.p < 1e-3 && hi.b < 1e-3 && lo.b / hi.b > 3 && hi.ur < 1e-3 && hi.floored === 0 && hi.divB < 1e-5,
        metrics: { pressure_128: hi.p, pressure_64: lo.p, pressure_ratio: lo.p / hi.p, bphi_128: hi.b, bphi_64: lo.b, ratio: lo.b / hi.b, u_r_128: hi.ur, u_r_64: lo.ur, divB: hi.divB, steps_128: hi.steps, floored: hi.floored },
      };
    },
  },
  {
    id: 'srmhd-balsara-1',
    name: 'Relativistic MHD: the first Balsara shock tube along x and y',
    criterion: 'The relativistic Brio-Wu tube (gamma 2; rho, p = 1, 1 against 0.125, 0.1; B_n = 0.5, B_t = 1 reversing), 256 cells in 2D to t = 0.4, HLLE: the density within 2e-3 (L1) of the float64 step on a line at the same resolution and within 0.01 of it at eight times the resolution, along either axis; no cell floored',
    async run(gpu) {
      const n = 256;
      const ref = runSrmhd1d(n, 1 / n, 0.4, (i) => balsara1((i + 0.5) / n - 0.5), { gamma: 2, riemann: ref1d() });
      const fine = runSrmhd1d(8 * n, 1 / (8 * n), 0.4, (i) => balsara1((i + 0.5) / (8 * n) - 0.5), { gamma: 2 });
      const m: Record<string, number> = {};
      let ok = true;
      for (const axis of [0, 1]) {
        const s = (x: number, y: number) => (axis === 0 ? x : y);
        const pr = relProblem(`srmhd-balsara-${axis}`, 0.4, 2, (x, y) => cellOf(balsara1(s(x, y)), s(x, y) < 0 ? 1 : 0),
          (a, x, y) => (a === axis ? 0.5 : a === 1 - axis ? (s(x, y) < 0 ? 1 : -1) * (axis === 0 ? 1 : -1) : 0));
        const r = await withSim(gpu, pr, n, { ...REL, riemann: RIEMANN, ndim: 2 }, async (sim) => {
          const steps = await sim.runToEnd();
          const q = await primsOf(sim);
          const d = await sim.diagnostics();
          const mag = await sim.magnetic();
          const row = Array.from({ length: n }, (_, i) => q[axis === 0 ? (n >> 1) * n + i : i * n + (n >> 1)]);
          let same = 0;
          let conv = 0;
          for (let i = 0; i < n; i++) {
            same += Math.abs(row[i].rho - ref.q[i].rho);
            let mean = 0;
            for (let j = 0; j < 8; j++) mean += fine.q[8 * i + j].rho;
            conv += Math.abs(row[i].rho - mean / 8);
          }
          return { same: same / n, conv: conv / n, steps, floored: d.floored, divB: mag?.divB ?? -1 };
        });
        m[`against_same_${'xy'[axis]}`] = r.same;
        m[`against_fine_${'xy'[axis]}`] = r.conv;
        m[`steps_${'xy'[axis]}`] = r.steps;
        m[`divB_${'xy'[axis]}`] = r.divB;
        m[`floored_${'xy'[axis]}`] = r.floored;
        ok &&= r.same < 2e-3 && r.conv < 0.01 && r.floored === 0 && r.divB < 1e-5;
      }
      m.reference_steps = ref.steps;
      return { pass: ok, metrics: m };
    },
  },
  {
    id: 'srmhd-alfven',
    name: 'Relativistic MHD: a circularly polarized Alfven wave of large amplitude',
    criterion: 'The exact wave of Del Zanna et al. (2007) with B_perp = B_0 = 1 in gas of rho = p = 1 (gamma 4/3; v_A = 0.38), along x in a periodic 2D box, for one period: the L1 error of the transverse field below 0.02 at 64 cells and falling by more than 3 from 32 (second order)',
    async run(gpu) {
      const g = 4 / 3;
      const w = alfvenWave({ rho: 1, p: 1, B0: 1, eta: 1, gamma: g });
      const t = 1 / w.vA;
      const run = (n: number) => {
        const pr = relProblem('srmhd-alfven', t, g, (x) => cellOf(w.at(x + 0.5, 0)), (a, x) => w.at(x + 0.5, 0).B[a], true);
        return withSim(gpu, pr, n, { ...REL, riemann: RIEMANN, ndim: 2 }, async (sim) => {
          const steps = await sim.runToEnd();
          const q = await primsOf(sim);
          const d = await sim.diagnostics();
          let e = 0;
          for (let i = 0; i < n; i++) {
            const x = w.at((i + 0.5) / n, t);
            const c = q[(n >> 1) * n + i];
            e += Math.abs(c.B[1] - x.B[1]) + Math.abs(c.B[2] - x.B[2]);
          }
          return { e: e / n, steps, floored: d.floored };
        });
      };
      const lo = await run(32);
      const hi = await run(64);
      const ref = (n: number) => {
        const r = runSrmhd1d(n, 1 / n, t, (i) => w.at((i + 0.5) / n, 0), { gamma: g, bc: 'periodic', riemann: ref1d() });
        let e = 0;
        for (let i = 0; i < n; i++) {
          const x = w.at((i + 0.5) / n, t);
          e += Math.abs(r.q[i].B[1] - x.B[1]) + Math.abs(r.q[i].B[2] - x.B[2]);
        }
        return e / n;
      };
      return {
        pass: hi.e < 0.02 && lo.e / hi.e > 3 && hi.floored === 0,
        metrics: { error_64: hi.e, error_32: lo.e, ratio: lo.e / hi.e, reference_64: ref(64), reference_32: ref(32), vA: w.vA, steps_64: hi.steps, floored: hi.floored },
      };
    },
  },
  {
    id: 'srmhd-amr-alfven',
    name: 'Relativistic MHD on refined blocks: the Alfven wave of large amplitude',
    criterion: 'The wave of srmhd-alfven on the block grid for one period, on blocks of 64 cells across the box left coarse, and with the refinement threshold lowered to 0.06 so that blocks are split to 128 cells and merged again as the wave passes: the L1 error of the transverse momentum over the leaf cells no more than 1.3 times the uniform grid\u2019s at 64 cells by the same measure, in both; no cell on a floor; the field\u2019s divergence at rounding; at least four re-meshes in the second run, part of it on the coarse level (fewer steps than a run at 128 cells throughout)',
    async run(gpu) {
      const g = 4 / 3;
      const w = alfvenWave({ rho: 1, p: 1, B0: 1, eta: 1, gamma: g });
      const t = 1 / w.vA;
      const pr = relProblem('srmhd-amr-alfven', t, g, (x) => cellOf(w.at(x + 0.5, 0)), (a, x) => w.at(x + 0.5, 0).B[a], true);
      const exact = (x: number) => primToCons(w.at(x + 0.5, t), FLAT, g).S;
      const uni = (n: number) =>
        withSim(gpu, pr, n, { ...REL, riemann: RIEMANN, ndim: 2 }, async (sim) => {
          await sim.runToEnd();
          const { u1 } = await sim.readState();
          let e = 0;
          for (let i = 0; i < n; i++) {
            const S = exact((i + 0.5) / n - 0.5);
            const o = 4 * ((n >> 1) * n + i);
            e += Math.abs(u1[o + 2] - S[1]) + Math.abs(u1[o + 3] - S[2]);
          }
          return e / n;
        });
      const u64 = await uni(64);
      const u32 = await uni(32);
      const blocks = (n: number, over: Partial<SimConfig>) => withAmr(gpu, pr, n, { ...REL, riemann: RIEMANN, ndim: 2, amrLevels: 1, ...over }, async (sim) => {
        const steps = await sim.runToEnd();
        const d = await sim.diagnostics();
        const c = await sim.readLeaves();
        let e = 0;
        let a = 0;
        let fine = Infinity;
        let coarse = 0;
        for (let q = 0; q < c.count; q++) {
          const S = exact(c.x[q]);
          const v = c.dx[q] ** 2;
          e += v * (Math.abs(c.u1[4 * q + 2] - S[1]) + Math.abs(c.u1[4 * q + 3] - S[2]));
          a += v;
          fine = Math.min(fine, c.dx[q]);
          coarse = Math.max(coarse, c.dx[q]);
        }
        return { e: e / a, steps, floored: d.floored, divB: d.magnetic?.divB ?? -1, fine, coarse, cells: c.count, regrids: sim.regrids };
      });
      // Left coarse (the wave is smooth), and split and merged where the indicator passes a low threshold.
      const flat = await blocks(128, {});
      const mixed = await blocks(128, { refineHi: REFINE, refineLo: REFINE / 4 });
      return {
        pass: flat.e < 1.3 * u64 && mixed.e < 1.3 * u64 && flat.floored === 0 && mixed.floored === 0 && flat.divB >= 0 && flat.divB < 1e-5 && mixed.divB >= 0 && mixed.divB < 1e-5 && mixed.regrids >= 4 && mixed.steps > flat.steps && mixed.steps < 2 * flat.steps,
        metrics: {
          error_blocks: flat.e, error_blocks_mixed: mixed.e, error_uniform_64: u64, error_uniform_32: u32, floored: flat.floored + mixed.floored, divB: flat.divB, divB_mixed: mixed.divB,
          finest_cell_mixed: mixed.fine, coarsest_cell_mixed: mixed.coarse, cells_mixed: mixed.cells, cells: flat.cells, regrids_mixed: mixed.regrids, steps: flat.steps, steps_mixed: mixed.steps,
        },
      };
    },
  },
  {
    id: 'srmhd-cooling',
    name: 'Relativistic MHD: optically thin cooling of magnetized gas moving at 0.9',
    criterion: 'Uniform periodic gas (rho 1, p 1, gamma 5/3) moving at 0.9 along x (W 2.29) through a uniform field (1, 0.5, 0.25), with Lambda = rho^2 T^(1/2), 32^2 to t = 1.2: the heat leaves evenly in the frame of the gas, so its proper internal energy follows the decay at rest over the proper time, T^(1/2) = 1 - t / 3 W, to 0.2%, and its density and velocity stay as they were to 1e-4 and 3e-4; on the uniform grid and on blocks',
    async run(gpu) {
      const g = 5 / 3;
      const v = 0.9;
      const W = 1 / Math.sqrt(1 - v * v);
      const tEnd = 1.2;
      const B = [1, 0.5, 0.25];
      const pr = {
        ...relProblem('srmhd-cooling', tEnd, g, () => ({ rho: 1, vx: v, vy: 0, vz: 0, p: 1, s: 0 }), (a) => B[a], true),
        cooling: 'power', coolParams: { rate: 1, alpha: 0.5, heat: 0, tFloor: 0 },
      } as Problem;
      const expected = 1.5 * (1 - tEnd / (3 * W)) ** 2;
      const s0 = primToCons({ rho: 1, u: [v * W, 0, 0], p: 1, B: B as [number, number, number] }, FLAT, g);
      const check = (D: number[], S: number[][], E: number[], e: number[]) => {
        let eErr = 0;
        let uErr = 0;
        let dErr = 0;
        for (let q = 0; q < D.length; q++) {
          const r = recover({ D: D[q], S: S[q] as [number, number, number], E: E[q], B: B as [number, number, number] }, FLAT, g);
          eErr = Math.max(eErr, Math.abs(r.p / (g - 1) / expected - 1), Math.abs(e[q] / expected - 1));
          uErr = Math.max(uErr, Math.abs(r.u[0] - v * W), Math.abs(r.u[1]), Math.abs(r.u[2]));
          dErr = Math.max(dErr, Math.abs(D[q] / s0.D - 1));
        }
        return { eErr, uErr, dErr };
      };
      const uni = await withSim(gpu, pr, 32, { ...REL, riemann: RIEMANN, ndim: 2 }, async (sim) => {
        await sim.runToEnd();
        const { u1, u2 } = await sim.readState();
        const D: number[] = [];
        const S: number[][] = [];
        const E: number[] = [];
        const e: number[] = [];
        for (let o = 0; o < u1.length; o += 4) {
          D.push(u1[o]);
          S.push([u1[o + 1], u1[o + 2], u1[o + 3]]);
          E.push(u2[o]);
          e.push(u2[o + 1]);
        }
        return check(D, S, E, e);
      });
      const blk = await withAmr(gpu, pr, 32, { ...REL, riemann: RIEMANN, ndim: 2, amrLevels: 1 }, async (sim) => {
        await sim.runToEnd();
        const c = await sim.readLeaves();
        const D: number[] = [];
        const S: number[][] = [];
        const E: number[] = [];
        const e: number[] = [];
        for (let q = 0; q < c.count; q++) {
          D.push(c.u1[4 * q]);
          S.push([c.u1[4 * q + 1], c.u1[4 * q + 2], c.u1[4 * q + 3]]);
          E.push(c.u2[4 * q]);
          e.push(c.u2[4 * q + 1]);
        }
        return check(D, S, E, e);
      });
      const ok = (r: typeof uni) => r.eErr < 2e-3 && r.uErr < 3e-4 * v * W && r.dErr < 1e-4;
      return {
        pass: ok(uni) && ok(blk),
        metrics: { energy_error: uni.eErr, velocity_error: uni.uErr, density_error: uni.dErr, energy_error_blocks: blk.eErr, velocity_error_blocks: blk.uErr, density_error_blocks: blk.dErr, expected_energy: expected, lorentz: W },
      };
    },
  },
  {
    id: 'srmhd-orszag-tang',
    name: 'Relativistic MHD: an Orszag-Tang vortex at half the speed of light',
    criterion: 'The vortex of Beckwith & Stone (2011): rho = 25 / 36 pi, p = 5 / 12 pi, gamma 4/3, v = 0.5 (-sin 2 pi y, sin 2 pi x), B = (-sin 2 pi y, sin 4 pi x) / sqrt(4 pi), periodic, 128 cells to t = 1: mass and energy conserved to 1e-5, the field’s divergence at rounding (1e-5 of its largest value over a cell), no cell floored, shocks formed (density above twice its start)',
    async run(gpu) {
      const n = 128;
      const tp = 2 * Math.PI;
      const k = 1 / Math.sqrt(4 * Math.PI);
      const rho0 = 25 / (36 * Math.PI);
      // (The field from its potential A_z = (cos 4 pi x / 4 pi + cos 2 pi y / 2 pi) / sqrt(4 pi), so its divergence starts at rounding.)
      const pr = {
        ...relProblem('srmhd-orszag-tang', 1, 4 / 3, (x, y) => ({ rho: rho0, vx: -0.5 * Math.sin(tp * y), vy: 0.5 * Math.sin(tp * x), vz: 0, p: 5 / (12 * Math.PI), s: 0 }), () => 0, true),
        mhd: { potential: () => (x: number, y: number): [number, number, number] => [0, 0, k * (Math.cos(2 * tp * x) / (2 * tp) + Math.cos(tp * y) / tp)] },
      } as Problem;
      return withSim(gpu, pr, n, { ...REL, riemann: RIEMANN, ndim: 2 }, async (sim) => {
        const sum = async () => {
          const { u1, u2 } = await sim.readState();
          let D = 0;
          let E = 0;
          let max = 0;
          for (let o = 0; o < u1.length; o += 4) {
            D += u1[o];
            E += u2[o];
            max = Math.max(max, u1[o]);
          }
          return { D, E, max };
        };
        const a = await sum();
        const steps = await sim.runToEnd();
        const b = await sum();
        const d = await sim.diagnostics();
        const mag = await sim.magnetic();
        const q = await primsOf(sim);
        let wMax = 0;
        for (const c of q) wMax = Math.max(wMax, Math.sqrt(1 + c.u[0] ** 2 + c.u[1] ** 2 + c.u[2] ** 2));
        const m = { mass: b.D / a.D - 1, energy: b.E / a.E - 1, divB: mag?.divB ?? -1, floored: d.floored, rho_max: b.max / rho0, lorentz_max: wMax, steps };
        return { pass: Math.abs(m.mass) < 1e-5 && Math.abs(m.energy) < 1e-5 && m.divB >= 0 && m.divB < 1e-5 && m.floored === 0 && m.rho_max > 2, metrics: m };
      });
    },
  },
  {
    id: 'srmhd-amr-bins',
    name: 'Relativistic MHD on refined blocks: per-block timesteps',
    criterion: 'With blocks stepping up to 4 times less often than the fastest (timeBins 2), with HLLE and with HLLD. Hot gas (p = 100) bursting into cold (p = 0.01) through a weak field, where the fast speed is near light’s behind the shock and 0.17 ahead (1024 finest cells on one level of refinement, 2D, t = 0.2): the cold blocks in bins 2 and up, and under 0.9 of the block updates one timestep takes; D = rho W within 0.08 (L1, by area) of the float64 step at 2048 cells and within 1.25 times the run with one timestep’s; the rest mass kept to 1e-5 but for what leaves; no cell floored, the field’s divergence below 1e-5. The Alfven wave of srmhd-amr-alfven with blocks split and merged as it passes: its error within 1.3 times that with one timestep.',
    async run(gpu) {
      const bins = { timeBins: 2, timeBinsAlways: true };
      // Hot gas (p = 100) bursting into cold (p = 0.01) through a weak field: the fast speed is near light's behind the shock and 0.17 ahead of it.
      const blast = (x: number): GrPrim => ({ rho: 1, u: [0, 0, 0], p: x < 0 ? 100 : 0.01, B: [0.05, 0.1, 0] });
      const fine = runSrmhd1d(2048, 1 / 2048, 0.2, (i) => blast((i + 0.5) / 2048 - 0.5), { gamma: 5 / 3 }).q;
      // (The leaves hold D = rho W.)
      const fineD = fine.map((c) => c.rho * Math.sqrt(1 + c.u[0] ** 2 + c.u[1] ** 2 + c.u[2] ** 2));
      const tube = (over: Partial<SimConfig>) => {
        const pr = relProblem('srmhd-amr-bins-tube', 0.2, 5 / 3, (x) => cellOf(blast(x), x < 0 ? 1 : 0), (a) => blast(0).B[a]);
        return withAmr(gpu, pr, 1024, { ...REL, ndim: 2, amrLevels: 1, ...over }, async (sim) => {
          const d0 = await sim.diagnostics();
          const steps = await sim.runToEnd();
          const d = await sim.diagnostics();
          const c = await sim.readLeaves();
          const b = await sim.readBins();
          const topBin = Math.max(...sim.tree.leaves().map((l) => b[l.slot]));
          const work = over.timeBins ? await sim.binWork() : null;
          let e = 0;
          let a = 0;
          let fineDx = Infinity;
          let coarseDx = 0;
          for (let q = 0; q < c.count; q++) {
            // (The mean of the reference over the cell.)
            const w = Math.round(c.dx[q] * 2048);
            const i0 = Math.round((c.x[q] + 0.5 - 0.5 * c.dx[q]) * 2048);
            let m = 0;
            for (let k = 0; k < w; k++) m += fineD[Math.min(2047, Math.max(0, i0 + k))] / w;
            const v = c.dx[q] ** 2;
            e += v * Math.abs(c.u1[4 * q] - m);
            a += v;
            fineDx = Math.min(fineDx, c.dx[q]);
            coarseDx = Math.max(coarseDx, c.dx[q]);
          }
          return { e: e / a, steps, topBin, work: work ? work.updates / work.single : 1, mass: d.mass / d0.mass - 1, floored: d.floored, divB: d.magnetic?.divB ?? -1, fineDx, coarseDx, cells: c.count };
        });
      };
      const one = await tube({});
      const te = await tube(bins);
      const td = await tube({ ...bins, riemann: 'hllc' });
      const od = await tube({ riemann: 'hllc' });
      // The wave, split and merged as it passes (srmhd-amr-alfven's second run).
      const g = 4 / 3;
      const w = alfvenWave({ rho: 1, p: 1, B0: 1, eta: 1, gamma: g });
      const t = 1 / w.vA;
      const exact = (x: number) => primToCons(w.at(x + 0.5, t), FLAT, g).S;
      const wave = (over: Partial<SimConfig>) => {
        const pr = relProblem('srmhd-amr-bins-alfven', t, g, (x) => cellOf(w.at(x + 0.5, 0)), (a, x) => w.at(x + 0.5, 0).B[a], true);
        return withAmr(gpu, pr, 128, { ...REL, ndim: 2, amrLevels: 1, refineHi: REFINE, refineLo: REFINE / 4, ...over }, async (sim) => {
          await sim.runToEnd();
          const d = await sim.diagnostics();
          const c = await sim.readLeaves();
          let e = 0;
          let a = 0;
          for (let q = 0; q < c.count; q++) {
            const S = exact(c.x[q]);
            const v = c.dx[q] ** 2;
            e += v * (Math.abs(c.u1[4 * q + 2] - S[1]) + Math.abs(c.u1[4 * q + 3] - S[2]));
            a += v;
          }
          return { e: e / a, floored: d.floored, divB: d.magnetic?.divB ?? -1, regrids: sim.regrids };
        });
      };
      const w1 = await wave({});
      const wb = await wave(bins);
      const good = (r: typeof te, ref: typeof te) => r.topBin >= 2 && r.work < 0.9 && r.e < 0.08 && r.e < 1.25 * ref.e && Math.abs(r.mass) < 1e-5 && r.floored === 0 && r.divB >= 0 && r.divB < 1e-5;
      return {
        pass: good(te, one) && good(td, od) && wb.e < 1.3 * w1.e && wb.floored === 0 && wb.divB < 1e-5 && wb.regrids >= 4,
        metrics: {
          tube: te.e, tube_one_timestep: one.e, tube_hlld: td.e, tube_hlld_one_timestep: od.e, slowest_bin: te.topBin, block_updates: te.work, block_updates_hlld: td.work, steps: te.steps, steps_one_timestep: one.steps,
          mass: te.mass, mass_hlld: td.mass, divB: te.divB, floored: te.floored + td.floored, finest_cell: te.fineDx, coarsest_cell: te.coarseDx, cells: te.cells,
          wave: wb.e, wave_one_timestep: w1.e, wave_regrids: wb.regrids, wave_divB: wb.divB,
        },
      };
    },
  },
  {
    id: 'srmhd-hlld',
    name: 'Relativistic MHD: HLLD against HLLE',
    criterion: 'The five-wave solver of Mignone, Ugliano & Bodo (2009) (mhd/riemann/rel_hlld.wgsl) in place of HLLE: a contact at rest in magnetized gas (rho 1 against 0.125, B = (0.5, 0.3, -0.2), 64 cells, t = 1) stays one cell wide, where HLLE spreads it over more than 6; the Alfven wave, the first Balsara tube, the Orszag-Tang vortex, the Alfven wave on blocks and the moving pinch in (R, z) each pass their own test with it (the pinch, which it holds to rounding, by its errors alone); a layer of sheared, magnetized gas at rest with no field through it (the field along it on one side only) stays one cell wide and still; the tube’s distance from the converged answer is below HLLE’s. (The smooth Alfven wave’s error at 64 cells is not: there the limiter’s error leads, and in float64 too HLLD’s is the larger.)',
    async run(gpu) {
      const test = (id: string) => RELMHD_TESTS.find((t) => t.id === id)!.run(gpu);
      const contact = () => {
        const B = [0.5, 0.3, -0.2];
        const pr = relProblem('srmhd-contact', 1, 5 / 3, (x) => ({ rho: x < 0 ? 1 : 0.125, vx: 0, vy: 0, vz: 0, p: 1, s: 0 }), (a) => B[a]);
        return withSim(gpu, pr, 64, { ...REL, riemann: RIEMANN, ndim: 2 }, async (sim) => {
          const steps = await sim.runToEnd();
          const q = await primsOf(sim);
          const d = await sim.diagnostics();
          let width = 0;
          let u = 0;
          for (let i = 0; i < 64; i++) {
            const c = q[32 * 64 + i];
            if (c.rho > 0.125 * (1 + 1e-4) && c.rho < 1 - 1e-4) width++;
            u = Math.max(u, Math.hypot(c.u[0], c.u[1], c.u[2]));
          }
          return { width, u, steps, floored: d.floored };
        });
      };
      // (Equal total pressure p + b^2 / 2 on the two sides; u = W v.)
      const layer = () => {
        const W2 = 1 / (1 - 0.4 * 0.4);
        const pr = relProblem('srmhd-layer', 1, 5 / 3, (x) => (x < 0 ? { rho: 1, vx: 0, vy: 0.4, vz: 0, p: 1, s: 0 } : { rho: 0.2, vx: 0, vy: -0.3, vz: 0, p: 1 + 0.5 / W2, s: 0 }), (a, x) => (a === 2 && x < 0 ? 1 : 0));
        return withSim(gpu, pr, 64, { ...REL, riemann: RIEMANN, ndim: 2 }, async (sim) => {
          await sim.runToEnd();
          const q = await primsOf(sim);
          let width = 0;
          let u = 0;
          for (let i = 0; i < 64; i++) {
            const c = q[32 * 64 + i];
            if (c.rho > 0.2 * (1 + 1e-4) && c.rho < 1 - 1e-4) width++;
            u = Math.max(u, Math.abs(c.u[0]));
          }
          return { width, u };
        });
      };
      const ce = await contact();
      const le = await layer();
      const ae = await test('srmhd-alfven');
      const be = await test('srmhd-balsara-1');
      const oe = await test('srmhd-orszag-tang');
      RIEMANN = 'hllc';
      try {
        const cd = await contact();
        const ld = await layer();
        const ad = await test('srmhd-alfven');
        const bd = await test('srmhd-balsara-1');
        const od = await test('srmhd-orszag-tang');
        const md = await test('srmhd-amr-alfven');
        const pd = await test('srmhd-rz-pinch');
        const m = (r: { metrics?: Record<string, number | string> }, k: string) => Number(r.metrics?.[k] ?? NaN);
        const metrics = {
          contact_width: cd.width, contact_width_hlle: ce.width, contact_u: cd.u, contact_floored: cd.floored, layer_width: ld.width, layer_width_hlle: le.width, layer_u: ld.u, layer_u_hlle: le.u,
          alfven_64: m(ad, 'error_64'), alfven_64_hlle: m(ae, 'error_64'), alfven_32: m(ad, 'error_32'), alfven_32_hlle: m(ae, 'error_32'), alfven_reference_64: m(ad, 'reference_64'),
          tube_fine_x: m(bd, 'against_fine_x'), tube_fine_x_hlle: m(be, 'against_fine_x'), tube_same_x: m(bd, 'against_same_x'), tube_same_y: m(bd, 'against_same_y'), tube_steps: m(bd, 'steps_x'), tube_steps_hlle: m(be, 'steps_x'),
          vortex_energy: m(od, 'energy'), vortex_divB: m(od, 'divB'), vortex_rho_max: m(od, 'rho_max'), vortex_rho_max_hlle: m(oe, 'rho_max'), vortex_floored: m(od, 'floored'),
          blocks_alfven: m(md, 'error_blocks'), blocks_alfven_mixed: m(md, 'error_blocks_mixed'), pinch_pressure: m(pd, 'pressure_128'), pinch_bphi: m(pd, 'bphi_128'), pinch_u_r: m(pd, 'u_r_128'), pinch_floored: m(pd, 'floored'), pinch_divB: m(pd, 'divB'),
          pass_alfven: +ad.pass, pass_tube: +bd.pass, pass_vortex: +od.pass, pass_blocks: +md.pass,
        };
        const pinch = metrics.pinch_pressure < 1e-3 && metrics.pinch_bphi < 1e-3 && metrics.pinch_u_r < 1e-3 && metrics.pinch_floored === 0 && metrics.pinch_divB < 1e-5;
        const pass = cd.width <= 1 && ce.width > 6 && cd.floored === 0 && ld.width <= 1 && ld.u < 1e-4 && ad.pass && bd.pass && od.pass && md.pass && pinch && metrics.tube_fine_x < metrics.tube_fine_x_hlle;
        return { pass, metrics };
      } finally {
        RIEMANN = 'hll';
      }
    },
  },
];
