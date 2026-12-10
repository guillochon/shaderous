// General-relativistic hydrodynamics on the GPU (plans/general-relativity.md stage 2;
// gr/metric.wgsl, hydro/sr.wgsl): gas on a black hole's fixed Kerr-Schild metric against the
// steady solutions it should hold, the Bondi-Michel inflow and the Fishbone-Moncrief torus
// (reference/gr_solutions.ts), and a ring of gas on circular geodesics.
// Registered through validation/frames.ts.
import { OUTFLOW } from '../problems/boundaries';
import { all, type Problem } from '../problems/types';
import { keplerOmega, metricAt, type BlackHole, type MetricAt } from '../reference/gr_metric';
import { bondi, fmTorus } from '../reference/gr_solutions';
import { recoverHydro, type GrPrim } from '../reference/grmhd';
import { grCell as cellOf } from '../setup/parts/flows/gr';
import type { Sim, SimConfig } from '../sim';
import { withSim, type TestDef } from './tests';

type V3 = [number, number, number];

/** Gas around a hole at the origin of a box of side `box`, from the reference's gas at each point. */
const grProblem = (id: string, tEnd: number, box: number, gamma: number, bh: BlackHole, gas: (x: V3, m: MetricAt) => GrPrim): Problem =>
  ({
    id, label: id, blurb: '', eos: 'ideal', eosParams: { gamma }, bcLo: all(OUTFLOW), bcHi: all(OUTFLOW),
    gravity: 'off', G: 0, box, tEnd, supports2d: false,
    init: () => (x: number, y: number, z: number) => {
      const m = metricAt(bh, [x, y, z]);
      return cellOf(gas([x, y, z], m), m);
    },
  }) as Problem;

const GR = (bh: BlackHole, excise: number, outer?: number): Partial<SimConfig> => ({
  relativity: 'general', metric: { mass: bh.mass, spin: bh.spin, excise, outer }, riemann: 'hll', limiter: 'mc', cfl: 0.4, ndim: 3, rhoFloor: 1e-12, pFloor: 1e-16,
});

interface GrCell { x: V3; r: number; q: GrPrim; held: boolean }
/** Every cell of a run: its place from the hole, its Kerr-Schild radius, and its gas recovered in float64. */
async function cellsOf(sim: Sim, bh: BlackHole): Promise<GrCell[]> {
  const { u1, u2 } = await sim.readState();
  const n = sim.cfg.n;
  const dx = sim.cfg.problem.box / n;
  const gamma = sim.cfg.eosParams.gamma;
  const out: GrCell[] = [];
  for (let q = 0; q < n * n * n; q++) {
    const x: V3 = [((q % n) + 0.5) * dx - sim.cfg.problem.box / 2, ((Math.floor(q / n) % n) + 0.5) * dx - sim.cfg.problem.box / 2, (Math.floor(q / (n * n)) + 0.5) * dx - sim.cfg.problem.box / 2];
    const m = metricAt(bh, x);
    const o = 4 * q;
    const rec = recoverHydro({ D: u1[o], S: [u1[o + 1], u1[o + 2], u1[o + 3]], E: u2[o], B: [0, 0, 0] }, m, gamma);
    out.push({ x, r: m.r, q: rec, held: Math.abs(u2[o + 3]) > 0.5 });
  }
  return out;
}

/** The Bondi flow held for `t`: the L1 error of the density over rLo < r < rHi, relative, and the largest. */
async function bondiRun(gpu: Parameters<TestDef['run']>[0], n: number, t: number) {
  const bh = { mass: 1, spin: 0 };
  const gamma = 4 / 3;
  const flow = bondi(bh, { rCrit: 8, K: 1, gamma });
  const box = 16;
  const pr = grProblem('gr-bondi', t, box, gamma, bh, (x) => flow(x));
  return withSim(gpu, pr, n, GR(bh, 1.2, 7.4), async (sim) => {
    const steps = await sim.runToEnd();
    const d = await sim.diagnostics();
    const cells = await cellsOf(sim, bh);
    let sum = 0;
    let cnt = 0;
    let worst = 0;
    let inner = 0;
    for (const c of cells) {
      if (c.held) continue;
      const e = Math.abs(c.q.rho / flow(c.x).rho - 1);
      if (c.r > 3 && c.r < 7) {
        sum += e;
        cnt++;
        worst = Math.max(worst, e);
      } else if (c.r > 1.7 && c.r <= 3) inner = Math.max(inner, e);
    }
    return { l1: sum / cnt, worst, inner, steps, floored: d.floored, t: d.t };
  });
}

/**
 * A Fishbone-Moncrief torus about a hole of spin 0.9375 (inner edge 5 M, pressure maximum 9 M: it
 * reaches 18.9 M in the plane and 5.4 M above it), in thin gas at rest to the slicing's observers,
 * which falls in. After `orbits` turns of the pressure maximum: the density's change summed over
 * the grid as a share of the torus's mass, the largest density, and the change of the mass.
 */
async function torusRun(gpu: Parameters<TestDef['run']>[0], n: number, orbits: number) {
  const bh = { mass: 1, spin: 0.9375 };
  const gamma = 4 / 3;
  const torus = fmTorus(bh, { rIn: 5, rMax: 9, gamma });
  const period = (2 * Math.PI) / keplerOmega(bh, 9);
  const air = (m: MetricAt): GrPrim => ({ rho: 1e-6 * m.r ** -1.5, u: [0, 0, 0], p: 1e-9 * m.r ** -2.5, B: [0, 0, 0] });
  const pr = grProblem('gr-torus', orbits * period, 48, gamma, bh, (x, m) => torus.at(x) ?? air(m));
  return withSim(gpu, pr, n, GR(bh, 1.0), async (sim) => {
    const a = await cellsOf(sim, bh);
    const steps = await sim.runToEnd();
    const d = await sim.diagnostics();
    const b = await cellsOf(sim, bh);
    let diff = 0;
    let m0 = 0;
    let m1 = 0;
    let peak = 0;
    let peak0 = 0;
    let wmax = 0;
    for (let q = 0; q < a.length; q++) {
      if (a[q].held) continue;
      diff += Math.abs(b[q].q.rho - a[q].q.rho);
      m0 += a[q].q.rho;
      m1 += b[q].q.rho;
      peak = Math.max(peak, b[q].q.rho);
      peak0 = Math.max(peak0, a[q].q.rho);
      wmax = Math.max(wmax, Math.hypot(...b[q].q.u));
    }
    return { l1: diff / m0, mass: m1 / m0 - 1, peak, peak0, steps, floored: d.floored, t: d.t, umax: wmax };
  });
}

export const GR_TESTS: TestDef[] = [
  {
    id: 'gr-bondi',
    name: 'General relativity: Bondi-Michel inflow through the horizon',
    criterion: 'Gas falling radially onto a Schwarzschild hole (M = 1, gamma 4/3, sonic radius 8), in a box of side 16 M, cells within 1.2 M of the center and beyond 7.4 M held at the exact flow, to t = 30 M (the flow crosses the box): the density over 3 M < r < 7 M stays within a mean 0.1% of the exact solution at 64^3 (cells of 0.25 M; measured 0.04%), the error falling by more than 3 from 32^3 (4.6), and no cell is floored',
    async run(gpu) {
      const lo = await bondiRun(gpu, 32, 30);
      const hi = await bondiRun(gpu, 64, 30);
      const ratio = lo.l1 / hi.l1;
      return {
        pass: hi.l1 < 0.001 && ratio > 3 && hi.floored === 0 && lo.floored === 0,
        metrics: { l1_64: hi.l1, l1_32: lo.l1, ratio, worst_64: hi.worst, near_horizon_64: hi.inner, steps_64: hi.steps, t: hi.t, floored: hi.floored },
      };
    },
  },
  {
    id: 'gr-torus',
    name: 'General relativity: a Fishbone-Moncrief torus about a spinning hole',
    criterion: 'A torus in balance between pressure, rotation and the gravity of a hole of spin 0.9375 (inner edge 5 M, pressure maximum 9 M, gamma 4/3), in a box of side 48 M, in thin gas that falls in, held for one turn of its pressure maximum (175.5 M): at 128^3 (cells of 0.375 M) the density’s change summed over the grid is < 7% of the torus’s mass (measured 4.5%), more than 2.5 times less than at 64^3 (3.4), its peak stays within 5% and the mass within 0.1%, and no cell is floored',
    async run(gpu) {
      const lo = await torusRun(gpu, 64, 1);
      const hi = await torusRun(gpu, 128, 1);
      return {
        pass: hi.l1 < 0.07 && lo.l1 / hi.l1 > 2.5 && Math.abs(hi.peak / hi.peak0 - 1) < 0.05 && Math.abs(hi.mass) < 1e-3 && hi.floored === 0 && lo.floored === 0,
        metrics: { l1_128: hi.l1, l1_64: lo.l1, ratio: lo.l1 / hi.l1, peak_128: hi.peak, peak_64: lo.peak, peak_start: hi.peak0, mass_128: hi.mass, mass_64: lo.mass, steps_128: hi.steps, umax: hi.umax, floored_128: hi.floored, floored_64: lo.floored, t: hi.t },
      };
    },
  },
];
