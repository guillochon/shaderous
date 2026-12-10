// Float64 GRMHD discretization (plans/general-relativity.md sections 2 and 4): the second-order
// rate of change of a cell from limited linear face states, HLLE with the metric at each face,
// and the momentum source at the cell center. What the GPU passes are checked against.

import { type MetricAt, type V3 } from './gr_metric';
import { hlleFlux, primToCons, source, type GrCons, type GrFlux, type GrPrim } from './grmhd';

/** Monotonized-central slope of three values. */
export function mcSlope(a: number, b: number, c: number): number {
  const dl = b - a;
  const dr = c - b;
  if (dl * dr <= 0) return 0;
  const s = Math.sign(dl);
  return s * Math.min(2 * Math.abs(dl), 2 * Math.abs(dr), 0.5 * Math.abs(dl + dr));
}

const PRIM_N = 8;
const pack = (q: GrPrim): number[] => [q.rho, q.u[0], q.u[1], q.u[2], q.p, q.B[0], q.B[1], q.B[2]];
const unpack = (a: number[]): GrPrim => ({ rho: a[0], u: [a[1], a[2], a[3]], p: a[4], B: [a[5], a[6], a[7]] });

/** The two face states of the cell `b` between its neighbors `a` and `c`: [lower face, upper face]. */
export function faceStates(a: GrPrim, b: GrPrim, c: GrPrim): [GrPrim, GrPrim] {
  const pa = pack(a);
  const pb = pack(b);
  const pc = pack(c);
  const lo: number[] = [];
  const hi: number[] = [];
  for (let i = 0; i < PRIM_N; i++) {
    const s = mcSlope(pa[i], pb[i], pc[i]);
    lo.push(pb[i] - 0.5 * s);
    hi.push(pb[i] + 0.5 * s);
  }
  return [unpack(lo), unpack(hi)];
}

export interface Rate {
  D: number;
  S: V3;
  E: number;
  /** the cell-centered field's rate (no constrained transport here: a consistency check only) */
  B: V3;
}

/**
 * dU/dt of the cell centered on x0, of side h, in the flow `prim` on the metric `metric`:
 * minus the difference of the HLLE fluxes through its six faces plus the source. The cells'
 * states are the flow's values at their centers. With `fr` = Math.fround the fluxes, their
 * differences and the source are rounded to single precision, as stored values and their sums
 * are on the GPU (the arithmetic inside a flux is not).
 */
export function rateAt(prim: (x: V3) => GrPrim, metric: (x: V3) => MetricAt, x0: V3, h: number, gamma: number, fr: (x: number) => number = (x) => x): Rate {
  const out: Rate = { D: 0, S: [0, 0, 0], E: 0, B: [0, 0, 0] };
  const at = (j: number, k: number): V3 => {
    const x = [...x0] as V3;
    x[j] += k * h;
    return x;
  };
  for (let j = 0; j < 3; j++) {
    const q = [-2, -1, 0, 1, 2].map((k) => prim(at(j, k)));
    const fs = [1, 2, 3].map((i) => faceStates(q[i - 1], q[i], q[i + 1]));
    const flux = (side: number): GrFlux => {
      // side 0: the lower face (between cells -1 and 0); side 1: the upper one.
      const l = fs[side][1];
      const r = fs[side + 1][0];
      return hlleFlux(l, r, metric(at(j, side - 0.5)), gamma, j);
    };
    const f0 = flux(0);
    const f1 = flux(1);
    const d = (a: number, b: number) => fr(fr(fr(b) - fr(a)) / h);
    out.D = fr(out.D - d(f0.D, f1.D));
    out.E = fr(out.E - d(f0.E, f1.E));
    for (let i = 0; i < 3; i++) {
      out.S[i] = fr(out.S[i] - d(f0.S[i], f1.S[i]));
      out.B[i] = fr(out.B[i] - d(f0.B[i], f1.B[i]));
    }
  }
  const s = source(prim(x0), metric(x0), gamma);
  for (let i = 0; i < 3; i++) out.S[i] = fr(out.S[i] + fr(s[i]));
  return out;
}

/** The stored state at a point of a flow, for scaling a rate. */
export const stateAt = (prim: (x: V3) => GrPrim, metric: (x: V3) => MetricAt, x: V3, gamma: number): GrCons => primToCons(prim(x), metric(x), gamma);
