// The gas of a relativistic run at a cell, for the query readout: its primitives from the
// state the shaders keep, and what the readout and its equations need of them on the cell's
// metric (docs/numerics.md sections 29 and 31). Float64, from float32 state.
//
// The metric is given as the stored one is (gr/stored.ts StoredMetric): the lapse less one,
// the shift beta^i and gamma_ij - delta_ij. Flat space is all zeros; a black hole's closed
// form (Kerr-Schild) is turned into it here.
import type { StoredMetric } from '../gr/stored';
import { FLAT, metricAt, type BlackHole, type MetricAt, type V3 } from '../reference/gr_metric';
import { recover } from '../reference/grmhd';

export type { StoredMetric };

export const FLAT_METRIC: StoredMetric = { alpha1: 0, beta: [0, 0, 0], gamma: [0, 0, 0, 0, 0, 0] };

/**
 * The Kerr-Schild metric of `bh` at x from the hole, and its closed form (for the recovery with
 * a field). `rz`: an axisymmetric (R, z) run, whose positions are (R, z) and whose vectors are
 * along (R, z, phi): the plane y = 0 of the Cartesian coordinates (gr/metric.wgsl gr_xc).
 */
export function holeMetric(bh: BlackHole, x: readonly number[], rz: boolean, rMin = 0): { stored: StoredMetric; ks: MetricAt } {
  const at: V3 = rz ? [x[0], 0, x[1]] : [x[0], x[1], x[2]];
  // (Inside the least radius the shaders take, the metric of that radius: no cell there is evolved.)
  const d = Math.hypot(at[0], at[1], at[2]);
  if (!(d > 0)) at[0] = 1e-6 * Math.max(bh.mass, 1e-30);
  const m0 = metricAt(bh, at);
  const m = rMin > 0 && m0.r < rMin ? metricAt(bh, at.map((v) => (v * rMin) / Math.max(m0.r, 1e-30)) as V3) : m0;
  const l: V3 = rz ? [m.l[0], m.l[2], m.l[1]] : m.l;
  const h2 = 2 * m.H;
  const s = Math.sqrt(1 + h2);
  return {
    ks: { ...m, l },
    stored: {
      alpha1: -h2 / (s * (s + 1)),
      beta: [(h2 * l[0]) / (1 + h2), (h2 * l[1]) / (1 + h2), (h2 * l[2]) / (1 + h2)],
      gamma: [h2 * l[0] * l[0], h2 * l[0] * l[1], h2 * l[0] * l[2], h2 * l[1] * l[1], h2 * l[1] * l[2], h2 * l[2] * l[2]],
    },
  };
}

/** gamma_ij, its determinant and its inverse. */
export function spatial(m: StoredMetric): { g: number[][]; det: number; inv: number[][] } {
  const [a, b, c, d, e, f] = m.gamma;
  const A = 1 + a, D = 1 + d, F = 1 + f;
  const det = A * (D * F - e * e) - b * (b * F - e * c) + c * (b * e - D * c);
  const inv = [
    [(D * F - e * e) / det, (c * e - b * F) / det, (b * e - c * D) / det],
    [(c * e - b * F) / det, (A * F - c * c) / det, (b * c - A * e) / det],
    [(b * e - c * D) / det, (b * c - A * e) / det, (A * D - b * b) / det],
  ];
  return { g: [[A, b, c], [b, D, e], [c, e, F]], det, inv };
}

const mul = (g: number[][], v: readonly number[]): V3 => [0, 1, 2].map((i) => g[i][0] * v[0] + g[i][1] * v[1] + g[i][2] * v[2]) as V3;
const dot = (a: readonly number[], b: readonly number[]) => a[0] * b[0] + a[1] * b[1] + a[2] * b[2];

/** The gas of a cell: its proper density and pressure, and u~^i = W v^i (v the velocity the slicing's observers see). */
export interface RelPrim {
  rho: number;
  p: number;
  u: V3;
  /** B^i, with a field */
  B: V3 | null;
}

/**
 * The primitives of a stored state (u1 = (D, S_i), u2 = (E or tau, e, ..)), as every load of a
 * cell in the shaders finds them: the pressure from the stored proper internal energy e, then
 * the velocity in closed form from the normal observer's state (hydro/sr.wgsl sr_prim). With a
 * field (`B`, flat space or the hole's closed form `ks`) the root find of reference/grmhd.ts.
 * Null for a cell without gas.
 */
export function relPrim(u1: readonly number[], u2: readonly number[], m: StoredMetric, gamma: number, B: V3 | null = null, ks: MetricAt | null = null): RelPrim | null {
  const D = u1[0];
  if (!(D > 0)) return null;
  if (B && B.every(Number.isFinite) && dot(B, B) > 0) {
    const c = recover({ D, S: [u1[1], u1[2], u1[3]], E: u2[0], B }, ks ?? FLAT, gamma);
    if ([c.rho, c.p, ...c.u].every(Number.isFinite)) return { rho: c.rho, p: c.p, u: c.u, B };
  }
  const { det, inv } = spatial(m);
  const rg = Math.sqrt(det);
  const al = 1 + m.alpha1;
  const Dn = D / rg;
  const S: V3 = [u1[1] / rg, u1[2] / rg, u1[3] / rg];
  // tau of the normal observer, the rest mass left out term by term.
  const tau = (u2[0] / rg + dot(m.beta, S) - m.alpha1 * Dn) / al;
  const p = Math.max((gamma - 1) * u2[1], 0);
  const up = mul(inv, S);
  const s2 = Math.max(dot(S, up), 0);
  const Q = tau + Dn + p;
  const sn = Math.sqrt(s2);
  const q = (Q - sn) * (Q + sn);
  if (!(q > 0)) return null;
  const k = 1 / Math.sqrt(q);
  const u: V3 = [up[0] * k, up[1] * k, up[2] * k];
  const W = Math.sqrt(1 + s2 * k * k);
  return { rho: Dn / W, p, u, B: B && B.every(Number.isFinite) ? B : null };
}

/** Everything the readout and the equations take of a cell's gas on its metric. */
export interface RelState {
  rho: number;
  p: number;
  /** rho h = rho + e + p */
  w: number;
  W: number;
  /** the velocity the slicing's observers see, v^i = u~^i / W, and its size (with gamma_ij) */
  v: V3;
  speed: number;
  /** the lapse and sqrt(gamma); sqrt(-g) is their product */
  alpha: number;
  rootGamma: number;
  sg: number;
  /** u^t, u^i, u_i, u_t, and -u_t - 1 without the rest mass cancelling */
  ut: number;
  ui: V3;
  ul: V3;
  ult: number;
  en1: number;
  /** the velocity through the grid, u^i / u^t = alpha v^i - beta^i */
  V: V3;
  /** the stored state of the gas alone: sqrt(-g) (rho u^t, w u^t u_i, -w u^t u_t - p - rho u^t) */
  D: number;
  S: V3;
  E: number;
  /** sqrt(-g) p */
  P: number;
  /** the field: B^i, b^2, sqrt(-g) (b^2 u^j u_i + b^2 / 2 delta^j_i - b^j b_i) as [j][i], sqrt(-g) (-b^2 u^j u_t + b^j b_t), and what it adds to S_i and E */
  B: V3 | null;
  b2: number;
  stress: number[][] | null;
  poynting: V3;
  Sb: V3;
  Eb: number;
  /** g_mu nu - eta_mu nu, rows and columns (t, x, y, z) */
  g: number[][];
  /** sqrt(-g) T^{mu nu}, the whole stress (gas and field) */
  T: number[][];
}

/** A cell's gas (relPrim) on its metric. */
export function relState(q: RelPrim, m: StoredMetric, gamma: number): RelState {
  const { g: G, det, inv } = spatial(m);
  const al = 1 + m.alpha1;
  const rg = Math.sqrt(det);
  const sg = al * rg;
  const ul = mul(G, q.u);
  const u2 = dot(q.u, ul);
  const W = Math.sqrt(1 + u2);
  const ut = W / al;
  const ui = q.u.map((v, i) => v - (W * m.beta[i]) / al) as V3;
  const bl = mul(G, m.beta);
  const bu = dot(m.beta, ul);
  const ult = -al * W + bu;
  const en1 = (al * u2) / (W + 1) + m.alpha1 - bu;
  const e = q.p / (gamma - 1);
  const w = q.rho + e + q.p;
  const V = ui.map((v) => v / ut) as V3;
  const v = q.u.map((x) => x / W) as V3;
  // g_mu nu less flat space's, and g^{mu nu}.
  const b2s = dot(m.beta, bl);
  const g = metricLow(m);
  const gi = [
    [-1 / (al * al), ...m.beta.map((b) => b / (al * al))],
    ...[0, 1, 2].map((i) => [m.beta[i] / (al * al), ...[0, 1, 2].map((j) => inv[i][j] - (m.beta[i] * m.beta[j]) / (al * al))]),
  ];
  const u4 = [ut, ...ui];
  let b4 = [0, 0, 0, 0];
  let b4l = [0, 0, 0, 0];
  let b2 = 0;
  const B = q.B;
  if (B) {
    // (A field runs on flat space or the hole's closed form: sqrt(-g) = 1, B^i = *F^{it}.)
    const bt = dot(B, ul);
    const bi = B.map((x, i) => (x + bt * ui[i]) / ut);
    const bil = mul(G, bi.map((x, i) => x + m.beta[i] * bt));
    const blt = (-al * al + b2s) * bt + dot(bl, bi);
    b4 = [bt, ...bi];
    b4l = [blt, ...bil];
    b2 = bt * blt + dot(bi, bil);
  }
  const ptot = q.p + 0.5 * b2;
  const T = [0, 1, 2, 3].map((a) => [0, 1, 2, 3].map((c) => sg * ((w + b2) * u4[a] * u4[c] + ptot * gi[a][c] - b4[a] * b4[c])));
  const stress = B ? [0, 1, 2].map((j) => [0, 1, 2].map((i) => sg * (b2 * ui[j] * ul[i] + (i === j ? 0.5 * b2 : 0) - b4[j + 1] * b4l[i + 1]))) : null;
  return {
    rho: q.rho, p: q.p, w, W, v, speed: Math.sqrt(u2) / W, alpha: al, rootGamma: rg, sg, ut, ui, ul, ult, en1, V,
    D: sg * q.rho * ut,
    S: ul.map((x) => sg * w * ut * x) as V3,
    E: sg * (q.rho * ut * en1 + (e + q.p) * ut * -ult - q.p),
    P: sg * q.p,
    B, b2, stress,
    poynting: [0, 1, 2].map((j) => sg * (-b2 * ui[j] * ult + b4[j + 1] * b4l[0])) as V3,
    Sb: [0, 1, 2].map((i) => sg * (b2 * ut * ul[i] - b4[0] * b4l[i + 1])) as V3,
    Eb: sg * (b2 * ut * -ult - 0.5 * b2 + b4[0] * b4l[0]),
    g, T,
  };
}

/** g_mu nu - eta_mu nu of a metric: rows and columns (t, x, y, z). */
export function metricLow(m: StoredMetric): number[][] {
  const bl = mul(spatial(m).g, m.beta);
  return [
    [-(m.alpha1 * (2 + m.alpha1)) + dot(m.beta, bl), bl[0], bl[1], bl[2]],
    [bl[0], m.gamma[0], m.gamma[1], m.gamma[2]],
    [bl[1], m.gamma[1], m.gamma[3], m.gamma[4]],
    [bl[2], m.gamma[2], m.gamma[4], m.gamma[5]],
  ];
}

/** The rate of g_mu nu from the rates of the stored fields (alpha, beta^i, gamma_ij) at a cell. */
export function metricRate(m: StoredMetric, rate: StoredMetric): number[][] {
  const { g: G } = spatial(m);
  const dG = [
    [rate.gamma[0], rate.gamma[1], rate.gamma[2]],
    [rate.gamma[1], rate.gamma[3], rate.gamma[4]],
    [rate.gamma[2], rate.gamma[4], rate.gamma[5]],
  ];
  const bl = mul(G, m.beta);
  // d_t beta_i = d_t gamma_ij beta^j + gamma_ij d_t beta^j
  const dbl = [0, 1, 2].map((i) => dot(dG[i], m.beta) + dot(G[i], rate.beta));
  const dtt = -2 * (1 + m.alpha1) * rate.alpha1 + dot(dbl, m.beta) + dot(bl, rate.beta);
  return [
    [dtt, dbl[0], dbl[1], dbl[2]],
    [dbl[0], ...dG[0]],
    [dbl[1], ...dG[1]],
    [dbl[2], ...dG[2]],
  ];
}

/**
 * What a cell's gas weighs in the metric's equations (gr/z4c_matter.wgsl), as the slicing's
 * observers see it: the energy density rho h W^2 - p, the momentum density S_i = rho h W u_i and
 * the stress S_ij = rho h u_i u_j + p gamma_ij (xx, xy, xz, yy, yz, zz).
 */
export function admMatter(s: RelState, m: StoredMetric): { rho: number; S: V3; Sij: number[] } {
  const { g: G } = spatial(m);
  const pair = [[0, 0], [0, 1], [0, 2], [1, 1], [1, 2], [2, 2]];
  return { rho: s.w * s.W * s.W - s.p, S: s.ul.map((x) => s.w * s.W * x) as V3, Sij: pair.map(([i, j]) => s.w * s.ul[i] * s.ul[j] + s.p * G[i][j]) };
}

/** The gas's sound speed, with the enthalpy's inertia: sqrt(Gamma p / (rho h)). */
export const relSound = (s: RelState, gamma: number) => Math.sqrt(Math.max((gamma * s.p) / s.w, 0));
