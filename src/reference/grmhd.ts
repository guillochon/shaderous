// Float64 general-relativistic MHD of an ideal gas on a fixed Kerr-Schild metric, G = c = 1
// (plans/general-relativity.md section 2): primitives to the stored state, the stored state to
// the normal observer's, the recoveries, the physical and HLLE fluxes, the wave speeds and the
// momentum source. With the flat metric (gr_metric.ts FLAT) and no field this is sr.ts.
//
// Primitives: rho, p, u~^i (the four-velocity projected into the frame of the observer at rest
// in the slicing: W = sqrt(1 + gamma_ij u~^i u~^j), u^t = W / alpha, u^i = u~^i - beta^i u^t),
// and B^i = *F^{it} (the field the induction equation carries; sqrt(-g) = 1).
// Stored state, in the coordinate basis: D = rho u^t, S_i = T^t_i, E = -T^t_t - D, B^i.
// The metric does not depend on time, so E has no source.

import { sOf, type MetricAt, type V3 } from './gr_metric';
import { physFlux as srPhysFlux, primToCons as srPrimToCons, recover as srRecover, SR_CONTACT_SNAP, waveSpeeds as srWaveSpeeds, type RecoverOptions, type SrPrim } from './sr';

export type { V3 };

export interface GrPrim {
  rho: number;
  /** u~^i */
  u: V3;
  p: number;
  /** B^i */
  B: V3;
}

export interface GrCons {
  D: number;
  /** S_i (lower index) */
  S: V3;
  /** -T^t_t - D: the energy at infinity less the rest mass */
  E: number;
  B: V3;
}

const dot = (a: V3, b: V3) => a[0] * b[0] + a[1] * b[1] + a[2] * b[2];
const ZERO: V3 = [0, 0, 0];

/** Everything the state, fluxes and source need of a primitive state at a point. */
export interface Kin {
  W: number;
  /** u^t */
  ut: number;
  /** u^i */
  ui: V3;
  /** u_i */
  ul: V3;
  /** -u_t */
  mut: number;
  /** -u_t - 1, without the rest-mass cancellation */
  mut1: number;
  /** b^t, b^i, b_i, b_t, b^2 */
  bt: number;
  bi: V3;
  bl: V3;
  blt: number;
  b2: number;
}

/** Rounding of every intermediate: the identity, or Math.fround to see what a shader keeps. */
export type Round = (x: number) => number;
const ID: Round = (x) => x;

// The metric's products with every operation rounded (gr_metric.ts has them unrounded).
const dotR = (a: V3, b: V3, fr: Round) => fr(fr(fr(a[0] * b[0]) + fr(a[1] * b[1])) + fr(a[2] * b[2]));
const lowerR = (m: MetricAt, a: V3, fr: Round): V3 => {
  const k = fr(fr(2 * m.H) * dotR(m.l, a, fr));
  return [fr(a[0] + fr(k * m.l[0])), fr(a[1] + fr(k * m.l[1])), fr(a[2] + fr(k * m.l[2]))];
};
const raiseR = (m: MetricAt, a: V3, fr: Round): V3 => {
  const k = fr(fr(fr(2 * m.H) * dotR(m.l, a, fr)) / fr(1 + 2 * m.H));
  return [fr(a[0] - fr(k * m.l[0])), fr(a[1] - fr(k * m.l[1])), fr(a[2] - fr(k * m.l[2]))];
};
const dotLowR = (m: MetricAt, a: V3, b: V3, fr: Round) => fr(dotR(a, b, fr) + fr(fr(fr(2 * m.H) * dotR(m.l, a, fr)) * dotR(m.l, b, fr)));
const dotUpR = (m: MetricAt, a: V3, b: V3, fr: Round) => fr(dotR(a, b, fr) - fr(fr(fr(fr(2 * m.H) * dotR(m.l, a, fr)) * dotR(m.l, b, fr)) / fr(1 + 2 * m.H)));

/** The metric as a shader would hold it: H, l and their gradients rounded to single precision. */
export function roundMetric(m: MetricAt): MetricAt {
  const f = Math.fround;
  const v = (a: V3): V3 => [f(a[0]), f(a[1]), f(a[2])];
  return { H: f(m.H), l: v(m.l), dH: v(m.dH), dl: [v(m.dl[0]), v(m.dl[1]), v(m.dl[2])], r: f(m.r) };
}

export function kinematics(q: GrPrim, m: MetricAt, fr: Round = ID): Kin {
  const u2 = dotLowR(m, q.u, q.u, fr);
  const W = fr(Math.sqrt(1 + u2));
  const s = fr(Math.sqrt(1 + 2 * m.H));
  const lu = dotR(m.l, q.u, fr);
  const ut = fr(W * s);
  const k = fr(fr(2 * m.H * W) / s);
  const ui: V3 = [fr(q.u[0] - fr(k * m.l[0])), fr(q.u[1] - fr(k * m.l[1])), fr(q.u[2] - fr(k * m.l[2]))];
  const ul = lowerR(m, q.u, fr);
  // -u_t = alpha W - beta^i u_i = W / s - 2H (l . u~)
  const mut = fr(fr(W / s) - fr(2 * m.H * lu));
  // -u_t - 1 = (W - 1) / s - (1 - alpha) - 2H (l . u~), with W - 1 = u^2 / (W + 1) and 1 - alpha = 2H / (s (s + 1))
  const mut1 = fr(fr(fr(u2 / fr(fr(W + 1) * s)) - fr(fr(2 * m.H) / fr(s * fr(s + 1)))) - fr(2 * m.H * lu));
  const bt = dotR(q.B, ul, fr);
  const bi: V3 = [fr(fr(q.B[0] + fr(bt * ui[0])) / ut), fr(fr(q.B[1] + fr(bt * ui[1])) / ut), fr(fr(q.B[2] + fr(bt * ui[2])) / ut)];
  // b_i = gamma_ij b^j + beta_i b^t, b_t = g_tt b^t + beta_i b^i (beta_i = 2H l_i, g_tt = -1 + 2H)
  const lb = dotR(m.l, bi, fr);
  const blo = lowerR(m, bi, fr);
  const h2 = fr(2 * m.H);
  const bl: V3 = [fr(blo[0] + fr(fr(h2 * m.l[0]) * bt)), fr(blo[1] + fr(fr(h2 * m.l[1]) * bt)), fr(blo[2] + fr(fr(h2 * m.l[2]) * bt))];
  const blt = fr(fr(fr(h2 * bt) - bt) + fr(h2 * lb));
  const b2 = fr(fr(dotLowR(m, q.B, q.B, fr) + fr(bt * bt)) / fr(ut * ut));
  return { W, ut, ui, ul, mut, mut1, bt, bi, bl, blt, b2 };
}

/** The stored state of a primitive state, E formed without the rest mass cancelling. */
export function primToCons(q: GrPrim, m: MetricAt, gamma: number, fr: Round = ID): GrCons & { e: number } {
  const k = kinematics(q, m, fr);
  const e = fr(q.p / (gamma - 1));
  const hot = fr(fr(e + q.p) + k.b2);
  const w = fr(q.rho + hot);
  const D = fr(q.rho * k.ut);
  const S: V3 = [0, 1, 2].map((i) => fr(fr(fr(w * k.ut) * k.ul[i]) - fr(k.bt * k.bl[i]))) as V3;
  // -T^t_t - D = rho u^t (-u_t - 1) + (e + p + b^2) u^t (-u_t) - (p + b^2 / 2) + b^t b_t
  const E = fr(fr(fr(fr(D * k.mut1) + fr(fr(hot * k.ut) * k.mut)) - fr(q.p + fr(0.5 * k.b2))) + fr(k.bt * k.blt));
  return { D, S, E, B: [...q.B] as V3, e };
}

/** T^{mu nu} (index 0 is t), for tests. */
export function stressEnergy(q: GrPrim, m: MetricAt, gamma: number, ginv: number[][]): number[][] {
  const k = kinematics(q, m);
  const u4 = [k.ut, ...k.ui];
  const b4 = [k.bt, ...k.bi];
  const w = q.rho + (gamma / (gamma - 1)) * q.p + k.b2;
  const pt = q.p + 0.5 * k.b2;
  const T: number[][] = [];
  for (let i = 0; i < 4; i++) {
    T.push([]);
    for (let j = 0; j < 4; j++) T[i].push(w * u4[i] * u4[j] + pt * ginv[i][j] - b4[i] * b4[j]);
  }
  return T;
}

/**
 * The normal observer's state: D_n = alpha D = rho W, alpha S_i, the field alpha B^i, and
 * tau_n = alpha^2 T^tt - D_n = E + (1 - alpha) D + beta^i S_i (T^t_t = -alpha^2 T^tt + beta^i T^t_i). From here the recovery is
 * special-relativistic MHD with gamma_ij in the dot products.
 */
export function toNormal(c: GrCons, m: MetricAt, fr: Round = ID): { D: number; S: V3; tau: number; B: V3 } {
  const s = fr(Math.sqrt(1 + 2 * m.H));
  const bS = fr(fr(fr(2 * m.H) * dotR(m.l, c.S, fr)) / fr(1 + 2 * m.H));
  const oml = fr(fr(2 * m.H) / fr(s * fr(s + 1)));
  return {
    D: fr(c.D / s),
    S: [fr(c.S[0] / s), fr(c.S[1] / s), fr(c.S[2] / s)],
    tau: fr(fr(c.E + fr(oml * c.D)) + bS),
    B: [fr(c.B[0] / s), fr(c.B[1] / s), fr(c.B[2] / s)],
  };
}

export interface GrRecovered extends GrPrim {
  e: number;
  floored: boolean;
  /** |f| at the end */
  residual: number;
}

export interface GrRecoverOptions extends RecoverOptions {}

/**
 * Recovery without a field: the Galeazzi et al. (2013) root find of sr.ts on the normal
 * observer's state, with |S|^2 = gamma^ij S_i S_j and u~^i along gamma^ij S_j.
 */
export function recoverHydro(c: GrCons, m: MetricAt, gamma: number, o: GrRecoverOptions = {}): GrRecovered {
  const fr = o.f32 ? Math.fround : ID;
  const n = toNormal(c, m, fr);
  const sn = fr(Math.sqrt(Math.max(dotUpR(m, n.S, n.S, fr), 0)));
  const r = srRecover({ D: n.D, S: [sn, 0, 0], tau: n.tau }, gamma, o);
  const z = r.u[0];
  const up = raiseR(m, n.S, fr);
  const k = sn > 0 ? fr(z / sn) : 0;
  return { rho: r.rho, u: [fr(up[0] * k), fr(up[1] * k), fr(up[2] * k)], p: r.p, B: [...c.B] as V3, e: r.e, floored: r.floored, residual: r.residual };
}

/** Root-find steps of recover() (a fixed count, as a shader takes). */
export const GR_ITERS = 24;
export const GR_W_MAX = 50;

/**
 * Recovery with a field (Kastaun, Kalinani & Ciolfi 2021, PRD 103, 023018), on the normal
 * observer's state. With q = tau / D, r_i = S_i / D, b^i = B^i / sqrt(D) and the unknown
 * mu = 1 / (h W):
 *
 *   x = 1 / (1 + mu b^2),   rbar^2 = r^2 x^2 + mu x (1 + x) (r.b)^2,
 *   qbar = q - b^2 / 2 - mu^2 x^2 (b^2 r^2 - (r.b)^2) / 2,
 *   v^2 = min(mu^2 rbar^2, v0^2),  W = 1 / sqrt(1 - v^2),  rho = D / W,
 *   eps = W (qbar - mu rbar^2) + v^2 W^2 / (1 + W),
 *   f(mu) = mu - 1 / (nu + rbar^2 mu),  nu = max(h / W, (1 + a)(1 + qbar - mu rbar^2)),  a = p / (rho (1 + eps)).
 *
 * f has one root in (0, mu+], mu+ = 1 if r < 1, else the root of mu sqrt(1 + rbar^2) = 1. Both
 * are found by bracketed regula falsi (Illinois) with a fixed number of steps.
 */
export function recover(c: GrCons, m: MetricAt, gamma: number, o: GrRecoverOptions = {}): GrRecovered {
  const fr = o.f32 ? Math.fround : ID;
  const rhoFloor = o.rhoFloor ?? 1e-12;
  const pFloor = o.pFloor ?? 1e-14;
  const iters = o.iters ?? GR_ITERS;
  const wMax = o.wMax ?? GR_W_MAX;
  const n = toNormal(c, m, fr);
  let floored = false;
  let D = fr(n.D);
  if (!(D >= rhoFloor)) {
    D = rhoFloor;
    floored = true;
  }
  const q = fr(n.tau / D);
  const ri: V3 = [fr(n.S[0] / D), fr(n.S[1] / D), fr(n.S[2] / D)];
  const sd = fr(Math.sqrt(D));
  const b: V3 = [fr(n.B[0] / sd), fr(n.B[1] / sd), fr(n.B[2] / sd)];
  const r2 = Math.max(dotUpR(m, ri, ri, fr), 0);
  const b2 = dotLowR(m, b, b, fr);
  const rb = dotR(ri, b, fr);
  const rb2 = fr(rb * rb);
  // b^2 r_perp^2 = b^2 r^2 - (r.b)^2 >= 0
  const b2rp2 = Math.max(fr(b2 * r2 - rb2), 0);
  const v02 = r2 / (1 + r2);
  const zMax2 = wMax * wMax - 1;

  const bars = (mu: number) => {
    const x = fr(1 / (1 + mu * b2));
    const rbar2 = fr(r2 * x * x + mu * x * (1 + x) * rb2);
    const qbar = fr(q - 0.5 * b2 - 0.5 * mu * mu * x * x * b2rp2);
    return { x, rbar2, qbar };
  };
  const state = (mu: number) => {
    const { x, rbar2, qbar } = bars(mu);
    const v2 = Math.min(fr(mu * mu * rbar2), v02);
    const W = fr(1 / Math.sqrt(1 - v2));
    const rho = fr(D / W);
    const eps = Math.max(fr(fr(W * fr(qbar - mu * rbar2)) + fr((v2 * W * W) / (1 + W))), 0);
    const a = ((gamma - 1) * eps) / (1 + eps);
    const h = 1 + gamma * eps;
    const nu = Math.max(fr(h / W), fr((1 + a) * (1 + qbar - mu * rbar2)));
    return { x, rbar2, qbar, v2, W, rho, eps, f: fr(mu - 1 / (nu + rbar2 * mu)) };
  };
  // Bracketed regula falsi with the Illinois modification; fl < 0 <= fh.
  const solve = (f: (mu: number) => number, lo0: number, hi0: number, n: number): number => {
    let lo = lo0;
    let hi = hi0;
    let fl = f(lo);
    let fh = f(hi);
    if (!(fh > 0)) return hi;
    if (!(fl < 0)) return lo;
    let side = 0;
    let mu = hi;
    for (let i = 0; i < n; i++) {
      mu = fr((lo * fh - hi * fl) / (fh - fl));
      if (!(mu > lo && mu < hi)) mu = 0.5 * (lo + hi);
      const fm = f(mu);
      if (fm === 0) return mu;
      if (fm > 0) {
        hi = mu;
        fh = fm;
        if (side === 1) fl *= 0.5;
        side = 1;
      } else {
        lo = mu;
        fl = fm;
        if (side === -1) fh *= 0.5;
        side = -1;
      }
    }
    return mu;
  };
  let muPlus = 1;
  if (r2 >= 1) muPlus = solve((mu) => fr(mu * Math.sqrt(1 + bars(mu).rbar2) - 1), 0, 1, iters);
  // (Widened by rounding: cold gas has its root at the bracket's end.)
  const mu = solve((x) => state(x).f, 0, Math.min(muPlus * (1 + 1e-6), 1), iters);
  const s = state(mu);
  let W = s.W;
  // v^i = mu x (r^i + mu (r.b) b^i)
  const rUp = raiseR(m, ri, fr);
  let u: V3 = [0, 1, 2].map((i) => fr(W * mu * s.x * (rUp[i] + mu * rb * b[i]))) as V3;
  const u2 = dotLowR(m, u, u, fr);
  if (u2 > zMax2) {
    const k = Math.sqrt(zMax2 / u2);
    u = [u[0] * k, u[1] * k, u[2] * k];
    W = wMax;
    floored = true;
  }
  const rho = Math.max(fr(D / W), rhoFloor);
  let p = fr((gamma - 1) * rho * s.eps);
  if (!(p >= pFloor)) {
    p = pFloor;
    floored = true;
  }
  return { rho, u, p, B: [...c.B] as V3, e: fr(p / (gamma - 1)), floored, residual: Math.abs(s.f) };
}

export interface GrFlux {
  D: number;
  S: V3;
  E: number;
  B: V3;
}

/**
 * The physical flux along the coordinate axis j: rho u^j, T^j_i, -T^j_t - rho u^j, and
 * b^i u^j - b^j u^i = B^i v^j - B^j v^i (v = u^i / u^t, the coordinate velocity).
 */
export function physFlux(q: GrPrim, m: MetricAt, gamma: number, j: number, k: Kin = kinematics(q, m)): GrFlux {
  const e = q.p / (gamma - 1);
  const w = q.rho + e + q.p + k.b2;
  const pt = q.p + 0.5 * k.b2;
  const uj = k.ui[j];
  const bj = k.bi[j];
  const S: V3 = [0, 1, 2].map((i) => w * uj * k.ul[i] - bj * k.bl[i]) as V3;
  S[j] += pt;
  // -T^j_t - rho u^j = rho u^j (-u_t - 1) + (e + p + b^2) u^j (-u_t) + b^j b_t
  const E = q.rho * uj * k.mut1 + (e + q.p + k.b2) * uj * k.mut + bj * k.blt;
  const B: V3 = [0, 1, 2].map((i) => k.bi[i] * uj - bj * k.ui[i]) as V3;
  B[j] = 0;
  return { D: q.rho * uj, S, E, B };
}

/**
 * The fastest wave speeds along the coordinate axis j. In the normal observer's frame, with
 * a = c^2 / (W^2 (1 - c^2)) and v^j = u~^j / W,
 *   lambda' = (v^j +- sqrt(a (gamma^jj (1 + a) - v^j v^j))) / (1 + a)
 * (Banyuls et al. 1997's speeds written without 1 - v^2), and lambda = alpha lambda' - beta^j.
 * c^2 is the sound speed squared, or with a field Gammie et al. (2003)'s bound on the fast
 * speed, c_s^2 + v_A^2 - c_s^2 v_A^2, v_A^2 = b^2 / (rho h + b^2).
 */
export function waveSpeeds(q: GrPrim, m: MetricAt, gamma: number, j: number, k: Kin = kinematics(q, m)): [number, number] {
  const rhoh = q.rho + (gamma / (gamma - 1)) * q.p;
  const cs2 = (gamma * q.p) / rhoh;
  const va2 = k.b2 / (rhoh + k.b2);
  const c2 = cs2 + va2 - cs2 * va2;
  const a = c2 / (k.W * k.W * (1 - c2));
  const vj = q.u[j] / k.W;
  const gjj = 1 - (2 * m.H * m.l[j] * m.l[j]) / (1 + 2 * m.H);
  const root = Math.sqrt(Math.max(a * (gjj * (1 + a) - vj * vj), 0));
  const s = sOf(m);
  const beta = (2 * m.H * m.l[j]) / (1 + 2 * m.H);
  return [(vj - root) / ((1 + a) * s) - beta, (vj + root) / ((1 + a) * s) - beta];
}

/** HLLE flux along axis j between the face states l and r, with the metric at the face. */
export function hlleFlux(l: GrPrim, r: GrPrim, m: MetricAt, gamma: number, j: number): GrFlux {
  const kl = kinematics(l, m);
  const kr = kinematics(r, m);
  const [lm, lp] = waveSpeeds(l, m, gamma, j, kl);
  const [rm, rp] = waveSpeeds(r, m, gamma, j, kr);
  const sl = Math.min(lm, rm);
  const sr = Math.max(lp, rp);
  const fl = physFlux(l, m, gamma, j, kl);
  const fr = physFlux(r, m, gamma, j, kr);
  if (sl >= 0) return fl;
  if (sr <= 0) return fr;
  const ul = primToCons(l, m, gamma);
  const ur = primToCons(r, m, gamma);
  const inv = 1 / (sr - sl);
  const mix = (a: number, b: number, ua: number, ub: number) => (sr * a - sl * b + sl * sr * (ub - ua)) * inv;
  return {
    D: mix(fl.D, fr.D, ul.D, ur.D),
    S: [0, 1, 2].map((i) => mix(fl.S[i], fr.S[i], ul.S[i], ur.S[i])) as V3,
    E: mix(fl.E, fr.E, ul.E, ur.E),
    B: [0, 1, 2].map((i) => (i === j ? 0 : mix(fl.B[i], fr.B[i], ul.B[i], ur.B[i]))) as V3,
  };
}

/**
 * HLLC flux of gas without a field along the coordinate axis j, through the orthonormal frame of
 * the normal observer at the face (Pons et al. 1998; White, Stone & Gammie 2016; plan stage 7;
 * hydro/riemann/gr_hllc.wgsl). With the axes turned so that j is x, g = sqrt(gamma^xx) and
 * q = |(l_y, l_z)|, the frame's covectors are
 *   e^x = dx / g,   e^y = (m + 2H q l) / sqrt(1 + 2H q^2),   e^z = k,
 * m the unit vector along (0, l_y, l_z) and k = x cross m: the last two span the face, so the
 * first is its unit normal. There the gas is special relativity's (u^a = e^a_i u~^i), and the
 * face moves at xi = beta^x / (alpha g). With F' = F - xi U of the flat problem's solution at
 * that speed (sr.ts hllcFlux, whose contact is taken at rest when it is within rounding of xi),
 *   F_D = g F'_D,   F_{S_i} = g e^a_i F'_a,   F_E = g (alpha F'_tau - (1 - alpha) F'_D) - beta^i F_{S_i},
 * the last of -T^x_t = -alpha T^x_nu n^nu - beta^i T^x_i with E = tau + D on both sides.
 * wHll blends toward HLLE in the same frame, which is hlleFlux's.
 */
export function hllcFlux(l: GrPrim, r: GrPrim, m: MetricAt, gamma: number, j: number, wHll = 0): GrFlux {
  const ax = [j, (j + 1) % 3, (j + 2) % 3];
  const rot = (v: V3): V3 => [v[ax[0]], v[ax[1]], v[ax[2]]];
  const unrot = (v: V3): V3 => {
    const o: V3 = [0, 0, 0];
    ax.forEach((a, i) => (o[a] = v[i]));
    return o;
  };
  const dot = (a: V3, b: V3) => a[0] * b[0] + a[1] * b[1] + a[2] * b[2];
  const h2 = 2 * m.H;
  const L = rot(m.l);
  const s = Math.sqrt(1 + h2);
  const g = Math.sqrt(1 - (h2 * L[0] * L[0]) / (1 + h2));
  const xi = (h2 * L[0]) / (s * g);
  const q = Math.hypot(L[1], L[2]);
  const mm: V3 = q > 1e-12 ? [0, L[1] / q, L[2] / q] : [0, 1, 0];
  const kk: V3 = [0, -mm[2], mm[1]];
  const ny = Math.sqrt(1 + h2 * q * q);
  const frame = (p: GrPrim): SrPrim => {
    const u = rot(p.u);
    return { rho: p.rho, u: [u[0] / g, (dot(mm, u) + h2 * q * dot(L, u)) / ny, dot(kk, u)], p: p.p };
  };
  const a = frame(l);
  const b = frame(r);
  const [lm, lp] = srWaveSpeeds(a, 0, gamma);
  const [rm, rp] = srWaveSpeeds(b, 0, gamma);
  const sl = Math.min(lm, rm);
  const sr = Math.max(lp, rp);
  const fl = srPhysFlux(a, gamma, 0);
  const fr = srPhysFlux(b, gamma, 0);
  const ul = srPrimToCons(a, gamma);
  const ur = srPrimToCons(b, gamma);
  // F - xi U of the flat problem: (D, S, tau).
  let fD: number;
  let fS: V3;
  let fT: number;
  if (xi <= sl || xi >= sr) {
    const f = xi <= sl ? fl : fr;
    const u = xi <= sl ? ul : ur;
    fD = f.D - xi * u.D;
    fS = [0, 1, 2].map((i) => f.S[i] - xi * u.S[i]) as V3;
    fT = f.tau - xi * u.tau;
  } else {
    const inv = 1 / (sr - sl);
    const hf = (x: number, y: number, ux: number, uy: number) => (sr * x - sl * y + sl * sr * (uy - ux)) * inv;
    const hu = (ux: number, uy: number, x: number, y: number) => (sr * uy - sl * ux - (y - x)) * inv;
    const hD = hf(fl.D, fr.D, ul.D, ur.D) - xi * hu(ul.D, ur.D, fl.D, fr.D);
    const hS = [0, 1, 2].map((i) => hf(fl.S[i], fr.S[i], ul.S[i], ur.S[i]) - xi * hu(ul.S[i], ur.S[i], fl.S[i], fr.S[i])) as V3;
    const hT = hf(fl.tau, fr.tau, ul.tau, ur.tau) - xi * hu(ul.tau, ur.tau, fl.tau, fr.tau);
    const E = hu(ul.tau + ul.D, ur.tau + ur.D, fl.tau + fl.D, fr.tau + fr.D);
    const FE = hf(fl.tau + fl.D, fr.tau + fr.D, ul.tau + ul.D, ur.tau + ur.D);
    const mo = hu(ul.S[0], ur.S[0], fl.S[0], fr.S[0]);
    const Fm = hf(fl.S[0], fr.S[0], ul.S[0], ur.S[0]);
    const bb = E + Fm;
    const lsRaw = (2 * mo) / (bb + Math.sqrt(Math.max(bb * bb - 4 * FE * mo, 0)));
    const w2 = Math.max(1 + dot(a.u, a.u), 1 + dot(b.u, b.u));
    const ls = Math.abs(lsRaw - xi) < SR_CONTACT_SNAP * w2 ? xi : lsRaw;
    const ps = Fm - FE * ls;
    const left = ls >= xi;
    const p = left ? a : b;
    const u = left ? ul : ur;
    const f = left ? fl : fr;
    const S = left ? sl : sr;
    const vn = p.u[0] / Math.sqrt(1 + dot(p.u, p.u));
    const k = (ls - vn) / (S - ls);
    const dD = u.D * k;
    const dS: V3 = [u.S[0] * k + (ps - p.p) / (S - ls), u.S[1] * k, u.S[2] * k];
    const dE = (u.tau + u.D) * k + (ps * ls - p.p * vn) / (S - ls);
    const cD = f.D - xi * u.D + (S - xi) * dD;
    const cS = [0, 1, 2].map((i) => f.S[i] - xi * u.S[i] + (S - xi) * dS[i]) as V3;
    const cT = f.tau - xi * u.tau + (S - xi) * (dE - dD);
    const mix = (x: number, y: number) => x + (y - x) * wHll;
    fD = mix(cD, hD);
    fS = [0, 1, 2].map((i) => mix(cS[i], hS[i])) as V3;
    fT = mix(cT, hT);
  }
  const Sx: V3 = [0, 1, 2].map((i) => (i === 0 ? fS[0] : 0) + g * ((fS[1] * (mm[i] + h2 * q * L[i])) / ny + fS[2] * kk[i])) as V3;
  const E = g * (fT / s - (h2 / (s * (s + 1))) * fD) - (h2 / (1 + h2)) * dot(L, Sx);
  return { D: g * fD, S: unrot(Sx), E, B: [0, 0, 0] };
}

/**
 * The momentum source, (1/2) T^{mu nu} d_i g_{mu nu}. With g = eta + 2 H l l, l null and its
 * spatial part a unit vector (so the pressure's term drops out):
 *   s_i = d_i H [w (u.l)^2 - (b.l)^2] + 2H [w (u.l) u^j - (b.l) b^j] d_i l_j,
 * w = rho h + b^2, u.l = u^t + u^j l_j. Every term carries H or its gradient.
 */
export function source(q: GrPrim, m: MetricAt, gamma: number, k: Kin = kinematics(q, m)): V3 {
  if (m.H === 0) return [...ZERO] as V3;
  const w = q.rho + (gamma / (gamma - 1)) * q.p + k.b2;
  const ul = k.ut + dot(k.ui, m.l);
  const bl = k.bt + dot(k.bi, m.l);
  const a = w * ul * ul - bl * bl;
  const v: V3 = [w * ul * k.ui[0] - bl * k.bi[0], w * ul * k.ui[1] - bl * k.bi[1], w * ul * k.ui[2] - bl * k.bi[2]];
  return [0, 1, 2].map((i) => m.dH[i] * a + 2 * m.H * dot(v, m.dl[i])) as V3;
}
