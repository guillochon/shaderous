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

import { dotLow, dotUp, lower, oneMinusLapse, raise, sOf, type MetricAt, type V3 } from './gr_metric';
import { recover as srRecover, type RecoverOptions } from './sr';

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

export function kinematics(q: GrPrim, m: MetricAt): Kin {
  const u2 = dotLow(m, q.u, q.u);
  const W = Math.sqrt(1 + u2);
  const s = sOf(m);
  const lu = dot(m.l, q.u);
  const ut = W * s;
  const k = (2 * m.H * W) / s;
  const ui: V3 = [q.u[0] - k * m.l[0], q.u[1] - k * m.l[1], q.u[2] - k * m.l[2]];
  const ul = lower(m, q.u);
  // -u_t = alpha W - beta^i u_i = W / s - 2H (l . u~)
  const mut = W / s - 2 * m.H * lu;
  // -u_t - 1 = (W - 1) / s - (1 - alpha) - 2H (l . u~), with W - 1 = u^2 / (W + 1)
  const mut1 = u2 / ((W + 1) * s) - oneMinusLapse(m) - 2 * m.H * lu;
  const bt = dot(q.B, ul);
  const bi: V3 = [(q.B[0] + bt * ui[0]) / ut, (q.B[1] + bt * ui[1]) / ut, (q.B[2] + bt * ui[2]) / ut];
  // b_i = gamma_ij b^j + beta_i b^t, b_t = g_tt b^t + beta_i b^i (beta_i = 2H l_i, g_tt = -1 + 2H)
  const lb = dot(m.l, bi);
  const blo = lower(m, bi);
  const bl: V3 = [blo[0] + 2 * m.H * m.l[0] * bt, blo[1] + 2 * m.H * m.l[1] * bt, blo[2] + 2 * m.H * m.l[2] * bt];
  const blt = (-1 + 2 * m.H) * bt + 2 * m.H * lb;
  const b2 = (dotLow(m, q.B, q.B) + bt * bt) / (ut * ut);
  return { W, ut, ui, ul, mut, mut1, bt, bi, bl, blt, b2 };
}

/** The stored state of a primitive state, E formed without the rest mass cancelling. */
export function primToCons(q: GrPrim, m: MetricAt, gamma: number): GrCons & { e: number } {
  const k = kinematics(q, m);
  const e = q.p / (gamma - 1);
  const w = q.rho + e + q.p + k.b2;
  const D = q.rho * k.ut;
  const S: V3 = [0, 1, 2].map((i) => w * k.ut * k.ul[i] - k.bt * k.bl[i]) as V3;
  // -T^t_t - D = rho u^t (-u_t - 1) + (e + p + b^2) u^t (-u_t) - (p + b^2 / 2) + b^t b_t
  const E = D * k.mut1 + (e + q.p + k.b2) * k.ut * k.mut - (q.p + 0.5 * k.b2) + k.bt * k.blt;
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
export function toNormal(c: GrCons, m: MetricAt): { D: number; S: V3; tau: number; B: V3 } {
  const s = sOf(m);
  const bS = (2 * m.H * dot(m.l, c.S)) / (1 + 2 * m.H);
  return {
    D: c.D / s,
    S: [c.S[0] / s, c.S[1] / s, c.S[2] / s],
    tau: c.E + oneMinusLapse(m) * c.D + bS,
    B: [c.B[0] / s, c.B[1] / s, c.B[2] / s],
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
  const n = toNormal(c, m);
  const sn = Math.sqrt(Math.max(dotUp(m, n.S, n.S), 0));
  const r = srRecover({ D: n.D, S: [sn, 0, 0], tau: n.tau }, gamma, o);
  const z = r.u[0];
  const up = raise(m, n.S);
  const k = sn > 0 ? z / sn : 0;
  return { rho: r.rho, u: [up[0] * k, up[1] * k, up[2] * k], p: r.p, B: [...c.B] as V3, e: r.e, floored: r.floored, residual: r.residual };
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
  const fr = o.f32 ? Math.fround : (x: number) => x;
  const rhoFloor = o.rhoFloor ?? 1e-12;
  const pFloor = o.pFloor ?? 1e-14;
  const iters = o.iters ?? GR_ITERS;
  const wMax = o.wMax ?? GR_W_MAX;
  const n = toNormal(c, m);
  let floored = false;
  let D = fr(n.D);
  if (!(D >= rhoFloor)) {
    D = rhoFloor;
    floored = true;
  }
  const q = fr(n.tau / D);
  const ri: V3 = [fr(n.S[0] / D), fr(n.S[1] / D), fr(n.S[2] / D)];
  const sd = Math.sqrt(D);
  const b: V3 = [fr(n.B[0] / sd), fr(n.B[1] / sd), fr(n.B[2] / sd)];
  const r2 = fr(Math.max(dotUp(m, ri, ri), 0));
  const b2 = fr(dotLow(m, b, b));
  const rb = fr(dot(ri, b));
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
  const rUp = raise(m, ri);
  let u: V3 = [0, 1, 2].map((i) => fr(W * mu * s.x * (rUp[i] + mu * rb * b[i]))) as V3;
  const u2 = dotLow(m, u, u);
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
