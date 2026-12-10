// Float64 relativistic HLLD (Mignone, Ugliano & Bodo 2009, MNRAS 393, 1141; "MUB"), in flat
// space and, through the orthonormal frame of the normal observer at a face, on a Kerr-Schild
// metric (plans/general-relativity.md stage 7; docs/numerics.md section 31). The GPU's is
// mhd/riemann/rel_hlld.wgsl, which this mirrors step by step.
//
// Five waves: the two fast waves (speeds lL, lR, the HLLE estimates), two Alfven waves and the
// contact. Between a fast wave and the Alfven wave on its side the state ("a") follows from the
// jump across the fast wave once the total pressure p there is known; between the Alfven waves
// the state ("c") has one field and one velocity. p is the one unknown: the root of
// f(p) = v^x_cR - v^x_cL, the normal velocities the two sides give the contact.
//
// With R = lambda U - F of the outer state (U = (D, m, E, B), E the energy with the rest mass):
//   A = R_mx - l R_E + p (1 - l^2),  G = R_By^2 + R_Bz^2,  C = R_my R_By + R_mz R_Bz,
//   Q = -A - G + Bx^2 (1 - l^2),     X = Bx (A l Bx + C) - (A + G) (l p + R_E),
//   v^x = [Bx (A Bx + l C) - (A + G) (p + R_mx)] / X,
//   v^k = [Q R_mk + R_Bk (C + Bx (l R_mx - R_E))] / X  (k = y, z),
//   B^k = (R_Bk - Bx v^k) / (l - v^x),   w = p + (R_E - v.R_m) / (l - v^x),
//   D = R_D / (l - v^x),  E = (R_E + p v^x - (v.B) Bx) / (l - v^x),  m = (E + p) v - (v.B) B.
// Across the Alfven wave, with eta = -+ sign(Bx) sqrt(w) (left, right):
//   K^k = (R_mk + p delta_kx + R_Bk eta) / (l p + R_E + Bx eta),   its speed l_a = K^x,
//   B_c^k = ([B^k (l_a - v^x) + Bx v^k]_aR - [..]_aL) / (l_aR - l_aL),
//   v_c^k = K^k - B_c^k (1 - K^2) / (eta - K.B_c),
// and f(p) = dK [1 - Bx (Y_R - Y_L)], Y = (1 - K^2) / (eta dK - K.(dK B_c)), dK = l_aR - l_aL,
// which is f without the division by dK (it stays finite as Bx goes to zero, where the Alfven
// waves and the contact merge and f = v^x_aR - v^x_aL).
// The root is found by secant steps from two guesses; f has a second root, where the Alfven
// waves coincide (dK = 0), which is refused. Where no root with the fan's pattern is found
// the flux is HLLE's (MUB section 3.4: strong rotations of a field nearly along the face,
// and gas that parts faster than the fan can fill).
//
// The energy is carried as tau = E - D throughout where a state or a flux is formed, so that
// slow gas loses nothing to the rest mass: tau_a (l - v^x) = R_tau + p v^x - (v.B) Bx, and
// tau_c (l_a - v^x_c) = (l_a - v^x_a) tau_a + p (v^x_c - v^x_a) - ((v.B)_c - (v.B)_a) Bx.
import { FLAT, type MetricAt, type V3 } from './gr_metric';
import { physFlux, primToCons, recover, waveSpeeds, type GrFlux, type GrPrim } from './grmhd';

const dot = (a: V3, b: V3) => a[0] * b[0] + a[1] * b[1] + a[2] * b[2];

/** A state or a flux of the flat problem: (D, m, tau, B). */
export interface U8 { D: number; m: V3; tau: number; B: V3 }
const lin = (a: number, x: U8, b: number, y: U8): U8 => ({
  D: a * x.D + b * y.D,
  m: [0, 1, 2].map((i) => a * x.m[i] + b * y.m[i]) as V3,
  tau: a * x.tau + b * y.tau,
  B: [0, 1, 2].map((i) => a * x.B[i] + b * y.B[i]) as V3,
});

/**
 * What a fast wave of speed l carries of the state q beside it: R = l U - F and A at no
 * pressure, formed from the gas's speed through the wave, dl = l - v^x, so that single
 * precision loses nothing where the gas is cold and fast (l U and F nearly cancel there):
 *   R_D = dl D,   R_mk = dl m^k + Bx (B^k / W^2 + (v.B) v^k) - pt delta_kx,
 *   R_tau = dl tau - pt v^x + (v.B) Bx,   R_Bk = dl B^k + Bx v^k,
 *   A = -dl^2 (E + pt) - 2 dl (v.B) Bx + Bx^2 / W^2 + (p - pt) (1 - l^2),
 * with pt = p_gas + b^2 / 2 the state's own total pressure.
 */
export interface FastSide { l: number; R: U8; A0: number; pt: number; U: U8 }
export function fastSide(q: GrPrim, gamma: number, l: number): FastSide {
  const W2 = 1 + dot(q.u, q.u);
  const W = Math.sqrt(W2);
  const v: V3 = [q.u[0] / W, q.u[1] / W, q.u[2] / W];
  const vB = dot(v, q.B);
  const pt = q.p + 0.5 * (dot(q.B, q.B) / W2 + vB * vB);
  const c = primToCons(q, FLAT, gamma);
  const Bx = q.B[0];
  const dl = l - v[0];
  const R: U8 = {
    D: dl * c.D,
    m: [0, 1, 2].map((k) => dl * c.S[k] + Bx * (q.B[k] / W2 + vB * v[k]) - (k === 0 ? pt : 0)) as V3,
    tau: dl * c.E - pt * v[0] + vB * Bx,
    B: [l * Bx, dl * q.B[1] + Bx * v[1], dl * q.B[2] + Bx * v[2]],
  };
  const A0 = -dl * dl * (c.E + c.D + pt) - 2 * dl * vB * Bx + (Bx * Bx) / W2 - pt * (1 - l * l);
  return { l, R, A0, pt, U: { D: c.D, m: c.S, tau: c.E, B: [...q.B] as V3 } };
}

/** The state between a fast wave and the Alfven wave behind it, for the total pressure p. */
export interface StateA { v: V3; B: V3; w: number; D: number; tau: number; m: V3; vB: number; K: V3; eta: number; ok: boolean }
export function stateA(p: number, sd: FastSide, Bx: number, side: -1 | 1): StateA {
  const R = sd.R;
  const l = sd.l;
  const RE = R.tau + R.D;
  const A = sd.A0 + p * (1 - l * l);
  const G = R.B[1] * R.B[1] + R.B[2] * R.B[2];
  const C = R.m[1] * R.B[1] + R.m[2] * R.B[2];
  const Q = -A - G + Bx * Bx * (1 - l * l);
  const X = Bx * (A * l * Bx + C) - (A + G) * (l * p + RE);
  const vx = (Bx * (A * Bx + l * C) - (A + G) * (p + R.m[0])) / X;
  const vy = (Q * R.m[1] + R.B[1] * (C + Bx * (l * R.m[0] - RE))) / X;
  const vz = (Q * R.m[2] + R.B[2] * (C + Bx * (l * R.m[0] - RE))) / X;
  const dv = l - vx;
  const B: V3 = [Bx, (R.B[1] - Bx * vy) / dv, (R.B[2] - Bx * vz) / dv];
  const v: V3 = [vx, vy, vz];
  const w = p + (RE - dot(v, R.m)) / dv;
  const vB = dot(v, B);
  const D = R.D / dv;
  const tau = (R.tau + p * vx - vB * Bx) / dv;
  const m = [0, 1, 2].map((i) => (tau + D + p) * v[i] - vB * B[i]) as V3;
  const eta = side * (Bx >= 0 ? 1 : -1) * Math.sqrt(Math.max(w, 0));
  const den = l * p + RE + Bx * eta;
  const K: V3 = [(R.m[0] + p + l * Bx * eta) / den, (R.m[1] + R.B[1] * eta) / den, (R.m[2] + R.B[2] * eta) / den];
  const ok = Number.isFinite(vx + vy + vz + w + K[0] + K[1] + K[2]) && w > p && dot(v, v) < 1 && D > 0;
  return { v, B, w, D, tau, m, vB, K, eta, ok };
}

/** The state between the Alfven waves on one side, from that side's a state and the field there. */
export interface StateC { v: V3; D: number; tau: number; m: V3; ok: boolean }
export function stateC(p: number, a: StateA, Bc: V3): StateC {
  const K2 = dot(a.K, a.K);
  const k = (1 - K2) / (a.eta - dot(a.K, Bc));
  const v: V3 = [a.K[0] - Bc[0] * k, a.K[1] - Bc[1] * k, a.K[2] - Bc[2] * k];
  const la = a.K[0];
  const D = (a.D * (la - a.v[0])) / (la - v[0]);
  const vB = dot(v, Bc);
  const tau = ((la - a.v[0]) * a.tau + p * (v[0] - a.v[0]) - (vB - a.vB) * Bc[0]) / (la - v[0]);
  const m = [0, 1, 2].map((i) => (tau + D + p) * v[i] - vB * Bc[i]) as V3;
  return { v, D, tau, m, ok: Number.isFinite(v[0] + v[1] + v[2] + D + tau) && dot(v, v) < 1 && D > 0 };
}

/** f(p) of the header, with the two a states and dK B_c it was formed from. */
export function hlldResidual(p: number, sL: FastSide, sR: FastSide, Bx: number) {
  const aL = stateA(p, sL, Bx, -1);
  const aR = stateA(p, sR, Bx, 1);
  const dK = aR.K[0] - aL.K[0];
  const Bh: V3 = [
    dK * Bx,
    aR.B[1] * (aR.K[0] - aR.v[0]) + Bx * aR.v[1] - (aL.B[1] * (aL.K[0] - aL.v[0]) + Bx * aL.v[1]),
    aR.B[2] * (aR.K[0] - aR.v[0]) + Bx * aR.v[2] - (aL.B[2] * (aL.K[0] - aL.v[0]) + Bx * aL.v[2]),
  ];
  const Y = (a: StateA) => (1 - dot(a.K, a.K)) / (a.eta * dK - dot(a.K, Bh));
  // (No normal field: K^x is the gas's own speed on each side, and f their difference.)
  const f = Bx === 0 ? dK : dK * (1 - Bx * (Y(aR) - Y(aL)));
  return { f, aL, aR, dK, Bh };
}

/** How many secant steps the root find takes at most, and where it stops (a share of p, and of the fast speeds' spread for f). */
export const HLLD_ITERS = 20;
export const HLLD_TOL = 1e-11;
/** Below this dK (a share of the fast waves' spread) the Alfven waves and the contact are one wave. */
export const HLLD_MERGED = 1e-9;

/**
 * iters, tol: the secant steps at most and where they stop (a share of p, and of dK for f).
 * accept: how well a root must hold (a share of the fast waves' spread, and of dK for f).
 * merged: the dK, as a share of that spread, below which the Alfven waves and the contact are one.
 * The GPU's (mhd/riemann/rel_hlld.wgsl) are HLLD_GPU.
 */
export interface HlldOptions { iters?: number; tol?: number; accept?: number; merged?: number; retry?: boolean }
export const HLLD_GPU: HlldOptions = { iters: 10, tol: 1e-6, accept: 1e-4, merged: 1e-5 };
/** why: which check sent it to HLLE (for tests). */
export interface HlldOut { F: U8; fallback: boolean; iters: number; vs: number; p: number; why?: string }

/**
 * F - xi U of the flat problem between the sides a and b (u = W v, the same B[0]) at the speed
 * xi. Falls back to HLLE (fallback: true) where the root find or the wave pattern fails; wHll
 * blends toward HLLE. vs is the speed of the gas that crosses.
 */
export function hlldFlat(a: GrPrim, b: GrPrim, gamma: number, xi = 0, wHll = 0, o: HlldOptions = {}): HlldOut {
  const Bx = a.B[0];
  const flux = (q: GrPrim): U8 => {
    const f = physFlux(q, FLAT, gamma, 0);
    return { D: f.D, m: f.S, tau: f.E, B: f.B };
  };
  const [lm, lp] = waveSpeeds(a, FLAT, gamma, 0);
  const [rm, rp] = waveSpeeds(b, FLAT, gamma, 0);
  const lL = Math.min(lm, rm);
  const lR = Math.max(lp, rp);
  const sL = fastSide(a, gamma, lL);
  const sR = fastSide(b, gamma, lR);
  const UL = sL.U;
  const UR = sR.U;
  const FL = flux(a);
  const FR = flux(b);
  const vn = (q: GrPrim) => q.u[0] / Math.sqrt(1 + dot(q.u, q.u));
  if (xi <= lL) return { F: lin(1, FL, -xi, UL), fallback: false, iters: 0, vs: vn(a), p: 0 };
  if (xi >= lR) return { F: lin(1, FR, -xi, UR), fallback: false, iters: 0, vs: vn(b), p: 0 };
  const inv = 1 / (lR - lL);
  const Uh = lin(inv, lin(lR, UR, -lL, UL), -inv, lin(1, FR, -1, FL));
  const Fh = lin(inv, lin(lR, FL, -lL, FR), lL * lR * inv, lin(1, UR, -1, UL));
  const hlle: HlldOut = { F: lin(1, Fh, -xi, Uh), fallback: true, iters: 0, vs: Fh.D / Math.max(Uh.D, 1e-300), p: 0 };
  if (wHll >= 1) return hlle;
  const fb = (why: string): HlldOut => ({ ...hlle, why });

  const tol = o.tol ?? HLLD_TOL;
  const maxIt = o.iters ?? HLLD_ITERS;
  const span = lR - lL;
  const accept = o.accept ?? 1e-6;
  const eps = accept * span;
  const res = (p: number) => hlldResidual(p, sL, sR, Bx);
  type Res = ReturnType<typeof res>;
  let iters = 0;
  // Secant steps on f from two guesses, the better one last.
  const solve = (p1: number, p2: number): { p: number; r: Res; why?: string } => {
    let pa = p1;
    let ra = res(pa);
    let pb = p2;
    let rb = res(pb);
    if (Math.abs(ra.f) < Math.abs(rb.f) || !Number.isFinite(rb.f)) {
      [pa, pb] = [pb, pa];
      [ra, rb] = [rb, ra];
    }
    // (f carries the factor dK: the test is of what multiplies it, the two sides' difference
    // in the contact's speed. Already the root between equal states, or at a jump the solver holds.)
    for (let n = 0; n < maxIt && Math.abs(rb.f) > tol * Math.abs(rb.dK); n++, iters++) {
      if (!Number.isFinite(rb.f)) return { p: pb, r: rb, why: 'nan' };
      if (Math.abs(pb - pa) <= tol * Math.abs(pb)) break;
      const dp = (-rb.f * (pb - pa)) / (rb.f - ra.f);
      pa = pb;
      ra = rb;
      // (A step past zero pressure goes halfway there instead.)
      pb = Number.isFinite(dp) ? Math.max(pb + dp, 0.5 * pb) : NaN;
      if (!(pb > 0) || !Number.isFinite(pb)) return { p: pb, r: rb, why: 'p<0' };
      rb = res(pb);
      // Rounding's floor: a step that no longer brings f down, from a pressure that already
      // holds, is the last, and the pressure before it the answer.
      if (Math.abs(rb.f) >= Math.abs(ra.f) && Math.abs(ra.f) <= accept * Math.abs(ra.dK)) {
        pb = pa;
        rb = ra;
        break;
      }
    }
    return { p: pb, r: rb };
  };
  // What a root must have to be the fan's: both outer states physical, the Alfven waves inside
  // the fast waves and in order. f also vanishes where the two Alfven waves coincide (dK = 0),
  // which is the fan's only where the gas on the two sides of them moves at one speed, as it
  // does with no normal field.
  const isMerged = (r: Res) => r.dK <= (o.merged ?? HLLD_MERGED) * span;
  const check = (q: { r: Res; why?: string }): string | null => {
    const r = q.r;
    if (q.why) return q.why;
    if (!r.aL.ok || !r.aR.ok) return 'a';
    if (!Number.isFinite(r.f) || !(Math.abs(r.f) <= eps)) return 'root';
    if (r.aL.K[0] < lL - eps || r.aR.K[0] > lR + eps || r.dK < -eps) return 'alfven';
    if (isMerged(r) ? Math.abs(r.aR.v[0] - r.aL.v[0]) > eps : Math.abs(r.f) > accept * r.dK) return 'spurious';
    return null;
  };
  // First guesses: the mean of the two sides' total pressures (the answer between equal
  // states) and the three-wave solver's (the answer with no normal field).
  const pm = 0.5 * (sL.pt + sR.pt);
  if (!(pm > 0) || !Number.isFinite(pm)) return fb('guess');
  let pc = pm * 1.025;
  {
    const Eh = Uh.tau + Uh.D;
    const FEh = Fh.tau + Fh.D;
    const b1 = Eh - Fh.m[0];
    const b0 = Uh.m[0] * FEh - Fh.m[0] * Eh;
    const disc = b1 * b1 - 4 * b0;
    // (The positive root of p^2 + b1 p + b0 = 0, MUB equation 55, without the cancellation.)
    const q = (-2 * b0) / (b1 + Math.sqrt(Math.max(disc, 0)));
    if (disc >= 0 && q > 0 && Math.abs(q - pm) > 1e-3 * pm) pc = q;
  }
  let sol = solve(pc, pm);
  let why = check(sol);
  if (why && o.retry !== false) {
    // Once more from the total pressure of the HLL state (MUB section 3.4's guess where the
    // normal field is strong): the secant steps often reach the fan's root from there when
    // they reached the other root, or none, from the first pair.
    const rec = recover({ D: Uh.D, S: Uh.m, E: Uh.tau, B: Uh.B }, FLAT, gamma);
    const Wh2 = 1 + dot(rec.u, rec.u);
    const vBh = dot(rec.u, Uh.B) / Math.sqrt(Wh2);
    const ph = rec.p + 0.5 * (dot(Uh.B, Uh.B) / Wh2 + vBh * vBh);
    if (ph > 0 && Number.isFinite(ph)) {
      sol = solve(ph * 1.025, ph);
      why = check(sol);
    }
  }
  if (why) return fb(why);
  const p = sol.p;
  const rb = sol.r;
  const { aL, aR, dK, Bh } = rb;
  const merged = isMerged(rb);

  const UaL: U8 = { D: aL.D, m: aL.m, tau: aL.tau, B: aL.B };
  const UaR: U8 = { D: aR.D, m: aR.m, tau: aR.tau, B: aR.B };
  // F_a - xi U_a = F_K + l_K (U_a - U_K) - xi U_a = (l_K - xi) U_a - R_K; the mass's is
  // D (v^x - xi), the same thing, without the difference of two large terms where the gas
  // barely crosses the face.
  const fa = (sd: FastSide, A: StateA, Ua: U8): U8 => ({ ...lin(sd.l - xi, Ua, -1, sd.R), D: A.D * (A.v[0] - xi) });
  let out: U8;
  let vs: number;
  const done = (F: U8, v: number): HlldOut => {
    if (!Number.isFinite(F.D + F.m[0] + F.m[1] + F.m[2] + F.tau + F.B[1] + F.B[2])) return fb('flux');
    return { F: wHll > 0 ? lin(1 - wHll, F, wHll, hlle.F) : F, fallback: false, iters, vs: v, p };
  };
  if (merged) {
    // One wave at the mean of the three: an a state on either side of it.
    const lc = 0.5 * (aL.K[0] + aR.K[0]);
    out = xi <= lc ? fa(sL, aL, UaL) : fa(sR, aR, UaR);
    vs = lc;
  } else {
    // (The states between the Alfven waves are checked whichever state the face is in: a root
    // without them is not the fan's.)
    const Bc: V3 = [Bx, Bh[1] / dK, Bh[2] / dK];
    const cL = stateC(p, aL, Bc);
    const cR = stateC(p, aR, Bc);
    if (!cL.ok || !cR.ok) return fb('c');
    const lc = 0.5 * (cL.v[0] + cR.v[0]);
    if (lc < aL.K[0] - eps || lc > aR.K[0] + eps) return fb('order');
    if (xi <= aL.K[0]) return done(fa(sL, aL, UaL), aL.v[0]);
    if (xi >= aR.K[0]) return done(fa(sR, aR, UaR), aR.v[0]);
    const left = xi <= lc;
    const c = left ? cL : cR;
    const A = left ? aL : aR;
    const Ua = left ? UaL : UaR;
    const Uc: U8 = { D: c.D, m: c.m, tau: c.tau, B: Bc };
    const sd = left ? sL : sR;
    // F_c - xi U_c = F_a + l_a (U_c - U_a) - xi U_c = (l_K - l_a) U_a + (l_a - xi) U_c - R_K.
    out = { ...lin(1, lin(sd.l - A.K[0], Ua, A.K[0] - xi, Uc), -1, sd.R), D: c.D * (lc - xi) };
    vs = lc;
  }
  return done(out, vs);
}

/**
 * The orthonormal frame of the normal observer at a face whose normal is the coordinate axis j
 * (reference/grmhd.ts hllcFlux has the frame's covectors): what takes the velocities u~^i and
 * the field B^i into it (B^a = e^a_i B^i / sqrt(gamma)), the speed xi of the face there, and
 * what brings F' = F - xi U back as the coordinate fluxes,
 *   F_D = g F'_D,   F_{S_i} = g e^a_i F'_a,   F_E = g (alpha F'_tau - (1 - alpha) F'_D) - beta^i F_{S_i},
 *   F_{B^i} = g (e_a^i F'_{B^a} + beta^i B^x / alpha)
 * (the last from the field tensor's components *F^{ix} in the frame; its x component is zero).
 */
export function faceFrame(m: MetricAt, j: number) {
  const ax = [j, (j + 1) % 3, (j + 2) % 3];
  const rot = (v: V3): V3 => [v[ax[0]], v[ax[1]], v[ax[2]]];
  const unrot = (v: V3): V3 => {
    const o: V3 = [0, 0, 0];
    ax.forEach((a, i) => (o[a] = v[i]));
    return o;
  };
  const h2 = 2 * m.H;
  const L = rot(m.l);
  const s = Math.sqrt(1 + h2);
  const g = Math.sqrt(1 - (h2 * L[0] * L[0]) / (1 + h2));
  const xi = (h2 * L[0]) / (s * g);
  const q = Math.hypot(L[1], L[2]);
  const mm: V3 = q > 1e-12 ? [0, L[1] / q, L[2] / q] : [0, 1, 0];
  const kk: V3 = [0, -mm[2], mm[1]];
  const ny = Math.sqrt(1 + h2 * q * q);
  const into = (v: V3): V3 => {
    const r = rot(v);
    return [r[0] / g, (dot(mm, r) + h2 * q * dot(L, r)) / ny, dot(kk, r)];
  };
  const back = (F: U8, Bx: number): GrFlux => {
    const Sx: V3 = [0, 1, 2].map((i) => (i === 0 ? F.m[0] : 0) + g * ((F.m[1] * (mm[i] + h2 * q * L[i])) / ny + F.m[2] * kk[i])) as V3;
    const E = g * (F.tau / s - (h2 / (s * (s + 1))) * F.D) - (h2 / (1 + h2)) * dot(L, Sx);
    // e_x^i = gamma^{ix} / g, e_y^i = m^i / ny, e_z^i = k^i; beta^i / alpha = 2H l_i / s.
    const B: V3 = [0, 1, 2].map((i) => (i === 0 ? 0 : g * ((-(h2 * L[0] * L[i]) / (1 + h2) / g) * F.B[0] + (mm[i] / ny) * F.B[1] + kk[i] * F.B[2] + ((h2 * L[i]) / s) * Bx))) as V3;
    return { D: g * F.D, S: unrot(Sx), E, B: unrot(B) };
  };
  return { s, g, xi, into, back };
}

/**
 * HLLD flux along the coordinate axis j between the face states l and r (the same normal field),
 * with the metric at the face. wHll blends toward HLLE, which in the frame is the coordinate
 * frame's (grmhd.ts hlleFlux).
 */
export function hlldFlux(l: GrPrim, r: GrPrim, m: MetricAt, gamma: number, j: number, wHll = 0, o: HlldOptions = {}): GrFlux & { fallback: boolean; iters: number } {
  const fr = faceFrame(m, j);
  const side = (q: GrPrim): GrPrim => {
    const B = fr.into(q.B);
    return { rho: q.rho, u: fr.into(q.u), p: q.p, B: [B[0] / fr.s, B[1] / fr.s, B[2] / fr.s] };
  };
  const a = side(l);
  const b = side(r);
  const out = hlldFlat(a, { ...b, B: [a.B[0], b.B[1], b.B[2]] }, gamma, fr.xi, wHll, o);
  return { ...fr.back(out.F, a.B[0]), fallback: out.fallback, iters: out.iters };
}
