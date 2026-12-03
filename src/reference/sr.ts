// Float64 special-relativistic hydrodynamics for an ideal gas, c = 1 (docs/numerics.md section 29): primitives to the stored state, the closed form that gives the primitives
// back from the stored state and its internal energy, the bracketed recovery from the stored state
// alone (Galeazzi et al. 2013, appendix C), the wave speeds and the HLLE flux. It is the mirror of
// hydro/sr.wgsl, as each equation of state has its own.
//
// Primitives: rho (proper density), u = W v (spatial part of the four-velocity), p.
// Stored state: D = rho W, S = rho h W^2 v, tau = rho h W^2 - p - D, and e = rho eps beside them.

export type V3 = [number, number, number];

export interface SrPrim {
  rho: number;
  u: V3;
  p: number;
}

export interface SrCons {
  D: number;
  S: V3;
  tau: number;
}

const dot = (a: V3, b: V3) => a[0] * b[0] + a[1] * b[1] + a[2] * b[2];

/** Lorentz factor from the four-velocity's spatial part. */
export const lorentz = (u: V3) => Math.sqrt(1 + dot(u, u));

/** Specific enthalpy of an ideal gas. */
export const enthalpy = (rho: number, p: number, gamma: number) => 1 + (gamma / (gamma - 1)) * (p / rho);

/** Sound speed squared, c_s^2 = Gamma p / (rho h). */
export const soundSpeed2 = (rho: number, p: number, gamma: number) => (gamma * p) / (rho * enthalpy(rho, p, gamma));

/**
 * The stored state of a primitive state. tau is formed without the rest mass cancelling:
 * tau = D u^2 / (W + 1) + e W^2 + p u^2, which is rho h W^2 - p - D term by term (W^2 - 1 = u^2).
 */
export function primToCons(q: SrPrim, gamma: number): SrCons & { e: number } {
  const u2 = dot(q.u, q.u);
  const W = Math.sqrt(1 + u2);
  const D = q.rho * W;
  const e = q.p / (gamma - 1);
  const rhoh = q.rho + e + q.p;
  // S = rho h W^2 v = rho h W u
  const S: V3 = [rhoh * W * q.u[0], rhoh * W * q.u[1], rhoh * W * q.u[2]];
  const tau = (D * u2) / (W + 1) + e * W * W + q.p * u2;
  return { D, S, tau, e };
}

/**
 * The closed form of 2.3: the primitives from the stored state and its internal energy density e,
 * with no iteration. Q = tau + D + p = rho h W^2, and (Q - |S|)(Q + |S|) = (rho h W)^2.
 */
export function closedForm(c: SrCons, e: number, gamma: number): SrPrim {
  const p = (gamma - 1) * e;
  const Q = c.tau + c.D + p;
  const s = Math.sqrt(dot(c.S, c.S));
  const den = Math.sqrt(Math.max((Q - s) * (Q + s), 0));
  const k = den > 0 ? 1 / den : 0;
  const u: V3 = [c.S[0] * k, c.S[1] * k, c.S[2] * k];
  const W = lorentz(u);
  return { rho: c.D / W, u, p };
}

export interface RecoverOptions {
  /** largest Lorentz factor allowed; the momentum is scaled down to reach no more */
  wMax?: number;
  /** floors */
  rhoFloor?: number;
  pFloor?: number;
  /** safeguarded Newton steps (fixed count, as a shader takes) */
  iters?: number;
  /** round every intermediate to single precision (Math.fround), to see what a shader keeps */
  f32?: boolean;
  /** a starting z = W v (the closed form with the last known internal energy), used if inside the bracket */
  guess?: number;
  /** the internal energy density before (the shaders' e0): a cell held at the speed limit keeps it */
  e0?: number;
}

export interface Recovered extends SrPrim {
  /** proper internal energy density rho eps, what the stored slot holds */
  e: number;
  /** a floor or the speed limit acted */
  floored: boolean;
  /** |f(z)| at the end, relative to z */
  residual: number;
}

// Measured in stage 1 (tests/unit/sr.test.ts; docs/numerics.md section 29): with the state rounded to single precision, W = 100 is lost at gamma = 5/3 whatever
// the heat, W = 50 keeps eps down to a few 1e-2. And with a guess from the stored internal
// energy, 8 steps converge everywhere (without one, cold fast gas takes up to 16).
export const SR_W_MAX = 50;
export const SR_ITERS = 8;

/** The guess for recover(): |u| from the closed form with an internal energy known from before. */
export function guessZ(c: SrCons, e: number, gamma: number): number {
  const q = closedForm(c, e, gamma);
  return Math.sqrt(dot(q.u, q.u));
}

/**
 * Recovery from (D, S, tau) alone (2.4). Unknown z = W v; with q = tau / D, r = |S| / D,
 * W = sqrt(1 + z^2), rho = D / W, eps = W q - z r + z^2 / (1 + W), h = 1 + eps + p / rho,
 * f(z) = z - r / h. The root lies in [z(k/2), z(k)] with k = r / (1 + q) and z(v) = v / sqrt(1 - v^2).
 */
export function recover(c: SrCons, gamma: number, o: RecoverOptions = {}): Recovered {
  const fr = o.f32 ? Math.fround : (x: number) => x;
  const wMax = o.wMax ?? SR_W_MAX;
  const rhoFloor = o.rhoFloor ?? 1e-12;
  const pFloor = o.pFloor ?? 1e-14;
  const iters = o.iters ?? SR_ITERS;
  let floored = false;

  let D = c.D;
  if (!(D >= rhoFloor)) {
    D = rhoFloor;
    floored = true;
  }
  let tau = c.tau;
  // tau holds the internal energy at the least (u = 0): its floor is that of the pressure floor.
  const tauMin = pFloor / (gamma - 1);
  if (!(tau >= tauMin)) {
    tau = tauMin;
    floored = true;
  }
  const S: V3 = [c.S[0], c.S[1], c.S[2]];
  const q = fr(tau / D);
  const r = fr(Math.sqrt(dot(S, S)) / D);
  // k = |S| / (tau + D) bounds v from above, and v >= k / 2 (p <= tau + D for gamma <= 2). k < 1
  // for every admissible state, but it is no measure of the speed: hot gas has k near 1 at
  // moderate v (k = v (1 + p / (rho h W^2 - p))). So the speed limit caps the bracket at z_max,
  // and acts only where the root lies beyond it.
  const zMax = Math.sqrt(wMax * wMax - 1);
  const k = fr(r / (1 + q));
  const zOf = (v: number) => v / Math.sqrt(1 - v * v);
  // (Widened by a little more than single precision's rounding: cold gas has its root at z(k)
  // itself, and a Newton step that lands on the edge must not be taken for one outside.)
  let lo = Math.min(fr(zOf(0.5 * k) * (1 - 1e-6)), zMax);
  let hi = k < 1 ? Math.min(fr(zOf(k) * (1 + 1e-6)), zMax) : zMax;

  // eps(z), clamped to the ideal gas's range, and h and f.
  const evalF = (z: number) => {
    const W = fr(Math.sqrt(1 + z * z));
    const eps = Math.max(fr(fr(W * q) - fr(z * r) + fr((z * z) / (1 + W))), 0);
    const h = fr(1 + gamma * eps);
    return { W, eps, h, f: fr(z - r / h) };
  };
  // f at the ends: f(lo) <= 0 <= f(hi) (Galeazzi et al. 2013, C2). The bracket can span decades
  // (hot, fast gas: k near 1 with v well below it), so it is halved in log z, and the start is
  // its geometric middle unless a guess inside it is given.
  const mid = (a: number, b: number) => (a > 0 ? Math.sqrt(a * b) : 0.5 * (a + b));
  if (hi === zMax && evalF(zMax).f < 0) {
    // The speed limit: faster than W_max. The cell is held at W_max, its state to be rebuilt from
    // these primitives, with the lesser of the heat its tau gives (|S| reduced to match) and the
    // internal energy it had before (o.e0): the limit only ever takes energy away (hydro/sr.wgsl
    // sr_recover).
    const z = zMax;
    const W = wMax;
    const rho = Math.max(fr(D / W), rhoFloor);
    const etau = Math.max(fr((W * q - (z * z * W) / (1 + W)) / (1 + gamma * z * z)), 0);
    const eps = o.e0 !== undefined ? Math.min(etau, Math.max(o.e0, 0) / rho) : etau;
    const p = Math.max(fr((gamma - 1) * rho * eps), pFloor);
    const sn = Math.sqrt(dot(S, S));
    const u: V3 = [fr((S[0] / sn) * z), fr((S[1] / sn) * z), fr((S[2] / sn) * z)];
    return { rho, u, p, e: fr(p / (gamma - 1)), floored: true, residual: 0 };
  }
  let z = o.guess !== undefined && o.guess > lo && o.guess < hi ? o.guess : mid(lo, hi);
  for (let i = 0; i < iters; i++) {
    const s = evalF(z);
    if (s.f > 0) hi = z;
    else lo = z;
    // Newton: f'(z) = 1 + r h'(z) / h^2, h' = gamma eps', eps' = q z / W - r + d/dz[z^2 / (1 + W)].
    let deps = (q * z) / s.W - r + (2 * z * (1 + s.W) - (z * z * z) / s.W) / ((1 + s.W) * (1 + s.W));
    if (s.eps <= 0) deps = 0;
    const df = 1 + (r * gamma * deps) / (s.h * s.h);
    let zn = z - s.f / df;
    // Outside the bracket (or no slope to follow): bisect.
    if (!(zn >= lo && zn <= hi)) zn = mid(lo, hi);
    z = fr(zn);
  }
  const s = evalF(z);
  const W = s.W;
  const rho = Math.max(fr(D / W), rhoFloor);
  let p = fr((gamma - 1) * rho * s.eps);
  if (!(p >= pFloor)) {
    p = pFloor;
    floored = true;
  }
  const sn = Math.sqrt(dot(S, S));
  const zs = sn > 0 ? z / sn : 0;
  const u: V3 = [fr(S[0] * zs), fr(S[1] * zs), fr(S[2] * zs)];
  return { rho, u, p, e: fr(p / (gamma - 1)), floored, residual: Math.abs(s.f) / Math.max(z, 1e-300) };
}

/**
 * Wave speeds along the axis `n` (2.5), from u: with sigma = c_s^2 / (W^2 (1 - c_s^2)),
 * lambda = (v_n +- sqrt(sigma (1 + sigma - v_n^2))) / (1 + sigma). No 1 - v^2 is formed.
 */
export function waveSpeeds(q: SrPrim, n: number, gamma: number): [number, number] {
  const W = lorentz(q.u);
  const vn = q.u[n] / W;
  const cs2 = soundSpeed2(q.rho, q.p, gamma);
  const sigma = cs2 / (W * W * (1 - cs2));
  const root = Math.sqrt(Math.max(sigma * (1 + sigma - vn * vn), 0));
  return [(vn - root) / (1 + sigma), (vn + root) / (1 + sigma)];
}

/** The textbook form in v (e.g. Martí & Müller 2003, eq. 21), to check waveSpeeds against. */
export function waveSpeedsTextbook(q: SrPrim, n: number, gamma: number): [number, number] {
  const W = lorentz(q.u);
  const v = q.u.map((x) => x / W) as V3;
  const v2 = dot(v, v);
  const vn = v[n];
  const cs2 = soundSpeed2(q.rho, q.p, gamma);
  const cs = Math.sqrt(cs2);
  const root = cs * Math.sqrt((1 - v2) * (1 - v2 * cs2 - vn * vn * (1 - cs2)));
  const den = 1 - v2 * cs2;
  return [(vn * (1 - cs2) - root) / den, (vn * (1 - cs2) + root) / den];
}

export interface SrFlux {
  D: number;
  S: V3;
  tau: number;
}

/** The physical flux along axis n. */
export function physFlux(q: SrPrim, gamma: number, n: number): SrFlux {
  const c = primToCons(q, gamma);
  const W = lorentz(q.u);
  const vn = q.u[n] / W;
  const S: V3 = [c.S[0] * vn, c.S[1] * vn, c.S[2] * vn];
  S[n] += q.p;
  return { D: c.D * vn, S, tau: c.S[n] - c.D * vn };
}

/** HLLE flux along axis n between face states l and r (Schneider et al. 1993). */
export function hlleFlux(l: SrPrim, r: SrPrim, gamma: number, n: number): SrFlux {
  const [lm, lp] = waveSpeeds(l, n, gamma);
  const [rm, rp] = waveSpeeds(r, n, gamma);
  const sl = Math.min(lm, rm);
  const sr = Math.max(lp, rp);
  const fl = physFlux(l, gamma, n);
  const fr = physFlux(r, gamma, n);
  if (sl >= 0) return fl;
  if (sr <= 0) return fr;
  const ul = primToCons(l, gamma);
  const ur = primToCons(r, gamma);
  const inv = 1 / (sr - sl);
  const mix = (a: number, b: number, ua: number, ub: number) => (sr * a - sl * b + sl * sr * (ub - ua)) * inv;
  return {
    D: mix(fl.D, fr.D, ul.D, ur.D),
    S: [0, 1, 2].map((i) => mix(fl.S[i], fr.S[i], ul.S[i], ur.S[i])) as V3,
    tau: mix(fl.tau, fr.tau, ul.tau, ur.tau),
  };
}

/**
 * Stage 3 (docs/numerics.md section 29): where the recovered heat is below what single
 * precision resolves, eps < SR_ETA u^2 (measured in stage 1: eps comes out of the recovery with an
 * error near 1.5e-7 u^2, so this is where it is wrong by more than about 1.5e-4 of itself), and
 * the cell is not at a shock, the pressure is taken from the advected entropy instead.
 */
export const SR_ETA = 1e-3;

/** Entropy per unit rest mass, sigma = p / rho^gamma. */
export const entropyOf = (rho: number, p: number, gamma: number) => p / Math.pow(rho, gamma);

/**
 * Recovery from (D, S) and the entropy sigma: the closure p = sigma rho^gamma in place of eps(z).
 * f(z) = z - r / h, h = 1 + gamma / (gamma - 1) sigma rho^(gamma - 1), rho = D / W. h falls as z
 * grows, and h >= 1, so the root is in [r / h(W = 1), r].
 */
export function recoverEntropy(c: SrCons, sigma: number, gamma: number, o: RecoverOptions = {}): Recovered {
  const fr = o.f32 ? Math.fround : (x: number) => x;
  const rhoFloor = o.rhoFloor ?? 1e-12;
  const pFloor = o.pFloor ?? 1e-14;
  const iters = o.iters ?? SR_ITERS;
  const D = Math.max(c.D, rhoFloor);
  const sn = Math.sqrt(dot(c.S, c.S));
  const r = fr(sn / D);
  const k = gamma / (gamma - 1);
  const hOf = (z: number) => {
    const W = fr(Math.sqrt(1 + z * z));
    const rho = fr(D / W);
    return { W, rho, h: fr(1 + k * sigma * Math.pow(rho, gamma - 1)) };
  };
  // (Capped at the speed limit, as recover() is.)
  const zMax = Math.sqrt((o.wMax ?? SR_W_MAX) ** 2 - 1);
  let lo = Math.min(fr(r / hOf(0).h), zMax);
  let hi = Math.min(r, zMax);
  let z = o.guess !== undefined && o.guess > lo && o.guess < hi ? o.guess : 0.5 * (lo + hi);
  for (let i = 0; i < iters; i++) {
    const s = hOf(z);
    const f = fr(z - r / s.h);
    if (f > 0) hi = z;
    else lo = z;
    // h' = gamma sigma rho^(gamma - 2) drho/dz, drho/dz = -D z / W^3
    const dh = gamma * sigma * Math.pow(s.rho, gamma - 2) * (-D * z) / (s.W * s.W * s.W);
    let zn = z - f / (1 + (r * dh) / (s.h * s.h));
    if (!(zn >= lo && zn <= hi)) zn = 0.5 * (lo + hi);
    z = fr(zn);
  }
  const s = hOf(z);
  const p = Math.max(fr(sigma * Math.pow(s.rho, gamma)), pFloor);
  const zs = sn > 0 ? z / sn : 0;
  const u: V3 = [fr(c.S[0] * zs), fr(c.S[1] * zs), fr(c.S[2] * zs)];
  return { rho: Math.max(s.rho, rhoFloor), u, p, e: fr(p / (gamma - 1)), floored: z >= zMax * 0.9999, residual: 0 };
}

/** HLLC's contact speed below this times (1 + u^2) of the faster side is set to zero (hydro/riemann/sr_hllc.wgsl). */
export const SR_CONTACT_SNAP = 2e-6;

/**
 * HLLC flux along axis n (Mignone & Bodo 2005, MNRAS 364, 126), blended toward HLLE by wHll
 * (the shock flag, as hydro/riemann/hllc.wgsl blends). With E = tau + D and m the normal
 * momentum, the contact speed solves F_E^hll l^2 - (E^hll + F_m^hll) l + m^hll = 0 (the smaller
 * root, taken in the form that holds as F_E^hll goes to 0), and p* = F_m^hll - F_E^hll l*. The star
 * states are formed as their differences from the outer state, with k = (l* - v_n) / (S - l*), so
 * that nothing large cancels: a contact at rest carries no mass to the bit.
 */
export function hllcFlux(l: SrPrim, r: SrPrim, gamma: number, n: number, wHll = 0): SrFlux {
  const [lm, lp] = waveSpeeds(l, n, gamma);
  const [rm, rp] = waveSpeeds(r, n, gamma);
  const sl = Math.min(lm, rm);
  const sr = Math.max(lp, rp);
  const fl = physFlux(l, gamma, n);
  const fr = physFlux(r, gamma, n);
  if (sl >= 0) return fl;
  if (sr <= 0) return fr;
  const ul = primToCons(l, gamma);
  const ur = primToCons(r, gamma);
  const inv = 1 / (sr - sl);
  const hll = (a: number, b: number, ua: number, ub: number) => (sr * a - sl * b + sl * sr * (ub - ua)) * inv;
  const st = (ua: number, ub: number, a: number, b: number) => (sr * ub - sl * ua - (b - a)) * inv;
  const hlle: SrFlux = { D: hll(fl.D, fr.D, ul.D, ur.D), S: [0, 1, 2].map((i) => hll(fl.S[i], fr.S[i], ul.S[i], ur.S[i])) as V3, tau: hll(fl.tau, fr.tau, ul.tau, ur.tau) };
  // HLL state and flux of E = tau + D and of the normal momentum.
  const E = st(ul.tau + ul.D, ur.tau + ur.D, fl.tau + fl.D, fr.tau + fr.D);
  const FE = hll(fl.tau + fl.D, fr.tau + fr.D, ul.tau + ul.D, ur.tau + ur.D);
  const m = st(ul.S[n], ur.S[n], fl.S[n], fr.S[n]);
  const Fm = hll(fl.S[n], fr.S[n], ul.S[n], ur.S[n]);
  const b = E + Fm;
  const disc = Math.sqrt(Math.max(b * b - 4 * FE * m, 0));
  // A contact slower than the rounding of the stored state can resolve is taken to be at rest (SR_CONTACT_SNAP).
  // Across a strongly sheared contact a cell that is part one gas and part the other recovers a
  // pressure off by a large multiple of its mix, and that pressure moves the contact further: rounding
  // noise in the contact speed (1e-7 of the energy flux) grew to a 1% pressure error within 40 steps
  // at a tangential speed of 0.9, and to NaN at 0.99.
  const lsRaw = (2 * m) / (b + disc);
  const w2 = Math.max(1 + dot(l.u, l.u), 1 + dot(r.u, r.u));
  const ls = Math.abs(lsRaw) < SR_CONTACT_SNAP * w2 ? 0 : lsRaw;
  const ps = Fm - FE * ls;
  // The side the contact leaves the face on.
  const left = ls >= 0;
  const q = left ? l : r;
  const u = left ? ul : ur;
  const f = left ? fl : fr;
  const S = left ? sl : sr;
  const W = lorentz(q.u);
  const vn = q.u[n] / W;
  const k = (ls - vn) / (S - ls);
  const dD = u.D * k;
  const dS: V3 = [u.S[0] * k, u.S[1] * k, u.S[2] * k];
  dS[n] += (ps - q.p) / (S - ls);
  const dE = (u.tau + u.D) * k + (ps * ls - q.p * vn) / (S - ls);
  const c: SrFlux = { D: f.D + S * dD, S: [0, 1, 2].map((i) => f.S[i] + S * dS[i]) as V3, tau: f.tau + S * (dE - dD) };
  const mix = (a: number, b2: number) => a + (b2 - a) * wHll;
  return { D: mix(c.D, hlle.D), S: [0, 1, 2].map((i) => mix(c.S[i], hlle.S[i])) as V3, tau: mix(c.tau, hlle.tau) };
}
