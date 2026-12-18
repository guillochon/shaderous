// Exact stationary flows on the Kerr metric, in Cartesian Kerr-Schild primitives
// (docs/numerics.md section 31): the Bondi-Michel flow onto a hole without spin
// (Michel 1972; Hawley, Smarr & Wilson 1984), with a radial field that does not change it, and
// the Fishbone & Moncrief (1976) torus. Setups and tests take their states from here.

import { blFunctions, blToCartesian, keplerOmega, ksRadius, ksSpheroidal, metricAt, normalVelocity, type BlackHole, type V3, type V4 } from './gr_metric';
import type { GrPrim } from './grmhd';

export interface BondiOptions {
  /** the sonic radius */
  rCrit: number;
  /** p = K rho^gamma */
  K: number;
  gamma: number;
  /** radial field B^i = bRadial M^2 x^i / r^3 (0 or absent: none) */
  bRadial?: number;
}

/**
 * The Bondi-Michel flow: the transonic, adiabatic, radial inflow onto a Schwarzschild hole.
 * With n = 1 / (gamma - 1), T = p / rho and u = |u^r|, the flow keeps
 *   C1 = T^n u r^2   (mass flux),   C2 = (1 + (n + 1) T)^2 (1 - 2M / r + u^2)   (Bernoulli),
 * both fixed at the sonic point, where u_c^2 = M / (2 r_c) and c_s^2 = u_c^2 / (1 - 3 u_c^2).
 * At each radius T is the root of the Bernoulli equation on the supersonic branch inside r_c
 * (the lesser root) and the subsonic one outside. u^r is the same in Schwarzschild and
 * Kerr-Schild coordinates; u^t is taken from the normalization in the latter, in a form that is
 * regular through the horizon.
 */
export function bondi(bh: BlackHole, o: BondiOptions): (x: V3) => GrPrim {
  if (bh.spin !== 0) throw new Error('Bondi flow: for a hole without spin');
  const M = bh.mass;
  const n = 1 / (o.gamma - 1);
  const uc2 = M / (2 * o.rCrit);
  const cs2 = uc2 / (1 - 3 * uc2);
  const Tc = (n * cs2) / ((n + 1) * (1 - n * cs2));
  if (!(Tc > 0)) throw new Error('Bondi flow: no sonic point at this radius for this gamma');
  const C1 = Math.pow(Tc, n) * Math.sqrt(uc2) * o.rCrit * o.rCrit;
  const C2 = (1 + (n + 1) * Tc) ** 2 * (1 - (2 * M) / o.rCrit + uc2);
  const temperature = (r: number): number => {
    const f = (lnT: number) => {
      const T = Math.exp(lnT);
      return (1 + (n + 1) * T) ** 2 * (1 - (2 * M) / r + (C1 * C1) / (r ** 4 * Math.pow(T, 2 * n))) - C2;
    };
    // The minimum of f between its two roots, by golden section in ln T.
    let a = Math.log(1e-16);
    let b = Math.log(1e6);
    const g = (Math.sqrt(5) - 1) / 2;
    let c = b - g * (b - a);
    let d = a + g * (b - a);
    for (let i = 0; i < 200; i++) {
      if (f(c) < f(d)) b = d;
      else a = c;
      c = b - g * (b - a);
      d = a + g * (b - a);
    }
    const tMin = 0.5 * (a + b);
    if (!(f(tMin) < 0)) return Math.exp(tMin);
    // Bisect on the branch's side of the minimum.
    let lo = r < o.rCrit ? Math.log(1e-16) : tMin;
    let hi = r < o.rCrit ? tMin : Math.log(1e6);
    const sign = r < o.rCrit ? -1 : 1;
    for (let i = 0; i < 200; i++) {
      const mid = 0.5 * (lo + hi);
      if (sign * f(mid) > 0) hi = mid;
      else lo = mid;
    }
    return Math.exp(0.5 * (lo + hi));
  };
  // T depends on r alone, and each solve above takes some 400 evaluations of f: the start of a
  // run on blocks samples the flow hundreds of millions of times (minutes on one thread; random
  // test seed 60049, gr-bondi on 256^3 blocks, never loaded). So ln T is solved on a grid in
  // ln r, filled as it is reached, and read between its nodes by the cubic through four of
  // them: an error of order STEP^4, some 1e-12.
  const STEP = 1 / 1024;
  const nodes = new Map<number, number>();
  const node = (i: number) => {
    let v = nodes.get(i);
    if (v === undefined) nodes.set(i, (v = Math.log(temperature(Math.exp(i * STEP)))));
    return v;
  };
  const tabulated = (r: number): number => {
    const s = Math.log(r) / STEP;
    if (!Number.isFinite(s)) return temperature(r);
    const i = Math.floor(s);
    const t = s - i;
    const [a, b, c, d] = [node(i - 1), node(i), node(i + 1), node(i + 2)];
    if (!Number.isFinite(a + b + c + d)) return temperature(r);
    // (Lagrange's cubic through the nodes at -1, 0, 1, 2.)
    return Math.exp(
      (-t * (t - 1) * (t - 2) * a) / 6 + ((t + 1) * (t - 1) * (t - 2) * b) / 2 - ((t + 1) * t * (t - 2) * c) / 2 + ((t + 1) * t * (t - 1) * d) / 6,
    );
  };
  return (x: V3): GrPrim => {
    const r = Math.hypot(x[0], x[1], x[2]);
    const T = tabulated(r);
    const rho = Math.pow(T / o.K, n);
    const ur = -C1 / (r * r * Math.pow(T, n));
    const k = (2 * M) / r;
    // (1 - k) u^t^2 - 2 k u^r u^t - ((1 + k) u^r^2 + 1) = 0, the root that stays finite at k = 1.
    const ut = ((1 + k) * ur * ur + 1) / (Math.sqrt(ur * ur + 1 - k) - k * ur);
    const u4: V4 = [ut, (ur * x[0]) / r, (ur * x[1]) / r, (ur * x[2]) / r];
    const b = (o.bRadial ?? 0) * M * M;
    return { rho, p: T * rho, u: normalVelocity(metricAt(bh, x), u4), B: [(b * x[0]) / r ** 3, (b * x[1]) / r ** 3, (b * x[2]) / r ** 3] };
  };
}

export interface TorusOptions {
  /** inner edge and pressure maximum, in the equatorial plane (Boyer-Lindquist r) */
  rIn: number;
  rMax: number;
  gamma: number;
}

export interface Torus {
  /** The gas at a point, or null outside the torus. The density is 1 at the pressure maximum. */
  at: (x: V3) => GrPrim | null;
  /** the constant l = u_phi u^t */
  l: number;
  /** p / rho^gamma of the normalized torus */
  K: number;
  /** specific enthalpy at the pressure maximum */
  hMax: number;
}

/**
 * The Fishbone & Moncrief (1976) torus: gas in circular orbits with u_phi u^t = l constant,
 * constant entropy, in balance between pressure, gravity and rotation. l is that of the
 * circular geodesic at rMax, so the pressure has its maximum there. In Boyer-Lindquist
 * coordinates, with Sigma, Delta, A the usual functions,
 *   ln h = (1/2) ln[(1 + sqrt(1 + 4 l^2 Sigma^2 Delta / (A sin(theta))^2)) / (Sigma Delta / A)]
 *          - (1/2) sqrt(1 + 4 l^2 Sigma^2 Delta / (A sin(theta))^2) - 2 M a r l / A - (the same at rIn, pi/2),
 * and the gas fills the region where ln h > 0 beyond rIn.
 */
export function fmTorus(bh: BlackHole, o: TorusOptions): Torus {
  const M = bh.mass;
  const a = bh.spin;
  // l of the circular geodesic at rMax.
  const fm = blFunctions(bh, o.rMax, Math.PI / 2);
  const Om = keplerOmega(bh, o.rMax);
  const utK = 1 / Math.sqrt(-fm.gtt - 2 * Om * fm.gtphi - Om * Om * fm.gphiphi);
  const l = utK * utK * (fm.gtphi + Om * fm.gphiphi);
  const lnhAux = (r: number, th: number) => {
    const f = blFunctions(bh, r, th);
    const sth = Math.sin(th);
    const root = Math.sqrt(1 + (4 * l * l * f.sigma * f.sigma * f.delta) / (f.A * sth * f.A * sth));
    return 0.5 * Math.log((1 + root) / ((f.sigma * f.delta) / f.A)) - 0.5 * root - (2 * M * a * r * l) / f.A;
  };
  const lnhIn = lnhAux(o.rIn, Math.PI / 2);
  // The enthalpy must rise from the inner edge to the pressure maximum: inside the cusp (where the
  // geodesic's l equals this one again) it falls outward, and the surface through rIn is not closed.
  if (!(o.rIn < o.rMax) || !(lnhAux(o.rIn * (1 + 1e-6), Math.PI / 2) > lnhIn) || !(lnhAux(o.rMax, Math.PI / 2) > lnhIn)) {
    throw new Error(`Torus: the inner edge ${o.rIn} lies inside the cusp of the torus that peaks at ${o.rMax} (or beyond its peak)`);
  }
  const n = 1 / (o.gamma - 1);
  // With K = 1: rho = ((h - 1) (gamma - 1) / gamma)^n; the torus is then scaled to a peak density of 1.
  const rawRho = (h: number) => Math.pow(((h - 1) * (o.gamma - 1)) / o.gamma, n);
  const hMax = Math.exp(lnhAux(o.rMax, Math.PI / 2) - lnhIn);
  const rhoMax = rawRho(hMax);
  const at = (x: V3): GrPrim | null => {
    const [r, th, ph] = ksSpheroidal(bh, x);
    const sth = Math.sin(th);
    if (!(r >= o.rIn) || !(sth > 1e-12)) return null;
    const lnh = lnhAux(r, th) - lnhIn;
    if (!(lnh > 0)) return null;
    const h = Math.exp(lnh);
    const raw = rawRho(h);
    const rho = raw / rhoMax;
    const p = Math.pow(raw, o.gamma) / rhoMax;
    // The velocity: up1 is the orbital four-velocity in the frame of the observer with no angular momentum.
    const f = blFunctions(bh, r, th);
    const e = (f.sigma * f.sigma * f.delta) / (f.A * f.A * sth * sth);
    const up1 = Math.sqrt((-1 + Math.sqrt(1 + 4 * l * l * e)) / 2);
    const W = Math.sqrt(1 + up1 * up1);
    const ut = W * Math.sqrt(f.A / (f.sigma * f.delta));
    const uph = ((2 * M * a * r) / f.A) * ut + (Math.sqrt(f.sigma / f.A) * up1) / sth;
    const u4 = blToCartesian(bh, r, th, ph, [ut, 0, 0, uph]);
    return { rho, p, u: normalVelocity(metricAt(bh, x), u4), B: [0, 0, 0] };
  };
  return { at, l, K: Math.pow(rhoMax, o.gamma - 1), hMax };
}

/** Kerr-Schild radius, for setups that need it beside the solutions. */
export const radiusOf = (bh: BlackHole, x: V3) => ksRadius(bh, x);
