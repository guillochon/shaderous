// Special-relativistic MHD in one dimension in float64 (plans/general-relativity.md stage 3):
// the scheme of the GPU's MHD path (mhd/flux.wgsl, mhd/update.wgsl with mhd/rel.wgsl) on a line,
// where the field along the line is constant and needs no constrained transport. The van Leer
// predictor-corrector: a half step with first-order HLLE fluxes of the start, then a full step
// with the fluxes of the half-step state reconstructed (monotonized central slopes of rho, u~, p
// and the transverse field). The state, fluxes and recovery are reference/grmhd.ts's on the flat
// metric. The reference for the shock tubes of Balsara (2001) at a resolution the GPU's runs are
// then compared with.
import { FLAT } from './gr_metric';
import { hlleFlux, primToCons, recover, type GrCons, type GrFlux, type GrPrim } from './grmhd';
import { hlldFlux, type HlldOptions } from './rel_hlld';

type V3 = [number, number, number];

export interface Srmhd1dOptions {
  gamma: number;
  /** CFL number (default 0.4) */
  cfl?: number;
  /** 'outflow' (default) or 'periodic' */
  bc?: 'outflow' | 'periodic';
  rhoFloor?: number;
  pFloor?: number;
  /** The fluxes: HLLE (default) or HLLD (reference/rel_hlld.ts), in both stages. */
  riemann?: 'hlle' | 'hlld';
  /** HLLD's root find (reference/rel_hlld.ts HlldOptions), to stand in for the GPU's looser one. */
  hlld?: HlldOptions;
}

const mc = (a: number, b: number): number => (a * b <= 0 ? 0 : Math.sign(a) * Math.min(2 * Math.abs(a), 2 * Math.abs(b), 0.5 * Math.abs(a + b)));

/** A line of n cells of width dx, stepped to tEnd from the primitives `init` gives at each cell's center. */
export function runSrmhd1d(n: number, dx: number, tEnd: number, init: (i: number) => GrPrim, o: Srmhd1dOptions): { q: GrPrim[]; steps: number; floored: number } {
  const gamma = o.gamma;
  const cfl = o.cfl ?? 0.4;
  const periodic = o.bc === 'periodic';
  const riemann = (l: GrPrim, r: GrPrim): GrFlux => (o.riemann === 'hlld' ? hlldFlux(l, r, FLAT, gamma, 0, 0, o.hlld) : hlleFlux(l, r, FLAT, gamma, 0));
  const ro = { rhoFloor: o.rhoFloor ?? 1e-12, pFloor: o.pFloor ?? 1e-14 };
  let q: GrPrim[] = Array.from({ length: n }, (_, i) => init(i));
  let U: GrCons[] = q.map((c) => primToCons(c, FLAT, gamma));
  const at = <T>(a: T[], i: number): T => (periodic ? a[((i % n) + n) % n] : a[Math.min(Math.max(i, 0), n - 1)]);
  let floored = 0;
  const speed = (c: GrPrim): number => {
    // The bound on the fast speed (grmhd.ts waveSpeeds), along the line.
    const W2 = 1 + c.u[0] ** 2 + c.u[1] ** 2 + c.u[2] ** 2;
    const W = Math.sqrt(W2);
    const bt = c.u[0] * c.B[0] + c.u[1] * c.B[1] + c.u[2] * c.B[2];
    const b2 = (c.B[0] ** 2 + c.B[1] ** 2 + c.B[2] ** 2 + bt * bt) / W2;
    const rhoh = c.rho + (gamma / (gamma - 1)) * c.p;
    const cs2 = (gamma * c.p) / rhoh;
    const va2 = b2 / (rhoh + b2);
    const c2 = cs2 + va2 - cs2 * va2;
    const a = c2 / (W2 * (1 - c2));
    const v = c.u[0] / W;
    const root = Math.sqrt(Math.max(a * (1 + a - v * v), 0));
    return Math.max(Math.abs(v - root), Math.abs(v + root)) / (1 + a);
  };
  const update = (U0: GrCons[], F: { D: number; S: V3; E: number; B: V3 }[], k: number): { U: GrCons[]; q: GrPrim[] } => {
    const Un: GrCons[] = [];
    const qn: GrPrim[] = [];
    for (let i = 0; i < n; i++) {
      const lo = F[i];
      const hi = F[i + 1];
      const c: GrCons = {
        D: U0[i].D + k * (lo.D - hi.D),
        S: [0, 1, 2].map((a) => U0[i].S[a] + k * (lo.S[a] - hi.S[a])) as V3,
        E: U0[i].E + k * (lo.E - hi.E),
        B: [U0[i].B[0], U0[i].B[1] + k * (lo.B[1] - hi.B[1]), U0[i].B[2] + k * (lo.B[2] - hi.B[2])],
      };
      const r = recover(c, FLAT, gamma, ro);
      if (r.floored) floored++;
      const p: GrPrim = { rho: r.rho, u: r.u, p: r.p, B: c.B };
      qn.push(p);
      Un.push(r.floored ? primToCons(p, FLAT, gamma) : c);
    }
    return { U: Un, q: qn };
  };
  let t = 0;
  let steps = 0;
  while (t < tEnd * (1 - 1e-12)) {
    let smax = 0;
    for (const c of q) smax = Math.max(smax, speed(c));
    const dt = Math.min((cfl * dx) / smax, tEnd - t);
    // Stage 1: first order, half a step.
    const F1 = Array.from({ length: n + 1 }, (_, f) => riemann(at(q, f - 1), at(q, f)));
    const half = update(U, F1, (0.5 * dt) / dx);
    // Stage 2: reconstructed, from the half-step state, a whole step from the start.
    const h = half.q;
    const slope = (i: number, get: (c: GrPrim) => number) => mc(get(at(h, i)) - get(at(h, i - 1)), get(at(h, i + 1)) - get(at(h, i)));
    const side = (i: number, sgn: number): GrPrim => {
      const c = at(h, i);
      const f = (get: (c: GrPrim) => number) => get(c) + 0.5 * sgn * slope(i, get);
      const rho = f((x) => x.rho);
      const p = f((x) => x.p);
      if (!(rho > 0 && p > 0)) return c;
      return { rho, p, u: [f((x) => x.u[0]), f((x) => x.u[1]), f((x) => x.u[2])], B: [c.B[0], f((x) => x.B[1]), f((x) => x.B[2])] };
    };
    const F2 = Array.from({ length: n + 1 }, (_, f) => riemann(side(f - 1, 1), side(f, -1)));
    const full = update(U, F2, dt / dx);
    U = full.U;
    q = full.q;
    t += dt;
    steps++;
  }
  return { q, steps, floored };
}

/** The first shock tube of Balsara (2001), the relativistic Brio-Wu tube (gamma = 2, to t = 0.4): the state at x, the jump at 0. */
export function balsara1(x: number): GrPrim {
  return x < 0 ? { rho: 1, u: [0, 0, 0], p: 1, B: [0.5, 1, 0] } : { rho: 0.125, u: [0, 0, 0], p: 0.1, B: [0.5, -1, 0] };
}

/**
 * A circularly polarized Alfven wave of any amplitude along x, an exact solution (Del Zanna et
 * al. 2007): B = B0 (1, eta cos phi, eta sin phi), v = -vA (0, eta cos phi, eta sin phi),
 * phi = 2 pi (x - vA t) / wavelength, in gas of uniform rho and p, with
 *   vA^2 = B0^2 / (rho h + B0^2 (1 + eta^2)) / [ (1 + sqrt(1 - (2 eta B0^2 / (rho h + B0^2 (1 + eta^2)))^2)) / 2 ].
 */
export function alfvenWave(o: { rho: number; p: number; B0: number; eta: number; gamma: number; wavelength?: number }): { vA: number; at: (x: number, t: number) => GrPrim } {
  const rhoh = o.rho + (o.gamma / (o.gamma - 1)) * o.p;
  const w = rhoh + o.B0 * o.B0 * (1 + o.eta * o.eta);
  const k = (2 * o.eta * o.B0 * o.B0) / w;
  const vA = Math.sqrt((o.B0 * o.B0) / w / (0.5 * (1 + Math.sqrt(1 - k * k))));
  const L = o.wavelength ?? 1;
  return {
    vA,
    at: (x, t) => {
      const phi = (2 * Math.PI * (x - vA * t)) / L;
      const c = o.eta * Math.cos(phi);
      const s = o.eta * Math.sin(phi);
      const v: [number, number, number] = [0, -vA * c, -vA * s];
      const W = 1 / Math.sqrt(1 - v[1] * v[1] - v[2] * v[2]);
      return { rho: o.rho, u: [0, W * v[1], W * v[2]], p: o.p, B: [o.B0, o.B0 * c, o.B0 * s] };
    },
  };
}
