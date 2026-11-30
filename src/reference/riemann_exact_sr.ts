// Exact solution of the special-relativistic Riemann problem for an ideal gas, c = 1: Martí &
// Müller (1994) without tangential velocity, Pons, Martí & Müller (2000) with it. Float64, for
// the validation tests' exact curves (plans/special-relativity.md, 5 and 10.1).
//
// Across either nonlinear wave the pressure p* of the middle states fixes the normal velocity
// behind it: through the Taub adiabat for a shock, by integrating dv_x/dp along the isentrope
// for a rarefaction. h W v_t is the same on both sides of either wave (Pons et al. 2000), which
// gives the tangential speed behind it. p* is where the two normal velocities agree.

export interface SrState1D {
  rho: number;
  /** velocity normal to the interface */
  vx: number;
  /** tangential velocity (one component carries it all: the problem is symmetric about it) */
  vt: number;
  p: number;
}

const enth = (rho: number, p: number, g: number) => 1 + (g / (g - 1)) * (p / rho);
const cs2Of = (rho: number, p: number, g: number) => (g * p) / (rho * enth(rho, p, g));
const lorentzV = (vx: number, vt: number) => 1 / Math.sqrt(1 - vx * vx - vt * vt);

/** Tangential speed behind a wave with normal speed vx and enthalpy h, given A = h W v_t ahead of it. */
function tangential(A: number, vx: number, h: number): number {
  if (A === 0) return 0;
  // h^2 W^2 vt^2 = A^2, W^2 = 1 / (1 - vx^2 - vt^2)  =>  vt^2 = A^2 (1 - vx^2) / (h^2 + A^2)
  return Math.sign(A) * Math.sqrt((A * A * (1 - vx * vx)) / (h * h + A * A));
}

/**
 * The characteristic speed of the acoustic wave of family sgn (-1 left, +1 right) at a state,
 * the textbook form in v.
 */
function lambda(rho: number, vx: number, vt: number, p: number, g: number, sgn: number): number {
  const cs2 = cs2Of(rho, p, g);
  const cs = Math.sqrt(cs2);
  const v2 = vx * vx + vt * vt;
  const root = cs * Math.sqrt((1 - v2) * (1 - v2 * cs2 - vx * vx * (1 - cs2)));
  return (vx * (1 - cs2) + sgn * root) / (1 - v2 * cs2);
}

interface Wave {
  /** normal velocity behind the wave at pressure p */
  vx: number;
  vt: number;
  rho: number;
  /** shock speed, or the head and tail speeds of a rarefaction */
  head: number;
  tail: number;
  shock: boolean;
}

/**
 * The state behind the wave of family sgn that brings state a to pressure p. For a rarefaction,
 * `path` receives the states along it (pressure, then the state) when given.
 */
function behind(a: SrState1D, p: number, g: number, sgn: number, nRare = 400, path?: (pp: number, s: SrState1D) => void): Wave {
  const ha = enth(a.rho, a.p, g);
  const Wa = lorentzV(a.vx, a.vt);
  const A = ha * Wa * a.vt;
  if (p > a.p) {
    // Shock: the Taub adiabat for an ideal gas, a quadratic in h_b.
    const k = (g - 1) / g;
    const qa = 1 + (k * (a.p - p)) / p;
    const qb = (-k * (a.p - p)) / p;
    const qc = (ha * (a.p - p)) / a.rho - ha * ha;
    const hb = (-qb + Math.sqrt(qb * qb - 4 * qa * qc)) / (2 * qa);
    const rhob = (g * p) / ((g - 1) * (hb - 1));
    // Mass flux j, positive for a shock running right (sgn = +1).
    // (j^2 = -[p] / [h / rho].)
    const j = sgn * Math.sqrt((p - a.p) / (ha / a.rho - hb / rhob));
    const Da2 = a.rho * a.rho * Wa * Wa;
    const Vs = (Da2 * a.vx + sgn * Math.abs(j) * Math.sqrt(j * j + Da2 * (1 - a.vx * a.vx))) / (Da2 + j * j);
    const Ws = 1 / Math.sqrt(1 - Vs * Vs);
    const vx = (ha * Wa * a.vx + (Ws * (p - a.p)) / j) / (ha * Wa + (p - a.p) * ((Ws * a.vx) / j + 1 / (a.rho * Wa)));
    const vt = tangential(A, vx, hb);
    return { vx, vt, rho: rhob, head: Vs, tail: Vs, shock: true };
  }
  // Rarefaction: along the isentrope, dv_x/dp = sgn' / (rho h W^2 c_s) / sqrt(1 + G), with
  // G = vt^2 (xi^2 - 1) / (1 - xi vx)^2 and xi the characteristic speed (Pons et al. 2000).
  // The left wave (sgn = -1) speeds the gas up as the pressure falls: dv_x/dp < 0 there; the
  // right one pulls it left.
  const K = a.p / Math.pow(a.rho, g);
  const rhoAt = (pp: number) => Math.pow(pp / K, 1 / g);
  const deriv = (pp: number, vx: number) => {
    const rho = rhoAt(pp);
    const h = enth(rho, pp, g);
    const vt = tangential(A, vx, h);
    const W2 = 1 / (1 - vx * vx - vt * vt);
    const cs = Math.sqrt(cs2Of(rho, pp, g));
    const xi = lambda(rho, vx, vt, pp, g, sgn);
    const G = (vt * vt * (xi * xi - 1)) / ((1 - xi * vx) * (1 - xi * vx));
    return sgn / (rho * h * W2 * cs * Math.sqrt(1 + G));
  };
  // RK4 in log p, from the state ahead to p.
  const la = Math.log(a.p);
  const lb = Math.log(p);
  const n = nRare;
  const dl = (lb - la) / n;
  let vx = a.vx;
  const f = (l: number, v: number) => {
    const pp = Math.exp(l);
    return pp * deriv(pp, v);
  };
  if (path) path(a.p, a);
  for (let i = 0; i < n; i++) {
    const l = la + i * dl;
    const k1 = f(l, vx);
    const k2 = f(l + 0.5 * dl, vx + 0.5 * dl * k1);
    const k3 = f(l + 0.5 * dl, vx + 0.5 * dl * k2);
    const k4 = f(l + dl, vx + dl * k3);
    vx += (dl / 6) * (k1 + 2 * k2 + 2 * k3 + k4);
    if (path) {
      const pp = Math.exp(l + dl);
      const rho = rhoAt(pp);
      path(pp, { rho, vx, vt: tangential(A, vx, enth(rho, pp, g)), p: pp });
    }
  }
  const rho = rhoAt(p);
  const vt = tangential(A, vx, enth(rho, p, g));
  return { vx, vt, rho, head: lambda(a.rho, a.vx, a.vt, a.p, g, sgn), tail: lambda(rho, vx, vt, p, g, sgn), shock: false };
}

export interface SrRiemannSolution {
  (xi: number): SrState1D;
  pStar: number;
  vStar: number;
  /** densities left and right of the contact */
  rhoStarL: number;
  rhoStarR: number;
  /** speeds of the left wave (head, tail), the contact, and the right wave (tail, head) */
  speeds: { lHead: number; lTail: number; contact: number; rTail: number; rHead: number };
}

/** The exact solution as a function of xi = x / t. Throws for a problem that opens a vacuum. */
export function exactRiemannSr(L: SrState1D, R: SrState1D, gamma: number, nRare = 400): SrRiemannSolution {
  const g = gamma;
  const dv = (p: number) => behind(R, p, g, 1, nRare).vx - behind(L, p, g, -1, nRare).vx;
  // Bracket p*: the velocity difference rises with p.
  let lo = 1e-12 * Math.min(L.p, R.p);
  let hi = Math.max(L.p, R.p);
  if (dv(lo) > 0) throw new Error('exactRiemannSr: the problem opens a vacuum');
  while (dv(hi) < 0) hi *= 2;
  // Bisection in log p: robust, and plenty fast for tests.
  for (let i = 0; i < 200; i++) {
    const m = Math.sqrt(lo * hi);
    if (dv(m) > 0) hi = m;
    else lo = m;
    if (hi / lo - 1 < 1e-15) break;
  }
  const ps = Math.sqrt(lo * hi);
  const wl = behind(L, ps, g, -1, nRare);
  const wr = behind(R, ps, g, 1, nRare);
  const vs = 0.5 * (wl.vx + wr.vx);

  // Rarefaction fans, tabulated by characteristic speed for sampling.
  const fan = (a: SrState1D, sgn: number) => {
    const pts: { xi: number; s: SrState1D }[] = [];
    behind(a, ps, g, sgn, 4000, (_pp, s) => pts.push({ xi: lambda(s.rho, s.vx, s.vt, s.p, g, sgn), s }));
    return pts;
  };
  const fanL = wl.shock ? null : fan(L, -1);
  const fanR = wr.shock ? null : fan(R, 1);
  const inFan = (pts: { xi: number; s: SrState1D }[], xi: number): SrState1D => {
    // xi increases along the left fan (head to tail) and decreases along the right one.
    const inc = pts[pts.length - 1].xi > pts[0].xi;
    let a = 0;
    let b = pts.length - 1;
    while (b - a > 1) {
      const m = (a + b) >> 1;
      if (pts[m].xi > xi === inc) b = m;
      else a = m;
    }
    const t = (xi - pts[a].xi) / (pts[b].xi - pts[a].xi);
    const s0 = pts[a].s;
    const s1 = pts[b].s;
    const lerp = (x: number, y: number) => x + (y - x) * t;
    return { rho: lerp(s0.rho, s1.rho), vx: lerp(s0.vx, s1.vx), vt: lerp(s0.vt, s1.vt), p: lerp(s0.p, s1.p) };
  };

  const sol = ((xi: number): SrState1D => {
    if (xi <= vs) {
      if (xi <= wl.head) return L;
      if (xi >= wl.tail) return { rho: wl.rho, vx: wl.vx, vt: wl.vt, p: ps };
      return inFan(fanL!, xi);
    }
    if (xi >= wr.head) return R;
    if (xi <= wr.tail) return { rho: wr.rho, vx: wr.vx, vt: wr.vt, p: ps };
    return inFan(fanR!, xi);
  }) as SrRiemannSolution;
  sol.pStar = ps;
  sol.vStar = vs;
  sol.rhoStarL = wl.rho;
  sol.rhoStarR = wr.rho;
  sol.speeds = { lHead: wl.head, lTail: wl.tail, contact: vs, rTail: wr.tail, rHead: wr.head };
  return sol;
}
