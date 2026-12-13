// Light's paths through a metric, float64 reference of the lensed view (plans/lensed-view.md
// section 3; render/rays_kerr.wgsl is the same in the shader). Light in 3+1 form, coordinate
// time the parameter and the covariant spatial momentum p_i the unknown beside the position:
//
//   dx^i/dt = alpha gamma^ij p_j / |p| - beta^i,
//   dp_i/dt = -|p| d_i alpha + p_j d_i beta^j - (alpha / 2|p|) p_j p_k d_i gamma^jk,   |p|^2 = gamma^jk p_j p_k.
//
// The null condition is built in (the energy alpha |p| - beta^i p_i is never solved for), and
// the size of p does not matter: it is set to 1 (flat norm) after every step. A picture's rays
// are followed backward from the eye: p is the momentum of the light arriving, the step in t
// negative.
import { horizon, metricAt, type BlackHole, type V3 } from './gr_metric';

const dot = (a: V3, b: V3) => a[0] * b[0] + a[1] * b[1] + a[2] * b[2];
const add = (a: V3, b: V3, w: number): V3 => [a[0] + w * b[0], a[1] + w * b[1], a[2] + w * b[2]];

/** A slice's metric at a point, with the gradients the rays need. d...[i] is the derivative along axis i. */
export interface SliceAt {
  alpha: number;
  /** beta^i */
  beta: V3;
  /** gamma_ij */
  g: [V3, V3, V3];
  dAlpha: V3;
  /** dBeta[i][j] = d_i beta^j */
  dBeta: [V3, V3, V3];
  /** dG[i][j][k] = d_i gamma_jk */
  dG: [V3, V3, V3][];
}
export type SliceFn = (x: V3) => SliceAt;

export interface RayRate { dx: V3; dp: V3 }

const inverse3 = (g: [V3, V3, V3]): [V3, V3, V3] => {
  const [a, b, c] = g;
  const co: [V3, V3, V3] = [
    [b[1] * c[2] - b[2] * c[1], a[2] * c[1] - a[1] * c[2], a[1] * b[2] - a[2] * b[1]],
    [b[2] * c[0] - b[0] * c[2], a[0] * c[2] - a[2] * c[0], a[2] * b[0] - a[0] * b[2]],
    [b[0] * c[1] - b[1] * c[0], a[1] * c[0] - a[0] * c[1], a[0] * b[1] - a[1] * b[0]],
  ];
  const det = a[0] * co[0][0] + a[1] * co[1][0] + a[2] * co[2][0];
  return co.map((row) => row.map((v) => v / det)) as [V3, V3, V3];
};

/** The rates of x and p in any metric. (p_j p_k d_i gamma^jk = -p^a p^b d_i gamma_ab, p^a = gamma^aj p_j.) */
export function rayRate(m: SliceAt, p: V3): RayRate {
  const gu = inverse3(m.g);
  const pu: V3 = [dot(gu[0], p), dot(gu[1], p), dot(gu[2], p)];
  const n = Math.sqrt(dot(pu, p));
  const dx = add(pu.map((c) => (m.alpha * c) / n) as V3, m.beta, -1);
  const dp: V3 = [0, 0, 0];
  for (let i = 0; i < 3; i++) {
    let gg = 0;
    for (let a = 0; a < 3; a++) for (let b = 0; b < 3; b++) gg += pu[a] * pu[b] * m.dG[i][a][b];
    dp[i] = -n * m.dAlpha[i] + dot(p, m.dBeta[i]) + (m.alpha / (2 * n)) * gg;
  }
  return { dx, dp };
}

/** The Kerr-Schild slice as a SliceAt: gamma_ij = delta + 2H l_i l_j, alpha = 1 / s, beta^i = 2H l_i / s^2. */
export function kerrSlice(bh: BlackHole): SliceFn {
  return (x) => {
    const m = metricAt(bh, x);
    const s2 = 1 + 2 * m.H;
    const s = Math.sqrt(s2);
    const g = [0, 1, 2].map((i) => [0, 1, 2].map((j) => (i === j ? 1 : 0) + 2 * m.H * m.l[i] * m.l[j])) as [V3, V3, V3];
    const dAlpha = m.dH.map((d) => -d / (s * s2)) as V3;
    const dBeta = [0, 1, 2].map((i) => [0, 1, 2].map((j) => (2 * m.dH[i] * m.l[j]) / (s2 * s2) + (2 * m.H * m.dl[i][j]) / s2)) as [V3, V3, V3];
    const dG = [0, 1, 2].map((i) => [0, 1, 2].map((j) => [0, 1, 2].map((k) => 2 * m.dH[i] * m.l[j] * m.l[k] + 2 * m.H * (m.dl[i][j] * m.l[k] + m.l[j] * m.dl[i][k])))) as [V3, V3, V3][];
    return { alpha: 1 / s, beta: m.l.map((c) => (2 * m.H * c) / s2) as V3, g, dAlpha, dBeta, dG };
  };
}

/**
 * The rates on the Kerr-Schild metric as the shader writes them (render/rays_kerr.wgsl
 * ray_rate): flat space plus terms in h = 2H, with q = h / (1 + h), lp = l.p and
 * w_i = p_j d_i l_j,
 *
 *   |p|^2 = p.p - q lp^2,   dx/dt = (p - q lp l) / (s |p|) - q l,
 *   dp_i/dt = d_i h [ |p| / (2 s^3) + lp / s^4 + lp^2 / (2 s^5 |p|) ] + q w_i (1 + lp / (s |p|)).
 *
 * `R` rounds what the shader would hold in single precision (Math.fround; the identity for float64).
 */
export function kerrRayRate(bh: BlackHole, x: V3, p: V3, R: (v: number) => number = (v) => v): RayRate {
  const m = metricAt(bh, x.map(R) as V3);
  const h = R(2 * m.H);
  const l = m.l.map(R) as V3;
  const dh = m.dH.map((d) => R(2 * d)) as V3;
  const s2 = R(1 + h);
  const s = R(Math.sqrt(s2));
  const q = R(h / s2);
  const lp = R(dot(l, p));
  const n = R(Math.sqrt(Math.max(R(dot(p, p) - q * lp * lp), 1e-30)));
  const w: V3 = [R(dot(p, m.dl[0])), R(dot(p, m.dl[1])), R(dot(p, m.dl[2]))];
  const ka = R(n / (2 * s * s2) + lp / (s2 * s2) + (lp * lp) / (2 * s * s2 * s2 * n));
  const kb = R(q * (1 + lp / (s * n)));
  return {
    dx: [0, 1, 2].map((i) => R((p[i] - q * lp * l[i]) / (s * n) - q * l[i])) as V3,
    dp: [0, 1, 2].map((i) => R(dh[i] * ka + kb * w[i])) as V3,
  };
}

/** What light keeps on the Kerr metric, over its energy: the angular momentum about the spin, and Carter's constant over E^2. */
export function kerrConstants(bh: BlackHole, x: V3, p: V3): { energy: number; lz: number; carter: number } {
  const m = metricAt(bh, x);
  const s2 = 1 + 2 * m.H;
  const lp = dot(m.l, p);
  const n = Math.sqrt(dot(p, p) - ((2 * m.H) / s2) * lp * lp);
  // E = -p_t = alpha |p| - beta^i p_i.
  const energy = n / Math.sqrt(s2) - ((2 * m.H) / s2) * lp;
  const lz = x[0] * p[1] - x[1] * p[0];
  // p_theta at fixed r and phi of Kerr-Schild's spheroidal coordinates: dx/dtheta = (x cot, y cot, -r sin).
  const ct = x[2] / m.r;
  const st = Math.sqrt(Math.max(1 - ct * ct, 1e-300));
  const pth = ((x[0] * p[0] + x[1] * p[1]) * ct) / st - m.r * st * p[2];
  const a = bh.spin;
  const carter = pth * pth + ct * ct * (-a * a * energy * energy + (lz * lz) / (st * st));
  return { energy, lz: lz / energy, carter: carter / (energy * energy) };
}

export interface TraceOptions {
  /** The longest step, as coordinate length (a picture's gas sample). Default: none. */
  ds?: number;
  /** The most p may turn in a step, |dp| / |p|. */
  turn?: number;
  /** The longest step as a share of the distance from the hole. */
  far?: number;
  /** A ray ends in the hole inside this many horizon radii (backward, it never crosses: it stalls there). */
  stop?: number;
  /** ... and on the sky beyond this radius, going out. */
  sky?: number;
  /** The most steps. */
  steps?: number;
  /** Single precision, as the shader: the state and what the rates are formed from are rounded. */
  single?: boolean;
  /** Fourth-order steps (the default, as the shader), or the midpoint. */
  rk4?: boolean;
  /** The metric from a function (a lattice's interpolant) in place of Kerr's closed form. */
  slice?: SliceFn;
}
/** What the shader marches with (render/rays_kerr.wgsl RAY_TURN, RAY_FAR, RAY_STOP). */
export const RAY_DEFAULTS = { turn: 0.1, far: 0.3, stop: 1.03, sky: 1e4, steps: 20000, rk4: true };

export interface Traced {
  end: 'hole' | 'sky' | 'limit';
  x: V3;
  /** The direction the ray has there, a unit vector (backward from the eye: where the light came from). */
  dir: V3;
  steps: number;
  /** The coordinate time the light took. */
  time: number;
  /** The largest departures of L_z / E and Q / E^2 from their starting values along the ray. */
  drift: { lz: number; carter: number };
  /** L_z / E and Q / E^2 at the start. */
  lz: number;
  carter: number;
}

/**
 * A picture's ray: from the eye at x0 (from the hole) along `dir`, backward in time. The eye's
 * pixel direction is taken as p in the flat frame, p = -dir.
 */
export function traceRay(bh: BlackHole, x0: V3, dir: V3, o: TraceOptions = {}): Traced {
  const opt = { ...RAY_DEFAULTS, ...o };
  const R = opt.single ? Math.fround : (v: number) => v;
  const rate = opt.slice ? (x: V3, p: V3) => rayRate(opt.slice!(x), p) : (x: V3, p: V3) => kerrRayRate(bh, x, p, R);
  const dl = Math.hypot(...dir);
  let x = x0.map(R) as V3;
  let p = dir.map((c) => R(-c / dl)) as V3;
  const c0 = kerrConstants(bh, x, p);
  const drift = { lz: 0, carter: 0 };
  const rh = horizon(bh);
  let time = 0;
  let end: Traced['end'] = 'limit';
  let steps = 0;
  let k = rate(x, p);
  for (; steps < opt.steps; steps++) {
    const r = Math.hypot(...x);
    const v = Math.hypot(...k.dx);
    let dt = Math.min((opt.turn * Math.hypot(...p)) / Math.max(Math.hypot(...k.dp), 1e-300), (opt.far * r) / v);
    if (opt.ds !== undefined) dt = Math.min(dt, opt.ds / v);
    dt = -dt;
    if (opt.rk4) {
      const k2 = rate(add(x, k.dx, 0.5 * dt), add(p, k.dp, 0.5 * dt));
      const k3 = rate(add(x, k2.dx, 0.5 * dt), add(p, k2.dp, 0.5 * dt));
      const k4 = rate(add(x, k3.dx, dt), add(p, k3.dp, dt));
      x = [0, 1, 2].map((i) => R(x[i] + (dt / 6) * (k.dx[i] + 2 * k2.dx[i] + 2 * k3.dx[i] + k4.dx[i]))) as V3;
      p = [0, 1, 2].map((i) => R(p[i] + (dt / 6) * (k.dp[i] + 2 * k2.dp[i] + 2 * k3.dp[i] + k4.dp[i]))) as V3;
    } else {
      const km = rate(add(x, k.dx, 0.5 * dt).map(R) as V3, add(p, k.dp, 0.5 * dt).map(R) as V3);
      x = add(x, km.dx, dt).map(R) as V3;
      p = add(p, km.dp, dt).map(R) as V3;
    }
    const pn = Math.hypot(...p);
    p = p.map((c) => R(c / pn)) as V3;
    time -= dt;
    k = rate(x, p);
    const c = kerrConstants(bh, x, p);
    drift.lz = Math.max(drift.lz, Math.abs(c.lz - c0.lz));
    drift.carter = Math.max(drift.carter, Math.abs(c.carter - c0.carter));
    const m = metricAt(bh, x);
    if (m.r < opt.stop * rh) { end = 'hole'; steps++; break; }
    // (Backward, the ray moves along -dx/dt.)
    if (Math.hypot(...x) > opt.sky && -dot(x, k.dx) > 0) { end = 'sky'; steps++; break; }
  }
  const vn = Math.hypot(...k.dx);
  return { end, x, dir: k.dx.map((c) => -c / vn) as V3, steps, time, drift, lz: c0.lz, carter: c0.carter };
}

/**
 * A metric as a lens box holds it (plans/lensed-view.md section 4; render/lens_box.wgsl,
 * render/rays_box.wgsl): alpha, beta^i and the inverse metric gamma^ij at the points of a
 * lattice of spacing h, each with its gradient there by central differences, and between the
 * points both the values and the gradients trilinear.
 */
export function latticeSlice(exact: SliceFn, h: number): SliceFn {
  const pack = (m: SliceAt) => {
    const u = inverse3(m.g);
    return [m.alpha, ...m.beta, u[0][0], u[0][1], u[0][2], u[1][1], u[1][2], u[2][2]];
  };
  const values = new Map<string, number[]>();
  const value = (i: number, j: number, k: number) => {
    const key = i + ',' + j + ',' + k;
    let v = values.get(key);
    if (!v) values.set(key, (v = pack(exact([i * h, j * h, k * h]))));
    return v;
  };
  const sym = (q: number[]): [V3, V3, V3] => [[q[4], q[5], q[6]], [q[5], q[7], q[8]], [q[6], q[8], q[9]]];
  return (x) => {
    const val = new Array<number>(10).fill(0);
    const grad = [0, 1, 2].map(() => new Array<number>(10).fill(0));
    const c = x.map((v) => Math.floor(v / h));
    const f = x.map((v, i) => v / h - c[i]);
    for (let q = 0; q < 8; q++) {
      const e = [q & 1, (q >> 1) & 1, q >> 2];
      const w = (e[0] ? f[0] : 1 - f[0]) * (e[1] ? f[1] : 1 - f[1]) * (e[2] ? f[2] : 1 - f[2]);
      const at = [c[0] + e[0], c[1] + e[1], c[2] + e[2]];
      const v = value(at[0], at[1], at[2]);
      for (let a = 0; a < 3; a++) {
        const d = [0, 0, 0];
        d[a] = 1;
        const hi = value(at[0] + d[0], at[1] + d[1], at[2] + d[2]);
        const lo = value(at[0] - d[0], at[1] - d[1], at[2] - d[2]);
        for (let m = 0; m < 10; m++) grad[a][m] += (w * (hi[m] - lo[m])) / (2 * h);
      }
      for (let m = 0; m < 10; m++) val[m] += w * v[m];
    }
    // (SliceAt holds the metric with its indices down: d gamma_ij = -gamma_ia d gamma^ab gamma_bj.)
    const g = inverse3(sym(val));
    const dG = grad.map((d) => {
      const du = sym(d);
      return [0, 1, 2].map((i) => [0, 1, 2].map((j) => {
        let t = 0;
        for (let a = 0; a < 3; a++) for (let b = 0; b < 3; b++) t -= g[i][a] * du[a][b] * g[b][j];
        return t;
      })) as [V3, V3, V3];
    });
    return { alpha: val[0], beta: [val[1], val[2], val[3]], g, dAlpha: [grad[0][0], grad[1][0], grad[2][0]], dBeta: grad.map((d) => [d[1], d[2], d[3]]) as [V3, V3, V3], dG };
  };
}

/** Equatorial light on a circular orbit of radius r: its L_z / E (the shadow's edges in the equatorial plane are the two orbits' values). */
export const photonOrbitLz = (bh: BlackHole, r: number) => (r * r * (r - 3 * bh.mass) + bh.spin * bh.spin * (r + bh.mass)) / (bh.spin * (bh.mass - r));
/** The radii of the equatorial circular orbits of light, prograde and retrograde. */
export const photonOrbits = (bh: BlackHole): [number, number] => [
  2 * bh.mass * (1 + Math.cos((2 / 3) * Math.acos(-bh.spin / bh.mass))),
  2 * bh.mass * (1 + Math.cos((2 / 3) * Math.acos(bh.spin / bh.mass))),
];
