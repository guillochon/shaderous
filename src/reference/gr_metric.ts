// Float64 Kerr metric in Cartesian Kerr-Schild coordinates, G = c = 1 (plans/general-relativity.md
// section 2): g = eta + 2 H l l, with the spin along +z. Everything the relativistic state needs
// is in closed form from H and l, each as "flat space plus a term in H":
//
//   lapse alpha = 1 / s, s = sqrt(1 + 2H);   shift beta^i = 2H l_i / s^2;
//   gamma_ij = delta_ij + 2H l_i l_j;        gamma^ij = delta_ij - 2H l_i l_j / s^2;
//   g^{mu nu} = eta^{mu nu} - 2H l^mu l^nu,  l^mu = (-1, l_x, l_y, l_z);   sqrt(-g) = 1.
//
// The spatial part of l is a unit vector (l is null), so l_j d_i l_j = 0.
// Also: Boyer-Lindquist quantities for setups (horizon, orbits, the map of a four-velocity to
// Cartesian Kerr-Schild).

export type V3 = [number, number, number];
export type V4 = [number, number, number, number];

export interface BlackHole {
  /** mass M; lengths are in code units, so M = 1 makes them gravitational radii */
  mass: number;
  /** spin a (|a| < M), along +z */
  spin: number;
}

/** The metric at a point: H, the spatial part of l (l_t = 1), and their gradients. */
export interface MetricAt {
  H: number;
  l: V3;
  /** dH[i] = d_i H */
  dH: V3;
  /** dl[i][j] = d_i l_j */
  dl: [V3, V3, V3];
  /** the Kerr-Schild radius (Boyer-Lindquist's r) */
  r: number;
}

/** Flat space: H = 0 (l is then of no account; a unit vector is kept so that no formula divides by zero). */
export const FLAT: MetricAt = { H: 0, l: [1, 0, 0], dH: [0, 0, 0], dl: [[0, 0, 0], [0, 0, 0], [0, 0, 0]], r: Infinity };

const dot = (a: V3, b: V3) => a[0] * b[0] + a[1] * b[1] + a[2] * b[2];

/**
 * The Kerr-Schild radius of a point: the positive root of r^4 - (R^2 - a^2) r^2 - a^2 z^2 = 0,
 * R^2 = x^2 + y^2 + z^2, in the form that does not cancel on either side of R = a.
 */
export function ksRadius(bh: BlackHole, x: V3): number {
  const a = bh.spin;
  const P = dot(x, x) - a * a;
  const q = Math.sqrt(P * P + 4 * a * a * x[2] * x[2]);
  const r2 = P >= 0 ? 0.5 * (P + q) : (2 * a * a * x[2] * x[2]) / (q - P);
  return Math.sqrt(r2);
}

/** H, l and their gradients at x (relative to the hole). */
export function metricAt(bh: BlackHole, x: V3): MetricAt {
  const a = bh.spin;
  const M = bh.mass;
  const r = ksRadius(bh, x);
  // Q = 2 r^2 - R^2 + a^2 = sqrt((R^2 - a^2)^2 + 4 a^2 z^2), and r^4 + a^2 z^2 = r^2 Q: H = M r / Q.
  const P = dot(x, x) - a * a;
  const Q = Math.sqrt(P * P + 4 * a * a * x[2] * x[2]);
  const H = (M * r) / Q;
  const ra = r * r + a * a;
  const l: V3 = [(r * x[0] + a * x[1]) / ra, (r * x[1] - a * x[0]) / ra, x[2] / r];
  // d_i r = (x_i r^2 + a^2 z delta_iz) / (r Q)
  const dr: V3 = [(x[0] * r) / Q, (x[1] * r) / Q, (x[2] * (r * r + a * a)) / (r * Q)];
  const dH: V3 = [0, 0, 0];
  const dl: [V3, V3, V3] = [[0, 0, 0], [0, 0, 0], [0, 0, 0]];
  for (let i = 0; i < 3; i++) {
    const dQ = 4 * r * dr[i] - 2 * x[i];
    dH[i] = (M * (dr[i] * Q - r * dQ)) / (Q * Q);
    const k = (2 * r * dr[i]) / ra;
    dl[i][0] = (dr[i] * x[0] + (i === 0 ? r : 0) + (i === 1 ? a : 0)) / ra - l[0] * k;
    dl[i][1] = (dr[i] * x[1] + (i === 1 ? r : 0) - (i === 0 ? a : 0)) / ra - l[1] * k;
    dl[i][2] = (i === 2 ? 1 : 0) / r - (x[2] * dr[i]) / (r * r);
  }
  return { H, l, dH, dl, r };
}

/** s = sqrt(1 + 2H) = 1 / lapse. */
export const sOf = (m: MetricAt) => Math.sqrt(1 + 2 * m.H);
export const lapse = (m: MetricAt) => 1 / sOf(m);
/** 1 - lapse, formed without cancellation: 2H / (s (s + 1)). */
export const oneMinusLapse = (m: MetricAt) => {
  const s = sOf(m);
  return (2 * m.H) / (s * (s + 1));
};
/** beta^i = 2H l_i / (1 + 2H) */
export const shift = (m: MetricAt): V3 => {
  const k = (2 * m.H) / (1 + 2 * m.H);
  return [k * m.l[0], k * m.l[1], k * m.l[2]];
};
/** gamma_ij a^j */
export const lower = (m: MetricAt, a: V3): V3 => {
  const k = 2 * m.H * dot(m.l, a);
  return [a[0] + k * m.l[0], a[1] + k * m.l[1], a[2] + k * m.l[2]];
};
/** gamma^ij a_j */
export const raise = (m: MetricAt, a: V3): V3 => {
  const k = (2 * m.H * dot(m.l, a)) / (1 + 2 * m.H);
  return [a[0] - k * m.l[0], a[1] - k * m.l[1], a[2] - k * m.l[2]];
};
/** gamma_ij a^i b^j */
export const dotLow = (m: MetricAt, a: V3, b: V3) => dot(a, b) + 2 * m.H * dot(m.l, a) * dot(m.l, b);
/** gamma^ij a_i b_j */
export const dotUp = (m: MetricAt, a: V3, b: V3) => dot(a, b) - (2 * m.H * dot(m.l, a) * dot(m.l, b)) / (1 + 2 * m.H);

/** g_{mu nu} as a 4x4 array (index 0 is t). For tests and setups; the solver uses the closed forms above. */
export function g4(m: MetricAt): number[][] {
  const l4 = [1, m.l[0], m.l[1], m.l[2]];
  const g: number[][] = [];
  for (let i = 0; i < 4; i++) {
    g.push([]);
    for (let j = 0; j < 4; j++) g[i].push((i === j ? (i === 0 ? -1 : 1) : 0) + 2 * m.H * l4[i] * l4[j]);
  }
  return g;
}

/** g^{mu nu} */
export function g4inv(m: MetricAt): number[][] {
  const l4 = [-1, m.l[0], m.l[1], m.l[2]];
  const g: number[][] = [];
  for (let i = 0; i < 4; i++) {
    g.push([]);
    for (let j = 0; j < 4; j++) g[i].push((i === j ? (i === 0 ? -1 : 1) : 0) - 2 * m.H * l4[i] * l4[j]);
  }
  return g;
}

/** d_i g_{mu nu}, [i][mu][nu] (i = 0, 1, 2 for x, y, z). */
export function dg4(m: MetricAt): number[][][] {
  const l4 = [1, m.l[0], m.l[1], m.l[2]];
  const out: number[][][] = [];
  for (let i = 0; i < 3; i++) {
    const dl4 = [0, m.dl[i][0], m.dl[i][1], m.dl[i][2]];
    const g: number[][] = [];
    for (let mu = 0; mu < 4; mu++) {
      g.push([]);
      for (let nu = 0; nu < 4; nu++) g[mu].push(2 * m.dH[i] * l4[mu] * l4[nu] + 2 * m.H * (dl4[mu] * l4[nu] + l4[mu] * dl4[nu]));
    }
    out.push(g);
  }
  return out;
}

/** The four-velocity u^mu of the normal-frame velocity u~^i (W = sqrt(1 + gamma_ij u~^i u~^j), u^t = W / alpha, u^i = u~^i - beta^i u^t). */
export function fourVelocity(m: MetricAt, ut: V3): V4 {
  const W = Math.sqrt(1 + dotLow(m, ut, ut));
  const s = sOf(m);
  const k = (2 * m.H * W) / s;
  return [W * s, ut[0] - k * m.l[0], ut[1] - k * m.l[1], ut[2] - k * m.l[2]];
}

/** The normal-frame velocity u~^i = u^i + beta^i u^t of a four-velocity. */
export function normalVelocity(m: MetricAt, u: V4): V3 {
  const b = shift(m);
  return [u[1] + b[0] * u[0], u[2] + b[1] * u[0], u[3] + b[2] * u[0]];
}

// ---- Boyer-Lindquist quantities ----

/** Outer horizon, r_h = M + sqrt(M^2 - a^2). */
export const horizon = (bh: BlackHole) => bh.mass + Math.sqrt(bh.mass * bh.mass - bh.spin * bh.spin);

/** Innermost stable circular orbit in the equatorial plane (Bardeen, Press & Teukolsky 1972), prograde by default. */
export function isco(bh: BlackHole, prograde = true): number {
  const M = bh.mass;
  const x = bh.spin / M;
  const z1 = 1 + Math.cbrt(1 - x * x) * (Math.cbrt(1 + x) + Math.cbrt(1 - x));
  const z2 = Math.sqrt(3 * x * x + z1 * z1);
  const sgn = (prograde ? 1 : -1) * Math.sign(x || 1);
  return M * (3 + z2 - sgn * Math.sqrt((3 - z1) * (3 + z1 + 2 * z2)));
}

/** Angular velocity dphi/dt of the prograde circular geodesic at r in the equatorial plane. */
export const keplerOmega = (bh: BlackHole, r: number) => Math.sqrt(bh.mass) / (Math.pow(r, 1.5) + bh.spin * Math.sqrt(bh.mass));

/** Boyer-Lindquist metric functions at (r, theta). */
export function blFunctions(bh: BlackHole, r: number, th: number) {
  const a = bh.spin;
  const M = bh.mass;
  const sth = Math.sin(th);
  const cth = Math.cos(th);
  const sigma = r * r + a * a * cth * cth;
  const delta = r * r - 2 * M * r + a * a;
  const A = (r * r + a * a) ** 2 - delta * a * a * sth * sth;
  return {
    sigma,
    delta,
    A,
    gtt: -(1 - (2 * M * r) / sigma),
    gtphi: (-2 * M * a * r * sth * sth) / sigma,
    gphiphi: (A * sth * sth) / sigma,
    grr: sigma / delta,
    gthth: sigma,
  };
}

/** The point (r, theta, phi) of Kerr-Schild's spheroidal coordinates in Cartesian ones: x + i y = (r + i a) e^{i phi} sin(theta). */
export function ksPoint(bh: BlackHole, r: number, th: number, ph: number): V3 {
  const a = bh.spin;
  const sth = Math.sin(th);
  return [sth * (r * Math.cos(ph) - a * Math.sin(ph)), sth * (r * Math.sin(ph) + a * Math.cos(ph)), r * Math.cos(th)];
}

/** (r, theta, phi) of a Cartesian point. */
export function ksSpheroidal(bh: BlackHole, x: V3): V3 {
  const r = ksRadius(bh, x);
  const th = Math.acos(Math.max(-1, Math.min(1, x[2] / r)));
  // x + i y = (r + i a) e^{i phi} sin(theta)
  const ph = Math.atan2(x[1], x[0]) - Math.atan2(bh.spin, r);
  return [r, th, ph];
}

/**
 * A four-velocity (or any vector) with Boyer-Lindquist components (t, r, theta, phi) at the
 * Kerr-Schild point (r, theta, phi), in Cartesian Kerr-Schild components. The two systems
 * share r and theta: t_KS = t + 2M int r dr / Delta, phi_KS = phi + a int dr / Delta.
 */
export function blToCartesian(bh: BlackHole, r: number, th: number, ph: number, u: V4): V4 {
  const a = bh.spin;
  const delta = r * r - 2 * bh.mass * r + a * a;
  const ut = u[0] + ((2 * bh.mass * r) / delta) * u[1];
  const ur = u[1];
  const uth = u[2];
  const uph = u[3] + (a / delta) * u[1];
  const sth = Math.sin(th);
  const cth = Math.cos(th);
  const c = Math.cos(ph);
  const s = Math.sin(ph);
  const x = sth * (r * c - a * s);
  const y = sth * (r * s + a * c);
  return [
    ut,
    sth * c * ur + cth * (r * c - a * s) * uth - y * uph,
    sth * s * ur + cth * (r * s + a * c) * uth + x * uph,
    cth * ur - r * sth * uth,
  ];
}
