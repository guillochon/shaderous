// An evolving metric on refined blocks: what the CPU does with a few samples of the fields
// (plans/evolving-metric.md stage 3). Each black hole's position is followed (it moves at
// minus the shift) and the mesh is nested around it; the gravitational wave is read on a sphere
// from the Weyl tensor and projected on the l = 2 harmonics of spin weight -2; a black hole's
// mass is found from the area of the surface where outgoing light stops spreading.
import { AL, AXX, BX, CHI, HXX, KH, TH, NF } from '../reference/z4c';
import type { MetricBlocks } from './z4c_blocks';
import { BLOCK, anyOf, buildMesh, nestedCubes, type MetricMesh, type Wants } from './z4c_mesh';

export type V3 = [number, number, number];

/** Fields that can be sampled at points: an evolving metric on blocks, or a snapshot of one on the uniform grid (MetricGpu.snapshot). */
export interface Sampled {
  /** NF numbers a point. */
  probe(points: readonly (readonly [number, number, number])[]): Promise<Float32Array>;
  /** The box's corners and its six faces. */
  readonly extent: { lo: Readonly<V3>; hi: Readonly<V3>; edges: readonly string[] };
}
const SYM = [0, 1, 2, 1, 3, 4, 2, 4, 5];

/** Where a half turn (a low face of x or y of a box, gr/z4c_blocks.ts BlockEdge) carries a point past that face: back inside, turned about the line through the face's middle. Null with no such face, or for a point inside. */
export function turned(extent: { lo: Readonly<V3>; hi: Readonly<V3>; edges: readonly string[] }, p: Readonly<V3>): V3 | null {
  for (const a of [0, 1]) {
    if (extent.edges[2 * a] !== 'halfturn' || p[a] >= extent.lo[a]) continue;
    const b = 1 - a;
    const q: V3 = [p[0], p[1], p[2]];
    q[a] = 2 * extent.lo[a] - p[a];
    q[b] = extent.lo[b] + extent.hi[b] - p[b];
    return q;
  }
  return null;
}

/** Points brought inside the box through its mirrors and its half turn, and for each the sign a vector's component along each axis takes there. */
export function fold(m: Sampled, points: readonly Readonly<V3>[]): { inside: V3[]; sign: V3[] } {
  const { lo: low, hi: high, edges } = m.extent;
  const inside: V3[] = [];
  const sign: V3[] = [];
  for (const p of points) {
    const t = turned(m.extent, p);
    const q: V3 = t ?? [p[0], p[1], p[2]];
    // (Half a turn about z: a vector's x and y change sign.)
    const s: V3 = t ? [-1, -1, 1] : [1, 1, 1];
    for (let a = 0; a < 3; a++) {
      const lo = low[a];
      const hi = high[a];
      if (q[a] < lo && edges[2 * a] === 'mirror') {
        q[a] = 2 * lo - q[a];
        s[a] = -1;
      } else if (q[a] > hi && edges[2 * a + 1] === 'mirror') {
        q[a] = 2 * hi - q[a];
        s[a] = -1;
      }
    }
    inside.push(q);
    sign.push(s);
  }
  return { inside, sign };
}

/** The geometry at a point: the metric of space and the extrinsic curvature (xx, xy, xz, yy, yz, zz), the lapse and the shift. */
export interface Geometry {
  g: Float64Array;
  k: Float64Array;
  alpha: Float64Array;
  beta: Float64Array;
}

/** The geometry at points anywhere, the box's mirrors included: 6, 6, 1 and 3 numbers a point. */
export async function geometry(m: Sampled, points: readonly Readonly<V3>[]): Promise<Geometry> {
  const { inside, sign } = fold(m, points);
  const u = await m.probe(inside);
  const n = points.length;
  const out: Geometry = { g: new Float64Array(6 * n), k: new Float64Array(6 * n), alpha: new Float64Array(n), beta: new Float64Array(3 * n) };
  for (let p = 0; p < n; p++) {
    const b = NF * p;
    const chi = 1 + u[b + CHI];
    const K = u[b + KH] + 2 * u[b + TH];
    for (let i = 0; i < 3; i++) {
      for (let j = i; j < 3; j++) {
        const q = SYM[3 * i + j];
        const s = sign[p][i] * sign[p][j];
        const gt = (i === j ? 1 : 0) + u[b + HXX + q];
        out.g[6 * p + q] = (s * gt) / chi;
        out.k[6 * p + q] = (s * (u[b + AXX + q] + (gt * K) / 3)) / chi;
      }
      out.beta[3 * p + i] = sign[p][i] * u[b + BX + i];
    }
    out.alpha[p] = 1 + u[b + AL];
  }
  return out;
}

/** The inverse of a symmetric matrix (xx, xy, xz, yy, yz, zz) and its determinant. */
function inverse(g: ArrayLike<number>, o: number, out: number[]): number {
  const [a, b, c, d, e, f] = [g[o], g[o + 1], g[o + 2], g[o + 3], g[o + 4], g[o + 5]];
  const c00 = d * f - e * e, c01 = c * e - b * f, c02 = b * e - c * d;
  const det = a * c00 + b * c01 + c * c02;
  out[0] = c00 / det;
  out[1] = c01 / det;
  out[2] = c02 / det;
  out[3] = (a * f - c * c) / det;
  out[4] = (b * c - a * e) / det;
  out[5] = (a * d - b * b) / det;
  return det;
}

/** Gauss-Legendre nodes and weights on (-1, 1). */
function gauss(n: number): { x: number[]; w: number[] } {
  const x: number[] = [];
  const w: number[] = [];
  for (let i = 0; i < n; i++) {
    let z = Math.cos((Math.PI * (i + 0.75)) / (n + 0.5));
    let dp = 1;
    for (let it = 0; it < 50; it++) {
      let p0 = 1, p1 = z;
      for (let k = 2; k <= n; k++) [p0, p1] = [p1, ((2 * k - 1) * z * p1 - (k - 1) * p0) / k];
      dp = (n * (z * p1 - p0)) / (z * z - 1);
      const dz = p1 / dp;
      z -= dz;
      if (Math.abs(dz) < 1e-15) break;
    }
    x.push(z);
    w.push(2 / ((1 - z * z) * dp * dp));
  }
  return { x, w };
}

/** Directions over the whole sphere with weights that sum to 4 pi: Gauss-Legendre in cos(theta), even in phi. */
function sphere(nTheta: number, nPhi: number): { dir: V3; theta: number; phi: number; w: number }[] {
  const { x, w } = gauss(nTheta);
  const out = [];
  for (let i = 0; i < nTheta; i++) {
    const theta = Math.acos(x[i]);
    for (let j = 0; j < nPhi; j++) {
      const phi = (2 * Math.PI * (j + 0.5)) / nPhi;
      out.push({ dir: [Math.sin(theta) * Math.cos(phi), Math.sin(theta) * Math.sin(phi), x[i]] as V3, theta, phi, w: (w[i] * 2 * Math.PI) / nPhi });
    }
  }
  return out;
}

/**
 * The wave on the sphere of radius r about the origin: psi4 = (E_ij - i B_ij) mbar^i mbar^j with
 * mbar = (e_theta - i e_phi) / sqrt(2), the frame made orthonormal in the metric there starting
 * from the radius; and its projections on the harmonics of spin weight -2 with l = 2, as
 * [real, imaginary] for m = -2 to 2 (index m + 2).
 */
export async function psi4(m: MetricBlocks, r: number, nTheta = 12, nPhi = 24): Promise<[number, number][]> {
  const dirs = sphere(nTheta, nPhi);
  const points = dirs.map((d) => [r * d.dir[0], r * d.dir[1], r * d.dir[2]] as V3);
  const { inside, sign } = fold(m, points);
  const [geo, w] = await Promise.all([geometry(m, points), m.weyl(inside)]);
  const modes: [number, number][] = [[0, 0], [0, 0], [0, 0], [0, 0], [0, 0]];
  dirs.forEach((d, p) => {
    const g = (i: number, j: number) => geo.g[6 * p + SYM[3 * i + j]];
    const dot = (a: number[], b: number[]) => {
      let s = 0;
      for (let i = 0; i < 3; i++) for (let j = 0; j < 3; j++) s += g(i, j) * a[i] * b[j];
      return s;
    };
    const unit = (v: number[], ...against: number[][]) => {
      const o = [...v];
      for (const e of against) {
        const c = dot(v, e);
        for (let i = 0; i < 3; i++) o[i] -= c * e[i];
      }
      const n = Math.sqrt(dot(o, o));
      return o.map((x) => x / n);
    };
    const [st, ct, sp, cp] = [Math.sin(d.theta), Math.cos(d.theta), Math.sin(d.phi), Math.cos(d.phi)];
    const er = unit(d.dir);
    const et = unit([ct * cp, ct * sp, -st], er);
    const ep = unit([-sp, cp, 0], er, et);
    const flip = sign[p][0] * sign[p][1] * sign[p][2];
    const E = (a: number[], b: number[]) => {
      let s = 0;
      for (let i = 0; i < 3; i++) for (let j = 0; j < 3; j++) s += sign[p][i] * sign[p][j] * w[12 * p + SYM[3 * i + j]] * a[i] * b[j];
      return s;
    };
    const B = (a: number[], b: number[]) => {
      let s = 0;
      for (let i = 0; i < 3; i++) for (let j = 0; j < 3; j++) s += flip * sign[p][i] * sign[p][j] * w[12 * p + 6 + SYM[3 * i + j]] * a[i] * b[j];
      return s;
    };
    const re = 0.5 * (E(et, et) - E(ep, ep)) - B(et, ep);
    const im = -E(et, ep) - 0.5 * (B(et, et) - B(ep, ep));
    const Y = [
      Math.sqrt(5 / (64 * Math.PI)) * (1 - ct) ** 2,
      Math.sqrt(5 / (16 * Math.PI)) * st * (1 - ct),
      Math.sqrt(15 / (32 * Math.PI)) * st * st,
      Math.sqrt(5 / (16 * Math.PI)) * st * (1 + ct),
      Math.sqrt(5 / (64 * Math.PI)) * (1 + ct) ** 2,
    ];
    for (let mm = -2; mm <= 2; mm++) {
      const c = Math.cos(mm * d.phi), s = Math.sin(mm * d.phi);
      modes[mm + 2][0] += d.w * Y[mm + 2] * (re * c + im * s);
      modes[mm + 2][1] += d.w * Y[mm + 2] * (im * c - re * s);
    }
  });
  return modes;
}

/** Where the geometry is read: sampled fields, or a function of points (a known metric, for a test). */
export type GeometryOf = (points: readonly Readonly<V3>[]) => Promise<Geometry>;

/**
 * The real spherical harmonics up to degree L at a unit vector, orthonormal over the sphere:
 * out[l^2 + l + m], with cos(m phi) for m > 0 and sin(|m| phi) for m < 0.
 */
export function harmonics(L: number, n: Readonly<V3>, out: Float64Array): void {
  const x = Math.max(-1, Math.min(1, n[2]));
  const st = Math.sqrt(Math.max(0, 1 - x * x));
  const phi = Math.atan2(n[1], n[0]);
  let pmm = 1; // P_m^m
  for (let m = 0; m <= L; m++) {
    if (m > 0) pmm *= -(2 * m - 1) * st;
    let p0 = pmm, p1 = 0;
    for (let l = m; l <= L; l++) {
      let pl: number;
      if (l === m) pl = pmm;
      else if (l === m + 1) pl = x * (2 * m + 1) * pmm;
      else pl = ((2 * l - 1) * x * p0 - (l + m - 1) * p1) / (l - m);
      if (l > m) [p1, p0] = [p0, pl];
      // sqrt((2l + 1) / 4 pi * (l - m)! / (l + m)!)
      let ratio = 1;
      for (let q = l - m + 1; q <= l + m; q++) ratio /= q;
      const norm = Math.sqrt(((2 * l + 1) / (4 * Math.PI)) * ratio);
      if (m === 0) out[l * l + l] = norm * pl;
      else {
        out[l * l + l + m] = Math.SQRT2 * norm * pl * Math.cos(m * phi);
        out[l * l + l - m] = Math.SQRT2 * norm * pl * Math.sin(m * phi);
      }
    }
  }
}

export interface Horizon {
  /** sqrt(area / 16 pi), or NaN if no direction found the surface. */
  mass: number;
  /** The mean coordinate radius of the surface. */
  radius: number;
  /**
   * 1 where a surface of vanishing expansion was converged on. Otherwise the fraction of
   * directions in which the first look along radii saw one, and the mass and spin are that
   * look's (a surface near a coordinate sphere is then all it can measure).
   */
  found: number;
  /**
   * The surface's angular momentum about `center`, (1 / 8 pi) times the integral over it of
   * K_ij phi^i s^j for the rotations phi of the coordinates about each axis (the spin, where
   * those are near enough symmetries of the surface: a hole at rest, or the one left by a merger).
   */
  spin: V3;
  /** Whether the surface was converged on. */
  converged: boolean;
  /** The surface r = sum of shape[k] Y_k(direction) about `center` (harmonics()), when converged: to draw it, or to start the next search from. */
  shape?: Float64Array;
  /** The largest |expansion| left on the surface, times its radius; and the passes taken. */
  residual?: number;
  passes?: number;
}

export interface HorizonOptions {
  /** The degree of the surface's harmonics (default 8). */
  degree?: number;
  /** A surface to start from (an earlier Horizon.shape about the same center): the look along radii is skipped. */
  guess?: Float64Array;
}

const OFF7: V3[] = [[0, 0, 0], [1, 0, 0], [-1, 0, 0], [0, 1, 0], [0, -1, 0], [0, 0, 1], [0, 0, -1]];

/**
 * A black hole's apparent horizon about `center`: the surface r = h(direction), of any shape a
 * ray from the center meets once, on which outgoing light stops spreading, and the mass its
 * area gives. The expansion of the surfaces r - h = const is D_i s^i + K_ij s^i s^j - K, with s
 * their unit normal (the divergence differenced over `h`). First a look along radii between
 * rMin and rMax with the normal of coordinate spheres (which is the answer for a hole at rest
 * in this gauge, and a start otherwise); then h, as harmonics up to `degree`, is moved by the
 * expansion on it until that vanishes ([Gundlach 1998][Gundlach98]'s flow: each harmonic of
 * rho times the expansion taken off h, divided by 1 + l (l + 1) / 2).
 */
export async function horizon(m: Sampled | GeometryOf, center: Readonly<V3>, rMin: number, rMax: number, h: number, nr = 40, nTheta = 6, nPhi = 12, options: HorizonOptions = {}): Promise<Horizon> {
  const geoOf: GeometryOf = typeof m === 'function' ? m : (points) => geometry(m, points);
  const L = options.degree ?? 8;
  const nk = (L + 1) ** 2;
  const gu = [0, 0, 0, 0, 0, 0];
  const first = options.guess && options.guess.length === nk ? null : await look(geoOf, center, rMin, rMax, h, nr, nTheta, nPhi);
  if (first && first.weight === 0) return { mass: NaN, radius: NaN, found: 0, spin: [NaN, NaN, NaN], converged: false };
  const rough: Horizon | null = first && {
    mass: Math.sqrt(((first.area / first.weight) * 4 * Math.PI) / (16 * Math.PI)), radius: first.radius / first.weight, found: first.weight / (4 * Math.PI),
    spin: [0, 1, 2].map((i) => (first.spin[i] * 4 * Math.PI) / first.weight) as V3, converged: false,
  };
  // The flow.
  const dirs = sphere(L + 2, 2 * L + 4);
  const Y = dirs.map((d) => {
    const y = new Float64Array(nk);
    harmonics(L, d.dir, y);
    return y;
  });
  const c = new Float64Array(nk);
  if (first) {
    // (Directions that missed take the mean of those that did not.)
    const mean = first.radius / first.weight;
    const fd = sphere(nTheta, nPhi);
    const y = new Float64Array(nk);
    // The look's radii as harmonics no finer than its directions can hold.
    const Lf = Math.min(L, nTheta - 1, Math.floor((nPhi - 1) / 2));
    fd.forEach((d, a) => {
      harmonics(L, d.dir, y);
      const r = Number.isNaN(first.r[a]) ? mean : first.r[a];
      for (let k = 0; k < (Lf + 1) ** 2; k++) c[k] += d.w * r * y[k];
    });
  } else c.set(options.guess!);
  const yb = new Float64Array(nk);
  const hAt = (x: number, y: number, z: number) => {
    const r = Math.hypot(x, y, z);
    harmonics(L, [x / r, y / r, z / r], yb);
    let v = 0;
    for (let k = 0; k < nk; k++) v += c[k] * yb[k];
    return v;
  };
  const A = 1 / (L * (L + 1)) + 0.5, B = 0.5;
  const res = new Float64Array(nk);
  let converged = false, residual = Infinity, passes = 0;
  let area = 0, radius = 0;
  const spin: V3 = [0, 0, 0];
  for (; passes < 200; passes++) {
    const rs = dirs.map((d, a) => {
      let v = 0;
      for (let k = 0; k < nk; k++) v += c[k] * Y[a][k];
      return v;
    });
    if (rs.some((r) => !(r > 0.25 * rMin && r < 2 * rMax))) break;
    const points: V3[] = [];
    dirs.forEach((d, a) => {
      for (const o of OFF7) points.push([center[0] + rs[a] * d.dir[0] + h * o[0], center[1] + rs[a] * d.dir[1] + h * o[1], center[2] + rs[a] * d.dir[2] + h * o[2]]);
    });
    const geo = await geoOf(points);
    /** At sample p, for the surfaces r - h = const: sqrt(gamma) s^i, and more at a ray's own point. */
    const at = (p: number) => {
      const det = inverse(geo.g, 6 * p, gu);
      const x = [points[p][0] - center[0], points[p][1] - center[1], points[p][2] - center[2]];
      const r = Math.hypot(x[0], x[1], x[2]);
      const n = x.map((v) => v / r);
      const e = 1e-4 * r;
      // The gradient of r - h: the radius's, less h's (which lies along the sphere).
      const F = [
        n[0] - (hAt(x[0] + e, x[1], x[2]) - hAt(x[0] - e, x[1], x[2])) / (2 * e),
        n[1] - (hAt(x[0], x[1] + e, x[2]) - hAt(x[0], x[1] - e, x[2])) / (2 * e),
        n[2] - (hAt(x[0], x[1], x[2] + e) - hAt(x[0], x[1], x[2] - e)) / (2 * e),
      ];
      const up = [0, 1, 2].map((i) => gu[SYM[3 * i]] * F[0] + gu[SYM[3 * i + 1]] * F[1] + gu[SYM[3 * i + 2]] * F[2]);
      const norm = Math.sqrt(up[0] * F[0] + up[1] * F[1] + up[2] * F[2]);
      const sv = up.map((v) => v / norm);
      const root = Math.sqrt(det);
      return { flux: sv.map((v) => root * v), root, norm, s: sv, n, x, r, gu: [gu[0], gu[3], gu[5]], gnn: [0, 1, 2].reduce((t, i) => t + [0, 1, 2].reduce((u, j) => u + gu[SYM[3 * i + j]] * n[i] * n[j], 0), 0) };
    };
    res.fill(0);
    residual = 0;
    area = 0;
    radius = 0;
    spin.fill(0);
    let bad = false;
    dirs.forEach((d, a) => {
      const p = 7 * a;
      const q = at(p);
      let div = 0;
      for (let i = 0; i < 3; i++) div += (at(p + 1 + 2 * i).flux[i] - at(p + 2 + 2 * i).flux[i]) / (2 * h);
      let kss = 0, tr = 0;
      const ks = [0, 0, 0];
      inverse(geo.g, 6 * p, gu);
      for (let i = 0; i < 3; i++) for (let j = 0; j < 3; j++) {
        kss += geo.k[6 * p + SYM[3 * i + j]] * q.s[i] * q.s[j];
        ks[i] += geo.k[6 * p + SYM[3 * i + j]] * q.s[j];
        tr += gu[SYM[3 * i + j]] * geo.k[6 * p + SYM[3 * i + j]];
      }
      const theta = div / q.root + kss - tr;
      // rho = 2 r^2 |grad F| / ((g^ij - s^i s^j) (delta_ij - n_i n_j)).
      const sn = q.s[0] * q.n[0] + q.s[1] * q.n[1] + q.s[2] * q.n[2];
      const rho = (2 * q.r * q.r * q.norm) / (q.gu[0] + q.gu[1] + q.gu[2] - (q.s[0] ** 2 + q.s[1] ** 2 + q.s[2] ** 2) - q.gnn + sn * sn);
      if (!Number.isFinite(theta) || !Number.isFinite(rho)) bad = true;
      residual = Math.max(residual, Math.abs(theta) * q.r);
      for (let k = 0; k < nk; k++) res[k] += d.w * rho * theta * Y[a][k];
      // (The area of r = h in a solid angle: sqrt(gamma) |grad F| r^2, the radius's part of grad F being 1.)
      const dA = d.w * q.r * q.r * q.root * q.norm;
      area += dA;
      radius += (d.w * q.r) / (4 * Math.PI);
      const twist = [q.x[1] * ks[2] - q.x[2] * ks[1], q.x[2] * ks[0] - q.x[0] * ks[2], q.x[0] * ks[1] - q.x[1] * ks[0]];
      for (let i = 0; i < 3; i++) spin[i] += (dA * twist[i]) / (8 * Math.PI);
    });
    if (bad) break;
    let moved = 0;
    for (let l = 0; l <= L; l++) for (let k = l * l; k < (l + 1) ** 2; k++) {
      const dc = (A / (1 + B * l * (l + 1))) * res[k];
      c[k] -= dc;
      moved += dc * dc;
    }
    // (The root mean square of the change in r over the sphere.)
    if (Math.sqrt(moved / (4 * Math.PI)) < 1e-5 * radius) {
      converged = true;
      passes++;
      break;
    }
  }
  if (!converged) return rough ?? { mass: NaN, radius: NaN, found: 0, spin: [NaN, NaN, NaN], converged: false };
  return { mass: Math.sqrt(area / (16 * Math.PI)), radius, found: 1, spin, converged: true, shape: c, residual, passes };
}

/** The look along radii, with the normal of coordinate spheres: each direction's radius (NaN where none), and the sums over those found. */
async function look(geoOf: GeometryOf, center: Readonly<V3>, rMin: number, rMax: number, h: number, nr: number, nTheta: number, nPhi: number) {
  const dirs = sphere(nTheta, nPhi);
  const points: V3[] = [];
  for (const d of dirs) for (let q = 0; q < nr; q++) {
    const r = rMin + ((rMax - rMin) * q) / (nr - 1);
    for (const o of OFF7) points.push([center[0] + r * d.dir[0] + h * o[0], center[1] + r * d.dir[1] + h * o[1], center[2] + r * d.dir[2] + h * o[2]]);
  }
  const geo = await geoOf(points);
  const gu = [0, 0, 0, 0, 0, 0];
  /** At sample p: sqrt(gamma) s^i, the sphere's area element over r^2, and K_ij s^i s^j - K. */
  const at = (p: number) => {
    const det = inverse(geo.g, 6 * p, gu);
    const x = [points[p][0] - center[0], points[p][1] - center[1], points[p][2] - center[2]];
    const r = Math.hypot(x[0], x[1], x[2]);
    const n = x.map((v) => v / r);
    const up = [0, 1, 2].map((i) => gu[SYM[3 * i]] * n[0] + gu[SYM[3 * i + 1]] * n[1] + gu[SYM[3 * i + 2]] * n[2]);
    const norm = Math.sqrt(up[0] * n[0] + up[1] * n[1] + up[2] * n[2]);
    const s = up.map((v) => v / norm);
    let kss = 0, tr = 0;
    const ks = [0, 0, 0];
    for (let i = 0; i < 3; i++) for (let j = 0; j < 3; j++) {
      kss += geo.k[6 * p + SYM[3 * i + j]] * s[i] * s[j];
      ks[i] += geo.k[6 * p + SYM[3 * i + j]] * s[j];
      tr += gu[SYM[3 * i + j]] * geo.k[6 * p + SYM[3 * i + j]];
    }
    const root = Math.sqrt(det);
    // (x cross K_ij s^j: its component along an axis is K_ij phi^i s^j for the rotation about that axis.)
    const twist = [x[1] * ks[2] - x[2] * ks[1], x[2] * ks[0] - x[0] * ks[2], x[0] * ks[1] - x[1] * ks[0]];
    return { flux: s.map((v) => root * v), root, area: root * norm, curv: kss - tr, twist };
  };
  let area = 0, weight = 0, radius = 0;
  const spin: V3 = [0, 0, 0];
  const found: number[] = [];
  dirs.forEach((d, a) => {
    const theta: number[] = [];
    const el: number[] = [];
    const tw: number[][] = [];
    for (let q = 0; q < nr; q++) {
      const p = 7 * (a * nr + q);
      const c = at(p);
      let div = 0;
      for (let i = 0; i < 3; i++) div += (at(p + 1 + 2 * i).flux[i] - at(p + 2 + 2 * i).flux[i]) / (2 * h);
      theta.push(div / c.root + c.curv);
      el.push(c.area);
      tw.push(c.twist);
    }
    found.push(NaN);
    for (let q = nr - 2; q >= 0; q--) {
      if (!(theta[q] < 0 && theta[q + 1] >= 0)) continue;
      const f = -theta[q] / (theta[q + 1] - theta[q]);
      const r = rMin + ((rMax - rMin) * (q + f)) / (nr - 1);
      const dA = d.w * r * r * (el[q] + f * (el[q + 1] - el[q]));
      area += dA;
      for (let i = 0; i < 3; i++) spin[i] += (dA * (tw[q][i] + f * (tw[q + 1][i] - tw[q][i]))) / (8 * Math.PI);
      radius += d.w * r;
      weight += d.w;
      found[a] = r;
      break;
    }
  });
  return { area, weight, radius, spin, r: found };
}

/**
 * Black holes followed across the mesh. A hole's place moves at minus the shift there; the
 * mesh is nested cubes about each (gr/z4c_mesh.ts), built again as they move.
 */
export class Holes {
  readonly at: V3[];
  remeshes = 0;
  /** The mesh is left as it is (a convergence study): the holes are still followed. */
  fixed = false;
  /** The last mesh asked for had more blocks than the metric's textures hold, and was not taken. */
  full = false;
  /** Per-block timesteps (MetricBlocks.enableBins first). */
  bins = false;
  /** Which coordinates of each hole lie on a mirror and stay there. */
  private readonly held: boolean[][];

  constructor(readonly m: MetricBlocks, at: readonly Readonly<V3>[], readonly maxLevel: number, readonly reach: number, readonly also: Wants = () => false) {
    this.at = at.map((p) => [p[0], p[1], p[2]]);
    this.held = this.at.map((p) => [0, 1, 2].map((a) => m.cfg.edges[2 * a] === 'mirror' && Math.abs(p[a] - m.cfg.origin[a]) < 1e-9));
  }

  /**
   * The mesh for holes at `at`: nested cubes about each, and whatever `also` asks for (a wave
   * zone). `turn`: the axis (0 or 1) whose low face is a half turn; each hole's image past it
   * then has its cubes too, so the mesh is the same on the two sides of that face's middle (as
   * the ghost cells past it need; `also` is to have that symmetry itself).
   */
  static mesh(root: V3, at: readonly Readonly<V3>[], maxLevel: number, reach: number, dx0: number, origin: Readonly<V3>, also: Wants = () => false, block = BLOCK, turn = -1): MetricMesh {
    let points = at;
    if (turn >= 0) {
      const b = 1 - turn;
      const mid = 2 * origin[b] + root[b] * block * dx0;
      points = [...at, ...at.map((p) => { const q: V3 = [p[0], p[1], p[2]]; q[turn] = 2 * origin[turn] - p[turn]; q[b] = mid - p[b]; return q; })];
    }
    return buildMesh(root, maxLevel, anyOf(nestedCubes(points, reach, dx0, origin, block), also));
  }

  /** The axis whose low face is a half turn, or -1. */
  private get turn(): number {
    return this.m.cfg.edges[0] === 'halfturn' ? 0 : this.m.cfg.edges[2] === 'halfturn' ? 1 : -1;
  }

  /** `steps` steps of dt, then each hole moved by what the shift was over them, and the mesh rebuilt if it changes. */
  async advance(dt: number, steps: number): Promise<void> {
    const before = await geometry(this.m, this.at);
    if (this.bins) {
      // (Per-block timesteps: whole steps of the slowest leaves.)
      const count = (dt * steps) / this.m.binsDt(dt);
      if (Math.abs(count - Math.round(count)) > 1e-6 || count < 0.5) throw new Error(`Holes: ${steps} steps of ${dt} are not whole steps of the slowest blocks (${this.m.binsDt(dt)})`);
      this.m.stepBins(dt, Math.round(count));
    } else this.m.step(dt, steps);
    const after = await geometry(this.m, this.at);
    this.at.forEach((p, q) => {
      for (let a = 0; a < 3; a++) if (!this.held[q][a]) p[a] -= 0.5 * (before.beta[3 * q + a] + after.beta[3 * q + a]) * dt * steps;
      // (A hole that leaves through a half turn: its twin comes in, and is the one followed.)
      const t = turned(this.m.extent, p);
      if (t) p.splice(0, 3, ...t);
      // A hole closer to its own twin than the finest cell is the two merged: by the symmetry it
      // is on the axis of the turn, and is put there. Left a few hundredths off it, wandering by
      // rounding, its cubes and its twin's took a block more on one side or the other each time,
      // and the mesh was built again almost every advance after the merger: the blocks at the
      // corners of the levels about it were each time formed again from coarser ones, and the
      // constraints grew there from t = 235 until the orbit in half the space (nr-orbit) was not finite at 290.
      const a = this.turn;
      if (a >= 0) {
        const b = 1 - a, e = this.m.extent;
        const axis = (e.lo[b] + e.hi[b]) / 2;
        if (2 * Math.hypot(p[a] - e.lo[a], p[b] - axis) < this.m.dxFinest) {
          p[a] = e.lo[a];
          p[b] = axis;
        }
      }
    });
    if (this.fixed) return;
    const mesh = Holes.mesh(this.m.mesh.root, this.at, this.maxLevel, this.reach, this.m.cfg.dx0, this.m.cfg.origin, this.also, this.m.block, this.turn);
    // (A mesh of more blocks than the textures hold is not taken: the holes go on in the one there is.)
    this.full = mesh.leaves.length > this.m.capacity;
    if (this.full) return;
    const old = this.m.mesh;
    this.m.remesh(mesh);
    if (this.m.mesh !== old) this.remeshes++;
  }
}

/**
 * The energy a mode of psi4 has carried through the sphere of radius r by each time:
 * dE/dt = r^2 / (16 pi) |integral of psi4 dt|^2 (trapezoids; psi4 as [real, imaginary] at times t).
 */
export function radiated(t: readonly number[], psi: readonly (readonly [number, number])[], r: number): number[] {
  const out = [0];
  let re = 0, im = 0, e = 0;
  for (let i = 1; i < t.length; i++) {
    const h = t[i] - t[i - 1];
    const before = re * re + im * im;
    re += 0.5 * h * (psi[i][0] + psi[i - 1][0]);
    im += 0.5 * h * (psi[i][1] + psi[i - 1][1]);
    e += ((0.5 * h * r * r) / (16 * Math.PI)) * (before + re * re + im * im);
    out.push(e);
  }
  return out;
}

/**
 * The damped oscillation nearest y over t0 <= t <= t1: y = e^(-decay t) (a cos(omega t) + b sin(omega t)),
 * by least squares (the amplitudes solved for each trial of omega and decay, those two searched).
 * `residual` is the root mean square misfit over that of y.
 */
export function ringdown(t: readonly number[], y: readonly number[], t0: number, t1: number, guess: [number, number] = [0.4, 0.1]): { omega: number; decay: number; residual: number } {
  const idx: number[] = [];
  t.forEach((v, i) => v >= t0 && v <= t1 && idx.push(i));
  const misfit = (omega: number, decay: number) => {
    let cc = 0, cs = 0, ss = 0, yc = 0, ys = 0, yy = 0;
    for (const i of idx) {
      const env = Math.exp(-decay * (t[i] - t0));
      const c = env * Math.cos(omega * t[i]), s = env * Math.sin(omega * t[i]);
      cc += c * c;
      cs += c * s;
      ss += s * s;
      yc += y[i] * c;
      ys += y[i] * s;
      yy += y[i] * y[i];
    }
    const det = cc * ss - cs * cs;
    const a = (yc * ss - ys * cs) / det, b = (ys * cc - yc * cs) / det;
    return Math.sqrt(Math.max(yy - a * yc - b * ys, 0) / yy);
  };
  let [omega, decay] = guess;
  let best = misfit(omega, decay);
  for (let span = 0.5; span > 1e-5; span *= 0.6) {
    for (let i = -4; i <= 4; i++) for (let j = -4; j <= 4; j++) {
      const w = omega * (1 + (span * i) / 4), d = decay * (1 + (span * j) / 4);
      const m = misfit(w, d);
      if (m < best) [best, omega, decay] = [m, w, d];
    }
  }
  return { omega, decay, residual: best };
}

/**
 * The angular momentum inside the coordinate sphere of radius r about `center`:
 * (1 / 8 pi) times the integral over it of K_ij phi^i s^j for the rotations phi about each axis.
 * Where space has that symmetry and is empty between two such spheres they agree, whatever
 * the radius: a measure that does not need the horizon found.
 */
export async function angularMomentum(m: Sampled, center: Readonly<V3>, r: number, nTheta = 12, nPhi = 24): Promise<V3> {
  const dirs = sphere(nTheta, nPhi);
  const geo = await geometry(m, dirs.map((d) => [center[0] + r * d.dir[0], center[1] + r * d.dir[1], center[2] + r * d.dir[2]] as V3));
  const gu = [0, 0, 0, 0, 0, 0];
  const J: V3 = [0, 0, 0];
  dirs.forEach((d, p) => {
    const det = inverse(geo.g, 6 * p, gu);
    const n = d.dir;
    const up = [0, 1, 2].map((i) => gu[SYM[3 * i]] * n[0] + gu[SYM[3 * i + 1]] * n[1] + gu[SYM[3 * i + 2]] * n[2]);
    const norm = Math.sqrt(up[0] * n[0] + up[1] * n[1] + up[2] * n[2]);
    const ks = [0, 0, 0];
    for (let i = 0; i < 3; i++) for (let j = 0; j < 3; j++) ks[i] += (geo.k[6 * p + SYM[3 * i + j]] * up[j]) / norm;
    const x = [r * n[0], r * n[1], r * n[2]];
    const dA = d.w * r * r * Math.sqrt(det) * norm;
    J[0] += (dA * (x[1] * ks[2] - x[2] * ks[1])) / (8 * Math.PI);
    J[1] += (dA * (x[2] * ks[0] - x[0] * ks[2])) / (8 * Math.PI);
    J[2] += (dA * (x[0] * ks[1] - x[1] * ks[0])) / (8 * Math.PI);
  });
  return J;
}
