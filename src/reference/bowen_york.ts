// Black holes with momentum and spin as initial data (plans/evolving-metric.md stage 6), in
// float64: punctures with the Bowen-York extrinsic curvature (Brandt & Bruegmann 1997). Space
// is conformally flat, gamma_ij = psi^4 delta_ij, the slice has K = 0, and
//   K_ij = psi^-2 A_ij,
//   A_ij = sum over holes of 3 / (2 r^2) (P_i n_j + P_j n_i - (delta_ij - n_i n_j) P.n)
//                          + 3 / r^3 (eps_kil S_l n_k n_j + eps_kjl S_l n_k n_i),
// which satisfies the momentum constraint for any momenta P and spins S. The Hamiltonian
// constraint is then one equation for the conformal factor,
//   psi = 1 + sum of m / (2 r) + u,    Laplacian(u) = -(1 / 8) A_ij A_ij psi^-7,
// whose right side is finite at the punctures and whose solution u is regular there and falls
// as 1 / r far away.
//
// The equation is solved on a box of points that are evenly spaced about the holes and spaced
// ever wider beyond, to an edge hundreds of M away where u is its own 1 / r. On such a lattice
// (the same points along each axis whatever the other two coordinates) the second-order
// Laplacian is a sum of three one-dimensional operators, each of which is diagonalized once;
// a solve is then six changes of basis and a division, exact to rounding, with no iteration
// and no multigrid. The nonlinearity is weak and is iterated: each pass solves with the last
// pass's right side.
import { AL, AXX, CHI, type Data } from './z4c';

type V3 = readonly [number, number, number];

export interface Puncture {
  /** The mass parameter (the "bare" mass): the hole's mass is larger, see PunctureData.masses. */
  m: number;
  at: V3;
  /** Linear momentum. */
  p?: V3;
  /** Spin angular momentum. */
  s?: V3;
}

export interface PunctureOptions {
  /** The spacing about the holes (default 1 / 16). */
  h?: number;
  /** How far beyond the holes the even spacing reaches along each axis (default 1.5). */
  pad?: number;
  /** The ratio of one spacing to the last beyond that (default 1.15). */
  stretch?: number;
  /** The edge, from the origin (default 500). */
  edge?: number;
  /** Passes at most (default 30) and the change in u at which they stop (default 1e-10). */
  passes?: number;
  tol?: number;
}

export interface PunctureData {
  /** The fields of the slice, for the evolving metric (lapse psi^-2, no shift). */
  data: Data;
  /** The regular part of the conformal factor, anywhere inside the edge. */
  u(x: number, y: number, z: number): number;
  /** The conformal factor. */
  psi(x: number, y: number, z: number): number;
  /** The total (ADM) mass: the sum of the mass parameters and twice u's 1 / r coefficient. */
  adm: number;
  /** Each hole's mass as the other end of its puncture sees it, m (1 + u + sum of m_b / 2 d_b). */
  masses: number[];
  passes: number;
  /** The last pass's largest change in u. */
  change: number;
  /** Points along each axis. */
  n: [number, number, number];
}

const SYM = [0, 1, 2, 1, 3, 4, 2, 4, 5];

/** A_ij (xx, xy, xz, yy, yz, zz) at a point, written into `out`. */
export function bowenYorkA(holes: readonly Puncture[], x: number, y: number, z: number, out: Float64Array | number[]): void {
  for (let q = 0; q < 6; q++) out[q] = 0;
  for (const h of holes) {
    const d = [x - h.at[0], y - h.at[1], z - h.at[2]];
    const r = Math.max(Math.hypot(d[0], d[1], d[2]), 1e-9);
    const n = [d[0] / r, d[1] / r, d[2] / r];
    if (h.p) {
      const P = h.p;
      const pn = P[0] * n[0] + P[1] * n[1] + P[2] * n[2];
      const c = 3 / (2 * r * r);
      for (let i = 0; i < 3; i++) for (let j = i; j < 3; j++) out[SYM[i * 3 + j]] += c * (P[i] * n[j] + P[j] * n[i] - ((i === j ? 1 : 0) - n[i] * n[j]) * pn);
    }
    if (h.s) {
      const S = h.s;
      // eps_kil S_l n_k = (S x n)_i.
      const c = [S[1] * n[2] - S[2] * n[1], S[2] * n[0] - S[0] * n[2], S[0] * n[1] - S[1] * n[0]];
      const f = 3 / (r * r * r);
      for (let i = 0; i < 3; i++) for (let j = i; j < 3; j++) out[SYM[i * 3 + j]] += f * (c[i] * n[j] + c[j] * n[i]);
    }
  }
}

/** The points along one axis: evenly spaced by h from lo - pad to hi + pad, placed so that the coordinate c falls half way between two, then wider by `stretch` each to past the edge. */
export function latticeAxis(lo: number, hi: number, c: number, h: number, pad: number, stretch: number, edge: number): Float64Array {
  const below = Math.ceil((c - (lo - pad)) / h - 0.5);
  const above = Math.ceil((hi + pad - c) / h - 0.5);
  const xs: number[] = [];
  for (let i = -below; i <= above + 1; i++) xs.push(c + (i - 0.5) * h);
  let step = h;
  while (xs[xs.length - 1] < edge) {
    step *= stretch;
    xs.push(xs[xs.length - 1] + step);
  }
  step = h;
  while (xs[0] > -edge) {
    step *= stretch;
    xs.unshift(xs[0] - step);
  }
  return Float64Array.from(xs);
}

/**
 * The eigenvalues and vectors of a symmetric tridiagonal matrix (diagonal d, off-diagonal e
 * with e[i] between rows i and i + 1): the implicit QL method. Returns the vectors as the
 * columns of a row-major n x n matrix.
 */
export function tridiagonalEigen(d: Float64Array, e: Float64Array): { values: Float64Array; vectors: Float64Array } {
  const n = d.length;
  const w = Float64Array.from(d);
  const f = new Float64Array(n);
  for (let i = 0; i < n - 1; i++) f[i] = e[i];
  const z = new Float64Array(n * n);
  for (let i = 0; i < n; i++) z[i * n + i] = 1;
  for (let l = 0; l < n; l++) {
    let iter = 0;
    for (;;) {
      let m = l;
      for (; m < n - 1; m++) {
        const dd = Math.abs(w[m]) + Math.abs(w[m + 1]);
        if (Math.abs(f[m]) <= 2.3e-16 * dd) break;
      }
      if (m === l) break;
      if (++iter > 200) throw new Error('tridiagonalEigen: no convergence');
      let g = (w[l + 1] - w[l]) / (2 * f[l]);
      let r = Math.hypot(g, 1);
      g = w[m] - w[l] + f[l] / (g + (g >= 0 ? r : -r));
      let s = 1, c = 1, p = 0;
      let i = m - 1;
      for (; i >= l; i--) {
        let ff = s * f[i];
        const b = c * f[i];
        r = Math.hypot(ff, g);
        f[i + 1] = r;
        if (r === 0) {
          w[i + 1] -= p;
          f[m] = 0;
          break;
        }
        s = ff / r;
        c = g / r;
        g = w[i + 1] - p;
        r = (w[i] - g) * s + 2 * c * b;
        p = s * r;
        w[i + 1] = g + p;
        g = c * r - b;
        for (let k = 0; k < n; k++) {
          ff = z[k * n + i + 1];
          z[k * n + i + 1] = s * z[k * n + i] + c * ff;
          z[k * n + i] = c * z[k * n + i] - s * ff;
        }
      }
      if (r === 0 && i >= l) continue;
      w[l] -= p;
      f[l] = g;
      f[m] = 0;
    }
  }
  return { values: w, vectors: z };
}

/** One axis of the solve: the second difference on its inner points, made symmetric by the points' weights and diagonalized. */
export interface Axis {
  x: Float64Array;
  n: number;
  /** Weights of the inner points (half the distance between their neighbors) and their square roots. */
  w: Float64Array;
  rw: Float64Array;
  values: Float64Array;
  /** Vectors, columns, row-major. */
  q: Float64Array;
  /** What an edge value adds to the first and last inner points' second difference. */
  lo: number;
  hi: number;
}

export function prepareAxis(x: Float64Array): Axis {
  const n = x.length - 2;
  const w = new Float64Array(n);
  const rw = new Float64Array(n);
  const d = new Float64Array(n);
  const e = new Float64Array(n);
  for (let i = 0; i < n; i++) {
    const hm = x[i + 1] - x[i];
    const hp = x[i + 2] - x[i + 1];
    w[i] = 0.5 * (hm + hp);
    rw[i] = Math.sqrt(w[i]);
    d[i] = -(1 / hm + 1 / hp) / w[i];
  }
  for (let i = 0; i < n - 1; i++) e[i] = 1 / (x[i + 2] - x[i + 1]) / (rw[i] * rw[i + 1]);
  const { values, vectors } = tridiagonalEigen(d, e);
  return { x, n, w, rw, values, q: vectors, lo: 1 / (x[1] - x[0]) / w[0], hi: 1 / (x[n + 1] - x[n]) / w[n - 1] };
}

/** Along one axis of a box of values (stride `st`, `n` long, `lines` of them given by the two other strides): each line times Q, or times its transpose. */
export function changeBasis(v: Float64Array, a: Axis, st: number, n1: number, s1: number, n2: number, s2: number, transpose: boolean): void {
  const n = a.n;
  const q = a.q;
  const line = new Float64Array(n);
  const out = new Float64Array(n);
  for (let j = 0; j < n1; j++) {
    for (let k = 0; k < n2; k++) {
      const base = j * s1 + k * s2;
      for (let i = 0; i < n; i++) line[i] = v[base + i * st];
      if (transpose) {
        // out_m = sum_i q[i][m] line_i
        out.fill(0);
        for (let i = 0; i < n; i++) {
          const li = line[i];
          const row = i * n;
          for (let m = 0; m < n; m++) out[m] += q[row + m] * li;
        }
      } else {
        for (let i = 0; i < n; i++) {
          const row = i * n;
          let s = 0;
          for (let m = 0; m < n; m++) s += q[row + m] * line[m];
          out[i] = s;
        }
      }
      for (let i = 0; i < n; i++) v[base + i * st] = out[i];
    }
  }
}

/** The weights of the polynomial through the six points about x on an axis (fewer are not needed: the edge is far from where anything is read), and the first of them. */
export function latticeWeights(xs: Float64Array, x: number, out: Float64Array): number {
  let lo = 0, hi = xs.length - 1;
  while (hi - lo > 1) {
    const mid = (lo + hi) >> 1;
    if (xs[mid] <= x) lo = mid;
    else hi = mid;
  }
  const i0 = Math.min(Math.max(lo - 2, 0), xs.length - 6);
  for (let a = 0; a < 6; a++) {
    let wgt = 1;
    for (let b = 0; b < 6; b++) if (b !== a) wgt *= (x - xs[i0 + b]) / (xs[i0 + a] - xs[i0 + b]);
    out[a] = wgt;
  }
  return i0;
}

/**
 * The solve's result as plain numbers, which cross from a worker (gr/puncture_solve.ts) where
 * PunctureData's functions do not: u at the lattice's inner points and those points.
 */
export interface PunctureSolution {
  holes: Puncture[];
  /** The inner points along each axis. */
  x: Float64Array;
  y: Float64Array;
  z: Float64Array;
  /** u at (i, j, k): index (i * ny + j) * nz + k. */
  u: Float64Array;
  /** u's 1 / r coefficient. */
  q: number;
  passes: number;
  change: number;
}

/** Punctures with momentum and spin: the conformal factor solved for, and the slice's fields. */
export function bowenYork(holes: readonly Puncture[], o: PunctureOptions = {}): PunctureData {
  return punctureData(solvePunctures(holes, o));
}

/** The solve alone: a minute for two holes at the default spacing. */
export function solvePunctures(holes: readonly Puncture[], o: PunctureOptions = {}): PunctureSolution {
  const h = o.h ?? 1 / 16;
  const pad = o.pad ?? 1.5;
  const stretch = o.stretch ?? 1.15;
  const edge = o.edge ?? 500;
  const ax: Axis[] = [];
  for (let a = 0; a < 3; a++) {
    const cs = holes.map((p) => p.at[a]);
    ax.push(prepareAxis(latticeAxis(Math.min(...cs), Math.max(...cs), cs[0], h, pad, stretch, edge)));
  }
  const [X, Y, Z] = ax;
  const nx = X.n, ny = Y.n, nz = Z.n;
  const N = nx * ny * nz;
  const sx = ny * nz, sy = nz, sz = 1;
  // psi without u, and A_ij A_ij / 8, at the inner points.
  const psi0 = new Float64Array(N);
  const a2 = new Float64Array(N);
  const A = new Float64Array(6);
  for (let i = 0; i < nx; i++) {
    for (let j = 0; j < ny; j++) {
      for (let k = 0; k < nz; k++) {
        const x = X.x[i + 1], y = Y.x[j + 1], z = Z.x[k + 1];
        let p = 1;
        for (const q of holes) p += q.m / (2 * Math.max(Math.hypot(x - q.at[0], y - q.at[1], z - q.at[2]), 1e-9));
        bowenYorkA(holes, x, y, z, A);
        const c = i * sx + j * sy + k;
        psi0[c] = p;
        a2[c] = (A[0] * A[0] + A[3] * A[3] + A[5] * A[5] + 2 * (A[1] * A[1] + A[2] * A[2] + A[4] * A[4])) / 8;
      }
    }
  }
  const u = new Float64Array(N);
  const f = new Float64Array(N);
  let Q = 0;
  let passes = 0;
  let delta = Infinity;
  const tol = o.tol ?? 1e-10;
  // The center the edge's 1 / r is taken about: the holes' own, by mass.
  const mt = holes.reduce((s, p) => s + p.m, 0);
  const cen = [0, 1, 2].map((a) => holes.reduce((s, p) => s + p.m * p.at[a], 0) / mt);
  const edgeValue = (x: number, y: number, z: number) => Q / Math.hypot(x - cen[0], y - cen[1], z - cen[2]);
  while (passes < (o.passes ?? 30) && delta > tol) {
    // The right side, -A^2 psi^-7 / 8, and its sum over the box: u's 1 / r coefficient.
    let sum = 0;
    for (let i = 0; i < nx; i++) {
      for (let j = 0; j < ny; j++) {
        const wxy = X.w[i] * Y.w[j];
        const row = i * sx + j * sy;
        for (let k = 0; k < nz; k++) {
          const c = row + k;
          const s = a2[c] * (psi0[c] + u[c]) ** -7;
          f[c] = -s;
          sum += s * wxy * Z.w[k];
        }
      }
    }
    Q = sum / (4 * Math.PI);
    // The edge's values, moved to the right side.
    for (let j = 0; j < ny; j++) {
      for (let k = 0; k < nz; k++) {
        f[j * sy + k] -= X.lo * edgeValue(X.x[0], Y.x[j + 1], Z.x[k + 1]);
        f[(nx - 1) * sx + j * sy + k] -= X.hi * edgeValue(X.x[nx + 1], Y.x[j + 1], Z.x[k + 1]);
      }
    }
    for (let i = 0; i < nx; i++) {
      for (let k = 0; k < nz; k++) {
        f[i * sx + k] -= Y.lo * edgeValue(X.x[i + 1], Y.x[0], Z.x[k + 1]);
        f[i * sx + (ny - 1) * sy + k] -= Y.hi * edgeValue(X.x[i + 1], Y.x[ny + 1], Z.x[k + 1]);
      }
    }
    for (let i = 0; i < nx; i++) {
      for (let j = 0; j < ny; j++) {
        f[i * sx + j * sy] -= Z.lo * edgeValue(X.x[i + 1], Y.x[j + 1], Z.x[0]);
        f[i * sx + j * sy + nz - 1] -= Z.hi * edgeValue(X.x[i + 1], Y.x[j + 1], Z.x[nz + 1]);
      }
    }
    // To the symmetric form, into the three bases, divided, and back.
    for (let i = 0; i < nx; i++) {
      for (let j = 0; j < ny; j++) {
        const s = X.rw[i] * Y.rw[j];
        const row = i * sx + j * sy;
        for (let k = 0; k < nz; k++) f[row + k] *= s * Z.rw[k];
      }
    }
    changeBasis(f, X, sx, ny, sy, nz, sz, true);
    changeBasis(f, Y, sy, nx, sx, nz, sz, true);
    changeBasis(f, Z, sz, nx, sx, ny, sy, true);
    for (let i = 0; i < nx; i++) {
      for (let j = 0; j < ny; j++) {
        const l = X.values[i] + Y.values[j];
        const row = i * sx + j * sy;
        for (let k = 0; k < nz; k++) f[row + k] /= l + Z.values[k];
      }
    }
    changeBasis(f, X, sx, ny, sy, nz, sz, false);
    changeBasis(f, Y, sy, nx, sx, nz, sz, false);
    changeBasis(f, Z, sz, nx, sx, ny, sy, false);
    delta = 0;
    for (let i = 0; i < nx; i++) {
      for (let j = 0; j < ny; j++) {
        const s = X.rw[i] * Y.rw[j];
        const row = i * sx + j * sy;
        for (let k = 0; k < nz; k++) {
          const v = f[row + k] / (s * Z.rw[k]);
          delta = Math.max(delta, Math.abs(v - u[row + k]));
          f[row + k] = v;
        }
      }
    }
    u.set(f);
    passes++;
  }
  // (The axes' points include the edge's: inner point i is x[i + 1]. Reads stay on inner points.)
  return { holes: holes.map((p) => ({ ...p })), x: X.x.slice(1, nx + 1), y: Y.x.slice(1, ny + 1), z: Z.x.slice(1, nz + 1), u, q: Q, passes, change: delta };
}

/** The slice's fields from a solve: u between the lattice's points by the quintic through six along each axis. */
export function punctureData(sol: PunctureSolution): PunctureData {
  const { holes, x: xi, y: yi, z: zi, u } = sol;
  const nx = xi.length, ny = yi.length, nz = zi.length;
  const sx = ny * nz, sy = nz;
  const mt = holes.reduce((s, p) => s + p.m, 0);
  const wx = new Float64Array(6), wy = new Float64Array(6), wz = new Float64Array(6);
  const uAt = (x: number, y: number, z: number): number => {
    const i0 = latticeWeights(xi, x, wx), j0 = latticeWeights(yi, y, wy), k0 = latticeWeights(zi, z, wz);
    let s = 0;
    for (let a = 0; a < 6; a++) {
      for (let b = 0; b < 6; b++) {
        const row = (i0 + a) * sx + (j0 + b) * sy + k0;
        let t = 0;
        for (let c = 0; c < 6; c++) t += wz[c] * u[row + c];
        s += wx[a] * wy[b] * t;
      }
    }
    return s;
  };
  const psiAt = (x: number, y: number, z: number): number => {
    let p = 1 + uAt(x, y, z);
    for (const q of holes) p += q.m / (2 * Math.max(Math.hypot(x - q.at[0], y - q.at[1], z - q.at[2]), 1e-9));
    return p;
  };
  const B = new Float64Array(6);
  const data: Data = (x, y, z, out) => {
    const p = psiAt(x, y, z);
    bowenYorkA(holes, x, y, z, B);
    out[CHI] = p ** -4 - 1;
    out[AL] = p ** -2 - 1;
    // A~_ij = chi K_ij = psi^-6 A_ij (it has no trace).
    const c = p ** -6;
    for (let q = 0; q < 6; q++) out[AXX + q] = c * B[q];
  };
  const masses = holes.map((p, a) => {
    let s = 1 + uAt(p.at[0], p.at[1], p.at[2]);
    holes.forEach((q, b) => b !== a && (s += q.m / (2 * Math.hypot(p.at[0] - q.at[0], p.at[1] - q.at[1], p.at[2] - q.at[2]))));
    return p.m * s;
  });
  return { data, u: uAt, psi: psiAt, adm: mt + 2 * sol.q, masses, passes: sol.passes, change: sol.change, n: [nx, ny, nz] };
}
