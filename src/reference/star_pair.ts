// Several relativistic stars as initial data that satisfy the constraints, in float64: the
// conformal thin-sandwich equations with a conformally flat metric and a slice of K = 0
// (Wilson and Mathews; York 1999; Baumgarte and Shapiro's book, section 3.3). With
//   gamma_ij = psi^4 delta_ij,  Phi = lapse psi,  K_ij = psi^-2 A_ij,
//   A_ij = psi^6 / (2 lapse) (d_i beta_j + d_j beta_i - 2/3 delta_ij d_k beta^k),
// the Hamiltonian constraint, the condition that K stays zero, and the momentum constraint are
//   Laplacian(psi) = -2 pi psi^5 E - psi^-7 A_ij A_ij / 8,
//   Laplacian(Phi) = Phi (2 pi psi^4 (E + 2 S) + 7 psi^-8 A_ij A_ij / 8),
//   Laplacian(beta^i) + d_i d_j beta^j / 3 = 16 pi lapse psi^4 S^i + 2 A_ij d_j (lapse psi^-6),
// all in flat space. The gas of star a moves as a whole at its velocity V_a: the slice's
// observers see it at v^i = (V_a^i + beta^i) / lapse, and E = rho h W^2 - p,
// S^i = rho h W^2 v^i, S = rho h W^2 v^2 + 3 p.
//
// Each star keeps its own equilibrium. A star alone at rest is psi_0(r), lapse_0(r)
// (reference/tov.ts). In the field of another, which across the star is nearly a constant
// added to psi, the same star is
//   psi = c psi_0(c^2 r),  Phi = a c lapse_0 psi_0 (c^2 r),  rho = rho_0(c^2 r):
// the star in coordinates c^2 times smaller, exactly a solution again (the equations above
// keep their form), with the same rest mass. So the density is laid down with each star's
// own c, found with the solution (c psi_0(0) is psi at the star's center), and what is solved
// for on the lattice is only what the stars' own fields leave over,
//   psi = 1 + sum of c_a (psi_a - 1) + u,   Phi = 1 + sum of a_a c_a (lapse_a psi_a - 1) + w,
// whose sources are small and smooth where the stars' own are large and end in a corner at
// the surface. u, w and the shift are on the lattice of reference/bowen_york.ts (evenly
// spaced over the stars, wider beyond, each Laplacian solved directly), passes repeated until
// they stop changing. The shift is from Bowen's potentials: with Laplacian(B^i) = J^i and
// Laplacian(chi) = -x_j J^j, beta^i = 7/8 B^i - (d_i chi + x^k d_i B_k) / 8.
//
// Not kept: the flattening of a moving star along its motion and whatever else is of the
// order of v^2 in the metric (conformal flatness leaves it out).
import { changeBasis, latticeAxis, latticeWeights, prepareAxis, type Axis } from './bowen_york';
import { tov, type TovStar } from './tov';
import { AL, AXX, BX, CHI, type Data } from './z4c';

type V3 = readonly [number, number, number];

/** A star: the polytrope's central density and constants, the pressure it starts with as a fraction of the balanced one, its velocity and where its center is. */
export interface StarSpec {
  rhoC: number;
  K: number;
  gamma: number;
  pressure?: number;
  v: V3;
  at: V3;
}

export interface StarsOptions {
  /** The spacing over the stars (default 0.5). */
  h?: number;
  /** The ratio of one spacing to the last beyond them (default 1.3), and the edge (default 400). */
  stretch?: number;
  edge?: number;
  /** Passes at most (default 16) and the change in psi and Phi at which they stop (default 1e-7). */
  passes?: number;
  tol?: number;
}

/** The solve's result as plain numbers (they cross from a worker). */
export interface StarsSolution {
  stars: StarSpec[];
  /** The lattice's inner points along each axis. */
  x: Float64Array;
  y: Float64Array;
  z: Float64Array;
  /** At (i, j, k), index (i * ny + j) * nz + k: u, w, the shift (three), A_ij (xx, xy, xz, yy, yz, zz). */
  fields: Float64Array[];
  /** Each star's c and a. */
  c: number[];
  a: number[];
  /** The total (ADM) mass, and each star's rest mass as the lattice sums it. */
  adm: number;
  restMass: number[];
  passes: number;
  change: number;
}

const made = new Map<string, TovStar>();
const starOf = (s: StarSpec): TovStar => {
  const key = `${s.rhoC}/${s.K}/${s.gamma}`;
  let star = made.get(key);
  if (!star) {
    if (made.size > 8) made.clear();
    made.set(key, (star = tov(s.rhoC, s.K, s.gamma)));
  }
  return star;
};

/** Laplacian(u) = f on the lattice, in place; u is q / r at the edge, q = -(the integral of f) / 4 pi about `cen`. */
function poisson(f: Float64Array, X: Axis, Y: Axis, Z: Axis, cen: V3): number {
  const nx = X.n, ny = Y.n, nz = Z.n;
  const sx = ny * nz, sy = nz, sz = 1;
  let sum = 0;
  for (let i = 0; i < nx; i++) {
    for (let j = 0; j < ny; j++) {
      const wxy = X.w[i] * Y.w[j];
      const row = i * sx + j * sy;
      for (let k = 0; k < nz; k++) sum += f[row + k] * wxy * Z.w[k];
    }
  }
  const Q = -sum / (4 * Math.PI);
  const edge = (x: number, y: number, z: number) => Q / Math.hypot(x - cen[0], y - cen[1], z - cen[2]);
  for (let j = 0; j < ny; j++) {
    for (let k = 0; k < nz; k++) {
      f[j * sy + k] -= X.lo * edge(X.x[0], Y.x[j + 1], Z.x[k + 1]);
      f[(nx - 1) * sx + j * sy + k] -= X.hi * edge(X.x[nx + 1], Y.x[j + 1], Z.x[k + 1]);
    }
  }
  for (let i = 0; i < nx; i++) {
    for (let k = 0; k < nz; k++) {
      f[i * sx + k] -= Y.lo * edge(X.x[i + 1], Y.x[0], Z.x[k + 1]);
      f[i * sx + (ny - 1) * sy + k] -= Y.hi * edge(X.x[i + 1], Y.x[ny + 1], Z.x[k + 1]);
    }
  }
  for (let i = 0; i < nx; i++) {
    for (let j = 0; j < ny; j++) {
      f[i * sx + j * sy] -= Z.lo * edge(X.x[i + 1], Y.x[j + 1], Z.x[0]);
      f[i * sx + j * sy + nz - 1] -= Z.hi * edge(X.x[i + 1], Y.x[j + 1], Z.x[nz + 1]);
    }
  }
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
  for (let i = 0; i < nx; i++) {
    for (let j = 0; j < ny; j++) {
      const s = X.rw[i] * Y.rw[j];
      const row = i * sx + j * sy;
      for (let k = 0; k < nz; k++) f[row + k] /= s * Z.rw[k];
    }
  }
  return Q;
}

/** The derivative of f along an axis of the lattice (stride st, the three-point difference of uneven points; one-sided at the ends). */
function derivative(f: Float64Array, out: Float64Array, a: Axis, st: number, N: number): void {
  const n = a.n;
  const x = a.x;
  for (let base = 0; base < N; base++) {
    // (The lines along this axis start where the index along it is zero.)
    if (Math.floor(base / st) % n !== 0) continue;
    for (let i = 0; i < n; i++) {
      const c = base + i * st;
      if (i === 0) out[c] = (f[c + st] - f[c]) / (x[2] - x[1]);
      else if (i === n - 1) out[c] = (f[c] - f[c - st]) / (x[n] - x[n - 1]);
      else {
        const hm = x[i + 1] - x[i], hp = x[i + 2] - x[i + 1];
        out[c] = (-hp / (hm * (hm + hp))) * f[c - st] + ((hp - hm) / (hm * hp)) * f[c] + (hm / (hp * (hm + hp))) * f[c + st];
      }
    }
  }
}

const SYM = [0, 1, 2, 1, 3, 4, 2, 4, 5];

/**
 * The weights of the cubic through the four points about x on an axis, and the first of them.
 * (Four, where the black holes' data take six: what is on this lattice is small and smooth,
 * and a run reads it some millions of times on the page's thread.)
 */
function weights4(xs: Float64Array, x: number, out: Float64Array): number {
  let lo = 0, hi = xs.length - 1;
  while (hi - lo > 1) {
    const mid = (lo + hi) >> 1;
    if (xs[mid] <= x) lo = mid;
    else hi = mid;
  }
  const i0 = Math.min(Math.max(lo - 1, 0), xs.length - 4);
  for (let a = 0; a < 4; a++) {
    let wgt = 1;
    for (let b = 0; b < 4; b++) if (b !== a) wgt *= (x - xs[i0 + b]) / (xs[i0 + a] - xs[i0 + b]);
    out[a] = wgt;
  }
  return i0;
}

/** What one star adds at a point, given its c and a: to psi and Phi, to their Laplacians, and its gas. */
function starAt(star: TovStar, s: StarSpec, c: number, a: number, x: number, y: number, z: number) {
  const q = star.at(c * c * Math.hypot(x - s.at[0], y - s.at[1], z - s.at[2]));
  const p4 = q.psi ** 4;
  const eos = q.rho + q.p / (s.gamma - 1);
  const ap = q.alpha * q.psi;
  return {
    psi: c * (q.psi - 1), phi: a * c * (ap - 1),
    lapPsi: -2 * Math.PI * c ** 5 * q.psi * p4 * eos,
    lapPhi: a * c ** 5 * ap * 2 * Math.PI * p4 * (eos + 6 * q.p),
    rho: q.rho, p: q.p * (s.pressure ?? 1),
  };
}

/** The solve: ten seconds for two stars at the default spacing. */
export function solveStars(stars: readonly StarSpec[], o: StarsOptions = {}): StarsSolution {
  const h = o.h ?? 0.5;
  const stretch = o.stretch ?? 1.3;
  const edgeAt = o.edge ?? 400;
  const tovs = stars.map(starOf);
  const pad = Math.max(...tovs.map((t) => t.radiusIso)) + 4 * h;
  const ax: Axis[] = [];
  for (let d = 0; d < 3; d++) {
    const cs = stars.map((s) => s.at[d]);
    ax.push(prepareAxis(latticeAxis(Math.min(...cs), Math.max(...cs), cs[0], h, pad, stretch, edgeAt)));
  }
  const [X, Y, Z] = ax;
  const nx = X.n, ny = Y.n, nz = Z.n;
  const N = nx * ny * nz;
  const sx = ny * nz, sy = nz;
  const mt = tovs.reduce((s, t) => s + t.mass, 0);
  const cen = [0, 1, 2].map((d) => stars.reduce((s, p, k) => s + tovs[k].mass * p.at[d], 0) / mt) as unknown as V3;
  const u = new Float64Array(N), w = new Float64Array(N);
  const beta = [new Float64Array(N), new Float64Array(N), new Float64Array(N)];
  const A = [0, 1, 2, 3, 4, 5].map(() => new Float64Array(N));
  const psi = new Float64Array(N), phi = new Float64Array(N);
  const fu = new Float64Array(N), fw = new Float64Array(N);
  const J = [new Float64Array(N), new Float64Array(N), new Float64Array(N)];
  const S16 = [new Float64Array(N), new Float64Array(N), new Float64Array(N)];
  const t1 = new Float64Array(N), t2 = new Float64Array(N);
  const c = stars.map(() => 1), a = stars.map(() => 1);
  const restMass = stars.map(() => 0);
  const wx = new Float64Array(6), wy = new Float64Array(6), wz = new Float64Array(6);
  const sample = (f: Float64Array, x: number, y: number, z: number): number => {
    const i0 = latticeWeights(X.x.subarray(1, nx + 1), x, wx), j0 = latticeWeights(Y.x.subarray(1, ny + 1), y, wy), k0 = latticeWeights(Z.x.subarray(1, nz + 1), z, wz);
    let s = 0;
    for (let p = 0; p < 6; p++) for (let q = 0; q < 6; q++) for (let r = 0; r < 6; r++) s += wx[p] * wy[q] * wz[r] * f[(i0 + p) * sx + (j0 + q) * sy + k0 + r];
    return s;
  };
  // Each star's c and a from the fields at its center: c psi_0(0) is psi there, a c (lapse psi)_0(0) is Phi.
  const centers = () => {
    for (let round = 0; round < 8; round++) {
      stars.forEach((s, k) => {
        let cs = 1 + sample(u, s.at[0], s.at[1], s.at[2]);
        let as = 1 + sample(w, s.at[0], s.at[1], s.at[2]);
        stars.forEach((sb, b) => {
          if (b === k) return;
          const q = starAt(tovs[b], sb, c[b], a[b], s.at[0], s.at[1], s.at[2]);
          cs += q.psi;
          as += q.phi;
        });
        c[k] = cs;
        a[k] = as / cs;
      });
    }
  };
  centers();
  let passes = 0;
  let delta = Infinity;
  let Qpsi = 0;
  const tol = o.tol ?? 1e-7;
  while (passes < (o.passes ?? 16) && delta > tol) {
    // The fields, the gas on them, and the right sides less the stars' own.
    restMass.fill(0);
    for (let i = 0; i < nx; i++) {
      for (let j = 0; j < ny; j++) {
        const wxy = X.w[i] * Y.w[j];
        for (let k = 0; k < nz; k++) {
          const n = i * sx + j * sy + k;
          const x = X.x[i + 1], y = Y.x[j + 1], z = Z.x[k + 1];
          let ps = 1 + u[n], ph = 1 + w[n], lp = 0, lf = 0;
          const parts = stars.map((s, b) => {
            const q = starAt(tovs[b], s, c[b], a[b], x, y, z);
            ps += q.psi;
            ph += q.phi;
            lp += q.lapPsi;
            lf += q.lapPhi;
            return q;
          });
          psi[n] = ps;
          phi[n] = ph;
          const al = ph / ps;
          const p4 = ps ** 4;
          let E = 0, St = 0, Sx = 0, Sy = 0, Sz = 0;
          for (let b = 0; b < stars.length; b++) {
            const q = parts[b];
            if (!(q.rho > 0)) continue;
            const s = stars[b];
            const vx = (s.v[0] + beta[0][n]) / al, vy = (s.v[1] + beta[1][n]) / al, vz = (s.v[2] + beta[2][n]) / al;
            const v2 = Math.min(p4 * (vx * vx + vy * vy + vz * vz), 0.98);
            const W2 = 1 / (1 - v2);
            const hw = (q.rho + (s.gamma / (s.gamma - 1)) * q.p) * W2;
            E += hw - q.p;
            St += hw * v2 + 3 * q.p;
            Sx += hw * vx;
            Sy += hw * vy;
            Sz += hw * vz;
            restMass[b] += ps ** 6 * q.rho * Math.sqrt(W2) * wxy * Z.w[k];
          }
          let aa = 0;
          for (let q = 0; q < 9; q++) aa += A[SYM[q]][n] ** 2;
          fu[n] = -2 * Math.PI * ps * p4 * E - (aa / 8) * ps ** -7 - lp;
          fw[n] = ph * (2 * Math.PI * p4 * (E + 2 * St) + (7 / 8) * aa * ps ** -8) - lf;
          const m = 16 * Math.PI * al * p4;
          S16[0][n] = m * Sx;
          S16[1][n] = m * Sy;
          S16[2][n] = m * Sz;
          t1[n] = al * ps ** -6;
        }
      }
    }
    Qpsi = poisson(fu, X, Y, Z, cen);
    poisson(fw, X, Y, Z, cen);
    delta = 0;
    for (let n = 0; n < N; n++) {
      delta = Math.max(delta, Math.abs(fu[n] - u[n]), Math.abs(fw[n] - w[n]));
      u[n] = fu[n];
      w[n] = fw[n];
    }
    centers();
    // The shift: J^i = 16 pi lapse psi^4 S^i + 2 A_ij d_j (lapse psi^-6), by Bowen's potentials.
    if (stars.some((s) => s.v[0] !== 0 || s.v[1] !== 0 || s.v[2] !== 0)) {
      const axes = [X, Y, Z];
      const strides = [sx, sy, 1];
      for (let i = 0; i < 3; i++) J[i].set(S16[i]);
      for (let j = 0; j < 3; j++) {
        derivative(t1, t2, axes[j], strides[j], N);
        for (let i = 0; i < 3; i++) {
          const Aij = A[SYM[i * 3 + j]];
          for (let n = 0; n < N; n++) J[i][n] += 2 * Aij[n] * t2[n];
        }
      }
      // chi's source, -x_j J^j, before the J are solved in place into B.
      const chi = new Float64Array(N);
      for (let i = 0; i < nx; i++) for (let j = 0; j < ny; j++) for (let k = 0; k < nz; k++) {
        const n = i * sx + j * sy + k;
        chi[n] = -(X.x[i + 1] * J[0][n] + Y.x[j + 1] * J[1][n] + Z.x[k + 1] * J[2][n]);
      }
      for (let i = 0; i < 3; i++) poisson(J[i], X, Y, Z, cen);
      poisson(chi, X, Y, Z, cen);
      // beta^i = 7/8 B^i - (d_i chi + x^k d_i B_k) / 8.
      for (let i = 0; i < 3; i++) {
        derivative(chi, t2, axes[i], strides[i], N);
        const bi = beta[i];
        for (let n = 0; n < N; n++) bi[n] = (7 / 8) * J[i][n] - t2[n] / 8;
        for (let d = 0; d < 3; d++) {
          derivative(J[d], t2, axes[i], strides[i], N);
          for (let ii = 0; ii < nx; ii++) for (let jj = 0; jj < ny; jj++) for (let kk = 0; kk < nz; kk++) {
            const n = ii * sx + jj * sy + kk;
            bi[n] -= ((d === 0 ? X.x[ii + 1] : d === 1 ? Y.x[jj + 1] : Z.x[kk + 1]) * t2[n]) / 8;
          }
        }
      }
      // A_ij = psi^6 / (2 lapse) (d_i beta_j + d_j beta_i - 2/3 delta_ij div beta), with the fields just solved.
      for (const q of A) q.fill(0);
      const div = new Float64Array(N);
      for (let i = 0; i < 3; i++) {
        for (let j = 0; j < 3; j++) {
          derivative(beta[j], t2, axes[i], strides[i], N);
          const Aij = A[SYM[i * 3 + j]];
          // (Each off-diagonal entry is met twice, as ij and as ji: half each time.)
          for (let n = 0; n < N; n++) Aij[n] += i === j ? 2 * t2[n] : t2[n];
          if (i === j) for (let n = 0; n < N; n++) div[n] += t2[n];
        }
      }
      for (let i = 0; i < nx; i++) for (let j = 0; j < ny; j++) for (let k = 0; k < nz; k++) {
        const n = i * sx + j * sy + k;
        const x = X.x[i + 1], y = Y.x[j + 1], z = Z.x[k + 1];
        let ps = 1 + u[n], ph = 1 + w[n];
        stars.forEach((s, b) => {
          const q = starAt(tovs[b], s, c[b], a[b], x, y, z);
          ps += q.psi;
          ph += q.phi;
        });
        const f = ps ** 7 / (2 * ph);
        for (const q of [0, 3, 5]) A[q][n] = f * (A[q][n] - (2 / 3) * div[n]);
        for (const q of [1, 2, 4]) A[q][n] *= f;
      }
    }
    passes++;
  }
  return {
    stars: stars.map((s) => ({ ...s })), x: X.x.slice(1, nx + 1), y: Y.x.slice(1, ny + 1), z: Z.x.slice(1, nz + 1),
    fields: [u, w, ...beta, ...A], c, a, adm: 2 * Qpsi + stars.reduce((s, _, k) => s + tovs[k].mass / c[k], 0), restMass: [...restMass], passes, change: delta,
  };
}

/** What a run takes from a solve: the metric's fields, the metric the gas starts on, and each star's gas. */
export function starsData(sol: StarsSolution) {
  const { stars, x: xi, y: yi, z: zi, fields, c, a } = sol;
  const tovs = stars.map(starOf);
  const ny = yi.length, nz = zi.length;
  const sx = ny * nz, sy = nz;
  const wx = new Float64Array(4), wy = new Float64Array(4), wz = new Float64Array(4);
  const NQ = fields.length;
  // (The last point's fields are kept: the gas and the metric ask for the same points, one star after another.)
  const last = { x: NaN, y: NaN, z: NaN, f: new Float64Array(NQ), psi: 1, alpha: 1 };
  const at = (x: number, y: number, z: number) => {
    if (x === last.x && y === last.y && z === last.z) return last;
    const i0 = weights4(xi, x, wx), j0 = weights4(yi, y, wy), k0 = weights4(zi, z, wz);
    const f = last.f.fill(0);
    for (let p = 0; p < 4; p++) {
      for (let q = 0; q < 4; q++) {
        const wpq = wx[p] * wy[q];
        const row = (i0 + p) * sx + (j0 + q) * sy + k0;
        for (let r = 0; r < 4; r++) {
          const wt = wpq * wz[r];
          for (let m = 0; m < NQ; m++) f[m] += wt * fields[m][row + r];
        }
      }
    }
    let ps = 1 + f[0], ph = 1 + f[1];
    stars.forEach((s, b) => {
      const q = starAt(tovs[b], s, c[b], a[b], x, y, z);
      ps += q.psi;
      ph += q.phi;
    });
    last.x = x; last.y = y; last.z = z;
    last.psi = ps;
    last.alpha = ph / ps;
    return last;
  };
  const data: Data = (x, y, z, out) => {
    const q = at(x, y, z);
    out[CHI] = q.psi ** -4 - 1;
    out[AL] = q.alpha - 1;
    for (let i = 0; i < 3; i++) out[BX + i] = q.f[2 + i];
    // A~_ij = chi K_ij = psi^-6 A_ij (it has no trace).
    const s = q.psi ** -6;
    for (let m = 0; m < 6; m++) out[AXX + m] = s * q.f[5 + m];
  };
  return {
    data,
    psi: (x: number, y: number, z: number) => at(x, y, z).psi,
    field: (x: number, y: number, z: number) => {
      const q = at(x, y, z);
      const g = q.psi ** 4 - 1;
      return { alpha1: q.alpha - 1, beta: [q.f[2], q.f[3], q.f[4]] as [number, number, number], gamma: [g, 0, 0, g, 0, g] as [number, number, number, number, number, number] };
    },
    /** Star k's density and pressure (the balanced one times its starting fraction), and the velocity the slice's observers see its gas at. */
    gas: (k: number, x: number, y: number, z: number) => {
      const q = at(x, y, z);
      const s = stars[k];
      const g = starAt(tovs[k], s, c[k], a[k], x, y, z);
      return { rho: g.rho, p: g.p, v: [(s.v[0] + q.f[2]) / q.alpha, (s.v[1] + q.f[3]) / q.alpha, (s.v[2] + q.f[4]) / q.alpha] as [number, number, number] };
    },
  };
}
