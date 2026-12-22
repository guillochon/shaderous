// The fits a globe's cells make to their neighbors (src/sphere/grid.ts): the weights that turn the
// differences from the five or six neighbors into a gradient, and into the value at each side.
import type { GlobeGrid } from './grid';

export type GlobeFit = 'linear' | 'quadratic';

export interface GlobeWeights {
  /** Gradient of a quantity in cell c: the sum over k of grad[18 c + 3 k + a] (q_k - q_c), a tangent 3-vector, per radian. */
  grad: Float64Array;
  /** Its value on side e, less its mean over the cell: the sum over k of face[36 c + 6 e + k] (q_k - q_c). */
  face: Float64Array;
}

/** Solve the small symmetric system A x = B for several right-hand sides, in place (Gauss-Jordan with pivoting). */
function solve(A: number[][], B: number[][]): number[][] {
  const n = A.length;
  for (let i = 0; i < n; i++) {
    let p = i;
    for (let r = i + 1; r < n; r++) if (Math.abs(A[r][i]) > Math.abs(A[p][i])) p = r;
    [A[i], A[p]] = [A[p], A[i]];
    [B[i], B[p]] = [B[p], B[i]];
    const d = A[i][i];
    for (let r = 0; r < n; r++) {
      if (r === i) continue;
      const f = A[r][i] / d;
      if (f === 0) continue;
      for (let c = i; c < n; c++) A[r][c] -= f * A[i][c];
      for (let c = 0; c < B[r].length; c++) B[r][c] -= f * B[i][c];
    }
  }
  return B.map((row, i) => row.map((v) => v / A[i][i]));
}

/** Each cell's second moments about its centroid, over its area: xx, xy, xz, yy, yz, zz. */
function moments(g: GlobeGrid): Float64Array {
  const out = new Float64Array(6 * g.cells);
  for (let c = 0; c < g.cells; c++) {
    const m = g.nbr[6 * c + 5] < 0 ? 5 : 6;
    const [cx, cy, cz] = [g.center[3 * c], g.center[3 * c + 1], g.center[3 * c + 2]];
    const px = g.point[3 * c] - cx;
    const py = g.point[3 * c + 1] - cy;
    const pz = g.point[3 * c + 2] - cz;
    let W = 0;
    for (let k = 0; k < m; k++) {
      const a = 3 * g.cellCorner[6 * c + ((k + m - 1) % m)];
      const b = 3 * g.cellCorner[6 * c + k];
      const ax = g.corner[a] - cx, ay = g.corner[a + 1] - cy, az = g.corner[a + 2] - cz;
      const bx = g.corner[b] - cx, by = g.corner[b + 1] - cy, bz = g.corner[b + 2] - cz;
      const ux = ax - px, uy = ay - py, uz = az - pz, wx = bx - px, wy = by - py, wz = bz - pz;
      const w = Math.sqrt((uy * wz - uz * wy) ** 2 + (uz * wx - ux * wz) ** 2 + (ux * wy - uy * wx) ** 2);
      // (A triangle's: the sum over its corners of v v, and of their sum with itself, over 12.)
      const sx = px + ax + bx, sy = py + ay + by, sz = pz + az + bz;
      out[6 * c] += w * (px * px + ax * ax + bx * bx + sx * sx);
      out[6 * c + 1] += w * (px * py + ax * ay + bx * by + sx * sy);
      out[6 * c + 2] += w * (px * pz + ax * az + bx * bz + sx * sz);
      out[6 * c + 3] += w * (py * py + ay * ay + by * by + sy * sy);
      out[6 * c + 4] += w * (py * pz + ay * az + by * bz + sy * sz);
      out[6 * c + 5] += w * (pz * pz + az * az + bz * bz + sz * sz);
      W += 12 * w;
    }
    for (let q = 6 * c; q < 6 * c + 6; q++) out[q] /= W;
  }
  return out;
}

/**
 * The weights of a linear fit (a slope: second order) or a quadratic one (the five coefficients of
 * a slope and a curvature, which five neighbors fix and six overdetermine by one: third order in
 * space). Coordinates are the distance and direction along the sphere from the cell's centroid. The
 * values are the cells' means, so the quadratic takes each cell's own second moments into account (next
 * to a pentagon the cells are uneven, and taking them as alike cost an order there), and gives the
 * mean along a side.
 */
export function globeWeights(g: GlobeGrid, fit: GlobeFit): GlobeWeights {
  const grad = new Float64Array(18 * g.cells);
  const face = new Float64Array(36 * g.cells);
  const quad = fit === 'quadratic';
  const M3 = quad ? moments(g) : null;
  for (let c = 0; c < g.cells; c++) {
    const m = g.nbr[6 * c + 5] < 0 ? 5 : 6;
    const r = [g.center[3 * c], g.center[3 * c + 1], g.center[3 * c + 2]];
    // Two axes of the tangent plane.
    const ax = Math.abs(r[0]) < 0.6 ? [1, 0, 0] : [0, 1, 0];
    const d0 = ax[0] * r[0] + ax[1] * r[1] + ax[2] * r[2];
    let e1 = ax.map((v, a) => v - d0 * r[a]);
    const l1 = Math.hypot(...e1);
    e1 = e1.map((v) => v / l1);
    const e2 = [r[1] * e1[2] - r[2] * e1[1], r[2] * e1[0] - r[0] * e1[2], r[0] * e1[1] - r[1] * e1[0]];
    const h = Math.sqrt(g.area[c]);
    const local = (p: Float64Array, q: number): [number, number] => {
      const x = p[q] * e1[0] + p[q + 1] * e1[1] + p[q + 2] * e1[2];
      const y = p[q] * e2[0] + p[q + 1] * e2[1] + p[q + 2] * e2[2];
      const s = Math.hypot(x, y);
      const k = s > 0 ? Math.asin(Math.min(1, s)) / s / h : 0;
      return [x * k, y * k];
    };
    const U = quad ? 5 : 2;
    const basis = (x: number, y: number) => (quad ? [x, y, 0.5 * x * x, x * y, 0.5 * y * y] : [x, y]);
    const rows: number[][] = [];
    // A cell's moments in the plane's axes: xx, xy, yy.
    const plane = (b: number): [number, number, number] => {
      const q = 6 * b;
      const dot = (u: number[], v: number[]) => (u[0] * (M3![q] * v[0] + M3![q + 1] * v[1] + M3![q + 2] * v[2]) + u[1] * (M3![q + 1] * v[0] + M3![q + 3] * v[1] + M3![q + 4] * v[2]) + u[2] * (M3![q + 2] * v[0] + M3![q + 4] * v[1] + M3![q + 5] * v[2])) / (h * h);
      return [dot(e1, e1), dot(e1, e2), dot(e2, e2)];
    };
    const own = quad ? plane(c) : [0, 0, 0];
    for (let k = 0; k < m; k++) {
      const w = basis(...local(g.center, 3 * g.nbr[6 * c + k]));
      if (quad) {
        const o = plane(g.nbr[6 * c + k]);
        w[2] += 0.5 * (o[0] - own[0]);
        w[3] += o[1] - own[1];
        w[4] += 0.5 * (o[2] - own[2]);
      }
      rows.push(w);
    }
    const A = [...Array(U).keys()].map((i) => [...Array(U).keys()].map((j) => rows.reduce((s, w) => s + w[i] * w[j], 0)));
    const B = [...Array(U).keys()].map((i) => rows.map((w) => w[i]));
    const X = solve(A, B); // X[unknown][neighbor]
    for (let k = 0; k < m; k++) for (let a = 0; a < 3; a++) grad[18 * c + 3 * k + a] = (X[0][k] * e1[a] + X[1][k] * e2[a]) / h;
    for (let e = 0; e < m; e++) {
      const q = g.cellEdge[6 * c + e];
      const [x, y] = local(g.mid, 3 * q);
      const b = basis(x, y);
      if (quad) {
        // The curvature's mean along the side (a twelfth of its length squared), less that over the cell.
        const [nx, ny] = [g.normal[3 * q] * e1[0] + g.normal[3 * q + 1] * e1[1] + g.normal[3 * q + 2] * e1[2], g.normal[3 * q] * e2[0] + g.normal[3 * q + 1] * e2[1] + g.normal[3 * q + 2] * e2[2]];
        const s = (g.length[q] / h) ** 2 / 12;
        b[2] += 0.5 * (s * ny * ny - own[0]);
        b[3] += -s * nx * ny - own[1];
        b[4] += 0.5 * (s * nx * nx - own[2]);
      }
      for (let k = 0; k < m; k++) face[36 * c + 6 * e + k] = b.reduce((s, v, i) => s + v * X[i][k], 0);
    }
  }
  return { grad, face };
}
