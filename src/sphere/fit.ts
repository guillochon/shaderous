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

/**
 * Solve the small symmetric system A x = B (n unknowns, `sides` right-hand sides, both by rows, n and 6
 * to a row) in place, by Gauss-Jordan with pivoting: B becomes x.
 */
function solve(n: number, sides: number, A: Float64Array, B: Float64Array): void {
  for (let i = 0; i < n; i++) {
    let p = i;
    for (let r = i + 1; r < n; r++) if (Math.abs(A[r * n + i]) > Math.abs(A[p * n + i])) p = r;
    if (p !== i) {
      for (let c = 0; c < n; c++) {
        const t = A[i * n + c];
        A[i * n + c] = A[p * n + c];
        A[p * n + c] = t;
      }
      for (let c = 0; c < sides; c++) {
        const t = B[i * 6 + c];
        B[i * 6 + c] = B[p * 6 + c];
        B[p * 6 + c] = t;
      }
    }
    const d = A[i * n + i];
    for (let r = 0; r < n; r++) {
      if (r === i) continue;
      const f = A[r * n + i] / d;
      if (f === 0) continue;
      for (let c = i; c < n; c++) A[r * n + c] -= f * A[i * n + c];
      for (let c = 0; c < sides; c++) B[r * 6 + c] -= f * B[i * 6 + c];
    }
  }
  for (let i = 0; i < n; i++) for (let c = 0; c < sides; c++) B[i * 6 + c] /= A[i * n + i];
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
  const U = quad ? 5 : 2;
  // (Nothing is allocated for a cell: a grid has up to millions, and small arrays took most of the time.)
  const rows = new Float64Array(6 * 5); // the basis at each neighbor
  const A = new Float64Array(U * U);
  const X = new Float64Array(U * 6); // X[6 unknown + neighbor]
  const w = new Float64Array(5);
  const own = new Float64Array(3);
  const o = new Float64Array(3);
  // The tangent plane's axes at the cell in hand, and its size.
  let [ax, ay, az, bx, by, bz, h] = [0, 0, 0, 0, 0, 0, 1];
  /** The basis at a point of the sphere, in the cell's plane, into w. */
  const basis = (p: Float64Array, q: number) => {
    let x = p[q] * ax + p[q + 1] * ay + p[q + 2] * az;
    let y = p[q] * bx + p[q + 1] * by + p[q + 2] * bz;
    const s = Math.sqrt(x * x + y * y);
    const k = s > 0 ? Math.asin(Math.min(1, s)) / s / h : 0;
    x *= k;
    y *= k;
    w[0] = x;
    w[1] = y;
    if (quad) {
      w[2] = 0.5 * x * x;
      w[3] = x * y;
      w[4] = 0.5 * y * y;
    }
  };
  /** A cell's moments in the plane's axes: xx, xy, yy. */
  const plane = (M: Float64Array, b: number, out: Float64Array) => {
    const q = 6 * b;
    const [ux, uy, uz] = [M[q] * ax + M[q + 1] * ay + M[q + 2] * az, M[q + 1] * ax + M[q + 3] * ay + M[q + 4] * az, M[q + 2] * ax + M[q + 4] * ay + M[q + 5] * az];
    const [vx, vy, vz] = [M[q] * bx + M[q + 1] * by + M[q + 2] * bz, M[q + 1] * bx + M[q + 3] * by + M[q + 4] * bz, M[q + 2] * bx + M[q + 4] * by + M[q + 5] * bz];
    out[0] = (ax * ux + ay * uy + az * uz) / (h * h);
    out[1] = (ax * vx + ay * vy + az * vz) / (h * h);
    out[2] = (bx * vx + by * vy + bz * vz) / (h * h);
  };
  for (let c = 0; c < g.cells; c++) {
    const m = g.nbr[6 * c + 5] < 0 ? 5 : 6;
    const rx = g.center[3 * c], ry = g.center[3 * c + 1], rz = g.center[3 * c + 2];
    // Two axes of the tangent plane: x or y less its part along the radius, and the one across both.
    const alongX = Math.abs(rx) < 0.6;
    const d0 = alongX ? rx : ry;
    ax = (alongX ? 1 : 0) - d0 * rx;
    ay = (alongX ? 0 : 1) - d0 * ry;
    az = -d0 * rz;
    const l1 = Math.sqrt(ax * ax + ay * ay + az * az);
    ax /= l1;
    ay /= l1;
    az /= l1;
    bx = ry * az - rz * ay;
    by = rz * ax - rx * az;
    bz = rx * ay - ry * ax;
    h = Math.sqrt(g.area[c]);
    if (M3) plane(M3, c, own);
    for (let k = 0; k < m; k++) {
      basis(g.center, 3 * g.nbr[6 * c + k]);
      if (M3) {
        plane(M3, g.nbr[6 * c + k], o);
        w[2] += 0.5 * (o[0] - own[0]);
        w[3] += o[1] - own[1];
        w[4] += 0.5 * (o[2] - own[2]);
      }
      for (let i = 0; i < U; i++) rows[5 * k + i] = w[i];
    }
    for (let i = 0; i < U; i++) {
      for (let j = 0; j < U; j++) {
        let s = 0;
        for (let k = 0; k < m; k++) s += rows[5 * k + i] * rows[5 * k + j];
        A[i * U + j] = s;
      }
      for (let k = 0; k < m; k++) X[6 * i + k] = rows[5 * k + i];
    }
    solve(U, m, A, X);
    for (let k = 0; k < m; k++) {
      grad[18 * c + 3 * k] = (X[k] * ax + X[6 + k] * bx) / h;
      grad[18 * c + 3 * k + 1] = (X[k] * ay + X[6 + k] * by) / h;
      grad[18 * c + 3 * k + 2] = (X[k] * az + X[6 + k] * bz) / h;
    }
    for (let e = 0; e < m; e++) {
      const q = g.cellEdge[6 * c + e];
      basis(g.mid, 3 * q);
      if (quad) {
        // The curvature's mean along the side (a twelfth of its length squared), less that over the cell.
        const nx = g.normal[3 * q] * ax + g.normal[3 * q + 1] * ay + g.normal[3 * q + 2] * az;
        const ny = g.normal[3 * q] * bx + g.normal[3 * q + 1] * by + g.normal[3 * q + 2] * bz;
        const s = (g.length[q] / h) ** 2 / 12;
        w[2] += 0.5 * (s * ny * ny - own[0]);
        w[3] += -s * nx * ny - own[1];
        w[4] += 0.5 * (s * nx * nx - own[2]);
      }
      for (let k = 0; k < m; k++) {
        let s = 0;
        for (let i = 0; i < U; i++) s += w[i] * X[6 * i + k];
        face[36 * c + 6 * e + k] = s;
      }
    }
  }
  return { grad, face };
}
