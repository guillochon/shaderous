// The Goldberg grid of a globe (Problem.globe; plans/planet-weather.md section 3): 10 n^2 + 2 cells
// on the unit sphere, hexagons but for 12 pentagons, for n = 2^k. The cells' points come from an
// icosahedron whose edges are halved on the sphere k times; a cell is the part of the sphere
// nearer its point than any other (its Voronoi cell). Made in float64 on the CPU, once a run.
//
// Layout: the icosahedron's 20 triangles pair up into 10 diamonds, 5 that touch the north pole
// and 5 that touch the south. Diamond d holds the points (i, j) with i in 1..n and j in 0..n-1,
// cell d n^2 + (i - 1) n + j; the points it shares with its neighbors on its other two sides are
// theirs. The poles' own cells come last. Everything past that order goes by tables: a cell's
// neighbors and sides, and a side's two cells.

export interface GlobeGrid {
  n: number;
  /** Cells, 10 n^2 + 2, and sides, 30 n^2. */
  cells: number;
  edges: number;
  /** The point each cell was built about (3 a cell), and its centroid on the sphere (3 a cell). */
  point: Float64Array;
  center: Float64Array;
  /** Areas on the unit sphere. */
  area: Float64Array;
  /** Six neighbors a cell, counter-clockwise from outside; a pentagon's sixth is -1. */
  nbr: Int32Array;
  /** The side toward each neighbor, in the same order (-1 past a pentagon's five). */
  cellEdge: Int32Array;
  /** A side's two cells: its normal points from the first to the second. */
  edgeCell: Int32Array;
  /** A side's unit normal, tangent to the sphere (3), its midpoint (3) and its length. */
  normal: Float64Array;
  mid: Float64Array;
  length: Float64Array;
  /** The cells' corners (20 n^2, 3 each), and each cell's, corner k between neighbors k and k + 1. */
  corner: Float64Array;
  cellCorner: Int32Array;
  /** The nearest two neighbors' centroids are apart, as an angle. */
  minSpacing: number;
  /** How far each cell's centroid is from the nearest neighbor's. */
  spacing: Float64Array;
}

/**
 * A grid whose cells crowd around a place (domain.globe.zoom; Schmidt 1977): every point is drawn toward it as in a photograph taken
 * from over the far side and enlarged `by` times. Circles stay circles, so that cells keep their shapes and their neighbors: those at the
 * place are `by` times smaller than the even grid's, and those on the planet's far side as much larger.
 */
export interface GlobeZoom {
  /** The place, a unit vector. */
  at: readonly [number, number, number];
  by: number;
}
/** A place at a longitude and latitude in degrees, enlarged so many times; null for the even grid. */
export function zoomOn(lon: number, lat: number, by: number): GlobeZoom | null {
  if (!(by > 1)) return null;
  const [a, b] = [(lon * Math.PI) / 180, (lat * Math.PI) / 180];
  return { at: [Math.cos(b) * Math.cos(a), Math.cos(b) * Math.sin(a), Math.sin(b)], by };
}
// (src/sphere/find.wgsl globe_scaled.)
function scaled(z: GlobeZoom, F: number, q: readonly number[]): [number, number, number] {
  const C = z.at;
  const m = q[0] * C[0] + q[1] * C[1] + q[2] * C[2];
  const [a, b] = [1 - F + (1 + F) * m, 2 * Math.sqrt(F)];
  const v = [0, 1, 2].map((i) => a * C[i] + b * (q[i] - m * C[i]));
  const l = Math.hypot(v[0], v[1], v[2]);
  return [v[0] / l, v[1] / l, v[2] / l];
}
/** Where a point (a unit vector) of the even grid goes, and back. */
export const zoomed = (z: GlobeZoom | null, q: readonly number[]): readonly number[] => (z ? scaled(z, 1 / z.by ** 2, q) : q);
export const unzoomed = (z: GlobeZoom | null, q: readonly number[]): readonly number[] => (z ? scaled(z, z.by ** 2, q) : q);
/** How many times smaller the cells at a place are than the even grid's. */
export const zoomAt = (z: GlobeZoom | null, p: readonly number[]): number => (z ? (2 * z.by) / (1 + z.by ** 2 + (1 - z.by ** 2) * (p[0] * z.at[0] + p[1] * z.at[1] + p[2] * z.at[2])) : 1);
/**
 * The page's map of longitude and latitude is laid out on the even grid, so that every cell has as many texels however it is zoomed: the
 * fractions of the map under a longitude and latitude, themselves given as fractions, and back.
 */
const fromMap = (f: readonly number[]) => {
  const [a, b] = [2 * Math.PI * (f[0] - 0.5), Math.PI * (f[1] - 0.5)];
  return [Math.cos(b) * Math.cos(a), Math.cos(b) * Math.sin(a), Math.sin(b)];
};
const toMap = (q: readonly number[]): [number, number] => [Math.atan2(q[1], q[0]) / (2 * Math.PI) + 0.5, Math.asin(Math.max(-1, Math.min(1, q[2]))) / Math.PI + 0.5];
export const zoomedMap = (z: GlobeZoom | null, f: readonly number[]): [number, number] => (z ? toMap(zoomed(z, fromMap(f))) : [f[0], f[1]]);
export const unzoomedMap = (z: GlobeZoom | null, f: readonly number[]): [number, number] => (z ? toMap(unzoomed(z, fromMap(f))) : [f[0], f[1]]);

export const globeCells = (n: number): number => 10 * n * n + 2;

/** The icosahedron's corners as the diamonds use them: north, south, the upper five, the lower five. */
export function icosahedron(): { N: number[]; S: number[]; U: number[][]; L: number[][] } {
  const lat = Math.atan(0.5);
  const at = (la: number, deg: number) => {
    const lo = (deg * Math.PI) / 180;
    return [Math.cos(la) * Math.cos(lo), Math.cos(la) * Math.sin(lo), Math.sin(la)];
  };
  const five = [0, 1, 2, 3, 4];
  return { N: [0, 0, 1], S: [0, 0, -1], U: five.map((k) => at(lat, 72 * k)), L: five.map((k) => at(-lat, 72 * k + 36)) };
}

/** A diamond's corners: (0, 0), (n, 0), (0, n), (n, n). Its short diagonal joins the middle two. */
export function diamondCorners(d: number): number[][] {
  const { N, S, U, L } = icosahedron();
  const k = d % 5;
  const e = (k + 1) % 5;
  return d < 5 ? [N, U[k], U[e], L[k]] : [U[e], L[k], L[e], S];
}

/** The cell of a diamond's point (i, j), 0 <= i, j <= n. */
export function globeCell(n: number, d: number, i: number, j: number): number {
  const own = (dd: number, ii: number, jj: number) => dd * n * n + (ii - 1) * n + jj;
  const N = 10 * n * n;
  if (i >= 1 && j < n) return own(d, i, j);
  const k = d % 5;
  const e = (k + 1) % 5;
  if (d < 5) {
    if (i === 0) return j === 0 ? N : own(e, j, 0);
    return own(5 + k, i, 0);
  }
  if (i === 0) return j < n ? own(e, n, j) : own(5 + e, n, 0);
  return i < n ? own(5 + e, n, i) : N + 1;
}

/** The grid of n = 2^k, even or crowded around a place. */
export function buildGlobe(n: number, zoom: GlobeZoom | null = null): GlobeGrid {
  if (!Number.isInteger(Math.log2(n)) || n < 1) throw new Error(`a globe's n is a power of two, not ${n}`);
  const cells = globeCells(n);
  const s = n + 1;
  const point = new Float64Array(3 * cells);
  const nt = 20 * n * n;
  const tri = new Int32Array(3 * nt);
  let t = 0;
  const P = new Float64Array(3 * s * s);
  for (let d = 0; d < 10; d++) {
    const c = diamondCorners(d);
    const put = (i: number, j: number, v: number[]) => P.set(v, 3 * (i * s + j));
    put(0, 0, c[0]);
    put(n, 0, c[1]);
    put(0, n, c[2]);
    put(n, n, c[3]);
    const mid = (ia: number, ja: number, ib: number, jb: number) => {
      const a = 3 * (ia * s + ja);
      const b = 3 * (ib * s + jb);
      const x = P[a] + P[b];
      const y = P[a + 1] + P[b + 1];
      const z = P[a + 2] + P[b + 2];
      const l = Math.sqrt(x * x + y * y + z * z);
      const q = 3 * (((ia + ib) / 2) * s + (ja + jb) / 2);
      P[q] = x / l;
      P[q + 1] = y / l;
      P[q + 2] = z / l;
    };
    for (let h = n; h > 1; h /= 2) {
      for (let i = 0; i <= n; i += h)
        for (let j = 0; j <= n; j += h) {
          if (i < n) mid(i, j, i + h, j);
          if (j < n) mid(i, j, i, j + h);
          if (i < n && j < n) mid(i + h, j, i, j + h);
        }
    }
    const id = (i: number, j: number) => globeCell(n, d, i, j);
    for (let i = 1; i <= n; i++) for (let j = 0; j < n; j++) for (let a = 0; a < 3; a++) point[3 * id(i, j) + a] = P[3 * (i * s + j) + a];
    for (let i = 0; i < n; i++)
      for (let j = 0; j < n; j++) {
        tri.set([id(i, j), id(i + 1, j), id(i, j + 1), id(i + 1, j), id(i + 1, j + 1), id(i, j + 1)], t);
        t += 6;
      }
  }
  point.set([...icosahedron().N, ...icosahedron().S], 30 * n * n);
  if (zoom) for (let q = 0; q < point.length; q += 3) point.set(zoomed(zoom, [point[q], point[q + 1], point[q + 2]]), q);

  const corner = new Float64Array(3 * nt);
  // (Each cell's triangles as it sees them: after neighbor `from` comes `to`, past corner `at`.)
  const from = new Int32Array(6 * cells).fill(-1);
  const to = new Int32Array(6 * cells);
  const at = new Int32Array(6 * cells);
  const count = new Uint8Array(cells);
  // The corners: the point as far from all three of a triangle's.
  for (let q = 0; q < nt; q++) {
    const A = 3 * tri[3 * q];
    const B = 3 * tri[3 * q + 1];
    const C = 3 * tri[3 * q + 2];
    const ux = point[B] - point[A];
    const uy = point[B + 1] - point[A + 1];
    const uz = point[B + 2] - point[A + 2];
    const wx = point[C] - point[A];
    const wy = point[C + 1] - point[A + 1];
    const wz = point[C + 2] - point[A + 2];
    const x = uy * wz - uz * wy;
    const y = uz * wx - ux * wz;
    const z = ux * wy - uy * wx;
    const l = Math.sqrt(x * x + y * y + z * z);
    corner[3 * q] = x / l;
    corner[3 * q + 1] = y / l;
    corner[3 * q + 2] = z / l;
  }
  for (let q = 0; q < nt; q++) {
    const v = [tri[3 * q], tri[3 * q + 1], tri[3 * q + 2]];
    for (let a = 0; a < 3; a++) {
      const c = v[a];
      const k = 6 * c + count[c]++;
      from[k] = v[(a + 1) % 3];
      to[k] = v[(a + 2) % 3];
      at[k] = q;
    }
  }

  const nbr = new Int32Array(6 * cells).fill(-1);
  const cellCorner = new Int32Array(6 * cells).fill(-1);
  for (let c = 0; c < cells; c++) {
    let next = from[6 * c];
    for (let k = 0; k < count[c]; k++) {
      nbr[6 * c + k] = next;
      let f = -1;
      for (let q = 6 * c; q < 6 * c + count[c]; q++) if (from[q] === next) f = q;
      if (f < 0) throw new Error(`the globe's cell ${c} does not close`);
      cellCorner[6 * c + k] = at[f];
      next = to[f];
    }
  }

  const edges = 30 * n * n;
  const cellEdge = new Int32Array(6 * cells).fill(-1);
  const edgeCell = new Int32Array(2 * edges);
  const normal = new Float64Array(3 * edges);
  const midp = new Float64Array(3 * edges);
  const length = new Float64Array(edges);
  const area = new Float64Array(cells);
  const center = new Float64Array(3 * cells);
  let e = 0;
  for (let c = 0; c < cells; c++) {
    const m = count[c];
    const [px, py, pz] = [point[3 * c], point[3 * c + 1], point[3 * c + 2]];
    let A = 0;
    let [cx, cy, cz] = [0, 0, 0];
    for (let k = 0; k < m; k++) {
      const o = nbr[6 * c + k];
      const a = 3 * cellCorner[6 * c + ((k + m - 1) % m)];
      const b = 3 * cellCorner[6 * c + k];
      const [ax, ay, az, bx, by, bz] = [corner[a], corner[a + 1], corner[a + 2], corner[b], corner[b + 1], corner[b + 2]];
      // The spherical triangle of the cell's point and this side, by its solid angle; its volume
      // from differences, so that a small triangle keeps its digits.
      const [ux, uy, uz, wx, wy, wz] = [ax - px, ay - py, az - pz, bx - px, by - py, bz - pz];
      const det = px * (uy * wz - uz * wy) + py * (uz * wx - ux * wz) + pz * (ux * wy - uy * wx);
      const w = 2 * Math.atan2(det, 1 + (px * ax + py * ay + pz * az) + (px * bx + py * by + pz * bz) + (ax * bx + ay * by + az * bz));
      A += w;
      cx += (w * (px + ax + bx)) / 3;
      cy += (w * (py + ay + by)) / 3;
      cz += (w * (pz + az + bz)) / 3;
      if (o < c) continue;
      cellEdge[6 * c + k] = e;
      for (let q = 6 * o; q < 6 * o + 6; q++) if (nbr[q] === c) cellEdge[q] = e;
      edgeCell[2 * e] = c;
      edgeCell[2 * e + 1] = o;
      const nx = point[3 * o] - px;
      const ny = point[3 * o + 1] - py;
      const nz = point[3 * o + 2] - pz;
      const nl = Math.sqrt(nx * nx + ny * ny + nz * nz);
      normal.set([nx / nl, ny / nl, nz / nl], 3 * e);
      const [mx, my, mz] = [ax + bx, ay + by, az + bz];
      const ml = Math.sqrt(mx * mx + my * my + mz * mz);
      midp.set([mx / ml, my / ml, mz / ml], 3 * e);
      length[e] = 2 * Math.asin(0.5 * Math.sqrt((bx - ax) ** 2 + (by - ay) ** 2 + (bz - az) ** 2));
      e++;
    }
    area[c] = A;
    const l = Math.sqrt(cx * cx + cy * cy + cz * cz);
    center.set([cx / l, cy / l, cz / l], 3 * c);
  }
  let minSpacing = Infinity;
  const spacing = new Float64Array(cells).fill(Infinity);
  for (let q = 0; q < edges; q++) {
    const a = 3 * edgeCell[2 * q];
    const b = 3 * edgeCell[2 * q + 1];
    const d = Math.sqrt((center[a] - center[b]) ** 2 + (center[a + 1] - center[b + 1]) ** 2 + (center[a + 2] - center[b + 2]) ** 2);
    minSpacing = Math.min(minSpacing, d);
    for (const c of [a / 3, b / 3]) spacing[c] = Math.min(spacing[c], d);
  }
  return { n, cells, edges, point, center, area, nbr, cellEdge, edgeCell, normal, mid: midp, length, corner, cellCorner, minSpacing, spacing };
}

/** The cell a direction (need not be a unit vector) lies in: down the halved triangles, then the nearest of the last one's corners. */
export function globeCellAt(n: number, place: readonly number[], zoom: GlobeZoom | null = null): number {
  const q = unzoomed(zoom, place);
  const dot = (a: readonly number[], b: readonly number[]) => a[0] * b[0] + a[1] * b[1] + a[2] * b[2];
  const cross = (a: readonly number[], b: readonly number[]) => [a[1] * b[2] - a[2] * b[1], a[2] * b[0] - a[0] * b[2], a[0] * b[1] - a[1] * b[0]];
  const mid = (a: readonly number[], b: readonly number[]) => {
    const m = [a[0] + b[0], a[1] + b[1], a[2] + b[2]];
    const l = Math.sqrt(dot(m, m));
    return m.map((x) => x / l);
  };
  // The triangle of the 20 whose middle is nearest.
  let best = -Infinity;
  let [d0, half] = [0, 0];
  for (let d = 0; d < 10; d++) {
    const c = diamondCorners(d);
    for (let h = 0; h < 2; h++) {
      const [A, B, C] = h ? [c[3], c[2], c[1]] : [c[0], c[1], c[2]];
      const v = dot(q, [A[0] + B[0] + C[0], A[1] + B[1] + C[1], A[2] + B[2] + C[2]]);
      if (v > best) [best, d0, half] = [v, d, h];
    }
  }
  const c = diamondCorners(d0);
  let T = half ? [c[3], c[2], c[1]] : [c[0], c[1], c[2]];
  let I = half ? [[n, n], [0, n], [n, 0]] : [[0, 0], [n, 0], [0, n]];
  for (let h = n; h > 1; h /= 2) {
    const M = [mid(T[0], T[1]), mid(T[1], T[2]), mid(T[2], T[0])];
    const J = [0, 1, 2].map((a) => [(I[a][0] + I[(a + 1) % 3][0]) / 2, (I[a][1] + I[(a + 1) % 3][1]) / 2]);
    if (dot(cross(M[0], M[2]), q) > 0) [T, I] = [[T[0], M[0], M[2]], [I[0], J[0], J[2]]];
    else if (dot(cross(M[1], M[0]), q) > 0) [T, I] = [[M[0], T[1], M[1]], [J[0], I[1], J[1]]];
    else if (dot(cross(M[2], M[1]), q) > 0) [T, I] = [[M[2], M[1], T[2]], [J[2], J[1], I[2]]];
    else [T, I] = [[M[0], M[1], M[2]], [J[0], J[1], J[2]]];
  }
  let k = 0;
  if (zoom) T = T.map((t) => [...zoomed(zoom, t)]);
  for (let a = 1; a < 3; a++) if (dot(T[a], place) > dot(T[k], place)) k = a;
  return globeCell(n, d0, I[k][0], I[k][1]);
}
