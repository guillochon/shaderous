// The shallow-water equations on a globe, on the CPU: the reference for the GPU's solver
// (src/sphere/sphere_run.ts; plans/planet-weather.md sections 2 to 4). Depth and momentum (a
// Cartesian 3-vector tangent to the sphere) are means over the cells of the Goldberg grid. A step
// fits each quantity to the cell's neighbors, carries it to the sides and half a step on, solves a
// Riemann problem on each side, and turns the momentum by the Coriolis force, implicitly.
import type { GlobeGrid } from '../sphere/grid';
import { globeWeights, type GlobeFit, type GlobeWeights } from '../sphere/fit';
import { balancedDepth, deepPush, eddies, heatingGoal, leastDepth, longestStep, NO_FORCING, type GlobeForcing } from '../sphere/forcing';

export interface ShallowOptions {
  /** Gravity times the depth's unit, the sphere's radius, and its spin about z. */
  g: number;
  radius: number;
  omega: number;
  cfl?: number;
  fit?: GlobeFit;
  /** Keep the values at the sides within the neighbors' range (Barth & Jespersen's limiter), but for an overshoot of 1% of the depth or the wave speed. */
  limit?: boolean;
  /** Less dissipation of slow flow: the jump in the normal velocity scaled by the Froude number (Thornber's correction). */
  lowMach?: boolean;
  /** Single precision state, as the GPU's. */
  f32?: boolean;
  /** What drives the layer. */
  forcing?: GlobeForcing;
  /** The height of the ground, in units of depth: the layer's surface is then the depth over it. */
  ground?: (x: number, y: number, z: number) => number;
}

/** The least share of the jump in the normal velocity that the flux keeps: with none at rest, ripples as small as the cells grew over uneven ground, e-folding in 4 days. */
const LEAST_DAMPING = 0.01;

/** The ground's means over the cells, by the rule of the depths' (so that a level surface over it is level). */
export function bedMeans(g: GlobeGrid, ground: (x: number, y: number, z: number) => number): Float64Array {
  const m = globeMeans(g, (x, y, z) => ({ h: ground(x, y, z), v: [0, 0, 0] }));
  return Float64Array.from({ length: g.cells }, (_, c) => m[4 * c]);
}

export type ShallowState = (x: number, y: number, z: number) => { h: number; v: readonly [number, number, number] };

/**
 * The means over the cells of a state given by point: depth and momentum, by a rule exact for quadratics on
 * each cell's triangles, which takes the middles of their sides. Each point is worked out once: two of a
 * cell's triangles share the side between them, and two cells the one between those.
 */
export function globeMeans(g: GlobeGrid, f: ShallowState): Float64Array {
  const out = new Float64Array(4 * g.cells);
  const { point: P, corner: C, center: O } = g;
  // Depth and momentum at the middle of p + q, into s at i.
  const at = (x: number, y: number, z: number, s: Float64Array, i: number) => {
    const l = Math.sqrt(x * x + y * y + z * z);
    const { h, v } = f(x / l, y / l, z / l);
    s[i] = h;
    s[i + 1] = h * v[0];
    s[i + 2] = h * v[1];
    s[i + 3] = h * v[2];
  };
  const spoke = new Float64Array(24); // from the cell's point to its corners
  const side = new Float64Array(4 * g.edges);
  const v = new Float64Array(4);
  for (let c = 0; c < g.cells; c++) {
    const m = g.nbr[6 * c + 5] < 0 ? 5 : 6;
    const px = P[3 * c], py = P[3 * c + 1], pz = P[3 * c + 2];
    for (let k = 0; k < m; k++) {
      const b = 3 * g.cellCorner[6 * c + k];
      at(px + C[b], py + C[b + 1], pz + C[b + 2], spoke, 4 * k);
    }
    v.fill(0);
    let W = 0;
    for (let k = 0; k < m; k++) {
      const j = (k + m - 1) % m;
      const a = 3 * g.cellCorner[6 * c + j];
      const b = 3 * g.cellCorner[6 * c + k];
      const e = g.cellEdge[6 * c + k];
      if (g.nbr[6 * c + k] > c) at(C[a] + C[b], C[a + 1] + C[b + 1], C[a + 2] + C[b + 2], side, 4 * e);
      const ax = C[a] - px, ay = C[a + 1] - py, az = C[a + 2] - pz;
      const bx = C[b] - px, by = C[b + 1] - py, bz = C[b + 2] - pz;
      const w = Math.sqrt((ay * bz - az * by) ** 2 + (az * bx - ax * bz) ** 2 + (ax * by - ay * bx) ** 2);
      for (let q = 0; q < 4; q++) v[q] += w * (spoke[4 * j + q] + spoke[4 * k + q] + side[4 * e + q]);
      W += 3 * w;
    }
    const d = v[1] * O[3 * c] + v[2] * O[3 * c + 1] + v[3] * O[3 * c + 2];
    out[4 * c] = v[0] / W;
    for (let q = 0; q < 3; q++) out[4 * c + 1 + q] = (v[1 + q] - d * O[3 * c + q]) / W;
  }
  return out;
}

export class RefShallow {
  readonly u: Float64Array | Float32Array;
  t = 0;
  steps = 0;
  dt = 0;
  private w: GlobeWeights;
  /** Depth and velocity at each cell's sides, half a step on. */
  private side: Float64Array;
  private flux: Float64Array;
  /** Depth the pressures are taken from, so that they keep their digits. */
  readonly h0: number;
  /** The ground under each cell. */
  readonly bed: Float64Array;

  constructor(readonly grid: GlobeGrid, init: ShallowState, readonly o: ShallowOptions) {
    const m = globeMeans(grid, init);
    this.u = o.f32 ? new Float32Array(m) : m;
    this.bed = o.ground ? bedMeans(grid, o.ground) : new Float64Array(grid.cells);
    if (o.f32) this.bed = Float64Array.from(Float32Array.from(this.bed));
    this.w = globeWeights(grid, o.fit ?? 'quadratic');
    this.side = new Float64Array(24 * grid.cells);
    this.flux = new Float64Array(4 * grid.edges);
    let s = 0;
    for (let c = 0; c < grid.cells; c++) s += m[4 * c] * grid.area[c];
    this.h0 = s / (4 * Math.PI);
  }

  /** The longest step the grid allows: `cfl` of the smallest spacing at the fastest signal. */
  maxDt(): number {
    const { u, grid, o } = this;
    let s = 0;
    for (let c = 0; c < grid.cells; c++) {
      const h = u[4 * c];
      s = Math.max(s, Math.hypot(u[4 * c + 1], u[4 * c + 2], u[4 * c + 3]) / h + Math.sqrt(o.g * h));
    }
    return Math.min(((o.cfl ?? 0.4) * grid.minSpacing * o.radius) / s, longestStep(o.forcing ?? NO_FORCING, o.omega));
  }

  step(dt = this.maxDt()) {
    this.predict(dt);
    this.fluxes();
    this.update(dt);
    this.t += dt;
    this.dt = dt;
    this.steps++;
  }

  runTo(t: number) {
    while (this.t < t - 1e-12 * Math.abs(t)) this.step(Math.min(this.maxDt(), t - this.t));
  }

  /** Each cell's limited slopes: those of the surface and of the velocity, along x, y and z. */
  private slope = new Float64Array(0);

  private predict(dt: number) {
    const { u, grid: G, o, side, bed } = this;
    const { grad, face } = this.w;
    const F = o.forcing ?? NO_FORCING;
    if (!this.slope.length) this.slope = new Float64Array(12 * G.cells);
    const a1 = 1 / o.radius;
    const q = new Float64Array(4);
    const d = new Float64Array(24);
    const s = new Float64Array(12);
    for (let c = 0; c < G.cells; c++) {
      const h = u[4 * c];
      q[0] = h;
      for (let i = 1; i < 4; i++) q[i] = u[4 * c + i] / h;
      const m = G.nbr[6 * c + 5] < 0 ? 5 : 6;
      s.fill(0);
      for (let k = 0; k < m; k++) {
        const b = 4 * G.nbr[6 * c + k];
        const hb = u[b];
        // (The surface's: over uneven ground it is what is smooth.)
        d[4 * k] = hb - h + (bed[b / 4] - bed[c]);
        for (let i = 1; i < 4; i++) d[4 * k + i] = u[b + i] / hb - q[i];
        for (let i = 0; i < 4; i++) for (let a = 0; a < 3; a++) s[3 * i + a] += grad[18 * c + 3 * k + a] * d[4 * k + i];
      }
      for (let i = 0; i < 12; i++) s[i] *= a1;
      const [rx, ry, rz] = [G.center[3 * c], G.center[3 * c + 1], G.center[3 * c + 2]];
      const [vx, vy, vz] = [q[1], q[2], q[3]];
      const f = 2 * o.omega * rz;
      const along = (i: number) => vx * s[3 * i] + vy * s[3 * i + 1] + vz * s[3 * i + 2];
      const div = s[3] + s[7] + s[11];
      const half = -0.5 * dt;
      // (The depth's own slope: the surface's less the ground's.)
      let up = 0;
      if (o.ground) for (let k = 0; k < m; k++) for (let a = 0; a < 3; a++) up += q[1 + a] * grad[18 * c + 3 * k + a] * a1 * (bed[G.nbr[6 * c + k]] - bed[c]);
      const dh = half * (along(0) - up + h * div);
      let ax = half * (along(1) + o.g * s[0] + f * (ry * vz - rz * vy));
      let ay = half * (along(2) + o.g * s[1] + f * (rz * vx - rx * vz));
      let az = half * (along(3) + o.g * s[2] + f * (rx * vy - ry * vx));
      const out = ax * rx + ay * ry + az * rz;
      ax -= out * rx;
      ay -= out * ry;
      az -= out * rz;
      // The heating, the drag and the deep wind's push (update() below).
      const add = F.heat === 'none' ? 0 : F.heatRate * (heatingGoal(balancedDepth(F, o.omega, this.t, rx, ry, rz) - bed[c], h) - h);
      const slow = F.dragRate + Math.max(add, 0) / h;
      const D = deepPush(F, o.omega, o.g / o.radius, rx, ry, rz);
      const half4 = [dh + 0.5 * dt * add, ax + 0.5 * dt * (D[0] - slow * vx), ay + 0.5 * dt * (D[1] - slow * vy), az + 0.5 * dt * (D[2] - slow * vz)];
      // (Where a neighbor is more than twice as deep, or less than half, as winds faster than the waves can
      // leave them, the fit says little: from there to a ratio of four it gives way to the cell's own mean.)
      let ratio = 1;
      for (let k = 0; k < m; k++) {
        const hb = u[4 * G.nbr[6 * c + k]];
        ratio = Math.max(ratio, hb / h, h / hb);
      }
      const r1 = Math.min(1, Math.max(0, 0.5 * (ratio - 2)));
      const keep = o.limit ? 1 - r1 * r1 * (3 - 2 * r1) : 1;
      for (let i = 0; i < 4; i++) {
        const slack = 0.01 * (i ? Math.sqrt(o.g * h) : h);
        let [lo, hi] = [0, 0];
        for (let k = 0; k < m; k++) {
          lo = Math.min(lo, d[4 * k + i]);
          hi = Math.max(hi, d[4 * k + i]);
        }
        lo -= slack;
        hi += slack;
        let phi = 1;
        const w = [0, 0, 0, 0, 0, 0];
        for (let e = 0; e < m; e++) {
          for (let k = 0; k < m; k++) w[e] += face[36 * c + 6 * e + k] * d[4 * k + i];
          if (o.limit) {
            if (w[e] > hi) phi = Math.min(phi, hi / w[e]);
            else if (w[e] < lo) phi = Math.min(phi, lo / w[e]);
          }
        }
        phi *= keep;
        for (let a = 0; a < 3; a++) this.slope[12 * c + 3 * i + a] = phi * s[3 * i + a];
        for (let e = 0; e < m; e++) side[24 * c + 4 * e + i] = q[i] + phi * w[e] + keep * half4[i];
      }
      // (A depth stays above a tenth of the cell's own.)
      // (And it is the surface less the ground at the side, halfway between the two cells': one value for both.)
      for (let e = 0; e < m; e++) side[24 * c + 4 * e] = Math.max(side[24 * c + 4 * e] - 0.5 * (bed[G.nbr[6 * c + e]] - bed[c]), 0.1 * h);
    }
  }

  private fluxes() {
    const { grid: G, o, side, flux, h0 } = this;
    for (let c = 0; c < G.cells; c++) {
      for (let k = 0; k < 6; k++) {
        const e = G.cellEdge[6 * c + k];
        if (e < 0 || G.edgeCell[2 * e] !== c) continue;
        const b = G.edgeCell[2 * e + 1];
        let kb = 0;
        while (G.cellEdge[6 * b + kb] !== e) kb++;
        const L = 24 * c + 4 * k;
        const R = 24 * b + 4 * kb;
        const [nx, ny, nz] = [G.normal[3 * e], G.normal[3 * e + 1], G.normal[3 * e + 2]];
        const [mx, my, mz] = [G.mid[3 * e], G.mid[3 * e + 1], G.mid[3 * e + 2]];
        const hl = side[L];
        const hr = side[R];
        let ul = side[L + 1] * nx + side[L + 2] * ny + side[L + 3] * nz;
        let ur = side[R + 1] * nx + side[R + 2] * ny + side[R + 3] * nz;
        const ol = side[L + 1] * mx + side[L + 2] * my + side[L + 3] * mz;
        const or = side[R + 1] * mx + side[R + 2] * my + side[R + 3] * mz;
        // The parts along the side.
        const tl = [0, 1, 2].map((a) => side[L + 1 + a] - ul * [nx, ny, nz][a] - ol * [mx, my, mz][a]);
        const tr = [0, 1, 2].map((a) => side[R + 1 + a] - ur * [nx, ny, nz][a] - or * [mx, my, mz][a]);
        const cl = Math.sqrt(o.g * hl);
        const cr = Math.sqrt(o.g * hr);
        if (o.lowMach !== false) {
          const z = Math.min(1, Math.max(LEAST_DAMPING, Math.sqrt(ul * ul + tl[0] ** 2 + tl[1] ** 2 + tl[2] ** 2) / cl, Math.sqrt(ur * ur + tr[0] ** 2 + tr[1] ** 2 + tr[2] ** 2) / cr));
          const mean = 0.5 * (ul + ur);
          const jump = 0.5 * z * (ur - ul);
          ul = mean - jump;
          ur = mean + jump;
        }
        // HLLC, with the pressure g h^2 / 2 less that of the mean depth.
        const pl = 0.5 * o.g * (hl - h0) * (hl + h0);
        const pr = 0.5 * o.g * (hr - h0) * (hr + h0);
        const sl = Math.min(ul - cl, ur - cr);
        const sr = Math.max(ul + cl, ur + cr);
        const ml = hl * (sl - ul);
        const mr = hr * (sr - ur);
        const sm = (pr - pl + ml * ul - mr * ur) / (ml - mr);
        let fh: number;
        let fn: number;
        const left = sm >= 0;
        if (left) {
          const hs = sl < 0 ? ml / (sl - sm) : hl;
          fh = hl * ul + (sl < 0 ? sl * (hs - hl) : 0);
          fn = hl * ul * ul + pl + (sl < 0 ? sl * (hs * sm - hl * ul) : 0);
        } else {
          const hs = sr > 0 ? mr / (sr - sm) : hr;
          fh = hr * ur + (sr > 0 ? sr * (hs - hr) : 0);
          fn = hr * ur * ur + pr + (sr > 0 ? sr * (hs * sm - hr * ur) : 0);
        }
        const t = left ? tl : tr;
        flux[4 * e] = fh;
        flux[4 * e + 1] = fn * nx + fh * t[0];
        flux[4 * e + 2] = fn * ny + fh * t[1];
        flux[4 * e + 3] = fn * nz + fh * t[2];
        // The flux is that of the side's mean values; its own mean along the side has the products of
        // the values' slopes as well (what a flux at two points of the side would give).
        const T = [my * nz - mz * ny, mz * nx - mx * nz, mx * ny - my * nx];
        const len = (0.5 * G.length[e] * o.radius) / Math.sqrt(12);
        const d = [0, 1, 2, 3].map((i) => len * T.reduce((sum, ta, a) => sum + ta * (this.slope[12 * c + 3 * i + a] + this.slope[12 * b + 3 * i + a]), 0));
        const N = [nx, ny, nz];
        const V = N.map((_, a) => 0.5 * (side[L + 1 + a] + side[R + 1 + a]));
        const H = 0.5 * (hl + hr);
        const dn = d[1] * nx + d[2] * ny + d[3] * nz;
        const vn = V[0] * nx + V[1] * ny + V[2] * nz;
        flux[4 * e] += d[0] * dn;
        for (let a = 0; a < 3; a++) flux[4 * e + 1 + a] += 0.5 * o.g * d[0] * d[0] * N[a] + H * dn * d[1 + a] + d[0] * (vn * d[1 + a] + dn * V[a]);
      }
    }
  }

  private update(dt: number) {
    const { u, grid: G, o, flux, h0, bed } = this;
    const F = o.forcing ?? NO_FORCING;
    const q = F.heat === 'none' ? 0 : 0.5 * dt * F.heatRate;
    const kick = F.stir > 0 ? { size: Math.sqrt(2 * F.stir * dt), wind: eddies(F, this.steps) } : null;
    for (let c = 0; c < G.cells; c++) {
      const h = u[4 * c];
      const pc = 0.5 * o.g * (h - h0) * (h + h0);
      let [dh, x, y, z] = [0, 0, 0, 0];
      for (let k = 0; k < 6; k++) {
        const e = G.cellEdge[6 * c + k];
        if (e < 0) continue;
        const s = (G.edgeCell[2 * e] === c ? 1 : -1) * G.length[e];
        dh += s * flux[4 * e];
        // The ground's push, from the depth that still fluid with the cell's surface would have at the side: it is
        // then the difference of the pressures there, to the last digit, and still fluid stays still.
        const up = 0.5 * (bed[G.nbr[6 * c + k]] - bed[c]);
        const p = up === 0 ? pc : 0.5 * o.g * (h - up - h0) * (h - up + h0);
        x += s * (flux[4 * e + 1] - p * G.normal[3 * e]);
        y += s * (flux[4 * e + 2] - p * G.normal[3 * e + 1]);
        z += s * (flux[4 * e + 3] - p * G.normal[3 * e + 2]);
      }
      const w = -dt / (G.area[c] * o.radius);
      const [rx, ry, rz] = [G.center[3 * c], G.center[3 * c + 1], G.center[3 * c + 2]];
      const [mx, my, mz] = [u[4 * c + 1], u[4 * c + 2], u[4 * c + 3]];
      // The Coriolis force at the mean of the old and new momenta: a turn that keeps its size.
      const k = o.omega * rz * dt;
      // Heating and drag at that mean too. Fluid that heating adds brings no momentum, and fluid that
      // cooling takes away goes with its own.
      const goal = q ? heatingGoal(balancedDepth(F, o.omega, this.t + 0.5 * dt, rx, ry, rz) - bed[c], h) : h;
      const m = 0.5 * dt * F.dragRate + q * Math.max(0, 1 - goal / h);
      const a = 1 + m;
      const D = deepPush(F, o.omega, o.g / o.radius, rx, ry, rz);
      let bx = (1 - m) * mx + w * x - k * (ry * mz - rz * my) + dt * h * D[0];
      let by = (1 - m) * my + w * y - k * (rz * mx - rx * mz) + dt * h * D[1];
      let bz = (1 - m) * mz + w * z - k * (rx * my - ry * mx) + dt * h * D[2];
      const out = bx * rx + by * ry + bz * rz;
      bx -= out * rx;
      by -= out * ry;
      bz -= out * rz;
      const n = 1 / (a * a + k * k);
      const next = (h + w * dh + q * (2 * goal - h)) / (1 + q);
      const h1 = Math.max(next, leastDepth(h));
      u[4 * c] = h1;
      u[4 * c + 1] = n * (a * bx - k * (ry * bz - rz * by));
      u[4 * c + 2] = n * (a * by - k * (rz * bx - rx * bz));
      u[4 * c + 3] = n * (a * bz - k * (rx * by - ry * bx));
      if (next < h1) [mx, my, mz].forEach((p, i) => (u[4 * c + 1 + i] = (h1 * p) / h));
      if (kick) kick.wind(rx, ry, rz).forEach((v, i) => (u[4 * c + 1 + i] += h1 * kick.size * v));
    }
  }

  /** Mass, energy, angular momentum about the axis, and enstrophy (of the absolute vorticity over the depth), over the sphere. */
  totals(): { mass: number; energy: number; angular: number; enstrophy: number } {
    const { u, grid: G, o } = this;
    const a2 = o.radius * o.radius;
    const zeta = this.vorticity();
    let [mass, energy, angular, enstrophy] = [0, 0, 0, 0];
    for (let c = 0; c < G.cells; c++) {
      const w = G.area[c] * a2;
      const h = u[4 * c];
      const [x, y, z] = [G.center[3 * c], G.center[3 * c + 1], G.center[3 * c + 2]];
      mass += w * h;
      energy += w * (0.5 * (u[4 * c + 1] ** 2 + u[4 * c + 2] ** 2 + u[4 * c + 3] ** 2) / h + o.g * h * (0.5 * h + this.bed[c]));
      angular += w * o.radius * (x * u[4 * c + 2] - y * u[4 * c + 1] + h * o.omega * o.radius * (x * x + y * y));
      enstrophy += (w * 0.5 * (zeta[c] + 2 * o.omega * z) ** 2) / h;
    }
    return { mass, energy, angular, enstrophy };
  }

  /** The relative vorticity of each cell, from the fitted gradient. */
  vorticity(): Float64Array {
    const { u, grid: G, o } = this;
    const { grad } = this.w;
    const out = new Float64Array(G.cells);
    for (let c = 0; c < G.cells; c++) {
      const s = new Array<number>(9).fill(0);
      for (let k = 0; k < 6; k++) {
        const b = G.nbr[6 * c + k];
        if (b < 0) continue;
        for (let i = 0; i < 3; i++) {
          const d = u[4 * b + 1 + i] / u[4 * b] - u[4 * c + 1 + i] / u[4 * c];
          for (let a = 0; a < 3; a++) s[3 * i + a] += grad[18 * c + 3 * k + a] * d;
        }
      }
      // r . curl v, with s[3 i + a] = d v_i / d x_a.
      out[c] = (G.center[3 * c] * (s[7] - s[5]) + G.center[3 * c + 1] * (s[2] - s[6]) + G.center[3 * c + 2] * (s[3] - s[1])) / o.radius;
    }
    return out;
  }
}
