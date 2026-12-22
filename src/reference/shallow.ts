// The shallow-water equations on a globe, on the CPU: the reference for the GPU's solver
// (src/sphere/sphere_run.ts; plans/planet-weather.md sections 2 to 4). Depth and momentum (a
// Cartesian 3-vector tangent to the sphere) are means over the cells of the Goldberg grid. A step
// fits each quantity to the cell's neighbors, carries it to the sides and half a step on, solves a
// Riemann problem on each side, and turns the momentum by the Coriolis force, implicitly.
import type { GlobeGrid } from '../sphere/grid';
import { globeWeights, type GlobeFit, type GlobeWeights } from '../sphere/fit';
import { balancedDepth, deepPush, eddies, NO_FORCING, type GlobeForcing } from '../sphere/forcing';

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
}

export type ShallowState = (x: number, y: number, z: number) => { h: number; v: readonly [number, number, number] };

/** The means over the cells of a state given by point: depth and momentum, by a rule exact for quadratics on each cell's triangles. */
export function globeMeans(g: GlobeGrid, f: ShallowState): Float64Array {
  const out = new Float64Array(4 * g.cells);
  const p = [0, 0, 0];
  for (let c = 0; c < g.cells; c++) {
    const m = g.nbr[6 * c + 5] < 0 ? 5 : 6;
    const v = [0, 0, 0, 0];
    let W = 0;
    for (let k = 0; k < m; k++) {
      const a = 3 * g.cellCorner[6 * c + ((k + m - 1) % m)];
      const b = 3 * g.cellCorner[6 * c + k];
      const V = [[g.point, 3 * c], [g.corner, a], [g.corner, b]] as const;
      const [P, A, B] = V.map(([s, q]) => [s[q], s[q + 1], s[q + 2]]);
      const w = Math.hypot((A[1] - P[1]) * (B[2] - P[2]) - (A[2] - P[2]) * (B[1] - P[1]), (A[2] - P[2]) * (B[0] - P[0]) - (A[0] - P[0]) * (B[2] - P[2]), (A[0] - P[0]) * (B[1] - P[1]) - (A[1] - P[1]) * (B[0] - P[0]));
      for (const [s, t] of [[P, A], [A, B], [B, P]]) {
        for (let q = 0; q < 3; q++) p[q] = s[q] + t[q];
        const l = Math.hypot(p[0], p[1], p[2]);
        const u = f(p[0] / l, p[1] / l, p[2] / l);
        v[0] += w * u.h;
        for (let q = 0; q < 3; q++) v[1 + q] += w * u.h * u.v[q];
      }
      W += 3 * w;
    }
    const r = [g.center[3 * c], g.center[3 * c + 1], g.center[3 * c + 2]];
    const d = v[1] * r[0] + v[2] * r[1] + v[3] * r[2];
    out[4 * c] = v[0] / W;
    for (let q = 0; q < 3; q++) out[4 * c + 1 + q] = (v[1 + q] - d * r[q]) / W;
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

  constructor(readonly grid: GlobeGrid, init: ShallowState, readonly o: ShallowOptions) {
    const m = globeMeans(grid, init);
    this.u = o.f32 ? new Float32Array(m) : m;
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
    return ((o.cfl ?? 0.4) * grid.minSpacing * o.radius) / s;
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

  /** Each cell's limited slopes: (h, v)'s derivatives along x, y and z. */
  private slope = new Float64Array(0);

  private predict(dt: number) {
    const { u, grid: G, o, side } = this;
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
        d[4 * k] = hb - h;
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
      const dh = half * (along(0) + h * div);
      let ax = half * (along(1) + o.g * s[0] + f * (ry * vz - rz * vy));
      let ay = half * (along(2) + o.g * s[1] + f * (rz * vx - rx * vz));
      let az = half * (along(3) + o.g * s[2] + f * (rx * vy - ry * vx));
      const out = ax * rx + ay * ry + az * rz;
      ax -= out * rx;
      ay -= out * ry;
      az -= out * rz;
      // The heating, the drag and the deep wind's push (update() below).
      const add = F.heat === 'none' ? 0 : F.heatRate * (balancedDepth(F, o.omega, this.t, rx, ry, rz) - h);
      const slow = F.dragRate + Math.max(add, 0) / h;
      const D = deepPush(F, o.omega, o.g / o.radius, rx, ry, rz);
      const half4 = [dh + 0.5 * dt * add, ax + 0.5 * dt * (D[0] - slow * vx), ay + 0.5 * dt * (D[1] - slow * vy), az + 0.5 * dt * (D[2] - slow * vz)];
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
        for (let a = 0; a < 3; a++) this.slope[12 * c + 3 * i + a] = phi * s[3 * i + a];
        for (let e = 0; e < m; e++) side[24 * c + 4 * e + i] = q[i] + phi * w[e] + half4[i];
      }
      // (A depth stays above a tenth of the cell's own.)
      for (let e = 0; e < m; e++) side[24 * c + 4 * e] = Math.max(side[24 * c + 4 * e], 0.1 * h);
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
          const z = Math.min(1, Math.max(Math.sqrt(ul * ul + tl[0] ** 2 + tl[1] ** 2 + tl[2] ** 2) / cl, Math.sqrt(ur * ur + tr[0] ** 2 + tr[1] ** 2 + tr[2] ** 2) / cr));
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
    const { u, grid: G, o, flux, h0 } = this;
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
        x += s * (flux[4 * e + 1] - pc * G.normal[3 * e]);
        y += s * (flux[4 * e + 2] - pc * G.normal[3 * e + 1]);
        z += s * (flux[4 * e + 3] - pc * G.normal[3 * e + 2]);
      }
      const w = -dt / (G.area[c] * o.radius);
      const [rx, ry, rz] = [G.center[3 * c], G.center[3 * c + 1], G.center[3 * c + 2]];
      const [mx, my, mz] = [u[4 * c + 1], u[4 * c + 2], u[4 * c + 3]];
      // The Coriolis force at the mean of the old and new momenta: a turn that keeps its size.
      const k = o.omega * rz * dt;
      // Heating and drag at that mean too. Fluid that heating adds brings no momentum, and fluid that
      // cooling takes away goes with its own.
      const goal = q ? balancedDepth(F, o.omega, this.t + 0.5 * dt, rx, ry, rz) : h;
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
      const h1 = Math.max((h + w * dh + q * (2 * goal - h)) / (1 + q), 0.05 * h);
      u[4 * c] = h1;
      u[4 * c + 1] = n * (a * bx - k * (ry * bz - rz * by));
      u[4 * c + 2] = n * (a * by - k * (rz * bx - rx * bz));
      u[4 * c + 3] = n * (a * bz - k * (rx * by - ry * bx));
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
      energy += w * (0.5 * (u[4 * c + 1] ** 2 + u[4 * c + 2] ** 2 + u[4 * c + 3] ** 2) / h + 0.5 * o.g * h * h);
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
