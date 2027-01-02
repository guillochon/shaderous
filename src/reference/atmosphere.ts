// A planet's air in many layers, on the CPU: the reference for the GPU's solver (src/sphere/air_run.ts;
// plans/planet-weather.md section 10, docs/numerics.md section 33). The hydrostatic equations in
// layers whose surfaces move with the air (Lin 2004): each layer carries its mass (the pressure across it),
// momentum and heat H = cp theta over the Goldberg grid much as src/reference/shallow.ts carries the
// one layer's, and the layers push each other through the pressure alone. Every few steps the air is
// handed across the standard surfaces, from which the layers have drifted.
//
// A step: the pressure and height of every layer, by sums along the columns; fits to the neighbors and half a
// step on; the fluxes through the sides, whose wind is the mean of the two sides' less a term in the jump of
// the column's pressure (after the low-Mach flux of Chen et al. 2013); the sums again, half a step on; and the
// pressure and Coriolis forces.
import type { GlobeGrid } from '../sphere/grid';
import { airLevels, airMeans, meanExner, dropsStart, vaporStart, type AirSpec } from '../sphere/air';
import { aroundTable, mixSideways, moistColumn, RAIN_DAYS, SHORE, surfaceTable, type MoistColumn } from '../sphere/moist';
import { driveColumn, driveOf, driveTable, mixColumn, type Column } from '../sphere/drive';
import { globeWeights, type GlobeWeights } from '../sphere/fit';
import { dropsColumn } from '../sphere/drops';
import { Rise, RISE_NEW } from './rise';

export interface AtmosphereOptions {
  cfl?: number;
  /** Single precision state, as the GPU's. */
  f32?: boolean;
  /** Steps between two hand-overs of air across the standard surfaces. */
  remapEvery?: number;
  /** Parabolas in the vertical (or straight lines). */
  parabolas?: boolean;
  /** The share of the wave speed that damps the jump in the normal wind, over the wind's own speed. */
  damp?: number;
}
export const REMAP_EVERY = 8;
/** ... and in moist air, where rain lifts single columns a layer's depth in a few steps. */
export const REMAP_MOIST = 2;
export const remapEvery = (air: AirSpec): number => (air.moist ? REMAP_MOIST : REMAP_EVERY);
/** Below, the state's overshoots that the limiter lets be, as shares of a layer's mass, the wave speed and the heat. */
const SLACK = [0.01, 0.01, 0.01, 0.01, 0.001];

export class RefAtmosphere {
  /** Layer by layer from the top, cell by cell: mass and momentum, and the heat each unit of mass holds. */
  u: Float64Array | Float32Array;
  h: Float64Array | Float32Array;
  /** The share of vapor in each layer's mass (moist air), and the rain on each cell, mm a day over the last hours. */
  q: Float64Array;
  /** The shares of cloud and of falling drops, two numbers to a cell, where the air has them (AirMoist.clouds). */
  readonly drops?: Float64Array;
  readonly rain: Float64Array;
  readonly ground: Float64Array;
  readonly sigma: Float64Array;
  /** Each layer's potential and Pi, less those of the standard column. */
  readonly phi: Float64Array;
  readonly pi: Float64Array;
  /** The vertical motion, where it is not in hydrostatic balance (AirSpec.vertical); each layer's top's potential in balance, less the standard column's. */
  readonly rise?: Rise;
  private tops: Float64Array;
  private mass: Float64Array[] = [];
  t = 0;
  steps = 0;
  dt = 0;
  private w: GlobeWeights;
  private half: Float64Array;
  private halfH: Float64Array;
  private side: Float64Array;
  private slope: Float64Array;
  private flux: Float64Array;
  private table?: Float32Array;
  private around?: ArrayBuffer;
  private std: ReturnType<typeof standardColumn>;

  constructor(readonly grid: GlobeGrid, readonly air: AirSpec, readonly o: AtmosphereOptions = {}) {
    const n = grid.cells * air.layers;
    const m = airMeans(grid, air.layers, air.init);
    for (let q = 0; q < n; q++) m.h[q] /= m.u[4 * q];
    this.u = o.f32 ? new Float32Array(m.u) : m.u;
    this.h = o.f32 ? new Float32Array(m.h) : m.h;
    this.ground = m.ground;
    this.q = vaporStart(grid, air);
    if (air.moist?.clouds) this.drops = dropsStart(grid, air);
    this.rain = new Float64Array(grid.cells);
    this.w = globeWeights(grid, 'quadratic');
    this.sigma = airLevels(air.layers);
    this.std = standardColumn(grid, air, m.h);
    this.tops = new Float64Array(n);
    if (air.vertical) this.rise = new Rise(grid, air, this.w);
    this.phi = new Float64Array(n);
    this.pi = new Float64Array(n);
    this.half = new Float64Array(n);
    this.halfH = new Float64Array(n);
    this.side = new Float64Array(36 * grid.cells);
    this.slope = new Float64Array(15 * grid.cells);
    this.flux = new Float64Array(5 * grid.edges);
  }

  /** The longest step the grid allows: in every cell, `cfl` of its own spacing at the wind plus the speed of waves that move the whole column. */
  maxDt(): number {
    const { u, h, grid: G, air: A } = this;
    let s = 0;
    for (let c = 0; c < G.cells; c++) {
      let p = 0;
      const near = G.minSpacing / G.spacing[c];
      for (let k = 0; k < A.layers; k++) {
        const q = G.cells * k + c;
        const d = u[4 * q];
        const e = meanExner(p, p + d, A.kappa);
        s = Math.max(s, near * (Math.hypot(u[4 * q + 1], u[4 * q + 2], u[4 * q + 3]) / d + Math.sqrt((A.kappa * h[q] * e) / Math.max(1 - A.kappa, A.kappa))));
        p += d;
      }
    }
    return Math.min(((this.o.cfl ?? 0.4) * G.minSpacing * A.radius) / s, 0.5 / Math.max(Math.abs(A.omega), 1e-30));
  }

  step(dt = this.maxDt()) {
    const { rise } = this;
    const water = this.drops?.slice(); // (as the step found it)
    this.columns(this.u, 4, this.h);
    rise?.stand(this.u, 4, this.h, rise.zeta, this.phi, this.pi, this.tops);
    const next = new (this.u.constructor as Float64ArrayConstructor)(this.u.length);
    for (let k = 0; k < this.air.layers; k++) {
      this.predict(k, dt);
      this.fluxes(k);
      if (rise) this.mass[k] = Float64Array.from({ length: this.grid.edges }, (_, e) => this.flux[5 * e]);
      if (this.air.moist) this.carryWater(k, dt, this.q, 1, 0);
      if (this.drops) for (const i of [0, 1]) this.carryWater(k, dt, this.drops, 2, i);
      this.carry(k, dt, next);
    }
    if (rise) {
      rise.carry(this.u, this.mass, dt);
      this.columns(next, 4, this.h);
      rise.solve(next, this.h, this.tops, dt, water, this.u);
    }
    this.columns(this.half, 1, this.halfH);
    rise?.stand(this.half, 1, this.halfH, rise.between(RISE_NEW), this.phi, this.pi, this.tops);
    this.force(dt, next);
    this.u = next;
    this.t += dt;
    this.dt = dt;
    this.steps++;
    if (this.steps % (this.o.remapEvery ?? remapEvery(this.air)) === 0) this.remap();
    this.drive(dt);
    this.sideways(dt);
    this.water(dt);
  }

  /** Heating, drag and the mixing of top-heavy columns (src/sphere/drive.ts), at the end of a step. */
  private drive(dt: number) {
    const { air: A, grid: G, u, h } = this;
    const D = driveOf(A);
    if (!D) return;
    this.table ??= driveTable(D).table;
    const K = A.layers;
    const col: Column = { u: new Float64Array(4 * K), h: new Float64Array(K) };
    for (let c = 0; c < G.cells; c++) {
      for (let k = 0; k < K; k++) {
        const q = G.cells * k + c;
        for (let a = 0; a < 4; a++) col.u[4 * k + a] = u[4 * q + a];
        col.h[k] = h[q];
      }
      // (The clock that the GPU's pass reads is still the step's start.)
      driveColumn(col, A, D, this.table, [G.center[3 * c], G.center[3 * c + 1], G.center[3 * c + 2]], this.t - dt, dt);
      mixColumn(col, A.kappa);
      for (let k = 0; k < K; k++) {
        const q = G.cells * k + c;
        for (let a = 0; a < 4; a++) u[4 * q + a] = col.u[4 * k + a];
        h[q] = col.h[k];
      }
    }
  }

  /** The vapor (or cloud, or drops: number `a` of `S` in `water`) that the wind carries through one layer's sides: fitted and held between its neighbors as the state is, and upwind with the air's own mass. */
  private carryWater(k: number, dt: number, water: Float64Array, S: number, a: number) {
    const { u, grid: G, air: A, flux } = this;
    const { grad, face } = this.w;
    const off = G.cells * k;
    const q = Float64Array.from({ length: G.cells }, (_, c) => water[S * (off + c) + a]);
    const side = new Float64Array(6 * G.cells);
    for (let c = 0; c < G.cells; c++) {
      const i = off + c;
      let [lo, hi, top, low, along] = [0, 0, 0, 0, 0];
      const w = new Float64Array(6);
      for (let j = 0; j < 6; j++) {
        if (G.nbr[6 * c + j] < 0) continue;
        const d = q[G.nbr[6 * c + j]] - q[c];
        lo = Math.min(lo, d);
        hi = Math.max(hi, d);
        for (let e = 0; e < 6; e++) w[e] += face[36 * c + 6 * e + j] * d;
        for (let a = 0; a < 3; a++) along += (grad[18 * c + 3 * j + a] * d * u[4 * i + 1 + a]) / u[4 * i];
      }
      for (let e = 0; e < 6; e++) {
        top = Math.max(top, w[e]);
        low = Math.min(low, w[e]);
      }
      let l = 1;
      if (top > hi) l = hi / top;
      if (low < lo) l = Math.min(l, lo / low);
      for (let e = 0; e < 6; e++) side[6 * c + e] = Math.min(q[c] + hi, Math.max(q[c] + lo, q[c] + l * (w[e] - (0.5 * dt * along) / A.radius)));
    }
    for (let c = 0; c < G.cells; c++) {
      let [m, s] = [0, 0];
      for (let j = 0; j < 6; j++) {
        const e = G.cellEdge[6 * c + j];
        if (e < 0) continue;
        const out = G.edgeCell[2 * e] === c;
        const F = (out ? 1 : -1) * flux[5 * e];
        let v = side[6 * c + j];
        if (F < 0) {
          const b = G.edgeCell[2 * e + (out ? 1 : 0)];
          let kb = 0;
          while (G.cellEdge[6 * b + kb] !== e) kb++;
          v = side[6 * b + kb];
        }
        m += F;
        s += F * (v - q[c]);
      }
      const w = -dt / (G.area[c] * A.radius);
      const d = u[4 * (off + c)];
      water[S * (off + c) + a] = q[c] + (w * s) / Math.max(d + w * m, 0.05 * d);
    }
  }

  /** The sideways mixing of moist air's layers (src/sphere/moist.ts). */
  private sideways(dt: number) {
    const { air: A, grid: G, u, h, q } = this;
    if (!A.moist || !(A.moist.sideways > 0)) return;
    this.around ??= aroundTable(G, this.ground, A);
    const N = G.cells;
    for (let k = 0; k < A.layers; k++) mixSideways(G, this.w.grad, this.around, A.moist, A, u.subarray(4 * N * k, 4 * N * (k + 1)), h.subarray(N * k, N * (k + 1)), q.subarray(N * k, N * (k + 1)), dt, this.drops?.subarray(2 * N * k, 2 * N * (k + 1)));
  }

  private surface?: Float32Array;
  /** Rain, evaporation, and the mixing of the lowest air (src/sphere/moist.ts), last in a step. */
  private water(dt: number) {
    const { air: A, grid: G, u, h, q, rain, drops } = this;
    if (!A.moist) return;
    const K = A.layers;
    const mapped = A.moist.surface ? (this.surface ??= surfaceTable(A.moist, G)) : null;
    const col: MoistColumn = { u: new Float64Array(4 * K), h: new Float64Array(K), q: new Float64Array(K) };
    const falling = new Float64Array(drops ? 2 * K : 0);
    for (let c = 0; c < G.cells; c++) {
      for (let k = 0; k < K; k++) {
        const i = G.cells * k + c;
        for (let a = 0; a < 4; a++) col.u[4 * k + a] = u[4 * i + a];
        col.h[k] = h[i];
        col.q[k] = q[i];
        if (drops) for (const a of [0, 1]) falling[2 * k + a] = drops[2 * i + a];
      }
      let fell = 0;
      if (drops) {
        fell = dropsColumn({ ...col, drops: falling }, A, A.moist, dt);
        for (let k = 0; k < K; k++) for (const a of [0, 1]) drops[2 * (G.cells * k + c) + a] = falling[2 * k + a];
      }
      fell += moistColumn(col, A, A.moist, G.center[3 * c + 2], mapped ? !(mapped[c] > 0) : this.ground[c] > SHORE * A.gravity, dt, mapped?.[c]);
      rain[c] += (fell / dt - rain[c]) * Math.min(1, dt / RAIN_DAYS);
      for (let k = 0; k < K; k++) {
        const i = G.cells * k + c;
        for (let a = 0; a < 4; a++) u[4 * i + a] = col.u[4 * k + a];
        h[i] = col.h[k];
        q[i] = col.q[k];
      }
    }
  }

  runTo(t: number) {
    while (this.t < t - 1e-12 * Math.abs(t)) this.step(Math.min(this.maxDt(), t - this.t));
  }

  /** The sums along each column: Pi at each layer (its mean over the mass) from the top, and the potential there from the ground. */
  private columns(m: ArrayLike<number>, stride: number, h: ArrayLike<number>) {
    const { grid: G, air: A, std, phi, pi, ground } = this;
    const N = G.cells;
    const K = A.layers;
    const e = new Float64Array(K + 1);
    const mid = new Float64Array(K);
    for (let c = 0; c < N; c++) {
      let p = 0;
      let a = 0; // p^(kappa + 1)
      e[0] = 0;
      for (let k = 0; k < K; k++) {
        const d = m[stride * (N * k + c)];
        const p1 = p + d;
        e[k + 1] = p1 ** A.kappa;
        const b = p1 * e[k + 1];
        mid[k] = (b - a) / ((A.kappa + 1) * d);
        p = p1;
        a = b;
      }
      let f = ground[c];
      for (let k = K - 1; k >= 0; k--) {
        const q = N * k + c;
        phi[q] = f + h[q] * (e[k + 1] - mid[k]) - std.phi[k];
        pi[q] = mid[k] - std.pi[k];
        f += h[q] * (e[k + 1] - e[k]);
        this.tops[q] = f - std.top[k];
      }
    }
  }

  /** One layer's values at its cells' sides, half a step on; its slopes; and its cells' mass and heat half a step on. */
  private predict(k: number, dt: number) {
    const { u, h, phi, pi, grid: G, air: A, side, slope } = this;
    const lean = this.rise?.lean;
    const { grad, face } = this.w;
    const N = G.cells;
    const off = N * k;
    const a1 = 1 / A.radius;
    const D = new Float64Array(36); // the neighbors' differences, 6 each: mass, wind, heat, push
    const s = new Float64Array(18);
    const w = new Float64Array(6);
    const now = new Float64Array(5);
    const add = new Float64Array(5);
    for (let c = 0; c < N; c++) {
      const q = off + c;
      const d = u[4 * q];
      const vx = u[4 * q + 1] / d, vy = u[4 * q + 2] / d, vz = u[4 * q + 3] / d;
      const H = h[q];
      const m = G.nbr[6 * c + 5] < 0 ? 5 : 6;
      s.fill(0);
      for (let j = 0; j < m; j++) {
        const b = off + G.nbr[6 * c + j];
        const db = u[4 * b];
        const o = 6 * j;
        D[o] = db - d;
        D[o + 1] = u[4 * b + 1] / db - vx;
        D[o + 2] = u[4 * b + 2] / db - vy;
        D[o + 3] = u[4 * b + 3] / db - vz;
        D[o + 4] = h[b] - H;
        // (The heat between the two cells: with one cell's alone, air at rest over a slope would move.)
        D[o + 5] = phi[b] - phi[q] + 0.5 * (H + h[b]) * (pi[b] - pi[q]);
        if (lean) D[o + 5] += 0.5 * (lean[b] + lean[q]) * (phi[b] - phi[q]);
        const gx = grad[18 * c + 3 * j] * a1, gy = grad[18 * c + 3 * j + 1] * a1, gz = grad[18 * c + 3 * j + 2] * a1;
        for (let i = 0; i < 6; i++) {
          const v = D[o + i];
          s[3 * i] += gx * v;
          s[3 * i + 1] += gy * v;
          s[3 * i + 2] += gz * v;
        }
      }
      const rx = G.center[3 * c], ry = G.center[3 * c + 1], rz = G.center[3 * c + 2];
      const f = 2 * A.omega * rz;
      const half = -0.5 * dt;
      const along = (i: number) => vx * s[3 * i] + vy * s[3 * i + 1] + vz * s[3 * i + 2];
      add[0] = half * (along(0) + d * (s[3] + s[7] + s[11]));
      let ax = half * (along(1) + s[15] + f * (ry * vz - rz * vy));
      let ay = half * (along(2) + s[16] + f * (rz * vx - rx * vz));
      let az = half * (along(3) + s[17] + f * (rx * vy - ry * vx));
      const out = ax * rx + ay * ry + az * rz;
      ax -= out * rx;
      ay -= out * ry;
      az -= out * rz;
      add[1] = ax;
      add[2] = ay;
      add[3] = az;
      add[4] = half * along(4);
      now[0] = d;
      now[1] = vx;
      now[2] = vy;
      now[3] = vz;
      now[4] = H;
      this.half[q] = Math.max(d + add[0], 0.1 * d);
      this.halfH[q] = H + add[4];
      for (let i = 0; i < 6; i++) {
        let lo = 0, hi = 0, top = 0, low = 0;
        for (let e = 0; e < m; e++) {
          let x = 0;
          for (let j = 0; j < m; j++) x += face[36 * c + 6 * e + j] * D[6 * j + i];
          w[e] = x;
          if (x > top) top = x;
          if (x < low) low = x;
          const v = D[6 * e + i];
          if (v < lo) lo = v;
          if (v > hi) hi = v;
        }
        if (i > 4) {
          for (let e = 0; e < m; e++) side[36 * c + 6 * e + i] = w[e];
          continue;
        }
        const slack = SLACK[i] * (i === 0 ? d : i < 4 ? A.wave : H);
        let l = 1;
        if (top > hi + slack) l = (hi + slack) / top;
        if (low < lo - slack) l = Math.min(l, (lo - slack) / low);
        for (let a = 0; a < 3; a++) slope[15 * c + 3 * i + a] = l * s[3 * i + a];
        for (let e = 0; e < m; e++) side[36 * c + 6 * e + i] = now[i] + l * w[e] + add[i];
      }
      for (let e = 0; e < m; e++) side[36 * c + 6 * e] = Math.max(side[36 * c + 6 * e], 0.1 * d);
    }
  }

  /** The fluxes of mass, momentum and heat through one layer's sides, times their length. */
  private fluxes(k: number) {
    const { grid: G, air: A, side, slope, flux, phi, pi, h } = this;
    const off = G.cells * k;
    const damp = this.o.damp ?? 0;
    const lean = this.rise?.lean;
    for (let e = 0; e < G.edges; e++) {
      const c = G.edgeCell[2 * e];
      const b = G.edgeCell[2 * e + 1];
      let kc = 0;
      while (G.cellEdge[6 * c + kc] !== e) kc++;
      let kb = 0;
      while (G.cellEdge[6 * b + kb] !== e) kb++;
      const L = 36 * c + 6 * kc;
      const R = 36 * b + 6 * kb;
      const nx = G.normal[3 * e], ny = G.normal[3 * e + 1], nz = G.normal[3 * e + 2];
      const mx = G.mid[3 * e], my = G.mid[3 * e + 1], mz = G.mid[3 * e + 2];
      const ul = side[L + 1] * nx + side[L + 2] * ny + side[L + 3] * nz;
      const ur = side[R + 1] * nx + side[R + 2] * ny + side[R + 3] * nz;
      // The jump in what pushes the layer: from cell to cell, and from each to the side.
      const [qc, qb] = [off + c, off + b];
      const push = (1 + (lean ? 0.5 * (lean[qc] + lean[qb]) : 0)) * (phi[qb] - phi[qc]) + 0.5 * (h[qc] + h[qb]) * (pi[qb] - pi[qc]) + side[R + 5] - side[L + 5];
      const un = 0.5 * (ul + ur) - (0.5 * push) / A.wave;
      const Q = un >= 0 ? L : R;
      const up = side[Q + 1] * mx + side[Q + 2] * my + side[Q + 3] * mz;
      const fm = side[Q] * un;
      const z = Math.max(0, damp * A.wave - Math.abs(un));
      const p = -0.25 * (side[L] + side[R]) * z * (ur - ul);
      const len = G.length[e];
      // The mean along the side of the products of two slopes, which the values at its middle lack.
      const arm = (0.5 * len * A.radius) / Math.sqrt(12);
      const tx = arm * (my * nz - mz * ny), ty = arm * (mz * nx - mx * nz), tz = arm * (mx * ny - my * nx);
      const j = (i: number) => tx * (slope[15 * c + 3 * i] + slope[15 * b + 3 * i]) + ty * (slope[15 * c + 3 * i + 1] + slope[15 * b + 3 * i + 1]) + tz * (slope[15 * c + 3 * i + 2] + slope[15 * b + 3 * i + 2]);
      const d0 = j(0), d1 = j(1), d2 = j(2), d3 = j(3), d4 = j(4);
      const dn = d1 * nx + d2 * ny + d3 * nz;
      const M = 0.5 * (side[L] + side[R]);
      const more = d0 * un + M * dn; // the mass flux's own slope along the side
      const F = fm + d0 * dn;
      flux[5 * e] = len * F;
      flux[5 * e + 1] = len * (F * (side[Q + 1] - up * mx) + p * nx + more * d1);
      flux[5 * e + 2] = len * (F * (side[Q + 2] - up * my) + p * ny + more * d2);
      flux[5 * e + 3] = len * (F * (side[Q + 3] - up * mz) + p * nz + more * d3);
      flux[5 * e + 4] = len * (F * side[Q + 4] + more * d4);
    }
  }

  /** One layer's mass, momentum and heat after the fluxes. */
  private carry(k: number, dt: number, next: Float64Array | Float32Array) {
    const { u, h, grid: G, air: A, flux } = this;
    const N = G.cells;
    for (let c = 0; c < N; c++) {
      let s0 = 0, s1 = 0, s2 = 0, s3 = 0, s4 = 0;
      for (let j = 0; j < 6; j++) {
        const e = G.cellEdge[6 * c + j];
        if (e < 0) continue;
        const s = G.edgeCell[2 * e] === c ? 1 : -1;
        s0 += s * flux[5 * e];
        s1 += s * flux[5 * e + 1];
        s2 += s * flux[5 * e + 2];
        s3 += s * flux[5 * e + 3];
        s4 += s * flux[5 * e + 4];
      }
      const w = -dt / (G.area[c] * A.radius);
      const q = N * k + c;
      const d = u[4 * q];
      const d1 = Math.max(d + w * s0, 0.05 * d);
      next[4 * q] = d1;
      next[4 * q + 1] = u[4 * q + 1] + w * s1;
      next[4 * q + 2] = u[4 * q + 2] + w * s2;
      next[4 * q + 3] = u[4 * q + 3] + w * s3;
      // (The change from the cell's own heat, so that even heat stays even to the bit.)
      h[q] += (w * (s4 - h[q] * s0)) / d1;
    }
  }

  /** The pressure force half a step on, and the Coriolis force at the mean of the old and new momenta. */
  private force(dt: number, next: Float64Array | Float32Array) {
    const { u, half, halfH, phi, pi, grid: G, air: A } = this;
    const lean = this.rise?.lean;
    const { grad } = this.w;
    const N = G.cells;
    const a1 = 1 / A.radius;
    for (let k = 0; k < A.layers; k++) {
      for (let c = 0; c < N; c++) {
        const q = N * k + c;
        const H = halfH[q];
        let gx = 0, gy = 0, gz = 0;
        for (let j = 0; j < 6; j++) {
          const o = G.nbr[6 * c + j];
          if (o < 0) continue;
          const b = N * k + o;
          let v = phi[b] - phi[q] + 0.5 * (H + halfH[b]) * (pi[b] - pi[q]);
          if (lean) v += 0.5 * (lean[b] + lean[q]) * (phi[b] - phi[q]);
          gx += grad[18 * c + 3 * j] * v;
          gy += grad[18 * c + 3 * j + 1] * v;
          gz += grad[18 * c + 3 * j + 2] * v;
        }
        const w = -dt * a1 * half[q];
        const rx = G.center[3 * c], ry = G.center[3 * c + 1], rz = G.center[3 * c + 2];
        const f = A.omega * rz * dt;
        const mx = u[4 * q + 1], my = u[4 * q + 2], mz = u[4 * q + 3];
        let bx = next[4 * q + 1] + w * gx - f * (ry * mz - rz * my);
        let by = next[4 * q + 2] + w * gy - f * (rz * mx - rx * mz);
        let bz = next[4 * q + 3] + w * gz - f * (rx * my - ry * mx);
        const out = bx * rx + by * ry + bz * rz;
        bx -= out * rx;
        by -= out * ry;
        bz -= out * rz;
        const n = 1 / (1 + f * f);
        next[4 * q + 1] = n * (bx - f * (ry * bz - rz * by));
        next[4 * q + 2] = n * (by - f * (rz * bx - rx * bz));
        next[4 * q + 3] = n * (bz - f * (rx * by - ry * bx));
      }
    }
  }

  /**
   * Hand the air across the standard surfaces: what lies between a layer's surface and the standard one goes to the
   * neighbor on the other side, with its momentum and heat, as a parabola through the layers puts them there.
   */
  remap() {
    const { u, h, grid: G, air: A, sigma } = this;
    const N = G.cells;
    const K = A.layers;
    const d = new Float64Array(K);
    const S = this.drops ? 7 : 5;
    const v = new Float64Array(S * K);
    const shift = new Float64Array(K + 1);
    const F = new Float64Array(S * (K + 1));
    for (let c = 0; c < N; c++) {
      let p = 0;
      for (let k = 0; k < K; k++) {
        const q = N * k + c;
        d[k] = u[4 * q];
        for (let a = 0; a < 3; a++) v[S * k + a] = u[4 * q + 1 + a] / d[k];
        v[S * k + 3] = h[q];
        v[S * k + 4] = this.q[q];
        for (let a = 5; a < S; a++) v[S * k + a] = this.drops![2 * q + a - 5];
        p += d[k];
      }
      let below = 0;
      for (let k = 1; k < K; k++) {
        below += d[k - 1];
        shift[k] = sigma[k] * p - below;
        for (let a = 0; a < S; a++) F[S * k + a] = handed(d, v, a, S, K, k, shift[k], this.o.parabolas !== false);
      }
      this.rise?.handOver(c, d, shift);
      for (let k = 0; k < K; k++) {
        const q = N * k + c;
        const m = d[k] + shift[k + 1] - shift[k];
        u[4 * q] = m;
        const x = (a: number) => d[k] * v[S * k + a] + F[S * (k + 1) + a] - F[S * k + a];
        u[4 * q + 1] = x(0);
        u[4 * q + 2] = x(1);
        u[4 * q + 3] = x(2);
        h[q] = x(3) / m;
        this.q[q] = x(4) / m;
        for (let a = 5; a < S; a++) this.drops![2 * q + a - 5] = x(a) / m;
      }
    }
  }

  /** Mass, energy (of motion, and of heat and height together), and angular momentum about the axis, over the sphere. */
  totals(): { mass: number; kinetic: number; heat: number; angular: number } {
    const { u, h, grid: G, air: A, ground } = this;
    const N = G.cells;
    let [mass, kinetic, heat, angular] = [0, 0, 0, 0];
    for (let c = 0; c < N; c++) {
      const w = G.area[c] * A.radius ** 2;
      const x = G.center[3 * c], y = G.center[3 * c + 1];
      let p = 0;
      for (let k = 0; k < A.layers; k++) {
        const q = N * k + c;
        const d = u[4 * q];
        mass += w * d;
        kinetic += (w * 0.5 * (u[4 * q + 1] ** 2 + u[4 * q + 2] ** 2 + u[4 * q + 3] ** 2)) / d;
        heat += w * d * (h[q] * meanExner(p, p + d, A.kappa) + ground[c]);
        angular += w * A.radius * (x * u[4 * q + 2] - y * u[4 * q + 1] + d * A.omega * A.radius * (x * x + y * y));
        p += d;
      }
    }
    return { mass, kinetic, heat, angular };
  }

  /** The pressure at the ground, cell by cell. */
  groundPressure(): Float64Array {
    const N = this.grid.cells;
    const p = new Float64Array(N);
    for (let q = 0; q < N * this.air.layers; q++) p[q % N] += this.u[4 * q];
    return p;
  }
}

/** The column that heights and pressures are taken from, so that they keep their digits: level ground, even pressure, and the mean heat of each layer. */
export function standardColumn(g: GlobeGrid, air: AirSpec, h: ArrayLike<number>): { phi: Float64Array; pi: Float64Array; heat: Float64Array; top: Float64Array } {
  const K = air.layers;
  const sigma = airLevels(K);
  const heat = new Float64Array(K);
  const pi = new Float64Array(K);
  const phi = new Float64Array(K);
  const top = new Float64Array(K);
  for (let k = 0; k < K; k++) {
    for (let c = 0; c < g.cells; c++) heat[k] += (g.area[c] * h[g.cells * k + c]) / (4 * Math.PI);
    pi[k] = meanExner(sigma[k], sigma[k + 1], air.kappa);
  }
  let f = 0;
  for (let k = K - 1; k >= 0; k--) {
    const b = sigma[k + 1] ** air.kappa;
    phi[k] = f + heat[k] * (b - pi[k]);
    f += heat[k] * (b - sigma[k] ** air.kappa);
    top[k] = f;
  }
  return { phi, pi, heat, top };
}

/**
 * What a surface that moves down by `s` (up, for less than 0) hands to the layer above it of a quantity whose
 * means over the layers are v[stride k + a]: the part of the layer below (above) that the surface passes, by a
 * parabola with the layer's mean, held between its neighbors (Colella & Woodward 1984). `i` counts the surfaces from the top.
 */
export function handed(d: ArrayLike<number>, v: ArrayLike<number>, a: number, stride: number, K: number, i: number, s: number, parabolas = true): number {
  const j = s > 0 ? i : i - 1;
  const at = (k: number) => v[stride * k + a];
  // The slope of a layer from its neighbors, limited.
  const slope = (k: number) => {
    if (k <= 0 || k >= K - 1) return 0;
    const [l, r] = [at(k) - at(k - 1), at(k + 1) - at(k)];
    if (l * r <= 0) return 0;
    const m = (d[k] / (d[k - 1] + d[k] + d[k + 1])) * (((2 * d[k - 1] + d[k]) / (d[k + 1] + d[k])) * r + ((d[k] + 2 * d[k + 1]) / (d[k - 1] + d[k])) * l);
    return Math.sign(m) * Math.min(Math.abs(m), 2 * Math.abs(l), 2 * Math.abs(r));
  };
  // The value at the surface below layer k.
  const edge = (k: number) => {
    const dv = at(k + 1) - at(k);
    const t = d[k] / (d[k] + d[k + 1]);
    if (k < 1 || k > K - 3) return at(k) + t * dv;
    const x = (d[k - 1] + d[k]) / (2 * d[k] + d[k + 1]);
    const y = (d[k + 2] + d[k + 1]) / (2 * d[k + 1] + d[k]);
    return at(k) + t * dv + (2 * d[k + 1] * t * (x - y) * dv - d[k] * x * slope(k + 1) + d[k + 1] * y * slope(k)) / (d[k - 1] + d[k] + d[k + 1] + d[k + 2]);
  };
  const m = at(j);
  let l: number;
  let r: number;
  if (parabolas) {
    // (The outermost layers are straight from their one inner surface.)
    l = j > 0 ? edge(j - 1) : 2 * m - edge(0);
    r = j < K - 1 ? edge(j) : 2 * m - edge(K - 2);
    if ((r - m) * (m - l) <= 0) l = r = m;
    else {
      const D = r - l;
      const c = 6 * (m - 0.5 * (l + r));
      if (D * c > D * D) l = 3 * m - 2 * r;
      else if (D * c < -D * D) r = 3 * m - 2 * l;
    }
  } else {
    const h = 0.5 * slope(j);
    l = m - h;
    r = m + h;
  }
  const c = 6 * (m - 0.5 * (l + r));
  const x = Math.min(Math.abs(s) / d[j], 1);
  // The mean over the share x next to the surface that moves.
  const mean = s > 0 ? l + 0.5 * x * (r - l + c * (1 - (2 / 3) * x)) : r - 0.5 * x * (r - l - c * (1 - (2 / 3) * x));
  return s * mean;
}
