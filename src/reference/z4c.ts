// An evolving metric in float64, and the same with every operation rounded to float32
// (plans/evolving-metric.md stage 1). The arithmetic is z4c_kernel.ts and its generated twin
// z4c_kernel_f32.ts; this file is the grid, the classical Runge-Kutta step, the norms, and the
// initial data of the tests (exact solutions, the standard testbeds, a puncture).
import { metricAt, type BlackHole, type V3 } from './gr_metric';
import * as K64 from './z4c_kernel';
import * as K32 from './z4c_kernel_f32';

export { AL, AXX, BX, CHI, GX, HXX, KH, NF, NG, TH } from './z4c_kernel';
export type { Params } from './z4c_kernel';
const { NF, NG, CHI, HXX, KH, AXX, TH, GX, AL, BX } = K64;

export type Edge = 'periodic' | 'mirror' | 'outgoing';
/** Fills the departures of the 22 fields at a point. */
export type Data = (x: number, y: number, z: number, out: Float64Array) => void;

export interface Z4cConfig {
  n: [number, number, number];
  dx: number;
  /** The low corner of the interior. */
  origin: [number, number, number];
  /** Faces x-, x+, y-, y+, z-, z+. */
  edges: [Edge, Edge, Edge, Edge, Edge, Edge];
  params?: Partial<K64.Params>;
  /** Every operation rounded to float32. */
  float32?: boolean;
  /** The step's sum keeps the bits it loses (Kahan). */
  compensated?: boolean;
}

export const DEFAULTS: K64.Params = { order: 4, upwind: 0, koOrder: 4, sigma: 0.1, kappa1: 0.02, kappa2: 0, eta: 2, z4: 1, slicing: 2, shift: 1 };

export class Z4c {
  readonly grid: K64.Grid;
  readonly params: K64.Params;
  readonly k: typeof K64;
  readonly size: number;
  readonly strides: [number, number, number];
  u: Float64Array;
  t = 0;
  steps = 0;
  private us: Float64Array;
  private du: Float64Array;
  private acc: Float64Array;
  private comp: Float64Array | null;
  private readonly rnd: (x: number) => number;

  constructor(readonly cfg: Z4cConfig) {
    const [nx, ny, nz] = cfg.n;
    this.grid = { nx, ny, nz, dx: cfg.dx, x0: cfg.origin[0], y0: cfg.origin[1], z0: cfg.origin[2], bc: Int32Array.from(cfg.edges.map((e) => (e === 'periodic' ? 0 : e === 'mirror' ? 1 : 2))) };
    this.params = { ...DEFAULTS, ...cfg.params };
    this.k = (cfg.float32 ? K32 : K64) as typeof K64;
    this.rnd = cfg.float32 ? Math.fround : (x) => x;
    if (cfg.float32) {
      this.grid.dx = Math.fround(this.grid.dx);
      for (const key of ['sigma', 'kappa1', 'kappa2', 'eta'] as const) this.params[key] = Math.fround(this.params[key]);
    }
    const sx = nx + 2 * NG;
    const sy = ny + 2 * NG;
    this.strides = [1, sx, sx * sy];
    this.size = sx * sy * (nz + 2 * NG);
    this.u = new Float64Array(NF * this.size);
    this.us = new Float64Array(NF * this.size);
    this.du = new Float64Array(NF * this.size);
    this.acc = new Float64Array(NF * this.size);
    this.comp = cfg.compensated ? new Float64Array(NF * this.size) : null;
  }

  index(i: number, j: number, k: number): number {
    return i + NG + this.strides[1] * (j + NG) + this.strides[2] * (k + NG);
  }

  position(i: number, j: number, k: number): V3 {
    const g = this.grid;
    return [g.x0 + (i + 0.5) * g.dx, g.y0 + (j + 0.5) * g.dx, g.z0 + (k + 0.5) * g.dx];
  }

  /** Sets every cell from `data`; with `ghosts`, the ghost layers too (else they are filled by the edges' rules). */
  set(data: Data, ghosts = false): void {
    const { nx, ny, nz } = this.grid;
    const out = new Float64Array(NF);
    const m = ghosts ? NG : 0;
    for (let k = -m; k < nz + m; k++) {
      for (let j = -m; j < ny + m; j++) {
        for (let i = -m; i < nx + m; i++) {
          const [x, y, z] = this.position(i, j, k);
          out.fill(0);
          data(x, y, z, out);
          const idx = this.index(i, j, k);
          for (let f = 0; f < NF; f++) this.u[f * this.size + idx] = this.rnd(out[f]);
        }
      }
    }
    if (!ghosts) {
      this.k.enforce(this.u, this.grid, this.params);
      this.k.fill(this.u, this.grid);
    }
    this.comp?.fill(0);
  }

  get(f: number, i: number, j: number, k: number): number {
    return this.u[f * this.size + this.index(i, j, k)];
  }

  /** The right-hand side of a cell as the kernel forms it (dissipation and edges apart), and its constraints. */
  cell(i: number, j: number, k: number): { rhs: Float64Array; con: Float64Array } {
    this.k.strides(this.grid);
    this.k.cell(this.u, this.size, this.index(i, j, k), this.grid.dx, this.params);
    return { rhs: Float64Array.from(this.k.OUT), con: Float64Array.from(this.k.CON) };
  }

  /** The electric (0 to 5) and magnetic (6 to 11) parts of the Weyl tensor at a cell. */
  weyl(i: number, j: number, k: number): Float64Array {
    this.k.strides(this.grid);
    this.k.weyl(this.u, this.size, this.index(i, j, k), this.grid.dx, this.params);
    return Float64Array.from(this.k.WEYL);
  }

  /** One classical fourth-order Runge-Kutta step. */
  step(dt: number): void {
    const { k, grid: g, params: p, u, us, du, acc } = this;
    const h = this.rnd(dt);
    const half = this.rnd(0.5 * h);
    k.fill(u, g);
    k.rhs(u, du, g, p);
    acc.set(du);
    k.axpy(us, u, half, du);
    k.enforce(us, g, p);
    k.fill(us, g);
    k.rhs(us, du, g, p);
    k.axpy(acc, acc, 2, du);
    k.axpy(us, u, half, du);
    k.enforce(us, g, p);
    k.fill(us, g);
    k.rhs(us, du, g, p);
    k.axpy(acc, acc, 2, du);
    k.axpy(us, u, h, du);
    k.enforce(us, g, p);
    k.fill(us, g);
    k.rhs(us, du, g, p);
    k.axpy(acc, acc, 1, du);
    k.advance(u, this.rnd(h / 6), acc, this.comp);
    k.enforce(u, g, p);
    k.fill(u, g);
    this.t += dt;
    this.steps++;
  }

  /** Root mean squares over the interior, cells within rMin of the origin left out. */
  norms(rMin = 0): { ham: number; mom: number; z: number; theta: number } {
    const o = new Float64Array(9);
    this.k.fill(this.u, this.grid);
    this.k.constraints(this.u, this.grid, this.params, rMin, o);
    const n = Math.max(o[8], 1);
    return { ham: Math.sqrt(o[0] / n), mom: Math.sqrt((o[1] + o[2] + o[3]) / n), z: Math.sqrt((o[4] + o[5] + o[6]) / n), theta: Math.sqrt(o[7] / n) };
  }

  /** Whether every stored number is finite. */
  finite(): boolean {
    for (let q = 0; q < this.u.length; q++) if (!Number.isFinite(this.u[q])) return false;
    return true;
  }
}

const SYM = [0, 1, 2, 1, 3, 4, 2, 4, 5];

/** d/dx_k of a function of position, by fourth-order central differences in float64. */
export function grad(fn: (x: V3) => number[], x: V3, k: number, h = 2e-3): number[] {
  const at = (s: number) => {
    const y: V3 = [x[0], x[1], x[2]];
    y[k] += s * h;
    return fn(y);
  };
  const p1 = at(1);
  const m1 = at(-1);
  const p2 = at(2);
  const m2 = at(-2);
  return p1.map((_, q) => (8 * (p1[q] - m1[q]) - (p2[q] - m2[q])) / (12 * h));
}

const inv3 = (g: number[]) => {
  const c00 = g[4] * g[8] - g[5] * g[5];
  const c01 = g[2] * g[5] - g[1] * g[8];
  const c02 = g[1] * g[5] - g[2] * g[4];
  const det = g[0] * c00 + g[1] * c01 + g[2] * c02;
  const u = [c00, c01, c02, c01, g[0] * g[8] - g[2] * g[2], g[1] * g[2] - g[0] * g[5], c02, g[1] * g[2] - g[0] * g[5], g[0] * g[4] - g[1] * g[1]].map((v) => v / det);
  return { u, det };
};

/**
 * The conformal fields of a slice given its metric, extrinsic curvature, lapse and shift as
 * functions of position (Gamma~ by differencing the inverse conformal metric in float64).
 * `metric`, when given, is the slice's metric alone, for that differencing (twelve more
 * points a cell: a slice whose curvature is itself differenced is slow to ask them of).
 */
export function conformal(slice: (x: V3) => { gam: number[]; K: number[]; alpha: number; beta: number[] }, metric?: (x: V3) => number[]): Data {
  const gtu = (x: V3) => {
    const { u, det } = inv3(metric ? metric(x) : slice(x).gam);
    const c = Math.cbrt(det);
    return u.map((v) => v * c);
  };
  return (x, y, z, out) => {
    const p: V3 = [x, y, z];
    const s = slice(p);
    const { u, det } = inv3(s.gam);
    const chi = 1 / Math.cbrt(det);
    let tr = 0;
    for (let q = 0; q < 9; q++) tr += u[q] * s.K[q];
    out[CHI] = chi - 1;
    out[KH] = tr;
    out[AL] = s.alpha - 1;
    for (let a = 0; a < 3; a++) {
      out[BX + a] = s.beta[a];
      for (let b = a; b < 3; b++) {
        out[HXX + SYM[a * 3 + b]] = chi * s.gam[a * 3 + b] - (a === b ? 1 : 0);
        out[AXX + SYM[a * 3 + b]] = chi * (s.K[a * 3 + b] - (s.gam[a * 3 + b] * tr) / 3);
      }
    }
    const d = [grad(gtu, p, 0), grad(gtu, p, 1), grad(gtu, p, 2)];
    for (let i = 0; i < 3; i++) out[GX + i] = -(d[0][i * 3] + d[1][i * 3 + 1] + d[2][i * 3 + 2]);
  };
}

/** A Kerr hole in Kerr-Schild coordinates: a stationary slice with a lapse, a shift and a curved conformal metric. */
export function kerrSchild(bh: BlackHole): Data {
  const gb = (x: V3) => {
    const m = metricAt(bh, x);
    const w = 1 + 2 * m.H;
    const out: number[] = [];
    for (let a = 0; a < 3; a++) for (let b = 0; b < 3; b++) out.push((a === b ? 1 : 0) + 2 * m.H * m.l[a] * m.l[b]);
    for (let a = 0; a < 3; a++) out.push((2 * m.H * m.l[a]) / w);
    out.push(1 / Math.sqrt(w));
    return out;
  };
  return conformal((x) => {
    const v = gb(x);
    const gam = v.slice(0, 9);
    const beta = v.slice(9, 12);
    const alpha = v[12];
    const d = [grad(gb, x, 0), grad(gb, x, 1), grad(gb, x, 2)];
    // Stationary: K_ij = (beta^k d_k gamma_ij + gamma_kj d_i beta^k + gamma_ik d_j beta^k) / 2 alpha.
    const K: number[] = [];
    for (let i = 0; i < 3; i++) {
      for (let j = 0; j < 3; j++) {
        let s = 0;
        for (let k = 0; k < 3; k++) s += beta[k] * d[k][i * 3 + j] + gam[k * 3 + j] * d[i][9 + k] + gam[i * 3 + k] * d[j][9 + k];
        K.push(s / (2 * alpha));
      }
    }
    return { gam, K, alpha, beta };
  });
}

/** A hole of mass m at rest in isotropic coordinates with the static lapse: every field's rate is zero. */
export function isotropic(m: number, center: V3 = [0, 0, 0]): Data {
  return (x, y, z, out) => {
    const r = Math.hypot(x - center[0], y - center[1], z - center[2]);
    const psi = 1 + m / (2 * r);
    out[CHI] = psi ** -4 - 1;
    out[AL] = (1 - m / (2 * r)) / psi - 1;
  };
}

/** A puncture of mass m at the origin with the lapse collapsed in advance (alpha = psi^-2). */
export function puncture(m: number): Data {
  return (x, y, z, out) => {
    const r = Math.hypot(x, y, z);
    const psi = 1 + m / (2 * r);
    out[CHI] = psi ** -4 - 1;
    out[AL] = psi ** -2 - 1;
  };
}

/**
 * Brill-Lindquist data: any number of black holes at rest, psi = 1 + sum of m / (2 |x - x_a|),
 * with the lapse collapsed in advance (alpha = psi^-2). `shift`, if given, is a uniform shift
 * to start from: the gauge then carries the holes across the grid at minus that velocity.
 */
export function brillLindquist(holes: readonly { m: number; at: readonly [number, number, number] }[], shift: readonly [number, number, number] = [0, 0, 0]): Data {
  return (x, y, z, out) => {
    let psi = 1;
    for (const h of holes) psi += h.m / (2 * Math.hypot(x - h.at[0], y - h.at[1], z - h.at[2]));
    out[CHI] = psi ** -4 - 1;
    out[AL] = psi ** -2 - 1;
    out[BX] = shift[0];
    out[BX + 1] = shift[1];
    out[BX + 2] = shift[2];
  };
}

/** The gauge wave of the testbeds along x at time t: flat space in a wavy slicing, exact for harmonic slicing. */
export function gaugeWave(amp: number, d: number, t: number): Data {
  return (x, _y, _z, out) => {
    const ph = (2 * Math.PI * (x - t)) / d;
    const H = 1 - amp * Math.sin(ph);
    const Kxx = (-Math.PI * amp * Math.cos(ph)) / (d * Math.sqrt(H));
    const chi = H ** (-1 / 3);
    const tr = Kxx / H;
    out[CHI] = chi - 1;
    out[HXX] = chi * H - 1;
    out[HXX + 3] = chi - 1;
    out[HXX + 5] = chi - 1;
    out[KH] = tr;
    out[AXX] = chi * (Kxx - (H * tr) / 3);
    out[AXX + 3] = (-chi * tr) / 3;
    out[AXX + 5] = (-chi * tr) / 3;
    out[AL] = Math.sqrt(H) - 1;
    // Gamma~^x = -d_x gamma~^xx, with gamma~^xx = H^(-2/3).
    out[GX] = ((2 / 3) * H ** (-5 / 3) * (-amp * Math.cos(ph) * 2 * Math.PI)) / d;
  };
}

/** A weak plane gravitational wave along x at time t (lapse one, no shift): exact to first order in amp. */
export function linearWave(amp: number, d: number, t: number): Data {
  return (x, _y, _z, out) => {
    const ph = (2 * Math.PI * (x - t)) / d;
    const b = amp * Math.sin(ph);
    const db = (-2 * Math.PI * amp * Math.cos(ph)) / d; // d_t b
    out[HXX + 3] = b;
    out[HXX + 5] = -b;
    out[AXX + 3] = -0.5 * db;
    out[AXX + 5] = 0.5 * db;
  };
}

/** Flat space with every field given noise of the size the robust stability testbed asks for. */
export function noise(amp: number, seed = 1): Data {
  let s = seed >>> 0;
  const rand = () => {
    // mulberry32
    s = (s + 0x6d2b79f5) >>> 0;
    let t = s;
    t = Math.imul(t ^ (t >>> 15), t | 1);
    t ^= t + Math.imul(t ^ (t >>> 7), t | 61);
    return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
  };
  return (_x, _y, _z, out) => {
    for (let f = 0; f < NF; f++) out[f] = amp * (2 * rand() - 1);
    out[TH] = 0;
  };
}
