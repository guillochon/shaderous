// Water in a planet's air (AirSpec.moist; plans/planet-weather.md stage 9, docs/numerics.md section 33): vapor that
// the wind carries, rain with the heat it frees, evaporation and friction at the ground, and the mixing of the lowest kilometer or two: the
// "simple physics" of Reed & Jablonowski (2012). src/sphere/air/moist.wgsl is the same on the GPU.
//
// The heat that a layer holds is then cp times its virtual potential temperature, so that the dry equations carry moist air:
// T (1 + 0.608 q) = H Pi / cp, with q the share of vapor in the air's mass.
import { meanExner, type AirSpec } from './air';
import type { GlobeGrid } from './grid';

export interface AirMoist {
  /** The sea's temperature, K: `sea` at the equator, `poles` toward the poles, as a bell of `width` radians of latitude (0: even). */
  sea: number;
  poles: number;
  width: number;
  /** In place of those three: the temperature (K) of the sea at a point of the unit sphere, 0 on land. The ground's height then does not say which is land. */
  surface?: (x: number, y: number, z: number) => number;
  /** How hard land slows the wind of the lowest layer (its drag coefficient); left out, as the sea does. */
  rough?: number;
  /** The share of the wind that exchanges heat and vapor with the sea. */
  exchange: number;
  /** Whether the ground slows the wind and the lowest air mixes it (else AirSpec.drive's drag does). */
  friction: boolean;
  /** The least depth, m, whose turbulence mixes the lowest air: that of the lowest layer, where it is more. Eddies are not as thin as a layer may be. */
  deep: number;
  /** The length, m, of the sideways eddies that mix wind, heat and vapor along the layers where the wind changes from place to place (0: none). */
  sideways: number;
  /** The share of vapor each layer starts with, from the top, over a point of the unit sphere. */
  vapor: (x: number, y: number, z: number, out: Float64Array) => void;
  /** With `clouds`: the shares of cloud and of falling drops each layer starts with, two numbers a layer (left out: none). */
  drops?: (x: number, y: number, z: number, out: Float64Array) => void;
  /** Clouds and drops that the wind carries and that fall (src/sphere/drops.ts). Absent: what is over saturation reaches the ground at once. */
  clouds?: boolean;
  /** How fast the air cools, K a day, by the heat it radiates to space less the sunlight it takes in: evenly under 200 hPa, and not at all over 100. */
  cooling?: number;
  /** Gas constant, heat capacity (J/kg/K) and gravity (m/s^2). */
  R: number;
  cp: number;
  g: number;
}

/** What a planet's moist air takes: the mixing near the ground at least 600 m deep (for an exchange of 0.0011: the two are multiplied), and Smagorinsky's length. */
export const TURBULENCE = { deep: 600, sideways: 3000 };
/** A step of this height (m) between two cells' ground: across it the layers' heat and vapor hardly mix, since they lie at other heights. */
const SLOPE = 100;

export const VAPOR = { latent: 2.5e6, R: 461.5, at: 273.16, pressure: 610.78, lighter: 0.608 };
/** The days over which the rain shown is averaged. */
export const RAIN_DAYS = 0.125;
/** Ground higher than this (m) is land, and gives no vapor or heat. */
export const SHORE = 20;

/** The largest share of vapor in air at a pressure (Pa) and temperature (K). */
export const saturation = (p: number, T: number, R: number): number => ((R / VAPOR.R) * VAPOR.pressure / p) * Math.exp((-VAPOR.latent / VAPOR.R) * (1 / T - 1 / VAPOR.at));

export const seaTemperature = (m: AirMoist, z: number): number => m.poles + (m.sea - m.poles) * (m.width > 0 ? Math.exp(-0.5 * (Math.asin(Math.min(1, Math.max(-1, z))) / m.width) ** 2) : 1);

/** The length of the sideways mixing on the unit sphere. */
const sidewaysLength = (m: AirMoist, air: AirSpec) => (m.sideways * air.speed) / 86400 / air.radius;

/**
 * What the sideways mixing knows of the grid: for each cell its six neighbors (-1: none), what each side conducts (its length over the
 * distance between the two cells and the cell's area), and the share of heat and vapor that the ground's slope between them leaves to mix. 72 bytes a cell.
 */
export function aroundTable(g: GlobeGrid, ground: ArrayLike<number>, air: AirSpec): ArrayBuffer {
  const b = new ArrayBuffer(72 * g.cells);
  const [u, f] = [new Uint32Array(b), new Float32Array(b)];
  const C = g.center;
  for (let c = 0; c < g.cells; c++) {
    for (let j = 0; j < 6; j++) {
      const m = g.nbr[6 * c + j];
      u[18 * c + j] = m;
      if (m < 0) continue;
      f[18 * c + 6 + j] = g.length[g.cellEdge[6 * c + j]] / Math.hypot(C[3 * m] - C[3 * c], C[3 * m + 1] - C[3 * c + 1], C[3 * m + 2] - C[3 * c + 2]) / g.area[c];
      f[18 * c + 12 + j] = Math.exp(-(((ground[m] - ground[c]) / air.gravity / SLOPE) ** 2));
    }
  }
  return b;
}

/**
 * The sideways turbulent mixing of one layer over a step of `dt` days (Smagorinsky 1963): wind, heat and vapor spread with a
 * viscosity of the length squared times the rate at which the wind is deformed. src/sphere/air/mix_rate.wgsl and mix.wgsl are the same.
 */
export function mixSideways(g: GlobeGrid, grad: ArrayLike<number>, around: ArrayBuffer, m: AirMoist, air: AirSpec, u: Float64Array | Float32Array, h: Float64Array | Float32Array, q: Float64Array, dt: number, drops?: Float64Array) {
  const N = g.cells;
  const f = new Float32Array(around);
  const length2 = sidewaysLength(m, air) ** 2;
  const rate = new Float64Array(N);
  const v = (c: number, a: number) => u[4 * c + 1 + a] / u[4 * c];
  for (let c = 0; c < N; c++) {
    const G = new Float64Array(9);
    let most = 0;
    for (let j = 0; j < 6; j++) {
      const b = g.nbr[6 * c + j];
      if (b < 0) continue;
      most += f[18 * c + 6 + j];
      for (let i = 0; i < 3; i++) for (let a = 0; a < 3; a++) G[3 * i + a] += (v(b, i) - v(c, i)) * grad[18 * c + 3 * j + a];
    }
    const [x, y, z] = [g.center[3 * c], g.center[3 * c + 1], g.center[3 * c + 2]];
    const turn = x * (G[7] - G[5]) + y * (G[2] - G[6]) + z * (G[3] - G[1]);
    const open = G[0] + G[4] + G[8];
    const bend = Math.sqrt(Math.max(0, 2 * G.reduce((s, e) => s + e * e, 0) - turn * turn - open * open));
    rate[c] = Math.min(((length2 * bend) / air.radius) * dt, 0.5 / most);
  }
  const was = [Float64Array.from(u), Float64Array.from(h), Float64Array.from(q), Float64Array.from(drops ?? [])];
  for (let c = 0; c < N; c++) {
    const d = was[0][4 * c];
    for (let j = 0; j < 6; j++) {
      const b = g.nbr[6 * c + j];
      if (b < 0) continue;
      const w = f[18 * c + 6 + j] * 0.25 * (rate[c] + rate[b]) * (d + was[0][4 * b]);
      const s = (w * f[18 * c + 12 + j]) / d;
      for (let a = 1; a < 4; a++) u[4 * c + a] += w * (was[0][4 * b + a] / was[0][4 * b] - was[0][4 * c + a] / d);
      h[c] += s * (was[1][b] - was[1][c]);
      q[c] += s * (was[2][b] - was[2][c]);
      if (drops) for (let a = 0; a < 2; a++) drops[2 * c + a] += s * (was[3][2 * b + a] - was[3][2 * c + a]);
    }
  }
}

/** src/sphere/air/moist.wgsl Moist. */
export const MOIST_BYTES = 64;
export function moistUniform(m: AirMoist, air: AirSpec): ArrayBuffer {
  const b = new ArrayBuffer(MOIST_BYTES);
  new Float32Array(b).set([m.sea, m.poles, m.width, m.exchange, m.friction ? 1 : 0, air.speed, m.R, m.cp, m.g, SHORE, RAIN_DAYS, m.deep, sidewaysLength(m, air) ** 2, m.surface ? 1 : 0, m.rough ?? 0, m.cooling ?? 0]);
  return b;
}
/** The sea's temperature under each cell, 0 on land, where the water has a map of it (AirMoist.surface): the second half of the ground's buffer. */
export const surfaceTable = (m: AirMoist, g: GlobeGrid): Float32Array<ArrayBuffer> => Float32Array.from({ length: g.cells }, (_, c) => m.surface?.(g.center[3 * c], g.center[3 * c + 1], g.center[3 * c + 2]) ?? 0);

/** A column: masses and momenta (four a layer), heat, and vapor, from the top. */
export interface MoistColumn {
  u: Float64Array;
  h: Float64Array;
  q: Float64Array;
}

/** A step of `dt` days on a column over sea or land at sin(latitude) `z`; `warm` is the sea's temperature where a map gives it. Returns the rain, kg/m^2 (mm). */
export function moistColumn(c: MoistColumn, a: AirSpec, m: AirMoist, z: number, land: boolean, dt: number, warm?: number): number {
  const { u, h, q } = c;
  const K = h.length;
  const s = 86400 * dt;
  const T = new Float64Array(K);
  const pi = new Float64Array(K);
  const pm = new Float64Array(K);
  const top = new Float64Array(K + 1);
  let rain = 0;
  for (let k = 0; k < K; k++) {
    const d = u[4 * k];
    top[k + 1] = top[k] + d;
    pi[k] = meanExner(top[k], top[k + 1], a.kappa);
    pm[k] = 1e5 * (top[k] + 0.5 * d);
    T[k] = (h[k] * pi[k]) / a.cp / (1 + VAPOR.lighter * q[k]);
    if (m.cooling) T[k] -= m.cooling * dt * Math.min(1, Math.max(0, pm[k] / 1e4 - 1));
    const most = saturation(pm[k], T[k], m.R);
    if (!m.clouds && q[k] > most) {
      const x = (q[k] - most) / (1 + ((VAPOR.latent / m.cp) * VAPOR.latent * most) / (VAPOR.R * T[k] ** 2));
      T[k] += (VAPOR.latent / m.cp) * x;
      q[k] -= x;
      rain += (x * d * 1e5) / m.g;
    }
  }
  // The lowest layer and the ground. The middle's height over it:
  const b = K - 1;
  const virtual = (k: number) => T[k] * (1 + VAPOR.lighter * q[k]);
  const ps = 1e5 * top[K];
  const za = ((m.R / m.g) * virtual(b) * Math.log(top[K] / top[b])) / 2;
  const wind = Math.hypot(u[4 * b + 1], u[4 * b + 2], u[4 * b + 3]) / u[4 * b] / a.speed;
  const drag = !m.friction ? 0 : land && m.rough ? m.rough : wind < 20 ? 7e-4 + 6.5e-5 * wind : 2e-3;
  const v = new Float64Array(3 * K);
  for (let k = 0; k < K; k++) for (let i = 0; i < 3; i++) v[3 * k + i] = u[4 * k + 1 + i] / u[4 * k];
  for (let i = 0; i < 3; i++) v[3 * b + i] /= 1 + (drag * wind * s) / za;
  if (!land) {
    const w = (m.exchange * wind * s) / za;
    const sea = warm ?? seaTemperature(m, z);
    T[b] = (T[b] + w * sea) / (1 + w);
    q[b] = (q[b] + w * saturation(ps, sea, m.R)) / (1 + w);
  }
  // The mixing between neighbors, at the step's end: down the column to take each layer out of the next's equation, and back up.
  const th = T.map((t, k) => t / pi[k]);
  const e1 = new Float64Array(K);
  const e2 = new Float64Array(K);
  const joined = (k: number) => {
    // (Between layers k - 1 and k.)
    if (k < 1 || k >= K) return 0;
    const p = 1e5 * top[k];
    const near = p > 85000 ? 1 : Math.exp(-(((85000 - p) / 10000) ** 2));
    const rho = p / (m.R * 0.5 * (T[k - 1] * (1 + VAPOR.lighter * q0[k - 1]) + T[k] * (1 + VAPOR.lighter * q0[k])));
    return (near * wind * Math.max(za, m.deep) * s * (m.g * rho) ** 2) / (pm[k] - pm[k - 1]);
  };
  const q0 = q.slice();
  let up = 0;
  for (let k = 0; k < K; k++) {
    const down = joined(k + 1);
    const d = 1e5 * u[4 * k];
    const [e1a, e2a] = k ? [e1[k - 1], e2[k - 1]] : [0, 0];
    const n1 = d + drag * (down + up * (1 - e1a));
    const n2 = d + m.exchange * (down + up * (1 - e2a));
    for (let i = 0; i < 3; i++) v[3 * k + i] = (d * v[3 * k + i] + (k ? drag * up * v[3 * k - 3 + i] : 0)) / n1;
    th[k] = (d * th[k] + (k ? m.exchange * up * th[k - 1] : 0)) / n2;
    q[k] = (d * q[k] + (k ? m.exchange * up * q[k - 1] : 0)) / n2;
    e1[k] = (drag * down) / n1;
    e2[k] = (m.exchange * down) / n2;
    up = down;
  }
  for (let k = K - 1; k >= 0; k--) {
    if (k < K - 1) {
      for (let i = 0; i < 3; i++) v[3 * k + i] += e1[k] * v[3 * k + 3 + i];
      th[k] += e2[k] * th[k + 1];
      q[k] += e2[k] * q[k + 1];
    }
    for (let i = 0; i < 3; i++) u[4 * k + 1 + i] = u[4 * k] * v[3 * k + i];
    h[k] = a.cp * th[k] * (1 + VAPOR.lighter * q[k]);
  }
  return rain;
}
