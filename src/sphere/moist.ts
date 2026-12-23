// Water in a planet's air (AirSpec.moist; plans/planet-weather.md stage 9, docs/numerics.md section 33): vapor that
// the wind carries, rain with the heat it frees, evaporation and friction at the ground, and the mixing of the lowest kilometer or two: the
// "simple physics" of Reed & Jablonowski (2012). src/sphere/air/moist.wgsl is the same on the GPU.
//
// The heat that a layer holds is then cp times its virtual potential temperature, so that the dry equations carry moist air:
// T (1 + 0.608 q) = H Pi / cp, with q the share of vapor in the air's mass.
import { meanExner, type AirSpec } from './air';

export interface AirMoist {
  /** The sea's temperature, K: `sea` at the equator, `poles` toward the poles, as a bell of `width` radians of latitude (0: even). */
  sea: number;
  poles: number;
  width: number;
  /** The share of the wind that exchanges heat and vapor with the sea. */
  exchange: number;
  /** Whether the ground slows the wind and the lowest air mixes it (else AirSpec.drive's drag does). */
  friction: boolean;
  /** The share of vapor each layer starts with, from the top, over a point of the unit sphere. */
  vapor: (x: number, y: number, z: number, out: Float64Array) => void;
  /** Gas constant, heat capacity (J/kg/K) and gravity (m/s^2). */
  R: number;
  cp: number;
  g: number;
}

export const VAPOR = { latent: 2.5e6, R: 461.5, at: 273.16, pressure: 610.78, lighter: 0.608 };
/** The days over which the rain shown is averaged. */
export const RAIN_DAYS = 0.125;
/** Ground higher than this (m) is land, and gives no vapor or heat. */
export const SHORE = 20;

/** The largest share of vapor in air at a pressure (Pa) and temperature (K). */
export const saturation = (p: number, T: number, R: number): number => ((R / VAPOR.R) * VAPOR.pressure / p) * Math.exp((-VAPOR.latent / VAPOR.R) * (1 / T - 1 / VAPOR.at));

export const seaTemperature = (m: AirMoist, z: number): number => m.poles + (m.sea - m.poles) * (m.width > 0 ? Math.exp(-0.5 * (Math.asin(Math.min(1, Math.max(-1, z))) / m.width) ** 2) : 1);

/** src/sphere/air/moist.wgsl Moist. */
export function moistUniform(m: AirMoist, air: AirSpec): ArrayBuffer {
  const b = new ArrayBuffer(48);
  new Float32Array(b).set([m.sea, m.poles, m.width, m.exchange, m.friction ? 1 : 0, air.speed, m.R, m.cp, m.g, SHORE, RAIN_DAYS, 0]);
  return b;
}

/** A column: masses and momenta (four a layer), heat, and vapor, from the top. */
export interface MoistColumn {
  u: Float64Array;
  h: Float64Array;
  q: Float64Array;
}

/** A step of `dt` days on a column over sea or land at sin(latitude) `z`. Returns the rain, kg/m^2 (mm). */
export function moistColumn(c: MoistColumn, a: AirSpec, m: AirMoist, z: number, land: boolean, dt: number): number {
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
    const most = saturation(pm[k], T[k], m.R);
    if (q[k] > most) {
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
  const drag = m.friction ? (wind < 20 ? 7e-4 + 6.5e-5 * wind : 2e-3) : 0;
  const v = new Float64Array(3 * K);
  for (let k = 0; k < K; k++) for (let i = 0; i < 3; i++) v[3 * k + i] = u[4 * k + 1 + i] / u[4 * k];
  for (let i = 0; i < 3; i++) v[3 * b + i] /= 1 + (drag * wind * s) / za;
  if (!land) {
    const w = (m.exchange * wind * s) / za;
    const sea = seaTemperature(m, z);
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
    return (near * wind * za * s * (m.g * rho) ** 2) / (pm[k] - pm[k - 1]);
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
