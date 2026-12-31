// Clouds and falling rain in a planet's air (AirMoist.clouds; docs/numerics.md section 33), on the CPU: the reference for
// src/sphere/air/drops.wgsl. Two more shares of the air's mass go with the wind, as the vapor does: the cloud (droplets and ice too small to
// fall) and the drops (rain and snow, which fall). Vapor over saturation turns to cloud, cloud to drops, and drops evaporate in drier
// air under it. The rates are Kessler's for water, as Klemp & Wilhelmson (1978) give them, and for ice those of Khairoutdinov & Randall
// (2003), where the temperature alone says how much of the water is frozen. The heat of melting is left out.
import { meanExner, type AirSpec } from './air';
import { saturation, VAPOR, type AirMoist } from './moist';

/** Between these temperatures (K) the cloud goes from ice to water, and the drops from snow to rain. */
const CLOUD_ICE = [253.16, 273.16];
const SNOW = [271.16, 275.16];
/** The heat that melting takes, J/kg: here it only tells how much less vapor air holds over ice. */
const MELT = 3.34e5;
const between = (T: number, [a, b]: number[]) => Math.min(1, Math.max(0, (T - a) / (b - a)));

/** The largest share of vapor over a cloud at a pressure (Pa) and temperature (K): over water when warm, over ice when cold. */
export function cloudSaturation(p: number, T: number, R: number): number {
  const w = between(T, CLOUD_ICE);
  return saturation(p, T, R) * (w + (1 - w) * Math.exp((-MELT / VAPOR.R) * (1 / T - 1 / VAPOR.at)));
}
/** How fast drops fall (m/s): `x` kg of them in a cubic meter of air of density `rho`. */
export function fallSpeed(x: number, rho: number, T: number): number {
  const w = between(T, SNOW);
  return Math.sqrt(1.2 / rho) * (w * 36.34 * (1e-3 * x) ** 0.1364 + (1 - w) * 1.836 * x ** 0.0625);
}
/** The share of a cloud that drops sweep up in a second. */
export function sweep(qp: number, rho: number, T: number): number {
  const w = between(T, SNOW);
  const wet = between(T, CLOUD_ICE);
  return w * 2.2 * qp ** 0.875 + (1 - w) * 1.486 * (rho * qp) ** 0.8125 * Math.sqrt(1.2 / rho) * (wet + 0.1 * (1 - wet));
}
/** The share of the air's mass that evaporates from its drops in a second, where it holds `q` of the most, `qs`. */
export function evaporation(qp: number, q: number, qs: number, p: number, rho: number, T: number): number {
  if (!(qp > 0) || q >= qs) return 0;
  const w = between(T, SNOW);
  const x = rho * qp;
  const y = 1e-3 * x;
  const rain = ((1.6 + 124.9 * y ** 0.2046) * y ** 0.525 * (1 - q / qs)) / (2.55e8 / (p * qs) + 5.4e5) / (1e-3 * rho);
  // Snow: flakes of all sizes, each losing vapor by diffusion and the more the faster it falls.
  const L = VAPOR.latent + MELT;
  const l2 = Math.sqrt(x / 9.425e8);
  const hold = (L / (0.024 * T)) * (L / (VAPOR.R * T) - 1) + (VAPOR.R * T) / ((2.2 / p) * ((qs * p) / 0.622));
  const snow = ((1.885e7 * (1 - q / qs)) / (rho * hold)) * (0.65 * l2 + 0.44 * Math.sqrt((4.84 * rho) / 1.717e-5) * 1.457 * l2 ** 1.3125);
  return w * rain + (1 - w) * snow;
}

/** A column from the top: masses and momenta (four a layer), heat, vapor, and cloud and drops (two a layer). */
export interface DropsColumn {
  u: ArrayLike<number>;
  h: Float64Array;
  q: Float64Array;
  drops: Float64Array;
}

/** A step of `dt` days: cloud, rain and snow in a column. Returns what reaches the ground, kg/m^2 (mm). */
export function dropsColumn(c: DropsColumn, a: AirSpec, m: AirMoist, dt: number): number {
  const { u, h, q, drops } = c;
  const s = 86400 * dt;
  let p = 0;
  let falling = 0; // what the layer above lets fall in the step, as a mass in the layers' unit
  for (let k = 0; k < h.length; k++) {
    const d = u[4 * k];
    const pi = meanExner(p, p + d, a.kappa);
    const pm = 1e5 * (p + 0.5 * d);
    p += d;
    let v = q[k];
    let cloud = Math.max(0, drops[2 * k]);
    let drop = Math.max(0, drops[2 * k + 1]);
    let T = (h[k] * pi) / a.cp / (1 + VAPOR.lighter * v);
    const rho = pm / (m.R * T * (1 + VAPOR.lighter * v));
    // Cloud to drops: droplets that have grown large enough to fall, and those that the drops sweep up (at the step's end).
    const wet = between(T, CLOUD_ICE);
    const grown = 1e-3 * (Math.max(wet * cloud - 1e-3, 0) + Math.exp(0.025 * Math.min(T - 273.16, 0)) * Math.max((1 - wet) * cloud - 1e-4, 0));
    const x = cloud - Math.max(0, cloud - s * grown) / (1 + s * sweep(drop, rho, T));
    cloud -= x;
    drop += x + falling / d;
    // The fall, with the drops that are left at the step's end: at no length of step does more fall than there is.
    const part = (s * fallSpeed(rho * drop, rho, T) * rho * m.g) / (1e5 * d);
    falling = (drop * d * part) / (1 + part);
    drop /= 1 + part;
    // Vapor to cloud and back, and the drops' evaporation where no cloud is left.
    const most = cloudSaturation(pm, T, m.R);
    const slope = 1 + ((VAPOR.latent / m.cp) * (VAPOR.latent + (1 - wet) * MELT) * most) / (VAPOR.R * T * T);
    const over = (v - most) / slope;
    const e = Math.min(s * evaporation(drop, v, most, pm, rho, T), Math.max(-over - cloud, 0), drop);
    const n = Math.max(over, -cloud);
    v += e - n;
    T += (VAPOR.latent / m.cp) * (n - e);
    q[k] = v;
    drops[2 * k] = cloud + n;
    drops[2 * k + 1] = drop - e;
    h[k] = (a.cp * T * (1 + VAPOR.lighter * v)) / pi;
  }
  return (falling * 1e5) / m.g;
}

/** The share of cloud and drops around the top of the layer at `q`, whose neighbor above lies `N` before it (0: none): in units of gravity, how hard their weight pulls the air there down (rise.ts). */
export function dropsWeight(u: ArrayLike<number>, drops: ArrayLike<number>, q: number, N: number): number {
  const load = (j: number) => drops[2 * j] + drops[2 * j + 1];
  return N ? (u[4 * (q - N)] * load(q - N) + u[4 * q] * load(q)) / (u[4 * (q - N)] + u[4 * q]) : load(q);
}
