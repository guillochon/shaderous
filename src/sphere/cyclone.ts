// A weak round storm over a warm sea, the start of a hurricane (plans/planet-weather.md stage 9): the analytic vortex of Reed &
// Jablonowski (2011) in the balance of its winds, over air at rest with the temperature and moisture of the tropics.
import { airLevels, airUnits, EARTH_AIR, type AirPlanet, type AirSpec } from './air';
import { TURBULENCE, VAPOR, type AirMoist } from './moist';

export interface CycloneSeed {
  /** How far the pressure at the center lies below the rest, hPa, and the storm's size, km. */
  depth?: number;
  size?: number;
  /** The temperature of the sea, K. */
  sea?: number;
  /** Degrees. */
  lat?: number;
  lon?: number;
}
const P0 = 101500; // the pressure around the storm, Pa
const LAPSE = 0.007; // K/m
const TROPOPAUSE = 15000; // m
const DEEP = 7000; // m: over which the storm fades with height
const Q0 = 0.021;

export function cyclone(layers: number, o: CycloneSeed = {}, planet: AirPlanet = EARTH_AIR): AirSpec {
  const { depth = 11.15, size = 282, sea = 302.15, lat = 10, lon = 50 } = o;
  const { R, g, radius, omega } = planet;
  const units = airUnits(planet);
  const { speed, gravity, kappa } = units;
  const dp = 100 * depth;
  const rp = 1000 * size;
  const T0 = sea * (1 + VAPOR.lighter * Q0);
  const high = T0 - LAPSE * TROPOPAUSE;
  const n = g / (R * LAPSE);
  const pTop = P0 * (high / T0) ** n;
  const at = [Math.cos((lat * Math.PI) / 180) * Math.cos((lon * Math.PI) / 180), Math.cos((lat * Math.PI) / 180) * Math.sin((lon * Math.PI) / 180), Math.sin((lat * Math.PI) / 180)];
  const f = 2 * omega * at[2];
  const share = (r: number) => Math.exp(-((r / rp) ** 1.5));
  const virtual = (z: number) => T0 - LAPSE * Math.min(z, TROPOPAUSE);
  // ln p at a height, r from the center, and what the storm's part of it is.
  const height = (p: number, s: number) => {
    if (p <= pTop) return TROPOPAUSE + ((R * high) / g) * Math.log(pTop / p);
    let z = (T0 / LAPSE) * (1 - (p / P0) ** (1 / n));
    if (dp * s < 1e-3) return z;
    for (let i = 0; i < 20; i++) {
      const e = Math.exp(-((z / DEEP) ** 2));
      const a = P0 - dp * s * e;
      const x = Math.log(a) + n * Math.log(virtual(z) / T0) - Math.log(p);
      const d = x / ((dp * s * e * 2 * z) / (DEEP * DEEP * a) - g / (R * virtual(z)));
      z -= d;
      if (Math.abs(d) < 1e-6) break;
    }
    return z;
  };
  const wind = (z: number, r: number, s: number) => {
    if (z > TROPOPAUSE || dp * s < 1e-6 || r <= 0) return 0;
    const RT = R * virtual(z);
    const x = (1.5 * (r / rp) ** 1.5 * RT) / (1 + (2 * z * RT) / (g * DEEP * DEEP) - (P0 / (dp * s)) * Math.exp((z / DEEP) ** 2));
    const half = 0.5 * f * r;
    return -half + Math.sign(f || 1) * Math.sqrt(Math.max(half * half - x, 0));
  };
  const moist = (z: number) => (z > TROPOPAUSE ? 1e-11 : Q0 * Math.exp(-z / 3000 - (z / 8000) ** 2));
  const sigma = airLevels(layers);
  // The heights of the layers' surfaces and middles for a share of the storm: far from it they are all the same.
  const level = (s: number) => {
    const ps = (P0 - dp * s) / 1e5;
    const face = Array.from(sigma, (x) => (x > 0 ? height(1e5 * x * ps, s) : Infinity));
    face[layers] = 0;
    return { ps, face, mid: Array.from({ length: layers }, (_, k) => height(0.5e5 * ps * (sigma[k] + sigma[k + 1]), s)) };
  };
  const calm = level(0);
  const from = (x: number, y: number, z: number) => {
    const r = radius * Math.atan2(Math.hypot(at[1] * z - at[2] * y, at[2] * x - at[0] * z, at[0] * y - at[1] * x), x * at[0] + y * at[1] + z * at[2]);
    const s = share(r);
    return { r, s, l: dp * s < 1e-3 ? calm : level(s) };
  };
  return {
    ...units, layers,
    init: {
      sample: (x, y, z, out) => {
        const { r, s, l } = from(x, y, z);
        const c = [at[1] * z - at[2] * y, at[2] * x - at[0] * z, at[0] * y - at[1] * x];
        const len = Math.max(Math.hypot(c[0], c[1], c[2]), 1e-12);
        for (let k = 0; k < layers; k++) {
          const [a, b] = [l.ps * sigma[k], l.ps * sigma[k + 1]];
          const d = b - a;
          const v = (d * speed * wind(l.mid[k], r, s)) / len;
          out[5 * k] = d;
          for (let i = 0; i < 3; i++) out[5 * k + 1 + i] = v * c[i];
          // (The heat that puts the layer's surfaces at their heights; the top one's from its even temperature.)
          out[5 * k + 4] = d * (k ? (gravity * (l.face[k] - l.face[k + 1])) / (b ** kappa - a ** kappa) : (units.cp * high) / ((1 - kappa) * b ** kappa));
        }
      },
    },
    moist: { ...tropics(planet, sea), vapor: (x, y, z, out) => { const { l } = from(x, y, z); for (let k = 0; k < layers; k++) out[k] = moist(l.mid[k]); } },
  };
}

/** The exchange with an even warm sea of Reed & Jablonowski (2012). */
const tropics = (p: AirPlanet, sea: number): Omit<AirMoist, 'vapor'> => ({ sea, poles: sea, width: 0, exchange: 1.1e-3, friction: true, ...TURBULENCE, R: p.R, cp: p.cp, g: p.g });
