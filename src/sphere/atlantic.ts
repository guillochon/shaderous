// A weak round storm over the Atlantic in late summer (plans/planet-weather.md): the vortex of src/sphere/cyclone.ts in winds that
// carry it, over the Earth's land. Trade winds, westerlies, a high over the ocean and weak random eddies are each in balance with
// the pressure that goes with them, and the air is moister in some places than in others.
//
// The potential phi of those winds multiplies the pressure by exp(phi / (R T0)) at every height, so that the wind it
// takes goes only as the temperature there: strongest near the ground.
import { airLevels, airUnits, EARTH_AIR, type AirPlanet, type AirSpec } from './air';
import { saturation, TURBULENCE, VAPOR } from './moist';
import type { Heights } from './terrain';

export interface AtlanticSeed {
  /** The storm's place at the start, degrees; how far its pressure lies below the rest, hPa. */
  lon: number;
  lat: number;
  depth: number;
  /** The temperature of the sea at the equator, K. */
  sea: number;
}
const P0 = 101500; // the pressure at 14 degrees, Pa
const LAPSE = 0.007; // K/m
const TROPOPAUSE = 15000; // m
const DEEP = 7000; // m: over which the storm fades with height
const Q0 = 0.021;
const SIZE = 400; // km: the storm's
const TRADE = 4; // m/s to the west
const WEST = 10; // m/s to the east
/** The high over the ocean: its potential (m^2/s^2), its size (km) and its place. */
const HIGH = { phi: 450, size: 1600, lon: -60.5, lat: 36 };
/** The random eddies' potential, m^2/s^2. */
const EDDIES = 60;
/** The sea toward the poles, K, and the width of its bell in latitude, radians. */
const POLES = 292;
const WIDTH = 0.6;
const RAD = Math.PI / 180;
const bell = (x: number, c: number, w: number) => Math.exp(-(((x - c) / w) ** 2));

/** The same number between -1 and 1 for the same corner of a lattice. */
function hash(i: number, j: number, k: number, s: number): number {
  let h = Math.imul(i, 374761393) ^ Math.imul(j, 668265263) ^ Math.imul(k, 2147483647) ^ Math.imul(s + 707, 1274126177);
  h = Math.imul(h ^ (h >>> 13), 1274126177);
  h ^= h >>> 16;
  h = Math.imul(h, 2246822519);
  return ((h ^ (h >>> 13)) >>> 0) / 2147483648 - 1;
}
const smooth = (v: number) => v * v * v * (v * (6 * v - 15) + 10);
/** ... and smoothly between the corners. */
function lattice(x: number, y: number, z: number, s: number): number {
  const [i, j, k] = [Math.floor(x), Math.floor(y), Math.floor(z)];
  const [a, b, c] = [smooth(x - i), smooth(y - j), smooth(z - k)];
  let r = 0;
  for (let q = 0; q < 8; q++) {
    const [u, v, w] = [q & 1, (q >> 1) & 1, q >> 2];
    r += (u ? a : 1 - a) * (v ? b : 1 - b) * (w ? c : 1 - c) * hash(i + u, j + v, k + w, s);
  }
  return r;
}
// (The pattern is turned a little about the axis, to where its eddies let the storm pass between the Bahamas and Bermuda.)
const [TC, TS] = [Math.cos(3.5 * RAD), Math.sin(3.5 * RAD)];
/** Random smooth patches over the sphere, about 1 in size: octaves from `waves` a radius, each `fall` times the last. */
function patches(x: number, y: number, z: number, s: number, waves: number, octaves: number, fall: number): number {
  const [a, b] = [x * TC - y * TS, x * TS + y * TC];
  let [r, size, sum, f] = [0, 1, 0, waves];
  for (let q = 0; q < octaves; q++) {
    r += size * lattice(a * f + 31.7 * s, b * f + 17.3 * q, z * f + 5.1, s + 10 * q);
    sum += size * size;
    size *= fall;
    f *= 2.03;
  }
  return (2.6 * r) / Math.sqrt(sum);
}

export function atlantic(layers: number, o: AtlanticSeed, land: Heights | null, planet: AirPlanet = EARTH_AIR): AirSpec {
  const K = layers;
  const { R, g, radius, omega } = planet;
  const units = airUnits(planet);
  const { speed, gravity, kappa } = units;
  const sigma = airLevels(K);
  const T0 = 302.15 * (1 + VAPOR.lighter * Q0);
  const high = T0 - LAPSE * TROPOPAUSE;
  const n = g / (R * LAPSE);
  const cut = (high / T0) ** n;
  const dp = 100 * o.depth;
  const rp = 1000 * SIZE;
  const to = (lon: number, lat: number) => [Math.cos(lat * RAD) * Math.cos(lon * RAD), Math.cos(lat * RAD) * Math.sin(lon * RAD), Math.sin(lat * RAD)];
  const at = to(o.lon, o.lat);
  const top = to(HIGH.lon, HIGH.lat);
  const f0 = 2 * omega * at[2];
  // (On a planet of another size or spin than the Earth's the balance would take other pressures or winds: neither is let grow.)
  const spin = (omega * radius) / (EARTH_AIR.omega * EARTH_AIR.radius);
  const [winds, hills] = [Math.min(1, 1 / spin), Math.min(1, spin)];

  // The wind to the east at a latitude, and the potential in balance with it, from 14 degrees.
  const zonal = (l: number) => {
    const d = Math.abs(l) / RAD;
    return winds * (WEST * bell(d, 45, 11) - TRADE * bell(d, 14, 13));
  };
  const N = 4000;
  const table = new Float64Array(N + 1);
  const dl = Math.PI / 2 / N;
  for (let i = 0; i < N; i++) {
    const l = (i + 0.5) * dl;
    const u = zonal(l);
    table[i + 1] = table[i] - dl * radius * u * (2 * omega * Math.sin(l) + (u * Math.tan(l)) / radius);
  }
  const from = table[Math.round((14 / 90) * N)];
  const belts = (l: number) => {
    const f = Math.abs(l) / dl;
    const i = Math.min(N - 1, Math.floor(f));
    return table[i] + (f - i) * (table[i + 1] - table[i]) - from;
  };
  const km = (p: readonly number[], x: number, y: number, z: number) => (Math.acos(Math.min(1, x * p[0] + y * p[1] + z * p[2])) * radius) / 1000;
  // The high and the eddies, north of the equator and none near the storm.
  const weather = (x: number, y: number, z: number) => {
    if (z <= 0.02) return 0;
    const north = 1 - Math.exp(-((Math.asin(Math.min(1, z)) / RAD / 13) ** 4));
    const eddies = EDDIES * patches(x, y, z, 40, 6, 2, 0.4) * Math.min(1, (z / 0.42) ** 2) * (1 - Math.exp(-((km(at, x, y, z) / 1100) ** 4)));
    return hills * north * (HIGH.phi * Math.exp(-0.5 * (km(top, x, y, z) / HIGH.size) ** 2) + eddies);
  };
  const steering = (x: number, y: number, z: number) => {
    const c = Math.max(Math.hypot(x, y), 1e-9);
    const l = Math.asin(Math.max(-1, Math.min(1, z)));
    const E = [-y / c, x / c, 0];
    const Y = [(-z * x) / c, (-z * y) / c, c];
    const e = 1e-4;
    const beside = (V: number[], s: number) => {
      const q = [x + s * V[0], y + s * V[1], z + s * V[2]];
      const h = Math.hypot(q[0], q[1], q[2]);
      return weather(q[0] / h, q[1] / h, q[2] / h);
    };
    let [east, north] = [zonal(l), 0];
    const h = weather(x, y, z);
    if (Math.abs(h) > 1e-6) {
      const k = 1 / (2 * e * radius * 2 * omega * z);
      east -= k * (beside(Y, e) - beside(Y, -e));
      north += k * (beside(E, e) - beside(E, -e));
    }
    return { phi: belts(l) + h, v: [0, 1, 2].map((i) => east * E[i] + north * Y[i]) };
  };

  // The storm's own column (src/sphere/cyclone.ts), under the pressure Pe around it and with a share s of its depth.
  const virtual = (z: number) => T0 - LAPSE * Math.min(z, TROPOPAUSE);
  const height = (p: number, Pe: number, s: number) => {
    const pt = Pe * cut;
    if (p <= pt) return TROPOPAUSE + ((R * high) / g) * Math.log(pt / p);
    let z = (T0 / LAPSE) * (1 - (p / Pe) ** (1 / n));
    if (dp * s < 1e-2) return z;
    for (let i = 0; i < 20; i++) {
      const e = Math.exp(-((z / DEEP) ** 2));
      const a = Pe - dp * s * e;
      const d = (Math.log(a) + n * Math.log(virtual(z) / T0) - Math.log(p)) / ((dp * s * e * 2 * z) / (DEEP * DEEP * a) - g / (R * virtual(z)));
      z -= d;
      if (Math.abs(d) < 1e-4) break;
    }
    return z;
  };
  const wind = (z: number, r: number, s: number, Pe: number) => {
    if (z > TROPOPAUSE || dp * s < 1e-2 || r <= 0) return 0;
    const RT = R * virtual(z);
    const x = (1.5 * (r / rp) ** 1.5 * RT) / (1 + (2 * z * RT) / (g * DEEP * DEEP) - (Pe / (dp * s)) * Math.exp((z / DEEP) ** 2));
    const half = 0.5 * f0 * r;
    return -half + Math.sqrt(Math.max(half * half - x, 0));
  };
  const column = (x: number, y: number, z: number, ground: number) => {
    const c = [at[1] * z - at[2] * y, at[2] * x - at[0] * z, at[0] * y - at[1] * x];
    const len = Math.hypot(c[0], c[1], c[2]);
    const r = radius * Math.atan2(len, x * at[0] + y * at[1] + z * at[2]);
    const s = Math.exp(-((r / rp) ** 1.5));
    const w = steering(x, y, z);
    const Pe = P0 * Math.exp(w.phi / (R * T0));
    return { c, len, r, s, v: w.v, Pe, ps: ((Pe - dp * s * Math.exp(-((ground / DEEP) ** 2))) * (virtual(ground) / T0) ** n) / 1e5 };
  };
  const face = new Float64Array(K + 1);
  return {
    ...units, layers,
    init: {
      ...(land ? { ground: (x: number, y: number, z: number) => gravity * land(x, y, z), smooth: 1 } : {}),
      sample: (x, y, z, out, ground = 0) => {
        const low = ground / gravity;
        const { c, len, r, s, v, Pe, ps } = column(x, y, z, low);
        face[0] = Infinity;
        for (let k = 1; k < K; k++) face[k] = height(1e5 * sigma[k] * ps, Pe, s);
        face[K] = low;
        for (let k = 0; k < K; k++) {
          const [a, b] = [ps * sigma[k], ps * sigma[k + 1]];
          const d = b - a;
          const m = height(0.5e5 * (a + b), Pe, s);
          const around = wind(m, r, s, Pe) / Math.max(len, 1e-12);
          const t = virtual(m) / T0;
          out[5 * k] = d;
          for (let i = 0; i < 3; i++) out[5 * k + 1 + i] = d * speed * (around * c[i] + t * v[i]);
          out[5 * k + 4] = d * (k ? (gravity * (face[k] - face[k + 1])) / (b ** kappa - a ** kappa) : (units.cp * high) / ((1 - kappa) * b ** kappa));
        }
      },
    },
    moist: {
      sea: o.sea, poles: Math.min(POLES, o.sea), width: WIDTH, exchange: 1.1e-3, friction: true, ...TURBULENCE, R, cp: planet.cp, g,
      vapor: (x, y, z, out) => {
        const { r, s, Pe, ps } = column(x, y, z, land ? land(x, y, z) : 0);
        const lat = Math.asin(Math.max(-1, Math.min(1, z))) / RAD;
        // Patches of moister and drier air at three heights, none in the storm; moister near the equator and in middle latitudes, and drier under the high between.
        const far = 1 - Math.exp(-((r / 650000) ** 2));
        const belt = 0.16 * bell(lat, 7, 7) + 0.12 * bell(lat, 43, 9) - 0.1 * bell(lat, 26, 9);
        const low = 0.09 * patches(x, y, z, 3, 5, 6, 0.75) + 0.4 * belt;
        const mid = 0.3 * patches(x, y, z, 2, 4.5, 6, 0.7) + 0.1 + belt;
        const upper = 0.42 * patches(x, y, z, 1, 4, 6, 0.65) + 0.3 + belt;
        for (let k = 0; k < K; k++) {
          const p = 0.5e5 * ps * (sigma[k] + sigma[k + 1]);
          const h = height(p, Pe, s);
          const q = h > TROPOPAUSE ? 1e-11 : Q0 * Math.exp(-h / 3000 - (h / 8000) ** 2);
          out[k] = q;
          if (h >= 14500) continue;
          const most = saturation(p, virtual(h) / (1 + VAPOR.lighter * q), R);
          const share = q / most + far * (bell(h, 1400, 900) * low + bell(h, 4800, 2200) * mid + bell(h, 10500, 3000) * upper);
          out[k] = most * Math.max(0.05, Math.min(0.99, share));
        }
      },
    },
  };
}
