// The real weather as a starting state (the flow 'forecast'; docs/numerics.md section 33): NOAA's analysis (src/sphere/gfs.ts), and where asked its finer one
// around the place with the clouds and rain that are in the air (src/sphere/hrrr.ts), put on the
// run's cells and layers, over the Earth's land (at every 2 km or so around the place, src/sphere/near_land.ts, and every 10 minutes of arc elsewhere) and a sea as warm as the analysis has it.
import { airLevels, airUnits, EARTH_AIR, meanExner, type AirPlanet, type AirSpec } from './air';
import { earthMap, heightOf, type EarthMap } from './earth_map';
import { GFS_LEVELS, loadWeather, weatherKey, type Packed, type Weather } from './gfs';
import { HRRR_LEVELS, inRegion, loadRegion, type Region } from './hrrr';
import { loadNearLand, type NearLand } from './near_land';
import { saturation, SHORE, TURBULENCE, VAPOR } from './moist';

export interface ForecastStart {
  zoomLat?: number;
  zoomLon?: number;
  back?: number;
  cycle?: string;
  coarse?: boolean;
  regional?: boolean;
}
interface Ready {
  key: string;
  weather: Weather;
  map: EarthMap;
  near: NearLand | null;
  /** The finer analysis around the place, where asked for and there. */
  region?: Region | null;
  /** The surface's temperature with that of the sea carried on under the land. */
  sea: Float32Array;
}
let ready: Ready | null = null;

const readyKey = (o: ForecastStart) => weatherKey(o) + (o.regional ? ` regional ${o.zoomLon ?? 0} ${o.zoomLat ?? 0}` : '');
/** Fetch what a forecast starts from: to be done before its air is asked for (forecastAir). */
export async function prepareForecast(o: ForecastStart, progress?: (share: number) => void): Promise<void> {
  const half = o.regional ? 0.5 : 1;
  const [weather, map, near] = await Promise.all([loadWeather(o, (s) => progress?.(half * s)), earthMap('globe'), loadNearLand(o.zoomLon ?? 0, o.zoomLat ?? 0)]);
  const region = o.regional ? await loadRegion(weather.time, o.zoomLon ?? 0, o.zoomLat ?? 0, (s) => progress?.(half + half * s)) : null;
  ready = { key: readyKey(o), weather, map, near, region, sea: ready?.weather === weather ? ready.sea : seaUnderLand(weather) };
}
/** The time a prepared forecast starts at; null if it is not there yet. */
export const forecastTime = (o: ForecastStart): Date | null => (ready?.key === readyKey(o) ? ready.weather.time : null);

/** The sea's temperature, spread into the land from the shores, so that a coast that lies elsewhere in the run finds a sea. */
export function seaUnderLand(w: Pick<Weather, 'nx' | 'ny' | 'surface' | 'land'>): Float32Array {
  const { nx: NX, ny: NY } = w;
  const out = w.surface.slice();
  let known = Uint8Array.from(w.land, (l) => (l < 0.5 ? 1 : 0));
  for (let pass = 0; pass < NX / 60; pass++) {
    const next = known.slice();
    for (let j = 0; j < NY; j++)
      for (let i = 0; i < NX; i++) {
        if (known[NX * j + i]) continue;
        let [s, n] = [0, 0];
        for (const [a, b] of [[-1, 0], [1, 0], [0, -1], [0, 1]]) {
          const q = NX * Math.min(NY - 1, Math.max(0, j + b)) + ((i + a + NX) % NX);
          if (known[q]) { s += out[q]; n++; }
        }
        if (n) { out[NX * j + i] = s / n; next[NX * j + i] = 1; }
      }
    known = next;
  }
  return out;
}

/** K/m: how the air cools with height between the analysis's ground and the run's, and under the lowest pressure. */
const LAPSE = 0.0065;
/** How hard land slows the wind 75 m up, where the lowest layer's middle is: (0.4 / ln(75 / z0))^2 over ground of trees, low hills and houses, z0 = 0.4 m. */
const ROUGH = 5.8e-3;

/**
 * The air of a forecast. Its winds are the analysis's as they are; its heights follow from the temperatures and the pressure
 * at the ground, as they do in the analysis. Without the weather (a preview in the setup dialog before a run has fetched it) it is still, standard air.
 */
export function forecastAir(layers: number, o: ForecastStart, relief: number, planet: AirPlanet = EARTH_AIR): AirSpec {
  return weatherAir(layers, ready?.key === readyKey(o) ? ready : null, relief, planet);
}

export function weatherAir(layers: number, of: Omit<Ready, 'key'> | null, relief: number, planet: AirPlanet = EARTH_AIR): AirSpec {
  const K = layers;
  const { R, g, cp } = planet;
  const units = airUnits(planet);
  const { speed, gravity, kappa } = units;
  const sigma = airLevels(K);
  const region = of?.region ?? null;
  // The pressures (Pa) a column is taken at, from the top: the global analysis's, and the finer one's among them.
  const P = [...new Set<number>([...GFS_LEVELS, ...(region ? HRRR_LEVELS : [])])].sort((a, b) => a - b).map((p) => 100 * p);
  const LNP = P.map(Math.log);
  const L = P.length;
  const [NX, NY] = of ? [of.weather.nx, of.weather.ny] : [4, 3];

  // The four points of a grid around a place, and their weights.
  const at = new Int32Array(4);
  const by = new Float64Array(4);
  const around = (x: number, y: number, z: number) => {
    const f = (0.5 - Math.asin(Math.max(-1, Math.min(1, z))) / Math.PI) * (NY - 1);
    const e = ((Math.atan2(y, x) / (2 * Math.PI) + 1) % 1) * NX;
    const j = Math.min(NY - 2, Math.floor(f));
    const i = Math.floor(e) % NX;
    const [s, t] = [f - j, e - Math.floor(e)];
    at.set([NX * j + i, NX * j + ((i + 1) % NX), NX * (j + 1) + i, NX * (j + 1) + ((i + 1) % NX)]);
    by.set([(1 - s) * (1 - t), (1 - s) * t, s * (1 - t), s * t]);
  };
  const look = (a: Float32Array) => by[0] * a[at[0]] + by[1] * a[at[1]] + by[2] * a[at[2]] + by[3] * a[at[3]];

  const unpack = (a: Packed) => a.low + a.step * (by[0] * a.code[at[0]] + by[1] * a.code[at[1]] + by[2] * a.code[at[2]] + by[3] * a.code[at[3]]);

  /** The land's own height, m: 0 at sea. */
  const height = (x: number, y: number, z: number): number => {
    if (!of) return 0;
    const [h, share] = of.near?.at((Math.atan2(y, x) * 180) / Math.PI, (Math.asin(Math.max(-1, Math.min(1, z))) * 180) / Math.PI) ?? [0, 0];
    return share * Math.max(0, h) + (share < 1 ? (1 - share) * coarse(x, y, z, of.map) : 0);
  };
  const coarse = (x: number, y: number, z: number, map: EarthMap): number => {
    const { code, width, height: rows, step, lon, lat } = map;
    const f = Math.min(rows - 1.001, Math.max(0, ((Math.asin(Math.max(-1, Math.min(1, z))) * 180) / Math.PI - lat) / step));
    const e = ((Math.atan2(y, x) * 180) / Math.PI - lon) / step;
    const [j, i] = [Math.floor(f), Math.floor(e)];
    const [s, t] = [f - j, e - i];
    const h = (b: number, a: number) => Math.max(0, heightOf(code[width * b + ((a + width) % width)]));
    return (1 - s) * ((1 - t) * h(j, i) + t * h(j, i + 1)) + s * ((1 - t) * h(j + 1, i) + t * h(j + 1, i + 1));
  };
  const land = (x: number, y: number, z: number) => relief * height(x, y, z);

  // The column over a place: temperature, vapor and wind at each pressure of the analysis, and the pressure (Pa) at a height of the ground.
  const [cT, cq, cu, cv, cc, cf] = [0, 1, 2, 3, 4, 5].map(() => new Float64Array(L)); // (the last two: cloud, and what falls)
  const was = new Float64Array(4 * L);
  /** Between which of an analysis's levels each of P lies, and how far in ln p; -1 over its top one. */
  const among = (levels: readonly number[]) => LNP.map((l): [number, number] => {
    let a = levels.length - 1;
    while (a >= 0 && Math.log(100 * levels[a]) > l + 1e-9) a--;
    if (a < 0 || a === levels.length - 1) return [a, 0];
    const f = (l - Math.log(100 * levels[a])) / Math.log(levels[a + 1] / levels[a]);
    return [a, f < 1e-9 ? 0 : f];
  });
  const [GFS_AT, HRRR_AT] = [among(GFS_LEVELS), among(HRRR_LEVELS)];
  const column = (x: number, y: number, z: number, low: number, wind: boolean): number => {
    if (!of) {
      for (let k = 0; k < L; k++) {
        cT[k] = Math.max(216.65, 288.15 * (P[k] / 101325) ** ((R * LAPSE) / g));
        cq[k] = 0.4 * saturation(P[k], cT[k], R);
        cu[k] = cv[k] = 0;
      }
      return 101325 * (1 - (LAPSE * low) / 288.15) ** (g / (R * LAPSE));
    }
    const w = of.weather;
    around(x, y, z);
    for (let k = 0; k < L; k++) {
      const [a, f] = GFS_AT[k];
      const get = (field: Packed[]) => (f ? (1 - f) * unpack(field[a]) + f * unpack(field[a + 1]) : unpack(field[a]));
      cT[k] = get(w.T);
      cq[k] = Math.max(1e-9, get(w.q));
      if (wind) { cu[k] = get(w.u); cv[k] = get(w.v); }
    }
    // The pressure at the run's ground, from that at the analysis's.
    const under = (ps: number, ground: number) => {
      const rise = low - ground;
      const [T, q] = [read(cT, ps, true), read(cq, ps)];
      return ps * Math.exp((-g * rise) / (R * (T - 0.5 * LAPSE * rise) * (1 + VAPOR.lighter * q)));
    };
    const ps = under(look(w.ps), look(w.ground));
    if (!region) return ps;
    cc.fill(0);
    cf.fill(0);
    const { share, cos, sin } = inRegion(region, (Math.atan2(y, x) * 180) / Math.PI, (Math.asin(Math.max(-1, Math.min(1, z))) * 180) / Math.PI, at, by);
    if (!share) return ps;
    // The finer analysis's column (over its top level, the global one's), then both by their shares.
    [cT, cq, cu, cv].forEach((c, i) => was.set(c, L * i));
    for (let k = 0; k < L; k++) {
      const [a, f] = HRRR_AT[k];
      if (a < 0) continue;
      const get = (field: Packed[]) => (f ? (1 - f) * unpack(field[a]) + f * unpack(field[a + 1]) : unpack(field[a]));
      cT[k] = get(region.T);
      cq[k] = Math.max(1e-9, get(region.q));
      if (wind) {
        const [u, v] = [get(region.u), get(region.v)];
        cu[k] = cos * u + sin * v;
        cv[k] = cos * v - sin * u;
      }
      cc[k] = share * get(region.cloud);
      cf[k] = share * get(region.falling);
    }
    const fine = under(look(region.ps), look(region.ground));
    if (share < 1) [cT, cq, cu, cv].forEach((c, i) => { for (let k = 0; k < L; k++) c[k] = share * c[k] + (1 - share) * was[L * i + k]; });
    return ps ** (1 - share) * fine ** share;
  };
  /** A column's value at a pressure: straight between the levels in ln p, even past the ends but for the temperature under the lowest. */
  const read = (c: Float64Array, p: number, cools = false): number => {
    if (p <= P[0]) return c[0];
    if (p >= P[L - 1]) return cools ? c[L - 1] * (p / P[L - 1]) ** ((R * LAPSE) / g) : c[L - 1];
    let k = 1;
    while (P[k] < p) k++;
    const f = (Math.log(p) - LNP[k - 1]) / (LNP[k] - LNP[k - 1]);
    return c[k - 1] + f * (c[k] - c[k - 1]);
  };
  // Two points in each layer, a mean good to the third order: their shares of the ground's pressure, and ln of those.
  const HALF = Float64Array.from({ length: 2 * K }, (_, i) => sigma[i >> 1] + (0.5 + (i & 1 ? 1 : -1) * Math.sqrt(1 / 12)) * (sigma[(i >> 1) + 1] - sigma[i >> 1]));
  const lnHalf = HALF.map(Math.log);
  /** The column at each of them, for a pressure (Pa) at the ground: between which levels, and how far. */
  const [hT, hq, hu, hv, hc, hf] = [0, 1, 2, 3, 4, 5].map(() => new Float64Array(2 * K));
  const halves = (ps: number, wind: boolean) => {
    const l0 = Math.log(ps);
    let k = 1;
    for (let i = 0; i < 2 * K; i++) {
      const l = l0 + lnHalf[i];
      while (k < L - 1 && LNP[k] < l) k++;
      const f = Math.max(0, Math.min(1, (l - LNP[k - 1]) / (LNP[k] - LNP[k - 1])));
      hT[i] = cT[k - 1] + f * (cT[k] - cT[k - 1]);
      if (l > LNP[L - 1]) hT[i] *= Math.exp((l - LNP[L - 1]) * ((R * LAPSE) / g));
      if (region) {
        hc[i] = cc[k - 1] + f * (cc[k] - cc[k - 1]);
        hf[i] = cf[k - 1] + f * (cf[k] - cf[k - 1]);
      }
      // (No more vapor than the air there holds: what is over would rain out at once. In a cloud, all that it holds.)
      hq[i] = Math.min(cq[k - 1] + f * (cq[k] - cq[k - 1]), (hc[i] > 1e-6 ? 1 : 0.995) * saturation(ps * HALF[i], hT[i], R));
      if (wind) {
        hu[i] = cu[k - 1] + f * (cu[k] - cu[k - 1]);
        hv[i] = cv[k - 1] + f * (cv[k] - cv[k - 1]);
      }
    }
  };

  return {
    ...units, layers,
    init: {
      ...(of && relief > 0 ? { ground: (x: number, y: number, z: number) => gravity * land(x, y, z), smooth: 1, even: Math.PI / (NY - 1) } : {}),
      sample: (x, y, z, out, ground = 0) => {
        const ps = column(x, y, z, ground / gravity, true) / 1e5;
        const c = Math.max(Math.hypot(x, y), 1e-12);
        halves(1e5 * ps, true);
        for (let k = 0; k < K; k++) {
          const [a, b] = [ps * sigma[k], ps * sigma[k + 1]];
          const [i, j] = [2 * k, 2 * k + 1];
          const T = 0.5 * (hT[i] * (1 + VAPOR.lighter * hq[i]) + hT[j] * (1 + VAPOR.lighter * hq[j]));
          const [u, v] = [0.5 * (hu[i] + hu[j]), 0.5 * (hv[i] + hv[j])];
          const d = b - a;
          out[5 * k] = d;
          out[5 * k + 1] = d * speed * ((-u * y - v * z * x) / c);
          out[5 * k + 2] = d * speed * ((u * x - v * z * y) / c);
          out[5 * k + 3] = d * speed * v * c;
          out[5 * k + 4] = (d * units.cp * T) / meanExner(a, b, kappa);
        }
      },
    },
    moist: {
      sea: 288.15, poles: 288.15, width: 0, exchange: 1.1e-3, friction: true, ...TURBULENCE, rough: ROUGH, R, cp, g,
      surface: (x, y, z) => {
        if (!of) return 0;
        around(x, y, z);
        // (Valleys under the sea's level, as the Imperial Valley, are land in the analysis. The coarse map's land is 20 m high at the least.)
        const near = (of.near?.at((Math.atan2(y, x) * 180) / Math.PI, (Math.asin(Math.max(-1, Math.min(1, z))) * 180) / Math.PI)[1] ?? 0) > 0.5;
        if (height(x, y, z) > (near ? 0 : 0.5 * SHORE) || look(of.weather.land) > 0.95) return 0;
        return look(of.sea);
      },
      vapor: (x, y, z, out) => {
        halves(column(x, y, z, land(x, y, z), false), false);
        for (let k = 0; k < K; k++) out[k] = 0.5 * (hq[2 * k] + hq[2 * k + 1]);
      },
      ...(region ? {
        drops: (x: number, y: number, z: number, out: Float64Array) => {
          halves(column(x, y, z, land(x, y, z), false), false);
          for (let k = 0; k < K; k++) {
            out[2 * k] = 0.5 * (hc[2 * k] + hc[2 * k + 1]);
            out[2 * k + 1] = 0.5 * (hf[2 * k] + hf[2 * k + 1]);
          }
        },
      } : {}),
    },
  };
}
