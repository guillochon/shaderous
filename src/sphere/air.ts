// A planet's air in many layers (Problem.globe.air; plans/planet-weather.md section 10): its levels, its
// units and the states it starts from. src/reference/atmosphere.ts solves it on the CPU and
// src/sphere/air_run.ts on the GPU.
//
// Lengths are in the planet's radii, times in days and pressures in units of the mean at the
// ground. With Pi = p^kappa, the heat a layer holds is H = cp theta: cp T = H Pi, and the height's
// potential Phi rises by H (Pi below - Pi above) across a layer.
import type { AirDrive } from './drive';
import type { GlobeGrid } from './grid';
import type { AirMoist } from './moist';

export interface AirSpec {
  layers: number;
  radius: number;
  omega: number;
  /** R / cp. (1 with an even H makes every layer the shallow-water equations: a test.) */
  kappa: number;
  /** The heat capacity cp, code speeds squared per kelvin. */
  cp: number;
  /** A meter a second, and a meter of height as a potential (g), in code units. */
  speed: number;
  gravity: number;
  /** The speed the fastest wave is taken to have where two cells meet (the clock finds its own). */
  wave: number;
  init: AirInit;
  /** What drives it: heating, drag, and the mixing of top-heavy columns. Absent: nothing does. */
  drive?: AirDrive;
  /** Water: vapor that turns to rain, and a sea and ground that the air rubs against. The heat is then cp times the virtual potential temperature. Absent: dry air. */
  moist?: AirMoist;
  /** The air may speed up and down (src/reference/rise.ts). Absent: hydrostatic balance in every column. */
  vertical?: boolean;
}

/**
 * A starting state. `ground` is the potential of the ground, and `sample` the air over a point of the unit
 * sphere: for each layer k from the top its mass (the pressure across it), momentum and heat, at 5 k in `out`.
 */
export interface AirInit {
  ground?: (x: number, y: number, z: number) => number;
  sample: (x: number, y: number, z: number, out: Float64Array, ground?: number) => void;
  /**
   * The air is cut off by the ground: each cell's is sampled over the cell's own mean ground, given to `sample`
   * as a potential, so that air in balance over even ground is so over mountains. The means are first
   * averaged with the neighbors' this many times.
   */
  smooth?: number;
  /** With `smooth`: the state is smooth over this distance (radians), so that a cell narrower than it takes its value at the cell's middle for its mean. */
  even?: number;
}

/** What the page shows of the air: the pressure (hPa) or the height (km) it is cut at. */
export interface AirLevel {
  by: 'pressure' | 'height';
  at: number;
}

/** The surfaces between the layers, as shares of the ground's pressure, from the top (0) to the ground (1): closest at both ends. */
export function airLevels(layers: number): Float64Array {
  return Float64Array.from({ length: layers + 1 }, (_, i) => {
    const s = i / layers;
    return 0.5 * s + 0.5 * s * s * (3 - 2 * s);
  });
}

/** Pi's mean over the mass between two pressures. */
export const meanExner = (p0: number, p1: number, kappa: number): number => (p1 ** (kappa + 1) - p0 ** (kappa + 1)) / ((kappa + 1) * (p1 - p0));

/**
 * The state's means over the cells, layer by layer: (mass, momentum) four to a cell, the heat, and
 * the ground. The rule is globeMeans' (src/reference/shallow.ts): the middles of the sides of each cell's triangles.
 */
export function airMeans(g: GlobeGrid, layers: number, init: AirInit): { u: Float64Array; h: Float64Array; ground: Float64Array } {
  const K = layers;
  const N = g.cells;
  const { point: P, corner: C, center: O } = g;
  const u = new Float64Array(4 * N * K);
  const h = new Float64Array(N * K);
  const ground = new Float64Array(N);
  const W = new Float64Array(N);
  const s = new Float64Array(5 * K);
  const add = (x: number, y: number, z: number, cells: readonly number[], weights: readonly number[]) => {
    const l = Math.hypot(x, y, z);
    init.sample(x / l, y / l, z / l, s);
    const f = init.ground?.(x / l, y / l, z / l) ?? 0;
    for (let i = 0; i < cells.length; i++) {
      const c = cells[i];
      const w = weights[i];
      W[c] += w;
      ground[c] += w * f;
      for (let k = 0; k < K; k++) {
        const q = N * k + c;
        for (let a = 0; a < 4; a++) u[4 * q + a] += w * s[5 * k + a];
        h[q] += w * s[5 * k + 4];
      }
    }
  };
  const tri = (c: number, a: number, b: number) => {
    const ax = C[a] - P[3 * c], ay = C[a + 1] - P[3 * c + 1], az = C[a + 2] - P[3 * c + 2];
    const bx = C[b] - P[3 * c], by = C[b + 1] - P[3 * c + 1], bz = C[b + 2] - P[3 * c + 2];
    return Math.hypot(ay * bz - az * by, az * bx - ax * bz, ax * by - ay * bx);
  };
  const sideWeight = new Float64Array(2 * g.edges);
  if (init.smooth !== undefined && init.ground) {
    const under = groundMeans(g, init.ground, init.smooth);
    for (let c = 0; c < N; c++) {
      const m = g.nbr[6 * c + 5] < 0 ? 5 : 6;
      let W = 0;
      if (init.even && g.area[c] < init.even ** 2) {
        init.sample(O[3 * c], O[3 * c + 1], O[3 * c + 2], s, under[c]);
        W = 1;
        for (let q = 0; q < K; q++) {
          for (let d = 0; d < 4; d++) u[4 * (N * q + c) + d] = s[5 * q + d];
          h[N * q + c] = s[5 * q + 4];
        }
      }
      else for (let k = 0; k < m; k++) {
        const [a, b] = [3 * g.cellCorner[6 * c + ((k + m - 1) % m)], 3 * g.cellCorner[6 * c + k]];
        const t = tri(c, a, b);
        // (The middles of the triangle's three sides.)
        for (const [i, j] of [[-1, a], [-1, b], [a, b]]) {
          const p = [0, 1, 2].map((d) => (i < 0 ? P[3 * c + d] : C[i + d]) + C[j + d]);
          const l = Math.hypot(p[0], p[1], p[2]);
          init.sample(p[0] / l, p[1] / l, p[2] / l, s, under[c]);
          W += t;
          for (let q = 0; q < K; q++) {
            for (let d = 0; d < 4; d++) u[4 * (N * q + c) + d] += t * s[5 * q + d];
            h[N * q + c] += t * s[5 * q + 4];
          }
        }
      }
      for (let q = 0; q < K; q++) {
        const o = 4 * (N * q + c);
        h[N * q + c] /= W;
        for (let d = 0; d < 4; d++) u[o + d] /= W;
        const out = u[o + 1] * O[3 * c] + u[o + 2] * O[3 * c + 1] + u[o + 3] * O[3 * c + 2];
        for (let d = 0; d < 3; d++) u[o + 1 + d] -= out * O[3 * c + d];
      }
    }
    return { u, h, ground: under };
  }
  for (let c = 0; c < N; c++) {
    const m = g.nbr[6 * c + 5] < 0 ? 5 : 6;
    const w = new Array<number>(m).fill(0);
    for (let k = 0; k < m; k++) {
      const j = (k + m - 1) % m;
      const t = tri(c, 3 * g.cellCorner[6 * c + j], 3 * g.cellCorner[6 * c + k]);
      w[j] += t;
      w[k] += t;
      const e = g.cellEdge[6 * c + k];
      sideWeight[2 * e + (g.edgeCell[2 * e] === c ? 0 : 1)] = t;
    }
    for (let k = 0; k < m; k++) {
      const b = 3 * g.cellCorner[6 * c + k];
      add(P[3 * c] + C[b], P[3 * c + 1] + C[b + 1], P[3 * c + 2] + C[b + 2], [c], [w[k]]);
    }
    for (let k = 0; k < m; k++) {
      if (g.nbr[6 * c + k] < c) continue;
      const e = g.cellEdge[6 * c + k];
      const a = 3 * g.cellCorner[6 * c + ((k + m - 1) % m)];
      const b = 3 * g.cellCorner[6 * c + k];
      // (The two cells' weights for the side are set when each is come to: kept until both are.)
      const o = g.nbr[6 * c + k];
      const mo = g.nbr[6 * o + 5] < 0 ? 5 : 6;
      let ko = 0;
      while (g.cellEdge[6 * o + ko] !== e) ko++;
      const to = tri(o, 3 * g.cellCorner[6 * o + ((ko + mo - 1) % mo)], 3 * g.cellCorner[6 * o + ko]);
      add(C[a] + C[b], C[a + 1] + C[b + 1], C[a + 2] + C[b + 2], [c, o], [sideWeight[2 * e + (g.edgeCell[2 * e] === c ? 0 : 1)], to]);
    }
  }
  for (let c = 0; c < N; c++) {
    const w = 1 / W[c];
    ground[c] *= w;
    for (let k = 0; k < K; k++) {
      const q = 4 * (N * k + c);
      h[N * k + c] *= w;
      for (let a = 0; a < 4; a++) u[q + a] *= w;
      const d = u[q + 1] * O[3 * c] + u[q + 2] * O[3 * c + 1] + u[q + 3] * O[3 * c + 2];
      for (let a = 0; a < 3; a++) u[q + 1 + a] -= d * O[3 * c + a];
    }
  }
  return { u, h, ground };
}

/** The vapor of moist air at the start, a share of each layer's mass in each cell. */
export function vaporStart(g: GlobeGrid, air: AirSpec): Float64Array {
  const K = air.layers;
  const out = new Float64Array(g.cells * K);
  const s = new Float64Array(K);
  for (let c = 0; c < g.cells && air.moist; c++) {
    air.moist.vapor(g.center[3 * c], g.center[3 * c + 1], g.center[3 * c + 2], s);
    for (let k = 0; k < K; k++) out[g.cells * k + c] = s[k];
  }
  return out;
}

/** The cloud and falling drops of its start, two shares of each layer's mass in each cell. */
export function dropsStart(g: GlobeGrid, air: AirSpec): Float64Array {
  const K = air.layers;
  const out = new Float64Array(2 * g.cells * K);
  const s = new Float64Array(2 * K);
  for (let c = 0; c < g.cells && air.moist?.drops; c++) {
    air.moist.drops(g.center[3 * c], g.center[3 * c + 1], g.center[3 * c + 2], s);
    for (let k = 0; k < K; k++) for (const i of [0, 1]) out[2 * (g.cells * k + c) + i] = s[2 * k + i];
  }
  return out;
}

/** A height of the ground averaged over each cell, and then `smooth` times with its neighbors. */
export function groundMeans(g: GlobeGrid, ground: (x: number, y: number, z: number) => number, smooth = 0): Float64Array {
  const { point: P, corner: C } = g;
  let out = new Float64Array(g.cells);
  for (let c = 0; c < g.cells; c++) {
    const m = g.nbr[6 * c + 5] < 0 ? 5 : 6;
    let [sum, w] = [0, 0];
    // (Two rings of points inside the cell, and its middle, weighted by the ground each stands for.)
    for (const [f, v] of [[0, 1], [0.4, 2], [0.8, 4]] as const) {
      for (let k = 0; k < (f ? m : 1); k++) {
        for (const half of f ? [0, 1] : [0]) {
          const [a, b] = [3 * g.cellCorner[6 * c + k], 3 * g.cellCorner[6 * c + ((k + half) % m)]];
          const p = [0, 1, 2].map((d) => (1 - f) * P[3 * c + d] + 0.5 * f * (C[a + d] + C[b + d]));
          const l = Math.hypot(p[0], p[1], p[2]);
          sum += v * ground(p[0] / l, p[1] / l, p[2] / l);
          w += v;
        }
      }
    }
    out[c] = sum / w;
  }
  for (let i = 0; i < smooth; i++) {
    const next = new Float64Array(g.cells);
    for (let c = 0; c < g.cells; c++) {
      let [s, w] = [out[c] * g.area[c], g.area[c]];
      for (let k = 0; k < 6; k++) {
        const b = g.nbr[6 * c + k];
        if (b < 0) continue;
        s += (out[b] * g.area[b]) / 6;
        w += g.area[b] / 6;
      }
      next[c] = s / w;
    }
    out = next;
  }
  return out;
}

/** Dry air on a planet: gas constant and heat capacity in J/kg/K, gravity in m/s^2, pressure at the ground in Pa. */
export interface AirPlanet {
  radius: number;
  omega: number;
  g: number;
  R: number;
  cp: number;
}
export const EARTH_AIR: AirPlanet = { radius: 6.371229e6, omega: 7.29212e-5, g: 9.80616, R: 287, cp: 1004.5 };
const DAY = 86400;

export function airUnits(p: AirPlanet, warm = 300): Omit<AirSpec, 'layers' | 'init'> {
  const speed = DAY / p.radius;
  const kappa = p.R / p.cp;
  return {
    radius: 1, omega: p.omega * DAY, kappa, cp: p.cp * speed * speed, speed, gravity: p.g * speed * speed,
    wave: Math.sqrt((p.R * warm) / (1 - kappa)) * speed,
  };
}

const LATS = 4000;
/**
 * A state that is the same all the way around but for a push: a table over latitude of each layer's
 * wind (m/s) and heat, from a column at one latitude, with an extra wind of its own.
 */
function zonalAir(p: AirPlanet, layers: number, column: (lat: number, wind: Float64Array, heat: Float64Array) => void, push?: (x: number, y: number, z: number) => number, fade?: Float64Array): AirInit['sample'] {
  const K = layers;
  const speed = DAY / p.radius;
  const sigma = airLevels(K);
  const wind = new Float64Array(K);
  const heat = new Float64Array(K);
  const tab = new Float64Array(2 * K * (LATS + 1));
  for (let j = 0; j <= LATS; j++) {
    column(((j / LATS) - 0.5) * Math.PI, wind, heat);
    for (let k = 0; k < K; k++) {
      tab[2 * (K * j + k)] = wind[k] * speed;
      tab[2 * (K * j + k) + 1] = heat[k] * speed * speed;
    }
  }
  return (x, y, z, out) => {
    const c = Math.hypot(x, y);
    const f = (Math.atan2(z, c) / Math.PI + 0.5) * LATS;
    const j = Math.min(LATS - 1, Math.floor(f));
    const s = f - j;
    const extra = push ? push(x, y, z) * speed : 0;
    const ex = c > 0 ? -y / c : 0;
    const ey = c > 0 ? x / c : 0;
    for (let k = 0; k < K; k++) {
      const a = 2 * (K * j + k);
      const d = sigma[k + 1] - sigma[k];
      const w = (tab[a] + s * (tab[a + 2 * K] - tab[a]) + extra * (fade ? fade[k] : 1)) * d;
      out[5 * k] = d;
      out[5 * k + 1] = w * ex;
      out[5 * k + 2] = w * ey;
      out[5 * k + 3] = 0;
      out[5 * k + 4] = d * (tab[a + 1] + s * (tab[a + 2 * K + 1] - tab[a + 1]));
    }
  };
}

/**
 * Air that is the same all the way around, over uneven ground: `at` gives its height (m), temperature (K) and
 * wind (m/s) at a latitude and -ln p, from a guess of the height, and `pressure` its pressure at a height. Both are looked
 * up in a table over latitude and Pi. The layers are the standard shares of the pressure at the ground under them.
 */
function airOverGround(p: AirPlanet, K: number, units: { speed: number; gravity: number; kappa: number }, at: (lat: number, q: number, near: number) => [number, number, number], pressure: (z: number, lat: number) => number, push?: (x: number, y: number, z: number) => number, fade?: Float64Array): AirInit['sample'] {
  const [L, M, TOP] = [720, 240, 1.1];
  const { speed, gravity, kappa } = units;
  const tab = new Float64Array(2 * (M + 1) * (L + 1));
  for (let j = 0; j <= L; j++) {
    let z = 0;
    for (let i = M; i >= 0; i--) {
      const [zz, T, w] = at((j / L - 0.5) * Math.PI, -Math.log(Math.max((TOP * i) / M, 0.05)) / kappa, z);
      z = zz;
      tab[2 * ((M + 1) * j + i)] = T;
      tab[2 * ((M + 1) * j + i) + 1] = w;
    }
  }
  const sigma = airLevels(K);
  return (x, y, z, out, ground = 0) => {
    const c = Math.hypot(x, y);
    const lat = Math.atan2(z, c);
    const f = (lat / Math.PI + 0.5) * L;
    const j = Math.min(L - 1, Math.floor(f));
    const s = f - j;
    const ps = pressure(ground / gravity, lat);
    const extra = push ? push(x, y, z) : 0;
    const [ex, ey] = c > 0 ? [-y / c, x / c] : [0, 0];
    for (let k = 0; k < K; k++) {
      const [a, b] = [ps * sigma[k], ps * sigma[k + 1]];
      let [T, w] = [0, 0];
      for (const [t, v] of GAUSS) {
        const g = Math.min(M - 1e-6, ((a + t * (b - a)) ** kappa / TOP) * M);
        const i = Math.floor(g);
        const look = (o: number) => {
          const q = 2 * ((M + 1) * j + i) + o;
          const r = q + 2 * (M + 1);
          return (1 - s) * (tab[q] + (g - i) * (tab[q + 2] - tab[q])) + s * (tab[r] + (g - i) * (tab[r + 2] - tab[r]));
        };
        T += v * look(0);
        w += v * look(1);
      }
      const d = b - a;
      const u = d * speed * (w + extra * (fade ? fade[k] : 1));
      out[5 * k] = d;
      out[5 * k + 1] = u * ex;
      out[5 * k + 2] = u * ey;
      out[5 * k + 3] = 0;
      out[5 * k + 4] = (d * p.cp * speed * speed * T) / meanExner(a, b, kappa);
    }
  };
}

const GAUSS: readonly (readonly [number, number])[] = [[0.5 - 0.5 * Math.sqrt(0.6), 5 / 18], [0.5, 8 / 18], [0.5 + 0.5 * Math.sqrt(0.6), 5 / 18]];

/** A bell of wind around 20 degrees east and 40 north, a tenth of the radius wide: the push both tests below take. */
const bell = (peak: number) => {
  const [lon, lat] = [Math.PI / 9, (2 * Math.PI) / 9];
  const at = [Math.cos(lat) * Math.cos(lon), Math.cos(lat) * Math.sin(lon), Math.sin(lat)];
  return (x: number, y: number, z: number) => peak * Math.exp(-((10 * Math.acos(Math.min(1, Math.max(-1, x * at[0] + y * at[1] + z * at[2])))) ** 2));
};

/**
 * Jablonowski & Williamson (2006): two jets of 35 m/s in balance over ground of gentle height, warm at
 * the equator and cold at the poles. A push of `push` m/s (their 1) grows into a line of storms.
 */
export function jablonowski(layers: number, push = 0): AirSpec {
  const p = EARTH_AIR;
  const { R, g, cp } = p;
  const kappa = R / cp;
  const u0 = 35;
  const aO = p.radius * p.omega;
  const v = (eta: number) => ((eta - 0.252) * Math.PI) / 2;
  const lat1 = (l: number) => -2 * Math.sin(l) ** 6 * (Math.cos(l) ** 2 + 1 / 3) + 10 / 63;
  const lat2 = (l: number) => 1.6 * Math.cos(l) ** 3 * (Math.sin(l) ** 2 + 2 / 3) - Math.PI / 4;
  const temp = (eta: number, l: number) => {
    const c = Math.max(Math.cos(v(eta)), 0);
    return 288 * eta ** ((R * 0.005) / g) + (eta < 0.2 ? 4.8e5 * (0.2 - eta) ** 5 : 0) + ((0.75 * eta * Math.PI * u0) / R) * Math.sin(v(eta)) * Math.sqrt(c) * (lat1(l) * 2 * u0 * c ** 1.5 + lat2(l) * aO);
  };
  const sigma = airLevels(layers);
  const speed2 = (DAY / p.radius) ** 2;
  const cs = Math.cos(v(1)) ** 1.5;
  return {
    ...airUnits(p), layers,
    init: {
      ground: (_x, _y, z) => {
        const l = Math.asin(Math.min(1, Math.max(-1, z)));
        return u0 * cs * (lat1(l) * u0 * cs + lat2(l) * aO) * speed2;
      },
      sample: zonalAir(p, layers, (l, wind, heat) => {
        for (let k = 0; k < layers; k++) {
          const [a, b] = [sigma[k], sigma[k + 1]];
          // (H from the mean temperature over the mass: air of one temperature then has the heights of its own at every layer, the top one too.)
          const pi = meanExner(a, b, kappa);
          wind[k] = heat[k] = 0;
          for (const [s, w] of GAUSS) {
            const eta = a + s * (b - a);
            wind[k] += w * u0 * Math.cos(v(eta)) ** 1.5 * Math.sin(2 * l) ** 2;
            heat[k] += (w * cp * temp(eta, l)) / pi;
          }
        }
      }, push ? bell(push) : undefined),
    },
  };
}

/**
 * Ullrich, Melvin, Jablonowski & Staniforth (2014), for a shallow atmosphere: two jets in balance over level ground
 * at even pressure, from a temperature of `warm` K at the equator to `cold` at the poles near the
 * ground. A push of `push` m/s (Jablonowski's bell, not their wider one), fading out by 15 km, grows into a line of storms.
 * Over ground of a given height (m) it is the same air, cut off by the ground; `south` pushes the southern jet too.
 */
export function ullrich(layers: number, push = 0, warm = 310, cold = 240, planet: AirPlanet = EARTH_AIR, more: { ground?: (x: number, y: number, z: number) => number; south?: boolean } = {}): AirSpec {
  const { R, g, cp, radius, omega } = planet;
  const kappa = R / cp;
  const lapse = 0.005;
  const T0 = 0.5 * (warm + cold);
  const B = (T0 - cold) / (T0 * cold);
  const C = (2.5 * (warm - cold)) / (warm * cold);
  const H = (R * T0) / g;
  const it = (l: number) => Math.cos(l) ** 3 - 0.6 * Math.cos(l) ** 5;
  const e = (z: number) => Math.exp(-((z / (2 * H)) ** 2));
  // -ln p at a height, and 1 / T (its slope, but for g / R).
  const lnp = (z: number, i: number) => (g / R) * ((Math.exp((lapse * z) / T0) - 1) / lapse + (B - C * i) * z * e(z));
  const inv = (z: number, i: number) => Math.exp((lapse * z) / T0) / T0 + (B - C * i) * (1 - 2 * (z / (2 * H)) ** 2) * e(z);
  const height = (q: number, i: number, z: number) => {
    for (let k = 0; k < 60; k++) {
      const d = (lnp(z, i) - q) / ((g / R) * inv(z, i));
      z -= d;
      if (Math.abs(d) < 1e-7) break;
    }
    return z;
  };
  const sigma = airLevels(layers);
  const fade = new Float64Array(layers);
  for (let k = 0; k < layers; k++) {
    const s = Math.min(1, height(-Math.log(0.5 * (sigma[k] + sigma[k + 1])), it(Math.PI / 4), 0) / 15000);
    fade[k] = 1 - 3 * s * s + 2 * s ** 3;
  }
  const north = bell(push);
  const gust = more.south ? (x: number, y: number, z: number) => north(x, y, z) + north(-x, y, -z) : north;
  const windAt = (z: number, i: number, cos: number, T: number) => {
    const aO = radius * omega * cos;
    return Math.sqrt(aO * aO + ((radius * cos * 3 * g) / radius) * C * z * e(z) * (cos ** 2 - cos ** 4) * T) - aO;
  };
  if (more.ground) {
    const under = more.ground;
    const units = airUnits(planet);
    return {
      ...units, layers,
      init: { ground: (x, y, z) => under(x, y, z) * units.gravity, smooth: 1, sample: airOverGround(planet, layers, units, (l, q, near) => {
        const i = it(l);
        const z = height(q, i, near);
        const T = 1 / inv(z, i);
        return [z, T, windAt(z, i, Math.cos(l), T)];
      }, (z, l) => Math.exp(-lnp(z, it(l))), push ? gust : undefined, fade) },
    };
  }
  return {
    ...airUnits(planet), layers,
    init: {
      sample: zonalAir(planet, layers, (l, wind, heat) => {
        const i = it(l);
        const cos = Math.cos(l);
        const aO = radius * omega * cos;
        let z = 0;
        for (let k = layers - 1; k >= 0; k--) {
          const [a, b] = [sigma[k], sigma[k + 1]];
          const pi = meanExner(a, b, kappa);
          wind[k] = heat[k] = 0;
          for (const [s, w] of GAUSS) {
            z = height(-Math.log(a + s * (b - a)), i, z);
            const T = 1 / inv(z, i);
            const U = ((3 * g) / radius) * C * z * e(z) * (cos ** 2 - cos ** 4) * T;
            wind[k] += w * (Math.sqrt(aO * aO + radius * cos * U) - aO);
            heat[k] += (w * cp * T) / pi;
          }
        }
      }, push ? gust : undefined, fade),
    },
  };
}

/** Jupiter's air: hydrogen and helium, under the gravity near its cloud tops. */
export const JUPITER_AIR: AirPlanet = { radius: 7.1492e7, omega: (2 * Math.PI) / (3600 * 9.925), g: 24.8, R: 3615, cp: 12050 };

/** A round storm: its center (a unit vector), the distance to its strongest wind in radii, and that wind, m/s, counterclockwise seen from above. */
export interface AirStorm {
  at: readonly [number, number, number];
  size: number;
  wind: number;
}
export interface SpotAir {
  /** The jets' top speed, m/s: peak cos(lat) cos(jets lat + shift), the same at every height. */
  peak: number;
  jets: number;
  shift: number;
  /** The extra wind to the east at the bottom, m/s, around a latitude (radians), and the width of its bell. */
  deep: number;
  lat: number;
  width: number;
  storms: readonly AirStorm[];
}

/**
 * Jets, and storms that are strongest at a fifth of the ground's pressure and fade above and below, in balance.
 * The ground's height holds the jets up, so its pressure is even. The storms are lenses of high pressure (or low),
 * with cold air above their middle and warm air below (or the reverse). An extra wind that grows with depth, held by
 * air that is warmer toward the pole below, makes the potential vorticity more even across the storms' lane:
 * without it they give their energy to waves within days. Winds that would leave the air top-heavy start weaker.
 */
export function spotAir(layers: number, o: SpotAir, planet: AirPlanet = JUPITER_AIR): AirSpec {
  const K = layers;
  const { R, cp, radius, omega } = planet;
  const kappa = R / cp;
  const sigma = airLevels(K);
  const pi = Array.from(sigma, (s) => s ** kappa);
  // At rest: 174 K at the bottom, cooling slowly to 110 K high up.
  const temp = (s: number) => (110 ** 6 + (165 * (3 * s) ** 0.05) ** 6) ** (1 / 6);
  const units = airUnits(planet, temp(1));
  const { speed } = units;
  const each = <T,>(f: (k: number) => T) => Array.from({ length: K }, (_, k) => f(k));
  const rest = each((k) => (cp * GAUSS.reduce((m, [s, w]) => m + w * temp(sigma[k] + s * (sigma[k + 1] - sigma[k])), 0)) / meanExner(sigma[k], sigma[k + 1], kappa));
  // How strong the storms, and the deep wind, are at a pressure: at the layers' surfaces, and their means over the layers.
  const lens = (s: number) => (s <= 0 ? 0 : Math.exp(-((Math.log(s / 0.2) / 1.1) ** 2)) * (1 - s ** 4));
  const soft = (y: number) => Math.log(1 + Math.exp((y + Math.log(12)) / 0.5));
  const deep = (s: number) => (s <= 0 ? 0 : soft(Math.log(s)) / soft(0));
  const mean = (f: (s: number) => number) => each((k) => (f(sigma[k]) + 4 * f(0.5 * (sigma[k] + sigma[k + 1])) + f(sigma[k + 1])) / 6);
  const [lensAt, lensIn, deepAt, deepIn] = [Array.from(sigma, lens), mean(lens), Array.from(sigma, deep), mean(deep)];

  // Over latitude: the ground's potential under the jets, and what the deep wind adds to it, in parts that grow as its speed and as its square.
  const jet = (l: number) => o.peak * Math.cos(l) * Math.cos(o.jets * l + o.shift);
  const bell = (l: number) => Math.exp(-(((l - o.lat) / o.width) ** 2));
  const N = 20000;
  const [under, one, two] = [new Float64Array(N + 1), new Float64Array(N + 1), new Float64Array(N + 1)];
  for (let i = 0; i < N; i++) {
    const l = ((i + 0.5) / N - 0.5) * Math.PI;
    const [w, d, t, h] = [jet(l), bell(l), Math.tan(l), Math.PI / N];
    const f = 2 * omega * Math.sin(l) * radius;
    under[i + 1] = under[i] - h * w * (f + w * t);
    one[i + 1] = one[i] - h * d * (f + 2 * w * t);
    two[i + 1] = two[i] - h * d * d * t;
  }
  const look = (a: Float64Array, l: number) => {
    const f = (l / Math.PI + 0.5) * N;
    const i = Math.min(N - 1, Math.floor(f));
    return a[i] + (f - i) * (a[i + 1] - a[i]);
  };
  const [one0, two0] = [look(one, o.lat), look(two, o.lat)];

  // The heat that holds up a potential a F + b F^2 over the layers' surfaces, and whether it leaves each layer
  // lighter than the one below by a fair share of what it is at rest.
  const extra = (k: number, F: readonly number[], a: number, b: number) => (a * (F[k] - F[k + 1]) + b * (F[k] ** 2 - F[k + 1] ** 2)) / (pi[k + 1] - pi[k]);
  const stable = (F: readonly number[], a: number, b: number) => {
    for (let k = 1; k < K; k++) if (rest[k - 1] + extra(k - 1, F, a, b) - rest[k] - extra(k, F, a, b) < 0.2 * (rest[k - 1] - rest[k])) return false;
    return true;
  };
  const most = (want: number, ok: (v: number) => boolean) => {
    if (ok(want)) return want;
    let [lo, hi] = [0, want];
    for (let i = 0; i < 30; i++) {
      const m = 0.5 * (lo + hi);
      if (ok(m)) lo = m;
      else hi = m;
    }
    return lo;
  };
  const D = most(o.deep, (d) => {
    for (let i = 1; i < 180; i++) {
      const l = (i / 180 - 0.5) * Math.PI;
      if (!stable(deepAt, d * (look(one, l) - one0), d * d * (look(two, l) - two0))) return false;
    }
    return true;
  });
  const e = Math.exp(0.5);
  const storms = o.storms.map((s) => {
    const f = 2 * omega * s.at[2] * s.size * radius * e;
    return { ...s, near: Math.cos(Math.min(Math.PI, 7 * s.size)), wind: most(s.wind, (w) => stable(lensAt, -f * w, -0.5 * w * w * e * e)) };
  });

  return {
    ...units, layers,
    init: {
      ground: (_x, _y, z) => {
        const l = Math.asin(Math.min(1, Math.max(-1, z)));
        return (look(under, l) + D * (look(one, l) - one0) + D * D * (look(two, l) - two0)) * speed * speed;
      },
      sample: (x, y, z, out) => {
        const l = Math.asin(Math.min(1, Math.max(-1, z)));
        const c = Math.max(Math.hypot(x, y), 1e-12);
        const [w, d] = [jet(l) / c, (D * bell(l)) / c];
        const [a1, a2] = [D * (look(one, l) - one0), D * D * (look(two, l) - two0)];
        let [a, b, vx, vy, vz] = [0, 0, 0, 0, 0];
        for (const s of storms) {
          const [px, py, pz] = s.at;
          const dot = x * px + y * py + z * pz;
          if (dot < s.near) continue;
          // The wind is W r exp((1 - r^2) / 2), at r sizes from the center, and the potential is in gradient balance with it.
          const [cx, cy, cz] = [py * z - pz * y, pz * x - px * z, px * y - py * x];
          const sin = Math.hypot(cx, cy, cz);
          const r = Math.atan2(sin, dot) / s.size;
          const g = s.wind * Math.exp(0.5 * (1 - r * r));
          const m = sin > 1e-9 ? (g * r) / sin : g / s.size;
          vx += m * cx;
          vy += m * cy;
          vz += m * cz;
          a -= 2 * omega * z * g * s.size * radius;
          b -= 0.5 * g * g;
        }
        for (let k = 0; k < K; k++) {
          const q = sigma[k + 1] - sigma[k];
          const u = w + d * deepIn[k];
          out[5 * k] = q;
          out[5 * k + 1] = q * speed * (-y * u + vx * lensIn[k]);
          out[5 * k + 2] = q * speed * (x * u + vy * lensIn[k]);
          out[5 * k + 3] = q * speed * vz * lensIn[k];
          out[5 * k + 4] = q * speed * speed * (rest[k] + extra(k, lensAt, a, b) + extra(k, deepAt, a1, a2));
        }
      },
    },
  };
}

/** HD 209458 b's like: hydrogen under a star that never sets (Menou & Rauscher 2009, Table 1). */
export const HOT_AIR: AirPlanet = { radius: 1e8, omega: 2.1e-5, g: 8, R: 3779, cp: 13226.5 };
/** The days its air takes to follow the star: half a turn. */
export const HOT_DAYS = Math.PI / (HOT_AIR.omega * DAY);

/**
 * Menou & Rauscher (2009): the outer bar of a hot Jupiter's air, at rest at first. Under the star it is pulled toward a
 * temperature `contrast` K above that of a mean column, and on the other side as much below, less so higher up; the
 * mean is 1600 K at the bottom and falls by 0.2 K a kilometer to some 1200 K from 2000 km up.
 */
export function hotAir(layers: number, contrast = 300, days = HOT_DAYS, dragDays = 0, planet: AirPlanet = HOT_AIR): AirSpec {
  const { R, cp, g } = planet;
  const kappa = R / cp;
  const [ground, lapse, high, round] = [1600, 2e-4, 2e6, 10];
  const at = (z: number) => ground - lapse * (high + (z - high) / 2) + Math.hypot(0.5 * lapse * (z - high), round);
  // The mean column over Pi, up from the bottom by hydrostatic balance (dz / d ln Pi = -cp T / g).
  const N = 4000;
  const T = new Float64Array(N + 1);
  let [z, share] = [0, 0];
  T[N] = at(0);
  for (let i = N - 1; i >= 0; i--) {
    const dl = Math.log((i + 1) / Math.max(i, 0.5));
    const half = z + (0.5 * dl * cp * at(z)) / g;
    z += (dl * cp * at(half)) / g;
    T[i] = at(z);
    if (!share && z >= high) share = (i / N) ** (1 / kappa);
  }
  const base = (pi: number) => {
    const f = Math.min(N, Math.max(0, pi * N));
    const i = Math.min(N - 1, Math.floor(f));
    return T[i] + (f - i) * (T[i + 1] - T[i]);
  };
  const units = airUnits(planet, ground);
  const sigma = airLevels(layers);
  const heat = Array.from({ length: layers }, (_, k) => GAUSS.reduce((m, [s, w]) => m + w * base((sigma[k] + s * (sigma[k + 1] - sigma[k])) ** kappa), 0) / meanExner(sigma[k], sigma[k + 1], kappa));
  return {
    ...units, layers,
    drive: {
      base, swing: (pi) => contrast * Math.sin((0.5 * Math.PI * Math.max(0, pi ** (1 / kappa) - share)) / (1 - share)),
      pattern: 'locked', floor: 0, rate: 1 / days, ground: 1 / days, drag: dragDays > 0 ? 1 / dragDays : 0, depth: 0,
    },
    init: {
      sample: (_x, _y, _z, out) => {
        for (let k = 0; k < layers; k++) {
          const d = sigma[k + 1] - sigma[k];
          out[5 * k] = d;
          out[5 * k + 1] = out[5 * k + 2] = out[5 * k + 3] = 0;
          out[5 * k + 4] = d * heat[k] * units.cp;
        }
      },
    },
  };
}

/** Air at rest of one temperature (K), or with `lapse` its fall per meter up to 11 km, over ground of a given height (m). */
export function restingAir(layers: number, T: number, lapse = 0, hill?: (x: number, y: number, z: number) => number): AirSpec {
  const p = EARTH_AIR;
  const { R, g, cp } = p;
  const kappa = R / cp;
  const units = airUnits(p);
  const s2 = units.speed ** 2;
  const sigma = airLevels(layers);
  const ground = (z: number) => (lapse ? Math.max(1 - (lapse * z) / T, 0) ** (g / (R * lapse)) : Math.exp((-g * z) / (R * T)));
  const top = lapse ? ground(11000) : 0;
  const temp = (q: number) => T * (lapse ? Math.max(q, top) ** ((R * lapse) / g) : 1);
  return {
    ...units, layers,
    init: {
      ground: hill && ((x, y, z) => hill(x, y, z) * units.gravity),
      sample: (x, y, z, out) => {
        const ps = hill ? ground(hill(x, y, z)) : 1;
        for (let k = 0; k < layers; k++) {
          const [a, b] = [ps * sigma[k], ps * sigma[k + 1]];
          let H = 0;
          for (const [s, w] of GAUSS) H += (w * cp * temp(a + s * (b - a))) / meanExner(a, b, kappa);
          out[5 * k] = b - a;
          out[5 * k + 1] = out[5 * k + 2] = out[5 * k + 3] = 0;
          out[5 * k + 4] = (b - a) * H * s2;
        }
      },
    },
  };
}
