// What drives a globe's layer of fluid (Problem.globe.forcing; plans/planet-weather.md section 6):
// heating toward a depth in balance with the star's light, drag, random eddies, and a steady wind
// in the deep fluid under the layer. src/sphere/forcing.wgsl is the same on the GPU, term by term.

/** The pattern of the depth that heating relaxes the layer to. */
export type GlobeHeat = 'none' | 'even' | 'locked' | 'sun' | 'equator';
export const GLOBE_HEATS: readonly GlobeHeat[] = ['none', 'even', 'locked', 'sun', 'equator'];

/** In the code's units: planet radii, days and mean depths. */
export interface GlobeForcing {
  heat: GlobeHeat;
  /** The relaxation's rate, 1 / tau_rad, and the pattern's size (depths of the mean one). */
  heatRate: number;
  contrast: number;
  /** The drag's rate, 1 / tau_drag. */
  dragRate: number;
  /** Energy that the random eddies bring in, per unit mass and time, and their spherical harmonic degree. */
  stir: number;
  eddies: number;
  seed: number;
  /** The deep wind under the layer: its angular speed is `deep` cos(`jets` latitude). */
  deep: number;
  jets: number;
  /** A slope in the depth that a further deep wind holds up around one latitude (bankDepth). */
  bank: { size: number; lat: number; width: number };
}

export const NO_FORCING: GlobeForcing = { heat: 'none', heatRate: 0, contrast: 0, dragRate: 0, stir: 0, eddies: 42, seed: 1, deep: 0, jets: 0, bank: { size: 0, lat: 0, width: 1 } };

/**
 * The least depth a step leaves in a cell: a twentieth of what it had, and a ten-thousandth of the
 * mean. Wind faster than the waves can drain a cell; one that would fall below this keeps the wind
 * it had, for its momentum over a sliver of depth would be a wind without bound.
 */
export const leastDepth = (h: number): number => Math.max(0.05 * h, 1e-4);

/**
 * The longest step (days) that follows the layer's own clocks, whatever its cells and waves allow:
 * half a radian of the planet's turn, and the times of the heating and the drag. The half step
 * ahead that the fluxes are taken at is explicit, and past these it overshoots.
 */
export function longestStep(f: GlobeForcing, omega: number): number {
  return Math.min(0.5 / Math.max(Math.abs(omega), 1e-30), 1 / Math.max(f.heat === 'none' ? 0 : f.heatRate, 1e-30), 1 / Math.max(f.dragRate, 1e-30));
}

/** The 12 floats that follow the map's size in the uniform (common.wgsl). */
export function packForcing(f: GlobeForcing): Float32Array<ArrayBuffer> {
  return new Float32Array([
    f.heat === 'none' ? 0 : f.heatRate, f.contrast, GLOBE_HEATS.indexOf(f.heat), f.dragRate,
    f.stir, f.eddies, f.seed, f.bank.width,
    f.deep, f.jets, f.bank.size, f.bank.lat,
  ]);
}

/** The depth heating relaxes to at a point of the unit sphere (the mean depth is 1). */
export function balancedDepth(f: GlobeForcing, omega: number, t: number, x: number, y: number, z: number): number {
  switch (f.heat) {
    case 'locked': return 1 + f.contrast * x;
    case 'sun': return 1 + f.contrast * (x * Math.cos(omega * t) - y * Math.sin(omega * t));
    case 'equator': return 1 + f.contrast * (1 / 3 - z * z);
    default: return 1;
  }
}

/**
 * The depth that a layer of depth `h` is really pulled toward. A strong pattern asks for less than
 * nothing on the night side (Showman & Polvani 2011 go to a contrast of 1.25), and cools a layer that
 * the wind does not feed until none is left: below 5% of the mean depth it is pulled less and less far,
 * and at 1% no thinner.
 */
export const THIN_LAYER = 0.01;
export function heatingGoal(goal: number, h: number): number {
  const s = Math.min(1, Math.max(0, (h / THIN_LAYER - 1) / 4));
  const w = s * s * (3 - 2 * s);
  return Math.max(goal, THIN_LAYER) * (1 - w) + goal * w;
}

/**
 * The push per unit mass of the deep wind on the layer over it. The pressure under a layer whose
 * deep fluid moves steadily balances that wind's own Coriolis and centrifugal forces, as sloping
 * ground would (Dowling & Ingersoll 1989). A wind equal to the deep one then blows in a layer of even depth,
 * but for the bank, which a deep wind faster than the layer's own holds up. `ga` is gravity over the radius.
 */
export function deepPush(f: GlobeForcing, omega: number, ga: number, x: number, y: number, z: number): [number, number, number] {
  if (!f.deep) return [0, 0, 0];
  const lat = Math.asin(Math.min(1, Math.max(-1, z)));
  const w = f.deep * Math.cos(f.jets * lat);
  const q = (lat - f.bank.lat) / f.bank.width;
  const s = z * w * (2 * omega + w) + ((ga * f.bank.size) / (f.bank.width * Math.max(Math.hypot(x, y), 1e-6))) * (1 - q * q) * Math.exp(-0.5 * q * q);
  return [-s * z * x, -s * z * y, s * (1 - z * z)];
}

/** The depth of a layer whose wind is `deep` cos(`jets` latitude), in balance: thicker on one side of the bank's latitude and thinner on the other. */
export function bankDepth(b: GlobeForcing['bank'], lat: number): number {
  const q = (lat - b.lat) / b.width;
  return 1 + b.size * q * Math.exp(-0.5 * q * q);
}

/** Poles a step's eddies are drawn around. */
export const EDDY_POLES = 8;
const pcg = (v: number): number => {
  const s = (Math.imul(v, 747796405) + 2891336453) >>> 0;
  const w = Math.imul(((s >>> ((s >>> 28) + 4)) ^ s) >>> 0, 277803737) >>> 0;
  return ((w >>> 22) ^ w) >>> 0;
};

/**
 * The random eddies of a step: a wind without divergence and of unit rms speed (over the sphere
 * and the draws), the sum of zonal harmonics of nearly one degree about poles drawn at random, so
 * that no place or direction is preferred. A step's draw follows from its number.
 */
export function eddies(f: GlobeForcing, step: number): (x: number, y: number, z: number) => [number, number, number] {
  const poles = Array.from({ length: EDDY_POLES }, (_, i) => {
    const a = pcg((Math.imul(step, EDDY_POLES) + i + Math.imul(f.seed, 7919)) >>> 0);
    const b = pcg(a);
    const c = pcg(b);
    const pz = 2 * ((a >>> 8) / 2 ** 24) - 1;
    const ph = 2 * Math.PI * ((b >>> 8) / 2 ** 24);
    const r = Math.sqrt(Math.max(0, 1 - pz * pz));
    const n = Math.max(1, f.eddies - 2 + (c % 5));
    return { p: [r * Math.cos(ph), r * Math.sin(ph), pz], n, size: Math.sqrt((2 * n + 1) / (n * (n + 1) * EDDY_POLES)) * ((c >>> 16) & 1 ? 1 : -1) };
  });
  return (x, y, z) => {
    const v: [number, number, number] = [0, 0, 0];
    for (const { p, n, size } of poles) {
      const m = Math.min(1, Math.max(-1, x * p[0] + y * p[1] + z * p[2]));
      // P_k and its derivative, up to k = n: P'(k+1) = P'(k-1) + (2 k + 1) P(k).
      let [p0, p1, d0, d1] = [1, m, 0, 1];
      for (let k = 1; k < n; k++) {
        const p2 = ((2 * k + 1) * m * p1 - k * p0) / (k + 1);
        const d2 = d0 + (2 * k + 1) * p1;
        [p0, p1, d0, d1] = [p1, p2, d1, d2];
      }
      const s = size * d1;
      v[0] += s * (y * p[2] - z * p[1]);
      v[1] += s * (z * p[0] - x * p[2]);
      v[2] += s * (x * p[1] - y * p[0]);
    }
    return v;
  };
}

/** A storm: a round vortex in balance with the Coriolis force at its center. */
export interface Storm {
  /** Its center, a point of the unit sphere. */
  at: readonly [number, number, number];
  /** The distance of its strongest wind from the center, in radii of the planet. */
  size: number;
  /** That wind, counterclockwise seen from above. */
  wind: number;
}

/**
 * A storm's wind held to what the layer can balance: the depth it takes away at its center stays
 * under 60% of the mean, or the storm is made weaker.
 */
export function holdStorm(s: Storm, planet: { g: number; omega: number; radius: number }): Storm {
  const f = 2 * planet.omega * s.at[2];
  const e = Math.exp(0.5);
  const a = 0.5 * e * e;
  const b = f * s.size * planet.radius * e;
  const drop = (w: number) => (a * w * w + b * w) / planet.g;
  if (Math.abs(drop(s.wind)) <= 0.6) return s;
  let [lo, hi] = [0, 1];
  for (let i = 0; i < 40; i++) {
    const m = 0.5 * (lo + hi);
    if (Math.abs(drop(m * s.wind)) <= 0.6) lo = m;
    else hi = m;
  }
  return { ...s, wind: lo * s.wind };
}

/** What a storm adds at a point: depth and wind. The wind is W (d / R) exp((1 - (d / R)^2) / 2), and the depth is in gradient balance with it. */
export function stormAt(s: Storm, planet: { g: number; omega: number; radius: number }, x: number, y: number, z: number): { h: number; v: [number, number, number] } {
  const [px, py, pz] = s.at;
  const cx = py * z - pz * y;
  const cy = pz * x - px * z;
  const cz = px * y - py * x;
  const sin = Math.hypot(cx, cy, cz);
  const d = Math.atan2(sin, px * x + py * y + pz * z) / s.size;
  const e = Math.exp(0.5 * (1 - d * d));
  const f = 2 * planet.omega * pz;
  const w = s.wind;
  // (sin -> 0: the wind grows as the distance, so its ratio to the cross product is finite.)
  const k = sin > 1e-9 ? (w * d * e) / sin : (w * e) / s.size;
  return { h: -(f * w * s.size * planet.radius * e + 0.5 * w * w * e * e) / planet.g, v: [k * cx, k * cy, k * cz] };
}
