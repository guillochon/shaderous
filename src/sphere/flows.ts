// Initial states of a globe: the standard tests of the shallow-water equations on a sphere.
// Lengths are in the planet's radii, times in days of 86400 s and depths in units of the mean depth
// unless a flow says otherwise.
import type { ShallowState } from '../reference/shallow';

/** The Earth of the tests: radius 6371.22 km, 7.292e-5 rad/s, g = 9.80616 m/s^2 (Williamson et al. 1992). */
export const EARTH = { radius: 6.37122e6, omega: 7.292e-5, g: 9.80616 };
const DAY = 86400;

/** The code's units for an Earth whose depths are in units of H meters: radii and days. */
export function earthUnits(H: number) {
  return { radius: 1, omega: EARTH.omega * DAY, g: (EARTH.g * H * DAY * DAY) / (EARTH.radius * EARTH.radius), speed: DAY / EARTH.radius };
}

/**
 * Flow around an axis tilted by `tilt` from the planet's, with an angular speed that is a function
 * of the latitude about that axis, in balance. Only a flow about the planet's own axis (tilt 0), or
 * one in solid rotation with the spin tilted with it, is steady.
 */
function zonal(u: (lat: number) => number, h: (lat: number) => number): ShallowState {
  return (x, y, z) => {
    const c = Math.hypot(x, y);
    const lat = Math.atan2(z, c);
    const s = u(lat);
    return { h: h(lat), v: c > 0 ? [(-s * y) / c, (s * x) / c, 0] : [0, 0, 0] };
  };
}

/** Williamson et al. (1992) test 2: solid rotation in balance, once around in `days` (12). */
export function solidZonal(days = 12): { init: ShallowState; units: ReturnType<typeof earthUnits> } {
  const H = 2.94e4 / EARTH.g;
  const units = earthUnits(H);
  const u0 = (2 * Math.PI) / days;
  const drop = (units.omega * u0 + 0.5 * u0 * u0) / units.g;
  return { units, init: zonal((l) => u0 * Math.cos(l), (l) => 1 - drop * Math.sin(l) ** 2) };
}

/**
 * Williamson et al. (1992) test 6: the Rossby-Haurwitz wave of four lobes, over a depth of 8 km at
 * the poles. In a layer of fixed depth it would turn eastward unchanged at `rate` radians a day;
 * with a free surface it turns a little slower.
 */
export function rossbyHaurwitz(): { init: ShallowState; units: ReturnType<typeof earthUnits>; rate: number } {
  const units = earthUnits(8e3);
  const w = 7.848e-6 * DAY;
  const R = 4;
  const O = units.omega;
  const rate = (R * (3 + R) * w - 2 * O) / ((1 + R) * (2 + R));
  return {
    units, rate,
    init: (x, y, z) => {
      const c = Math.hypot(x, y);
      const lon = Math.atan2(y, x);
      const cR = c ** R;
      const A = 0.5 * w * (2 * O + w) * c * c + 0.25 * w * w * cR * cR * ((R + 1) * c * c + (2 * R * R - R - 2)) - 0.5 * w * w * R * R * c ** (2 * R - 2);
      const B = ((2 * (O + w) * w) / ((R + 1) * (R + 2))) * cR * (R * R + 2 * R + 2 - (R + 1) ** 2 * c * c);
      const C = 0.25 * w * w * cR * cR * ((R + 1) * c * c - (R + 2));
      const east = w * c + w * c ** (R - 1) * (R * z * z - c * c) * Math.cos(R * lon);
      const north = -w * R * c ** (R - 1) * z * Math.sin(R * lon);
      const [cl, sl] = [Math.cos(lon), Math.sin(lon)];
      return { h: 1 + (A + B * Math.cos(R * lon) + C * Math.cos(2 * R * lon)) / units.g, v: [-sl * east - z * cl * north, cl * east - z * sl * north, c * north] };
    },
  };
}

/**
 * Galewsky, Scott & Polvani (2004): a jet of 80 m/s between latitudes of about 26 and 64 degrees north,
 * in balance over a mean depth of 10 km. With `bump` a hill in the depth sets off its instability: of their 120 m, or of so many meters.
 */
export function galewskyJet(bump: boolean | number, peak = 80): { init: ShallowState; units: ReturnType<typeof earthUnits> } {
  const units = earthUnits(1e4);
  const l0 = Math.PI / 7;
  const l1 = Math.PI / 2 - l0;
  const en = Math.exp(-4 / (l1 - l0) ** 2);
  const umax = peak * units.speed;
  const u = (l: number) => (l <= l0 || l >= l1 ? 0 : (umax / en) * Math.exp(1 / ((l - l0) * (l - l1))));
  // The depth in balance, by Simpson's rule from the south, on a fine table with linear interpolation of
  // its smooth integral (4e-7 radians between points at the jet).
  const N = 20000;
  const tab = new Float64Array(N + 1);
  const dl = (l1 - l0) / N;
  const slope = (l: number) => (-u(l) * (2 * units.omega * Math.sin(l) + Math.tan(l) * u(l))) / units.g;
  for (let i = 0; i < N; i++) tab[i + 1] = tab[i] + (dl / 6) * (slope(l0 + i * dl) + 4 * slope(l0 + (i + 0.5) * dl) + slope(l0 + (i + 1) * dl));
  const dh = (l: number) => {
    const s = Math.min(N, Math.max(0, (l - l0) / dl));
    const i = Math.min(N - 1, Math.floor(s));
    return tab[i] + (s - i) * (tab[i + 1] - tab[i]);
  };
  // Its mean over the sphere is 1.
  let mean = 0;
  const M = 20000;
  for (let i = 0; i < M; i++) {
    const l = -Math.PI / 2 + ((i + 0.5) * Math.PI) / M;
    mean += (dh(l) * Math.cos(l) * Math.PI) / M / 2;
  }
  const base = zonal(u, (l) => 1 - mean + dh(l));
  const hill = (bump === true ? 120 : +bump) / 1e4;
  if (!hill) return { units, init: base };
  return {
    units,
    init: (x, y, z) => {
      const s = base(x, y, z);
      const lat = Math.atan2(z, Math.hypot(x, y));
      const lon = Math.atan2(y, x);
      return { v: s.v, h: s.h + hill * Math.cos(lat) * Math.exp(-((3 * lon) ** 2)) * Math.exp(-((15 * (Math.PI / 4 - lat)) ** 2)) };
    },
  };
}

/** A setup document's globe (domain.globe): the flow it starts from, the jet's top speed (m/s) and its hill (m). */
export interface GlobeSetup {
  flow?: 'jet' | 'zonal';
  peak?: number;
  bump?: number;
}
export const GLOBE_FLOWS = ['jet', 'zonal'] as const;
export const globeFlow = (s: GlobeSetup) => (s.flow === 'zonal' ? solidZonal() : galewskyJet(s.bump ?? 120, s.peak ?? 80));
