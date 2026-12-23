// The ground of a planet with mountains (domain.globe.terrain; plans/planet-weather.md stage 10): heights in meters over
// a point of the unit sphere.
import { EARTH_LAND } from './earth_land';

export const TERRAINS = ['flat', 'mountain', 'earth'] as const;
export type Terrain = (typeof TERRAINS)[number];
export type Heights = (x: number, y: number, z: number) => number;

/** The mountain of Williamson et al. (1992) test 5: a cone 2000 m high at 90 degrees west, 30 north, whose foot is 20 degrees from its top in longitude and latitude. */
export const CONE = { height: 2000, lon: -Math.PI / 2, lat: Math.PI / 6, foot: Math.PI / 9 };
const cone: Heights = (x, y, z) => {
  let dl = Math.atan2(y, x) - CONE.lon;
  if (dl > Math.PI) dl -= 2 * Math.PI;
  const r = Math.min(CONE.foot, Math.hypot(dl, Math.asin(Math.min(1, Math.max(-1, z))) - CONE.lat));
  return CONE.height * (1 - r / CONE.foot);
};

/** The Earth's land at every degree, m: 0 at sea. */
let land: Float32Array | null = null;
export function earthLand(): Float32Array {
  if (land) return land;
  const b = Uint8Array.from(atob(EARTH_LAND), (c) => c.charCodeAt(0));
  land = new Float32Array(180 * 360);
  for (let i = 0, k = 0; k < b.length; k++) {
    if (b[k]) land[i++] = 40 * b[k];
    else i += b[++k];
  }
  return land;
}
/** Between the four nearest of them. */
const earth: Heights = (x, y, z) => {
  const E = earthLand();
  const f = (Math.asin(Math.min(1, Math.max(-1, z))) * 180) / Math.PI + 89.5;
  const g = (Math.atan2(y, x) * 180) / Math.PI + 179.5;
  const [j, i] = [Math.floor(f), Math.floor(g)];
  const [s, t] = [f - j, g - i];
  // (Past a pole, the row on its other side.)
  const at = (a: number, b: number) => (a < 0 || a > 179 ? E[360 * Math.min(179, Math.max(0, a)) + ((b + 540) % 360)] : E[360 * a + ((b + 360) % 360)]);
  return (1 - s) * ((1 - t) * at(j, i) + t * at(j, i + 1)) + s * ((1 - t) * at(j + 1, i) + t * at(j + 1, i + 1));
};

/** The highest of each terrain, m. */
export const HIGHEST: Record<Terrain, number> = { flat: 0, mountain: CONE.height, earth: 5400 };
/** The heights of a terrain, `relief` times their own; null for level ground. */
export function terrainHeights(kind: Terrain | undefined, relief = 1): Heights | null {
  if (!kind || kind === 'flat' || !(relief > 0)) return null;
  const f = kind === 'earth' ? earth : cone;
  return (x, y, z) => relief * f(x, y, z);
}
