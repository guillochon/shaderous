// The height of the land around one place, finer than the page's own map of the whole Earth (src/sphere/earth_map.ts): 2.4 km between
// points at the equator, less elsewhere. They are the public elevation tiles of the AWS Open Data program (SRTM, GMTED2010, ETOPO1 and others,
// put together by Mapzen), squares of the Mercator map whose colors hold the height. A request names squares 600 km wide, not the place.

const TILES = 'https://s3.amazonaws.com/elevation-tiles-prod/terrarium';
const ZOOM = 6;
const SIDE = 256;
const ALL = 2 ** ZOOM;
/** Degrees around the place that are to be covered, north and south; as far east and west. */
const REACH = 5;
/** The width, in points, over which the map of the whole Earth takes over at the edges. */
const EDGE = 48;
const RAD = Math.PI / 180;

export interface NearLand {
  /** The height (m, under 0 at sea) at a longitude and latitude in degrees, and how far it stands in for the coarse map's: 1 inside, 0 at the edges and beyond. */
  at: (lon: number, lat: number) => [height: number, share: number];
}

/** Points of the Mercator map, east from 180 degrees west and down from its northern edge. */
export const mercator = (lon: number, lat: number): [number, number] => {
  const l = Math.max(-85, Math.min(85, lat)) * RAD;
  return [((lon + 180) / 360) * ALL * SIDE, (0.5 - Math.asinh(Math.tan(l)) / (2 * Math.PI)) * ALL * SIDE];
};

/** The heights of a patch of the map whose first point is (x0, y0), `width` points wide. */
export function nearLand(heights: Float32Array, width: number, x0: number, y0: number): NearLand {
  const rows = heights.length / width;
  const around = ALL * SIDE;
  return {
    at: (lon, lat) => {
      const [x, y] = mercator(lon, lat);
      // (Points stand at the middles of their squares.)
      const a = (((x - x0) % around) + around) % around - 0.5;
      const b = y - y0 - 0.5;
      const share = Math.min(1, Math.min(a, b, width - 1 - a, rows - 1 - b) / EDGE);
      if (!(share > 0) || Math.abs(lat) > 84) return [0, 0];
      const [i, j] = [Math.min(width - 2, Math.floor(a)), Math.min(rows - 2, Math.floor(b))];
      const [t, s] = [a - i, b - j];
      const q = width * j + i;
      return [(1 - s) * ((1 - t) * heights[q] + t * heights[q + 1]) + s * ((1 - t) * heights[q + width] + t * heights[q + width + 1]), share];
    },
  };
}

async function tile(x: number, y: number): Promise<Uint8ClampedArray> {
  const r = await fetch(`${TILES}/${ZOOM}/${x}/${y}.png`);
  if (!r.ok) throw new Error(`the map of the land: ${r.status}`);
  const image = await createImageBitmap(await r.blob(), { colorSpaceConversion: 'none', premultiplyAlpha: 'none' });
  const g = new OffscreenCanvas(SIDE, SIDE).getContext('2d', { willReadFrequently: true })!;
  g.drawImage(image, 0, 0);
  return g.getImageData(0, 0, SIDE, SIDE).data;
}

let kept: { key: string; land: Promise<NearLand | null> } | null = null;
/** The land around a place; null where there is none to be had (near a pole, off the network, or outside a browser): the coarse map then serves. */
export function loadNearLand(lon: number, lat: number): Promise<NearLand | null> {
  if (typeof OffscreenCanvas === 'undefined' || Math.abs(lat) > 78) return Promise.resolve(null);
  const wide = REACH / Math.cos(lat * RAD);
  const [[west, north], [east, south]] = [mercator(lon - wide, lat + REACH), mercator(lon + wide, lat - REACH)].map((p) => p.map((v) => Math.floor(v / SIDE)));
  const [w, h] = [east - west + 1, south - north + 1];
  const key = [west, north, w, h].join('/');
  if (kept?.key === key) return kept.land;
  const heights = new Float32Array(w * h * SIDE * SIDE);
  const land = Promise.all(Array.from({ length: w * h }, async (_, k) => {
    const [i, j] = [k % w, Math.floor(k / w)];
    const c = await tile((((west + i) % ALL) + ALL) % ALL, north + j);
    for (let b = 0; b < SIDE; b++)
      for (let a = 0; a < SIDE; a++) {
        const q = 4 * (SIDE * b + a);
        heights[w * SIDE * (j * SIDE + b) + i * SIDE + a] = 256 * c[q] + c[q + 1] + c[q + 2] / 256 - 32768;
      }
  })).then(() => nearLand(heights, w * SIDE, west * SIDE, north * SIDE)).catch((e) => {
    console.warn('The fine map of the land did not load; the coarse one serves', e);
    if (kept === mine) kept = null;
    return null;
  });
  const mine = (kept = { key, land });
  return land;
}
