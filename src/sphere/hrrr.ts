// The weather over and around the contiguous United States in fine detail, for a forecast's start (src/sphere/forecast.ts): the analysis that NOAA's High-Resolution
// Rapid Refresh starts from every hour, at points 3 km apart. It takes in what the weather radars see, and holds the clouds, rain and snow in the air. The page takes
// a window around the place out of the public archive on Amazon S3: some 75 of 400 MB. The grid is a Lambert conformal map (Snyder 1987, Map Projections, section 15).
import { packed, readIndex, takeGrib, type Packed } from './gfs';

const ARCHIVE = 'https://noaa-hrrr-bdp-pds.s3.amazonaws.com';
export const HRRR_NX = 1799;
export const HRRR_NY = 1059;
/** The pressures (hPa) taken, from the top. */
export const HRRR_LEVELS = [100, 150, 200, 250, 300, 350, 400, 450, 500, 550, 600, 650, 700, 750, 800, 850, 875, 900, 925, 950, 975, 1000] as const;
const STEP = 3000; // m between points
const RADIUS = 6371229; // m, the archive's Earth
const RAD = Math.PI / 180;
const PARALLEL = 38.5 * RAD; // where the map touches the globe
const MERIDIAN = -97.5;
const FIRST = [-122.719528, 21.138123]; // the longitude and latitude of its first point, in the southwest
const CONE = Math.sin(PARALLEL);
const reach = (lat: number) => (RADIUS * Math.cos(PARALLEL) * (Math.tan(Math.PI / 4 + PARALLEL / 2) / Math.tan(Math.PI / 4 + (lat * RAD) / 2)) ** CONE) / CONE;
const flat = (lon: number, lat: number): [number, number] => {
  const r = reach(lat);
  const a = CONE * turn(lon);
  return [r * Math.sin(a), -r * Math.cos(a)];
};
/** Radians east of the map's middle meridian. */
const turn = (lon: number) => ((((lon - MERIDIAN + 180) % 360) + 360) % 360 - 180) * RAD;
const ORIGIN = flat(FIRST[0], FIRST[1]);
/** Where a longitude and latitude (degrees) lie on the grid, in points east and north of the first. */
export function hrrrPoint(lon: number, lat: number): [number, number] {
  const [x, y] = flat(lon, Math.max(-60, Math.min(89.9, lat)));
  return [(x - ORIGIN[0]) / STEP, (y - ORIGIN[1]) / STEP];
}

/** Points from the place to the sides of the window taken: 1200 km. */
const HALF = 400;
/** Points over which it gives way to the global analysis at its edges: 300 km. */
const EDGE = 100;

/** A window of the analysis, row by row from the south: `nx` points a row, from the grid's point (x0, y0). */
export interface Region {
  x0: number;
  y0: number;
  nx: number;
  ny: number;
  /** On each of HRRR_LEVELS: temperature (K), vapor, the wind along the grid's rows and across them (m/s), cloud (water and ice) and what falls (rain, snow, graupel), as shares of the air's mass. */
  T: Packed[];
  q: Packed[];
  u: Packed[];
  v: Packed[];
  cloud: Packed[];
  falling: Packed[];
  /** At the ground: pressure (Pa) and height (m). */
  ps: Float32Array;
  ground: Float32Array;
}

/** The window around a place; null where the grid does not reach it, or only its fading edge would. */
export function hrrrWindow(lon: number, lat: number): Pick<Region, 'x0' | 'y0' | 'nx' | 'ny'> | null {
  const [i, j] = hrrrPoint(lon, lat).map(Math.round);
  if (!(Math.min(i, j, HRRR_NX - 1 - i, HRRR_NY - 1 - j) >= EDGE)) return null;
  const [x0, y0] = [Math.max(0, i - HALF), Math.max(0, j - HALF)];
  return { x0, y0, nx: Math.min(HRRR_NX, i + HALF + 1) - x0, ny: Math.min(HRRR_NY, j + HALF + 1) - y0 };
}

/** Where a place lies in a window: its four points and their weights, how far the window stands in for the global analysis there (0 to 1), and the cosine and sine that turn its winds east and north. */
export function inRegion(w: Pick<Region, 'x0' | 'y0' | 'nx' | 'ny'>, lon: number, lat: number, at: Int32Array, by: Float64Array): { share: number; cos: number; sin: number } {
  const [a, b] = hrrrPoint(lon, lat);
  const [x, y] = [a - w.x0, b - w.y0];
  const s = Math.min(1, Math.min(x, y, w.nx - 1 - x, w.ny - 1 - y) / EDGE);
  if (!(s > 0)) return { share: 0, cos: 1, sin: 0 };
  const [i, j] = [Math.min(w.nx - 2, Math.floor(x)), Math.min(w.ny - 2, Math.floor(y))];
  const [t, r] = [x - i, y - j];
  const q = w.nx * j + i;
  at[0] = q; at[1] = q + 1; at[2] = q + w.nx; at[3] = q + w.nx + 1;
  by[0] = (1 - r) * (1 - t); by[1] = (1 - r) * t; by[2] = r * (1 - t); by[3] = r * t;
  const angle = CONE * turn(lon);
  return { share: s * s * (3 - 2 * s), cos: Math.cos(angle), sin: Math.sin(angle) };
}

const two = (n: number) => String(n).padStart(2, '0');
export const hrrrFile = (t: Date): string => {
  const h = two(t.getUTCHours());
  return `${ARCHIVE}/hrrr.${t.getUTCFullYear()}${two(t.getUTCMonth() + 1)}${two(t.getUTCDate())}/conus/hrrr.t${h}z.wrfprsf00.grib2`;
};

/** One field out of a message on the whole grid. */
export const readHrrr = (b: Uint8Array): Float32Array =>
  takeGrib(b, HRRR_NX * HRRR_NY, (d, p) => d.getUint16(p + 12) === 30 && d.getUint32(p + 30) === HRRR_NX && d.getUint32(p + 34) === HRRR_NY && d.getUint32(p + 38) === 21138123 && d.getUint32(p + 42) === 237280472 && (d.getUint8(p + 46) & 8) === 8 && d.getUint32(p + 47) === 38500000 && d.getUint32(p + 51) === 262500000 && d.getUint32(p + 55) === 1000 * STEP && d.getUint8(p + 64) === 64, 'a grid other than the 3 km one');

async function fetchRegion(time: Date, lon: number, lat: number, progress: (share: number) => void): Promise<Region | null> {
  const w = hrrrWindow(lon, lat);
  if (!w) return null;
  const { x0, y0, nx, ny } = w;
  const file = hrrrFile(time);
  const ask = async (url: string, init?: RequestInit) => {
    const r = await fetch(url, init).catch(() => null);
    if (!r?.ok) throw new Error(`NOAA’s archive has no 3 km weather for ${time.toISOString().slice(0, 13)}:00 UTC${r ? '' : ', or this computer is not online'}`);
    return r;
  };
  const index = readIndex(await (await ask(`${file}.idx`)).text());
  const cut = (f: Float32Array) => {
    const out = new Float32Array(nx * ny);
    for (let j = 0; j < ny; j++) out.set(f.subarray(HRRR_NX * (y0 + j) + x0, HRRR_NX * (y0 + j) + x0 + nx), nx * j);
    return out;
  };
  const region: Region = { ...w, T: [], q: [], u: [], v: [], cloud: [], falling: [], ps: new Float32Array(0), ground: new Float32Array(0) };
  // Fields of a level that lie side by side in the file are asked for as one.
  const names = [...HRRR_LEVELS.map((p) => ['TMP', 'SPFH', 'UGRD', 'VGRD', 'CLMR', 'CIMIXR', 'RWMR', 'SNMR', 'GRLE'].map((n) => `${n}:${p} mb`)), ['PRES:surface', 'HGT:surface']];
  const jobs = names.flatMap((group) => {
    const runs: { name: string; from: number; to: number }[][] = [];
    for (const f of group.map((name) => { const r = index.get(name); if (!r) throw new Error(`the weather data: no ${name}`); return { name, from: r[0], to: r[1] }; }).sort((a, b) => a.from - b.from)) {
      const last = runs[runs.length - 1];
      if (last && last[last.length - 1].to === f.from) last.push(f);
      else runs.push([f]);
    }
    return runs;
  });
  const wet = HRRR_LEVELS.map(() => [new Float32Array(nx * ny), new Float32Array(nx * ny)]);
  const put = (name: string, f: Float32Array) => {
    const [what, where] = name.split(':');
    if (where === 'surface') { region[what === 'PRES' ? 'ps' : 'ground'] = f; return; }
    const k = HRRR_LEVELS.indexOf(parseInt(where, 10) as (typeof HRRR_LEVELS)[number]);
    const key = ({ TMP: 'T', SPFH: 'q', UGRD: 'u', VGRD: 'v' } as const)[what as 'TMP'];
    if (key) region[key][k] = packed(f);
    else { const sum = wet[k][what === 'CLMR' || what === 'CIMIXR' ? 0 : 1]; for (let i = 0; i < f.length; i++) sum[i] += Math.max(0, f[i]); }
  };
  const all = jobs.length;
  let done = 0;
  const worker = async () => {
    for (let j = jobs.shift(); j; j = jobs.shift()) {
      const r = await ask(file, { headers: { range: `bytes=${j[0].from}-${j[j.length - 1].to - 1}` } });
      if (r.status !== 206) throw new Error(`the weather data: ${r.status} from NOAA’s archive`);
      const b = new Uint8Array(await r.arrayBuffer());
      for (const f of j) put(f.name, cut(readHrrr(b.subarray(f.from - j[0].from, f.to - j[0].from))));
      progress(++done / all);
    }
  };
  await Promise.all(Array.from({ length: 6 }, worker));
  region.cloud = wet.map((x) => packed(x[0]));
  region.falling = wet.map((x) => packed(x[1]));
  return region;
}

let kept: { key: string; region: Promise<Region | null> } | null = null;
/** The window around a place at an hour, null where the grid does not reach. The last one asked for is kept. */
export function loadRegion(time: Date, lon: number, lat: number, progress: (share: number) => void = () => {}): Promise<Region | null> {
  const key = `${+time} ${lon} ${lat}`;
  if (kept?.key === key) return kept.region;
  const mine = (kept = { key, region: fetchRegion(time, lon, lat, progress) });
  mine.region.catch(() => { if (kept === mine) kept = null; });
  return mine.region;
}
