// The Earth's weather now, for a forecast (src/sphere/forecast.ts): the analysis that NOAA's Global Forecast System starts from every six
// hours, on a grid of half a degree. NOAA's public archive on Amazon S3 answers any web page and any range of bytes, so the page takes only
// the fields it needs (some 20 of 150 MB), found by the index beside each file. The files are GRIB2: this reads the one packing they use
// (data representation template 5.3, complex packing with spatial differencing) and refuses any other.

const ARCHIVE = 'https://noaa-gfs-bdp-pds.s3.amazonaws.com';
export const GFS_NX = 720;
export const GFS_NY = 361;
/** The pressures (hPa) taken, from the top; vapor from `DAMP` down. */
export const GFS_LEVELS = [10, 30, 50, 70, 100, 150, 200, 250, 300, 400, 500, 600, 700, 750, 800, 850, 900, 925, 950, 975, 1000] as const;
const DAMP = 100;
/** Hours between analyses, and how many to try back from the newest: each is there some four hours after its time. */
export const CYCLE_HOURS = 6;
const TRIES = 5;

/** Every field row by row from the north pole, east from Greenwich, half a degree apart. */
export interface Weather {
  /** The time it is the weather of. */
  time: Date;
  /** On each of GFS_LEVELS: temperature (K), vapor (its share of the air's mass) and the wind to the east and north (m/s). */
  T: Float32Array[];
  q: Float32Array[];
  u: Float32Array[];
  v: Float32Array[];
  /** At the ground: pressure (Pa), height (m), temperature of the surface (K), and 1 over land. */
  ps: Float32Array;
  ground: Float32Array;
  surface: Float32Array;
  land: Float32Array;
}

/** One field out of a GRIB2 message on the global grid of half a degree. */
export function readGrib(b: Uint8Array): Float32Array {
  const d = new DataView(b.buffer, b.byteOffset, b.byteLength);
  const bad = (why: string) => new Error(`the weather data: ${why}`);
  if (b.length < 20 || d.getUint32(0) !== 0x47524942 || b[7] !== 2) throw bad('not a GRIB2 message');
  // (Negative numbers in GRIB are a sign bit and a size.)
  const int16 = (at: number) => { const v = d.getUint16(at); return v & 0x8000 ? -(v & 0x7fff) : v; };
  const N = GFS_NX * GFS_NY;
  let five = 0;
  let seven = 0;
  for (let p = 16; p + 5 <= b.length && d.getUint32(p) !== 0x37373737; ) {
    const size = d.getUint32(p);
    if (size < 5 || p + size > b.length) throw bad('a message that is cut short');
    const s = b[p + 4];
    if (s === 3 && (d.getUint16(p + 12) !== 0 || d.getUint32(p + 30) !== GFS_NX || d.getUint32(p + 34) !== GFS_NY || d.getUint32(p + 46) !== 90e6 || d.getUint32(p + 50) !== 0 || b[p + 71] !== 0)) throw bad('a grid other than half a degree');
    if (s === 5) five = p;
    if (s === 6 && b[p + 5] !== 255) throw bad('a field with gaps');
    if (s === 7) seven = p;
    p += size;
  }
  if (!five || !seven) throw bad('a message without a field');
  if (d.getUint16(five + 9) !== 3 || d.getUint32(five + 5) !== N || b[five + 22] !== 0) throw bad('a packing that is not read here');
  const R = d.getFloat32(five + 11);
  const two = 2 ** int16(five + 15);
  const ten = 10 ** -int16(five + 17);
  const bits = b[five + 19];
  const groups = d.getUint32(five + 31);
  const [widthRef, widthBits, lengthRef, lengthStep, lengthLast, lengthBits, order, extra] = [b[five + 35], b[five + 36], d.getUint32(five + 37), b[five + 41], d.getUint32(five + 42), b[five + 46], b[five + 47], b[five + 48]];
  if (order < 1 || order > 2) throw bad('a packing that is not read here');
  let at = 8 * (seven + 5);
  const end = 8 * (seven + d.getUint32(seven));
  const take = (n: number): number => {
    if (at + n > end) throw bad('a field that is cut short');
    let v = 0;
    while (n > 0) {
      const free = 8 - (at & 7);
      const k = Math.min(free, n);
      v = v * (1 << k) + ((b[at >> 3] >> (free - k)) & ((1 << k) - 1));
      at += k;
      n -= k;
    }
    return v;
  };
  const signed = () => { const sign = take(1); const v = take(8 * extra - 1); return sign ? -v : v; };
  const whole = () => { at = (at + 7) & ~7; };
  const start = Array.from({ length: order }, signed);
  const least = signed();
  const list = (n: number) => { const a = Float64Array.from({ length: groups }, () => take(n)); whole(); return a; };
  const refs = list(bits);
  const widths = list(widthBits);
  const lengths = list(lengthBits);
  const out = new Float32Array(N);
  let i = 0;
  let [a, c] = [0, 0]; // the values one and two before
  for (let g = 0; g < groups; g++) {
    const w = widthRef + widths[g];
    const n = g === groups - 1 ? lengthLast : lengthRef + lengthStep * lengths[g];
    if (i + n > N) throw bad('a field of another size');
    for (let k = 0; k < n; k++, i++) {
      const x = refs[g] + (w ? take(w) : 0);
      const f = i < order ? start[i] : order === 1 ? x + least + a : x + least + 2 * a - c;
      c = a;
      a = f;
      out[i] = (R + f * two) * ten;
    }
  }
  if (i !== N) throw bad('a field of another size');
  return out;
}

/** Where the fields lie in a file: by 'NAME:level', their first byte and the byte after. */
export function readIndex(text: string): Map<string, [number, number]> {
  const rows = text.split('\n').filter(Boolean).map((l) => l.split(':'));
  const out = new Map<string, [number, number]>();
  rows.forEach((r, i) => {
    if (i + 1 < rows.length && !out.has(`${r[3]}:${r[4]}`)) out.set(`${r[3]}:${r[4]}`, [+r[1], +rows[i + 1][1]]);
  });
  return out;
}

const two = (n: number) => String(n).padStart(2, '0');
/** The file of the analysis at a time. */
export const gfsFile = (t: Date): string => {
  const h = two(t.getUTCHours());
  return `${ARCHIVE}/gfs.${t.getUTCFullYear()}${two(t.getUTCMonth() + 1)}${two(t.getUTCDate())}/${h}/atmos/gfs.t${h}z.pgrb2.0p50.f000`;
};
/** The last analysis time at or before a moment. */
export const cycleAt = (ms: number): Date => new Date(Math.floor(ms / (CYCLE_HOURS * 3600e3)) * CYCLE_HOURS * 3600e3);

const SURFACE = { ps: 'PRES:surface', ground: 'HGT:surface', surface: 'TMP:surface', land: 'LAND:surface' } as const;

async function answer(url: string, init?: RequestInit): Promise<Response> {
  try {
    return await fetch(url, init);
  } catch {
    throw new Error('the weather data could not be fetched from NOAA’s archive: is this computer online?');
  }
}

/** The index of the newest analysis that is there, or of the one at a given time, and that time. */
async function findCycle(at?: Date): Promise<{ time: Date; index: Map<string, [number, number]> }> {
  const last = at ?? cycleAt(Date.now());
  for (let i = 0; i < (at ? 1 : TRIES); i++) {
    const time = new Date(+last - i * CYCLE_HOURS * 3600e3);
    const r = await answer(`${gfsFile(time)}.idx`);
    if (!r.ok) continue;
    const index = readIndex(await r.text());
    // (A file still on its way up has a short index, or none.)
    if (index.has('TMP:1000 mb') && index.has(SURFACE.land)) return { time, index };
  }
  throw new Error(at ? `NOAA’s archive has no weather for ${at.toISOString().slice(0, 13)}:00 UTC` : 'NOAA’s archive has no weather of the last day');
}

/** Fetch the weather at an analysis time, or the newest there is. `progress` is told the share that has come. */
async function fetchWeather(at: Date | undefined, progress: (share: number) => void): Promise<Weather> {
  const { time, index } = await findCycle(at);
  const file = gfsFile(time);
  const N = GFS_NX * GFS_NY;
  const w: Weather = { time, T: [], q: [], u: [], v: [], ps: new Float32Array(0), ground: new Float32Array(0), surface: new Float32Array(0), land: new Float32Array(0) };
  const jobs: { name: string; put: (f: Float32Array) => void }[] = [];
  GFS_LEVELS.forEach((p, k) => {
    for (const [key, name] of [['T', 'TMP'], ['u', 'UGRD'], ['v', 'VGRD'], ['q', 'SPFH']] as const) {
      if (key === 'q' && p < DAMP) w.q[k] = new Float32Array(N).fill(3e-6);
      else jobs.push({ name: `${name}:${p} mb`, put: (f) => (w[key][k] = f) });
    }
  });
  for (const [key, name] of Object.entries(SURFACE) as [keyof typeof SURFACE, string][]) jobs.push({ name, put: (f) => (w[key] = f) });
  const all = jobs.length;
  let done = 0;
  const worker = async () => {
    for (let j = jobs.shift(); j; j = jobs.shift()) {
      const range = index.get(j.name);
      if (!range) throw new Error(`the weather data: no ${j.name}`);
      const r = await answer(file, { headers: { range: `bytes=${range[0]}-${range[1] - 1}` } });
      if (r.status !== 206) throw new Error(`the weather data: ${r.status} from NOAA’s archive`);
      j.put(readGrib(new Uint8Array(await r.arrayBuffer())));
      progress(++done / all);
    }
  };
  await Promise.all(Array.from({ length: 6 }, worker));
  return w;
}

/** How long the newest analysis is taken to be the newest. */
const FRESH = 30 * 60e3;
let kept: { key: string; asked: number; weather: Promise<Weather> } | null = null;
/**
 * The weather `back` hours before the newest analysis (0: the newest), or at a time given ('2026-12-31T12'). The last one asked for is kept.
 */
export async function loadWeather(o: { back?: number; cycle?: string }, progress: (share: number) => void = () => {}): Promise<Weather> {
  const key = weatherKey(o);
  if (kept?.key === key && (o.cycle || Date.now() - kept.asked < FRESH)) return kept.weather;
  const weather = (async () => {
    if (o.cycle) return fetchWeather(cycleOf(o.cycle), progress);
    if (!o.back) return fetchWeather(undefined, progress);
    const { time } = await findCycle();
    return fetchWeather(cycleAt(+time - o.back * 3600e3), progress);
  })();
  const mine = (kept = { key, asked: Date.now(), weather });
  weather.catch(() => { if (kept === mine) kept = null; });
  return weather;
}
export const weatherKey = (o: { back?: number; cycle?: string }): string => o.cycle || `-${Math.round((o.back ?? 0) / CYCLE_HOURS)}`;
/** An analysis time as a setup writes it, '2026-12-31T12' (UTC), and back. */
export function cycleOf(text: string): Date {
  const m = /^(\d{4}-\d\d-\d\d)T(\d\d)$/.exec(text);
  const t = m ? Date.parse(`${m[1]}T${m[2]}:00:00Z`) : NaN;
  if (Number.isNaN(t) || +cycleAt(t) !== t) throw new Error(`A forecast starts at 00, 06, 12 or 18 UTC, written as 2026-12-31T12: not ${text}`);
  return new Date(t);
}
export const cycleText = (t: Date): string => t.toISOString().slice(0, 13);
