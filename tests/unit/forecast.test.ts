// The weather that a forecast starts from: NOAA's files (src/sphere/gfs.ts), the land around a place (src/sphere/near_land.ts),
// and the air made of both (src/sphere/forecast.ts).
import { describe, expect, it } from 'vitest';
import { RefAtmosphere } from '../../src/reference/atmosphere';
import { checkSetup } from '../../src/setup/check';
import { presetSpec } from '../../src/presets';
import { cloneSetup } from '../../src/setup/spec';
import { seaUnderLand, weatherAir } from '../../src/sphere/forecast';
import { airFlow } from '../../src/sphere/flows';
import { cycleAt, cycleOf, cycleText, GFS_LEVELS, GFS_NX, GFS_NY, gfsFile, packed, readGrib, readIndex, weatherKey, type Weather } from '../../src/sphere/gfs';
import { buildGlobe, zoomOn } from '../../src/sphere/grid';
import { HRRR_LEVELS, HRRR_NX, HRRR_NY, hrrrFile, hrrrPoint, hrrrWindow, inRegion, readHrrr, type Region } from '../../src/sphere/hrrr';
import { mercator, nearLand } from '../../src/sphere/near_land';
import { surfaceTable } from '../../src/sphere/moist';
import land from './fixtures/gfs_land.json';

const N = GFS_NX * GFS_NY;
const point = (lon: number, lat: number) => GFS_NX * Math.round(2 * (90 - lat)) + (Math.round(2 * (lon + 360)) % GFS_NX);
const on = (lon: number, lat: number): [number, number, number] => {
  const [a, b] = [(lon * Math.PI) / 180, (lat * Math.PI) / 180];
  return [Math.cos(b) * Math.cos(a), Math.cos(b) * Math.sin(a), Math.sin(b)];
};

describe('the weather files', () => {
  const bytes = Uint8Array.from(atob(land.grib), (c) => c.charCodeAt(0));
  it('unpacks a field: the land mask has the land where it is', () => {
    const mask = readGrib(bytes);
    expect(mask.length).toBe(N);
    expect(mask.every((v) => v >= 0 && v <= 1)).toBe(true);
    for (const [lon, lat] of [[-110, 40], [10, 50], [135, -25], [0, -85], [87, 28]] as const) expect(mask[point(lon, lat)], `${lon} ${lat}`).toBe(1);
    for (const [lon, lat] of [[-140, 35], [-40, 20], [80, -30], [0, 89]] as const) expect(mask[point(lon, lat)], `${lon} ${lat}`).toBe(0);
    // Land covers 29% of the Earth.
    let [s, w] = [0, 0];
    mask.forEach((v, q) => { const c = Math.sin((Math.floor(q / GFS_NX) * Math.PI) / (GFS_NY - 1)); s += v * c; w += c; });
    expect(s / w).toBeGreaterThan(0.28);
    expect(s / w).toBeLessThan(0.35);
  });
  it('refuses what it cannot read', () => {
    expect(() => readGrib(new Uint8Array(100))).toThrow(/GRIB2/);
    expect(() => readGrib(bytes.slice(0, 6000))).toThrow(/cut short/);
    const other = bytes.slice();
    // (Section 5 follows sections 1, 3 and 4, each with its length in front.)
    const d = new DataView(other.buffer);
    let p = 16;
    while (other[p + 4] !== 5) p += d.getUint32(p);
    other[p + 10] = 0;
    expect(() => readGrib(other)).toThrow(/packing/);
  });
  it('finds the bytes of a field in the index', () => {
    const index = readIndex('1:0:d=2026123112:PRMSL:mean sea level:anl:\n2:990253:d=2026123112:CLMR:1 hybrid level:anl:\n3:1079774:d=2026123112:TMP:500 mb:anl:\n');
    expect(index.get('CLMR:1 hybrid level')).toEqual([990253, 1079774]);
    expect(index.has('TMP:500 mb')).toBe(false); // the last one's end is not known
  });
  it('knows the times of the analyses', () => {
    expect(cycleAt(Date.UTC(2026, 11, 31, 17, 59)).toISOString()).toBe('2026-12-31T12:00:00.000Z');
    expect(cycleText(cycleOf('2027-01-01T00'))).toBe('2027-01-01T00');
    expect(gfsFile(cycleOf('2027-01-01T06'))).toMatch(/gfs\.20270101\/06\/atmos\/gfs\.t06z\.pgrb2\.0p25\.f000$/);
    for (const bad of ['2026-12-31', '2026-12-31T13', 'yesterday', '2026-13-31T12']) expect(() => cycleOf(bad), bad).toThrow();
    expect(weatherKey({ back: 0 })).toBe(weatherKey({}));
    expect(weatherKey({ back: 24 })).not.toBe(weatherKey({}));
    expect(weatherKey({ coarse: true })).not.toBe(weatherKey({}));
    expect(gfsFile(cycleOf('2026-12-31T12'), true)).toContain('/gfs.20261231/12/atmos/gfs.t12z.pgrb2.0p50.f000');
    const f = Float32Array.from({ length: 1000 }, (_, i) => 200 + 100 * Math.sin(i));
    const p = packed(f);
    f.forEach((x, i) => expect(Math.abs(p.low + p.step * p.code[i] - x)).toBeLessThan(0.0016));
    expect(weatherKey({ back: 24, cycle: '2026-12-31T12' })).toBe('2026-12-31T12');
    const doc = cloneSetup(presetSpec('local-forecast')!);
    doc.domain!.globe!.cycle = 'noon';
    expect(checkSetup(doc).some((i) => i.level === 'error' && i.path === 'domain.globe.cycle')).toBe(true);
    doc.domain!.globe!.cycle = '2026-12-31T12';
    expect(checkSetup(doc).filter((i) => i.level === 'error')).toEqual([]);
  });
});

describe('the 3 km analysis of the United States', () => {
  it('has its points where the archive says: the corners of its map', () => {
    for (const [lon, lat, i, j] of [[-122.719528, 21.138123, 0, 0], [-60.917193, 47.842195, HRRR_NX - 1, HRRR_NY - 1], [-134.09548, 47.838623, 0, HRRR_NY - 1], [-72.289719, 21.140547, HRRR_NX - 1, 0]]) {
      const [x, y] = hrrrPoint(lon, lat);
      expect(x).toBeCloseTo(i, 3);
      expect(y).toBeCloseTo(j, 3);
    }
  });
  it('is taken around a place it reaches, whole in the middle and gone at the edges', () => {
    for (const [lon, lat] of [[2, 48], [-155, 20], [-117, -33], [151, -34], [100, 40]]) expect(hrrrWindow(lon, lat), `${lon} ${lat}`).toBeNull();
    const w = hrrrWindow(-117.16, 32.72)!;
    const [at, by] = [new Int32Array(4), new Float64Array(4)];
    expect(inRegion(w, -117.16, 32.72, at, by).share).toBe(1);
    expect(by.reduce((a, b) => a + b)).toBeCloseTo(1, 12);
    expect(Math.max(...at)).toBeLessThan(w.nx * w.ny);
    expect(inRegion(w, -80, 40, at, by).share).toBe(0);
    expect(hrrrFile(cycleOf('2026-12-31T06'))).toMatch(/hrrr\.20261231\/conus\/hrrr\.t06z\.wrfprsf00\.grib2$/);
    expect(() => readHrrr(Uint8Array.from(atob(land.grib), (c) => c.charCodeAt(0)))).toThrow(/3 km/);
  });
});

describe('the land around a place', () => {
  it('is read between the points of the map, and gives way to the coarse map at the edges', () => {
    const [x, y] = mercator(-117, 33);
    const [x0, y0] = [Math.floor(x) - 200, Math.floor(y) - 200];
    // A slope to the east: 3 m from each point to the next.
    const m = nearLand(Float32Array.from({ length: 400 * 400 }, (_, q) => 3 * (q % 400)), 400, x0, y0);
    const [h, share] = m.at(-117, 33);
    expect(share).toBe(1);
    expect(h).toBeCloseTo(3 * (x - x0 - 0.5), 6);
    expect(m.at(-100, 33)[1]).toBe(0);
    expect(m.at(-117, -33)[1]).toBe(0);
    // Across the date line.
    const [dx, dy] = mercator(179.9, 0);
    const far = nearLand(new Float32Array(400 * 400).fill(7), 400, Math.floor(dx) - 200, Math.floor(dy) - 200);
    expect(far.at(-179.9, 0)).toEqual([7, 1]);
  });
});

describe('the air of a forecast', () => {
  // Weather made up: a wind that turns with the planet, air that cools with height, and a sea at 290 K beside land west of Greenwich.
  const field = (f: (lon: number, lat: number) => number) => Float32Array.from({ length: N }, (_, q) => f(((q % GFS_NX) / 2 + 180) % 360 - 180, 90 - Math.floor(q / GFS_NX) / 2));
  const warmth = (p: number) => Math.max(210, 288 * (p / 1000) ** 0.19);
  const weather: Weather = {
    nx: GFS_NX, ny: GFS_NY,
    time: new Date(0),
    T: GFS_LEVELS.map((p) => packed(new Float32Array(N).fill(warmth(p)))),
    q: GFS_LEVELS.map((p) => packed(new Float32Array(N).fill(0.006 * (p / 1000) ** 3))),
    u: GFS_LEVELS.map(() => packed(field((_, lat) => 10 * Math.cos((lat * Math.PI) / 180)))),
    v: GFS_LEVELS.map(() => packed(new Float32Array(N))),
    ps: new Float32Array(N).fill(100000),
    ground: new Float32Array(N),
    surface: field((lon) => (lon < 0 ? 310 : 290)),
    land: field((lon) => (lon < 0 ? 1 : 0)),
  };
  const flat = { width: 36, height: 18, step: 10, lon: -180, lat: -85, code: new Int16Array(36 * 18).fill(1) };
  const near = (h: number) => ({ at: (): [number, number] => [h, 1] });
  const K = 20;
  const made = (h: number, relief = 1) => weatherAir(K, { weather, map: flat, near: near(h), sea: seaUnderLand(weather) }, relief);

  it('carries the sea on under the land beside it, and no farther than that', () => {
    const sea = seaUnderLand(weather);
    expect(sea[point(30, 10)]).toBe(290);
    expect(sea[point(-3, 10)]).toBe(290);
    expect(sea[point(-60, 10)]).toBe(310);
  });
  it('has the wind, the temperature, the vapor and the pressure of the weather', () => {
    const a = made(-5);
    const s = new Float64Array(5 * K);
    const q = new Float64Array(K);
    const [x, y, z] = on(20, 40);
    a.init.sample(x, y, z, s, 0);
    a.moist!.vapor(x, y, z, q);
    let p = 0;
    for (let k = 0; k < K; k++) {
      const d = s[5 * k];
      const [u, v] = [(-y * s[5 * k + 1] + x * s[5 * k + 2]) / Math.hypot(x, y), s[5 * k + 3] / Math.hypot(x, y)].map((w) => w / d / a.speed);
      expect(u).toBeCloseTo(10 * Math.cos((40 * Math.PI) / 180), 3);
      expect(v).toBeCloseTo(0, 6);
      const mid = 1000 * (p + 0.5 * d);
      if (mid > 100) expect(q[k] / (0.006 * (mid / 1000) ** 3)).toBeCloseTo(1, 0);
      expect(q[k]).toBeGreaterThan(0);
      p += d;
    }
    expect(p).toBeCloseTo(1, 9);
  });
  it('has less air over higher ground: some 120 hPa less at 1000 m', () => {
    const s = new Float64Array(5 * K);
    const a = made(1000);
    const place = on(-20, 40);
    const ground = a.init.ground!(...place);
    expect(ground / a.gravity).toBeCloseTo(1000, 6);
    a.init.sample(...place, s, ground);
    let p = 0;
    for (let k = 0; k < K; k++) p += s[5 * k];
    expect(p).toBeGreaterThan(0.875);
    expect(p).toBeLessThan(0.895);
    expect(made(1000, 0).init.ground).toBeUndefined();
  });
  it('tells land from sea by the fine map, but for valleys under the sea’s level', () => {
    const at = (h: number, lon: number) => made(h).moist!.surface!(...on(lon, 40));
    expect(at(-5, 20)).toBeCloseTo(290, 4); // sea
    expect(at(5, 20)).toBe(0); // an island the weather's grid does not have
    expect(at(-5, -20)).toBe(0); // a valley inland
    expect(at(-5, -0.25)).toBeCloseTo(290, 4); // a bay in the shore
  });
  it('is still, standard air until the weather is there', () => {
    const a = airFlow({ flow: 'forecast', layers: K });
    const s = new Float64Array(5 * K);
    a.init.sample(...on(0, 40), s, 0);
    let p = 0;
    for (let k = 0; k < K; k++) { p += s[5 * k]; expect(Math.hypot(s[5 * k + 1], s[5 * k + 2], s[5 * k + 3])).toBeCloseTo(0, 12); }
    expect(p).toBeCloseTo(1.01325, 4);
  });
  it('takes water from the sea and none from the land', () => {
    const a = made(-5);
    const g = buildGlobe(16);
    const r = new RefAtmosphere(g, a);
    const sea = surfaceTable(a.moist!, g);
    const wet = (c: number) => { let m = 0; for (let k = 0; k < K; k++) m += r.u[4 * (k * g.cells + c)] * r.q[k * g.cells + c]; return m; };
    const pick = (lon: number) => { const [x, y, z] = on(lon, 5); let b = 0; let best = -1; for (let c = 0; c < g.cells; c++) { const d = x * g.center[3 * c] + y * g.center[3 * c + 1] + z * g.center[3 * c + 2]; if (d > best) [best, b] = [d, c]; } return b; };
    const [there, here] = [pick(90), pick(-90)];
    expect(sea[there]).toBeCloseTo(290, 3);
    expect(sea[here]).toBe(0);
    const before = [wet(there), wet(here)];
    for (let i = 0; i < 5; i++) r.step(0.002);
    expect(wet(there)).toBeGreaterThan(before[0] * 1.0005);
    expect(Math.abs(wet(here) / before[1] - 1)).toBeLessThan(2e-4);
  });
  it('starts with the finer analysis around the place, its clouds and its rain, and with the global one far from it', () => {
    const [i, j] = hrrrPoint(-90, 38).map(Math.round);
    const w = { x0: i - 110, y0: j - 110, nx: 221, ny: 221 };
    const n = w.nx * w.ny;
    const all = (x: number) => HRRR_LEVELS.map(() => packed(new Float32Array(n).fill(x)));
    // (Warmer by 2 K, with a wind of 12 m/s along the grid's rows.)
    const region: Region = { ...w, T: HRRR_LEVELS.map((p) => packed(new Float32Array(n).fill(warmth(p) + 2))), q: all(0.001), u: all(12), v: all(0), cloud: all(2e-4), falling: all(5e-4), ps: new Float32Array(n).fill(99000), ground: new Float32Array(n) };
    const [a, b] = [region, null].map((r) => weatherAir(K, { weather, map: flat, near: near(0), sea: seaUnderLand(weather), region: r }, 1));
    const [s, t] = [new Float64Array(5 * K), new Float64Array(5 * K)];
    const d = new Float64Array(2 * K);
    expect(b.moist!.drops).toBeUndefined();
    const here = on(-90, 38);
    a.init.sample(...here, s, 0);
    let p = 0;
    for (let k = 0; k < K; k++) p += s[5 * k];
    expect(p).toBeCloseTo(0.99, 6);
    // East of the map's middle meridian its rows run to the south of east.
    const q = 5 * (K - 1);
    const [u, v] = [(-here[1] * s[q + 1] + here[0] * s[q + 2]) / Math.hypot(here[0], here[1]), s[q + 3] / Math.hypot(here[0], here[1])].map((m) => m / s[q] / a.speed);
    const turn = Math.sin((38.5 * Math.PI) / 180) * ((7.5 * Math.PI) / 180);
    expect(u).toBeCloseTo(12 * Math.cos(turn), 3);
    expect(v).toBeCloseTo(-12 * Math.sin(turn), 3);
    a.moist!.drops!(...here, d);
    expect(d[2 * (K - 1)]).toBeCloseTo(2e-4, 8);
    expect(d[2 * (K - 1) + 1]).toBeCloseTo(5e-4, 8);
    // Far away it is the global one to the bit, without clouds.
    a.init.sample(...on(20, 40), s, 0);
    b.init.sample(...on(20, 40), t, 0);
    for (let i = 0; i < 5 * K; i++) expect(Math.abs(s[i] - t[i])).toBeLessThan(1e-12);
    a.moist!.drops!(...on(20, 40), d);
    expect(Math.max(...d)).toBe(0);
  });
  it('takes a cell narrower than the weather’s grid at its middle, close to its mean', () => {
    const a = made(-5);
    const g = buildGlobe(32, zoomOn(20, 40, 8));
    const { even: _, ...rest } = a.init;
    const [one, all] = [new RefAtmosphere(g, a), new RefAtmosphere(g, { ...a, init: rest })];
    let worst = 0;
    for (let i = 0; i < one.h.length; i++) worst = Math.max(worst, Math.abs(one.u[4 * i] / all.u[4 * i] - 1), Math.abs(one.h[i] / all.h[i] - 1));
    expect(worst).toBeLessThan(1e-3);
  });
});
