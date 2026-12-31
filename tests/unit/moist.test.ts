// Water in a planet's air (src/sphere/moist.ts), the storm a hurricane grows from (src/sphere/cyclone.ts), and the
// reference that carries both (src/reference/atmosphere.ts).
import { describe, expect, it } from 'vitest';
import { RefAtmosphere } from '../../src/reference/atmosphere';
import { airLevels, meanExner, type AirSpec } from '../../src/sphere/air';
import { cyclone } from '../../src/sphere/cyclone';
import { buildGlobe, zoomOn } from '../../src/sphere/grid';
import { airFlow } from '../../src/sphere/flows';
import { globeWeights } from '../../src/sphere/fit';
import { aroundTable, mixSideways, moistColumn, saturation, seaTemperature, VAPOR, type AirMoist } from '../../src/sphere/moist';

const K = 30;
const air = cyclone(K);
/** The column at the storm's strongest wind, by default. */
function column(a: AirSpec = air, deg = 13) {
  const l = (deg * Math.PI) / 180;
  const e = (50 * Math.PI) / 180; // (the storm's longitude)
  const s = new Float64Array(5 * K);
  a.init.sample(Math.cos(l) * Math.cos(e), Math.cos(l) * Math.sin(e), Math.sin(l), s);
  const q = new Float64Array(K);
  a.moist!.vapor(Math.cos(l) * Math.cos(e), Math.cos(l) * Math.sin(e), Math.sin(l), q);
  return { u: Float64Array.from({ length: 4 * K }, (_, i) => s[5 * (i >> 2) + (i & 3)]), h: Float64Array.from({ length: K }, (_, k) => s[5 * k + 4] / s[5 * k]), q };
}
const eastward = (u: Float64Array, k: number) => Math.cos((50 * Math.PI) / 180) * u[4 * k + 2] - Math.sin((50 * Math.PI) / 180) * u[4 * k + 1];
const state = (c: ReturnType<typeof column>, a = air) => {
  let p = 0;
  return c.h.reduce((s, h, k) => {
    const d = c.u[4 * k];
    const T = (h * meanExner(p, p + d, a.kappa)) / a.cp / (1 + 0.608 * c.q[k]);
    p += d;
    return { vapor: s.vapor + (d * c.q[k] * 1e5) / 9.80616, heat: s.heat + (d * T * 1e5 * 1004.5) / 9.80616, east: s.east + eastward(c.u, k) };
  }, { vapor: 0, heat: 0, east: 0 });
};

describe('water in a column', () => {
  it('rains what is over saturation, with the heat it frees', () => {
    const still: AirMoist = { ...air.moist!, exchange: 0, friction: false };
    const c = column();
    for (let k = 20; k < 25; k++) c.q[k] *= 3;
    const a = state(c);
    const rain = moistColumn(c, air, still, 0.2, false, 0.001);
    const b = state(c);
    expect(rain).toBeGreaterThan(5);
    expect(a.vapor - b.vapor).toBeCloseTo(rain, 9);
    expect((b.heat - a.heat) / (rain * VAPOR.latent)).toBeCloseTo(1, 9);
    expect(moistColumn(c, air, still, 0.2, false, 0.001)).toBeLessThan(0.02 * rain);
  });
  it('cools by radiation, evenly under 200 hPa and not over 100', () => {
    const still: AirMoist = { ...air.moist!, exchange: 0, friction: false, clouds: true };
    const [c, d] = [column(), column()];
    moistColumn(c, air, still, 0.2, true, 0.01);
    moistColumn(d, air, { ...still, cooling: 2 }, 0.2, true, 0.01);
    let p = 0;
    c.h.forEach((h, k) => {
      const m = c.u[4 * k];
      const T = ((d.h[k] - h) * meanExner(p, p + m, air.kappa)) / air.cp / (1 + 0.608 * c.q[k]);
      if (p > 0.2) expect(T).toBeCloseTo(-0.02, 6);
      p += m;
      if (p < 0.1) expect(T).toBe(0);
    });
    expect([airFlow({ flow: 'cyclone', layers: 5 }), airFlow({ flow: 'cyclone', layers: 5, cooling: 1 })].map((a) => a.moist!.cooling)).toEqual([undefined, 1]);
  });
  it('mixes the lowest air without making or losing any of it, and takes from the sea and not from land', () => {
    const run = (land: boolean, m: AirMoist) => {
      const c = column();
      const a = state(c);
      const r = moistColumn(c, air, m, 0.2, land, 0.02);
      return { a, b: state(c), r, c };
    };
    const land = run(true, { ...air.moist!, friction: false });
    expect(land.b.vapor + land.r).toBeCloseTo(land.a.vapor, 9);
    expect(land.b.east).toBeCloseTo(land.a.east, 9);
    const sea = run(false, air.moist!);
    expect(sea.b.vapor + sea.r).toBeGreaterThan(sea.a.vapor + 0.01);
    expect(Math.abs(sea.b.east)).toBeLessThan(Math.abs(sea.a.east));
    // (Vapor in the lowest air mixes up.)
    expect(land.c.q[K - 3]).not.toBe(column().q[K - 3]);
  });
  it('has the sea’s and the air’s saturation', () => {
    expect(saturation(1e5, 273.16, 287)).toBeCloseTo(0.0038, 4);
    expect(saturation(1.015e5, 302.15, 287)).toBeCloseTo(0.0255, 3);
    const belt = { ...air.moist!, sea: 300, poles: 271, width: (26 * Math.PI) / 180 };
    expect(seaTemperature(belt, 0)).toBe(300);
    expect(seaTemperature(belt, 1)).toBeCloseTo(271.07, 1);
  });
});

describe('the seed of a hurricane', () => {
  it('has the pressure, wind and temperature of Reed & Jablonowski (2011)', () => {
    const c = column();
    const ps = c.u.reduce((s, v, i) => (i % 4 ? s : s + v), 0);
    expect(ps).toBeGreaterThan(1.005);
    expect(ps).toBeLessThan(1.0149);
    let top = 0;
    for (let deg = 10; deg < 20; deg += 0.1) {
      const x = column(air, deg);
      for (let k = 0; k < K; k++) top = Math.max(top, Math.hypot(x.u[4 * k + 1], x.u[4 * k + 2], x.u[4 * k + 3]) / x.u[4 * k] / air.speed);
    }
    expect(top).toBeGreaterThan(19);
    expect(top).toBeLessThan(21.5);
    const far = column(air, -60);
    const low = meanExner(1.015 * airLevels(K)[K - 1], 1.015, air.kappa);
    // (The lowest layer's middle is some 100 m up.)
    expect((far.h[K - 1] * low) / air.cp - 302.15 * (1 + 0.608 * 0.021)).toBeLessThan(0);
    expect((far.h[K - 1] * low) / air.cp - 302.15 * (1 + 0.608 * 0.021)).toBeGreaterThan(-1);
    // North of its center the wind blows west: counterclockwise.
    expect(eastward(c.u, K - 3)).toBeLessThan(0);
  });
  it('is held in balance by the dry equations, and carries its vapor without making any', () => {
    const big = cyclone(10, { size: 1500, lat: 30 });
    const dry: AirSpec = { ...big, moist: { ...big.moist!, exchange: 0, friction: false, vapor: (x, _y, _z, out) => out.fill(1e-6 * (2 + x)) } };
    const r = new RefAtmosphere(buildGlobe(16), dry);
    const water = () => { let s = 0; for (let i = 0; i < r.q.length; i++) s += r.grid.area[i % r.grid.cells] * r.u[4 * i] * r.q[i]; return s; };
    const w0 = water();
    const low0 = r.groundPressure().reduce((a, b) => Math.min(a, b));
    for (let i = 0; i < 40; i++) r.step();
    expect(water() / w0).toBeCloseTo(1, 9);
    expect(Math.abs(r.groundPressure().reduce((a, b) => Math.min(a, b)) - low0)).toBeLessThan(1.5e-3);
    expect(r.q.reduce((a, b) => Math.max(a, b))).toBeLessThanOrEqual(3e-6 + 1e-14);
    expect(r.rain.reduce((a, b) => Math.max(a, b))).toBe(0);
  });
});

describe('sideways mixing', () => {
  it('spreads wind, heat and vapor without making any, and leaves even air alone', () => {
    const g = buildGlobe(16, zoomOn(20, 40, 4));
    const w = globeWeights(g, 'quadratic');
    const N = g.cells;
    const strong: AirMoist = { ...air.moist!, sideways: 3e5 };
    // (Half the ground is 80 m higher, across which less heat and vapor pass.)
    const around = aroundTable(g, Float64Array.from({ length: N }, (_, c) => (g.center[3 * c] > 0 ? 80 * air.gravity : 0)), air);
    const make = (f: (c: number, i: number) => number) => {
      const u = new Float64Array(4 * N);
      const [h, q] = [new Float64Array(N), new Float64Array(N)];
      for (let c = 0; c < N; c++) {
        const [x, y, z] = g.center.subarray(3 * c, 3 * c + 3);
        u[4 * c] = 0.05 * (1 + 0.1 * f(c, 0));
        u.set([-y, x, 0].map((v) => u[4 * c] * v * (1 + f(c, 1)) * (1 - z * z)), 4 * c + 1);
        h[c] = 1 + 0.1 * f(c, 2);
        q[c] = 0.01 * (1 + f(c, 3));
      }
      return { u, h, q };
    };
    const noise = (c: number, i: number) => Math.sin(12.9898 * (c + 1) * (i + 1)) * 0.5;
    const s = make(noise);
    const sums = () => {
      const o = [0, 0, 0, 0, 0, 0];
      for (let c = 0; c < N; c++) {
        const [a, d] = [g.area[c], s.u[4 * c]];
        [d, s.u[4 * c + 1], s.u[4 * c + 2], d * s.h[c], d * s.q[c], d * s.q[c] ** 2].forEach((v, i) => { o[i] += a * v; });
      }
      return o;
    };
    const a = sums();
    for (let i = 0; i < 5; i++) mixSideways(g, w.grad, around, strong, air, s.u, s.h, s.q, 0.01);
    const b = sums();
    // (To the single precision of the table of the cells' surroundings.)
    for (const i of [0, 3, 4]) expect(b[i] / a[i]).toBeCloseTo(1, 10);
    for (const i of [1, 2]) expect(Math.abs(b[i] - a[i])).toBeLessThan(1e-9);
    expect(b[5]).toBeLessThan(0.99 * a[5]);
    // Solid rotation bends nothing.
    const turning = make(() => 0);
    for (let c = 0; c < N; c++) turning.u.set([-g.center[3 * c + 1], g.center[3 * c], 0].map((v) => 0.05 * v), 4 * c + 1);
    const was = turning.u.slice();
    mixSideways(g, w.grad, around, { ...strong, sideways: 3e4 }, air, turning.u, turning.h, turning.q, 0.001);
    expect(turning.u.reduce((m, v, i) => Math.max(m, Math.abs(v - was[i])), 0)).toBeLessThan(1e-6);
  });
  it('mixes the lowest air at least 600 m deep', () => {
    const run = (deep: number) => { const c = column(); moistColumn(c, air, { ...air.moist!, deep }, 0.2, true, 0.02); return Math.abs(c.q[K - 1] - c.q[K - 4]); };
    expect(run(600)).toBeLessThan(0.9 * run(0));
  });
});

describe('the storm in the Atlantic', () => {
  const spec = airFlow({ flow: 'atlantic', layers: 10 });
  const at = (lon: number, lat: number) => {
    const [a, b] = [(lon * Math.PI) / 180, (lat * Math.PI) / 180];
    const r = [Math.cos(b) * Math.cos(a), Math.cos(b) * Math.sin(a), Math.sin(b)] as const;
    const s = new Float64Array(50);
    const q = new Float64Array(10);
    spec.init.sample(...r, s, spec.init.ground!(...r));
    spec.moist!.vapor(...r, q);
    const wind = (k: number) => [5 * k + 1, 5 * k + 2, 5 * k + 3].map((i) => s[i] / s[5 * k] / spec.speed);
    return { ps: Array.from({ length: 10 }, (_, k) => s[5 * k]).reduce((x, y) => x + y, 0), q, wind, east: (k: number) => { const v = wind(k); return Math.cos(a) * v[1] - Math.sin(a) * v[0]; } };
  };
  it('has its lowest pressure where it is put, trade winds south of it, and vapor under saturation', () => {
    expect(at(-56.5, 20.5).ps).toBeLessThan(at(-56.5, 27).ps - 0.008);
    expect(at(-150, 14).east(8)).toBeLessThan(-2);
    expect(at(-150, 45).east(8)).toBeGreaterThan(5);
    for (const [x, y] of [[-56.5, 20.5], [-75, 28], [-100, 40], [90, 32], [0, -89]] as const) for (const v of at(x, y).q) { expect(v).toBeGreaterThan(0); expect(v).toBeLessThan(0.025); }
    expect(spec.init.ground!(...([Math.cos(0.7) * Math.cos(-1.85), Math.cos(0.7) * Math.sin(-1.85), Math.sin(0.7)] as const)) / spec.gravity).toBeGreaterThan(800);
  });
  it('stays in balance over the land for a while', () => {
    const calm: AirSpec = { ...airFlow({ flow: 'atlantic', layers: 10, depth: 0 }) };
    const r = new RefAtmosphere(buildGlobe(16), { ...calm, moist: { ...calm.moist!, exchange: 0, friction: false, vapor: (_x, _y, _z, out) => out.fill(0) } });
    const top = () => { let m = 0; for (let i = 0; i < r.h.length; i++) m = Math.max(m, Math.hypot(r.u[4 * i + 1], r.u[4 * i + 2], r.u[4 * i + 3]) / r.u[4 * i] / calm.speed); return m; };
    const first = top();
    for (let i = 0; i < 40; i++) r.step();
    expect(top()).toBeLessThan(2 * first + 5);
  });
});
