// Water in a planet's air (src/sphere/moist.ts), the storm a hurricane grows from (src/sphere/cyclone.ts), and the
// reference that carries both (src/reference/atmosphere.ts).
import { describe, expect, it } from 'vitest';
import { RefAtmosphere } from '../../src/reference/atmosphere';
import { airLevels, meanExner, type AirSpec } from '../../src/sphere/air';
import { cyclone } from '../../src/sphere/cyclone';
import { buildGlobe } from '../../src/sphere/grid';
import { moistColumn, saturation, seaTemperature, VAPOR, type AirMoist } from '../../src/sphere/moist';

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
