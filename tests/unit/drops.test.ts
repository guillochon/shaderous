// Clouds and falling rain in a planet's air (src/sphere/drops.ts), and the reference that carries them (src/reference/atmosphere.ts).
import { describe, expect, it } from 'vitest';
import { RefAtmosphere } from '../../src/reference/atmosphere';
import { meanExner, type AirSpec } from '../../src/sphere/air';
import { cyclone } from '../../src/sphere/cyclone';
import { cloudSaturation, dropsColumn, fallSpeed } from '../../src/sphere/drops';
import { airFlow, cloudyAir, flowStart } from '../../src/sphere/flows';
import { buildGlobe } from '../../src/sphere/grid';
import { saturation } from '../../src/sphere/moist';

const air = cyclone(30);
const L = 2.5e6;
/** 60 layers of 5 hPa under one dry layer that holds the rest: `T` in K at a pressure in Pa, a share of saturation, and cloud over 850 hPa. */
function column(T: (p: number) => number, damp: number, cloud: number) {
  const K = 61;
  const c = { u: new Float64Array(4 * K), h: new Float64Array(K), q: new Float64Array(K), drops: new Float64Array(2 * K) };
  let p = 0;
  for (let k = 0; k < K; k++) {
    const d = k ? 0.005 : 0.7;
    const pm = 1e5 * (p + d / 2);
    const t = T(k ? pm : 7e4);
    if (k) {
      const high = pm < 8.5e4;
      c.q[k] = (high && cloud ? 1 : damp) * cloudSaturation(pm, t, 287);
      if (high) c.drops[2 * k] = cloud;
    }
    c.u[4 * k] = d;
    c.h[k] = (air.cp * t * (1 + 0.608 * c.q[k])) / meanExner(p, p + d, air.kappa);
    p += d;
  }
  return c;
}
/** Kilograms of vapor, cloud and drops on a square meter, and the heat, J. */
function sums(c: ReturnType<typeof column>) {
  let p = 0;
  const s = { vapor: 0, cloud: 0, drops: 0, heat: 0 };
  for (let k = 0; k < c.h.length; k++) {
    const d = c.u[4 * k];
    const w = (1e5 * d) / 9.80616;
    s.vapor += w * c.q[k];
    s.cloud += w * c.drops[2 * k];
    s.drops += w * c.drops[2 * k + 1];
    s.heat += (w * 1004.5 * c.h[k] * meanExner(p, p + d, air.kappa)) / air.cp / (1 + 0.608 * c.q[k]);
    p += d;
  }
  return s;
}
const warm = (p: number) => 295 - 51 * Math.log(1e5 / p);
const run = (c: ReturnType<typeof column>, s: number, dt: number) => {
  let rain = 0;
  for (let i = 0; i < Math.round(s / dt); i++) rain += dropsColumn(c, air, air.moist!, dt / 86400);
  return rain;
};

describe('clouds and falling rain in a column', () => {
  it('keeps the water and the heat, whatever the step', () => {
    for (const cold of [0, 30]) for (const dt of [5, 60, 600]) {
      const c = column((p) => warm(p) - cold, 0.6, 3e-3);
      const a = sums(c);
      const rain = run(c, 3600, dt);
      const b = sums(c);
      expect(rain).toBeGreaterThan(0);
      expect(b.vapor + b.cloud + b.drops + rain).toBeCloseTo(a.vapor + a.cloud, 9);
      expect((b.heat + L * b.vapor - a.heat - L * a.vapor) / (L * rain)).toBeCloseTo(0, 6);
      expect(Math.min(...c.drops, ...c.q)).toBeGreaterThanOrEqual(0);
    }
  });
  it('rains as the public Kessler scheme of DCMIP 2016 does, out of a warm cloud', () => {
    const c = column(warm, 0.8, 3e-3);
    let at = 0;
    // (kessler.f90 of the DCMIP2016 repository in the same column, heights fixed: rain on the ground and drops in the air, kg/m^2, by the minute.)
    let fell = 0;
    for (const [minute, rain, falling, cloud] of [[5, 0, 2.4167, 1.8949], [10, 1.5681, 1.0709, 1.1715], [15, 2.2609, 0.4532, 0.9299], [30, 2.6879, 0.1031, 0.6891], [60, 2.7901, 0.0168, 0.5932]]) {
      fell += run(c, 60 * minute - at, 5);
      at = 60 * minute;
      const s = sums(c);
      expect(Math.abs(fell - rain)).toBeLessThan(0.13);
      expect(Math.abs(s.drops - falling)).toBeLessThan(0.05);
      expect(Math.abs(s.cloud - cloud)).toBeLessThan(0.07);
    }
  });
  it('snows where it is cold: slower, and out of less vapor', () => {
    expect(fallSpeed(1e-3, 1, 290)).toBeGreaterThan(4.5);
    expect(fallSpeed(1e-3, 0.7, 250)).toBeGreaterThan(1);
    expect(fallSpeed(1e-3, 0.7, 250)).toBeLessThan(2);
    expect(cloudSaturation(5e4, 280, 287)).toBe(saturation(5e4, 280, 287));
    // (Over ice at 20 K under freezing the vapor's pressure is 0.823 of that over water, by Murphy & Koop 2005. With heats that do not change with temperature it is 0.811.)
    expect(Math.abs(cloudSaturation(5e4, 253.15, 287) / saturation(5e4, 253.15, 287) - 0.823)).toBeLessThan(0.015);
  });
  it('loses rain to dry air on its way down', () => {
    const [damp, dry] = [0.95, 0.3].map((share) => run(column(warm, share, 3e-3), 3600, 5));
    expect(dry).toBeLessThan(0.7 * damp);
  });
});

describe('clouds on the sphere', () => {
  const spec: AirSpec = { ...cyclone(10, { size: 1500, depth: 20 }) };
  const wetter = (clouds: boolean): AirSpec => ({ ...spec, moist: { ...spec.moist!, exchange: 0, clouds, vapor: (x, y, z, out) => { spec.moist!.vapor(x, y, z, out); for (let k = 0; k < 10; k++) out[k] *= 1.5; } } });
  it('go with the wind, and no water is lost', () => {
    const g = buildGlobe(8);
    const s = new RefAtmosphere(g, wetter(true));
    const water = () => { let w = 0; for (let k = 0; k < 10; k++) for (let c = 0; c < g.cells; c++) { const q = k * g.cells + c; w += g.area[c] * s.u[4 * q] * (s.q[q] + s.drops![2 * q] + s.drops![2 * q + 1]); } return w * 1e5 / 9.80616; };
    const a = water();
    let rain = 0;
    let shown = new Float64Array(g.cells);
    for (let i = 0; i < 12; i++) {
      s.step();
      // (The rain shown is a running mean: what fell in the step is what moved it.)
      for (let c = 0; c < g.cells; c++) rain += g.area[c] * ((s.rain[c] - shown[c]) / Math.min(1, s.dt / 0.125) + shown[c]) * s.dt;
      shown = Float64Array.from(s.rain);
    }
    expect(rain).toBeGreaterThan(0);
    expect(Math.max(...s.drops!)).toBeGreaterThan(1e-5);
    expect(Math.abs(water() + rain - a) / rain).toBeLessThan(1e-6);
  });
  it('weigh on air that may speed up and down without throwing it, in steps of 8 minutes', () => {
    const g = buildGlobe(8);
    const a = airFlow({ flow: 'climate', moist: true, clouds: true, vertical: true, terrain: 'earth', layers: 10 });
    const s = new RefAtmosphere(g, a);
    for (let i = 0; i < 6; i++) s.step(480 / 86400);
    expect(Math.max(...s.drops!)).toBeGreaterThan(1e-4);
    expect(Math.max(...s.rise!.w.map(Math.abs)) / a.speed).toBeLessThan(1);
  });
  it('are there only where a setup asks for them', () => {
    expect(airFlow({ flow: 'cyclone', layers: 5 }).moist!.clouds).toBeUndefined();
    expect(airFlow({ flow: 'cyclone', layers: 5, clouds: true }).moist!.clouds).toBe(true);
    expect([cloudyAir({ flow: 'cyclone', clouds: true }), cloudyAir({ flow: 'storms', clouds: true }), cloudyAir({ flow: 'storms', moist: true, clouds: true })]).toEqual([true, false, true]);
    expect(flowStart({ flow: 'forecast' }).clouds).toBe(true);
  });
});
