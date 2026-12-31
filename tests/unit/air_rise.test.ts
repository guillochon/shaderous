// The air's vertical motion where it is not in hydrostatic balance, on the CPU reference (src/reference/rise.ts).
import { describe, expect, it } from 'vitest';
import { RefAtmosphere } from '../../src/reference/atmosphere';
import { airLevels, restingAir, ullrich } from '../../src/sphere/air';
import { airFlow, flowStart, risingAir } from '../../src/sphere/flows';
import { buildGlobe } from '../../src/sphere/grid';
import { HS, P4, waveAir, waveSpeeds } from '../../src/validation/air_rise_states';

const g8 = buildGlobe(8);
const most = (a: ArrayLike<number>) => { let m = 0; for (let i = 0; i < a.length; i++) m = Math.max(m, Math.abs(a[i])); return m; };

describe('air that speeds up and down', () => {
  it('stays at rest over level ground, and over a hill moves no more than air in balance', () => {
    const hill = (x: number, y: number, z: number) => 1000 * Math.exp(-8 * ((x - 0.8) ** 2 + (y - 0.6) ** 2 + z * z));
    const after = (over: boolean, vertical: boolean) => {
      const air = { ...restingAir(10, 288, 0.0065, over ? hill : undefined), vertical };
      const r = new RefAtmosphere(g8, air);
      for (let i = 0; i < 9; i++) r.step();
      let v = 0;
      for (let q = 0; q < r.h.length; q++) v = Math.max(v, Math.hypot(r.u[4 * q + 1], r.u[4 * q + 2], r.u[4 * q + 3]) / r.u[4 * q] / air.speed);
      return { v, up: r.rise ? most(r.rise.w) / air.speed : 0 };
    };
    const still = after(false, true);
    expect(still.v).toBeLessThan(1e-9);
    expect(still.up).toBeLessThan(1e-9);
    const [free, balanced] = [after(true, true), after(true, false)];
    expect(Math.abs(free.v - balanced.v)).toBeLessThan(1e-3 * balanced.v);
    expect(free.up).toBeLessThan(0.01);
  });

  it('is the air in balance where waves are far longer than the air is deep', () => {
    const [a, b] = [true, false].map((vertical) => new RefAtmosphere(g8, { ...ullrich(10, 1), vertical }));
    const dt = a.maxDt();
    for (let i = 0; i < 24; i++) {
      a.step(dt);
      b.step(dt);
    }
    let [mass, wind] = [0, 0];
    for (let i = 0; i < a.u.length; i++) {
      if (i % 4 === 0) mass = Math.max(mass, Math.abs(a.u[i] / b.u[i] - 1));
      else wind = Math.max(wind, Math.abs(a.u[i] - b.u[i]) / b.u[i - (i % 4)] / a.air.speed);
    }
    expect(mass).toBeLessThan(1e-3);
    expect(wind).toBeLessThan(0.05); // m/s, of 30
    expect(Math.abs(a.totals().mass / b.totals().mass - 1)).toBeLessThan(1e-12);
  });

  it('lifts air at the speeds of the linear equations in a wave as long as it is high', () => {
    const times = [60, 120, 180];
    const exact = waveSpeeds(10000, 0.1, times);
    const layers = 20;
    const r = new RefAtmosphere(g8, waveAir(layers, 10000, 0.1, true));
    const s = airLevels(layers);
    const height = (k: number) => -HS * Math.log(s[k]);
    let k = 1;
    while (height(k + 1) > 5000) k++;
    const f = (height(k) - 5000) / (height(k) - height(k + 1));
    times.forEach((t, i) => {
      r.runTo(t / 86400);
      let [sum, weight] = [0, 0];
      for (let c = 0; c < g8.cells; c++) {
        const p = P4(g8.center[3 * c + 2]);
        weight += g8.area[c] * p * p;
        sum += g8.area[c] * p * ((1 - f) * r.rise!.w[g8.cells * k + c] + f * r.rise!.w[g8.cells * (k + 1) + c]);
      }
      expect(Math.abs(sum / weight / r.air.speed - exact[i])).toBeLessThan(0.1 * Math.max(...exact));
    });
  });

  it('lets small speeds up fade in still air', () => {
    // (With the share of a layer's upper surface that its hydrostatic potential has, those of the top layer grew fivefold an hour.)
    const g = buildGlobe(4);
    const r = new RefAtmosphere(g, waveAir(30, 7000 / g.minSpacing, 0, true));
    let seed = 7;
    const w = r.rise!.w;
    for (let q = 0; q < w.length; q++) w[q] = 1e-3 * r.air.speed * ((seed = (seed * 16807) % 2147483647) / 2147483647 - 0.5);
    // The largest speed of the top surface over some steps, which take in its bounces.
    const top = (steps: number) => {
      let m = 0;
      for (let i = 0; i < steps; i++) {
        r.step();
        for (let c = 0; c < g.cells; c++) m = Math.max(m, Math.abs(w[c]));
      }
      return m;
    };
    top(60);
    const early = top(50);
    top(190);
    expect(top(50)).toBeLessThan(0.7 * early);
  }, 120_000);

  it('is a setting of the flows of air in many layers', () => {
    expect(airFlow({ flow: 'storms', layers: 5 }).vertical).toBeUndefined();
    expect(airFlow({ flow: 'storms', layers: 5, vertical: true }).vertical).toBe(true);
    expect([risingAir({ flow: 'forecast', vertical: true }), risingAir({ flow: 'forecast' }), risingAir({ flow: 'jet', vertical: true })]).toEqual([true, false, false]);
    expect(flowStart({ flow: 'forecast' }).vertical).toBe(true);
  });
});
