// A planet's air in many layers, on the CPU reference (src/reference/atmosphere.ts): the levels, the hand-over across
// them, air at rest, single precision, and the limit in which the layers together are the one layer.
import { describe, expect, it } from 'vitest';
import { handed, RefAtmosphere } from '../../src/reference/atmosphere';
import { RefShallow } from '../../src/reference/shallow';
import { airLevels, meanExner, restingAir, ullrich, type AirSpec } from '../../src/sphere/air';
import { AIR_CONTRAST, airFlow, airLayers, SPOT_LAT } from '../../src/sphere/flows';
import { buildGlobe } from '../../src/sphere/grid';

const g8 = buildGlobe(8);

/** Each layer's sums over one column: mass, momentum and heat. */
function columnSums(r: RefAtmosphere, c: number): number[] {
  const s = [0, 0, 0, 0, 0];
  for (let k = 0; k < r.air.layers; k++) {
    const q = r.grid.cells * k + c;
    for (let i = 0; i < 4; i++) s[i] += r.u[4 * q + i];
    s[4] += r.u[4 * q] * r.h[q];
  }
  return s;
}

describe('the levels of the air', () => {
  it('run from the top to the ground, closest at both ends', () => {
    for (const K of [5, 30, 60]) {
      const s = airLevels(K);
      expect([s.length, s[0], s[K]]).toEqual([K + 1, 0, 1]);
      const d = Array.from({ length: K }, (_, k) => s[k + 1] - s[k]);
      expect(Math.min(...d)).toBeGreaterThan(0.4 / K);
      expect(d[0]).toBeLessThan(d[Math.floor(K / 2)]);
      expect(d[K - 1]).toBeLessThan(d[Math.floor(K / 2)]);
    }
  });
  it('mean Pi lies between its values at the two pressures, and is exact for kappa 1', () => {
    expect(meanExner(0.4, 0.6, 1)).toBeCloseTo(0.5, 14);
    const m = meanExner(0.4, 0.6, 2 / 7);
    expect(m).toBeGreaterThan(0.4 ** (2 / 7));
    expect(m).toBeLessThan(0.6 ** (2 / 7));
  });
});

describe('the hand-over across the standard surfaces', () => {
  /** Layers drifted off the surfaces by up to a third of their mass. */
  const drifted = () => {
    const r = new RefAtmosphere(g8, ullrich(12, 1));
    for (let q = 0; q < r.h.length; q++) {
      const x = 1 + 0.33 * Math.sin(7.3 * q + 1);
      for (let i = 0; i < 4; i++) r.u[4 * q + i] *= x;
    }
    return r;
  };
  it('keeps the mass, momentum and heat of every column, and puts the layers on the surfaces', () => {
    const r = drifted();
    const before = [0, 100, 641].map((c) => columnSums(r, c));
    r.remap();
    [0, 100, 641].forEach((c, i) => {
      const after = columnSums(r, c);
      after.forEach((v, j) => expect(Math.abs(v - before[i][j])).toBeLessThan(1e-13 * (j === 4 ? before[i][4] : 10)));
      let p = 0;
      for (let k = 0; k < 12; k++) {
        p += r.u[4 * (g8.cells * k + c)];
        expect(p / after[0]).toBeCloseTo(r.sigma[k + 1], 13);
      }
    });
  });
  it('leaves layers already there as they are, and even heat even', () => {
    const r = drifted();
    r.remap();
    const u = r.u.slice();
    r.remap();
    for (let q = 0; q < u.length; q += 97) expect(Math.abs(r.u[q] - u[q])).toBeLessThan(1e-14 * 10);
    const e = drifted();
    e.h.fill(7);
    e.remap();
    for (const v of e.h) expect(v).toBeCloseTo(7, 12);
  });
  it('makes no new extremes of heat', () => {
    // A step in the column: what crosses is a mean of a parabola held between its neighbors.
    const d = new Float64Array(8).fill(1);
    const v = Float64Array.from([1, 1, 1, 1, 2, 2, 2, 2]);
    for (let k = 1; k < 8; k++) for (const s of [-0.7, -0.2, 0.3, 0.9]) {
      const m = handed(d, v, 0, 1, 8, k, s, true) / s;
      expect(m).toBeGreaterThanOrEqual(1 - 1e-12);
      expect(m).toBeLessThanOrEqual(2 + 1e-12);
    }
  });
});

describe('the air on the CPU', () => {
  it('at rest over level ground stays at rest, and over a hill nearly', () => {
    const hill = (x: number, y: number, z: number) => 1000 * Math.exp(-8 * ((x - 0.8) ** 2 + (y - 0.6) ** 2 + z * z));
    const fastest = (air: AirSpec) => {
      const r = new RefAtmosphere(g8, air);
      for (let i = 0; i < 13; i++) r.step();
      let v = 0;
      for (let q = 0; q < r.h.length; q++) v = Math.max(v, Math.hypot(r.u[4 * q + 1], r.u[4 * q + 2], r.u[4 * q + 3]) / r.u[4 * q] / r.air.speed);
      return v;
    };
    expect(fastest(restingAir(10, 288, 0.0065))).toBeLessThan(1e-9);
    expect(fastest(restingAir(10, 288, 0, hill))).toBeLessThan(0.02);
    // Colder with height up to a sharp bend at 11 km, which the layers blur: the false wind falls with their number (0.53, 0.19 and 0.06 m/s for 5, 10 and 40).
    const [few, many] = [fastest(restingAir(5, 288, 0.0065, hill)), fastest(restingAir(40, 288, 0.0065, hill))];
    expect(few).toBeLessThan(0.7);
    expect(many).toBeLessThan(0.2 * few);
  });

  it('keeps its mass, and in single precision follows itself in double', () => {
    const a = new RefAtmosphere(g8, ullrich(10, 1));
    const b = new RefAtmosphere(g8, ullrich(10, 1), { f32: true });
    const before = a.totals();
    const dt = a.maxDt();
    for (let i = 0; i < 40; i++) {
      a.step(dt);
      b.step(dt);
    }
    const after = a.totals();
    expect(Math.abs(after.mass / before.mass - 1)).toBeLessThan(1e-12);
    expect(Math.abs((after.kinetic + after.heat) / (before.kinetic + before.heat) - 1)).toBeLessThan(1e-5);
    let [mass, wind, heat] = [0, 0, 0];
    for (let q = 0; q < a.h.length; q++) {
      mass = Math.max(mass, Math.abs(b.u[4 * q] / a.u[4 * q] - 1));
      heat = Math.max(heat, Math.abs(b.h[q] / a.h[q] - 1));
      for (let i = 1; i < 4; i++) wind = Math.max(wind, Math.abs(b.u[4 * q + i] - a.u[4 * q + i]) / a.u[4 * q] / a.air.speed);
    }
    expect(mass).toBeLessThan(1e-5);
    expect(heat).toBeLessThan(1e-5);
    expect(wind).toBeLessThan(2e-3); // m/s
  });

  it('with kappa 1 and one heat is the shallow-water equations, layer by layer', () => {
    // Pi is then the pressure itself, and each layer is pushed by H grad(ps): the one layer's g grad(h).
    const [H, omega] = [150, 2 * Math.PI];
    const depth = (x: number, y: number, z: number) => 1 + 0.1 * Math.exp(-6 * ((x - 0.6) ** 2 + (y - 0.3) ** 2 + (z - 0.74) ** 2));
    const run = (n: number) => {
      const grid = n === 8 ? g8 : buildGlobe(n);
      const K = 5;
      const sigma = airLevels(K);
      const air: AirSpec = {
        layers: K, radius: 1, omega, kappa: 1, cp: 1, speed: 1, gravity: 1, wave: Math.sqrt(H),
        init: { sample: (x, y, z, out) => { for (let k = 0; k < K; k++) { const d = depth(x, y, z) * (sigma[k + 1] - sigma[k]); out.set([d, 0, 0, 0, d * H], 5 * k); } } },
      };
      const a = new RefAtmosphere(grid, air);
      const s = new RefShallow(grid, (x, y, z) => ({ h: depth(x, y, z), v: [0, 0, 0] }), { g: H, omega, radius: 1 });
      const t = 0.08; // a wave crosses about one radius
      a.runTo(t);
      while (s.t < t - 1e-12) s.step(Math.min(s.maxDt(), t - s.t));
      const ps = a.groundPressure();
      let [off, most, spread] = [0, 0, 0];
      for (let c = 0; c < grid.cells; c++) {
        off += grid.area[c] * (ps[c] - s.u[4 * c]) ** 2;
        most += grid.area[c] * (s.u[4 * c] - 1) ** 2;
        for (let k = 1; k < K; k++) for (let i = 1; i < 4; i++) {
          const [q, q0] = [4 * (grid.cells * k + c), 4 * c];
          spread = Math.max(spread, Math.abs(a.u[q + i] / a.u[q] - a.u[q0 + i] / a.u[q0]));
        }
      }
      return { off: Math.sqrt(off / most), spread };
    };
    const [coarse, fine] = [run(8), run(16)];
    expect(coarse.spread).toBeLessThan(1e-10); // every layer moves as one
    expect(fine.off).toBeLessThan(0.01);
    expect(fine.off).toBeLessThan(0.4 * coarse.off);
  });
});

describe('the storms preset’s settings', () => {
  it('give air of sensible temperatures at their ends', () => {
    const out = new Float64Array(5 * 30);
    for (const [warm, cold] of [[310, 240], [340, 100], [250, 340]]) for (const day of [2, 24, 5000]) {
      const a = airFlow({ flow: 'storms', warm, cold, day, push: 1 });
      for (let i = 0; i <= 60; i++) {
        const l = (i / 60 - 0.5) * Math.PI;
        a.init.sample(Math.cos(l), 0, Math.sin(l), out);
        let p = 0;
        for (let k = 0; k < 30; k++) {
          const d = out[5 * k];
          const T = ((out[5 * k + 4] / d) * meanExner(p, p + d, a.kappa)) / a.cp;
          expect(T, `${warm} ${cold} ${day}`).toBeGreaterThan(100);
          expect(T).toBeLessThan(345);
          expect(Math.abs(out[5 * k + 2] / d / a.speed)).toBeLessThan(250);
          p += d;
        }
      }
    }
    expect(AIR_CONTRAST).toBe(120);
  });
  it('give a great spot in air that is nowhere top-heavy, however strong the winds asked for', () => {
    const P = { flow: 'deepspot', radius: 71492, day: 9.925 } as const;
    const strongest: number[] = [];
    for (const s of [{ ...P, layers: 20 }, { ...P, layers: 60 }, { ...P, spot: 300, peak: 200, deep: 300 }, { ...P, radius: 2e5, day: 2, spot: 300, deep: 300 }, { ...P, radius: 1000, day: 5000, spot: 300, deep: 300 }]) {
      const a = airFlow(s);
      const K = a.layers;
      const out = new Float64Array(5 * K);
      let wind = 0;
      for (let lat = -88; lat <= 88; lat += 4) for (const lon of [40, 42, 80, 200]) {
        const [l, b] = [(lon * Math.PI) / 180, ((lat === -20 ? SPOT_LAT : lat) * Math.PI) / 180];
        a.init.sample(Math.cos(b) * Math.cos(l), Math.cos(b) * Math.sin(l), Math.sin(b), out);
        let p = 0;
        for (let k = 0; k < K; k++) {
          const d = out[5 * k];
          const H = out[5 * k + 4] / d;
          if (k) expect(H, JSON.stringify(s)).toBeLessThan(out[5 * k - 1] / out[5 * k - 5]);
          const T = (H * meanExner(p, p + d, a.kappa)) / a.cp;
          expect(T).toBeGreaterThan(100);
          expect(T).toBeLessThan(300);
          wind = Math.max(wind, Math.hypot(out[5 * k + 1], out[5 * k + 2], out[5 * k + 3]) / d / a.speed);
          p += d;
        }
        expect(p).toBeCloseTo(1, 12);
      }
      strongest.push(wind);
    }
    expect(strongest[0]).toBeGreaterThan(150); // the spot's own wind and the jets', not made weaker
    expect(strongest[0]).toBeLessThan(230);
    expect(strongest[3]).toBeLessThan(150); // held, on a large planet that turns fast
  });
  it('hold the number of layers within what the solver takes', () => {
    expect([airLayers(undefined), airLayers({ flow: 'jet' }), airLayers({ flow: 'storms' }), airLayers({ flow: 'storms', layers: 2 }), airLayers({ flow: 'storms', layers: 900 })]).toEqual([0, 0, 30, 5, 60]);
  });
});
