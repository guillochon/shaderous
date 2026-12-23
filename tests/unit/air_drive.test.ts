// What drives a planet's air (src/sphere/drive.ts): the mixing of top-heavy columns, the heating's goal and the
// drag, on the CPU. The GPU's pass is held to it by the validation test air-drive-reference.
import { describe, expect, it } from 'vitest';
import { airLevels, HOT_AIR, hotAir, meanExner } from '../../src/sphere/air';
import { driveColumn, driveGoal, drivePattern, driveTable, heldSuarez, mixColumn, type Column } from '../../src/sphere/drive';
import { airFlow, flowStart, GLOBE_FLOWS } from '../../src/sphere/flows';

const kappa = 2 / 7;
const column = (h: number[]): Column => {
  const s = airLevels(h.length);
  return { u: Float64Array.from({ length: 4 * h.length }, (_, i) => (s[(i >> 2) + 1] - s[i >> 2]) * [1, 3, -1, i % 7][i % 4]), h: Float64Array.from(h) };
};
const energy = (c: Column) => {
  let [p, e] = [0, 0];
  c.h.forEach((h, k) => {
    e += c.u[4 * k] * h * meanExner(p, p + c.u[4 * k], kappa);
    p += c.u[4 * k];
  });
  return e;
};

describe('the mixing of columns', () => {
  it('leaves a stable column alone, to the bit', () => {
    const c = column([9, 8, 7, 7, 5]);
    expect(mixColumn(c, kappa)).toBe(false);
    expect([...c.h]).toEqual([9, 8, 7, 7, 5]);
  });
  it('makes any column stable, keeps its energy, mass and momentum, and does nothing the second time', () => {
    for (let seed = 0; seed < 200; seed++) {
      const c = column(Array.from({ length: 20 }, (_, k) => 5 + Math.abs(Math.sin(12.9898 * (k + 1) + 78.233 * seed) * 43758.5453) % 1));
      const [e, u, top, low] = [energy(c), c.u.slice(), Math.max(...c.h), Math.min(...c.h)];
      expect(mixColumn(c, kappa)).toBe(true);
      expect(Math.abs(energy(c) / e - 1)).toBeLessThan(1e-14);
      expect(c.u).toEqual(u);
      for (let k = 1; k < 20; k++) expect(c.h[k]).toBeLessThanOrEqual(c.h[k - 1] * (1 + 1e-14));
      expect(Math.max(...c.h)).toBeLessThanOrEqual(top);
      expect(Math.min(...c.h)).toBeGreaterThanOrEqual(low);
      const h = c.h.slice();
      mixColumn(c, kappa);
      c.h.forEach((v, k) => expect(Math.abs(v / h[k] - 1)).toBeLessThan(1e-13));
    }
  });
});

describe('the heating of the Earth (Held and Suarez 1994)', () => {
  const d = heldSuarez(kappa);
  const { table } = driveTable(d);
  it('asks for their temperatures', () => {
    const paper = (lat: number, p: number) => Math.max(200, (315 - 60 * Math.sin(lat) ** 2 - 10 * Math.log(p) * Math.cos(lat) ** 2) * p ** kappa);
    for (const lat of [0, 0.4, -0.9, 1.5]) for (const p of [1.02, 0.9, 0.5, 0.25, 0.1, 0.01]) {
      const [x, z] = [Math.cos(lat), Math.sin(lat)];
      expect(driveGoal(table, p ** kappa, drivePattern(d.pattern, 1, 0, x, 0, z), d.floor)).toBeCloseTo(paper(lat, p), 1);
    }
  });
  it('acts in 40 days aloft and 4 near the ground at the equator, with a day of drag there', () => {
    const c = column(new Array<number>(40).fill(0).map((_, k) => 400 * (2 - k / 40)));
    const before = { u: c.u.slice(), h: c.h.slice() };
    const dt = 1e-4;
    driveColumn(c, { kappa, cp: 1, omega: 1 }, d, table, [1, 0, 0], 0, dt);
    const rate = (k: number) => -Math.log(c.u[4 * k + 1] / before.u[4 * k + 1]) / dt;
    expect(Math.abs(rate(5))).toBe(0);
    const s = airLevels(40);
    expect(rate(39)).toBeCloseTo((0.5 * (s[39] + 1) - 0.7) / 0.3, 2);
    const heat = (k: number) => {
      const pi = meanExner(s[k], s[k + 1], kappa);
      return (c.h[k] - before.h[k]) / dt / (driveGoal(table, pi, 0, 200) / pi - before.h[k]);
    };
    expect(heat(5)).toBeCloseTo(1 / 40, 5);
    expect(heat(39)).toBeCloseTo(1 / 40 + (1 / 4 - 1 / 40) * rate(39), 3);
  });
});

describe('the heating of the hot Jupiter (Menou and Rauscher 2009)', () => {
  it('has 1600 K at the bottom and about 1210 at 2000 km, near 50 hPa, where the contrast ends', () => {
    const a = hotAir(20);
    const { table } = driveTable(a.drive!);
    const k = HOT_AIR.R / HOT_AIR.cp;
    const at = (p: number, s: number) => driveGoal(table, p ** k, s, 0);
    expect(at(1, 0)).toBeCloseTo(1600, 0);
    expect(at(1, 1) - at(1, -1)).toBeCloseTo(600, 0);
    // (The mean column, up from the bottom.)
    let [z, p] = [0, 1];
    for (; z < 2e6; z += 1000) p *= Math.exp((-1000 * HOT_AIR.g) / HOT_AIR.R / at(p, 0));
    expect(at(p, 0)).toBeCloseTo(1210, 0);
    expect(p).toBeGreaterThan(0.045);
    expect(p).toBeLessThan(0.055);
    expect(at(0.9 * p, 1)).toBe(at(0.9 * p, -1));
    expect(at(1.2 * p, 1)).toBeGreaterThan(at(1.2 * p, -1));
    expect(a.drive!.rate).toBeCloseTo(1 / 1.7315, 3);
  });
});

it('every flow of many layers has its own start, and only the heated ones a drive', () => {
  expect(GLOBE_FLOWS.filter((flow) => flowStart({ flow }).layers && airFlow({ flow }).drive)).toEqual(['climate', 'hotair']);
});
