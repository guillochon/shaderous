// The Goldberg grid of a globe (src/sphere/grid.ts): its counts, areas, neighbors and evenness.
import { describe, expect, it } from 'vitest';
import { buildGlobe, globeCellAt, globeCells } from '../../src/sphere/grid';

describe('the Goldberg grid', () => {
  for (const n of [1, 2, 8, 32])
    it(`closes at n = ${n}`, () => {
      const g = buildGlobe(n);
      expect(g.cells).toBe(globeCells(n));
      let pentagons = 0;
      let mutual = true;
      for (let c = 0; c < g.cells; c++) {
        if (g.nbr[6 * c + 5] < 0) pentagons++;
        for (let k = 0; k < 6; k++) {
          const o = g.nbr[6 * c + k];
          if (o < 0) continue;
          if (![...g.nbr.subarray(6 * o, 6 * o + 6)].includes(c)) mutual = false;
          const e = g.cellEdge[6 * c + k];
          if (e < 0 || ![g.edgeCell[2 * e], g.edgeCell[2 * e + 1]].includes(c) || ![g.edgeCell[2 * e], g.edgeCell[2 * e + 1]].includes(o)) mutual = false;
        }
      }
      expect(pentagons).toBe(12);
      expect(mutual).toBe(true);
      expect(g.area.reduce((a, b) => a + b, 0) / (4 * Math.PI)).toBeCloseTo(1, 12);
    });

  it('is as even as the plan measured', () => {
    const g = buildGlobe(32);
    const [lo, hi] = [Math.min(...g.area), Math.max(...g.area)];
    expect(hi / lo).toBeGreaterThan(1.34);
    expect(hi / lo).toBeLessThan(1.38);
    expect(g.minSpacing / Math.sqrt((4 * Math.PI) / g.cells)).toBeGreaterThan(0.95);
  });

  it('has sides whose normals and midpoints are square to each other', () => {
    const g = buildGlobe(16);
    let worst = 0;
    for (let e = 0; e < 3 * g.edges; e += 3) worst = Math.max(worst, Math.abs(g.normal[e] * g.mid[e] + g.normal[e + 1] * g.mid[e + 1] + g.normal[e + 2] * g.mid[e + 2]));
    expect(worst).toBeLessThan(1e-12);
  });

  it('finds the cell a direction lies in', () => {
    const n = 16;
    const g = buildGlobe(n);
    let wrong = 0;
    for (let q = 0; q < 1000; q++) {
      // (Points spread evenly over the sphere, off any symmetry of the grid.)
      const z = 1 - (2 * (q + 0.5)) / 1000;
      const a = 2.399963 * q + 0.1234;
      const v = [Math.sqrt(1 - z * z) * Math.cos(a), Math.sqrt(1 - z * z) * Math.sin(a), z];
      const c = globeCellAt(n, v);
      const near = (i: number) => g.point[3 * i] * v[0] + g.point[3 * i + 1] * v[1] + g.point[3 * i + 2] * v[2];
      for (let o = 0; o < g.cells; o++)
        if (near(o) > near(c) + 1e-12) {
          wrong++;
          break;
        }
    }
    expect(wrong).toBe(0);
  });
});
