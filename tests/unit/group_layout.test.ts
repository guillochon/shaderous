// The sink and source tools' group layouts (src/ui/group_layout.ts).
import { describe, expect, it } from 'vitest';
import { groupLayout, groupSpacing } from '../../src/ui/group_layout';

const r = (p: number[]) => Math.hypot(p[0], p[1], p[2]);
const key = (p: number[]) => p.map((v) => (Math.abs(v) < 1e-9 ? 0 : v).toFixed(6)).join(',');

describe('group layout', () => {
  it('a count of one is the center alone', () => {
    for (const ndim of [1, 2, 3]) for (const random of [false, true]) expect(groupLayout(1, ndim, random, 7)).toEqual([[0, 0, 0]]);
  });

  it('places exactly Count points, all within the spread, in the run’s dimensions', () => {
    for (const ndim of [1, 2, 3]) {
      for (const random of [false, true]) {
        for (let count = 1; count <= 32; count++) {
          const pts = groupLayout(count, ndim, random, count);
          expect(pts).toHaveLength(count);
          for (const p of pts) {
            expect(r(p)).toBeLessThanOrEqual(1 + 1e-9);
            for (let a = ndim; a < 3; a++) expect(p[a]).toBe(0);
          }
          // No two members on top of one another.
          expect(new Set(pts.map(key)).size).toBe(count);
        }
      }
    }
  });

  it('the regular layout is symmetric where the lattice gives the count exactly', () => {
    // A lattice's own counts: 2D 4, 5, 9, 12, 13, 16, 21, 25; 3D 7, 8, 19, 27, 32.
    for (const [ndim, counts] of [[2, [4, 5, 9, 12, 13, 16, 21, 25]], [3, [7, 8, 19, 27, 32]], [1, [2, 3, 4, 7]]] as const) {
      for (const count of counts) {
        const pts = groupLayout(count, ndim, false);
        const set = new Set(pts.map(key));
        for (const p of pts) {
          // The mirror image across each axis is also a member, and so the group is centered.
          for (let a = 0; a < ndim; a++) {
            const q = [...p];
            q[a] = -q[a];
            expect(set.has(key(q)), `${ndim}D count ${count}: ${key(q)}`).toBe(true);
          }
        }
        const mean = [0, 1, 2].map((a) => pts.reduce((s, p) => s + p[a], 0) / count);
        for (const m of mean) expect(Math.abs(m)).toBeLessThan(1e-9);
      }
    }
  });

  it('a regular layout fills the circle: its farthest member is near the edge', () => {
    for (const ndim of [2, 3]) for (const count of [9, 21, 32]) expect(Math.max(...groupLayout(count, ndim, false).map(r))).toBeGreaterThan(0.6);
  });

  it('the seeded random layout is reproducible, and another seed gives another', () => {
    for (const ndim of [1, 2, 3]) {
      expect(groupLayout(12, ndim, true, 42)).toEqual(groupLayout(12, ndim, true, 42));
      expect(groupLayout(12, ndim, true, 42)).not.toEqual(groupLayout(12, ndim, true, 43));
    }
  });

  it('the spacing follows from the count', () => {
    expect(groupSpacing(1, 0.1, 2)).toBeCloseTo(0.1 * Math.sqrt(Math.PI));
    expect(groupSpacing(8, 0.1, 3)).toBeLessThan(groupSpacing(2, 0.1, 3));
  });
});
