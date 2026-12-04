import { describe, expect, it } from 'vitest';
import { regionCaps } from '../../src/stream/regions.js';
import { viewRegion } from '../../src/stream/follow';

/** A mesh refined everywhere to `level`: root blocks of 16 cells, `roots` of them on each active axis. */
function fullMesh(ndim: number, roots: number, level: number) {
  const side = roots << level;
  const levels: number[] = [];
  const locations: number[] = [];
  for (let z = 0; z < (ndim === 3 ? side : 1); z++)
    for (let y = 0; y < side; y++)
      for (let x = 0; x < side; x++) {
        levels.push(level);
        locations.push(x, y, z);
      }
  const rootSize = [16 * roots, 16 * roots, ndim === 3 ? 16 * roots : 1];
  const blockSize = [16, 16, ndim === 3 ? 16 : 1];
  return { levels: Int32Array.from(levels), locations: Int32Array.from(locations), rootSize, blockSize };
}

/** The mesh sent: each leaf merged to its cap, the same block once. */
function sent(m: ReturnType<typeof fullMesh>, caps: Int32Array) {
  const out = new Map<string, { l: number; c: number[] }>();
  for (let b = 0; b < m.levels.length; b++) {
    const l = caps[b];
    const c = [0, 1, 2].map((a) => m.locations[3 * b + a] >> (m.levels[b] - l));
    out.set(`${l}/${c}`, { l, c });
  }
  return [...out.values()];
}

/** The largest level step between blocks that touch (faces, edges, corners; the box periodic). */
function worstStep(blocks: { l: number; c: number[] }[], ndim: number, roots: number, finest: number) {
  const n = roots << finest;
  const span = (b: { l: number; c: number[] }, a: number) => {
    const w = 1 << (finest - b.l);
    return [b.c[a] * w, (b.c[a] + 1) * w];
  };
  // Intervals on a ring of n: they touch when they overlap or meet, either way round.
  const touch = (p: number[], q: number[]) => [-n, 0, n].some((s) => p[0] <= q[1] + s && q[0] + s <= p[1]);
  let worst = 0;
  for (let i = 0; i < blocks.length; i++)
    for (let j = i + 1; j < blocks.length; j++) {
      const A = blocks[i];
      const B = blocks[j];
      if ([0, 1, 2].slice(0, ndim).every((a) => touch(span(A, a), span(B, a)))) worst = Math.max(worst, Math.abs(A.l - B.l));
    }
  return worst;
}

describe('live stream regions', () => {
  it('sends a 2D region finer, the rest at the base, balanced around a periodic box', () => {
    const m = fullMesh(2, 2, 4);
    const caps = regionCaps(m, 0, [{ lo: [0.9, 0.9, 0], hi: [1, 1, 1], level: 4 }]);
    // Never finer than the run's own leaves.
    for (let b = 0; b < caps.length; b++) expect(caps[b]).toBeLessThanOrEqual(m.levels[b]);
    const blocks = sent(m, caps);
    expect(worstStep(blocks, 2, 2, 4)).toBeLessThanOrEqual(1);
    // The region's corner block is at its level; the far side of the box is coarse.
    const at = (x: number, y: number) => caps[y * 32 + x];
    expect(at(31, 31)).toBe(4);
    expect(at(12, 12)).toBeLessThanOrEqual(1);
    // (Around the wrap: the block beside the region across the box's edge is graded too.)
    expect(at(0, 31)).toBeGreaterThanOrEqual(2);
    // Much less than the whole mesh at level 4.
    expect(blocks.length).toBeLessThan(m.levels.length / 4);
  });

  it('grades a 3D slab across faces, edges and corners', () => {
    // (A slab flat on z, as a slice asks: the blocks the plane lies in.)
    const m = fullMesh(3, 2, 3);
    const caps = regionCaps(m, 1, [{ lo: [0, 0, 0.5], hi: [0.25, 0.25, 0.5], level: 3 }]);
    const blocks = sent(m, caps);
    expect(worstStep(blocks, 3, 2, 3)).toBeLessThanOrEqual(1);
    expect(Math.min(...caps)).toBe(1);
    expect(Math.max(...caps)).toBe(3);
  });

  it('changes nothing without regions', () => {
    const m = fullMesh(2, 2, 3);
    const caps = regionCaps(m, 2, []);
    expect([...new Set(caps)]).toEqual([2]);
  });
});

describe('the region a view shows', () => {
  const v = { sliceAxis: 2, slicePos: 0.5, mode: 'slice' as const };

  it('is the part of the box on the screen, at a cell a pixel', () => {
    // The box four screens wide, its corner one screen up and left of the screen's.
    const r = viewRegion(v, 2, 32, [1000, 1000], [-1, -1, 3, 3], true, 10)!;
    expect(r.lo[0]).toBeCloseTo(0.25);
    expect(r.hi[0]).toBeCloseTo(0.5);
    // Screen y runs down: the screen's top is the box's 0.75.
    expect(r.lo[1]).toBeCloseTo(0.5);
    expect(r.hi[1]).toBeCloseTo(0.75);
    // 4000 pixels across the box, 32 cells at level 0: level 6 has 2048, level 7 4096.
    expect(r.level).toBe(6);
  });

  it('is a thin slab at the slice in 3D, on the slice plane\'s axes', () => {
    const r = viewRegion({ sliceAxis: 0, slicePos: 0.3, mode: 'slice' }, 3, 32, [512, 512], [0, 0, 1, 1], true, 4)!;
    expect(r.lo[0]).toBeCloseTo(0.3);
    expect(r.hi[0]).toBeCloseTo(0.3);
    expect([r.lo[1], r.hi[1], r.lo[2], r.hi[2]]).toEqual([0, 1, 0, 1]);
    expect(r.level).toBe(4);
  });

  it('is the whole box for the volume, and nothing off the screen', () => {
    expect(viewRegion({ ...v, mode: 'volume' }, 3, 32, [800, 600], [0.2, 0.1, 0.8, 0.9], false, 5)).toEqual({ lo: [0, 0, 0], hi: [1, 1, 1], level: 3 });
    expect(viewRegion(v, 2, 32, [800, 800], [1.2, 0, 2.2, 1], true, 5)).toBeNull();
    expect(viewRegion(v, 2, 32, [800, 800], null, true, 5)).toBeNull();
  });
});
