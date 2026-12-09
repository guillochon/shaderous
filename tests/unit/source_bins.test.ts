import { describe, expect, it } from 'vitest';
import { binSources, MAX_SOURCES, packSources, SOURCE_BIN_WORDS, SOURCE_BYTES, sourceBinDims, type SourceSpec } from '../../src/sim';

/** mulberry32, so the draws are the same each run. */
function rng(seed: number) {
  return () => {
    seed = (seed + 0x6d2b79f5) | 0;
    let t = Math.imul(seed ^ (seed >>> 15), 1 | seed);
    t = (t + Math.imul(t ^ (t >>> 7), 61 | t)) ^ t;
    return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
  };
}

const f = Math.fround;

/** hydro/sources.wgsl: does the source reach the cell at x (float32, every face periodic)? */
function reaches(x: number[], q: SourceSpec, ndim: number): boolean {
  const d = [0, 1, 2].map((a) => {
    if (a === 2 && ndim < 3) return 0;
    const v = f(x[a] - f(q.pos[a]));
    return v - Math.round(v);
  });
  return Math.hypot(...d) / f(q.radius) < 1;
}

/** The bin the shader takes for the cell at x. */
function binOf(x: number[], ndim: number): number {
  const nb = sourceBinDims(ndim);
  const c = nb.map((n, a) => Math.min(Math.floor(Math.max(x[a], 0) * n), n - 1));
  return (c[2] * nb[1] + c[1]) * nb[0] + c[0];
}

describe('sources sorted into bins', () => {
  for (const ndim of [1, 2, 3]) {
    it(`every cell a source reaches has it in its bin (${ndim}D)`, () => {
      const r = rng(ndim);
      const list: SourceSpec[] = Array.from({ length: MAX_SOURCES }, (_, i) => ({
        pos: [r(), ndim > 1 ? r() : 0.5, ndim > 2 ? r() : 0.5],
        radius: i % 17 === 0 ? 0.3 * r() : 0.001 + 0.06 * r(),
        softness: 0.5,
        vel: [0, 0, 0],
        rate: 1,
        decay: 0,
        ...(i % 41 === 0 ? { carrier: 0 } : {}),
      }));
      const bins = binSources(list, ndim);
      const n = ndim === 3 ? 64 : ndim === 2 ? 256 : 4096;
      let reached = 0;
      let tested = 0;
      for (let t = 0; t < 20000; t++) {
        // Cell centers of a grid of n per side, and of grids finer and coarser than the bins.
        const m = [n, 3 * n, 7, 40][t % 4];
        const cell = () => (Math.floor(r() * m) + 0.5) / m;
        const x = [f(cell()), ndim > 1 ? f(cell()) : 0.5, ndim > 2 ? f(cell()) : 0.5];
        const b = binOf(x, ndim);
        list.forEach((q, i) => {
          const set = (bins[b * SOURCE_BIN_WORDS + (i >> 5)] >>> (i & 31)) & 1;
          if (q.carrier !== undefined) expect(set).toBe(1);
          else if (reaches(x, q, ndim)) {
            reached++;
            expect(set, `source ${i} at ${q.pos} r ${q.radius}, cell ${x}`).toBe(1);
          }
          tested += set;
        });
      }
      expect(reached).toBeGreaterThan(1000);
      // The bins do cut the work: far fewer tests than every source in every cell.
      expect(tested).toBeLessThan(0.5 * 20000 * MAX_SOURCES);
    });
  }

  it('packs the count, the bins and the masks where the shader reads them', () => {
    const q: SourceSpec = { pos: [0.1, 0.2, 0.3], radius: 0.01, softness: 0.5, vel: [0, 0, 0], rate: 1, decay: 0 };
    const buf = packSources([q, q], 2);
    expect(buf.byteLength).toBe(SOURCE_BYTES);
    const u = new Uint32Array(buf);
    expect([...u.slice(0, 4)]).toEqual([2, 16, 16, 1]);
    const masks = u.slice(4 + 12 * MAX_SOURCES);
    expect(masks.length).toBe(1024 * 4);
    // Bin (1, 3) holds both.
    expect(masks[(3 * 16 + 1) * SOURCE_BIN_WORDS]).toBe(3);
  });
});
