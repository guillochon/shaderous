// The one-layer reference (src/reference/shallow.ts), which the GPU follows step by step (globe-gpu-reference).
import { describe, expect, it } from 'vitest';
import { RefShallow } from '../../src/reference/shallow';
import { globeFlow, solidZonal } from '../../src/sphere/flows';
import { buildGlobe, type GlobeGrid } from '../../src/sphere/grid';
import { CONE, earthLand, terrainHeights } from '../../src/sphere/terrain';

/** The grid turned about the x axis, so that the planet's own axis leans by `angle` from the pentagons'. */
function leaned(g: GlobeGrid, angle: number): GlobeGrid {
  const [c, s] = [Math.cos(angle), Math.sin(angle)];
  const turn = (a: Float64Array) => {
    const b = a.slice();
    for (let i = 0; i < a.length; i += 3) [b[i + 1], b[i + 2]] = [c * a[i + 1] - s * a[i + 2], s * a[i + 1] + c * a[i + 2]];
    return b;
  };
  const out = { ...g } as unknown as Record<string, unknown>;
  for (const [k, v] of Object.entries(g)) if (v instanceof Float64Array && VECTORS.includes(k)) out[k] = turn(v);
  return out as unknown as GlobeGrid;
}
const VECTORS = ['point', 'center', 'corner', 'mid', 'normal'];

describe('one layer on a globe', () => {
  it('keeps a steady wind at 45 degrees to the grid (Williamson test 2), at order 1.8 or better', () => {
    const f = solidZonal();
    for (const angle of [0, Math.PI / 4]) {
      const errs = [16, 32].map((n) => {
        const r = new RefShallow(leaned(buildGlobe(n), angle), f.init, { ...f.units, limit: true });
        const a = r.u.slice();
        r.runTo(0.5);
        let [e, w] = [0, 0];
        for (let c = 0; c < r.grid.cells; c++) {
          e += r.grid.area[c] * (r.u[4 * c] - a[4 * c]) ** 2;
          w += r.grid.area[c];
        }
        return Math.sqrt(e / w);
      });
      expect(Math.log2(errs[0] / errs[1]), `${angle}: ${errs}`).toBeGreaterThan(1.8);
      expect(errs[1]).toBeLessThan(1e-4);
    }
  });

  it('keeps still water still over mountains, to the last digits', () => {
    const f = globeFlow({ flow: 'rest', terrain: 'earth' });
    const r = new RefShallow(buildGlobe(16), f.init, { ...f.units, limit: true, ground: f.ground });
    for (let i = 0; i < 60; i++) r.step();
    let top = 0;
    for (let c = 0; c < r.grid.cells; c++) top = Math.max(top, Math.hypot(r.u[4 * c + 1], r.u[4 * c + 2], r.u[4 * c + 3]) / r.u[4 * c]);
    expect(top / f.units.speed).toBeLessThan(1e-9);
  });
});

describe('the ground', () => {
  const at = (h: (x: number, y: number, z: number) => number, lon: number, lat: number) => {
    const [l, p] = [(lon * Math.PI) / 180, (lat * Math.PI) / 180];
    return h(Math.cos(p) * Math.cos(l), Math.cos(p) * Math.sin(l), Math.sin(p));
  };
  it('has the Earth’s land where it is', () => {
    const h = terrainHeights('earth')!;
    expect(earthLand().length).toBe(64800);
    expect(at(h, 88, 32)).toBeGreaterThan(4000); // Tibet
    expect(at(h, -106, 39)).toBeGreaterThan(2000); // the Rocky Mountains
    expect(at(h, 0, -89)).toBeGreaterThan(2000); // Antarctica
    expect(at(h, -150, 0)).toBe(0); // the Pacific
    expect(at(h, -30, 40)).toBe(0); // the Atlantic
    expect(at(h, 180, 0)).toBe(at(h, -180, 0));
    expect(at(terrainHeights('earth', 0.5)!, 88, 32)).toBeCloseTo(0.5 * at(h, 88, 32), 6);
  });
  it('has the mountain of Williamson’s test 5', () => {
    const h = terrainHeights('mountain')!;
    expect(at(h, -90, 30)).toBeCloseTo(CONE.height, 6);
    expect(at(h, -90, 40)).toBeCloseTo(1000, 6);
    expect(at(h, -65, 30)).toBe(0);
    expect(terrainHeights('flat')).toBeNull();
    expect(terrainHeights('earth', 0)).toBeNull();
  });
  it('is lowered where the layer would not cover it, and left out where the weather needs it level', () => {
    const wide = globeFlow({ flow: 'rest', terrain: 'earth', wave: 100 });
    let top = 0;
    for (let i = 0; i < 180; i++) for (let j = 0; j < 360; j += 2) top = Math.max(top, at(wide.ground!, j - 180, i - 89.5));
    expect(top).toBeGreaterThan(0.3);
    expect(top).toBeLessThanOrEqual(0.6 + 1e-9);
    expect(globeFlow({ flow: 'spot', terrain: 'earth' }).ground).toBeUndefined();
    expect(globeFlow({ flow: 'jet' }).ground).toBeUndefined();
  });
});
