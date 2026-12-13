// A stored metric for the gas (src/gr/stored.ts; plans/evolving-metric.md stage 4).
import { describe, expect, it } from 'vitest';
import { conformallyFlat, kerrSchildStored, rootGamma, storedCons, storedPrim } from '../../src/gr/stored';
import { metricAt } from '../../src/reference/gr_metric';
import { primToCons } from '../../src/reference/grmhd';
import { matterSlot, storedSlot } from '../../src/gpu/shaders';

describe('a stored metric', () => {
  const bh = { mass: 1, spin: 0.7 };
  const field = kerrSchildStored(bh, 0.05);
  const points: [number, number, number][] = [[3, 0.5, -1], [-2, 4, 0.3], [0.2, -1.9, 2.5], [10, -7, 4]];

  it('sampled from Kerr-Schild has sqrt(-g) = 1', () => {
    for (const x of points) {
      const m = field(...x);
      expect((1 + m.alpha1) * rootGamma(m)).toBeCloseTo(1, 12);
    }
  });

  it('gives the closed form its own state: the state of section 31 where sqrt(-g) = 1', () => {
    const gamma = 4 / 3;
    for (const x of points) {
      const m = field(...x);
      const k = metricAt(bh, x);
      const v: [number, number, number] = [0.3, -0.2, 0.4];
      // The normal observers' velocity v = u~ / W, W from gamma_ij v^i v^j.
      const vl = k.l[0] * v[0] + k.l[1] * v[1] + k.l[2] * v[2];
      const W = 1 / Math.sqrt(1 - (v[0] * v[0] + v[1] * v[1] + v[2] * v[2] + 2 * k.H * vl * vl));
      const a = storedCons(1.7, v, 0.4, m, gamma);
      const b = primToCons({ rho: 1.7, u: [W * v[0], W * v[1], W * v[2]], p: 0.4, B: [0, 0, 0] }, k, gamma);
      expect(a.D).toBeCloseTo(b.D, 11);
      expect(a.E).toBeCloseTo(b.E, 11);
      for (let i = 0; i < 3; i++) expect(a.S[i]).toBeCloseTo(b.S[i], 11);
    }
  });

  it('of gas at rest in a conformally flat metric: D = psi^6 rho, no momentum, E = sqrt(-g) (alpha (rho + e) - rho)', () => {
    const m = conformallyFlat(0.7, 1.2);
    const c = storedCons(2, [0, 0, 0], 0.5, m, 2);
    expect(c.D).toBeCloseTo(1.2 ** 6 * 2, 12);
    expect(Math.hypot(...c.S)).toBe(0);
    // -T^t_t - rho u^t = (rho + e) - rho / alpha, times sqrt(-g) = alpha psi^6.
    expect(c.E).toBeCloseTo(0.7 * 1.2 ** 6 * (2 + 0.5 - 2 / 0.7), 12);
  });

  it('gives back the gas its state was made from (storedPrim), on Kerr-Schild and in a star', () => {
    const gamma = 2;
    const metrics = [...points.map((x) => field(...x)), conformallyFlat(0.67, 1.19), conformallyFlat(0.16, 1.6)];
    for (const m of metrics) {
      for (const v of [[0, 0, 0], [0.1, -0.05, 0.02], [-0.02, 0.15, 0.1]] as [number, number, number][]) {
        const c = storedCons(1.28e-3, v, 1.6e-4, m, gamma);
        const w = storedPrim(c, m, gamma);
        expect(w.rho / 1.28e-3).toBeCloseTo(1, 9);
        expect(w.p / 1.6e-4).toBeCloseTo(1, 8);
        for (let i = 0; i < 3; i++) expect(w.v[i]).toBeCloseTo(v[i], 9);
      }
    }
  });

  it('refuses gas at or above the speed of light', () => {
    expect(() => storedCons(1, [0.9, 0, 0], 1, conformallyFlat(1, 1.1), 2)).toThrow(/speed of light/);
  });

  it('is off in the slot unless a run has one', () => {
    expect(storedSlot(false, 0)).toContain('const GR_STORED = false;');
    expect(storedSlot(false, 0)).not.toContain('@binding');
    expect(storedSlot(true, 0.3)).toContain('@binding(90)');
  });

  it('has its rate of change in the slot only where the metric evolves, and its mirrors only where asked', () => {
    expect(storedSlot(true, 0)).toContain('const GR_EVOLVING = false;');
    expect(storedSlot(true, 0)).not.toContain('@binding(93)');
    expect(storedSlot(true, 0.1, true)).toContain('const GR_EVOLVING = true;');
    expect(storedSlot(true, 0.1, true)).toContain('@binding(93)');
    expect(storedSlot(true, 0)).toContain('vec3<bool>(false, false, false)');
    expect(storedSlot(true, 0, false, [true, false, true])).toContain('vec3<bool>(true, false, true)');
  });

  it('weighs nothing in the metric unless a run has gas', () => {
    expect(matterSlot(false)).toContain('const Z4C_MATTER = false;');
    expect(matterSlot(false)).not.toContain('@binding');
    expect(matterSlot(true)).toContain('@binding(30)');
  });
});
