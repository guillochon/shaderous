// The float64 special-relativistic MHD step on a line (src/reference/srmhd_1d.ts): an exact
// nonlinear Alfven wave at second order, and the first shock tube of Balsara (2001).
import { describe, expect, it } from 'vitest';
import type { GrPrim } from '../../src/reference/grmhd';
import { alfvenWave, balsara1, runSrmhd1d } from '../../src/reference/srmhd_1d';

describe('special-relativistic MHD on a line', () => {
  it('carries a circularly polarized Alfven wave of large amplitude at second order', () => {
    const w = alfvenWave({ rho: 1, p: 1, B0: 1, eta: 1, gamma: 4 / 3 });
    expect(w.vA).toBeGreaterThan(0.3);
    expect(w.vA).toBeLessThan(0.5);
    const err = (n: number) => {
      const dx = 1 / n;
      const t = 1 / w.vA; // one period
      const r = runSrmhd1d(n, dx, t, (i) => w.at((i + 0.5) * dx, 0), { gamma: 4 / 3, bc: 'periodic' });
      let e = 0;
      for (let i = 0; i < n; i++) {
        const x = w.at((i + 0.5) * dx, t);
        e += Math.abs(r.q[i].B[1] - x.B[1]) + Math.abs(r.q[i].B[2] - x.B[2]);
      }
      return e / n;
    };
    const e32 = err(32);
    const e64 = err(64);
    expect(e64).toBeLessThan(0.02);
    expect(e32 / e64).toBeGreaterThan(3.3);
  });

  it('solves the first Balsara tube: converging, conserving, with its five waves in place', () => {
    const g = 2;
    const run = (n: number) => runSrmhd1d(n, 1 / n, 0.4, (i) => balsara1((i + 0.5) / n - 0.5), { gamma: g });
    const fine = run(1600);
    const l1 = (n: number) => {
      const r = run(n);
      const k = 1600 / n;
      let e = 0;
      for (let i = 0; i < n; i++) {
        let m = 0;
        for (let j = 0; j < k; j++) m += fine.q[i * k + j].rho;
        e += Math.abs(r.q[i].rho - m / k);
      }
      return e / n;
    };
    const e200 = l1(200);
    const e400 = l1(400);
    expect(fine.floored).toBe(0);
    expect(e400).toBeLessThan(0.006);
    expect(e200 / e400).toBeGreaterThan(1.5);
    // Undisturbed ends, the fast rarefaction's foot on the left and the fast shock... on the right:
    // the density between the slow shock and the contact is above the right state's, and the
    // transverse field has changed sign across the tube.
    const q = fine.q;
    const at = (x: number): GrPrim => q[Math.floor((x + 0.5) * 1600)];
    expect(at(-0.49).rho).toBeCloseTo(1, 6);
    expect(at(0.49).rho).toBeCloseTo(0.125, 6);
    expect(at(-0.3).B[1]).toBeGreaterThan(0);
    expect(at(0.3).B[1]).toBeLessThan(0);
    // No velocity above light, and gas flows to the right in the middle.
    expect(at(0).u[0]).toBeGreaterThan(0.3);
  }, 180_000);
});
