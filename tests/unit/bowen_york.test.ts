import { describe, expect, it } from 'vitest';
import { bowenYork, bowenYorkA, tridiagonalEigen } from '../../src/reference/bowen_york';

describe('Bowen-York punctures', () => {
  it('diagonalizes a tridiagonal matrix', () => {
    const n = 40;
    const { values, vectors } = tridiagonalEigen(new Float64Array(n).fill(-2), new Float64Array(n).fill(1));
    const want = Array.from({ length: n }, (_, k) => -4 * Math.sin(((k + 1) * Math.PI) / (2 * (n + 1))) ** 2).sort((a, b) => a - b);
    const got = Array.from(values).sort((a, b) => a - b);
    got.forEach((v, i) => expect(v).toBeCloseTo(want[i], 12));
    // Vectors: A v = lambda v, for one of them.
    for (const m of [0, 17]) {
      for (let i = 1; i < n - 1; i++) {
        const av = vectors[(i - 1) * n + m] - 2 * vectors[i * n + m] + vectors[(i + 1) * n + m];
        expect(av).toBeCloseTo(values[m] * vectors[i * n + m], 12);
      }
    }
  });

  it('has no trace and no divergence', () => {
    const holes = [{ m: 0.5, at: [0, 1, 0] as const, p: [0.1, 0.02, -0.03] as const, s: [0.05, -0.1, 0.2] as const }];
    const at = (x: number, y: number, z: number) => {
      const o = new Float64Array(6);
      bowenYorkA(holes, x, y, z, o);
      return o;
    };
    const p = [0.7, 0.2, -0.4];
    const A = at(p[0], p[1], p[2]);
    expect(A[0] + A[3] + A[5]).toBeCloseTo(0, 13);
    const h = 1e-4;
    const idx = [[0, 1, 2], [1, 3, 4], [2, 4, 5]];
    for (let i = 0; i < 3; i++) {
      let div = 0;
      for (let j = 0; j < 3; j++) {
        const a = [...p], b = [...p];
        a[j] += h;
        b[j] -= h;
        div += (at(a[0], a[1], a[2])[idx[i][j]] - at(b[0], b[1], b[2])[idx[i][j]]) / (2 * h);
      }
      expect(Math.abs(div)).toBeLessThan(1e-6);
    }
  });

  it('gives the masses of a published binary', () => {
    // Run R1 of Baker et al. 2006 as in Bruegmann et al. 2008 (section VI A): hole masses 0.505, total 0.996.
    const r = bowenYork([
      { m: 0.483, at: [0, 3.257, 0], p: [-0.133, 0, 0] },
      { m: 0.483, at: [0, -3.257, 0], p: [0.133, 0, 0] },
    ], { h: 0.125, pad: 1, stretch: 1.25, edge: 300 });
    expect(r.change).toBeLessThan(1e-10);
    expect(r.masses[0]).toBeCloseTo(0.505, 3);
    expect(r.masses[1]).toBeCloseTo(r.masses[0], 5);
    expect(r.adm).toBeCloseTo(0.996, 3);
    // The equation, by differences of the interpolated solution at a point between the holes' even spacing.
    const h = 0.125;
    const p = [0.3125, 2.9375, 0.1875];
    const lap = (r.u(p[0] + h, p[1], p[2]) + r.u(p[0] - h, p[1], p[2]) + r.u(p[0], p[1] + h, p[2]) + r.u(p[0], p[1] - h, p[2]) + r.u(p[0], p[1], p[2] + h) + r.u(p[0], p[1], p[2] - h) - 6 * r.u(p[0], p[1], p[2])) / (h * h);
    const A = new Float64Array(6);
    bowenYorkA([{ m: 0.483, at: [0, 3.257, 0], p: [-0.133, 0, 0] }, { m: 0.483, at: [0, -3.257, 0], p: [0.133, 0, 0] }], p[0], p[1], p[2], A);
    const a2 = A[0] ** 2 + A[3] ** 2 + A[5] ** 2 + 2 * (A[1] ** 2 + A[2] ** 2 + A[4] ** 2);
    const rhs = (-a2 / 8) * r.psi(p[0], p[1], p[2]) ** -7;
    expect(Math.abs(lap / rhs - 1)).toBeLessThan(0.02);
  }, 120000);
});
