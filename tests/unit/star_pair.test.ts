// Several relativistic stars' initial data, solved for (src/reference/star_pair.ts).
import { describe, expect, it } from 'vitest';
import { solveStars, starsData } from '../../src/reference/star_pair';
import { AL, AXX, CHI, NF } from '../../src/reference/z4c';

const S = { rhoC: 1.28e-3, K: 100, gamma: 2 };

describe('several stars, the constraints solved', () => {
  it('one star at rest is the star: nothing is left to solve for', () => {
    const s = solveStars([{ ...S, v: [0, 0, 0], at: [0, 0, 0] }], { h: 1.5 });
    expect(s.passes).toBe(1);
    expect(s.c[0]).toBeCloseTo(1, 12);
    expect(s.a[0]).toBeCloseTo(1, 12);
    // (Not Math.max(...array): a hundred thousand arguments overflow the stack where it is small.)
    expect(s.fields[0].reduce((m, v) => Math.max(m, Math.abs(v)), 0)).toBeLessThan(1e-12);
    expect(s.adm).toBeCloseTo(1.4, 2);
  });

  it('two stars thrown at each other: each keeps its rest mass, and the constraints hold between the lattice points', () => {
    const stars = [{ ...S, v: [0.15, 0, 0] as const, at: [-12, 0, 0] as const }, { ...S, v: [-0.15, 0, 0] as const, at: [12, 0, 0] as const }];
    const s = solveStars(stars, { h: 1.5, tol: 1e-6 });
    expect(s.change).toBeLessThan(1e-6);
    // Each star in the other's field: c is about 1 + M / (2 d), and the star that much smaller.
    expect(s.c[0]).toBeGreaterThan(1.025);
    expect(s.c[0]).toBeLessThan(1.04);
    expect(s.c[1]).toBeCloseTo(s.c[0], 9);
    // The rest mass of the star alone is 1.506 (a lattice this coarse sums it to a few percent).
    expect(Math.abs(s.restMass[0] / 1.506 - 1)).toBeLessThan(0.03);
    // Less than the two alone (2.8) by their binding, more by their motion.
    expect(s.adm).toBeGreaterThan(2.7);
    expect(s.adm).toBeLessThan(2.85);
    const d = starsData(s);
    const out = new Float64Array(NF);
    const at = (x: number, y: number, z: number) => {
      out.fill(0);
      d.data(x, y, z, out);
      const psi = (out[CHI] + 1) ** -0.25;
      return { psi, alpha: out[AL] + 1, A: [0, 1, 2, 3, 4, 5].map((q) => out[AXX + q] * psi ** 6) };
    };
    const SYM = [0, 1, 2, 1, 3, 4, 2, 4, 5];
    const e = 0.4;
    for (const p of [[-10, 2, 1], [-13, -3, 2], [0, 1, 0.5]]) {
      const [x, y, z] = p;
      const c = at(x, y, z);
      // The gas there: both stars' (they do not overlap).
      let E = 0;
      const Sv = [0, 0, 0];
      for (let k = 0; k < 2; k++) {
        const g = d.gas(k, x, y, z);
        if (!(g.rho > 0)) continue;
        const v2 = c.psi ** 4 * (g.v[0] ** 2 + g.v[1] ** 2 + g.v[2] ** 2);
        const hw = (g.rho + 2 * g.p) / (1 - v2);
        E += hw - g.p;
        for (let i = 0; i < 3; i++) Sv[i] += hw * g.v[i];
      }
      const lap = (at(x + e, y, z).psi + at(x - e, y, z).psi + at(x, y + e, z).psi + at(x, y - e, z).psi + at(x, y, z + e).psi + at(x, y, z - e).psi - 6 * c.psi) / (e * e);
      let aa = 0;
      for (let q = 0; q < 9; q++) aa += c.A[SYM[q]] ** 2;
      const rhs = -2 * Math.PI * c.psi ** 5 * E - (aa / 8) * c.psi ** -7;
      expect(Math.abs(lap - rhs)).toBeLessThan(0.03 * Math.abs(rhs) + 2e-6);
      // d_j A_ij = 8 pi psi^10 S^i.
      for (let i = 0; i < 3; i++) {
        let div = 0;
        for (let j = 0; j < 3; j++) {
          const q = [x, y, z];
          q[j] += e;
          const hi = at(q[0], q[1], q[2]).A[SYM[i * 3 + j]];
          q[j] -= 2 * e;
          div += (hi - at(q[0], q[1], q[2]).A[SYM[i * 3 + j]]) / (2 * e);
        }
        const want = 8 * Math.PI * c.psi ** 10 * Sv[i];
        expect(Math.abs(div - want)).toBeLessThan(0.05 * Math.abs(want) + 1e-4);
      }
    }
  }, 120000);
});
