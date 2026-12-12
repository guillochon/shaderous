// A star in equilibrium in general relativity (src/reference/tov.ts).
import { describe, expect, it } from 'vitest';
import { tov } from '../../src/reference/tov';

describe('the Tolman-Oppenheimer-Volkoff star', () => {
  // The model of Font et al. (2002): K = 100, Gamma = 2, central density 1.28e-3; M = 1.4, R = 14.15 km = 9.58 M_sun.
  const star = tov(1.28e-3, 100, 2);

  it('has the published mass and radius', () => {
    expect(star.mass).toBeCloseTo(1.4, 2);
    expect(star.radius * 1.4766).toBeCloseTo(14.15, 1);
  });

  it('joins the Schwarzschild metric outside, and is smooth at the center', () => {
    const a = star.at(star.radiusIso * (1 - 1e-6));
    const b = star.at(star.radiusIso * (1 + 1e-6));
    expect(a.alpha).toBeCloseTo(b.alpha, 4);
    expect(a.psi).toBeCloseTo(b.psi, 4);
    const c = star.at(0);
    const d = star.at(1e-3);
    expect(c.rho).toBeCloseTo(1.28e-3, 8);
    expect(d.psi).toBeCloseTo(c.psi, 5);
    expect(d.alpha).toBeCloseTo(c.alpha, 5);
  });

  it('is in balance in isotropic coordinates: dp/dr = -(e + p) d(ln alpha)/dr', () => {
    for (const r of [1, 3, 5, 7]) {
      const h = 1e-2;
      const [m, q, p] = [star.at(r - h), star.at(r), star.at(r + h)];
      const e = q.rho + q.p / (2 - 1);
      const lhs = (p.p - m.p) / (2 * h);
      const rhs = (-(e + q.p) * (Math.log(p.alpha) - Math.log(m.alpha))) / (2 * h);
      expect(Math.abs(lhs / rhs - 1)).toBeLessThan(1e-3);
    }
  });
});
