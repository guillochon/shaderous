// A star in equilibrium in general relativity (src/reference/tov.ts).
import { describe, expect, it } from 'vitest';
import { boostedStar, tov } from '../../src/reference/tov';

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

  it('boosted: at rest it is the star, and moving it is the same spacetime', () => {
    const still = boostedStar(star, 0);
    const p = [1.5, 2, -1];
    const q = star.at(Math.hypot(p[0], p[1], p[2]));
    const s0 = still.slice(p);
    expect(s0.alpha).toBeCloseTo(q.alpha, 12);
    expect(s0.gam[0]).toBeCloseTo(q.psi ** 4, 12);
    expect(Math.max(...s0.K.map(Math.abs))).toBeLessThan(1e-9);
    expect(still.gas(p[0], p[1], p[2]).vx).toBe(0);
    // Moving at v: g_tt = -lapse^2 + beta_x beta^x must be the boost of the star's own metric,
    // -gamma^2 (alpha^2 - psi^4 v^2), at the point of the star that sits there.
    const v = 0.1;
    const g = 1 / Math.sqrt(1 - v * v);
    const moving = boostedStar(star, v);
    const s1 = moving.slice(p);
    const at = star.at(Math.hypot(g * p[0], p[1], p[2]));
    const gtt = -s1.alpha * s1.alpha + s1.gam[0] * s1.beta[0] * s1.beta[0];
    expect(gtt).toBeCloseTo(-g * g * (at.alpha ** 2 - at.psi ** 4 * v * v), 12);
    // g_tx = beta_x = gamma^2 v (alpha^2 - psi^4).
    expect(s1.gam[0] * s1.beta[0]).toBeCloseTo(g * g * v * (at.alpha ** 2 - at.psi ** 4), 12);
    // The gas moves at v for the observers of the slice far from the center of a light star, and forward everywhere.
    expect(moving.gas(p[0], p[1], p[2]).vx).toBeGreaterThan(0);
    // The slice is not momentarily static: it has extrinsic curvature, odd along the motion.
    const a = moving.slice([2, 0.5, 0]).K[0];
    const b = moving.slice([-2, 0.5, 0]).K[0];
    expect(Math.abs(a)).toBeGreaterThan(1e-6);
    expect(a).toBeCloseTo(-b, 9);
  });
});
