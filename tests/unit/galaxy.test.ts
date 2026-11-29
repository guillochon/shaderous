import { describe, expect, it } from 'vitest';
import { galaxyAccel, galaxyDphi, galaxyKappa2, galaxyPhi, galaxyVc2, packGalaxy, spiralAmplitude, spiralPhi, type GalaxySpec } from '../../src/gravity/galaxy';

// The reference galaxy of plans/hybrid-particles.md G3, in its code units (kpc, 10 km/s, G = 1).
const MW: GalaxySpec = { halo: { v0: 22, rc: 6, q: 0.9 }, disk: { gm: 1720, a: 3, b: 0.3 }, bulge: { gm: 430, a: 0.5 } };
const points = [
  [8, 0, 0], [3, -4, 0.2], [0.3, 0.1, -0.05], [12, 5, 1.5], [-1, 2, 0.01],
];

describe('the galaxy potential', () => {
  it('pulls as minus the gradient of its potential', () => {
    for (const p of points) {
      const a = galaxyAccel(MW, p[0], p[1], p[2]);
      for (let k = 0; k < 3; k++) {
        const h = 1e-5;
        const e = [0, 0, 0];
        e[k] = h;
        const g = -(galaxyPhi(MW, p[0] + e[0], p[1] + e[1], p[2] + e[2]) - galaxyPhi(MW, p[0] - e[0], p[1] - e[1], p[2] - e[2])) / (2 * h);
        expect(a[k]).toBeCloseTo(g, 6);
      }
    }
  });

  it('forms the difference between nearby points without cancellation', () => {
    for (const p of points) {
      for (const d of [[0.03, 0, 0], [0, -0.03, 0.01], [1e-3, 2e-3, -1e-3], [0.5, 0.2, 0.1]]) {
        const plain = galaxyPhi(MW, p[0] + d[0], p[1] + d[1], p[2] + d[2]) - galaxyPhi(MW, p[0], p[1], p[2]);
        expect(Math.abs(galaxyDphi(MW, p, d) - plain)).toBeLessThan(1e-10 * Math.abs(galaxyPhi(MW, p[0], p[1], p[2])));
      }
    }
  });

  it('has a Milky Way rotation curve, and its epicyclic frequency', () => {
    // About 220 to 240 km/s at the Sun's radius, rising from the center.
    const v8 = Math.sqrt(galaxyVc2(MW, 8));
    expect(v8).toBeGreaterThan(21);
    expect(v8).toBeLessThan(25);
    expect(Math.sqrt(galaxyVc2(MW, 0.2))).toBeLessThan(v8);
    // A flat curve alone (the halo far out): kappa = sqrt(2) Omega.
    const flat: GalaxySpec = { halo: { v0: 22, rc: 0.01 } };
    const R = 10;
    expect(Math.sqrt(galaxyKappa2(flat, R)) / (22 / R)).toBeCloseTo(Math.SQRT2, 4);
  });

  it('packs P.gal: on, and each part where it is', () => {
    const p = packGalaxy(MW);
    expect(p.length).toBe(16);
    expect(p.slice(0, 4)).toEqual([484, 36, 1 / 0.81, 1]);
    expect(p.slice(4, 7)).toEqual([1720, 3, 0.3]);
    expect(p.slice(8, 10)).toEqual([430, 0.5]);
    expect(packGalaxy(undefined).every((v) => v === 0)).toBe(true);
  });
});

describe('the spiral', () => {
  const S: GalaxySpec = { ...MW, spiral: { strength: 0.05, arms: 2, pitch: 15, r0: 8, rIn: 1, zs: 0.5, ramp: 2.9 } };
  it('pulls 5% of a flat curve at the arms, and has m-fold symmetry', () => {
    const a0 = spiralAmplitude(S);
    // radial pull amplitude A0 m cot(i) T / R at R = 8 against vc(8)^2 / 8
    const k = 1 / Math.tan((15 * Math.PI) / 180);
    expect((a0 * 2 * k * (64 / 65)) / 8 / (galaxyVc2(MW, 8) / 8)).toBeCloseTo(0.05 * (64 / 65), 6);
    for (const [x, y] of [[8, 1], [3, -4], [0.5, 6]]) expect(spiralPhi(S, -x, -y, 0)).toBeCloseTo(spiralPhi(S, x, y, 0), 9);
  });
  it('packs its numbers', () => {
    const p = packGalaxy(S);
    expect([p[7], p[10], p[11], p[13]]).toEqual([0.5, 2.9, 1, 2]);
    expect(p[12]).toBeCloseTo(spiralAmplitude(S), 12);
    expect(p[14]).toBeCloseTo(1 / Math.tan((15 * Math.PI) / 180), 12);
  });
});
