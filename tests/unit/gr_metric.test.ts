// The Kerr metric in Cartesian Kerr-Schild coordinates, float64 reference (plans/general-relativity.md).
import { describe, expect, it } from 'vitest';
import {
  FLAT, blFunctions, blToCartesian, dg4, dotLow, dotUp, fourVelocity, g4, g4inv, horizon, isco, keplerOmega, ksPoint, ksRadius, ksSpheroidal,
  lapse, lower, metricAt, normalVelocity, oneMinusLapse, raise, shift,
  type BlackHole, type V3, type V4,
} from '../../src/reference/gr_metric';

const holes: BlackHole[] = [
  { mass: 1, spin: 0 },
  { mass: 1, spin: 0.5 },
  { mass: 1, spin: 0.9375 },
  { mass: 2.5, spin: -1.7 },
];
// Points inside and outside the horizon, on and off the axis and the equator.
const points: V3[] = [
  [3, 0, 0], [0, 0, 4], [1.2, -0.7, 0.4], [10, 20, -5], [0.3, 0.2, 1.1], [-6, 2, 0.001], [300, -100, 250], [0.9, 0.1, 0.05],
];

const det4 = (g: number[][]): number => {
  // Laplace expansion along the first row.
  const minor = (m: number[][], r: number, c: number) => m.filter((_, i) => i !== r).map((row) => row.filter((_, j) => j !== c));
  const det = (m: number[][]): number => (m.length === 1 ? m[0][0] : m[0].reduce((s, v, j) => s + (j % 2 ? -1 : 1) * v * det(minor(m, 0, j)), 0));
  return det(g);
};

describe('Kerr-Schild metric', () => {
  it('has the inverse, the unit determinant and the null vector of its closed forms', () => {
    for (const bh of holes)
      for (const x of points) {
        const m = metricAt(bh, x);
        const g = g4(m);
        const gi = g4inv(m);
        for (let i = 0; i < 4; i++)
          for (let j = 0; j < 4; j++) {
            let s = 0;
            for (let k = 0; k < 4; k++) s += gi[i][k] * g[k][j];
            expect(Math.abs(s - (i === j ? 1 : 0))).toBeLessThan(1e-11 * (1 + m.H * m.H));
          }
        expect(det4(g)).toBeCloseTo(-1, 9);
        expect(m.l[0] ** 2 + m.l[1] ** 2 + m.l[2] ** 2).toBeCloseTo(1, 12);
      }
  });

  it('gives r as the root of its quartic on both sides of R = a', () => {
    for (const bh of holes)
      for (const x of points) {
        const r = ksRadius(bh, x);
        const a2 = bh.spin ** 2;
        const R2 = x[0] ** 2 + x[1] ** 2 + x[2] ** 2;
        expect(Math.abs(r ** 4 - (R2 - a2) * r * r - a2 * x[2] ** 2)).toBeLessThan(1e-10 * (1 + R2 * R2));
        // x^2 + y^2 over r^2 + a^2 plus z^2 over r^2 is 1 (the spheroid through the point).
        expect((x[0] ** 2 + x[1] ** 2) / (r * r + a2) + x[2] ** 2 / (r * r)).toBeCloseTo(1, 10);
      }
  });

  it('has the gradients of H and l of finite differences', () => {
    for (const bh of holes)
      for (const x of points) {
        const m = metricAt(bh, x);
        const h = 1e-5 * Math.hypot(...x);
        for (let i = 0; i < 3; i++) {
          const xp = [...x] as V3;
          const xm = [...x] as V3;
          xp[i] += h;
          xm[i] -= h;
          const mp = metricAt(bh, xp);
          const mm = metricAt(bh, xm);
          const scale = Math.abs(m.H) / Math.hypot(...x);
          expect(Math.abs((mp.H - mm.H) / (2 * h) - m.dH[i])).toBeLessThan(1e-6 * scale + 1e-12);
          for (let j = 0; j < 3; j++) expect(Math.abs((mp.l[j] - mm.l[j]) / (2 * h) - m.dl[i][j])).toBeLessThan(2e-6 / Math.min(m.r, Math.hypot(...x)));
        }
        // l is a unit vector: l_j d_i l_j = 0.
        for (let i = 0; i < 3; i++) expect(Math.abs(m.l[0] * m.dl[i][0] + m.l[1] * m.dl[i][1] + m.l[2] * m.dl[i][2])).toBeLessThan(1e-12 / m.r);
      }
  });

  it('has lapse, shift and the spatial metric of the 3+1 split', () => {
    for (const bh of holes)
      for (const x of points) {
        const m = metricAt(bh, x);
        const g = g4(m);
        const gi = g4inv(m);
        const al = lapse(m);
        const be = shift(m);
        expect(-1 / gi[0][0]).toBeCloseTo(al * al, 12);
        expect(1 - al).toBeCloseTo(oneMinusLapse(m), 13);
        for (let i = 0; i < 3; i++) expect(gi[0][i + 1] * al * al).toBeCloseTo(be[i], 12);
        const a: V3 = [0.3, -1.1, 0.7];
        const b: V3 = [-0.2, 0.4, 1.3];
        const lo = lower(m, a);
        for (let i = 0; i < 3; i++) expect(lo[i]).toBeCloseTo(g[i + 1][1] * a[0] + g[i + 1][2] * a[1] + g[i + 1][3] * a[2], 11);
        const back = raise(m, lo);
        for (let i = 0; i < 3; i++) expect(back[i]).toBeCloseTo(a[i], 11);
        expect(dotLow(m, a, b)).toBeCloseTo(lo[0] * b[0] + lo[1] * b[1] + lo[2] * b[2], 11);
        expect(dotUp(m, lower(m, a), lower(m, b))).toBeCloseTo(dotLow(m, a, b), 10);
        // g_ti = beta_i = 2 H l_i
        for (let i = 0; i < 3; i++) expect(g[0][i + 1]).toBeCloseTo(lower(m, be)[i], 12);
      }
  });

  it('is flat with no mass, and far from the hole', () => {
    const m = metricAt({ mass: 0, spin: 0.3 }, [1, 2, 3]);
    expect(m.H).toBe(0);
    expect(lapse(FLAT)).toBe(1);
    expect(shift(FLAT)).toEqual([0, 0, 0]);
    const far = metricAt({ mass: 1, spin: 0.9 }, [3e4, 1e4, -2e4]);
    expect(far.H).toBeCloseTo(1 / Math.hypot(3e4, 1e4, 2e4), 9);
  });

  it('turns a normal-frame velocity into a unit timelike four-velocity and back', () => {
    for (const bh of holes)
      for (const x of points) {
        const m = metricAt(bh, x);
        const g = g4(m);
        for (const ut of [[0, 0, 0], [0.3, -0.2, 0.1], [4, 7, -3], [-30, 10, 20]] as V3[]) {
          const u = fourVelocity(m, ut);
          let n = 0;
          for (let i = 0; i < 4; i++) for (let j = 0; j < 4; j++) n += g[i][j] * u[i] * u[j];
          expect(n / (u[0] * u[0])).toBeCloseTo(-1 / (u[0] * u[0]), 10);
          const back = normalVelocity(m, u);
          for (let i = 0; i < 3; i++) expect(back[i]).toBeCloseTo(ut[i], 9);
        }
      }
  });

  it('drags frames the way the spin turns, and has the known horizons and orbits', () => {
    // g_{t phi} = -2 H a sin^2(theta) at (x, y) -> phi direction (-y, x)
    const bh = { mass: 1, spin: 0.9 };
    const x: V3 = [4, 1, 2];
    const g = g4(metricAt(bh, x));
    const gtphi = g[0][1] * -x[1] + g[0][2] * x[0];
    expect(gtphi).toBeLessThan(0);
    const [r, th] = ksSpheroidal(bh, x);
    expect(gtphi).toBeCloseTo(blFunctions(bh, r, th).gtphi, 11);
    expect(horizon({ mass: 1, spin: 0 })).toBe(2);
    expect(isco({ mass: 1, spin: 0 })).toBeCloseTo(6, 12);
    expect(isco({ mass: 1, spin: 0.9375 })).toBeCloseTo(2.0442, 3);
    expect(isco({ mass: 1, spin: 1 - 1e-13 }, false)).toBeCloseTo(9, 5);
    expect(isco({ mass: 3, spin: 0 })).toBeCloseTo(18, 11);
    expect(keplerOmega({ mass: 1, spin: 0 }, 8)).toBeCloseTo(8 ** -1.5, 14);
  });

  it('maps spheroidal coordinates to Cartesian ones and back', () => {
    for (const bh of holes)
      for (const [r, th, ph] of [[3, 1, 0.4], [1.5, 2.5, -2], [40, 0.2, 3]]) {
        const x = ksPoint(bh, r, th, ph);
        const back = ksSpheroidal(bh, x);
        expect(back[0]).toBeCloseTo(r, 10);
        expect(back[1]).toBeCloseTo(th, 10);
        expect(Math.cos(back[2] - ph)).toBeCloseTo(1, 10);
      }
  });

  it('carries a Boyer-Lindquist four-velocity to a unit one in Cartesian Kerr-Schild', () => {
    for (const bh of holes)
      // (Outside the ergosphere, where a four-velocity may have no u^phi.)
      for (const [r, th, ph] of [[3 * bh.mass, 1, 0.4], [2.2 * bh.mass, 1.9, -2], [40, 0.2, 3], [7, Math.PI / 2, 1]]) {
        const f = blFunctions(bh, r, th);
        for (const [ur, uth, uph] of [[0, 0, 0], [-0.4, 0, 0], [0.2, 0.05, 0.03], [-1.5, -0.1, 0.02]]) {
          // u^t from the normalization in Boyer-Lindquist coordinates (the future-pointing root).
          const A = f.gtt;
          const B = 2 * f.gtphi * uph;
          const C = f.gphiphi * uph * uph + f.grr * ur * ur + f.gthth * uth * uth + 1;
          const ut = (-B - Math.sqrt(B * B - 4 * A * C)) / (2 * A);
          const u: V4 = blToCartesian(bh, r, th, ph, [ut, ur, uth, uph]);
          const g = g4(metricAt(bh, ksPoint(bh, r, th, ph)));
          let n = 0;
          for (let i = 0; i < 4; i++) for (let j = 0; j < 4; j++) n += g[i][j] * u[i] * u[j];
          expect(n).toBeCloseTo(-1, 7);
          expect(u[0]).toBeGreaterThan(0);
        }
      }
  });

  it('has the metric gradient of finite differences', () => {
    const bh = { mass: 1, spin: 0.7 };
    const x: V3 = [2.2, -1.4, 0.9];
    const d = dg4(metricAt(bh, x));
    const h = 1e-5;
    for (let i = 0; i < 3; i++) {
      const xp = [...x] as V3;
      const xm = [...x] as V3;
      xp[i] += h;
      xm[i] -= h;
      const gp = g4(metricAt(bh, xp));
      const gm = g4(metricAt(bh, xm));
      for (let mu = 0; mu < 4; mu++) for (let nu = 0; nu < 4; nu++) expect(d[i][mu][nu]).toBeCloseTo((gp[mu][nu] - gm[mu][nu]) / (2 * h), 7);
    }
  });
});
