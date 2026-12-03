import { describe, expect, it } from 'vitest';
import { cexpm, cmat, mhdEigenvector, mhdPrimitiveMatrix, mhdWaveSpeeds, profileAt, radLinearEvolve, radLinearOperator, radShockProfile, type MhdWaveKind } from '../../src/reference/linear';

describe('linear MHD waves', () => {
  const bg = { rho: 1, p: 0.6, gamma: 5 / 3, vn: 0, bn: 1, bt1: Math.SQRT2, bt2: 0.5 };
  it('has Gardiner & Stone’s speeds', () => {
    const s = mhdWaveSpeeds(bg);
    expect(s.fast).toBeCloseTo(2, 12);
    expect(s.alfven).toBeCloseTo(1, 12);
    expect(s.slow).toBeCloseTo(0.5, 12);
  });
  it('gives right eigenvectors of the primitive equations', () => {
    for (const kind of ['fast', 'alfven', 'slow', 'entropy'] as MhdWaveKind[]) {
      const b = kind === 'entropy' ? { ...bg, vn: 1 } : bg;
      const { speed, w } = mhdEigenvector(b, kind);
      const A = mhdPrimitiveMatrix(b);
      for (let i = 0; i < 7; i++) expect(A[i].reduce((s, x, j) => s + x * w[j], 0)).toBeCloseTo(speed * w[i], 12);
      expect(Math.max(...w.map(Math.abs))).toBeCloseTo(1, 12);
    }
    // The Alfven wave moves neither the density nor the pressure; the slow and fast waves both.
    const al = mhdEigenvector(bg, 'alfven').w;
    expect(Math.abs(al[0]) + Math.abs(al[4])).toBeLessThan(1e-12);
    expect(mhdEigenvector(bg, 'fast').w[0]).toBeGreaterThan(0.1);
  });
});

describe('the linear radiation-hydro wave', () => {
  const cs = Math.sqrt(5 / 3);
  it('is a sound wave back where it started after a period, uncoupled', () => {
    const bg = { rho: 1, T: 1, gamma: 5 / 3, a: 1e-12, c: 100, kappaP: 0, kappaR: 0 };
    const q0 = [1, cs, 2 / 3, 0, 0].map((re) => ({ re, im: 0 }));
    const q = radLinearEvolve(bg, 2 * Math.PI, q0, 1 / cs);
    for (let i = 0; i < 3; i++) {
      expect(q[i].re).toBeCloseTo(q0[i].re, 9);
      expect(q[i].im).toBeCloseTo(0, 9);
    }
  });
  it('matches a fine Runge-Kutta integration of the same operator, coupled', () => {
    const bg = { rho: 1, T: 1, gamma: 5 / 3, a: 0.3, c: 30, kappaP: 10, kappaR: 30 };
    const k = 2 * Math.PI;
    const L = radLinearOperator(bg, k);
    const q0 = [1, cs, 2 / 3, 0.8, 0].map((re) => ({ re, im: 0 }));
    const t = 0.3;
    const exact = radLinearEvolve(bg, k, q0, t);
    // RK4 in complex arithmetic, small steps (the stiffest rate is c kappa_R rho = 900).
    let re = q0.map((z) => z.re);
    let im = q0.map((z) => z.im);
    const f = (r: number[], m: number[]) => {
      const or = [0, 0, 0, 0, 0];
      const oi = [0, 0, 0, 0, 0];
      for (let i = 0; i < 5; i++)
        for (let j = 0; j < 5; j++) {
          or[i] += L.re[i * 5 + j] * r[j] - L.im[i * 5 + j] * m[j];
          oi[i] += L.re[i * 5 + j] * m[j] + L.im[i * 5 + j] * r[j];
        }
      return [or, oi];
    };
    const steps = 30000;
    const h = t / steps;
    for (let s = 0; s < steps; s++) {
      const [a1, b1] = f(re, im);
      const [a2, b2] = f(re.map((x, i) => x + 0.5 * h * a1[i]), im.map((x, i) => x + 0.5 * h * b1[i]));
      const [a3, b3] = f(re.map((x, i) => x + 0.5 * h * a2[i]), im.map((x, i) => x + 0.5 * h * b2[i]));
      const [a4, b4] = f(re.map((x, i) => x + h * a3[i]), im.map((x, i) => x + h * b3[i]));
      re = re.map((x, i) => x + (h * (a1[i] + 2 * a2[i] + 2 * a3[i] + a4[i])) / 6);
      im = im.map((x, i) => x + (h * (b1[i] + 2 * b2[i] + 2 * b3[i] + b4[i])) / 6);
    }
    for (let i = 0; i < 5; i++) {
      expect(re[i]).toBeCloseTo(exact[i].re, 8);
      expect(im[i]).toBeCloseTo(exact[i].im, 8);
    }
  });
  it('exponentiates a diagonal matrix exactly', () => {
    const D = cmat(2);
    D.re[0] = -3;
    D.im[3] = 2;
    const E = cexpm(D, 0.7);
    expect(E.re[0]).toBeCloseTo(Math.exp(-2.1), 14);
    expect(E.re[3]).toBeCloseTo(Math.cos(1.4), 14);
    expect(E.im[3]).toBeCloseTo(Math.sin(1.4), 14);
  });
});

describe('the steady radiative shock', () => {
  const spec = { rho0: 1, T0: 1, u0: 3 * Math.sqrt(5 / 3), gamma: 5 / 3, a: 0.01, c: 300, kappaP: 0.3, kappaR: 400 };
  const p = radShockProfile(spec);
  const g = spec.gamma / (spec.gamma - 1);
  const fluxes = (i: number) => [
    p.rho[i] * p.u[i],
    p.rho[i] * p.u[i] ** 2 + p.rho[i] * p.T[i] + p.E[i] / 3,
    p.rho[i] * p.u[i] * (0.5 * p.u[i] ** 2 + g * p.T[i]) + (4 / 3) * p.u[i] * p.E[i] + p.F[i],
  ];
  it('keeps the fluxes of mass, momentum and energy along the whole profile', () => {
    const f0 = fluxes(0);
    for (let i = 0; i < p.xi.length; i++) {
      const f = fluxes(i);
      for (let v = 0; v < 3; v++) expect(Math.abs(f[v] / f0[v] - 1)).toBeLessThan(1e-12);
    }
  });
  it('runs from the upstream equilibrium to the downstream one, through a jump and a spike', () => {
    expect(p.T[0]).toBeCloseTo(1, 4);
    expect((p.E[0] / spec.a) ** 0.25).toBeCloseTo(1, 3);
    const end = p.xi.length - 1;
    expect(p.T[end] / p.down.T).toBeCloseTo(1, 4);
    expect((p.E[end] / spec.a) ** 0.25 / p.down.T).toBeCloseTo(1, 4);
    // The downstream state is the Rankine-Hugoniot jump with radiation in equilibrium (F = 0, E = a T^4).
    expect(p.down.E).toBeCloseTo(spec.a * p.down.T ** 4, 10);
    // The gas jumps at xi = 0 and peaks above its final temperature behind it (the Zel'dovich spike).
    expect(profileAt(p, p.rho, -1e-6)).toBeLessThan(1.1);
    expect(profileAt(p, p.rho, 1e-6)).toBeGreaterThan(2);
    expect(p.spike.T).toBeGreaterThan(1.05 * p.down.T);
    // The jump is the gas's own (Lowrie & Edwards 2008): E and the radiation's energy flux
    // (4/3) u E + F the same on both sides, so the gas's mass, momentum and enthalpy fluxes are too.
    const j = p.xi.findIndex((x) => x >= 0);
    expect(p.E[j]).toBe(p.E[j - 1]);
    const rad = (i: number) => (4 / 3) * p.u[i] * p.E[i] + p.F[i];
    expect(Math.abs(rad(j) / rad(j - 1) - 1)).toBeLessThan(1e-4);
    const gasFlux = (i: number) => [p.rho[i] * p.u[i], p.rho[i] * p.u[i] ** 2 + p.rho[i] * p.T[i], p.rho[i] * p.u[i] * (0.5 * p.u[i] ** 2 + g * p.T[i])];
    for (let v = 0; v < 3; v++) expect(Math.abs(gasFlux(j)[v] / gasFlux(j - 1)[v] - 1)).toBeLessThan(1e-6);
    expect(p.spike.T).toBe(p.T[j]);
    // The radiation temperature rises monotonically through it, and f stays small (diffusion).
    for (let i = 1; i < p.xi.length; i++) expect(p.E[i]).toBeGreaterThanOrEqual(p.E[i - 1] * (1 - 1e-12));
    for (let i = 0; i < p.xi.length; i++) expect(Math.abs(p.F[i]) / (spec.c * p.E[i])).toBeLessThan(0.05);
  });
});
