import { describe, expect, it } from 'vitest';
import { closed43, evolveWave, kappa2, type Closed43, type Complex } from '../../src/reference/comoving_waves';
import { cosmoG, hubble, timeOf, type Cosmology } from '../../src/cosmo';
import fixture from './fixtures/comoving_waves.json';

const EDS = (aStart: number): Cosmology => ({ omegaM: 1, omegaL: 0, aStart });
const K = 2 * Math.PI;

interface Case {
  kind: string;
  how: string;
  k?: number;
  gamma?: number;
  Vs?: number;
  Va?: number;
  Vg?: number;
  OmegaA?: number;
  ai: number;
  A_u: number;
  A_rho?: number;
  A_B?: number;
  Gamma?: number;
  a: number[];
  delta: number[][];
  u: number[][];
}

const dist = (x: Complex, y: number[]) => Math.hypot(x.re - y[0], x.im - y[1]);

describe('Berlok (2022) linear waves, fixture from his equations', () => {
  const cases = (fixture as { cases: Case[] }).cases;
  it('has the cases', () => expect(cases.length).toBeGreaterThan(15));
  for (const [i, c] of cases.entries()) {
    const label = c.kind === 'alfven' ? `alfven OmegaA=${c.OmegaA!.toFixed(3)} Gamma=${c.Gamma} (${c.how})` : `gamma=${c.gamma!.toFixed(3)} Vs=${c.Vs} Va=${c.Va} Vg=${c.Vg} (${c.how})`;
    it(`the ODE reproduces ${label}`, () => {
      const alf = c.kind === 'alfven';
      // Alfven: units of Va = OmegaA with k = 1, and his du is minus our v.
      const sys = alf
        ? { cosmo: EDS(c.ai), gamma: 5 / 3, k: 1, vs: 0, va2: c.OmegaA! ** 2, damping: (a: number) => c.Gamma! * Math.pow(a, -1.5) }
        : { cosmo: EDS(c.ai), gamma: c.gamma!, k: c.k!, vs: c.Vs!, va2: c.Va! ** 2, vg2: c.Vg! ** 2 };
      const scale = alf ? -c.OmegaA! : c.Vs!;
      const d0 = alf ? c.A_B! : c.A_rho!;
      const out = evolveWave(sys, c.ai, { re: d0, im: 0 }, { re: c.A_u * scale, im: 0 }, c.a.slice(1));
      let worst = 0;
      let amp = 0;
      for (let j = 1; j < c.a.length; j++) {
        const o = out[j - 1];
        worst = Math.max(worst, dist(o.delta, c.delta[j]) / Math.hypot(...c.delta.map((z) => Math.hypot(z[0], z[1]))) , dist({ re: o.v.re / scale, im: o.v.im / scale }, c.u[j]) / Math.max(1e-30, Math.max(...c.u.map((z) => Math.hypot(z[0], z[1])))));
        amp = Math.max(amp, Math.hypot(c.delta[j][0], c.delta[j][1]));
      }
      void i;
      expect(worst).toBeLessThan(3e-6);
      expect(amp).toBeGreaterThan(0);
    });
  }
});

describe('the gamma = 4/3 closed form', () => {
  const ai = 0.01;
  const run = (os: number, og: number, oa = 0) => {
    const c: Closed43 = { os, og, oa, ai, aRho: 0.3, aU: 0.7 };
    // Vs = os / k, Vg = og / k, Va = oa / k with k = 2 pi (H0 = 1).
    const sys = { cosmo: EDS(ai), gamma: 4 / 3, k: K, vs: os / K, vg2: (og / K) ** 2, va2: (oa / K) ** 2 };
    const stops = Array.from({ length: 40 }, (_, j) => ai * Math.pow(100, (j + 1) / 40));
    const out = evolveWave(sys, ai, { re: c.aRho, im: 0 }, { re: c.aU * sys.vs, im: 0 }, stops);
    let worst = 0;
    for (const o of out) {
      const f = closed43(c, o.a);
      worst = Math.max(worst, dist(o.delta, [f.delta.re, f.delta.im]), dist({ re: o.v.re / sys.vs, im: o.v.im / sys.vs }, [f.u.re, f.u.im]));
    }
    return { worst, kappa2: kappa2(c) };
  };
  it('oscillates (kappa real)', () => {
    const r = run(3, 0);
    expect(r.kappa2).toBeGreaterThan(0);
    expect(r.worst).toBeLessThan(1e-8);
  });
  it('grows (kappa imaginary)', () => {
    const r = run(0.5, Math.sqrt(1.5));
    expect(r.kappa2).toBeLessThan(0);
    expect(r.worst).toBeLessThan(1e-8);
  });
  it('is logarithmic at kappa = 0', () => {
    for (const [os, og] of [[0.25, 0], [1.25, Math.sqrt(1.5)]]) {
      const r = run(os, og);
      expect(Math.abs(r.kappa2)).toBeLessThan(1e-12);
      expect(r.worst).toBeLessThan(1e-8);
    }
  });
  it('holds with a field too', () => {
    expect(run(2, 0.8, 1.5).worst).toBeLessThan(1e-8);
  });
});

describe('limits of the ODE', () => {
  it('grows cold gas with gravity as a (Einstein-de Sitter)', () => {
    const ai = 0.01;
    const G = cosmoG(EDS(ai));
    // The growing mode: delta ~ a, v = -a H delta' ... w' = d(a v)/dt: delta' = H delta, v = i a H delta / k.
    const d0 = 1e-3;
    const H0 = hubble(EDS(ai), ai);
    const out = evolveWave({ cosmo: EDS(ai), gamma: 5 / 3, k: K, vs: 0, vg2: (4 * Math.PI * G) / (K * K) }, ai, { re: d0, im: 0 }, { re: 0, im: (ai * H0 * d0) / K }, [0.1, 1]);
    expect(out[0].delta.re / d0 / (0.1 / ai)).toBeCloseTo(1, 7);
    expect(out[1].delta.re / d0 / (1 / ai)).toBeCloseTo(1, 7);
    expect(Math.abs(out[1].delta.im)).toBeLessThan(1e-9);
  });
  it('follows the WKB phase where the sound crossing is fast', () => {
    const k: Cosmology = { omegaM: 1, omegaL: 0, aStart: 0.1 };
    const c0 = 15;
    const gamma = 5 / 3;
    const [a0, a1] = [0.1, 0.3];
    // A traveling wave: v = c_s delta; the phase is the integral of k c_s / a dt = k c0 a0 / a ... (cs ~ 1/a).
    const out = evolveWave({ cosmo: k, gamma, k: K, vs: c0 * k.aStart }, a0, { re: 1e-3, im: 0 }, { re: 1e-3 * c0, im: 0 }, [a1]);
    let want = 0;
    const n = 20000;
    const f = (a: number) => (K * c0 * a0) / a / (a * a * hubble(k, a));
    for (let i = 0; i < n; i++) {
      const a = a0 + (i * (a1 - a0)) / n;
      want += (((a1 - a0) / n) / 6) * (f(a) + 4 * f(a + (a1 - a0) / (2 * n)) + f(a + (a1 - a0) / n));
    }
    // delta = A sin(kx - phi) <-> Re/Im of exp(i k x) A (...): the phase of the complex amplitude.
    // Starting as a real delta0 with v = c delta (traveling toward +x: delta = A cos(kx - phi) with phi = 0 at start).
    const phase = -Math.atan2(out[0].delta.im, out[0].delta.re);
    const turns = want;
    const wrapped = ((((turns - phase) % (2 * Math.PI)) + 3 * Math.PI) % (2 * Math.PI)) - Math.PI;
    expect(Math.abs(wrapped)).toBeLessThan(0.02 * turns);
    expect(timeOf(k, a1)).toBeGreaterThan(0);
  });
});
