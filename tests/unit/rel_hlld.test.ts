// Relativistic HLLD, float64 reference (src/reference/rel_hlld.ts; plans/general-relativity.md stage 7).
import { describe, expect, it } from 'vitest';
import { FLAT, metricAt, type MetricAt, type V3 } from '../../src/reference/gr_metric';
import { hlleFlux, physFlux, primToCons, waveSpeeds, type GrPrim } from '../../src/reference/grmhd';
import { alfvenWave, balsara1, runSrmhd1d } from '../../src/reference/srmhd_1d';
import { fastSide, HLLD_GPU, hlldFlat, hlldFlux, hlldResidual, stateA, stateC, type U8 } from '../../src/reference/rel_hlld';

const g53 = 5 / 3;
const g43 = 4 / 3;
const dot = (a: V3, b: V3) => a[0] * b[0] + a[1] * b[1] + a[2] * b[2];

/** A reproducible stream of numbers in [0, 1). */
function rng(seed: number) {
  let s = seed >>> 0;
  return () => {
    s = (Math.imul(s, 1664525) + 1013904223) >>> 0;
    return s / 4294967296;
  };
}
const cons = (q: GrPrim, gamma: number): U8 => {
  const c = primToCons(q, FLAT, gamma);
  return { D: c.D, m: c.S, tau: c.E, B: [...q.B] as V3 };
};
const flux = (q: GrPrim, gamma: number): U8 => {
  const f = physFlux(q, FLAT, gamma, 0);
  return { D: f.D, m: f.S, tau: f.E, B: f.B };
};
const lin = (a: number, x: U8, b: number, y: U8): U8 => ({
  D: a * x.D + b * y.D, m: [0, 1, 2].map((i) => a * x.m[i] + b * y.m[i]) as V3, tau: a * x.tau + b * y.tau, B: [0, 1, 2].map((i) => a * x.B[i] + b * y.B[i]) as V3,
});
const size = (u: U8) => Math.abs(u.D) + Math.abs(u.m[0]) + Math.abs(u.m[1]) + Math.abs(u.m[2]) + Math.abs(u.tau) + Math.abs(u.B[1]) + Math.abs(u.B[2]);
const diff = (a: U8, b: U8) => size(lin(1, a, -1, b));

/** A pair of states with the same normal field, `jump` setting how far apart they are. */
function pair(r: () => number, jump: number, speed: number, field: number): [GrPrim, GrPrim] {
  const Bx = field * (2 * r() - 1);
  const side = (): GrPrim => ({
    rho: Math.exp(jump * (2 * r() - 1)),
    u: [speed * (2 * r() - 1), speed * (2 * r() - 1), speed * (2 * r() - 1)],
    p: Math.exp(jump * (2 * r() - 1)),
    B: [Bx, field * (2 * r() - 1), field * (2 * r() - 1)],
  });
  return [side(), side()];
}

describe('relativistic HLLD: the states of the fan', () => {
  it('the a state obeys the jump across the fast wave, for any pressure', () => {
    const r = rng(7);
    for (let n = 0; n < 400; n++) {
      const [q] = pair(r, 1, 2, 2);
      const [lm, lp] = waveSpeeds(q, FLAT, g53, 0);
      for (const side of [-1, 1] as const) {
        const l = side < 0 ? lm - 0.05 * r() : lp + 0.05 * r();
        const R = lin(l, cons(q, g53), -1, flux(q, g53));
        const sd = fastSide(q, g53, l);
        // (What the wave carries, formed from the gas's speed through it, is l U - F.)
        expect(diff(sd.R, R) / size(R)).toBeLessThan(1e-11);
        expect(Math.abs(sd.A0 - (R.m[0] - l * (R.tau + R.D))) / size(R)).toBeLessThan(1e-11);
        const p = (q.p + 0.5 * dot(q.B, q.B)) * (0.5 + r());
        const a = stateA(p, sd, q.B[0], side);
        const Bx = q.B[0];
        const dv = l - a.v[0];
        const v2 = dot(a.v, a.v);
        const back: U8 = {
          D: a.D * dv,
          m: [0, 1, 2].map((k) => dv * a.m[k] + Bx * (a.B[k] * (1 - v2) + a.vB * a.v[k]) - (k === 0 ? p : 0)) as V3,
          tau: dv * a.tau - p * a.v[0] + a.vB * Bx,
          B: [l * Bx, dv * a.B[1] + Bx * a.v[1], dv * a.B[2] + Bx * a.v[2]],
        };
        expect(diff(back, R) / size(R)).toBeLessThan(1e-8);
      }
    }
  });

  it('at the root the two sides agree on the gas between the Alfven waves, and the fan holds what crossed the faces', () => {
    const r = rng(11);
    let solved = 0;
    for (let n = 0; n < 600; n++) {
      const [a, b] = pair(r, 0.4, 0.5, 1.5);
      if (Math.abs(a.B[0]) < 0.05) continue;
      const out = hlldFlat(a, b, g53);
      if (out.fallback) continue;
      const [lm] = waveSpeeds(a, FLAT, g53, 0);
      const [rm] = waveSpeeds(b, FLAT, g53, 0);
      const lL = Math.min(lm, rm);
      const lR = Math.max(waveSpeeds(a, FLAT, g53, 0)[1], waveSpeeds(b, FLAT, g53, 0)[1]);
      if (!(lL < 0 && lR > 0)) continue;
      const UL = cons(a, g53);
      const UR = cons(b, g53);
      const FL = flux(a, g53);
      const FR = flux(b, g53);
      const res = hlldResidual(out.p, fastSide(a, g53, lL), fastSide(b, g53, lR), a.B[0]);
      const Bc: V3 = [a.B[0], res.Bh[1] / res.dK, res.Bh[2] / res.dK];
      const cL = stateC(out.p, res.aL, Bc);
      const cR = stateC(out.p, res.aR, Bc);
      const span = lR - lL;
      for (let k = 0; k < 3; k++) expect(Math.abs(cL.v[k] - cR.v[k])).toBeLessThan(1e-7 * span);
      // The field's jump across each Alfven wave.
      for (const [A, c] of [[res.aL, cL], [res.aR, cR]] as const)
        for (const k of [1, 2]) expect(Math.abs(Bc[k] * (A.K[0] - c.v[0]) + Bc[0] * c.v[k] - (A.B[k] * (A.K[0] - A.v[0]) + Bc[0] * A.v[k]))).toBeLessThan(1e-8 * (1 + Math.abs(Bc[k])));
      // The fan's content: the sum of its states times their widths is l_R U_R - l_L U_L - (F_R - F_L).
      const lc = 0.5 * (cL.v[0] + cR.v[0]);
      const U = (s: { D: number; m: V3; tau: number }, B: V3): U8 => ({ D: s.D, m: s.m, tau: s.tau, B });
      let sum = lin(res.aL.K[0] - lL, U(res.aL, res.aL.B), lc - res.aL.K[0], U(cL, Bc));
      sum = lin(1, sum, res.aR.K[0] - lc, U(cR, Bc));
      sum = lin(1, sum, lR - res.aR.K[0], U(res.aR, res.aR.B));
      const whole = lin(1, lin(lR, UR, -lL, UL), -1, lin(1, FR, -1, FL));
      expect(diff(sum, whole) / size(whole)).toBeLessThan(1e-7);
      solved++;
    }
    expect(solved).toBeGreaterThan(300);
  });
});

describe('relativistic HLLD: the flux', () => {
  it('between equal states is the physical flux', () => {
    const r = rng(3);
    for (let n = 0; n < 300; n++) {
      const [q] = pair(r, 2, 3, 3);
      const out = hlldFlat(q, q, g43);
      const F = flux(q, g43);
      expect(diff(out.F, F) / (size(F) + q.rho + q.p)).toBeLessThan(1e-9);
    }
  });

  it('blended wholly to HLLE is HLLE', () => {
    const r = rng(5);
    for (let n = 0; n < 100; n++) {
      const [a, b] = pair(r, 1, 1, 1);
      const out = hlldFlat(a, b, g43, 0, 1);
      const x = hlleFlux(a, b, FLAT, g43, 0);
      expect(diff(out.F, { D: x.D, m: x.S, tau: x.E, B: x.B }) / (Math.abs(x.D) + Math.abs(x.E) + 1)).toBeLessThan(1e-11);
    }
  });

  it('holds a contact: no mass through one at rest, the upwind flux through one that moves', () => {
    const B: V3 = [0.8, 0.3, -0.5];
    const rest = hlldFlat({ rho: 1, u: [0, 0, 0], p: 0.7, B }, { rho: 0.01, u: [0, 0, 0], p: 0.7, B }, g53);
    expect(rest.fallback).toBe(false);
    expect(Math.abs(rest.F.D)).toBeLessThan(1e-12);
    expect(Math.abs(hlleFlux({ rho: 1, u: [0, 0, 0], p: 0.7, B }, { rho: 0.01, u: [0, 0, 0], p: 0.7, B }, FLAT, g53, 0).D)).toBeGreaterThan(1e-2);
    const u: V3 = [0.4, 0.3, -0.2];
    const l: GrPrim = { rho: 1, u, p: 0.7, B };
    const mov = hlldFlat(l, { rho: 0.01, u, p: 0.7, B }, g53);
    expect(mov.fallback).toBe(false);
    expect(diff(mov.F, flux(l, g53)) / size(flux(l, g53))).toBeLessThan(1e-9);
  });

  it('holds a rotation of the field: the flux is that of the side the Alfven wave comes from', () => {
    // Two phases of one large circularly polarized Alfven wave are joined by a rotation that moves at its speed.
    for (const eta of [0.3, 1, 3]) {
      const w = alfvenWave({ rho: 1, p: 0.5, B0: 1, eta, gamma: g53 });
      for (const [x1, x2] of [[0, 0.1], [0.2, 0.45], [0.9, 0.3]]) {
        const l = w.at(x1, 0);
        const r = w.at(x2, 0);
        const out = hlldFlat(l, r, g53);
        expect(out.fallback).toBe(false);
        const F = flux(l, g53);
        expect(diff(out.F, F) / size(F)).toBeLessThan(1e-8);
        const x = hlleFlux(l, r, FLAT, g53, 0);
        expect(diff({ D: x.D, m: x.S, tau: x.E, B: x.B }, F) / size(F)).toBeGreaterThan(1e-3);
      }
    }
  });

  it('holds a sheared, magnetized layer at rest across a face with no normal field', () => {
    // Equal total pressure p + b^2 / 2 on the two sides, sliding along y.
    const l: GrPrim = { rho: 1, u: [0, 0.5, 0], p: 1, B: [0, 0, 1] };
    const W = Math.sqrt(1.25);
    // b^2 = B^2 / W^2 + (v.B)^2, with B along z and v along y: B^2 / W^2.
    const r: GrPrim = { rho: 0.2, u: [0, -0.3, 0.1], p: 1 + 0.5 / (W * W) - 0.5 * 0, B: [0, 0, 0] };
    const out = hlldFlat(l, r, g53);
    expect(out.fallback).toBe(false);
    expect(Math.abs(out.F.D)).toBeLessThan(1e-10);
    expect(Math.abs(out.F.m[1]) + Math.abs(out.F.m[2]) + Math.abs(out.F.tau)).toBeLessThan(1e-9);
  });

  it('solves nearly all pairs of states a smooth flow gives a face, most of the violent ones, and gives HLLE on the rest', () => {
    for (const [jump, speed, field, most] of [[0.03, 0.1, 0.3, 0.999], [0.1, 0.3, 1, 0.995], [0.3, 0.5, 1, 0.98], [1, 1.5, 2, 0.75]]) {
      const r = rng(19);
      let solved = 0;
      let iters = 0;
      const N = 2000;
      for (let n = 0; n < N; n++) {
        const [a, b] = pair(r, jump, speed, field);
        const out = hlldFlat(a, b, g53);
        expect(Number.isFinite(size(out.F))).toBe(true);
        if (out.fallback) {
          const x = hlleFlux(a, b, FLAT, g53, 0);
          expect(diff(out.F, { D: x.D, m: x.S, tau: x.E, B: x.B })).toBeLessThan(1e-10 * (1 + Math.abs(x.E)));
        } else solved++;
        iters = Math.max(iters, out.iters);
      }
      expect(solved / N).toBeGreaterThan(most);
      expect(iters).toBeLessThanOrEqual(40);
    }
  });
});

describe('relativistic HLLD on a metric', () => {
  const points: V3[] = [[3, 0, 0], [0.5, 0.3, 4], [1.2, -0.7, 0.4], [10, 20, -5], [-6, 2, 0.001], [300, -100, 250]];
  const metrics: MetricAt[] = [FLAT, ...[{ mass: 1, spin: 0 }, { mass: 1, spin: 0.9375 }].flatMap((bh) => points.map((x) => metricAt(bh, x)))];
  const sizeG = (f: { D: number; S: V3; E: number; B: V3 }) => Math.abs(f.D) + Math.abs(f.S[0]) + Math.abs(f.S[1]) + Math.abs(f.S[2]) + Math.abs(f.E) + Math.abs(f.B[0]) + Math.abs(f.B[1]) + Math.abs(f.B[2]);
  const diffG = (a: { D: number; S: V3; E: number; B: V3 }, b: { D: number; S: V3; E: number; B: V3 }) =>
    Math.abs(a.D - b.D) + Math.abs(a.S[0] - b.S[0]) + Math.abs(a.S[1] - b.S[1]) + Math.abs(a.S[2] - b.S[2]) + Math.abs(a.E - b.E) + Math.abs(a.B[0] - b.B[0]) + Math.abs(a.B[1] - b.B[1]) + Math.abs(a.B[2] - b.B[2]);
  it('between equal states is the physical flux along each axis', () => {
    const r = rng(23);
    for (const m of metrics)
      for (let n = 0; n < 20; n++) {
        const [q] = pair(r, 1, 2, 2);
        for (let j = 0; j < 3; j++) {
          const f = hlldFlux(q, q, m, g43, j);
          const x = physFlux(q, m, g43, j);
          expect(diffG(f, x) / (sizeG(x) + q.rho + q.p)).toBeLessThan(1e-9);
        }
      }
  });
  it('blended wholly to HLLE is the coordinate frame HLLE', () => {
    const r = rng(29);
    for (const m of metrics)
      for (let n = 0; n < 10; n++)
        for (let j = 0; j < 3; j++) {
          const [a, b0] = pair(r, 1, 1, 1);
          const Bb = [...b0.B] as V3;
          Bb[j] = a.B[j];
          const b = { ...b0, B: Bb };
          const f = hlldFlux(a, b, m, g43, j, 1);
          const x = hlleFlux(a, b, m, g43, j);
          expect(diffG(f, x) / (sizeG(x) + 1)).toBeLessThan(1e-9);
        }
  });
});

describe('relativistic HLLD in the one-dimensional scheme', () => {
  it('keeps a contact at rest that HLLE spreads', () => {
    const n = 64;
    const init = (i: number): GrPrim => ({ rho: i < n / 2 ? 1 : 0.125, u: [0, 0, 0], p: 1, B: [0.5, 0.3, -0.2] });
    const width = (riemann: 'hlle' | 'hlld') => {
      const q = runSrmhd1d(n, 1 / n, 1, init, { gamma: g53, riemann }).q;
      return q.filter((c) => c.rho > 0.125 + 1e-6 && c.rho < 1 - 1e-6).length;
    };
    expect(width('hlld')).toBe(0);
    expect(width('hlle')).toBeGreaterThan(6);
  });

  it('carries an Alfven wave with less error than HLLE, at second order', () => {
    const w = alfvenWave({ rho: 1, p: 1, B0: 1, eta: 1, gamma: g43 });
    const err = (n: number, riemann: 'hlle' | 'hlld') => {
      const q = runSrmhd1d(n, 1 / n, 1 / w.vA, (i) => w.at((i + 0.5) / n, 0), { gamma: g43, bc: 'periodic', riemann }).q;
      let e = 0;
      q.forEach((c, i) => {
        const x = w.at((i + 0.5) / n, 0);
        e += Math.abs(c.B[1] - x.B[1]) + Math.abs(c.B[2] - x.B[2]);
      });
      return e / n;
    };
    const d16 = err(16, 'hlld');
    const d32 = err(32, 'hlld');
    expect(d32).toBeLessThan(err(32, 'hlle'));
    expect(d16 / d32).toBeGreaterThan(3.3);
  });

  it("is nearer the converged answer of Balsara's first tube than HLLE", () => {
    const g = 2;
    const n = 100;
    const fine = runSrmhd1d(8 * n, 1 / (8 * n), 0.4, (i) => balsara1((i + 0.5) / (8 * n) - 0.5), { gamma: g }).q;
    const err = (riemann: 'hlle' | 'hlld') => {
      const r = runSrmhd1d(n, 1 / n, 0.4, (i) => balsara1((i + 0.5) / n - 0.5), { gamma: g, riemann });
      expect(r.floored).toBe(0);
      let e = 0;
      for (let i = 0; i < n; i++) {
        let m = 0;
        for (let k = 0; k < 8; k++) m += fine[8 * i + k].rho / 8;
        e += Math.abs(r.q[i].rho - m) / n;
      }
      return e;
    };
    expect(err('hlld')).toBeLessThan(0.9 * err('hlle'));
  });

  it("with the GPU's looser root find gives the same tube and the same wave", () => {
    const tube = (hlld?: typeof HLLD_GPU) => runSrmhd1d(100, 0.01, 0.4, (i) => balsara1((i + 0.5) / 100 - 0.5), { gamma: 2, riemann: 'hlld', hlld }).q;
    const a = tube();
    const b = tube(HLLD_GPU);
    let e = 0;
    for (let i = 0; i < 100; i++) e += Math.abs(a[i].rho - b[i].rho) / 100;
    expect(e).toBeLessThan(1e-4);
    const w = alfvenWave({ rho: 1, p: 1, B0: 1, eta: 1, gamma: g43 });
    const wave = (hlld?: typeof HLLD_GPU) => runSrmhd1d(32, 1 / 32, 1 / w.vA, (i) => w.at((i + 0.5) / 32, 0), { gamma: g43, bc: 'periodic', riemann: 'hlld', hlld }).q;
    const c = wave();
    const d = wave(HLLD_GPU);
    let f = 0;
    for (let i = 0; i < 32; i++) f += (Math.abs(c[i].B[1] - d[i].B[1]) + Math.abs(c[i].B[2] - d[i].B[2])) / 32;
    expect(f).toBeLessThan(1e-4);
  });
});
