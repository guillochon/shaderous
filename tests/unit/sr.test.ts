// Special-relativistic hydrodynamics, float64 reference (docs/numerics.md section 29).
import { describe, expect, it } from 'vitest';
import { exactRiemannSr, type SrState1D } from '../../src/reference/riemann_exact_sr';
import { exactRiemann } from '../../src/reference/riemann_exact';
import {
  closedForm, entropyOf, guessZ, hllcFlux, hlleFlux, lorentz, physFlux, primToCons, recover, recoverEntropy, waveSpeeds, waveSpeedsTextbook,
  type SrPrim, type V3,
} from '../../src/reference/sr';
import { RefSr } from '../../src/reference/sr_hydro';

const g53 = 5 / 3;
const st = (rho: number, p: number, vx = 0, vt = 0): SrState1D => ({ rho, vx, vt, p });

// Directions spread over the sphere.
const dirs: V3[] = Array.from({ length: 8 }, (_, t) => {
  const th = Math.acos(2 * ((t * 0.618034) % 1) - 1);
  const ph = t * 2.4;
  return [Math.sin(th) * Math.cos(ph), Math.sin(th) * Math.sin(ph), Math.cos(th)];
});
const withW = (W: number, d: V3): V3 => {
  const u = Math.sqrt(W * W - 1);
  return [u * d[0], u * d[1], u * d[2]];
};

describe('exact relativistic Riemann solver', () => {
  it('reproduces the first blast wave (Martí & Müller 2003)', () => {
    const s = exactRiemannSr(st(10, 40 / 3), st(1, 1e-6), g53);
    expect(s.pStar).toBeCloseTo(1.448, 3);
    expect(s.vStar).toBeCloseTo(0.714, 3);
    expect(s.rhoStarL).toBeCloseTo(2.639, 3);
    expect(s.rhoStarR).toBeCloseTo(5.07, 2);
    expect(s.speeds.rHead).toBeCloseTo(0.828, 3);
  });

  it('reproduces the second blast wave: shell density 10.42, shell 1% of the box at t = 0.4', () => {
    const s = exactRiemannSr(st(1, 1000), st(1, 0.01), g53);
    expect(s.pStar).toBeCloseTo(18.6, 1);
    expect(s.vStar).toBeCloseTo(0.9604, 4);
    expect(s.rhoStarR).toBeCloseTo(10.42, 2);
    expect(s.speeds.rHead).toBeCloseTo(0.9868, 4);
    expect(0.4 * (s.speeds.rHead - s.vStar)).toBeCloseTo(0.0106, 4);
  });

  it('agrees with the Newtonian solver where every speed is below 0.01', () => {
    const k = 1e-4; // pressures scaled: sound speeds near 0.01
    const s = exactRiemannSr(st(1, k), st(0.125, 0.1 * k), 1.4);
    const n = exactRiemann({ rho: 1, u: 0, p: k }, { rho: 0.125, u: 0, p: 0.1 * k }, 1.4);
    for (const xi of [-0.012, -0.008, -0.004, 0, 0.004, 0.008, 0.0095, 0.012, 0.02]) {
      const a = s(xi);
      const b = n(xi);
      expect(Math.abs(a.rho - b.rho)).toBeLessThan(2e-3 * b.rho);
      expect(Math.abs(a.p - b.p)).toBeLessThan(2e-3 * b.p);
    }
  });

  it('meets the jump conditions across its shocks, with tangential velocity', () => {
    // Vs [U] = [F] for D, both momenta and tau, across the right-going shock.
    for (const vt of [0, 0.5, 0.9, 0.99]) {
      const R = st(1, 0.01, 0, vt);
      const s = exactRiemannSr(st(1, 1000), R, g53);
      const Vs = s.speeds.rHead;
      const b = s(0.5 * (s.vStar + Vs));
      const toPrim = (x: SrState1D): SrPrim => {
        const W = 1 / Math.sqrt(1 - x.vx * x.vx - x.vt * x.vt);
        return { rho: x.rho, u: [W * x.vx, W * x.vt, 0], p: x.p };
      };
      const ua = primToCons(toPrim(R), g53);
      const ub = primToCons(toPrim(b), g53);
      const fa = physFlux(toPrim(R), g53, 0);
      const fb = physFlux(toPrim(b), g53, 0);
      const check = (x: number, y: number, ux: number, uy: number) => expect(Math.abs(Vs * (ux - uy) - (x - y))).toBeLessThan(1e-9 * (Math.abs(x) + Math.abs(y) + 1));
      check(fb.D, fa.D, ub.D, ua.D);
      check(fb.S[0], fa.S[0], ub.S[0], ua.S[0]);
      check(fb.S[1], fa.S[1], ub.S[1], ua.S[1]);
      check(fb.tau, fa.tau, ub.tau, ua.tau);
    }
  });

  it('keeps entropy and h W v_t along its rarefactions', () => {
    for (const vt of [0, 0.9]) {
      const L = st(1, 1000, 0, vt);
      const s = exactRiemannSr(L, st(1, 0.01), g53);
      const hL = 1 + (g53 / (g53 - 1)) * (L.p / L.rho);
      const A = hL * vt / Math.sqrt(1 - vt * vt);
      for (const f of [0.2, 0.5, 0.8]) {
        const x = s(s.speeds.lHead + f * (s.speeds.lTail - s.speeds.lHead));
        // (to the fan table's linear interpolation)
        expect(Math.abs((x.p / x.rho ** g53) / (L.p / L.rho ** g53) - 1)).toBeLessThan(1e-6);
        const h = 1 + (g53 / (g53 - 1)) * (x.p / x.rho);
        expect(Math.abs(h * x.vt / Math.sqrt(1 - x.vx * x.vx - x.vt * x.vt) - A)).toBeLessThan(1e-6 * (1 + A));
      }
    }
  });

  it('slows the blast as the tangential speed ahead of it rises (Pons et al. 2000)', () => {
    const v = [0, 0.9, 0.99].map((vt) => exactRiemannSr(st(1, 1000), st(1, 0.01, 0, vt), g53).vStar);
    expect(v[0]).toBeGreaterThan(v[1]);
    expect(v[1]).toBeGreaterThan(v[2]);
  });
});

describe('state, closed form and recovery', () => {
  it('round-trips through the closed form to rounding', () => {
    for (const gamma of [4 / 3, g53, 2]) for (const rho of [1e-3, 1, 1e3]) for (let le = -8; le <= 3; le++) for (const W of [1, 1.001, 2, 10, 100]) for (const d of dirs) {
      const p = (gamma - 1) * rho * 10 ** le;
      const q = { rho, u: withW(W, d), p };
      const c = primToCons(q, gamma);
      const b = closedForm(c, c.e, gamma);
      expect(Math.abs(b.rho / rho - 1)).toBeLessThan(1e-12 * W * W);
      expect(Math.abs(lorentz(b.u) / W - 1)).toBeLessThan(1e-12 * W * W);
    }
  });

  it('forms tau without the rest mass cancelling', () => {
    const c = primToCons({ rho: 1, u: [1e-4, 0, 0], p: 1e-12 }, g53);
    // tau = D u^2 / (W + 1) + e W^2 + p u^2
    expect(c.tau / (0.5e-8 + 1.5e-12) - 1).toBeLessThan(1e-6);
  });

  it('recovers the primitives from the state alone, to its conditioning', () => {
    for (const gamma of [4 / 3, g53, 2]) for (const rho of [1e-3, 1, 1e3]) for (let le = -8; le <= 3; le++) for (const W of [1, 1.001, 1.5, 3, 10, 30, 49]) for (const d of dirs) {
      const eps = 10 ** le;
      const p = (gamma - 1) * rho * eps;
      const c = primToCons({ rho, u: withW(W, d), p }, gamma);
      const r = recover(c, gamma, { pFloor: 1e-30, rhoFloor: 1e-30, guess: guessZ(c, c.e * 1.3, gamma) });
      expect(r.floored).toBe(false);
      expect(Math.abs(lorentz(r.u) / W - 1)).toBeLessThan(3e-9);
      expect(Math.abs(r.rho / rho - 1)).toBeLessThan(3e-9);
      // eps is the small difference of W q and z r: an error of ~ W^2 (1 + gamma eps) rounding.
      expect(Math.abs(r.p / p - 1)).toBeLessThan(5e-9 + (W * W * (1 + gamma * eps) / eps) * 1e-14);
    }
  });

  it('without a guess, converges in 16 steps', () => {
    for (const W of [1.5, 10, 49]) for (let le = -8; le <= 3; le++) {
      const c = primToCons({ rho: 1, u: withW(W, dirs[3]), p: (g53 - 1) * 10 ** le }, g53);
      const r = recover(c, g53, { iters: 16, pFloor: 1e-30 });
      expect(Math.abs(lorentz(r.u) / W - 1)).toBeLessThan(3e-9);
    }
  });

  it('in single precision, keeps eps to 1% down to the limits of the plan (section 3)', () => {
    const f = Math.fround;
    // (W, least eps kept to 1% at gamma = 5/3), as measured; the plan's table.
    const table: [number, number][] = [[1.00005, 1e-8], [1.02, 1e-6], [2, 1e-4], [10, 3e-3], [50, 1e-1]];
    for (const [W, eps] of table) for (const rho of [1e-3, 1, 1e3]) for (const d of dirs) {
      const p = (g53 - 1) * rho * eps;
      const c = primToCons({ rho, u: withW(W, d), p }, g53);
      const c32 = { D: f(c.D), S: c.S.map(f) as V3, tau: f(c.tau) };
      const r = recover(c32, g53, { f32: true, wMax: 60, pFloor: 1e-30, rhoFloor: 1e-30, guess: guessZ(c32, f(c.e * 1.3), g53) });
      expect(Math.abs(r.p / p - 1)).toBeLessThan(0.01);
      expect(Math.abs(lorentz(r.u) / W - 1)).toBeLessThan(0.01);
    }
  });

  it('holds a state faster than the limit at the limit, keeping tau', () => {
    const c = primToCons({ rho: 1, u: withW(200, dirs[1]), p: 1 }, g53);
    const r = recover(c, g53);
    expect(r.floored).toBe(true);
    expect(lorentz(r.u)).toBeCloseTo(50, 8);
    const back = primToCons(r, g53);
    expect(back.tau).toBeCloseTo(c.tau, 6 - Math.log10(c.tau));
    // With the internal energy it had before: the lesser of that and tau's, so never more energy.
    for (const e0 of [c.e, 1e3 * c.e, 0]) {
      const kept = recover(c, g53, { e0 });
      expect(lorentz(kept.u)).toBeCloseTo(50, 8);
      expect(kept.e).toBeLessThanOrEqual(Math.max(e0, 0) + 1e-12);
      expect(primToCons(kept, g53).tau).toBeLessThanOrEqual(c.tau * (1 + 1e-12));
    }
    // hot fast gas has k = |S| / (tau + D) near 1 at moderate speed: no limit there
    const hot = primToCons({ rho: 1, u: withW(10, dirs[1]), p: 1000 }, 2);
    expect(recover(hot, 2, { guess: guessZ(hot, hot.e, 2) }).floored).toBe(false);
  });

  it('floors density and energy, and counts it', () => {
    expect(recover({ D: -1, S: [0, 0, 0], tau: 1 }, g53).floored).toBe(true);
    const r = recover({ D: 1, S: [0, 0, 0], tau: -1 }, g53, { pFloor: 1e-10 });
    expect(r.floored).toBe(true);
    expect(r.p).toBeCloseTo(1e-10, 15);
  });
});

describe('wave speeds and HLLE', () => {
  it('the form in u is the textbook form in v, and never reaches light', () => {
    for (const W of [1, 1.1, 3, 30, 300]) for (const d of dirs) for (const p of [1e-6, 1, 1e3]) {
      const q = { rho: 1, u: withW(W, d), p };
      for (const n of [0, 1, 2]) {
        const a = waveSpeeds(q, n, g53);
        const b = waveSpeedsTextbook(q, n, g53);
        if (W <= 30) {
          expect(a[0]).toBeCloseTo(b[0], 10);
          expect(a[1]).toBeCloseTo(b[1], 10);
        }
        expect(Math.abs(a[0])).toBeLessThan(1);
        expect(Math.abs(a[1])).toBeLessThan(1);
        expect(a[0]).toBeLessThanOrEqual(a[1]);
      }
    }
  });

  it('HLLE is the physical flux for equal states, and the upwind one for supersonic flow', () => {
    const q = { rho: 2, u: [0.5, -0.3, 0.2] as V3, p: 0.7 };
    const f = physFlux(q, g53, 1);
    const h = hlleFlux(q, q, g53, 1);
    expect(h.D).toBeCloseTo(f.D, 13);
    expect(h.tau).toBeCloseTo(f.tau, 13);
    const fast = { rho: 1, u: [10, 0, 0] as V3, p: 0.01 };
    const slow = { rho: 1, u: [9, 0, 0] as V3, p: 0.01 };
    expect(hlleFlux(fast, slow, g53, 0)).toEqual(physFlux(fast, g53, 0));
  });
});

describe('RefSr, the float64 step', () => {
  const tube = (L: { rho: number; p: number }, R: { rho: number; p: number }, N: number, pred: 'conserved' | 'primitive', f32 = false) => {
    const s = new RefSr({ nx: N, ny: 1, dx: 1 / N, gamma: g53, cfl: 0.4, bc: ['outflow', 'outflow'], predictor: pred, limiter: 'mc', f32 });
    s.init((x) => (x < 0.5 ? { rho: L.rho, u: [0, 0, 0], p: L.p } : { rho: R.rho, u: [0, 0, 0], p: R.p }));
    s.run(0.4);
    const ex = exactRiemannSr({ ...L, vx: 0, vt: 0 }, { ...R, vx: 0, vt: 0 }, g53);
    let l1 = 0;
    for (let i = 0; i < N; i++) l1 += Math.abs(s.prim(i, 0).rho - ex(((i + 0.5) / N - 0.5) / 0.4).rho) / N;
    return { s, l1 };
  };

  it('passes the first blast wave in float64 and with the state in single precision', () => {
    // Measured at 400 cells: 2.7e-2 with either predictor, the same with f32 state.
    for (const f32 of [false, true]) {
      const { s, l1 } = tube({ rho: 10, p: 40 / 3 }, { rho: 1, p: 1e-6 }, 200, 'conserved', f32);
      expect(l1).toBeLessThan(0.06);
      expect(s.floored).toBe(0);
    }
  });

  it('is second order on a smooth flow at v = 0.9', () => {
    const err = [64, 128].map((N) => {
      const v = 0.9;
      const W = 1 / Math.sqrt(1 - v * v);
      const r0 = (x: number) => 1 + 0.5 * Math.sin(2 * Math.PI * x) ** 2;
      const s = new RefSr({ nx: N, ny: 1, dx: 1 / N, gamma: g53, cfl: 0.4, bc: ['periodic', 'periodic'], predictor: 'conserved', limiter: 'mc' });
      s.init((x) => ({ rho: r0(x), u: [W * v, 0, 0], p: 1 }));
      s.run(1 / v);
      let l1 = 0;
      for (let i = 0; i < N; i++) l1 += Math.abs(s.prim(i, 0).rho - r0((i + 0.5) / N)) / N;
      return l1;
    });
    expect(Math.log2(err[0] / err[1])).toBeGreaterThan(1.8);
  });

  it('conserves D, S and tau on a periodic 2D grid, and keeps a blast symmetric', () => {
    const N = 24;
    const s = new RefSr({ nx: N, ny: N, dx: 1 / N, gamma: g53, cfl: 0.4, bc: ['periodic', 'periodic'], predictor: 'conserved', limiter: 'mc' });
    s.init((x, y) => ({ rho: 1, u: [0, 0, 0], p: Math.hypot(x - 0.5, y - 0.5) < 0.15 ? 100 : 0.01 }));
    const a = s.totals();
    for (let n = 0; n < 15; n++) s.step(s.timestep());
    const b = s.totals();
    for (let k = 0; k < 5; k++) expect(Math.abs(b[k] - a[k])).toBeLessThan(1e-12 * (Math.abs(a[0]) + Math.abs(a[4])));
    for (let j = 0; j < N; j++)
      for (let i = 0; i < N; i++) {
        const q = s.prim(i, j);
        const m = s.prim(N - 1 - i, j);
        const t = s.prim(j, i);
        expect(m.rho).toBeCloseTo(q.rho, 9);
        expect(t.rho).toBeCloseTo(q.rho, 9);
        expect(m.u[0]).toBeCloseTo(-q.u[0], 9);
      }
    expect(s.floored).toBe(0);
  });
});

describe('stage 3: cold fast flow', () => {
  const coldBeam = (entropy: boolean) => {
    const N = 64;
    const W = 10;
    const v = Math.sqrt(1 - 1 / (W * W));
    const p0 = (g53 - 1) * 1e-6;
    const r0 = (x: number) => 1 + 0.5 * Math.sin(2 * Math.PI * x) ** 2;
    const s = new RefSr({ nx: N, ny: 1, dx: 1 / N, gamma: g53, cfl: 0.4, bc: ['periodic', 'periodic'], predictor: 'conserved', limiter: 'mc', f32: true, entropy, pFloor: 1e-14 });
    s.init((x) => ({ rho: r0(x), u: [W * v, 0, 0], p: p0 }));
    s.run(1 / v);
    let dev = 0;
    for (let i = 0; i < N; i++) dev = Math.max(dev, Math.abs(s.prim(i, 0).p / p0 - 1));
    return { dev, cells: s.entropyCells };
  };

  it('a cold beam at W = 10 keeps its pressure to 1% with the entropy, and loses it without', () => {
    // eps = 1e-6, where single precision resolves eps to about 1.5e-5 at W = 10.
    const on = coldBeam(true);
    expect(on.dev).toBeLessThan(0.01);
    expect(on.cells).toBeGreaterThan(0);
    expect(coldBeam(false).dev).toBeGreaterThan(1);
  });

  it('the entropy closure recovers a cold state exactly where the energy cannot', () => {
    const q = { rho: 2, u: [9.9, 1, 0] as V3, p: 1e-7 };
    const c = primToCons(q, g53);
    // (Started, as the shaders start it, from the energy's own recovery.)
    const r = recoverEntropy(c, entropyOf(q.rho, q.p, g53), g53, { pFloor: 1e-30, guess: Math.hypot(...recover(c, g53, { pFloor: 1e-30 }).u) });
    expect(Math.abs(r.rho / 2 - 1)).toBeLessThan(1e-9);
    expect(Math.abs(r.p / 1e-7 - 1)).toBeLessThan(1e-8);
    expect(Math.abs(lorentz(r.u) / lorentz(q.u) - 1)).toBeLessThan(1e-9);
  });
});

describe('stage 5: HLLC (Mignone & Bodo 2005)', () => {
  it('is the physical flux for equal states and the upwind one for supersonic flow, as HLLE', () => {
    const q = { rho: 2, u: [0.5, -0.3, 0.2] as V3, p: 0.7 };
    for (const n of [0, 1, 2]) {
      const f = physFlux(q, g53, n);
      const h = hllcFlux(q, q, g53, n);
      expect(h.D).toBeCloseTo(f.D, 12);
      expect(h.tau).toBeCloseTo(f.tau, 12);
      for (const i of [0, 1, 2]) expect(h.S[i]).toBeCloseTo(f.S[i], 12);
    }
    const fast = { rho: 1, u: [10, 0, 0] as V3, p: 0.01 };
    const slow = { rho: 1, u: [9, 0, 0] as V3, p: 0.01 };
    expect(hllcFlux(fast, slow, g53, 0)).toEqual(physFlux(fast, g53, 0));
    // Fully blended, it is HLLE.
    const l = { rho: 1, u: [0.3, 0.1, 0] as V3, p: 1 };
    const r = { rho: 0.2, u: [-0.2, 0, 0.4] as V3, p: 0.1 };
    const a = hllcFlux(l, r, g53, 0, 1);
    const b = hlleFlux(l, r, g53, 0);
    expect(a.D).toBeCloseTo(b.D, 14);
    expect(a.tau).toBeCloseTo(b.tau, 14);
  });

  it('carries no mass across a contact at rest, with any tangential velocity', () => {
    for (const vt of [0, 0.5, 0.9]) {
      const W = 1 / Math.sqrt(1 - vt * vt);
      const f = hllcFlux({ rho: 1, u: [0, W * vt, 0], p: 1 }, { rho: 0.1, u: [0, -W * vt, 0], p: 1 }, g53, 0);
      expect(f.D).toBe(0);
      expect(f.S[0]).toBeCloseTo(1, 14);
    }
    const s = new RefSr({ nx: 64, ny: 1, dx: 1 / 64, gamma: g53, cfl: 0.4, bc: ['outflow', 'outflow'], predictor: 'conserved', limiter: 'mc', riemann: 'hllc' });
    s.init((x) => ({ rho: x < 0.5 ? 1 : 0.1, u: [0, 0, 0], p: 1 }));
    s.run(0.5);
    for (let i = 0; i < 64; i++) expect(s.prim(i, 0).rho).toBe(i < 32 ? 1 : 0.1);
  });

  it('holds a strongly sheared contact at rest with the state in single precision', () => {
    // Rounding noise in the contact speed used to grow here into a 1% pressure error at a
    // tangential speed of 0.9 (HLLC's SR_CONTACT_SNAP stops it) and NaN at 0.99.
    for (const vt of [0.5, 0.9, 0.99]) {
      const W = 1 / Math.sqrt(1 - vt * vt);
      const s = new RefSr({ nx: 256, ny: 1, dx: 1 / 256, gamma: g53, cfl: 0.4, bc: ['outflow', 'outflow'], predictor: 'conserved', limiter: 'mc', riemann: 'hllc', f32: true });
      s.init((x) => (x < 0.5 ? { rho: 1, u: [0, W * vt, 0], p: 1 } : { rho: 0.1, u: [0, -W * vt, 0], p: 1 }));
      s.run(0.5);
      let worst = 0;
      for (let i = 0; i < 256; i++) worst = Math.max(worst, Math.abs(s.prim(i, 0).rho - (i < 128 ? 1 : 0.1)));
      expect(worst).toBeLessThan(1e-5);
    }
  });

  it('keeps the blast waves as HLLE does (their contacts ride with the shocks)', () => {
    const run = (riemann: 'hlle' | 'hllc') => {
      const s = new RefSr({ nx: 200, ny: 1, dx: 1 / 200, gamma: g53, cfl: 0.4, bc: ['outflow', 'outflow'], predictor: 'conserved', limiter: 'mc', riemann });
      s.init((x) => (x < 0.5 ? { rho: 10, u: [0, 0, 0], p: 40 / 3 } : { rho: 1, u: [0, 0, 0], p: 1e-6 }));
      s.run(0.4);
      const ex = exactRiemannSr(st(10, 40 / 3), st(1, 1e-6), g53);
      let l1 = 0;
      for (let i = 0; i < 200; i++) l1 += Math.abs(s.prim(i, 0).rho - ex(((i + 0.5) / 200 - 0.5) / 0.4).rho) / 200;
      return l1;
    };
    expect(run('hllc')).toBeLessThan(1.05 * run('hlle'));
  });
});
