// What single precision keeps of GRMHD on a Kerr-Schild metric (plans/general-relativity.md
// section 3): the reference with every operation of the state, its conversion to the normal
// observer's and the recovery rounded to float32, and the force balance of a torus with its
// fluxes and their differences rounded.
import { describe, expect, it } from 'vitest';
import { ksPoint, metricAt, type BlackHole, type V3 } from '../../src/reference/gr_metric';
import { fmTorus } from '../../src/reference/gr_solutions';
import { kinematics, primToCons, recover, recoverHydro, roundMetric, type GrPrim } from '../../src/reference/grmhd';
import { rateAt, stateAt } from '../../src/reference/grmhd_step';

const f = Math.fround;
const bh: BlackHole = { mass: 1, spin: 0.9375 };
const g = 5 / 3;
const dirs: V3[] = [[0.6, 0.64, 0.48], [-0.3, 0.9, 0.316], [0.1, -0.2, 0.975], [0.7, -0.7, 0.14]];
const scaled = (d: V3, k: number): V3 => [d[0] * k, d[1] * k, d[2] * k];

/** The largest relative errors of a state stored and recovered in single precision, over three places at radius r. */
function roundTrip(q: GrPrim, r: number, mhd: boolean): number {
  let worst = 0;
  for (const [th, ph] of [[1.2, 0.3], [0.4, 2], [1.57, -1]]) {
    const m = roundMetric(metricAt(bh, ksPoint(bh, r, th, ph)));
    const c0 = primToCons(q, m, g, f);
    const c = { D: f(c0.D), S: c0.S.map(f) as V3, E: f(c0.E), B: c0.B.map(f) as V3 };
    const rec = mhd ? recover(c, m, g, { f32: true }) : recoverHydro(c, m, g, { f32: true, iters: 16 });
    const W = kinematics(q, m).W;
    worst = Math.max(worst, Math.abs(rec.rho / q.rho - 1), Math.abs(rec.p / q.p - 1), Math.hypot(rec.u[0] - q.u[0], rec.u[1] - q.u[1], rec.u[2] - q.u[2]) / W);
  }
  return worst;
}

/** The least specific internal energy (in quarter decades) recovered to 1% at |u~| = un, radius r. */
function leastEps(r: number, un: number, mhd: boolean): number {
  for (let le = -12; le <= 0; le += 0.25) {
    const eps = 10 ** le;
    if (dirs.every((d) => roundTrip({ rho: 1, u: scaled(d, un), p: (g - 1) * eps, B: [0, 0, 0] }, r, mhd) < 0.01)) return eps;
  }
  return NaN;
}

/** The largest b^2 / p (in quarter decades) recovered to 1% at sigma = b^2 / rho, |u~| = un, radius r. */
function mostB2OverP(r: number, sigma: number, un: number): number {
  const m = metricAt(bh, ksPoint(bh, r, 1.2, 0.3));
  for (let lb = 8; lb >= -1; lb -= 0.25) {
    const b2p = 10 ** lb;
    const ok = dirs.every((d) =>
      dirs.slice(0, 2).every((db) => {
        const q: GrPrim = { rho: 1, u: scaled(d, un), p: sigma / b2p, B: db };
        const k = Math.sqrt(sigma / kinematics(q, m).b2);
        return roundTrip({ ...q, B: scaled(db, k) }, r, true) < 0.01;
      }),
    );
    if (ok) return b2p;
  }
  return NaN;
}

describe('GRMHD in single precision', () => {
  it('keeps the heat of gas at rest and in orbit, down to what special relativity keeps', () => {
    // Measured: at rest 1.8e-7 for r <= 10, 5.6e-9 at 100, 3.2e-9 at 1000, 5.6e-10 at 1e4;
    // at the orbital speed 5.6e-5 at r = 2, 3.2e-6 at 10, 3.2e-7 at 100, 3.2e-8 at 1000 (about 3e-5 u^2);
    // at W = 10, 3e-3. The two recoveries agree to a factor of 2.
    for (const mhd of [false, true]) {
      for (const r of [1.5, 2, 10]) expect(leastEps(r, 0, mhd)).toBeLessThan(5e-7);
      expect(leastEps(1000, 0, mhd)).toBeLessThan(1e-8);
      for (const r of [2, 10, 100, 1000]) expect(leastEps(r, Math.sqrt(1 / r), mhd)).toBeLessThan(2e-4 / r);
      for (const r of [2, 100]) expect(leastEps(r, Math.sqrt(99), mhd)).toBeLessThan(1e-2);
    }
  });

  it('keeps the pressure of magnetized gas to b^2 / p of 1e4 in orbit and 100 at W = 5', () => {
    // Measured: 1.8e4 to 5.6e4 at orbital speeds for sigma = 1, 30, 100 at r = 2, 10, 100 (the
    // pressure's error is 2 to 5 times 1e-7 b^2); at W = 5, 180 to 3200.
    for (const r of [2, 10, 100])
      for (const sigma of [1, 30, 100]) {
        expect(mostB2OverP(r, sigma, Math.sqrt(1 / r))).toBeGreaterThan(1e4);
        expect(mostB2OverP(r, sigma, Math.sqrt(24))).toBeGreaterThan(100);
      }
  });

  it('adds to a torus\'s force balance a noise of 1e-5 of its orbital acceleration, at any distance', () => {
    // The stored fluxes and their differences rounded: tori peaking at 12, 100, 1000 and 10000 M,
    // 200 cells per radius. Measured: 1.5e-6 to 4.2e-6 (and 2e-5 to 4e-5 at 800 cells per radius:
    // the noise grows as r / h, as a pressure gradient's does in the Newtonian code).
    for (const [spin, rIn, rMax] of [[0.9375, 6, 12], [0.5, 60, 100], [0.5, 700, 1000], [0.5, 7000, 10000]]) {
      const hole = { mass: 1, spin };
      const t = fmTorus(hole, { rIn, rMax, gamma: g });
      const prim = (x: V3) => t.at(x)!;
      const metric = (y: V3) => metricAt(hole, y);
      const r = rIn + 0.7 * (rMax - rIn);
      const x = ksPoint(hole, r, 1.55, 0.3);
      const h = r / 200;
      const a = rateAt(prim, metric, x, h, g);
      const b = rateAt(prim, metric, x, h, g, f);
      const c = stateAt(prim, metric, x, g);
      const accel = c.D / (r * r);
      expect(Math.hypot(a.S[0] - b.S[0], a.S[1] - b.S[1], a.S[2] - b.S[2]) / accel).toBeLessThan(1e-5);
      // The energy's rate, against the orbital energy per orbital time.
      expect(Math.abs(b.E - a.E) / (c.D / r ** 2.5)).toBeLessThan(1e-5);
    }
  });
});
