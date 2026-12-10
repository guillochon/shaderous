// Exact flows on the Kerr metric and the discretization's rate of change on them
// (plans/general-relativity.md section 4).
import { describe, expect, it } from 'vitest';
import { blFunctions, fourVelocity, g4, isco, keplerOmega, ksPoint, metricAt, type BlackHole, type V3 } from '../../src/reference/gr_metric';
import { bondi, fmTorus } from '../../src/reference/gr_solutions';
import { kinematics, type GrPrim } from '../../src/reference/grmhd';
import { rateAt, stateAt } from '../../src/reference/grmhd_step';

const g43 = 4 / 3;
const g53 = 5 / 3;

/** The largest component of a rate, each over its own state's scale times the local orbital rate. */
function relRate(prim: (x: V3) => GrPrim, bh: BlackHole, x: V3, h: number, gamma: number): number {
  const metric = (y: V3) => metricAt(bh, y);
  const r = rateAt(prim, metric, x, h, gamma);
  const c = stateAt(prim, metric, x, gamma);
  const q = prim(x);
  const t = Math.pow(metric(x).r, 1.5) / Math.sqrt(bh.mass);
  const mom = c.D + (gamma / (gamma - 1)) * q.p;
  const b = Math.hypot(...c.B);
  return t * Math.max(Math.abs(r.D) / c.D, Math.abs(r.E) / mom, ...r.S.map((v) => Math.abs(v) / mom), ...(b > 0 ? r.B.map((v) => Math.abs(v) / b) : [0]));
}

describe('Bondi-Michel flow', () => {
  const bh = { mass: 1, spin: 0 };
  const o = { rCrit: 8, K: 1, gamma: g43 };
  const flow = bondi(bh, o);

  it('is sonic at its critical radius, with the mass flux and Bernoulli constant the same everywhere', () => {
    const n = 1 / (o.gamma - 1);
    const at = (r: number) => {
      const x: V3 = [r * 0.6, 0, r * 0.8];
      const q = flow(x);
      const m = metricAt(bh, x);
      const u = fourVelocity(m, q.u);
      const ur = (u[1] * x[0] + u[3] * x[2]) / r;
      const T = q.p / q.rho;
      const h = 1 + (n + 1) * T;
      // -u_t is the energy per unit mass at infinity over h: h u_t is conserved along the flow.
      return { mdot: r * r * q.rho * ur, bern: h * kinematics(q, m).mut, ur, cs2: (o.gamma * T) / h, q };
    };
    const c = at(o.rCrit);
    expect(c.ur * c.ur).toBeCloseTo(1 / (2 * o.rCrit), 6);
    expect(c.cs2).toBeCloseTo(c.ur * c.ur / (1 - 3 * c.ur * c.ur), 6);
    for (const r of [1.2, 2, 3, 6, 7.9, 8.1, 20, 100]) {
      const s = at(r);
      expect(s.mdot / c.mdot).toBeCloseTo(1, 7);
      expect(s.bern / c.bern).toBeCloseTo(1, 7);
      expect(s.ur).toBeLessThan(0);
    }
    // Supersonic inside, subsonic outside (the radial speed against the sound speed, both in the gas's frame at large r).
    expect(at(100).ur ** 2).toBeLessThan(at(100).cs2);
    expect(at(3).ur ** 2).toBeGreaterThan(at(3).cs2);
    // The density rises inward all the way through the horizon.
    expect(at(1.2).q.rho).toBeGreaterThan(at(2).q.rho);
    expect(at(2).q.rho).toBeGreaterThan(at(3).q.rho);
  });

  it('is steady for the discretization, at second order, on both sides of the horizon', () => {
    // (Points where no component of the flow has an extremum along an axis: there the limiter
    // flattens the slope, as it should, and the rate is first order.)
    for (const x of [[5, 2, 1], [2.5, -1, 0.5], [1.4, 0.3, 0.2], [12, 9, -4], [3, 3, 3]] as V3[]) {
      const h = 0.02 * Math.hypot(...x);
      const e1 = relRate(flow, bh, x, h, o.gamma);
      const e2 = relRate(flow, bh, x, h / 2, o.gamma);
      expect(e1).toBeLessThan(2e-3);
      expect(e1 / e2).toBeGreaterThan(3.3);
    }
  });

  it('is steady with a radial field, which stays divergence-free and unchanged', () => {
    const mag = bondi(bh, { ...o, bRadial: 3 });
    const x: V3 = [4, 2, 1];
    const q = mag(x);
    const p0 = flow(x);
    expect(q.rho).toBe(p0.rho);
    // b^2 / rho is of order 1 here: the field matters to the stress, and the flow is steady still.
    const k = kinematics(q, metricAt(bh, x));
    expect(k.b2 / q.rho).toBeGreaterThan(0.1);
    const h = 0.02 * Math.hypot(...x);
    const e1 = relRate(mag, bh, x, h, o.gamma);
    const e2 = relRate(mag, bh, x, h / 2, o.gamma);
    expect(e1).toBeLessThan(2e-2);
    expect(e1 / e2).toBeGreaterThan(3.3);
  });
});

describe('Fishbone-Moncrief torus', () => {
  // (With u_phi u^t constant the torus has its cusp well outside the innermost stable orbit: for
  // no spin and rMax = 14 it is at 6.4, so the inner edge is taken beyond it.)
  const cases: [BlackHole, number, number][] = [[{ mass: 1, spin: 0 }, 8, 14], [{ mass: 1, spin: 0.9375 }, 6, 12], [{ mass: 2, spin: -1 }, 24, 40]];
  for (const [bh, rIn, rMax] of cases) {
    const o = { rIn, rMax, gamma: g53 };
    const torus = fmTorus(bh, o);
    const inside = (x: V3): GrPrim => {
      const q = torus.at(x);
      if (!q) throw new Error('outside the torus');
      return q;
    };

    it(`a = ${bh.spin}, M = ${bh.mass}: peaks at rMax with density 1, on a geodesic, and ends at rIn`, () => {
      const peak = inside(ksPoint(bh, o.rMax, Math.PI / 2, 0.3));
      expect(peak.rho).toBeCloseTo(1, 12);
      for (const dr of [-0.2, 0.2]) expect(inside(ksPoint(bh, o.rMax + dr, Math.PI / 2, 0.3)).rho).toBeLessThan(1);
      expect(inside(ksPoint(bh, o.rMax, Math.PI / 2 + 0.02, 0.3)).rho).toBeLessThan(1);
      expect(torus.at(ksPoint(bh, o.rIn * 0.99, Math.PI / 2, 0))).toBeNull();
      expect(inside(ksPoint(bh, o.rIn * 1.01, Math.PI / 2, 0)).rho).toBeLessThan(0.05);
      expect(torus.at(ksPoint(bh, o.rMax, 0.1, 0))).toBeNull();
      // At the pressure maximum the gas turns at the geodesic's rate, in the hole's sense for l > 0.
      const x = ksPoint(bh, o.rMax, Math.PI / 2, 0);
      const u = fourVelocity(metricAt(bh, x), inside(x).u);
      const omega = (x[0] * u[2] - x[1] * u[1]) / ((x[0] * x[0] + x[1] * x[1]) * u[0]);
      // (d phi / dt is the same in Kerr-Schild and Boyer-Lindquist coordinates for a circular orbit.)
      expect(omega * bh.mass).toBeCloseTo(keplerOmega(bh, o.rMax) * bh.mass, 9);
      expect(torus.l).toBeGreaterThan(0);
      expect(o.rIn).toBeGreaterThan(isco(bh) * 0.99);
    });

    it(`a = ${bh.spin}, M = ${bh.mass}: refuses an inner edge inside its cusp`, () => {
      expect(() => fmTorus(bh, { ...o, rIn: isco(bh, bh.spin >= 0) * 0.8 })).toThrow(/cusp/);
    });

    it(`a = ${bh.spin}, M = ${bh.mass}: has l = u_phi u^t everywhere`, () => {
      for (const [f, th] of [[0.5, 1.55], [1.2, 1.6], [1.6, 1.57]]) {
        const r = o.rIn + f * (o.rMax - o.rIn);
        const x = ksPoint(bh, r, th, 1.1);
        const m = metricAt(bh, x);
        const u = fourVelocity(m, inside(x).u);
        const g = g4(m);
        // u_phi = u_mu (d x^mu / d phi), the phi direction being (-y, x).
        const lowered = [0, 1, 2, 3].map((nu) => u.reduce((s, v, mu) => s + v * g[mu][nu], 0));
        const uphi = -x[1] * lowered[1] + x[0] * lowered[2];
        // (u^t differs between the two coordinate systems only where u^r is not 0.)
        expect((uphi * u[0]) / torus.l).toBeCloseTo(1, 9);
        expect(blFunctions(bh, r, th).delta).toBeGreaterThan(0);
      }
    });

    it(`a = ${bh.spin}, M = ${bh.mass}: is in balance for the discretization, at second order`, () => {
      // (Away from the pressure maximum and the equator, where the limiter flattens the slopes.)
      for (const [f, th, ph] of [[0.6, 1.55, 0.3], [0.8, 1.59, 2], [1.5, 1.6, -1], [0.4, 1.56, 4]]) {
        const r = o.rIn + f * (o.rMax - o.rIn);
        const x = ksPoint(bh, r, th, ph);
        const h = 0.002 * r;
        const e1 = relRate(inside, bh, x, h, o.gamma);
        const e2 = relRate(inside, bh, x, h / 2, o.gamma);
        expect(e1).toBeLessThan(3e-3);
        expect(e1 / e2).toBeGreaterThan(3.3);
      }
    });
  }
});
