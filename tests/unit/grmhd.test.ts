// General-relativistic MHD on a Kerr-Schild metric, float64 reference (docs/numerics.md section 31).
import { describe, expect, it } from 'vitest';
import { FLAT, dg4, g4, g4inv, metricAt, type BlackHole, type MetricAt, type V3 } from '../../src/reference/gr_metric';
import { hllcFlux, hlleFlux, kinematics, physFlux, primToCons, recover, recoverHydro, source, stressEnergy, toNormal, waveSpeeds, type GrPrim } from '../../src/reference/grmhd';
import { hllcFlux as srHllc, hlleFlux as srHlle, physFlux as srFlux, primToCons as srCons, waveSpeeds as srSpeeds } from '../../src/reference/sr';

const g53 = 5 / 3;
const g43 = 4 / 3;
const holes: BlackHole[] = [
  { mass: 1, spin: 0 },
  { mass: 1, spin: 0.9375 },
];
const points: V3[] = [[3, 0, 0], [0.5, 0.3, 4], [1.2, -0.7, 0.4], [10, 20, -5], [-6, 2, 0.001], [300, -100, 250]];
const metrics: MetricAt[] = [FLAT, ...holes.flatMap((bh) => points.map((x) => metricAt(bh, x)))];
const us: V3[] = [[0, 0, 0], [0.01, -0.02, 0.005], [0.3, -0.2, 0.1], [2, 3, -1], [-8, 2, 5]];
const Bs: V3[] = [[0, 0, 0], [0.1, 0.02, -0.05], [1, -2, 0.5], [6, 3, 4]];
const gases: [number, number][] = [[1, 1], [1, 1e-3], [1e-3, 1], [10, 1e-6]];

const lowerIndex = (T: number[][], g: number[][]): number[][] =>
  // T^mu_nu = T^{mu a} g_{a nu}
  T.map((row) => [0, 1, 2, 3].map((nu) => row.reduce((s, v, a) => s + v * g[a][nu], 0)));

describe('GRMHD state', () => {
  it('is the stress-energy tensor component by component', () => {
    for (const m of metrics)
      for (const u of us)
        for (const B of Bs)
          for (const [rho, p] of gases) {
            const q: GrPrim = { rho, u, p, B };
            const k = kinematics(q, m);
            const g = g4(m);
            const T = stressEnergy(q, m, g53, g4inv(m));
            const Tm = lowerIndex(T, g);
            const c = primToCons(q, m, g53);
            const scale = Math.abs(Tm[0][0]) + Math.abs(c.D);
            expect(c.D).toBeCloseTo(rho * k.ut, 12);
            for (let i = 0; i < 3; i++) expect(Math.abs(c.S[i] - Tm[0][i + 1])).toBeLessThan(1e-11 * scale);
            expect(Math.abs(c.E - (-Tm[0][0] - c.D))).toBeLessThan(1e-11 * scale);
            // b is orthogonal to u, and b^2 is its square.
            const u4 = [k.ut, ...k.ui];
            const b4 = [k.bt, ...k.bi];
            let ub = 0;
            let bb = 0;
            let uu = 0;
            for (let a = 0; a < 4; a++)
              for (let b = 0; b < 4; b++) {
                ub += g[a][b] * u4[a] * b4[b];
                bb += g[a][b] * b4[a] * b4[b];
                uu += g[a][b] * u4[a] * u4[b];
              }
            expect(Math.abs(uu + 1)).toBeLessThan(1e-9 * k.ut * k.ut);
            expect(Math.abs(ub)).toBeLessThan(1e-10 * (1 + Math.hypot(...B)) * k.ut);
            expect(Math.abs(bb - k.b2)).toBeLessThan(1e-10 * (1 + k.b2));
            // The lowered components.
            expect(Math.abs(k.blt - b4.reduce((s, v, a) => s + v * g[a][0], 0))).toBeLessThan(1e-10 * (1 + Math.hypot(...b4)));
            expect(Math.abs(-k.mut - u4.reduce((s, v, a) => s + v * g[a][0], 0))).toBeLessThan(1e-10 * k.ut);
            expect(Math.abs(k.mut1 - (k.mut - 1))).toBeLessThan(1e-10 * k.ut);
            // Fluxes: rho u^j, T^j_i, -T^j_t - rho u^j, b^i u^j - b^j u^i.
            for (let j = 0; j < 3; j++) {
              const f = physFlux(q, m, g53, j);
              expect(f.D).toBeCloseTo(rho * k.ui[j], 11);
              for (let i = 0; i < 3; i++) expect(Math.abs(f.S[i] - Tm[j + 1][i + 1])).toBeLessThan(1e-11 * scale);
              expect(Math.abs(f.E - (-Tm[j + 1][0] - rho * k.ui[j]))).toBeLessThan(1e-11 * scale);
              for (let i = 0; i < 3; i++) expect(Math.abs(f.B[i] - (B[i] * k.ui[j] - B[j] * k.ui[i]) / k.ut)).toBeLessThan(1e-10 * (1 + Math.hypot(...B)));
            }
          }
  });

  it('keeps the energy of slow, cold gas far from the hole, where the rest mass would hide it', () => {
    const m = metricAt({ mass: 1, spin: 0.5 }, [800, 300, -100]);
    const q: GrPrim = { rho: 1, u: [1e-4, 2e-4, 0], p: 1e-9, B: [1e-5, 0, 0] };
    const c = primToCons(q, m, g53);
    // E = kinetic + thermal + magnetic - rho M / r to first order.
    const expected = 0.5 * 5e-8 + 1.5e-9 + 0.5e-10 - m.H;
    expect(c.E / expected).toBeCloseTo(1, 2);
    expect(toNormal(c, m).tau).toBeCloseTo(0.5 * 5e-8 + 1.5e-9 + 0.5e-10, 9);
  });

  it('has the source of (1/2) T d g', () => {
    for (const bh of holes)
      for (const x of points) {
        const m = metricAt(bh, x);
        const d = dg4(m);
        for (const u of us)
          for (const B of Bs) {
            const q: GrPrim = { rho: 1.3, u, p: 0.4, B };
            const T = stressEnergy(q, m, g43, g4inv(m));
            const s = source(q, m, g43);
            for (let i = 0; i < 3; i++) {
              let ref = 0;
              let mag = 0;
              for (let a = 0; a < 4; a++)
                for (let b = 0; b < 4; b++) {
                  ref += 0.5 * T[a][b] * d[i][a][b];
                  mag += Math.abs(0.5 * T[a][b] * d[i][a][b]);
                }
              expect(Math.abs(s[i] - ref)).toBeLessThan(1e-11 * mag + 1e-300);
            }
          }
      }
    expect(source({ rho: 1, u: [0.1, 0, 0], p: 1, B: [0, 0, 0] }, FLAT, g53)).toEqual([0, 0, 0]);
  });

  it('is special relativity on the flat metric', () => {
    for (const u of us)
      for (const [rho, p] of gases) {
        const q: GrPrim = { rho, u, p, B: [0, 0, 0] };
        const c = primToCons(q, FLAT, g53);
        const s = srCons({ rho, u, p }, g53);
        expect(c.D).toBeCloseTo(s.D, 12);
        expect(Math.abs(c.E - s.tau)).toBeLessThan(1e-12 * (Math.abs(s.tau) + 1e-30) + 1e-18);
        for (let i = 0; i < 3; i++) expect(c.S[i]).toBeCloseTo(s.S[i], 10);
        for (let j = 0; j < 3; j++) {
          const f = physFlux(q, FLAT, g53, j);
          const sf = srFlux({ rho, u, p }, g53, j);
          expect(Math.abs(f.E - sf.tau)).toBeLessThan(1e-11 * (1 + Math.abs(sf.tau)));
          for (let i = 0; i < 3; i++) expect(Math.abs(f.S[i] - sf.S[i])).toBeLessThan(1e-11 * (1 + Math.abs(sf.S[i])));
          const w = waveSpeeds(q, FLAT, g53, j);
          const sw = srSpeeds({ rho, u, p }, j, g53);
          expect(w[0]).toBeCloseTo(sw[0], 12);
          expect(w[1]).toBeCloseTo(sw[1], 12);
        }
      }
    const l: GrPrim = { rho: 10, u: [0.2, 0, 0.1], p: 13, B: [0, 0, 0] };
    const r: GrPrim = { rho: 1, u: [-0.4, 0.3, 0], p: 0.1, B: [0, 0, 0] };
    const f = hlleFlux(l, r, FLAT, g53, 0);
    const sf = srHlle(l, r, g53, 0);
    expect(f.D).toBeCloseTo(sf.D, 12);
    expect(f.E).toBeCloseTo(sf.tau, 11);
    for (let i = 0; i < 3; i++) expect(f.S[i]).toBeCloseTo(sf.S[i], 11);
  });
});

describe('GRMHD wave speeds', () => {
  it('lie inside the light cone, which they reach as the gas becomes hot or the field strong', () => {
    for (const bh of holes)
      for (const x of points) {
        const m = metricAt(bh, x);
        const g = g4inv(m);
        for (let j = 0; j < 3; j++) {
          // A plane light wave whose fronts are the planes x^j = const: g^{mu nu} k_mu k_nu = 0 with
          // k = (-c, e_j), that is g^tt c^2 - 2 g^tj c + g^jj = 0.
          const A = g[0][0];
          const Bq = -2 * g[0][j + 1];
          const C = g[j + 1][j + 1];
          const disc = Math.sqrt(Bq * Bq - 4 * A * C);
          const cm = (-Bq + disc) / (2 * A);
          const cp = (-Bq - disc) / (2 * A);
          for (const u of us) {
            const [lm, lp] = waveSpeeds({ rho: 1, u, p: 0.1, B: [0.3, 0.1, 0] }, m, g53, j);
            expect(lm).toBeGreaterThanOrEqual(cm - 1e-12);
            expect(lp).toBeLessThanOrEqual(cp + 1e-12);
            expect(lm).toBeLessThan(lp);
            const [hm, hp] = waveSpeeds({ rho: 1e-8, u, p: 1e-9, B: [300, 200, 100] }, m, g53, j);
            expect(Math.abs(hm - cm)).toBeLessThan(1e-3 * (1 + Math.abs(cm)));
            expect(Math.abs(hp - cp)).toBeLessThan(1e-3 * (1 + Math.abs(cp)));
          }
        }
      }
  });

  it('point inward only, inside the horizon', () => {
    // At r < 2M on the x axis of a hole without spin, both speeds along x are negative.
    const m = metricAt({ mass: 1, spin: 0 }, [1.5, 0, 0]);
    for (const u of us) {
      const [, lp] = waveSpeeds({ rho: 1, u, p: 1, B: [1, 1, 0] }, m, g53, 0);
      expect(lp).toBeLessThan(0);
    }
  });
});

describe('GRMHD recovery', () => {
  it('returns the primitives of a state, with and without a field', () => {
    let worst = 0;
    for (const m of metrics)
      for (const u of us)
        for (const B of Bs)
          for (const [rho, p] of gases) {
            // (Left out: gas whose heat is below rounding next to its field's energy.)
            const b2 = kinematics({ rho, u, p, B }, m).b2;
            if (b2 > 1e6 * p) continue;
            const q: GrPrim = { rho, u, p, B };
            const c = primToCons(q, m, g53);
            const r = recover(c, m, g53, { iters: 60 });
            const k = kinematics(q, m);
            const err = Math.max(Math.abs(r.rho / rho - 1), ...[0, 1, 2].map((i) => Math.abs(r.u[i] - u[i]) / k.W));
            const tol = 1e-9 * (1 + b2 / p + (k.W * k.W * (rho + b2)) / p);
            expect(err).toBeLessThan(tol);
            expect(Math.abs(r.p / p - 1)).toBeLessThan(tol);
            worst = Math.max(worst, err);
          }
    expect(worst).toBeLessThan(1e-6);
  });

  it('agrees with the hydro recovery where there is no field', () => {
    for (const m of metrics)
      for (const u of us)
        for (const [rho, p] of gases) {
          const q: GrPrim = { rho, u, p, B: [0, 0, 0] };
          const c = primToCons(q, m, g53);
          const a = recoverHydro(c, m, g53, { iters: 30 });
          const W = kinematics(q, m).W;
          expect(Math.abs(a.rho / rho - 1)).toBeLessThan(1e-8 * W * W * (1 + rho / p));
          expect(Math.abs(a.p / p - 1)).toBeLessThan(1e-8 * W * W * (1 + rho / p));
          for (let i = 0; i < 3; i++) expect(Math.abs(a.u[i] - u[i])).toBeLessThan(1e-8 * W * W * (1 + rho / p));
        }
  });

  it('converges in its fixed number of steps', () => {
    let worst = 0;
    for (const m of metrics)
      for (const u of us)
        for (const B of Bs)
          for (const [rho, p] of gases) {
            const q: GrPrim = { rho, u, p, B };
            const b2 = kinematics(q, m).b2;
            if (b2 > 1e6 * p) continue;
            const a = recover(primToCons(q, m, g53), m, g53);
            const b = recover(primToCons(q, m, g53), m, g53, { iters: 80 });
            worst = Math.max(worst, Math.abs(a.rho / b.rho - 1), Math.abs(Math.hypot(...a.u) - Math.hypot(...b.u)) / kinematics(q, m).W);
          }
    expect(worst).toBeLessThan(1e-9);
  });
});

describe('GR HLLC through the face frame', () => {
  const rel = (a: number, b: number, scale: number) => Math.abs(a - b) / scale;
  const size = (f: { D: number; S: V3; E: number }) => Math.abs(f.D) + Math.abs(f.S[0]) + Math.abs(f.S[1]) + Math.abs(f.S[2]) + Math.abs(f.E);
  const B0: V3 = [0, 0, 0];
  it('gives the physical flux between equal states', () => {
    for (const m of metrics)
      for (const u of us)
        for (const [rho, p] of gases)
          for (let j = 0; j < 3; j++) {
            const q: GrPrim = { rho, u, p, B: B0 };
            const f = hllcFlux(q, q, m, g43, j);
            const x = physFlux(q, m, g43, j);
            const sc = size(x) + rho + p;
            expect(rel(f.D, x.D, sc)).toBeLessThan(1e-11);
            for (let i = 0; i < 3; i++) expect(rel(f.S[i], x.S[i], sc)).toBeLessThan(1e-11);
            expect(rel(f.E, x.E, sc)).toBeLessThan(1e-11);
          }
  });
  it('blended wholly to HLLE is the coordinate frame HLLE', () => {
    for (const m of metrics)
      for (let a = 0; a < us.length; a++)
        for (let j = 0; j < 3; j++) {
          const l: GrPrim = { rho: 1, u: us[a], p: 0.4, B: B0 };
          const r: GrPrim = { rho: 0.3, u: us[(a + 1) % us.length], p: 0.05, B: B0 };
          const f = hllcFlux(l, r, m, g43, j, 1);
          const x = hlleFlux(l, r, m, g43, j);
          const sc = size(x) + 1;
          expect(rel(f.D, x.D, sc)).toBeLessThan(1e-10);
          for (let i = 0; i < 3; i++) expect(rel(f.S[i], x.S[i], sc)).toBeLessThan(1e-10);
          expect(rel(f.E, x.E, sc)).toBeLessThan(1e-10);
        }
  });
  it('is the flat HLLC without a metric', () => {
    for (let a = 0; a < us.length; a++)
      for (let j = 0; j < 3; j++) {
        const l = { rho: 1, u: us[a], p: 0.4 };
        const r = { rho: 0.3, u: us[(a + 2) % us.length], p: 0.05 };
        const f = hllcFlux({ ...l, B: B0 }, { ...r, B: B0 }, FLAT, g43, j);
        const x = srHllc(l, r, g43, j);
        const sc = Math.abs(x.D) + Math.abs(x.tau) + 1;
        expect(rel(f.D, x.D, sc)).toBeLessThan(1e-12);
        for (let i = 0; i < 3; i++) expect(rel(f.S[i], x.S[i], sc)).toBeLessThan(1e-12);
        expect(rel(f.E, x.tau, sc)).toBeLessThan(1e-12);
      }
  });
  it('carries no mass through a contact at rest in the coordinates', () => {
    // Gas with u^i = 0 on both sides of a density jump at equal pressure: u~^i = W beta^i / alpha,
    // W = 1 / sqrt(1 - 4 H^2), outside the horizon (2H < 1).
    let n = 0;
    for (const m of metrics.slice(1)) {
      if (!(2 * m.H < 0.9)) continue;
      const W = 1 / Math.sqrt(1 - 4 * m.H * m.H);
      const u = m.l.map((c) => (W * 2 * m.H * c) / Math.sqrt(1 + 2 * m.H)) as V3;
      expect(Math.abs(kinematics({ rho: 1, u, p: 1, B: B0 }, m).ui[0])).toBeLessThan(1e-12);
      for (let j = 0; j < 3; j++) {
        const f = hllcFlux({ rho: 1, u, p: 0.2, B: B0 }, { rho: 0.01, u, p: 0.2, B: B0 }, m, g43, j);
        expect(Math.abs(f.D)).toBeLessThan(1e-12);
        // (HLLE diffuses it.)
        expect(Math.abs(hlleFlux({ rho: 1, u, p: 0.2, B: B0 }, { rho: 0.01, u, p: 0.2, B: B0 }, m, g43, j).D)).toBeGreaterThan(1e-3);
      }
      n++;
    }
    expect(n).toBeGreaterThan(4);
  });
});
