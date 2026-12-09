// The ANEOS water table (src/eos/aneos.ts) against real water: the vapor-liquid saturation curve
// and the critical point of IAPWS-95 (Wagner & Pruß 2002), through the auxiliary equations
// for the saturation pressure and the two densities that IAPWS gives with it (their eqs. 2.5 to
// 2.7; within 0.025% in pressure and 0.1% in density of the full formulation).
//
// ANEOS's water (Stewart 2024, SLVTv0.3G1) is far off on this curve, by its own construction:
// its critical point is 696 K and 12.3 MPa (IAPWS: 647.1 K, 22.1 MPa), it boils at 418 K at
// 1 bar, its vapor pressure is a third to an eighth of water's, and its liquid on the curve is
// up to 28% too thin. The table holds ANEOS's dome to its nodes (aneos_dome.test.ts), so these
// are the model's errors, not the table's. The model's notebook takes the AQUA tables as the
// guide for its parameters and gives no figure for its error on this curve; the bounds here are
// what the table does now, a little widened, so that a change of the model or of the table shows.
import { beforeAll, describe, expect, it } from 'vitest';
import { aneosFromT, loadAneos, type AneosTable } from '../../src/eos/aneos';
import { aneosDome, ANEOS_WIDTH } from '../../src/eos/aneos_diag';

// IAPWS-95's critical point, and its auxiliary equations for saturation.
const TC = 647.096; // K
const PC = 22.064e6; // Pa
const RC = 322; // kg/m^3
const A = [-7.85951783, 1.84408259, -11.7866497, 22.6807411, -15.9618719, 1.80122502];
const B = [1.99274064, 1.09965342, -0.510839303, -1.75493479, -45.5170352, -6.7469445e5];
const C = [-2.0315024, -2.6830294, -5.38626492, -17.2991605, -44.7586581, -63.9201063];

/** Water on its saturation curve at T (K), IAPWS: pressure (dyn/cm^2), liquid and vapor densities (g/cm^3). */
export function iapwsSaturation(T: number): { p: number; rhoL: number; rhoV: number } {
  const th = 1 - T / TC;
  const lnp = (TC / T) * (A[0] * th + A[1] * th ** 1.5 + A[2] * th ** 3 + A[3] * th ** 3.5 + A[4] * th ** 4 + A[5] * th ** 7.5);
  const rl = 1 + B[0] * th ** (1 / 3) + B[1] * th ** (2 / 3) + B[2] * th ** (5 / 3) + B[3] * th ** (16 / 3) + B[4] * th ** (43 / 3) + B[5] * th ** (110 / 3);
  const lnv = C[0] * th ** (2 / 6) + C[1] * th ** (4 / 6) + C[2] * th ** (8 / 6) + C[3] * th ** (18 / 6) + C[4] * th ** (37 / 6) + C[5] * th ** (71 / 6);
  return { p: PC * Math.exp(lnp) * 10, rhoL: (RC * rl) / 1000, rhoV: (RC * Math.exp(lnv)) / 1000 };
}

const rel = (a: number, b: number) => Math.abs(a / b - 1);
/** The temperature at which a dome's pressure is p: ln p linear in 1 / T between its rows. */
function boilingT(rows: { T: number; p: number }[], p: number): number {
  for (let k = 1; k < rows.length; k++) {
    const [a, b] = [rows[k - 1], rows[k]];
    if (a.p <= p && p <= b.p) return 1 / (1 / a.T + (Math.log(p / a.p) / Math.log(b.p / a.p)) * (1 / b.T - 1 / a.T));
  }
  return NaN;
}

let water: AneosTable;
let dome: ReturnType<typeof aneosDome>;
beforeAll(async () => {
  water = await loadAneos('water');
  dome = aneosDome(water.data, ANEOS_WIDTH);
}, 120000);

describe('IAPWS-95 saturation, as coded here', () => {
  it('gives the triple point, the boiling point and tabulated states of water', () => {
    // IAPWS-95: 611.657 Pa at the triple point (273.16 K), 0.101325 MPa at 373.124 K, and its
    // tables' 3.5368 kPa, 996.51 and 0.025590 kg/m^3 at 300 K; 12.345 MPa, 649.41 and 72.842 at 600 K.
    expect(rel(iapwsSaturation(273.16).p, 6116.57)).toBeLessThan(1e-4);
    expect(rel(iapwsSaturation(373.124).p, 1.01325e6)).toBeLessThan(1e-4);
    const s300 = iapwsSaturation(300);
    expect(rel(s300.p, 35368)).toBeLessThan(2e-4);
    expect(rel(s300.rhoL, 0.99651)).toBeLessThan(1e-4);
    expect(rel(s300.rhoV, 2.559e-5)).toBeLessThan(1e-3);
    const s600 = iapwsSaturation(600);
    expect(rel(s600.p, 1.2345e8)).toBeLessThan(1e-3);
    expect(rel(s600.rhoL, 0.64941)).toBeLessThan(1e-3);
    expect(rel(s600.rhoV, 0.072842)).toBeLessThan(1e-3);
  });
});

describe('ANEOS water against IAPWS-95', () => {
  it('its critical point: 9% too hot, at 0.6 of the pressure and under half the density', () => {
    const c = dome.critical;
    // The table: 708 K (one node above ANEOS's 696 K), 13.6 MPa, 0.150 g/cm^3.
    expect(c.T / TC - 1).toBeGreaterThan(0.05);
    expect(c.T / TC - 1).toBeLessThan(0.11);
    expect(c.p / (PC * 10)).toBeGreaterThan(0.5);
    expect(c.p / (PC * 10)).toBeLessThan(0.7);
    expect(c.rho / (RC / 1000)).toBeGreaterThan(0.4);
    expect(c.rho / (RC / 1000)).toBeLessThan(0.6);
  });

  it('it boils at 1 bar 12% hotter than water (418 K, not 373 K)', () => {
    const tb = boilingT(dome.rows, 1.01325e6);
    expect(tb / 373.124 - 1).toBeGreaterThan(0.09);
    expect(tb / 373.124 - 1).toBeLessThan(0.15);
  });

  it('on the curve, from 280 to 630 K: its vapor pressure a third to an eighth of water’s, its liquid right at 280 K and up to 28% thin', () => {
    let n = 0;
    for (const r of dome.rows) {
      if (r.T < 280 || r.T > 0.975 * TC) continue;
      const s = iapwsSaturation(r.T);
      n++;
      expect(r.p / s.p).toBeGreaterThan(0.1);
      expect(r.p / s.p).toBeLessThan(0.4);
      expect(r.rhoL / s.rhoL - 1).toBeLessThan(0.01);
      expect(r.rhoL / s.rhoL - 1).toBeGreaterThan(-0.3);
      expect(r.rhoV / s.rhoV).toBeGreaterThan(0.1);
      expect(r.rhoV / s.rhoV).toBeLessThan(0.4);
      if (r.T < 290) expect(rel(r.rhoL, s.rhoL)).toBeLessThan(0.005);
    }
    expect(n).toBeGreaterThan(10);
  });

  it('the liquid at 1 bar: water’s density at 280 K, and it expands three times too fast to 370 K', () => {
    // At 1 bar the liquid is nearly the saturated liquid's density (to 5e-5 g/cm^3 below 373 K).
    const at1bar = (T: number) => {
      let lo = 0.7;
      let hi = 1.2;
      for (let k = 0; k < 60; k++) {
        const m = 0.5 * (lo + hi);
        if (aneosFromT(water, m, T).p > 1e6) hi = m;
        else lo = m;
      }
      return 0.5 * (lo + hi);
    };
    expect(rel(at1bar(280), iapwsSaturation(280).rhoL)).toBeLessThan(0.003);
    // Water's density falls by 3.9% from 280 to 370 K; this liquid's by 12.6%.
    const real = 1 - iapwsSaturation(370).rhoL / iapwsSaturation(280).rhoL;
    const model = 1 - at1bar(370) / at1bar(280);
    expect(model / real).toBeGreaterThan(2.5);
    expect(model / real).toBeLessThan(4);
  });
});
