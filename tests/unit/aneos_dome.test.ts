// The vapor dome of the ANEOS tables (src/eos/aneos.ts), as the vapor fraction finds it
// (aneosDome in src/eos/aneos_diag.ts), against ANEOS's own (its Maxwell construction, the
// TWO-PHASE BOUNDARIES of ANEOS.OUTPUT): the critical point, the boiling point at 1 bar, and the
// dome's pressure and edges between them. The reference is tests/unit/aneos_dome.json, from
// tools/eos/aneos_dome.py. The table's dome is found at its nodes: its temperatures are
// 0.025 dex apart (6%), and its edges are density nodes (0.025 dex in the gas, 0.001 to
// 0.0025 dex where the condensed phases reach zero pressure, more between).
import { beforeAll, describe, expect, it } from 'vitest';
import { ANEOS_MATERIALS, loadAneos } from '../../src/eos/aneos';
import { aneosDome, ANEOS_WIDTH, type DomeRow } from '../../src/eos/aneos_diag';
import REF from './aneos_dome.json';

type Ref = { critical: { T: number; rho: number; p: number }; dome: [number, number, number, number][] };
const ref = REF as unknown as Record<string, Ref>;
const dome = {} as Record<string, ReturnType<typeof aneosDome>>;
beforeAll(async () => {
  for (const m of ANEOS_MATERIALS) dome[m] = aneosDome((await loadAneos(m)).data, ANEOS_WIDTH);
}, 120000);

/** ANEOS's dome at a temperature: between its rows, ln p and ln rho linear in 1 / T. */
function refAt(r: Ref, T: number): DomeRow | null {
  const rows = r.dome.slice().sort((a, b) => a[0] - b[0]);
  for (let k = 1; k < rows.length; k++) {
    const [a, b] = [rows[k - 1], rows[k]];
    if (T < a[0] || T > b[0]) continue;
    const f = (1 / T - 1 / a[0]) / (1 / b[0] - 1 / a[0]);
    const lerp = (i: number) => Math.exp(Math.log(a[i]) + f * (Math.log(b[i]) - Math.log(a[i])));
    return { T, rhoL: lerp(1), rhoV: lerp(2), p: lerp(3) };
  }
  return null;
}

/** The temperature at which a dome's pressure is p: ln p linear in 1 / T (Clausius-Clapeyron) between its rows. */
function boilingT(rows: { T: number; p: number }[], p: number): number {
  const s = rows.slice().sort((a, b) => a.T - b.T);
  for (let k = 1; k < s.length; k++) {
    const [a, b] = [s[k - 1], s[k]];
    if (a.p <= p && p <= b.p) {
      const f = Math.log(p / a.p) / Math.log(b.p / a.p);
      return 1 / (1 / a.T + f * (1 / b.T - 1 / a.T));
    }
  }
  return NaN;
}

const BAR = 1e6;
/**
 * The dome is compared where its vapor pressure is at least this (dyn/cm^2, 10 mbar). Below it
 * the vapor is within a decade or two of the table's least density, and water's below its triple
 * point (273 K, where its vapor pressure is under 6 mbar) is up to 30% off ANEOS's: pressures
 * no motion of a body feels.
 */
const P_MIN = 1e4;
const rel = (a: number, b: number) => Math.abs(a / b - 1);

describe('ANEOS vapor dome against ANEOS.OUTPUT', () => {
  for (const m of ANEOS_MATERIALS) {
    it(`${m}: the critical temperature to a node of the table, the critical density inside ANEOS's dome or near its own`, () => {
      const c = dome[m].critical;
      const r = ref[m];
      expect(Math.abs(Math.log10(c.T / r.critical.T))).toBeLessThan(0.025);
      const at = refAt(r, c.T);
      if (at) {
        // An isotherm just below ANEOS's critical point: the middle of the table's dome is in ANEOS's.
        expect(c.rho).toBeGreaterThan(at.rhoV);
        expect(c.rho).toBeLessThan(at.rhoL);
      } else {
        // Just above it, where the table's pressure is still flat to 1% across three nodes.
        expect(rel(c.rho, r.critical.rho)).toBeLessThan(0.1);
        expect(rel(c.p, r.critical.p)).toBeLessThan(0.15);
      }
    });

    it(`${m}: boils at 1 bar within 0.2% of ANEOS's temperature`, () => {
      const tb = boilingT(dome[m].rows, BAR);
      const rb = boilingT(ref[m].dome.map(([T, , , p]) => ({ T, p })), BAR);
      expect(rel(tb, rb)).toBeLessThan(0.002);
    });

    it(`${m}: the dome's pressure to 5% and its edges to a density node, from 10 mbar to the critical point`, () => {
      let n = 0;
      for (const row of dome[m].rows) {
        const a = refAt(ref[m], row.T);
        if (!a || a.p < P_MIN) continue;
        n++;
        expect(rel(row.p, a.p)).toBeLessThan(0.05);
        expect(rel(row.rhoL, a.rhoL)).toBeLessThan(0.06);
        expect(row.rhoV).toBeGreaterThan(0);
        expect(rel(row.rhoV, a.rhoV)).toBeLessThan(0.12);
      }
      expect(n).toBeGreaterThan(5);
    });
  }
});
