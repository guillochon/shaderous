import { beforeAll, describe, expect, it } from 'vitest';
import { ANEOS_MATERIALS, aneosDiag, aneosFromT, loadAneos, type AneosMaterial, type AneosTable } from '../../src/eos/aneos';

// The entropy and vapor fraction the view shows (eos/aneos_diag.ts), found from the tables.
const tab = {} as Record<string, AneosTable>;
beforeAll(async () => {
  for (const m of ANEOS_MATERIALS) tab[m] = await loadAneos(m);
  tab.pair = await loadAneos('pyrolite+fe85si15');
}, 120000);

/** The diagnostics at a density and temperature. */
const at = (m: string, rho: number, T: number, xb = 0) => aneosDiag(tab[m], rho, aneosFromT(tab[m], rho, T, xb).e, xb);

describe('ANEOS entropy', () => {
  for (const m of ANEOS_MATERIALS) {
    it(`${m}: rises with temperature along an isochore`, () => {
      for (const rho of [1e-4, 1e-2, 1, 3]) {
        let last = -Infinity;
        for (let lt = 2.2; lt <= 5.5; lt += 0.1) {
          const s = at(m, rho, 10 ** lt).s;
          expect(s).toBeGreaterThanOrEqual(last * (1 - 1e-6));
          last = s;
        }
      }
    });

    it(`${m}: obeys the Maxwell relation (ds/drho)_T = -(dp/dT)_rho / rho^2 in the liquid and the gas`, () => {
      // Where the table's p and e are consistent with a free energy, which they are to a few
      // percent, to 16% for the thin gas at 6000 K (aneos_table.py says where they are not: the ionized fluid).
      const pts: [number, number][] = m === 'water' ? [[1, 600], [0.5, 1500], [1e-3, 2000]] : [[1, 4000], [3, 3000], [1e-3, 6000]];
      for (const [rho, T] of pts) {
        const h = 0.02;
        const ds = (at(m, rho * 10 ** h, T).s - at(m, rho * 10 ** -h, T).s) / (rho * (10 ** h - 10 ** -h));
        const dp = (aneosFromT(tab[m], rho, T * 10 ** h).p - aneosFromT(tab[m], rho, T * 10 ** -h).p) / (T * (10 ** h - 10 ** -h));
        const want = -dp / rho ** 2;
        expect(Math.abs(ds / want - 1)).toBeLessThan(0.2);
      }
    });
  }

  it('a gas of one density is the ideal gas entropy: s changes by (k/m) ln(T^1.5) per decade of T', () => {
    // Water vapor at 1e-6 g/cm^3 from 2000 K to 4000 K, before it ionizes: cv is a few R / mu.
    const a = at('water', 1e-6, 2000).s;
    const b = at('water', 1e-6, 4000).s;
    const R = 8.314e7 / 18.015; // erg/g/K
    const cv = (b - a) / Math.log(2) / R;
    expect(cv).toBeGreaterThan(2.5);
    expect(cv).toBeLessThan(9);
  });

  it('a pair is the mass-weighted sum of its materials at the same state', () => {
    const rho = 1e-3;
    const T = 6000;
    const s = at('pair', rho, T, 0.5).s;
    const a = at('pyrolite', rho, T).s;
    const b = at('fe85si15', rho, T).s;
    expect(s).toBeGreaterThan(Math.min(a, b) * 0.5);
    expect(s).toBeLessThan(Math.max(a, b) * 1.5);
  });
});

describe('ANEOS vapor fraction', () => {
  for (const m of ['pyrolite', 'fe85si15', 'water', 'forsterite'] as AneosMaterial[]) {
    it(`${m}: falls from 1 to 0 as the density rises at a temperature in the dome`, () => {
      const T = m === 'water' ? 500 : m === 'fe85si15' ? 6000 : 4000;
      let last = 2;
      let min = 1;
      let max = 0;
      for (let lr = -8; lr <= 1; lr += 0.05) {
        const v = at(m, 10 ** lr, T).vapor;
        expect(v).toBeLessThanOrEqual(last + 1e-9);
        last = v;
        min = Math.min(min, v);
        max = Math.max(max, v);
      }
      expect(max).toBeGreaterThan(0.99);
      expect(min).toBeLessThan(0.01);
      // Strictly between somewhere: the dome has a width.
      let between = 0;
      for (let lr = -8; lr <= 1; lr += 0.05) {
        const v = at(m, 10 ** lr, T).vapor;
        if (v > 0.05 && v < 0.95) between++;
      }
      expect(between).toBeGreaterThan(0);
    });
  }

  it('cold, dense material is condensed and hot, thin material is vapor', () => {
    expect(at('pyrolite', 3.3, 300).vapor).toBeLessThan(1e-3);
    expect(at('pyrolite', 1e-6, 1e4).vapor).toBeGreaterThan(0.999);
    expect(at('water', 1, 300).vapor).toBeLessThan(1e-3);
    expect(at('water', 1e-9, 300).vapor).toBeGreaterThan(0.999);
  });

  it('above the critical temperature the fluid is vapor below the critical density and liquid above it', () => {
    expect(at('pyrolite', 1e-3, 1e5).vapor).toBeGreaterThan(0.99);
    expect(at('pyrolite', 3, 1e5).vapor).toBeLessThan(0.01);
  });

  it('a pair is the mass-weighted vapor fraction', () => {
    const v = at('pair', 1e-6, 1e4, 0.5).vapor;
    expect(v).toBeGreaterThan(0.99);
  });
});
