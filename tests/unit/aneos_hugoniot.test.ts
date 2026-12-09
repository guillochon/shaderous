// Principal Hugoniots of the ANEOS tables (aneosHugoniot, src/eos/aneos.ts): the states a
// shock reaches from rest at 298 K, from the tables' own pressure and energy.
//
// Against ANEOS itself (tests/unit/aneos_hugoniot.json, from tools/eos/aneos_hugoniot.py: pyaneos
// with NOTENSION, as the tables are built), all four materials, at compressions from 1.05 to where
// the shock passes 3e4 to 1e5 K. The table's Hugoniot is its interpolation's: it follows ANEOS's
// to a few parts in 1e4 except where the shock crosses melting, which the table's nodes round.
//
// Against the laboratory (tests/unit/aneos_hugoniot_lab.json; sources in its _sources), forsterite,
// the one material whose data this checkout holds: the Z-machine shots of Root et al. (2018) at
// 260 to 960 GPa, and the gas-gun shots of Mosenfelder et
// al. (2007) to 190 GPa. Below 100 GPa those cross into the high-pressure phases that ANEOS's one
// solid does not have, and are up to 50% stiffer than it (at 20 GPa): tested above 100 GPa only.
import { beforeAll, describe, expect, it } from 'vitest';
import { ANEOS_MATERIALS, aneosHugoniot, aneosHugoniotAtUp, loadAneos, type AneosTable } from '../../src/eos/aneos';
import REF from './aneos_hugoniot.json';
import LAB from './aneos_hugoniot_lab.json';

type Ref = { rho0: number; T0: number; p0: number; rows: [number, number, number, number, number][] };
const ref = REF as unknown as Record<string, Ref>;
const lab = LAB as unknown as { root2018: number[][]; mosenfelder2007: number[][] };
const tab = {} as Record<string, AneosTable>;
beforeAll(async () => {
  for (const m of ANEOS_MATERIALS) tab[m] = await loadAneos(m);
}, 120000);
const rel = (a: number, b: number) => Math.abs(a / b - 1);
const median = (a: number[]) => a.slice().sort((x, y) => x - y)[Math.floor((a.length - 1) / 2)];
const KMS = 1e5;
const GPA = 1e10;

describe('ANEOS principal Hugoniots against ANEOS', () => {
  for (const m of ANEOS_MATERIALS) {
    it(`${m}: pressure to 2.5%, shock speed to 1.5%, temperature to 3%; pressure to 1e-3 at the median`, () => {
      const r = ref[m];
      const dp: number[] = [];
      for (const [rho, T, p, , us] of r.rows) {
        const h = aneosHugoniot(tab[m], r.rho0, r.T0, rho);
        expect(h).not.toBeNull();
        expect(rel(h!.p, p)).toBeLessThan(0.025);
        expect(rel(h!.us, us)).toBeLessThan(0.015);
        expect(rel(h!.T, T)).toBeLessThan(0.03);
        dp.push(rel(h!.p, p));
      }
      expect(r.rows.length).toBeGreaterThan(15);
      expect(median(dp)).toBeLessThan(1e-3);
    });
  }

  it('a particle speed gives back the state that drives it', () => {
    const r = ref.pyrolite;
    for (const [rho, , , up] of r.rows.filter((_, k) => k % 5 === 0)) {
      const h = aneosHugoniotAtUp(tab.pyrolite, r.rho0, r.T0, up);
      expect(rel(h!.rho, rho)).toBeLessThan(1e-3);
    }
  });
});

describe('ANEOS forsterite Hugoniot against the laboratory', () => {
  it('Root et al. 2018, 260 to 960 GPa: each shock speed within 4% of the measured one, 2.5% rms; pressures within 4%', () => {
    const d: number[] = [];
    for (const [up, , us, , p] of lab.root2018) {
      const h = aneosHugoniotAtUp(tab.forsterite, 3.22, 298, up * KMS);
      expect(h).not.toBeNull();
      expect(rel(h!.us, us * KMS)).toBeLessThan(0.04);
      expect(rel(h!.p, p * GPA)).toBeLessThan(0.04);
      d.push(h!.us / (us * KMS) - 1);
    }
    expect(Math.sqrt(d.reduce((s, x) => s + x * x, 0) / d.length)).toBeLessThan(0.025);
  });

  it('Mosenfelder et al. 2007 above 100 GPa: pressure at a density within 15% at the median, 30% each', () => {
    const d: number[] = [];
    for (const [rho, p] of lab.mosenfelder2007) {
      if (p < 100) continue;
      const h = aneosHugoniot(tab.forsterite, 3.22, 298, rho);
      expect(rel(h!.p, p * GPA)).toBeLessThan(0.3);
      d.push(rel(h!.p, p * GPA));
    }
    expect(d.length).toBeGreaterThan(8);
    expect(median(d)).toBeLessThan(0.15);
  });
});
