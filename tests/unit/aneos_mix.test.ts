import { beforeAll, describe, expect, it } from 'vitest';
import { aneosFromE, aneosFromP, aneosFromT, loadAneos, type AneosTable } from '../../src/eos/aneos';
import { densityAt } from '../../src/problems/planet';

// A cell between two levels of a pair table is the two materials sharing its volume at one
// temperature and one pressure (eos/aneos.ts, "A cell between two levels of a pair"). These
// mixtures are made from the two materials alone at the same pressure and temperature, so the
// cell should give that pressure back.

let icy: AneosTable;
let pair: AneosTable;
beforeAll(async () => {
  icy = await loadAneos('water+pyrolite');
  pair = await loadAneos('pyrolite+fe85si15');
}, 120000);

/** The worst |p / p0 - 1| over mixtures of the two materials at p0 and T, by mass fraction 0.01 to 0.99. */
function worstPressure(t: AneosTable, p0: number, T: number): number {
  const ra = densityAt(t, 0, p0, T);
  const rb = densityAt(t, 1, p0, T);
  const ea = aneosFromT(t, ra, T, 0).e;
  const eb = aneosFromT(t, rb, T, 1).e;
  let worst = 0;
  for (let X = 0.01; X < 1; X += 0.04) {
    const rho = 1 / ((1 - X) / ra + X / rb);
    worst = Math.max(worst, Math.abs(aneosFromE(t, rho, (1 - X) * ea + X * eb, X).p / p0 - 1));
  }
  return worst;
}

describe('ANEOS mixed cells', () => {
  it('rock and iron alloy mixed at one pressure give it back', () => {
    expect(worstPressure(pair, 1e11, 3000)).toBeLessThan(0.01);
    expect(worstPressure(pair, 1e12, 4000)).toBeLessThan(0.03);
    expect(worstPressure(pair, 3e12, 6000)).toBeLessThan(0.01);
  });

  it('the icy world’s rock and ice at the core’s edge give its pressure back', () => {
    // 0.26 GPa and 156 K: a cell of 86% rock read 0.66 GPa when the levels were read at the
    // cell's own density, and one of 99% rock 0.07 GPa. The table's soft cell at the solid's
    // zero-pressure edge still costs about a tenth here.
    expect(worstPressure(icy, 2.6e9, 156)).toBeLessThan(0.15);
    expect(worstPressure(icy, 1e11, 2000)).toBeLessThan(0.01);
  });

  it('the solves by energy, by pressure and by temperature agree', () => {
    let worst = 0;
    for (const xb of [0.1, 0.37, 0.5, 0.9])
      for (const rho of [0.5, 2, 5, 9])
        for (const T of [500, 3000, 2e4]) {
          const s = aneosFromT(pair, rho, T, xb);
          if (!(s.p > 1e9)) continue;
          const byE = aneosFromE(pair, rho, s.e, xb);
          const byP = aneosFromP(pair, rho, s.p, xb);
          worst = Math.max(worst, Math.abs(byE.p / s.p - 1), Math.abs(byP.e / s.e - 1), Math.abs(byE.T / T - 1));
        }
    expect(worst).toBeLessThan(1e-3);
  });

  it('a cell at the end of a pair reads that level alone', () => {
    const rho = 4;
    const e = aneosFromT(pair, rho, 3000, 0).e;
    expect(aneosFromE(pair, rho, e, 0).p).toBe(aneosFromE(pair, rho, e, 1e-9).p);
  });
});
