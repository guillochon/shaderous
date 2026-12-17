import { describe, expect, it } from 'vitest';
import { AL, AXX, BX, CHI, DEFAULTS, GX, HXX, KH, NF, NG, TH, Z4c, kerrSchild } from '../../src/reference/z4c';
import * as K from '../../src/reference/z4c_kernel';
import { ABOUT_CELLS, ABOUT_REACH, ABOUT_SIDE, fieldSign, type MetricAbout } from '../../src/gr/about';
import { z4cEquations as buildEquations } from '../../src/ui/terms_z4c';
import { texChecked } from './equation_tex';

/** The equations, each checked to draw in KaTeX as the readout draws it. */
const z4cEquations = (...a: Parameters<typeof buildEquations>) => {
  const cell = buildEquations(...a);
  texChecked(cell.equations);
  return cell;
};

const SYM = [0, 1, 2, 1, 3, 4, 2, 4, 5];

/** A spinning hole in Kerr-Schild coordinates on a small grid beside it, and the cells about its middle one. */
function setup(): { z: Z4c; about: MetricAbout; idx: number; N: number; at: [number, number, number] } {
  const n = 7;
  const dx = 0.25;
  const z = new Z4c({ n: [n, n, n], dx, origin: [4, 1, -0.5], edges: ['outgoing', 'outgoing', 'outgoing', 'outgoing', 'outgoing', 'outgoing'] });
  z.set(kerrSchild({ mass: 1, spin: 0.6 }), true);
  // (A shift and a Theta of some size, so that no term is zero.)
  const mid = 3;
  const N = z.size;
  const idx = z.index(mid, mid, mid);
  for (let c = 0; c < N; c++) z.u[TH * N + c] = 1e-3 * Math.sin(0.01 * c);
  const u = new Float32Array(NF * ABOUT_CELLS);
  for (let p = 0; p < ABOUT_CELLS; p++) {
    const o = [p % ABOUT_SIDE, Math.floor(p / ABOUT_SIDE) % ABOUT_SIDE, Math.floor(p / ABOUT_SIDE ** 2)].map((v) => v - ABOUT_REACH);
    const at = z.index(mid + o[0], mid + o[1], mid + o[2]);
    for (let f = 0; f < NF; f++) u[f * ABOUT_CELLS + p] = z.u[f * N + at];
  }
  return { z, about: { u, dx, at: z.position(mid, mid, mid), params: { ...DEFAULTS } }, idx, N, at: z.position(mid, mid, mid) };
}

/** The fields each equation is for, component by component of its terms' values. */
const FIELDS: Record<string, number[]> = {
  'z-lapse': [AL], 'z-shift': [BX, BX + 1, BX + 2], 'z-chi': [CHI], 'z-K': [KH], 'z-theta': [TH], 'z-gamma': [GX, GX + 1, GX + 2],
  'z-metric': SYM.map((q) => HXX + q), 'z-A': SYM.map((q) => AXX + q),
};

describe('the query readout’s equations of an evolving metric', () => {
  it('every equation’s terms sum to the rate the solver’s arithmetic gives', () => {
    const { z, about, idx, N, at } = setup();
    const cell = z4cEquations(about);
    expect(cell.equations.map((e) => e.id)).toEqual(['z-lapse', 'z-shift', 'z-chi', 'z-metric', 'z-K', 'z-theta', 'z-A', 'z-gamma']);
    for (const e of cell.equations) {
      expect(e.largest).toBeGreaterThan(0);
      FIELDS[e.id].forEach((f, k) => expect(Math.abs(e.net[k] - cell.rate[f])).toBeLessThan(1e-12 * (1 + e.largest)));
    }
    // The reference's own rate of that cell, in float64 (the readout's fields are float32).
    K.strides(z.grid);
    K.rate(z.u, N, idx, about.dx, z.params, at[0], at[1], at[2], false);
    const ref = Float64Array.from(K.OUT);
    for (let f = 0; f < NF; f++) expect(Math.abs(cell.rate[f] - ref[f])).toBeLessThan(2e-4);
    expect(NG).toBeGreaterThanOrEqual(ABOUT_REACH);
  });

  it('gas adds its energy, momentum and stress', () => {
    const { about } = setup();
    const bare = z4cEquations(about);
    const gas = z4cEquations(about, { rho: 0.01, S: [0.002, 0, -0.001], Sij: [0.003, 0, 0, 0.003, 0, 0.003] });
    const term = (id: string) => gas.equations.flatMap((e) => e.terms).find((t) => t.id === id)!;
    expect(term('zk-gas').value[0]).toBeCloseTo(gas.rate[KH] - bare.rate[KH], 12);
    expect(term('zt-gas').value[0]).toBeCloseTo(gas.rate[TH] - bare.rate[TH], 12);
    expect(term('zg-gas').value[1]).toBeCloseTo(gas.rate[GX + 1] - bare.rate[GX + 1], 12);
    // (An isotropic stress has no traceless part only against the metric it is isotropic in.)
    expect(term('za-gas').size).toBeGreaterThan(0);
    expect(gas.ham).toBeCloseTo(bare.ham - 16 * Math.PI * 0.01, 12);
    expect(bare.equations.flatMap((e) => e.terms).some((t) => t.id.endsWith('-gas'))).toBe(false);
  });

  it('a mirror image’s components take their signs', () => {
    expect(fieldSign(HXX + 1, [-1, 1, 1])).toBe(-1);
    expect(fieldSign(AXX + 3, [1, -1, 1])).toBe(1);
    expect(fieldSign(BX + 2, [1, 1, -1])).toBe(-1);
    expect(fieldSign(GX, [1, -1, 1])).toBe(1);
    expect(fieldSign(KH, [-1, -1, -1])).toBe(1);
  });
});
