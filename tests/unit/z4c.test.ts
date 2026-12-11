// An evolving metric, float64 reference (src/reference/z4c.ts; plans/evolving-metric.md stage 1).
import { describe, expect, it } from 'vitest';
import { AL, AXX, BX, CHI, GX, HXX, KH, NF, TH, Z4c, gaugeWave, isotropic, kerrSchild, linearWave, type Data, type Z4cConfig } from '../../src/reference/z4c';

const box = (n: number, dx: number, origin: [number, number, number], over: Partial<Z4cConfig> = {}): Z4cConfig => ({
  n: [n, n, n], dx, origin, edges: ['periodic', 'periodic', 'periodic', 'periodic', 'periodic', 'periodic'], ...over,
});

/** The largest |rate| of each field and each constraint over a small block of cells filled exactly, ghosts included. */
function rates(data: Data, dx: number, origin: [number, number, number], order: number) {
  const s = new Z4c(box(3, dx, origin, { params: { order, slicing: 0, shift: 0 } }));
  s.set(data, true);
  const rhs = new Float64Array(NF);
  const con = new Float64Array(8);
  for (let k = 0; k < 3; k++) for (let j = 0; j < 3; j++) for (let i = 0; i < 3; i++) {
    const c = s.cell(i, j, k);
    for (let f = 0; f < NF; f++) rhs[f] = Math.max(rhs[f], Math.abs(c.rhs[f]));
    for (let q = 0; q < 8; q++) con[q] = Math.max(con[q], Math.abs(c.con[q]));
  }
  return { rhs, con };
}

describe('Z4c right-hand side on exact stationary data', () => {
  // The same three cells' worth of space at two resolutions: centers differ, so compare the largest values.
  it('a hole at rest in isotropic coordinates: every rate and constraint vanishes at fourth order', () => {
    const a = rates(isotropic(1), 0.1, [3, 2, 1], 4);
    const b = rates(isotropic(1), 0.05, [3, 2, 1], 4);
    for (const f of [CHI, KH, TH, AXX, AXX + 1, AXX + 3, GX]) {
      expect(a.rhs[f]).toBeLessThan(1e-5);
      if (a.rhs[f] > 1e-12) expect(a.rhs[f] / b.rhs[f]).toBeGreaterThan(10);
    }
    expect(a.con[0]).toBeLessThan(1e-5);
    expect(a.con[0] / b.con[0]).toBeGreaterThan(10);
  });

  it.each([[0], [0.9]])('a Kerr-Schild hole of spin %f: the metric, curvature and Gamma rates and the constraints vanish at fourth order', (spin) => {
    const bh = { mass: 1, spin };
    const a = rates(kerrSchild(bh), 0.1, [3, 2, 1.5], 4);
    const b = rates(kerrSchild(bh), 0.05, [3, 2, 1.5], 4);
    for (let f = 0; f < AL; f++) {
      expect(a.rhs[f], `field ${f}`).toBeLessThan(2e-5);
      if (a.rhs[f] > 1e-10) expect(a.rhs[f] / b.rhs[f], `field ${f}`).toBeGreaterThan(10);
    }
    for (let q = 0; q < 7; q++) {
      expect(a.con[q], `constraint ${q}`).toBeLessThan(2e-5);
      if (a.con[q] > 1e-10) expect(a.con[q] / b.con[q], `constraint ${q}`).toBeGreaterThan(10);
    }
  });

  it('second-order differences converge at second order', () => {
    const bh = { mass: 1, spin: 0.5 };
    const a = rates(kerrSchild(bh), 0.1, [3, 2, 1.5], 2);
    const b = rates(kerrSchild(bh), 0.05, [3, 2, 1.5], 2);
    const r = a.rhs[AXX] / b.rhs[AXX];
    expect(r).toBeGreaterThan(3.5);
    expect(r).toBeLessThan(4.5);
  });
});

const P6 = ['periodic', 'periodic', 'periodic', 'periodic', 'periodic', 'periodic'] as const;

function waveError(kind: 'gauge' | 'linear', n: number, T: number, over: Partial<Z4cConfig> = {}) {
  const amp = kind === 'gauge' ? 0.01 : 1e-8;
  const mk = kind === 'gauge' ? gaugeWave : linearWave;
  const s = new Z4c({ n: [n, 3, 3], dx: 1 / n, origin: [0, 0, 0], edges: [...P6], ...over, params: { slicing: kind === 'gauge' ? 1 : 0, shift: 0, sigma: 0.02, ...over.params } });
  s.set(mk(amp, 1, 0));
  const steps = Math.round(T / (0.25 / n));
  for (let q = 0; q < steps; q++) s.step(T / steps);
  const ex = new Float64Array(NF);
  const f = kind === 'gauge' ? HXX : HXX + 3;
  let e = 0;
  for (let i = 0; i < n; i++) {
    ex.fill(0);
    mk(amp, 1, T)(s.position(i, 0, 0)[0], 0, 0, ex);
    e = Math.max(e, Math.abs(s.get(f, i, 1, 1) - ex[f]));
  }
  return { err: e / amp, sim: s };
}

describe('Z4c evolution', () => {
  it('the gauge wave moves at fourth order (harmonic slicing), with Z4c and with BSSN', () => {
    for (const z4 of [1, 0]) {
      const a = waveError('gauge', 20, 0.5, { params: { z4 } });
      const b = waveError('gauge', 40, 0.5, { params: { z4 } });
      expect(b.err).toBeLessThan(2e-4);
      expect(a.err / b.err).toBeGreaterThan(10);
    }
  });

  it('BSSN keeps Theta at zero', () => {
    const { sim } = waveError('gauge', 20, 0.1, { params: { z4: 0 } });
    expect(sim.norms().theta).toBe(0);
  });

  it('a plane gravitational wave of amplitude 1e-8 survives float32, because the fields are departures from flat space', () => {
    const a = waveError('linear', 32, 0.5);
    const b = waveError('linear', 32, 0.5, { float32: true });
    expect(a.err).toBeLessThan(2e-4);
    expect(Math.abs(b.err - a.err)).toBeLessThan(1e-5);
  });

  it('an octant with mirrors is the whole box', () => {
    const mk = (n: number, o: number, edges: Z4cConfig['edges']) => {
      const s = new Z4c({ n: [n, n, n], dx: 0.5, origin: [o, o, o], edges });
      s.set(isotropic(1));
      for (let q = 0; q < 2; q++) s.step(0.1);
      return s;
    };
    const oct = mk(6, 0, ['mirror', 'outgoing', 'mirror', 'outgoing', 'mirror', 'outgoing']);
    const all = mk(12, -3, ['outgoing', 'outgoing', 'outgoing', 'outgoing', 'outgoing', 'outgoing']);
    let d = 0;
    for (let f = 0; f < NF; f++) for (let k = 0; k < 6; k++) for (let j = 0; j < 6; j++) for (let i = 0; i < 6; i++) d = Math.max(d, Math.abs(oct.get(f, i, j, k) - all.get(f, i + 6, j + 6, k + 6)));
    expect(d).toBeLessThan(1e-12);
  });
});

describe('Z4c in float32', () => {
  it('the generated kernel rounds every operation: its rates are float32 numbers near the float64 ones', () => {
    const mk = (float32: boolean) => {
      const s = new Z4c(box(3, 0.1, [3, 2, 1.5], { float32, params: { slicing: 2, shift: 1 } }));
      s.set(kerrSchild({ mass: 1, spin: 0.9 }), true);
      return s.cell(1, 1, 1);
    };
    const a = mk(false);
    const b = mk(true);
    let worst = 0;
    for (let f = 0; f < NF; f++) {
      expect(Math.fround(b.rhs[f])).toBe(b.rhs[f]);
      worst = Math.max(worst, Math.abs(a.rhs[f] - b.rhs[f]));
    }
    // Rounding in a second difference: about 6e-8 of a field of 0.1 over dx^2, times a few terms.
    expect(worst).toBeGreaterThan(1e-8);
    expect(worst).toBeLessThan(1e-3);
  });

  it('the algebraic constraints are enforced in the departures', () => {
    const s = new Z4c(box(3, 0.1, [3, 2, 1.5], { float32: true }));
    s.set((x, y, z, out) => {
      for (let f = 0; f < NF; f++) out[f] = 1e-5 * Math.sin(7 * x + 3 * y + 5 * z + f);
    });
    const h = (q: number) => s.get(HXX + q, 1, 1, 1);
    const g = [1 + h(0), h(1), h(2), 1 + h(3), h(4), 1 + h(5)];
    const det = g[0] * (g[3] * g[5] - g[4] * g[4]) - g[1] * (g[1] * g[5] - g[4] * g[2]) + g[2] * (g[1] * g[4] - g[3] * g[2]);
    // To a few units of float32's rounding of the departures (1e-5 * 6e-8), not of one.
    expect(Math.abs(det - 1)).toBeLessThan(1e-11);
    expect(Math.abs(s.get(AXX, 1, 1, 1) + s.get(AXX + 3, 1, 1, 1) + s.get(AXX + 5, 1, 1, 1))).toBeLessThan(1e-9);
    expect(s.get(BX, 1, 1, 1)).not.toBe(0);
  });
});

describe('The Weyl tensor', () => {
  // Along a radius of a black hole of mass M the tidal field is -2M/R^3, across it M/R^3 (R the areal radius), and there is no magnetic part.
  const at: [number, number, number] = [3, 2, 1.5];
  const tides = (data: Data, areal: (r: number) => number, radial: (r: number) => number) => {
    const s = new Z4c(box(3, 0.05, at, { params: { slicing: 0, shift: 0 } }));
    s.set(data, true);
    const w = s.weyl(1, 1, 1);
    const [x, y, z] = s.position(1, 1, 1);
    const r = Math.hypot(x, y, z);
    const n = [x / r, y / r, z / r];
    const E = [[w[0], w[1], w[2]], [w[1], w[3], w[4]], [w[2], w[4], w[5]]];
    let err = 0;
    // E_ij = (M / R^3) (gamma_ij - 3 s_i s_j) with s the unit radial covector; gamma_ij = a delta_ij + b n_i n_j.
    const R = areal(r);
    const a = (R / r) ** 2;
    const grr = radial(r);
    for (let i = 0; i < 3; i++) for (let j = 0; j < 3; j++) {
      const gamma = a * (i === j ? 1 : 0) + (grr - a) * n[i] * n[j];
      err = Math.max(err, Math.abs(E[i][j] - (gamma - 3 * grr * n[i] * n[j]) / R ** 3));
    }
    return { err, mag: Math.max(...Array.from(w.subarray(6)).map(Math.abs)), scale: 1 / R ** 3 };
  };

  it('of a hole at rest in isotropic coordinates', () => {
    const t = tides(isotropic(1), (r) => r * (1 + 1 / (2 * r)) ** 2, (r) => (1 + 1 / (2 * r)) ** 4);
    expect(t.err).toBeLessThan(1e-4 * t.scale);
    expect(t.mag).toBeLessThan(1e-12);
  });

  it('of a hole in Kerr-Schild coordinates, where the slices are curved: the same tides, and still no magnetic part', () => {
    const t = tides(kerrSchild({ mass: 1, spin: 0 }), (r) => r, (r) => 1 + 2 / r);
    expect(t.err).toBeLessThan(1e-4 * t.scale);
    expect(t.mag).toBeLessThan(1e-4 * t.scale);
  });
});
