import { describe, expect, it } from 'vitest';
import { defaultEosParams, makeEos } from '../../src/eos/eos';
import { defaultCoolingParams } from '../../src/cooling/cooling';
import type { TermInput } from '../../src/ui/terms';
import { relEquations as buildEquations, type RelInput } from '../../src/ui/terms_rel';
import { texChecked } from './equation_tex';

/** The equations, each checked to draw in KaTeX as the readout draws it. */
const relEquations = (...a: Parameters<typeof buildEquations>) => texChecked(buildEquations(...a));
import { FLAT_METRIC, holeMetric, relPrim, relState, type StoredMetric } from '../../src/ui/rel_cell';
import { clipSegment, decodeProfileLines, profileMirrorFold } from '../../src/ui/profile';
import type { CellStencil } from '../../src/sim';

const GAMMA = 5 / 3;
const eos = makeEos('ideal', { ...defaultEosParams(), gamma: GAMMA });
const DX = 1e-3;

/** A stencil about the origin: each cell's stored state and metric from its place. */
function stencil(cell: (x: number[]) => { u1: number[]; u2: number[]; m: StoredMetric }): { st: CellStencil; metric: StoredMetric[] } {
  const st: CellStencil = { u1: new Array(27).fill(null), u2: new Array(27).fill(null), g: [0, 0, 0] };
  const metric: StoredMetric[] = [];
  for (let n = 0; n < 27; n++) {
    const c = cell([(n % 3) - 1, (Math.floor(n / 3) % 3) - 1, Math.floor(n / 9) - 1].map((o) => o * DX));
    st.u1[n] = c.u1;
    st.u2[n] = c.u2;
    metric[n] = c.m;
  }
  return { st, metric };
}

const input = (st: CellStencil): TermInput => ({
  ndim: 3, dx: DX, stencil: st, pos: [0, 0, 0], eos, gext: [0, 0, 0], masses: [], cooling: 'off', coolParams: defaultCoolingParams(), calm: 0,
});

describe('the query readout of a relativistic cell', () => {
  it('flat space: the gas comes back from (D, S, tau), and a uniform flow has no terms', () => {
    const [rho, p, v] = [2, 0.7, [0.6, -0.3, 0.2]];
    const W = 1 / Math.sqrt(1 - v.reduce((s, c) => s + c * c, 0));
    const e = p / (GAMMA - 1);
    const w = rho + e + p;
    const u1 = [rho * W, ...v.map((c) => w * W * W * c)];
    const u2 = [w * W * W - p - rho * W, e, 0, 0];
    const q = relPrim(u1, u2, FLAT_METRIC, GAMMA)!;
    expect(q.rho).toBeCloseTo(rho, 12);
    expect(q.p).toBeCloseTo(p, 12);
    const s = relState(q, FLAT_METRIC, GAMMA);
    expect(s.W).toBeCloseTo(W, 12);
    s.v.forEach((c, a) => expect(c).toBeCloseTo(v[a], 12));
    const { st, metric } = stencil(() => ({ u1, u2, m: FLAT_METRIC }));
    const rel: RelInput = { gamma: GAMMA, metric, curved: false, unit: true, exact: true };
    const eqs = relEquations(input(st), rel)!;
    expect(eqs.map((q2) => q2.id)).toEqual(['mass', 'momentum', 'energy']);
    for (const q2 of eqs) for (const t of q2.terms) expect(t.size).toBeLessThan(1e-9);
  });

  it('a spinning hole: the stored state of a moving gas gives the gas back, with a unit 4-velocity', () => {
    const m = holeMetric({ mass: 1, spin: 0.5 }, [6, 2, 1], false).stored;
    const prim = { rho: 0.3, p: 0.02, u: [0.4, -0.2, 0.1] as [number, number, number], B: null };
    const s = relState(prim, m, GAMMA);
    expect(s.ut * s.ult + s.ui.reduce((a, c, i) => a + c * s.ul[i], 0)).toBeCloseTo(-1, 10);
    // (The grid's velocity is alpha v - beta.)
    s.V.forEach((c, a) => expect(c).toBeCloseTo(s.alpha * s.v[a] - m.beta[a], 10));
    const q = relPrim([s.D, ...s.S], [s.E, prim.p / (GAMMA - 1), 0, 0], m, GAMMA)!;
    expect(q.rho).toBeCloseTo(prim.rho, 10);
    q.u.forEach((c, a) => expect(c).toBeCloseTo(prim.u[a], 10));
  });

  it('gas held up against a lapse that changes: the pressure gradient balances the metric’s pull', () => {
    const [rho, p0, a0, g] = [1, 0.2, 0.8, 0.3];
    const w0 = rho + p0 / (GAMMA - 1) + p0;
    const { st, metric } = stencil((x) => {
      const alpha = a0 + g * x[0];
      // Static balance: dp/dx = -(rho h) dln(alpha)/dx.
      const p = p0 - ((w0 * g) / a0) * x[0];
      const e = p / (GAMMA - 1);
      return { u1: [rho, 0, 0, 0], u2: [alpha * (rho + e) - rho, e, 0, 0], m: { alpha1: alpha - 1, beta: [0, 0, 0], gamma: [0, 0, 0, 0, 0, 0] } };
    });
    const eqs = relEquations(input(st), { gamma: GAMMA, metric, curved: true, unit: false, exact: true })!;
    const mom = eqs.find((q) => q.id === 'momentum')!;
    expect(mom.largest).toBeGreaterThan(0.1);
    expect(mom.netSize / mom.largest).toBeLessThan(1e-3);
    expect(eqs.find((q) => q.id === 'mass')!.largest).toBeLessThan(1e-9);
  });
});

describe('profile lines of a mirrored run', () => {
  it('may cross a plane of symmetry, and are sampled where the run computes', () => {
    expect(clipSegment([-0.5, 0.2, 0.1], [0.5, 0.2, 0.1], 3, [-1, -1, -1])).toEqual([[-0.5, 0.2, 0.1], [0.5, 0.2, 0.1]]);
    expect(clipSegment([-0.5, 0.2, 0.1], [0.5, 0.2, 0.1], 3, [0, -1, -1])).toEqual([[0, 0.2, 0.1], [0.5, 0.2, 0.1]]);
    expect(clipSegment([-1.5, -0.2], [0.5, -0.2], 2, [-1, -1, 0])).toEqual([[-1, -0.2, 0], [0.5, -0.2, 0]]);
    expect(decodeProfileLines('-0.5,-0.2,0.1,0.5,0.2,0.1', 3, [-1, -1, -1])).toEqual([[[-0.5, -0.2, 0.1], [0.5, 0.2, 0.1]]]);
    expect(decodeProfileLines('-0.5,-0.2,0.1,0.5,0.2,0.1', 3)).toBeNull();
    const pts = new Float32Array([-0.5, -0.25, -0.125, 0, 0.5, 0.25, 0.125, 0]);
    profileMirrorFold(pts, [true, false, true]);
    expect([...pts]).toEqual([0.5, -0.25, 0.125, 0, 0.5, 0.25, 0.125, 0]);
  });
});
