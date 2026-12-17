import { describe, expect, it } from 'vitest';
import { defaultEosParams, makeEos } from '../../src/eos/eos';
import { defaultCoolingParams } from '../../src/cooling/cooling';
import { cellEquations as buildEquations, gravityAt, importance, rampColor, type TermInput } from '../../src/ui/terms';
import { texChecked } from './equation_tex';

/** The equations, each checked to draw in KaTeX as the readout draws it. */
const cellEquations = (...a: Parameters<typeof buildEquations>) => texChecked(buildEquations(...a));
import type { CellStencil } from '../../src/sim';

const eos = makeEos('ideal', { ...defaultEosParams(), gamma: 5 / 3 });
const DX = 0.1;

/** A stencil of the cells around the origin, from the primitive fields at each cell center. */
function stencil(rho: (x: number[]) => number, v: (x: number[]) => number[], p: (x: number[]) => number, ndim: 1 | 2 | 3 = 3, missing: number[] = []): CellStencil {
  const s: CellStencil = { u1: new Array(27).fill(null), u2: new Array(27).fill(null), g: [0, 0, 0] };
  for (let k = -1; k <= 1; k++) {
    for (let j = -1; j <= 1; j++) {
      for (let i = -1; i <= 1; i++) {
        const n = i + 1 + 3 * (j + 1) + 9 * (k + 1);
        if ((ndim === 2 && k !== 0) || missing.includes(n)) continue;
        const x = [i * DX, j * DX, k * DX];
        const r = rho(x);
        const u = v(x);
        const eint = eos.eintFromP(r, p(x));
        s.u1[n] = [r, r * u[0], r * u[1], r * u[2]];
        s.u2[n] = [eint + 0.5 * r * (u[0] ** 2 + u[1] ** 2 + u[2] ** 2), eint, 0, 0];
      }
    }
  }
  return s;
}

const input = (st: CellStencil, extra: Partial<TermInput> = {}): TermInput => ({
  ndim: 3, dx: DX, stencil: st, pos: [0, 0, 0], eos, gext: [0, 0, 0], masses: [], cooling: 'off', coolParams: defaultCoolingParams(), calm: 0, ...extra,
});

const eq = (x: TermInput, id: string) => cellEquations(x)!.find((e) => e.id === id)!;
const termOf = (x: TermInput, eqId: string, id: string) => eq(x, eqId).terms.find((t) => t.id === id);

describe('equation terms of the query readout', () => {
  it('gas at rest under uniform pressure: every term is zero', () => {
    const x = input(stencil(() => 1, () => [0, 0, 0], () => 1));
    for (const e of cellEquations(x)!) {
      expect(e.largest).toBe(0);
      expect(e.netSize).toBe(0);
    }
  });

  it('a uniform flow carries nothing in or out', () => {
    const x = input(stencil(() => 2, () => [0.3, -0.2, 0.1], () => 1));
    expect(termOf(x, 'mass', 'mass-flux')!.size).toBeLessThan(1e-12);
    expect(termOf(x, 'momentum', 'mom-flux')!.size).toBeLessThan(1e-12);
    expect(termOf(x, 'energy', 'energy-flux')!.size).toBeLessThan(1e-12);
  });

  it('a diverging flow empties the cell at rho div v', () => {
    const x = input(stencil(() => 1, (r) => [r[0], 2 * r[1], 0], () => 1));
    expect(termOf(x, 'mass', 'mass-flux')!.value[0]).toBeCloseTo(-3, 10);
  });

  it('hydrostatic balance: pressure gradient and gravity cancel, both large', () => {
    const g = 2;
    const x = input(stencil(() => 1, () => [0, 0, 0], (r) => 10 - g * r[2]), { gext: [0, 0, -g] });
    const m = eq(x, 'momentum');
    expect(termOf(x, 'momentum', 'pressure')!.value[2]).toBeCloseTo(g, 10);
    expect(termOf(x, 'momentum', 'gravity')!.value[2]).toBeCloseTo(-g, 10);
    expect(m.largest).toBeCloseTo(g, 10);
    expect(m.netSize).toBeLessThan(1e-10);
  });

  it('a missing neighbor gives a one-sided difference', () => {
    // Slot 14 is the neighbor at +x.
    const x = input(stencil(() => 1, () => [0, 0, 0], (r) => 1 + 3 * r[0], 3, [14]));
    expect(termOf(x, 'momentum', 'pressure')!.value[0]).toBeCloseTo(-3, 10);
  });

  it('2D: no z neighbors and no z component', () => {
    const x = input(stencil(() => 1, (r) => [r[0], r[1], 0], () => 1, 2), { ndim: 2 });
    expect(termOf(x, 'mass', 'mass-flux')!.value[0]).toBeCloseTo(-2, 10);
  });

  it('a point mass pulls at G M / (r^2 + soft^2)^(3/2) r', () => {
    const x = input(stencil(() => 1, () => [0, 0, 0], () => 1), { pos: [3, 0, 4], masses: [{ gm: 50, pos: [0, 0, 0], soft: 0 }] });
    const g = gravityAt(x);
    expect(Math.hypot(...g)).toBeCloseTo(2, 10);
    expect(g[0] / g[2]).toBeCloseTo(0.75, 10);
    expect(g[2]).toBeLessThan(0);
  });

  it('terms that are off are left out; damping and cooling appear when on', () => {
    const plain = input(stencil(() => 1, () => [1, 0, 0], () => 1));
    expect(eq(plain, 'momentum').terms.map((t) => t.id)).toEqual(['mom-flux', 'pressure']);
    const on = input(stencil(() => 1, () => [1, 0, 0], () => 1), { calm: 0.5, cooling: 'power', coolParams: { ...defaultCoolingParams(), rate: 1, alpha: 0.5 } });
    expect(termOf(on, 'momentum', 'calm')!.value[0]).toBeCloseTo(-0.5, 12);
    expect(termOf(on, 'energy', 'calm-e')!.value[0]).toBeCloseTo(-0.5, 12);
    expect(termOf(on, 'energy', 'cooling')!.value[0]).toBeLessThan(0);
  });

  it('a barotropic gas has no energy equation', () => {
    const baro = makeEos('barotropic', defaultEosParams());
    const x = input(stencil(() => 1, () => [0, 0, 0], () => 1), { eos: baro });
    expect(cellEquations(x)!.map((e) => e.id)).toEqual(['mass', 'momentum']);
  });

  it('MHD: a uniform field exerts no force; a field-line bend gives tension', () => {
    const uniform = stencil(() => 1, () => [0, 0, 0], () => 1);
    uniform.b = uniform.u1.map((u) => (u ? [1, 0.5, 0] : null));
    const x = input(uniform);
    expect(termOf(x, 'momentum', 'lorentz')!.size).toBeLessThan(1e-12);
    // B = (1, b0 x, 0): curl B x B = (B . grad) B - grad(B^2 / 2) = (-b0^2 x, b0, 0); at x = 0, (0, b0, 0).
    const b0 = 0.3;
    const bent = stencil(() => 1, () => [0, 0, 0], () => 1);
    bent.b = bent.u1.map((u, n) => (u ? [1, b0 * ((n % 3) - 1) * DX, 0] : null));
    const f = termOf(input(bent), 'momentum', 'lorentz')!.value;
    expect(f[0]).toBeCloseTo(0, 12);
    expect(f[1]).toBeCloseTo(b0, 12);
  });

  it('MHD: induction of a field compressed by a converging flow', () => {
    // v = (-x, 0, 0), B = (0, 1, 0): dB_y/dt = -d(v_x B_y)/dx = 1.
    const st = stencil(() => 1, (r) => [-r[0], 0, 0], () => 1);
    st.b = st.u1.map((u) => (u ? [0, 1, 0] : null));
    const x = input(st, { resistivity: 0.1 });
    const ind = eq(x, 'induction');
    expect(ind.terms.find((t) => t.id === 'induction')!.value[1]).toBeCloseTo(1, 10);
    // A uniform field does not diffuse.
    expect(ind.terms.find((t) => t.id === 'resistive')!.size).toBe(0);
  });

  it('MHD: energy has the magnetic tension work; no induction equation without a field', () => {
    const st = stencil(() => 1, () => [0, 0, 0], () => 1);
    st.b = st.u1.map((u) => (u ? [1, 0, 0] : null));
    expect(eq(input(st), 'energy').terms.map((t) => t.id)).toContain('mag-work');
    expect(cellEquations(input(stencil(() => 1, () => [0, 0, 0], () => 1)))!.map((e) => e.id)).not.toContain('induction');
  });

  it('burning heats the gas at the rate it read', () => {
    const st = stencil(() => 1, () => [0, 0, 0], () => 1);
    st.heat = 4.5;
    expect(termOf(input(st), 'energy', 'burn')!.value[0]).toBe(4.5);
  });

  it('radiation: force kappa_R rho F / c, heating c kappa_P rho (E - a T^4)', () => {
    const st = stencil(() => 2, () => [0.5, 0, 0], () => 1);
    st.rad = st.u1.map((u) => (u ? [3, 0.6, 0, 0] : null));
    const radiation = { c: 10, chat: 10, localC: false, a: 0.01, opacity: () => ({ planck: 0.2, rosseland: 0.5 }) };
    const x = input(st, { radiation });
    const T = eos.temperature(2, st.u2[13]![1]);
    expect(termOf(x, 'momentum', 'rad-force')!.value[0]).toBeCloseTo((0.5 * 2 * 0.6) / 10, 12);
    expect(termOf(x, 'energy', 'rad-heat')!.value[0]).toBeCloseTo(10 * 0.2 * 2 * (3 - 0.01 * T ** 4), 10);
    expect(termOf(x, 'energy', 'rad-work')!.value[0]).toBeCloseTo(0.5 * 0.06, 12);
  });

  it('float32 round-off counts as zero: radiation in equilibrium, a rounded pressure', () => {
    const st = stencil(() => 2, () => [0, 0, 0], () => 1);
    const T = eos.temperature(2, st.u2[13]![1]);
    st.rad = st.u1.map((u) => (u ? [0.01 * T ** 4 * (1 + 3e-7), 0, 0, 0] : null));
    const radiation = { c: 1e4, chat: 1e4, localC: false, a: 0.01, opacity: () => ({ planck: 1e3, rosseland: 1e3 }) };
    expect(termOf(input(st, { radiation }), 'energy', 'rad-heat')!.value[0]).toBe(0);
    const rounded = stencil(() => 1, () => [0, 0, 0], (r) => Math.fround(1 + 1e-8 * r[0]));
    expect(termOf(input(rounded), 'momentum', 'pressure')!.size).toBe(0);
  });

  it('radiation equations: streaming, exchange and drag slowed by r, advection not', () => {
    // E_r = 1 + x, F = (0.2 x, 0, 0), gas moving at 0.5 along x: div(E v) = 0.5, div F = 0.2.
    const st = stencil(() => 2, () => [0.5, 0, 0], () => 1);
    st.rad = st.u1.map((u, n) => (u ? [1 + ((n % 3) - 1) * DX, 0.2 * ((n % 3) - 1) * DX, 0, 0] : null));
    const radiation = { c: 10, chat: 2.5, localC: false, a: 0, opacity: () => ({ planck: 0.3, rosseland: 0.4 }) };
    const x = input(st, { radiation });
    const e = eq(x, 'rad-energy');
    const t = (id: string) => e.terms.find((q) => q.id === id)!.value[0];
    expect(t('rad-e-advect')).toBeCloseTo(-0.5, 10);
    expect(t('rad-e-flux')).toBeCloseTo(-0.25 * 0.2, 10);
    // a = 0: the gas emits nothing; r c kP rho E is absorbed.
    expect(t('rad-e-exchange')).toBeCloseTo(-0.25 * 10 * 0.3 * 2 * 1, 10);
    // Drag on the flux at the cell (F = 0 there) is zero; F's advection is -0.5 * 0.2.
    const f = eq(x, 'rad-flux');
    expect(f.terms.find((q) => q.id === 'rad-f-drag')!.size).toBe(0);
    expect(f.terms.find((q) => q.id === 'rad-f-advect')!.value[0]).toBeCloseTo(-0.1, 10);
    // Isotropic radiation (F = 0 at the cell): P = E / 3, so -r c^2 dP/dx = -0.25 * 100 / 3.
    expect(f.terms.find((q) => q.id === 'rad-f-pressure')!.value[0]).toBeCloseTo((-0.25 * 100) / 3, 3);
  });

  it('species: carried with the gas, and burned at the rates given', () => {
    const st = stencil(() => 1, (r) => [r[0], 0, 0], () => 1);
    st.species = st.u1.map((u) => (u ? [0.7, 0.3] : null));
    const x = input(st, { species: { names: ['fuel', 'ash'], burnRates: () => [-0.2, 0.2] } });
    const sp = cellEquations(x)!.filter((e) => e.id === 'species');
    expect(sp.map((e) => e.name)).toEqual(['fuel', 'ash']);
    // div(rho X v) = X div v = X for v = (x, 0, 0).
    expect(sp[0].terms.find((t) => t.id === 'sp-flux')!.value[0]).toBeCloseTo(-0.7, 10);
    expect(sp[1].terms.find((t) => t.id === 'sp-burn')!.value[0]).toBe(0.2);
    // Without a burn, no burning term.
    const plain = cellEquations(input(st, { species: { names: ['fuel', 'ash'] } }))!.filter((e) => e.id === 'species');
    expect(plain[0].terms.map((t) => t.id)).toEqual(['sp-flux']);
  });

  it('MHD resistivity: the energy flux eta (B . lap B + J^2)', () => {
    // B = (0, x, 0): J = (0, 0, 1), lap B = 0, so the term is eta.
    const st = stencil(() => 1, () => [0, 0, 0], () => 1);
    st.b = st.u1.map((u, n) => (u ? [0, ((n % 3) - 1) * DX, 0] : null));
    expect(termOf(input(st, { resistivity: 0.3 }), 'energy', 'ohm')!.value[0]).toBeCloseTo(0.3, 10);
    expect(termOf(input(st), 'energy', 'ohm')).toBeUndefined();
  });

  it('rotating frame: Coriolis -2 rho Omega x v, centrifugal, and the work of the latter', () => {
    const st = stencil(() => 2, () => [1, 0, 0], () => 1);
    const frame = { omega: [0, 0, 0.5], centrifugal: true, omegaDot: 0, accel: [0, 0, 0] };
    const x = input(st, { pos: [3, 0, 0], frame });
    // -2 rho Omega x v = -2 * 2 * (0, 0.5, 0) for v = x-hat.
    const cor = termOf(x, 'momentum', 'coriolis')!.value;
    expect(cor[0]).toBeCloseTo(0, 12);
    expect(cor[1]).toBeCloseTo(-2, 12);
    expect(cor[2]).toBeCloseTo(0, 12);
    // -Omega x (Omega x x) = Omega^2 x outward: 0.25 * 3, times rho 2.
    expect(termOf(x, 'momentum', 'centrifugal')!.value[0]).toBeCloseTo(1.5, 12);
    expect(termOf(x, 'energy', 'frame-work')!.value[0]).toBeCloseTo(1.5, 12);
    expect(termOf(input(st), 'momentum', 'coriolis')).toBeUndefined();
  });

  it('sources add gas at their velocity; sinks take a share of everything', () => {
    const st = stencil(() => 2, () => [1, 0, 0], () => 1);
    const x = input(st, { sources: [{ w: 0.5, rate: 4, decay: 0, vel: [0, 3, 0] }, { w: 1, rate: 0, decay: 0.1, vel: [0, 0, 0] }], sinkRate: 0.2 });
    expect(termOf(x, 'mass', 'mass-source')!.value[0]).toBeCloseTo(2, 12);
    expect(termOf(x, 'mass', 'mass-sink')!.value[0]).toBeCloseTo(-0.3 * 2, 12);
    expect(termOf(x, 'momentum', 'mom-source')!.value).toEqual([0, 6, 0]);
    expect(termOf(x, 'momentum', 'mom-sink')!.value[0]).toBeCloseTo(-0.6, 12);
    // A sink takes E at its rate: k (rho v^2 / 2 + rho e).
    const E = st.u2[13]![0];
    expect(termOf(x, 'energy', 'e-sink')!.value[0]).toBeCloseTo(-0.3 * E, 10);
  });

  it('damping zone: relaxes toward its target at its rate', () => {
    const st = stencil(() => 2, () => [1, 0, 0], () => 1);
    st.damp = { rate: 0.5, rho: 3, vel: [0, 0, 0], p: 1 };
    const x = input(st);
    expect(termOf(x, 'mass', 'mass-damp')!.value[0]).toBeCloseTo(0.5, 12);
    // rate ((rho_t - rho) v + rho (v_t - v)) = 0.5 (1 - 2) along x.
    expect(termOf(x, 'momentum', 'mom-damp')!.value[0]).toBeCloseTo(-0.5, 12);
  });

  it('expansion: Hubble drag on the momentum, and -H (rho v^2 + 3 P) on the energy', () => {
    const st = stencil(() => 2, () => [1, 0, 0], () => 1);
    const x = input(st, { hubble: 0.1 });
    expect(termOf(x, 'momentum', 'hubble')!.value[0]).toBeCloseTo(-0.2, 12);
    expect(termOf(x, 'energy', 'hubble-e')!.value[0]).toBeCloseTo(-0.1 * (2 + 3), 12);
  });

  it('importance runs over six decades below the largest term', () => {
    expect(importance(1, 1)).toBe(1);
    expect(importance(1e-3, 1)).toBeCloseTo(0.5, 12);
    expect(importance(1e-9, 1)).toBe(0);
    expect(importance(0, 1)).toBe(0);
    expect(importance(1, 0)).toBe(0);
    expect(rampColor(0)).toBe('rgb(74, 81, 98)');
    expect(rampColor(1)).toBe('rgb(255, 224, 102)');
  });
});

describe('equation terms on a spherical (r, theta) grid', () => {
  // Cells at r = 2 + i * 0.2 (uniform), theta = pi / 2 + j * 0.1, from primitives given as functions of (r, theta).
  const R0 = 2;
  const TH0 = Math.PI / 2 - 0.4;
  const geo = { r: [R0 - 0.2, R0, R0 + 0.2] as [number, number, number], theta: [TH0 - 0.1, TH0, TH0 + 0.1] as [number, number, number] };
  function sph(rho: (r: number, t: number) => number, v: (r: number, t: number) => number[], p: (r: number, t: number) => number): CellStencil {
    const s: CellStencil = { u1: new Array(27).fill(null), u2: new Array(27).fill(null), g: [0, 0, 0] };
    for (let j = -1; j <= 1; j++) {
      for (let i = -1; i <= 1; i++) {
        const n = i + 1 + 3 * (j + 1) + 9;
        const [r, t] = [geo.r[i + 1], geo.theta[j + 1]];
        const [d, u] = [rho(r, t), v(r, t)];
        const eint = eos.eintFromP(d, p(r, t));
        s.u1[n] = [d, d * u[0], d * u[1], d * u[2]];
        s.u2[n] = [eint + 0.5 * d * (u[0] ** 2 + u[1] ** 2 + u[2] ** 2), eint, 0, 0];
      }
    }
    return s;
  }
  const sphInput = (st: CellStencil) => input(st, { ndim: 2, sph: geo, dx: 0.2 });

  it('a flow rho v_r = C / r^2 carries nothing in or out', () => {
    const x = sphInput(sph(() => 1, (r) => [3 / (r * r), 0, 0], () => 1));
    expect(termOf(x, 'mass', 'mass-flux')!.size).toBeLessThan(1e-9);
  });

  it('a uniform expansion v = r / 2 empties the cell at 3 rho / 2', () => {
    // div (r r_hat / 2) = 3 / 2 exactly: r^2 F_r = r^3 / 2 is differenced over the uneven radii.
    const x = sphInput(sph(() => 2, (r) => [r / 2, 0, 0], () => 1));
    expect(termOf(x, 'mass', 'mass-flux')!.value[0]).toBeCloseTo(-3, 1);
  });

  it('the pressure gradient is d P / d r along r and (1 / r) d P / d theta along theta', () => {
    const x = sphInput(sph(() => 1, () => [0, 0, 0], (r, t) => 5 + 2 * r + 3 * t));
    const [fr, ft, fp] = termOf(x, 'momentum', 'pressure')!.value;
    expect(fr).toBeCloseTo(-2, 8);
    expect(ft).toBeCloseTo(-3 / R0, 8);
    expect(fp).toBeCloseTo(0, 12);
  });

  it('swirl v_phi: the centrifugal push rho v^2 / r on r and rho v^2 cot(theta) / r on theta', () => {
    const w = 0.7;
    const x = sphInput(sph(() => 2, () => [0, 0, w], () => 1));
    const f = termOf(x, 'momentum', 'mom-flux')!.value;
    expect(f[0]).toBeCloseTo((2 * w * w) / R0, 12);
    expect(f[1]).toBeCloseTo((2 * w * w * Math.cos(TH0)) / Math.sin(TH0) / R0, 12);
    expect(Math.abs(f[2])).toBeLessThan(1e-12);
  });

  it('a 1D run takes no theta derivatives: radial terms alone', () => {
    const st = sph(() => 1, () => [0, 0, 0], (r) => 5 + 2 * r);
    for (const n of [0, 1, 2, 3, 5, 6, 7, 8, 9, 10, 11, 12, 15, 16, 17, 18, 19, 20, 21, 22, 23, 24, 25, 26]) {
      st.u1[n] = null;
      st.u2[n] = null;
    }
    st.u1[12] = sph(() => 1, () => [0, 0, 0], (r) => 5 + 2 * r).u1[12];
    st.u2[12] = sph(() => 1, () => [0, 0, 0], (r) => 5 + 2 * r).u2[12];
    const one = input(st, { ndim: 1, sph: { r: geo.r, theta: [Math.PI / 2, Math.PI / 2, Math.PI / 2] }, dx: 0.2 });
    expect(termOf(one, 'momentum', 'pressure')!.value[0]).toBeCloseTo(-2, 8);
    expect(termOf(one, 'momentum', 'pressure')!.value[1]).toBeCloseTo(0, 12);
  });
});

describe('equation terms on an axisymmetric (R, z) grid', () => {
  // Cells at R = 2 + i * 0.2 and z = j * 0.2: primitives as functions of (R, z).
  const R = [1.8, 2, 2.2] as [number, number, number];
  function cylStencil(rho: (r: number, z: number) => number, v: (r: number, z: number) => number[], p: (r: number, z: number) => number): CellStencil {
    const s: CellStencil = { u1: new Array(27).fill(null), u2: new Array(27).fill(null), g: [0, 0, 0] };
    for (let j = -1; j <= 1; j++) {
      for (let i = -1; i <= 1; i++) {
        const n = i + 1 + 3 * (j + 1) + 9;
        const [d, u] = [rho(R[i + 1], j * 0.2), v(R[i + 1], j * 0.2)];
        const eint = eos.eintFromP(d, p(R[i + 1], j * 0.2));
        s.u1[n] = [d, d * u[0], d * u[1], d * u[2]];
        s.u2[n] = [eint + 0.5 * d * (u[0] ** 2 + u[1] ** 2 + u[2] ** 2), eint, 0, 0];
      }
    }
    return s;
  }
  const cylInput = (st: CellStencil) => input(st, { ndim: 2, cyl: { R }, dx: 0.2, pos: [2, 0, 0] });

  it('a flow rho v_R = C / R carries nothing in or out', () => {
    const x = cylInput(cylStencil(() => 1, (r) => [3 / r, 0, 0], () => 1));
    expect(termOf(x, 'mass', 'mass-flux')!.size).toBeLessThan(1e-9);
  });

  it('a uniform expansion v_R = R / 2 with v_z = z empties the cell at 2 rho', () => {
    // div = (1 / R) d(R^2 / 2) / dR + 1 = 2.
    const x = cylInput(cylStencil(() => 1, (r, z) => [r / 2, z, 0], () => 1));
    expect(termOf(x, 'mass', 'mass-flux')!.value[0]).toBeCloseTo(-2, 1);
  });

  it('swirl v_phi pushes outward at rho v^2 / R; a pressure gradient is d P / d R and d P / d z', () => {
    const w = 0.7;
    const f = termOf(cylInput(cylStencil(() => 2, () => [0, 0, w], () => 1)), 'momentum', 'mom-flux')!.value;
    expect(f[0]).toBeCloseTo((2 * w * w) / 2, 12);
    expect(Math.abs(f[1]) + Math.abs(f[2])).toBeLessThan(1e-12);
    const g = termOf(cylInput(cylStencil(() => 1, () => [0, 0, 0], (r, z) => 5 + 2 * r + 3 * z)), 'momentum', 'pressure')!.value;
    expect(g[0]).toBeCloseTo(-2, 8);
    expect(g[1]).toBeCloseTo(-3, 8);
  });
});
