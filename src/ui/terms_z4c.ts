// The query readout's equations of an evolving metric: the Z4c system with the moving-puncture
// gauge (docs/numerics.md), each right-hand side split into the terms it is the sum of. The
// arithmetic is the reference's (reference/z4c_kernel.ts `cell`, in float64, whose pieces this
// file reads back and whose sums it must match: tests/unit/terms_z4c.test.ts), run on the
// metric's own cells about the queried one (gr/about.ts), with the gas's terms as the shaders
// add them (gr/z4c_matter.wgsl).
import * as K from '../reference/z4c_kernel';
import { ABOUT_CELLS, ABOUT_REACH, ABOUT_SIDE, type MetricAbout } from '../gr/about';
import { dt, equation, frac, mi, mn, mo, paren, row, sub, sup, term, type Equation, type Term } from './terms';

/** What gas weighs in the metric's equations at the cell, as the slicing's observers see it: energy density, momentum density S_i, stress S_ij (xx, xy, xz, yy, yz, zz). */
export interface Z4cMatter {
  rho: number;
  S: readonly number[];
  Sij: readonly number[];
}

export interface Z4cCell {
  equations: Equation[];
  /** chi, K = K^ + 2 Theta, Theta, and the Hamiltonian constraint (with the gas's energy) at the cell */
  chi: number;
  K: number;
  theta: number;
  ham: number;
  /** the whole rate of each of the 22 fields (dissipation and gas included), as the terms sum to */
  rate: Float64Array;
}

const SYM = [0, 1, 2, 1, 3, 4, 2, 4, 5];
const over = (a: string, b: string) => `<mover>${a}<mo>${b}</mo></mover>`;
const til = (s: string) => over(mi(s), '~');
const hat = (s: string) => over(mi(s), '^');
const text = (s: string) => `<mtext>${s}</mtext>`;
const ij = row(mi('i'), mi('j'));
const subsup = (a: string, b: string, c: string) => `<msubsup>${a}${b}${c}</msubsup>`;
const AL = mi('α');
const BE = mi('β');
const CHI = mi('χ');
const TH = mi('Θ');
const NAB = mo('∇');
const PART = mo('∂');
const PI = mi('π');
const adv = (q: string) => row(mo('+'), BE, mo('·'), NAB, q);
const DISS = row(mo('+'), text('diss.'));
const TF = (s: string) => sup(row(mo('['), s, mo(']')), text('TF'));

/** The equations of the metric at the middle cell of `x`, and a few of its numbers there. */
export function z4cEquations(x: MetricAbout, matter: Z4cMatter | null = null): Z4cCell {
  const grid: K.Grid = { nx: 1, ny: 1, nz: 1, dx: x.dx, x0: 0, y0: 0, z0: 0, bc: new Int32Array(6) };
  const N = K.strides(grid);
  const side = 1 + 2 * K.NG;
  const off = K.NG - ABOUT_REACH;
  const u = new Float64Array(K.NF * N);
  for (let p = 0; p < ABOUT_CELLS; p++) {
    const at = (p % ABOUT_SIDE) + off + side * ((Math.floor(p / ABOUT_SIDE) % ABOUT_SIDE) + off + side * (Math.floor(p / (ABOUT_SIDE * ABOUT_SIDE)) + off));
    for (let f = 0; f < K.NF; f++) u[f * N + at] = x.u[f * ABOUT_CELLS + p];
  }
  const idx = K.NG + side * (K.NG + side * K.NG);
  const p: K.Params = { ...x.params, order: 4, upwind: 0, koOrder: 4 };
  K.cell(u, N, idx, x.dx, p);
  const { D1, D2, ADV, G, GU, A, AM, AUP, GAM, GD, RIC, DDA } = K;
  const c = (f: number) => u[f * N + idx];
  const strides = [1, side, side * side];
  // Kreiss-Oliger dissipation, as the rate adds it (z4c_kernel.ts rate).
  const ko = (f: number) => {
    const b = f * N + idx;
    let d = 0;
    for (const s of strides) d += u[b + 2 * s] + u[b - 2 * s] - 4 * (u[b + s] + u[b - s]) + 6 * u[b];
    return (-p.sigma / (16 * x.dx)) * d;
  };
  const chi = 1 + c(K.CHI);
  const al = 1 + c(K.AL);
  const Kh = c(K.KH);
  const Th = c(K.TH);
  const Kt = Kh + 2 * Th;
  const z4 = p.z4 === 1;
  const k1 = z4 ? p.kappa1 : 0;
  let Rsc = 0;
  let lapal = 0;
  let AA = 0;
  let trR = 0;
  let trD = 0;
  for (let q = 0; q < 9; q++) {
    trR += GU[q] * RIC[q];
    trD += GU[q] * DDA[q];
    AA += A[q] * AUP[q];
  }
  Rsc = chi * trR;
  lapal = chi * trD;
  const divb = D1[K.BX * 3] + D1[(K.BX + 1) * 3 + 1] + D1[(K.BX + 2) * 3 + 2];
  const pa = Math.PI * al;
  // The gas: S = gamma^ij S_ij = chi gamma~^ij S_ij.
  const Sij = matter ? Array.from({ length: 9 }, (_, q) => matter.Sij[SYM[q]]) : null;
  const trS = Sij ? chi * Sij.reduce((s, v, q) => s + GU[q] * v, 0) : 0;

  const scalar = (f: number) => [f];
  const vec = (f: (i: number) => number) => [0, 1, 2].map(f);
  const ten = (f: (i: number, j: number) => number) => Array.from({ length: 9 }, (_, q) => f(Math.floor(q / 3), q % 3));
  const T = (id: string, math: string, label: string, value: number[]): Term => term(id, math, label, value);
  const CARRIED = 'carried by the shift';
  const DISSL = 'numerical dissipation (Kreiss-Oliger)';
  const eqs: Equation[] = [];

  // The lapse.
  if (p.slicing !== 0) {
    eqs.push(equation('z-lapse', dt(AL), [
      T('zl-slice', p.slicing === 2 ? row(mo('−'), mn('2'), AL, hat('K')) : row(mo('−'), sup(AL, mn('2')), hat('K')), p.slicing === 2 ? 'the slicing (1+log): the lapse falls where space is closing in' : 'the slicing (harmonic)', scalar(p.slicing === 2 ? -2 * al * Kh : -al * al * Kh)),
      T('zl-adv', adv(AL), CARRIED, scalar(ADV[K.AL])),
      T('zl-ko', DISS, DISSL, scalar(ko(K.AL))),
    ]));
  }
  // The shift.
  if (p.shift === 1) {
    eqs.push(equation('z-shift', dt(sup(BE, mi('i'))), [
      T('zs-gamma', row(mo('+'), frac(mn('3'), mn('4')), sup(til('Γ'), mi('i'))), 'the Gamma driver: the shift follows the conformal connection', vec((i) => 0.75 * c(K.GX + i))),
      T('zs-damp', row(mo('−'), mi('η'), sup(BE, mi('i'))), 'the shift’s damping', vec((i) => -p.eta * c(K.BX + i))),
      T('zs-adv', adv(sup(BE, mi('i'))), CARRIED, vec((i) => ADV[K.BX + i])),
      T('zs-ko', DISS, DISSL, vec((i) => ko(K.BX + i))),
    ]));
  }
  // The conformal factor.
  eqs.push(equation('z-chi', dt(CHI), [
    T('zc-k', row(mo('+'), frac(mn('2'), mn('3')), CHI, AL, mi('K')), 'space closing in (K > 0) or opening out', scalar((2 / 3) * chi * al * Kt)),
    T('zc-div', row(mo('−'), frac(mn('2'), mn('3')), CHI, NAB, mo('·'), BE), 'the shift spreading the coordinates', scalar(-(2 / 3) * chi * divb)),
    T('zc-adv', adv(CHI), CARRIED, scalar(ADV[K.CHI])),
    T('zc-ko', DISS, DISSL, scalar(ko(K.CHI))),
  ]));
  // The conformal metric.
  const stretch = (X: Float64Array, i: number, j: number) => {
    let s = -(2 / 3) * X[i * 3 + j] * divb;
    for (let k = 0; k < 3; k++) s += X[i * 3 + k] * D1[(K.BX + k) * 3 + j] + X[k * 3 + j] * D1[(K.BX + k) * 3 + i];
    return s;
  };
  const stretchMath = (q: string) => row(mo('+'), mn('2'), sub(q, row(mi('k'), mo('('), mi('i'))), sub(PART, row(mi('j'), mo(')'))), sup(BE, mi('k')), mo('−'), frac(mn('2'), mn('3')), sub(q, ij), NAB, mo('·'), BE);
  const GT = til('γ');
  const AT = til('A');
  eqs.push(equation('z-metric', dt(sub(GT, ij)), [
    T('zm-a', row(mo('−'), mn('2'), AL, sub(AT, ij)), 'the extrinsic curvature: space being sheared', ten((i, j) => -2 * al * A[i * 3 + j])),
    T('zm-stretch', stretchMath(GT), 'the shift stretching the coordinates', ten((i, j) => stretch(G, i, j))),
    T('zm-adv', adv(sub(GT, ij)), CARRIED, ten((i, j) => ADV[K.HXX + SYM[i * 3 + j]])),
    T('zm-ko', DISS, DISSL, ten((i, j) => ko(K.HXX + SYM[i * 3 + j]))),
  ]));
  // The mean curvature.
  const KH = hat('K');
  const A2 = row(sub(AT, ij), sup(AT, ij));
  eqs.push(equation('z-K', dt(KH), [
    T('zk-lap', row(mo('−'), sup(mi('D'), mn('2')), AL), 'the lapse’s Laplacian: gravity’s pull on the slicing', scalar(-lapal)),
    T('zk-kk', row(mo('+'), AL, paren(A2, mo('+'), frac(mn('1'), mn('3')), sup(mi('K'), mn('2')))), 'the extrinsic curvature squared', scalar(al * (AA + (Kt * Kt) / 3))),
    matter ? T('zk-gas', row(mo('+'), mn('4'), PI, AL, paren(mi('ρ'), mo('+'), mi('S'))), 'the gas’s energy and pressure', scalar(4 * pa * (trS + matter.rho))) : null,
    z4 ? T('zk-damp', row(mo('+'), AL, sub(mi('κ'), mn('1')), paren(mn('1'), mo('−'), sub(mi('κ'), mn('2'))), TH), 'the constraints’ damping', scalar(al * k1 * (1 - p.kappa2) * Th)) : null,
    T('zk-adv', adv(KH), CARRIED, scalar(ADV[K.KH])),
    T('zk-ko', DISS, DISSL, scalar(ko(K.KH))),
  ]));
  // Theta.
  if (z4) {
    eqs.push(equation('z-theta', dt(TH), [
      T('zt-r', row(mo('+'), frac(mn('1'), mn('2')), AL, mi('R')), 'the curvature of space', scalar(0.5 * al * Rsc)),
      T('zt-kk', row(mo('+'), frac(mn('1'), mn('2')), AL, paren(frac(mn('2'), mn('3')), sup(mi('K'), mn('2')), mo('−'), A2)), 'the extrinsic curvature squared', scalar(0.5 * al * ((2 / 3) * Kt * Kt - AA))),
      matter ? T('zt-gas', row(mo('−'), mn('8'), PI, AL, mi('ρ')), 'the gas’s energy', scalar(-8 * pa * matter.rho)) : null,
      T('zt-damp', row(mo('−'), AL, sub(mi('κ'), mn('1')), paren(mn('2'), mo('+'), sub(mi('κ'), mn('2'))), TH), 'the constraints’ damping', scalar(-al * k1 * (2 + p.kappa2) * Th)),
      T('zt-adv', adv(TH), CARRIED, scalar(ADV[K.TH])),
      T('zt-ko', DISS, DISSL, scalar(ko(K.TH))),
    ]));
  }
  // The traceless extrinsic curvature.
  const tf = (X: (q: number) => number) => {
    let tr = 0;
    for (let q = 0; q < 9; q++) tr += GU[q] * X(q);
    return (i: number, j: number) => X(i * 3 + j) - (G[i * 3 + j] * tr) / 3;
  };
  const ricTf = tf((q) => RIC[q]);
  const ddaTf = tf((q) => DDA[q]);
  const sTf = Sij ? tf((q) => Sij[q]) : null;
  eqs.push(equation('z-A', dt(sub(AT, ij)), [
    T('za-ric', row(mo('+'), CHI, AL, TF(sub(mi('R'), ij))), 'the curvature of space', ten((i, j) => chi * al * ricTf(i, j))),
    T('za-dda', row(mo('−'), CHI, TF(row(sub(mi('D'), mi('i')), sub(mi('D'), mi('j')), AL))), 'the lapse’s second derivatives: tides on the slicing', ten((i, j) => -chi * ddaTf(i, j))),
    T('za-kk', row(mo('+'), AL, paren(mi('K'), sub(AT, ij), mo('−'), mn('2'), sub(AT, row(mi('i'), mi('k'))), subsup(AT, mi('j'), mi('k')))), 'the extrinsic curvature on itself', ten((i, j) => {
      let aa = 0;
      for (let k = 0; k < 3; k++) aa += A[i * 3 + k] * AM[k * 3 + j];
      return al * (Kt * A[i * 3 + j] - 2 * aa);
    })),
    sTf ? T('za-gas', row(mo('−'), mn('8'), PI, AL, CHI, TF(sub(mi('S'), ij))), 'the gas’s stress', ten((i, j) => -8 * pa * chi * sTf(i, j))) : null,
    T('za-stretch', stretchMath(AT), 'the shift stretching the coordinates', ten((i, j) => stretch(A, i, j))),
    T('za-adv', adv(sub(AT, ij)), CARRIED, ten((i, j) => ADV[K.AXX + SYM[i * 3 + j]])),
    T('za-ko', DISS, DISSL, ten((i, j) => ko(K.AXX + SYM[i * 3 + j]))),
  ]));
  // The conformal connection.
  const GAMT = til('Γ');
  const up = (s: string, a: string) => sup(s, a);
  const lapseTerm = vec((i) => {
    let s = 0;
    for (let j = 0; j < 3; j++) s -= 2 * AUP[i * 3 + j] * D1[K.AL * 3 + j];
    return s;
  });
  const curvTerm = vec((i) => {
    let s = 0;
    for (let j = 0; j < 3; j++) {
      s += 2 * al * (-1.5 * AUP[i * 3 + j] * (D1[K.CHI * 3 + j] / chi) - (GU[i * 3 + j] * (2 * D1[K.KH * 3 + j] + D1[K.TH * 3 + j])) / 3);
      for (let k = 0; k < 3; k++) s += 2 * al * GAM[i * 9 + j * 3 + k] * AUP[j * 3 + k];
    }
    return s;
  });
  const shiftTerm = vec((i) => {
    let s = (2 / 3) * GD[i] * divb;
    for (let j = 0; j < 3; j++) {
      let ddiv = 0;
      for (let k = 0; k < 3; k++) {
        s += GU[j * 3 + k] * D2[(K.BX + i) * 9 + j * 3 + k];
        ddiv += D2[(K.BX + k) * 9 + j * 3 + k];
      }
      s += (GU[i * 3 + j] * ddiv) / 3 - GD[j] * D1[(K.BX + i) * 3 + j];
    }
    return s;
  });
  const jk = row(mi('j'), mi('k'));
  eqs.push(equation('z-gamma', dt(up(GAMT, mi('i'))), [
    T('zg-lapse', row(mo('−'), mn('2'), up(AT, ij), sub(PART, mi('j')), AL), 'the lapse’s gradient on the extrinsic curvature', lapseTerm),
    T('zg-curv', row(mo('+'), mn('2'), AL, paren(subsup(GAMT, jk, mi('i')), up(AT, jk), mo('−'), frac(mn('3'), mn('2')), up(AT, ij), sub(PART, mi('j')), mi('ln'), CHI, mo('−'), frac(mn('2'), mn('3')), up(GT, ij), sub(PART, mi('j')), paren(KH, mo('+'), frac(mn('1'), mn('2')), TH))), 'the extrinsic curvature’s divergence', curvTerm),
    matter ? T('zg-gas', row(mo('−'), mn('16'), PI, AL, up(GT, ij), sub(mi('S'), mi('j'))), 'the gas’s momentum', vec((i) => -16 * pa * (GU[i * 3] * matter.S[0] + GU[i * 3 + 1] * matter.S[1] + GU[i * 3 + 2] * matter.S[2]))) : null,
    T('zg-shift', row(mo('+'), up(GT, jk), sub(PART, mi('j')), sub(PART, mi('k')), up(BE, mi('i')), mo('+'), frac(mn('1'), mn('3')), up(GT, ij), sub(PART, mi('j')), NAB, mo('·'), BE, mo('+'), mo('…')), 'the shift’s second derivatives and stretching', shiftTerm),
    z4 ? T('zg-damp', row(mo('−'), mn('2'), AL, sub(mi('κ'), mn('1')), paren(up(GAMT, mi('i')), mo('−'), subsup(GAMT, mi('d'), mi('i')))), 'the constraints’ damping', vec((i) => -2 * al * k1 * (c(K.GX + i) - GD[i]))) : null,
    T('zg-adv', adv(up(GAMT, mi('i'))), CARRIED, vec((i) => ADV[K.GX + i])),
    T('zg-ko', DISS, DISSL, vec((i) => ko(K.GX + i))),
  ]));

  // The whole rate: the kernel's, the dissipation and the gas's terms.
  const rate = new Float64Array(K.NF);
  for (let f = 0; f < K.NF; f++) rate[f] = K.OUT[f] + ko(f);
  if (matter && Sij && sTf) {
    rate[K.KH] += 4 * pa * (trS + matter.rho);
    if (z4) rate[K.TH] -= 8 * pa * matter.rho;
    for (let i = 0; i < 3; i++) {
      for (let j = i; j < 3; j++) rate[K.AXX + SYM[i * 3 + j]] += -8 * pa * chi * sTf(i, j);
      rate[K.GX + i] += -16 * pa * (GU[i * 3] * matter.S[0] + GU[i * 3 + 1] * matter.S[1] + GU[i * 3 + 2] * matter.S[2]);
    }
  }
  return { equations: eqs, chi, K: Kt, theta: Th, ham: K.CON[0] - (matter ? 16 * Math.PI * matter.rho : 0), rate };
}

/** The note under the metric's equations. */
export function z4cNote(x: MetricAbout, gas: boolean): string {
  return `The metric’s equations (Z4c with the moving-puncture gauge), from the metric’s own cells here (${Number(x.dx.toPrecision(3))} across): α is the lapse, β the shift, χ the conformal factor, γ̃ the conformal metric of space, K̂ = K − 2Θ the mean curvature, Ã the rest of the extrinsic curvature, Γ̃ the conformal connection (Γ̃_d: the metric’s own) and Θ what the constraints leave. R and D are the curvature and the derivative of space, TF the part without a trace${gas ? ', ρ, S_i and S_ij the gas’s energy, momentum and stress as the slicing’s observers see them (S their trace)' : ''}; “diss.” is the dissipation that keeps the grid’s noise down.`;
}
