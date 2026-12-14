// The equations the query readout shows for a cell of a relativistic run, with the size of each
// term there (ui/terms.ts has the Newtonian ones and what a term's size means).
//
// Special relativity (docs/numerics.md section 29) and gas on a metric (section 31): the state
// is D = sqrt(-g) rho u^t, S_i = sqrt(-g) T^t_i and E = -sqrt(-g) (T^t_t + rho u^t) (tau in flat
// space), and
//
//   d_t D   = -d_j (D V^j)
//   d_t S_i = -d_j (S_i V^j) - d_i (sqrt(-g) p) + (1/2) sqrt(-g) T^{mu nu} d_i g_{mu nu}
//   d_t E   = -d_j [(E + sqrt(-g) p) V^j] - (1/2) sqrt(-g) T^{mu nu} d_t g_{mu nu}
//
// with V^j = u^j / u^t = alpha v^j - beta^j the velocity through the grid. With a field the
// stress b^2 u u + b^2 / 2 - b b and its energy flux come as terms of their own. The fluxes are
// formed in float64 from each neighbor's primitives on its own metric (ui/rel_cell.ts), and
// differenced as the Newtonian terms are.
import { coolRate } from '../cooling/cooling';
import { metricLow, metricRate, relPrim, relState, type RelState, type StoredMetric } from './rel_cell';
import type { MetricAt, V3 } from '../reference/gr_metric';
import { bold, brack, CURL, derivAlong, diff, DIV, dt, equation, frac, mi, mn, mo, paren, row, slot, sub, sup, term, type Equation, type TermInput } from './terms';

export interface RelInput {
  /** the gas's adiabatic index */
  gamma: number;
  /** the metric of each slot of the stencil (flat space: FLAT_METRIC in each); null where it is not known */
  metric: (StoredMetric | null)[];
  /** a black hole's closed form in each slot, for the recovery with a field */
  ks?: (MetricAt | null)[] | null;
  /** the metric is not flat space's */
  curved: boolean;
  /** sqrt(-g) = 1 everywhere (flat space, Kerr-Schild coordinates) */
  unit: boolean;
  /** the metric's numbers are float64 (a closed form), not the float32 of stored textures */
  exact: boolean;
  /** a metric that changes in time: the rate of its stored fields at the cell */
  rate?: StoredMetric | null;
}

interface Cell extends RelState {
  /** D X of each species (empty without) */
  rx: number[];
}

const cross = (a: readonly number[], b: readonly number[]): V3 => [a[1] * b[2] - a[2] * b[1], a[2] * b[0] - a[0] * b[2], a[0] * b[1] - a[1] * b[0]];
const msqrt = (s: string) => `<msqrt>${s}</msqrt>`;

/** The stencil's cells as gas on their metric; null where there is none (no cell, a solid one, no gas). */
export function relCells(x: TermInput, r: RelInput): (Cell | null)[] {
  const s = x.stencil;
  return s.u1.map((u1, i) => {
    const u2 = s.u2[i];
    const m = r.metric[i];
    if (!u1 || !u2 || !m || u2[3] > 0.5) return null;
    // (A cell held inside the excised sphere stores its gas without a field: u2.w = -1.)
    const b = u2[3] === -1 ? null : s.b?.[i];
    const q = relPrim(u1, u2, m, r.gamma, b ? [b[0], b[1], b[2]] : null, r.ks?.[i] ?? null);
    if (!q || !(q.rho > 0)) return null;
    return { ...relState(q, m, r.gamma), rx: s.species?.[i] ?? [] };
  });
}

/** The cell's equations and their terms on its metric; null for a solid cell or one without gas. */
export function relEquations(x: TermInput, r: RelInput): Equation[] | null {
  const c = relCells(x, r);
  const z = c[13];
  if (!z) return null;
  const axes = x.ndim;
  const cyl = x.cyl ?? null;
  const sph = x.sph ?? null;
  const [r0, th0] = sph ? [sph.r[1], sph.theta[1]] : [0, 0];
  const cot0 = sph ? Math.cos(th0) / Math.sin(th0) : 0;
  type Use = (q: Cell) => boolean;
  const d1 = (f: (q: Cell) => number, a: number, usable?: Use) => derivAlong<Cell>(c, a, f, [-x.dx, 0, x.dx], usable);
  // The divergence of a flux whose component along axis a is flux(q, a): the grid's, as ui/terms.ts has it.
  const sdiv = (flux: (q: Cell, a: number) => number, k: number, l: number, usable?: Use) => {
    let s = derivAlong<Cell>(c, 0, (q, o) => sph!.r[o + 1] ** k * flux(q, 0), sph!.r, usable) / r0 ** k;
    if (axes > 1) s += derivAlong<Cell>(c, 1, (q, o) => Math.sin(sph!.theta[o + 1]) ** l * flux(q, 1), sph!.theta, usable) / (r0 * Math.sin(th0) ** l);
    return s;
  };
  const cdiv = (flux: (q: Cell, a: number) => number, k: number, usable?: Use) => {
    let s = derivAlong<Cell>(c, 0, (q, o) => cyl!.R[o + 1] ** k * flux(q, 0), cyl!.R, usable) / cyl!.R[1] ** k;
    if (axes > 1) s += d1((q) => flux(q, 1), 1, usable);
    return s;
  };
  const div = (flux: (q: Cell, a: number) => number, usable?: Use) => {
    if (cyl) return cdiv(flux, 1, usable);
    if (sph) return sdiv(flux, 2, 1, usable);
    let s = 0;
    for (let a = 0; a < axes; a++) s += d1((q) => flux(q, a), a, usable);
    return s;
  };
  // The divergence of a tensor T^a_b (the flux along a of the momentum's component b), with the
  // curvature terms of the grid's coordinates. Along phi of an (R, z) run the form that keeps
  // the angular momentum (its lever arm in the flux), which on a hole's metric holds that
  // component's source too.
  const tdiv = (T: (q: Cell, a: number, b: number) => number, b: number, usable?: Use) => {
    if (cyl) return b === 0 ? cdiv((q, a) => T(q, a, 0), 1, usable) - T(z, 2, 2) / cyl.R[1] : cdiv((q, a) => T(q, a, b), b === 2 ? 2 : 1, usable);
    if (sph) {
      if (b === 0) return sdiv((q, a) => T(q, a, 0), 2, 1, usable) - (T(z, 1, 1) + T(z, 2, 2)) / r0;
      if (b === 1) return sdiv((q, a) => T(q, a, 1), 3, 1, usable) - (cot0 * T(z, 2, 2)) / r0;
      return sdiv((q, a) => T(q, a, 2), 3, 2, usable);
    }
    return div((q, a) => T(q, a, b), usable);
  };
  const grad = (f: (q: Cell) => number, a: number) => {
    if (a >= axes) return 0;
    if (cyl && a === 0) return derivAlong<Cell>(c, 0, f, cyl.R);
    if (sph) return derivAlong<Cell>(c, a, f, a === 0 ? sph.r : sph.theta) / (a === 0 ? 1 : r0);
    return d1(f, a);
  };
  const vec = (f: (a: number) => number) => [0, 1, 2].map(f);
  const withB: Use = (q) => !!q.B;
  const mhd = !!z.B;

  // The metric's pull: (1/2) sqrt(-g) T^{mu nu} d_i g_{mu nu}, the metric differenced over the
  // cells beside this one (one-sided where a neighbor's is not known).
  const gOf = r.metric.map((m) => (m ? metricLow(m) : null));
  const sub2 = r.exact ? (a: number, b: number) => a - b : diff;
  const dg = (a: number): number[][] | null => {
    if (a >= axes || (cyl && a === 2)) return null;
    const lo = [0, 0, 0];
    const hi = [0, 0, 0];
    lo[a] = -1;
    hi[a] = 1;
    const m = gOf[slot(lo)];
    const p = gOf[slot(hi)];
    const o = gOf[13]!;
    const [A, B, h] = m && p ? [p, m, 2 * x.dx] : p ? [p, o, x.dx] : m ? [o, m, x.dx] : [o, o, 1];
    return A.map((rowA, i) => rowA.map((v, j) => sub2(v, B[i][j]) / h));
  };
  const contract = (d: number[][] | null) => (d ? 0.5 * z.T.reduce((s, rowT, i) => s + rowT.reduce((t, v, j) => t + v * d[i][j], 0), 0) : 0);
  const pull = r.curved ? vec((a) => contract(dg(a))) : null;
  const rate = r.curved && r.rate ? -contract(metricRate(r.metric[13]!, r.rate)) : null;

  // Cooling, in the gas's own frame: the heat dq a unit of proper volume gains in a unit of
  // proper time takes the 4-momentum dq u_mu (hydro/cooling.wgsl sr_cooling).
  const T = x.eos.temperature(z.rho, z.p / (r.gamma - 1));
  const heat = x.cooling !== 'off' ? coolRate(x.cooling, x.coolParams, z.rho, T) : 0;

  // The symbols: flat space's are the lab frame's; on a metric the velocity through the grid.
  const V = bold(r.curved ? 'V' : 'v');
  const Bf = bold('B');
  const D = mi('D');
  const S = bold('S');
  const E = mi(r.curved ? 'E' : 'τ');
  const P = r.unit ? mi('P') : row(msqrt(row(mo('−'), mi('g'))), mi('P'));
  const rootG = r.unit ? '' : msqrt(row(mo('−'), mi('g')));
  const Tmn = sup(mi('T'), row(mi('μ'), mi('ν')));
  const gmn = sub(mi('g'), row(mi('μ'), mi('ν')));
  const half = frac(mn('1'), mn('2'));
  const out: Equation[] = [];

  out.push(equation('mass', dt(D), [term('mass-flux', row(mo('−'), DIV, paren(D, V)), 'rest mass carried in or out', [-div((q, a) => q.D * q.V[a])])]));

  out.push(
    equation('momentum', dt(S), [
      term('mom-flux', row(mo('−'), DIV, paren(S, V)), mhd ? 'the gas’s momentum carried in or out' : 'momentum carried in or out', vec((b) => -tdiv((q, a, d) => q.S[d] * q.V[a], b))),
      term('pressure', row(mo('−'), mo('∇'), P), 'gas pressure gradient', vec((a) => -grad((q) => q.P, a))),
      mhd
        ? term('lorentz', row(mo('−'), DIV, sub(bold('T'), mi('B'))), 'magnetic force (the field’s momentum, tension and pressure)', vec((b) => -tdiv((q, a, d) => q.stress![a][d], b, withB)))
        : null,
      pull ? term('gravity', row(mo('+'), half, rootG, Tmn, mo('∇'), gmn), 'gravity: the pull of the curved spacetime', pull) : null,
      x.cooling !== 'off' ? term('cool-mom', row(mo('+'), paren(mi('Γ'), mo('−'), mi('Λ')), bold('u')), 'momentum of the heat gained or radiated', vec((a) => z.sg * heat * z.ul[a])) : null,
    ]),
  );

  out.push(
    equation('energy', dt(E), [
      term('energy-flux', row(mo('−'), DIV, brack(paren(E, mo('+'), P), V)), mhd ? 'the gas’s energy carried in or out, and pressure work' : 'energy carried in or out, and pressure work', [-div((q, a) => (q.E + q.P) * q.V[a])]),
      mhd ? term('mag-work', row(mo('−'), DIV, sub(bold('F'), mi('B'))), 'energy the field carries (its own, and the Poynting flux)', [-div((q, a) => q.poynting[a], withB)]) : null,
      rate !== null ? term('metric-rate', row(mo('−'), half, rootG, Tmn, sub(mo('∂'), mi('t')), gmn), 'the metric changing in time', [rate]) : null,
      x.cooling !== 'off' ? term('cooling', row(mo('+'), paren(mi('Γ'), mo('−'), mi('Λ')), paren(mo('−'), sub(mi('u'), mi('t')))), 'heating less cooling, in the gas’s frame', [z.sg * heat * -z.ult]) : null,
    ]),
  );

  if (mhd && !cyl && !sph) {
    // d_t B = curl(V x B): the field carried by the velocity through the grid.
    const e = (q: Cell) => cross(q.V, q.B!);
    const d = (b: number, a: number) => (a < axes ? d1((q) => e(q)[b], a, withB) : 0);
    out.push(equation('induction', dt(Bf), [term('induction', row(mo('+'), CURL, paren(V, mo('×'), Bf)), 'field carried, stretched and compressed by the flow', [d(2, 1) - d(1, 2), d(0, 2) - d(2, 0), d(1, 0) - d(0, 1)])]));
  }

  // The species ride on D.
  if (x.species && z.rx.length) {
    z.rx.forEach((v, i) => {
      const carried = -div((q, a) => (q.rx[i] ?? 0) * q.V[a]);
      if (!(v / z.D > 1e-6) && carried === 0) return;
      const eq = equation('species', dt(row(D, sub(mi('X'), mi('i')))), [term('sp-flux', row(mo('−'), DIV, paren(D, sub(mi('X'), mi('i')), V)), 'carried with the gas', [carried])]);
      out.push({ ...eq, name: x.species!.names[i] ?? `species ${i + 1}` });
    });
  }
  return out;
}

/** What the equations' symbols stand for, for the note under them. */
export function relNote(r: RelInput, mhd: boolean): string {
  const field = mhd ? ' The field adds its own momentum and energy to S and the energy: T_B = b²uu + b²/2 − bb is its stress and F_B its energy flux, b the field in the gas’s frame.' : '';
  if (!r.curved) return `D = ρW, S = ρhW²v and τ = ρhW² − P − D are the rest mass, momentum and energy (less the rest mass) per unit volume as the grid’s frame counts them: W is the Lorentz factor, h = 1 + ε + P/ρ.${field}`;
  return `D = √−g ρuᵗ, Sᵢ = √−g Tᵗᵢ and E = −√−g (Tᵗₜ + ρuᵗ) are the rest mass, the momentum and the energy at infinity (less the rest mass) in a unit of the grid’s volume${r.unit ? ' (√−g = 1 in these coordinates)' : ''}. V = αv − β is the gas’s velocity through the grid: v is what the slicing’s observers see, α the lapse, β the shift.${field}`;
}
