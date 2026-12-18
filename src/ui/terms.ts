// The equations the query readout shows for a cell, with the size of each term there.
//
// Each term is the rate it changes the cell's conserved state at (per unit volume per unit
// time), estimated from the cell and its neighbors (Simulation.probe with a stencil): the flux
// divergences, gradients and curls by centered differences of the cell-centered state (one
// sided where a neighbor is missing), the source terms from the cell itself. This is the
// equations' content, not the scheme's: the solver's own fluxes come from a Riemann solver on
// reconstructed faces, and near a shock or at a sharp contact the two can differ a lot. Each
// term's importance is its size against the largest term of its equation; a vector equation's
// terms are compared by their magnitudes.
//
// Magnetic fields are in units where the magnetic pressure is B^2 / 2 (mhd/common.wgsl), and the
// total energy E then includes B^2 / 2. Radiation's coupling to the gas is that of the M1 exchange
// (radiation/exchange.wgsl), whose reduced speed of light cancels from what the gas gains.
import type { CellStencil } from '../sim';
import type { Eos } from '../eos/eos';
import { coolRate, type CoolingKind, type CoolingParams } from '../cooling/cooling';
import { reduction } from '../radiation/radiation';

export interface TermMass {
  /** G M (code units) */
  gm: number;
  /** position, relative to the box center */
  pos: number[];
  /** Plummer softening length */
  soft: number;
}

export interface TermRadiation {
  /** the speed of light, its reduced value and the radiation constant (code units) */
  c: number;
  chat: number;
  a: number;
  /** whether the reduction is chosen per cell by its optical depth (SimConfig.radLocalC) */
  localC: boolean;
  /** Planck and Rosseland mean opacities per unit mass at (rho, T) */
  opacity: (rho: number, T: number) => { planck: number; rosseland: number };
}

/**
 * A spherical (r, theta) run's geometry at the cell (docs/numerics.md section 22): the vector
 * components are (v_r, v_theta, v_phi), and the derivatives take the metric. The centers of the
 * cell and of its neighbors along each axis, at offsets -1, 0, +1 (a 1D run's theta is pi / 2).
 */
export interface TermSphere {
  r: [number, number, number];
  theta: [number, number, number];
}

/**
 * An axisymmetric (R, z) run's geometry at the cell: the vector components are (v_R, v_z, v_phi).
 * The cylindrical radius of the cell and of its neighbors along R, at offsets -1, 0, +1.
 */
export interface TermCylinder {
  R: [number, number, number];
}

export interface TermInput {
  ndim: 1 | 2 | 3;
  /** an axisymmetric run's geometry (its magnetic terms are left out) */
  cyl?: TermCylinder | null;
  /** a spherical run's geometry; without it the grid is Cartesian */
  sph?: TermSphere | null;
  dx: number;
  stencil: CellStencil;
  /** cell center, relative to the box center */
  pos: number[];
  eos: Eos;
  /** uniform external acceleration */
  gext: number[];
  /** the point masses that pull on the gas */
  masses: TermMass[];
  cooling: CoolingKind;
  coolParams: CoolingParams;
  /** start-up damping's rate now (0 when it is off or over) */
  calm: number;
  /** MHD: the magnetic diffusivity (0 for ideal MHD); the field itself is the stencil's b */
  resistivity?: number;
  /** radiation transport's constants; the radiation itself is the stencil's rad */
  radiation?: TermRadiation | null;
  /** species: their names, and the rate burning changes each one's rho X at a cell (null: nothing burns there) */
  species?: { names: readonly string[]; burnRates?: ((rho: number, T: number, X: number[]) => number[] | null) | null } | null;
  /** the equation of state of a cell of mass fractions X, where the species set it */
  eosAt?: ((X: number[]) => Eos) | null;
  /**
   * A rotating or accelerating frame: its angular velocity (Coriolis; centrifugal too where
   * `centrifugal`), the rate a frame that follows a binary turns faster at (Euler force), the
   * frame's own acceleration (following the masses or the gas), and a shearing box's tidal force.
   */
  frame?: { omega: number[]; centrifugal: boolean; omegaDot: number; accel: number[]; shear?: { omega: number; q: number; stratified: boolean } | null } | null;
  /** the sources and sinks of the tools at the cell: each one's weight there (hydro/sources.wgsl) */
  sources?: { w: number; rate: number; decay: number; vel: number[] }[];
  /** the point masses' sinks: the fraction of the gas they take per unit time at the cell (gravity/bh.wgsl sink_fraction) */
  sinkRate?: number;
  /** comoving coordinates: the expansion rate adot / a (per unit code time) */
  hubble?: number;
}

export interface Term {
  id: string;
  /** the term in TeX, with its sign */
  math: string;
  /** what it is, in words */
  label: string;
  /** its value: a scalar's rate, or a vector's components */
  value: number[];
  /** its size: |value| */
  size: number;
}

export interface Equation {
  id: 'mass' | 'momentum' | 'energy' | 'induction' | 'species' | 'rad-energy' | 'rad-flux'
    // (an evolving metric's: ui/terms_z4c.ts)
    | 'z-lapse' | 'z-shift' | 'z-chi' | 'z-metric' | 'z-K' | 'z-theta' | 'z-A' | 'z-gamma';
  /** the species an equation of the species is for */
  name?: string;
  /** left-hand side in TeX */
  lhs: string;
  terms: Term[];
  /** the sum of the terms (vector for momentum and induction) and its size */
  net: number[];
  netSize: number;
  /** the largest term's size */
  largest: number;
}

// The equations are TeX, drawn by KaTeX (ui/readout_view.ts), built from these pieces: a symbol
// is given as it reads (ρ, ∇, ×) and written as its TeX command.
const TEX: Record<string, string> = {
  'α': '\\alpha', 'β': '\\beta', 'Γ': '\\Gamma', 'ε': '\\varepsilon', 'η': '\\eta', 'Θ': '\\Theta', 'κ': '\\kappa', 'Λ': '\\Lambda',
  'μ': '\\mu', 'ν': '\\nu', 'π': '\\pi', 'ρ': '\\rho', 'Φ': '\\Phi', 'χ': '\\chi', 'Ω': '\\Omega',
  '−': '-', '·': '\\cdot', '×': '\\times', '∇': '\\nabla', '∂': '\\partial', '…': '\\ldots',
  'Ẋ': '\\dot{X}', 'Ω̇': '\\dot{\\Omega}', '[': '[', ']': ']', '(': '(', ')': ')', '+': '+',
};
const GREEK = /^[Ͱ-Ͽ]$/;
const tex = (s: string) => TEX[s] ?? s.replace(/[\\{}%#&_^$~]/g, (c) => `\\${c}`);
/** a variable: one letter in italics, a word upright */
export const mi = (s: string) => (TEX[s] ? TEX[s] : [...s].length > 1 ? `\\mathrm{${tex(s)}}` : tex(s));
export const mo = (s: string) => tex(s);
export const mn = (s: string) => s;
export const bold = (s: string) => (GREEK.test(s) ? `\\boldsymbol{${mi(s)}}` : `\\mathbf{${tex(s)}}`);
export const sub = (a: string, b: string) => `{${a}}_{${b}}`;
export const sup = (a: string, b: string) => `{${a}}^{${b}}`;
export const frac = (a: string, b: string) => `\\frac{${a}}{${b}}`;
/** pieces one after another (no group: a sign keeps its spacing as an operator) */
export const row = (...a: string[]) => a.join(' ');
export const paren = (...a: string[]) => `\\left( ${row(...a)} \\right)`;
export const brack = (...a: string[]) => `\\left[ ${row(...a)} \\right]`;
/** The equation's first term without its leading plus: = curl(v x B), not = + curl(v x B). */
const firstTerm = (math: string) => math.replace(/^\+\s*/, '');
/**
 * An equation's term as the readout draws it: in \htmlData, which marks it for its color and the
 * hover. A term after the first starts with its sign: the {} before it keeps the sign an
 * operator, spaced as one, inside the term's group.
 */
export const termTex = (e: Equation, i: number) => `\\htmlData{term=${e.terms[i].id}}{${i === 0 ? firstTerm(e.terms[i].math) : `{} ${e.terms[i].math}`}}`;
/** An equation's left side and its equals sign, in \htmlClass{lhs} (drawn a little larger). */
export const lhsTex = (e: Equation) => `\\htmlClass{lhs}{${e.lhs}} =`;
/** KaTeX's options for the equations: the two HTML commands above, and nothing else, trusted. */
export const EQUATION_KATEX = {
  throwOnError: false,
  strict: 'ignore',
  output: 'html',
  trust: (ctx: { command?: string }) => ctx.command === '\\htmlData' || ctx.command === '\\htmlClass',
} as const;

export const DIV = row(mo('∇'), mo('·'));
export const CURL = row(mo('∇'), mo('×'));
const V = bold('v');
const B = bold('B');
const RHO = mi('ρ');
export const dt = (q: string) => row(frac(row(mo('∂'), q), row(mo('∂'), mi('t'))));

interface Prim {
  rho: number;
  v: [number, number, number];
  p: number;
  E: number;
  /** cell-centered field (zero without MHD), and whether it is known */
  b: [number, number, number];
  hasB: boolean;
  /** rho X of each species (empty without species) */
  rx: number[];
  /** radiation (E, Fx, Fy, Fz), zero without */
  rad: number[];
  hasRad: boolean;
}

function prims(s: CellStencil, x: TermInput): (Prim | null)[] {
  return s.u1.map((u1, i) => {
    const u2 = s.u2[i];
    if (!u1 || !u2 || u2[3] > 0.5 || !(u1[0] > 0)) return null;
    const rho = u1[0];
    const b = s.b?.[i];
    const rx = s.species?.[i] ?? [];
    const eos = x.eosAt && rx.length ? x.eosAt(rx.map((r) => r / rho)) : x.eos;
    const rad = s.rad?.[i];
    return {
      rho, v: [u1[1] / rho, u1[2] / rho, u1[3] / rho], p: eos.pressure(rho, u2[1]), E: u2[0],
      b: b ? [b[0], b[1], b[2]] : [0, 0, 0], hasB: !!b, rx, rad: rad ?? [0, 0, 0, 0], hasRad: !!rad,
    };
  });
}

/** Levermore's Eddington factor chi(f) of the M1 closure (radiation/common.wgsl rad_chi). */
function eddingtonChi(f: number): number {
  const g = Math.min(1, Math.max(0, f));
  return (3 + 4 * g * g) / (5 + 2 * Math.sqrt(Math.max(4 - 3 * g * g, 0)));
}

/** The radiation pressure tensor's component P_ab = D_ab E of a cell's (E, F) (rad_eddington_row). */
function radPressure(rad: number[], c: number, a: number, b: number): number {
  const E = rad[0];
  if (!(E > 0)) return 0;
  const f = [rad[1], rad[2], rad[3]].map((v) => v / (c * E));
  const m = Math.hypot(...f);
  const chi = eddingtonChi(m);
  const n = m > 0 ? f.map((v) => v / m) : [0, 0, 0];
  return E * (0.5 * (3 * chi - 1) * n[a] * n[b] + (a === b ? 0.5 * (1 - chi) : 0));
}

/**
 * The state is float32: a difference below the round-off of what it subtracts is noise, and
 * counts as zero. Otherwise a term that is zero in exact arithmetic (a uniform flow's flux
 * divergence, radiation in equilibrium with the gas) can be the largest of its equation.
 */
const ROUNDOFF = 1e-5;
export const diff = (a: number, b: number): number => (Math.abs(a - b) <= ROUNDOFF * (Math.abs(a) + Math.abs(b)) ? 0 : a - b);

export const slot = (o: number[]) => o[0] + 1 + 3 * (o[1] + 1) + 9 * (o[2] + 1);

/**
 * d f / dx along axis a at the center: centered, one-sided where a neighbor is missing, else 0.
 * Cells for which `usable` is false count as missing.
 */
function deriv(c: (Prim | null)[], f: (q: Prim) => number, a: number, dx: number, usable: (q: Prim) => boolean = () => true): number {
  return derivAlong(c, a, f, [-dx, 0, dx], usable);
}

/**
 * d f / d x along axis a at the center, where the cells at offsets -1, 0, +1 lie at coordinates
 * `xs` (not evenly, on a spherical grid), and f may depend on the offset (a metric factor).
 */
export function derivAlong<Q = Prim>(c: (Q | null)[], a: number, f: (q: Q, offset: number) => number, xs: readonly number[], usable: (q: Q) => boolean = () => true): number {
  const lo = [0, 0, 0];
  const hi = [0, 0, 0];
  lo[a] = -1;
  hi[a] = 1;
  const pick = (q: Q | null) => (q && usable(q) ? q : null);
  const m = pick(c[slot(lo)]);
  const z = c[13]!;
  const p = pick(c[slot(hi)]);
  if (m && p) return diff(f(p, 1), f(m, -1)) / (xs[2] - xs[0]);
  if (p) return diff(f(p, 1), f(z, 0)) / (xs[2] - xs[1]);
  if (m) return diff(f(z, 0), f(m, -1)) / (xs[1] - xs[0]);
  return 0;
}

/** d^2 f / dx^2 along axis a at the center, where both neighbors are there; else 0. */
function deriv2(c: (Prim | null)[], f: (q: Prim) => number, a: number, dx: number, usable: (q: Prim) => boolean): number {
  const lo = [0, 0, 0];
  const hi = [0, 0, 0];
  lo[a] = -1;
  hi[a] = 1;
  const m = c[slot(lo)];
  const p = c[slot(hi)];
  if (!m || !p || !usable(m) || !usable(p)) return 0;
  const [fp, fz, fm] = [f(p), f(c[13]!), f(m)];
  const s = fp - 2 * fz + fm;
  return Math.abs(s) <= ROUNDOFF * (Math.abs(fp) + 2 * Math.abs(fz) + Math.abs(fm)) ? 0 : s / (dx * dx);
}

export const norm = (v: number[]) => Math.hypot(...v);
const dot = (a: number[], b: number[]) => a[0] * b[0] + a[1] * b[1] + a[2] * b[2];
const cross = (a: number[], b: number[]): [number, number, number] => [a[1] * b[2] - a[2] * b[1], a[2] * b[0] - a[0] * b[2], a[0] * b[1] - a[1] * b[0]];

/** The gravitational acceleration at the cell: self-gravity's (from the field), the point masses', the uniform field. */
export function gravityAt(x: TermInput): [number, number, number] {
  const g: [number, number, number] = [x.stencil.g[0] + x.gext[0], x.stencil.g[1] + x.gext[1], x.stencil.g[2] + x.gext[2]];
  for (const m of x.masses) {
    if (!(m.gm > 0)) continue;
    const d = [0, 1, 2].map((a) => (a < x.ndim ? x.pos[a] - m.pos[a] : 0));
    const r2 = d[0] * d[0] + d[1] * d[1] + d[2] * d[2] + m.soft * m.soft;
    if (!(r2 > 0)) continue;
    const k = -m.gm / (r2 * Math.sqrt(r2));
    for (let a = 0; a < 3; a++) g[a] += k * d[a];
  }
  for (let a: number = x.ndim; a < 3; a++) g[a] = 0;
  return g;
}

export function equation(id: Equation['id'], lhs: string, all: (Term | null)[]): Equation {
  const terms = all.filter((t): t is Term => !!t);
  const n = terms[0].value.length;
  const net = Array.from({ length: n }, (_, i) => terms.reduce((s, t) => s + t.value[i], 0));
  return { id, lhs, terms, net, netSize: norm(net), largest: Math.max(0, ...terms.map((t) => t.size)) };
}

export const term = (id: string, math: string, label: string, value: number[]): Term => ({ id, math, label, value, size: norm(value) });

/** The cell's equations and their terms; null for a solid cell or one without gas. */
export function cellEquations(x: TermInput): Equation[] | null {
  const c = prims(x.stencil, x);
  const z = c[13];
  if (!z) return null;
  const X = z.rx.map((r) => r / z.rho);
  const eos = x.eosAt && X.length ? x.eosAt(X) : x.eos;
  const axes = x.ndim;
  const cyl = x.cyl ?? null;
  const mhd = !!x.stencil.b && z.hasB && !cyl;
  const withB = (q: Prim) => q.hasB;
  // A spherical run: the divergence of a flux F is (r^-k) d(r^k F_r) / dr + (r sin^l)^-1 d(sin^l F_theta) / d theta,
  // with k = 2 and l = 1 for a scalar's, and for a vector's component b of a tensor T: k = 3 for the
  // components along theta and phi (the T_r b / r of the tensor's divergence folded in), l = 2 for phi.
  const sph = x.sph ?? null;
  const [r0, th0] = sph ? [sph.r[1], sph.theta[1]] : [0, 0];
  const cot0 = sph ? Math.cos(th0) / Math.sin(th0) : 0;
  const sdiv = (flux: (q: Prim, a: number) => number, k: number, l: number, usable?: (q: Prim) => boolean) => {
    let s = derivAlong(c, 0, (q, o) => sph!.r[o + 1] ** k * flux(q, 0), sph!.r, usable) / r0 ** k;
    if (axes > 1) s += derivAlong(c, 1, (q, o) => Math.sin(sph!.theta[o + 1]) ** l * flux(q, 1), sph!.theta, usable) / (r0 * Math.sin(th0) ** l);
    return s;
  };
  // An axisymmetric run: (R^-k) d(R^k F_R) / dR + d F_z / d z, with k = 1 for a scalar's flux and
  // for the components of a tensor along R and z, k = 2 for phi (the T_R phi / R folded in).
  const cdiv = (flux: (q: Prim, a: number) => number, k: number, usable?: (q: Prim) => boolean) => {
    let s = derivAlong(c, 0, (q, o) => cyl!.R[o + 1] ** k * flux(q, 0), cyl!.R, usable) / cyl!.R[1] ** k;
    if (axes > 1) s += deriv(c, (q) => flux(q, 1), 1, x.dx, usable);
    return s;
  };
  // The divergence of a flux whose component along axis a is flux(q, a).
  const div = (flux: (q: Prim, a: number) => number, usable?: (q: Prim) => boolean) => {
    if (cyl) return cdiv(flux, 1, usable);
    if (sph) return sdiv(flux, 2, 1, usable);
    let s = 0;
    for (let a = 0; a < axes; a++) s += deriv(c, (q) => flux(q, a), a, x.dx, usable);
    return s;
  };
  // The divergence of the momentum flux rho v v, component b: the curvature terms of a vector's.
  const momDiv = (b: number) => {
    if (!sph && !cyl) return div((q, a) => q.rho * q.v[a] * q.v[b]);
    const T = (q: Prim, a: number, d: number) => q.rho * q.v[a] * q.v[d];
    if (cyl) return b === 0 ? cdiv((q, a) => T(q, a, 0), 1) - T(z, 2, 2) / cyl.R[1] : cdiv((q, a) => T(q, a, b), b === 2 ? 2 : 1);
    if (b === 0) return sdiv((q, a) => T(q, a, 0), 2, 1) - (T(z, 1, 1) + T(z, 2, 2)) / r0;
    if (b === 1) return sdiv((q, a) => T(q, a, 1), 3, 1) - (cot0 * T(z, 2, 2)) / r0;
    return sdiv((q, a) => T(q, a, 2), 3, 2);
  };
  // The gradient of the pressure, component a: d / d r, and (1 / r) d / d theta, in a spherical run.
  const gradP = (a: number) => {
    if (a >= axes) return 0;
    if (cyl && a === 0) return derivAlong(c, 0, (q) => q.p, cyl.R);
    if (sph) return derivAlong(c, a, (q) => q.p, a === 0 ? sph.r : sph.theta) / (a === 0 ? 1 : r0);
    return deriv(c, (q) => q.p, a, x.dx);
  };
  // All three components, in 2D too: a 2D run may carry v_z and B_z, though nothing varies along z.
  const vec = (f: (a: number) => number) => [0, 1, 2].map(f);
  const xc = [0, 1, 2].map((a) => (a < axes ? x.pos[a] : 0));
  const u2c = x.stencil.u2[13]!;
  // Each process that adds or takes gas, as rates of (rho, rho v, rho e), and of E from them:
  // dE = v . d(rho v) - v^2 / 2 d rho + d(rho e) (the kinetic energy's change, and the internal).
  type Feed = { rho: number; mom: number[]; eint: number };
  const energyOf = (f: Feed) => dot(z.v, f.mom) - 0.5 * dot(z.v, z.v) * f.rho + f.eint;
  const eSpec = u2c[1] / z.rho;
  // Sources: new gas at the source's velocity with the specific internal energy of what is there.
  let fed: Feed | null = null;
  // Sinks (the tools' and the point masses'): a share of everything taken, at k per unit time.
  let sinkK = x.sinkRate ?? 0;
  for (const q of x.sources ?? []) {
    if (!(q.w > 0)) continue;
    if (q.decay > 0) sinkK += q.decay * q.w;
    else {
      const r = q.rate * q.w;
      fed ??= { rho: 0, mom: [0, 0, 0], eint: 0 };
      fed.rho += r;
      fed.mom = fed.mom.map((m, a) => m + r * q.vel[a]);
      fed.eint += r * eSpec;
    }
  }
  const taken: Feed | null = sinkK > 0 ? { rho: -sinkK * z.rho, mom: z.v.map((v) => -sinkK * z.rho * v), eint: -sinkK * u2c[1] } : null;
  // The damping zone: the gas relaxed toward the target at its rate (hydro/damping.wgsl).
  const dz = x.stencil.damp && x.stencil.damp.rate > 0 ? x.stencil.damp : null;
  const damped: Feed | null = dz
    ? {
        rho: dz.rate * (dz.rho - z.rho),
        mom: z.v.map((v, a) => dz.rate * ((dz.rho - z.rho) * v + z.rho * (dz.vel[a] - v))),
        eint: x.eos.hasEnergy ? dz.rate * ((dz.rho - z.rho) * eSpec + z.rho * (x.eos.eintFromP(dz.rho, dz.p) / dz.rho - eSpec)) : 0,
      }
    : null;
  // The frame's forces, per unit mass: Coriolis apart (it does no work).
  const fr = x.frame;
  const w = fr?.omega ?? [0, 0, 0];
  const rotOn = norm(w) > 0;
  const centrifugal = fr && rotOn && fr.centrifugal ? cross(w, cross(w, xc)).map((v) => -v) : null;
  const euler = fr && fr.omegaDot !== 0 ? [fr.omegaDot * xc[1], -fr.omegaDot * xc[0], 0] : null;
  const tidal = fr?.shear ? [2 * fr.shear.q * fr.shear.omega ** 2 * xc[0], 0, fr.shear.stratified ? -(fr.shear.omega ** 2) * xc[2] : 0] : null;
  const frameAcc = fr && norm(fr.accel) > 0 ? fr.accel.map((v) => -v) : null;
  const frameWork = [centrifugal, euler, tidal, frameAcc].reduce((s, a) => s + (a ? z.rho * dot(z.v, a) : 0), 0);
  const H = x.hubble ?? 0;
  const g = gravityAt(x);
  const gOn = norm(g) > 0 || x.masses.some((m) => m.gm > 0);
  const u2 = x.stencil.u2[13]!;
  const out: Equation[] = [];

  const T = eos.temperature(z.rho, u2[1]);
  // MHD: the current J = curl B and the field's Laplacian at the cell.
  const eta = mhd ? (x.resistivity ?? 0) : 0;
  const dB = (b: number, a: number) => (mhd && a < axes ? deriv(c, (q) => q.b[b], a, x.dx, withB) : 0);
  const J = [dB(2, 1) - dB(1, 2), dB(0, 2) - dB(2, 0), dB(1, 0) - dB(0, 1)];
  const lapB = [0, 1, 2].map((b) => (mhd ? [0, 1, 2].reduce((s, a) => s + (a < axes ? deriv2(c, (q) => q.b[b], a, x.dx, withB) : 0), 0) : 0));
  // Radiation's coupling at the cell: the force on the gas and the heat it gains.
  let radForce: number[] | null = null;
  let radHeat = 0;
  let kappa = { planck: 0, rosseland: 0 };
  const rad = x.radiation && z.hasRad ? z.rad : null;
  if (rad && x.radiation) {
    kappa = x.radiation.opacity(z.rho, T);
    radForce = [0, 1, 2].map((a) => (kappa.rosseland * z.rho * rad[1 + a]) / x.radiation!.c);
    radHeat = x.radiation.c * kappa.planck * z.rho * diff(rad[0], x.radiation.a * T ** 4);
  }

  const SRC = sub(mi('S'), mi('+'));
  const SNK = sub(mi('S'), mi('−'));
  const DMP = sub(mi('D'), mi('z'));
  out.push(
    equation('mass', dt(RHO), [
      term('mass-flux', row(mo('−'), DIV, paren(RHO, V)), 'mass carried in or out', [-div((q, a) => q.rho * q.v[a])]),
      fed ? term('mass-source', row(mo('+'), sub(SRC, RHO)), 'gas added by sources', [fed.rho]) : null,
      taken ? term('mass-sink', row(mo('−'), sub(SNK, RHO)), 'gas taken by sinks', [taken.rho]) : null,
      damped ? term('mass-damp', row(mo('+'), sub(DMP, RHO)), 'damping zone', [damped.rho]) : null,
    ]),
  );

  // The Lorentz force as the divergence of the magnetic stress, B B - (B^2 / 2) I.
  const lorentz = mhd ? [0, 1, 2].map((b) => div((q, a) => q.b[a] * q.b[b] - (a === b ? 0.5 * dot(q.b, q.b) : 0), withB)) : null;
  out.push(
    equation('momentum', dt(row(RHO, V)), [
      term('mom-flux', row(mo('−'), DIV, paren(RHO, V, V)), 'momentum carried in or out', vec((b) => -momDiv(b))),
      term('pressure', row(mo('−'), mo('∇'), mi('P')), 'gas pressure gradient', vec((a) => -gradP(a))),
      lorentz ? term('lorentz', row(mo('+'), paren(CURL, B), mo('×'), B), 'magnetic force (tension and pressure)', lorentz) : null,
      gOn ? term('gravity', row(mo('+'), RHO, bold('g')), 'gravity', vec((a) => z.rho * g[a])) : null,
      radForce ? term('rad-force', row(mo('+'), frac(row(sub(mi('κ'), mi('R')), RHO), mi('c')), bold('F')), 'radiation pressure on the gas', radForce) : null,
      x.calm > 0 ? term('calm', row(mo('−'), sub(mi('k'), mi('d')), RHO, V), 'start-up damping', vec((a) => -x.calm * z.rho * z.v[a])) : null,
      rotOn ? term('coriolis', row(mo('−'), mn('2'), RHO, bold('Ω'), mo('×'), V), 'Coriolis force', cross(w, z.v).map((v) => -2 * z.rho * v)) : null,
      centrifugal ? term('centrifugal', row(mo('−'), RHO, bold('Ω'), mo('×'), paren(bold('Ω'), mo('×'), bold('x'))), 'centrifugal force', centrifugal.map((v) => z.rho * v)) : null,
      euler ? term('euler', row(mo('−'), RHO, row(mo('Ω̇')), mo('×'), bold('x')), 'Euler force (the frame turning faster or slower)', euler.map((v) => z.rho * v)) : null,
      tidal ? term('tidal', row(mo('−'), RHO, mo('∇'), sub(mi('Φ'), mi('t'))), 'tidal force of the shearing box', tidal.map((v) => z.rho * v)) : null,
      frameAcc ? term('frame-acc', row(mo('−'), RHO, sub(bold('a'), mi('f'))), 'the frame accelerating', frameAcc.map((v) => z.rho * v)) : null,
      fed ? term('mom-source', row(mo('+'), sub(SRC, row(RHO, V))), 'gas added by sources', fed.mom) : null,
      taken ? term('mom-sink', row(mo('−'), sub(SNK, row(RHO, V))), 'gas taken by sinks', taken.mom) : null,
      damped ? term('mom-damp', row(mo('+'), sub(DMP, row(RHO, V))), 'damping zone', damped.mom) : null,
      H > 0 ? term('hubble', row(mo('−'), mi('H'), RHO, V), 'expansion (Hubble drag)', z.v.map((v) => -H * z.rho * v)) : null,
    ]),
  );

  if (eos.hasEnergy) {
    const heat = x.cooling !== 'off' ? coolRate(x.cooling, x.coolParams, z.rho, T) : 0;
    const v2 = dot(z.v, z.v);
    const ptot = mhd ? row(mi('P'), mo('+'), frac(sup(mi('B'), mn('2')), mn('2'))) : mi('P');
    out.push(
      equation('energy', dt(mi('E')), [
        term(
          'energy-flux',
          row(mo('−'), DIV, brack(paren(mi('E'), mo('+'), ptot), V)),
          mhd ? 'energy carried in or out, and pressure work (gas and magnetic)' : 'energy carried in or out, and pressure work',
          [-div((q, a) => (q.E + q.p + (mhd ? 0.5 * dot(q.b, q.b) : 0)) * q.v[a], mhd ? withB : undefined)],
        ),
        mhd ? term('mag-work', row(mo('+'), DIV, brack(paren(V, mo('·'), B), B)), 'work of magnetic tension', [div((q, a) => dot(q.v, q.b) * q.b[a], withB)]) : null,
        // -div(eta J x B) = eta (B . lap B + J^2), with curl curl B = -lap B where div B = 0.
        mhd && eta > 0
          ? term('ohm', row(mo('−'), DIV, paren(mi('η'), bold('J'), mo('×'), B)), 'resistive energy flux (Ohmic heating and field diffusion)', [eta * (dot(z.b, lapB) + dot(J, J))])
          : null,
        gOn ? term('grav-work', row(mo('+'), RHO, V, mo('·'), bold('g')), 'work done by gravity', [z.rho * dot(z.v, g)]) : null,
        x.cooling !== 'off' ? term('cooling', row(mo('+'), mi('Γ'), mo('−'), mi('Λ')), 'heating less cooling', [heat]) : null,
        x.stencil.heat !== undefined ? term('burn', row(mo('+'), RHO, sub(mi('ε'), mi('nuc'))), 'nuclear burning (last step)', [x.stencil.heat]) : null,
        radForce
          ? term('rad-heat', row(mo('+'), mi('c'), sub(mi('κ'), mi('P')), RHO, paren(sub(mi('E'), mi('r')), mo('−'), mi('a'), sup(mi('T'), mn('4')))), 'radiation absorbed less emitted', [radHeat])
          : null,
        radForce ? term('rad-work', row(mo('+'), V, mo('·'), frac(row(sub(mi('κ'), mi('R')), RHO), mi('c')), bold('F')), 'work of radiation pressure', [dot(z.v, radForce)]) : null,
        x.calm > 0 ? term('calm-e', row(mo('−'), sub(mi('k'), mi('d')), RHO, sup(mi('v'), mn('2'))), 'kinetic energy start-up damping removes', [-x.calm * z.rho * v2]) : null,
        frameWork !== 0 || centrifugal || euler || tidal || frameAcc ? term('frame-work', row(mo('+'), RHO, V, mo('·'), sub(bold('a'), mi('frame'))), 'work of the frame\u2019s forces', [frameWork]) : null,
        fed ? term('e-source', row(mo('+'), sub(SRC, mi('E'))), 'gas added by sources', [energyOf(fed)]) : null,
        taken ? term('e-sink', row(mo('−'), sub(SNK, mi('E'))), 'gas taken by sinks', [energyOf(taken)]) : null,
        damped ? term('e-damp', row(mo('+'), sub(DMP, mi('E'))), 'damping zone', [energyOf(damped)]) : null,
        H > 0 ? term('hubble-e', row(mo('−'), mi('H'), paren(mn('2'), sub(mi('E'), mi('k')), mo('+'), mn('3'), mi('P'))), 'expansion', [-H * (z.rho * v2 + 3 * z.p)]) : null,
      ]),
    );
  }

  if (mhd) {
    // dB/dt = curl(v x B) + eta lap B; curl(v x B) from the cell-centered v x B.
    const e = (q: Prim) => cross(q.v, q.b);
    const d = (b: number, a: number) => (a < axes ? deriv(c, (q) => e(q)[b], a, x.dx, withB) : 0);
    const curl = [d(2, 1) - d(1, 2), d(0, 2) - d(2, 0), d(1, 0) - d(0, 1)];
    const lap = eta > 0 ? lapB.map((v) => eta * v) : null;
    out.push(
      equation('induction', dt(B), [
        term('induction', row(mo('+'), CURL, paren(V, mo('×'), B)), 'field carried, stretched and compressed by the flow', curl),
        lap ? term('resistive', row(mo('+'), mi('η'), sup(mo('∇'), mn('2')), B), 'resistive diffusion', lap) : null,
      ]),
    );
  }
  // The species: each one's rho X carried with the gas, and changed by burning.
  if (x.species && z.rx.length) {
    const rates = x.species.burnRates?.(z.rho, T, X) ?? null;
    z.rx.forEach((_, i) => {
      const carried = -div((q, a) => (q.rx[i] ?? 0) * q.v[a]);
      const burn = rates?.[i] ?? 0;
      if (!(X[i] > 1e-6) && carried === 0 && burn === 0) return;
      const e = equation('species', dt(row(RHO, sub(mi('X'), mi('i')))), [
        term('sp-flux', row(mo('−'), DIV, paren(RHO, sub(mi('X'), mi('i')), V)), 'carried with the gas', [carried]),
        rates ? term('sp-burn', row(mo('+'), RHO, sub(row(mo('Ẋ')), mi('i'))), 'made or used up by burning', [burn]) : null,
      ]);
      out.push({ ...e, name: x.species!.names[i] ?? `species ${i + 1}` });
    });
  }

  // The radiation (M1): its energy and flux, carried with the gas, transported at the speed of
  // light and exchanged with the gas, the last two slowed by the cell's reduction factor r
  // (radiation/sweep.wgsl).
  if (rad && x.radiation) {
    const R = x.radiation;
    const r = reduction(kappa.rosseland * z.rho * x.dx, R.chat, R.c, R.localC);
    const withRad = (q: Prim) => q.hasRad;
    const rmi = mi('r');
    out.push(
      equation('rad-energy', dt(sub(mi('E'), mi('r'))), [
        term('rad-e-advect', row(mo('−'), DIV, paren(sub(mi('E'), mi('r')), V)), 'carried with the gas', [-div((q, a) => q.rad[0] * q.v[a], withRad)]),
        term('rad-e-flux', row(mo('−'), rmi, DIV, bold('F')), 'radiation streaming or diffusing', [-r * div((q, a) => q.rad[1 + a], withRad)]),
        term('rad-e-exchange', row(mo('−'), rmi, mi('c'), sub(mi('κ'), mi('P')), RHO, paren(sub(mi('E'), mi('r')), mo('−'), mi('a'), sup(mi('T'), mn('4')))), 'absorbed less emitted by the gas', [-r * radHeat]),
        term('rad-e-work', row(mo('−'), rmi, V, mo('·'), frac(row(sub(mi('κ'), mi('R')), RHO), mi('c')), bold('F')), 'work done on the gas', [-r * dot(z.v, radForce!)]),
      ]),
    );
    out.push(
      equation('rad-flux', dt(bold('F')), [
        term('rad-f-advect', row(mo('−'), DIV, paren(V, bold('F'))), 'carried with the gas', vec((b) => -div((q, a) => q.rad[1 + b] * q.v[a], withRad))),
        term('rad-f-pressure', row(mo('−'), rmi, sup(mi('c'), mn('2')), DIV, sub(mi('P'), mi('r'))), 'radiation pressure gradient (M1 closure)', vec((b) => -r * R.c * R.c * div((q, a) => radPressure(q.rad, R.c, a, b), withRad))),
        term('rad-f-drag', row(mo('−'), rmi, mi('c'), sub(mi('κ'), mi('R')), RHO, bold('F')), 'absorbed and scattered by the gas', vec((b) => -r * R.c * kappa.rosseland * z.rho * z.rad[1 + b])),
      ]),
    );
  }
  return out;
}

/** Where a term's size sits on the importance ramp: 0 at `decades` below the largest or less, 1 for the largest. */
export function importance(size: number, largest: number, decades = 6): number {
  if (!(largest > 0) || !(size > 0)) return 0;
  return Math.min(1, Math.max(0, 1 + Math.log10(size / largest) / decades));
}

/** The ramp's color for an importance in [0, 1]: faint grey through cyan to warm yellow, for a dark panel. */
export function rampColor(s: number): string {
  const stops: [number, number, number][] = [
    [74, 81, 98],
    [51, 160, 220],
    [120, 220, 200],
    [255, 224, 102],
  ];
  const t = Math.min(1, Math.max(0, s)) * (stops.length - 1);
  const i = Math.min(stops.length - 2, Math.floor(t));
  const f = t - i;
  const col = stops[i].map((v, k) => Math.round(v + (stops[i + 1][k] - v) * f));
  return `rgb(${col[0]}, ${col[1]}, ${col[2]})`;
}
