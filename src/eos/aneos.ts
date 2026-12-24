// ANEOS materials for planetary impacts (eos/aneos.wgsl): rock, iron and water, each from its
// published input deck run through pyaneos on one shared grid (tools/eos/aneos_table.py, which
// says what is tabulated and why it is the pressure and the energy and not the free energy).
// This file loads a material's table, builds the table of a pair of materials, gives either to
// the GPU, and holds the float64 mirror the initial conditions and the tests use.
//
// A table holds, on a grid uniform in x = log10 rho (g/cm^3) and y = log10 T (K), with first
// and cross derivatives for bicubic Hermite interpolation:
//   psi = asinh(p / P_S)       the pressure: linear below P_S = 1e9 dyn/cm^2, logarithmic above
//   lam = ln(e - E_c(rho))     the energy per gram above the cold curve E_c, the lowest isotherm
// and E_c with its slope, then a block of NT texels (s, vapor fraction) that the view reads and
// the hydro does not (aneos_diag.ts). The hydro holds the energy (or the pressure), so the temperature is
// found first: lam (or psi) rises along y, so the node rows on either side are found by
// bisection and the place between them by Newton's method on the cubic there. Then the other
// quantity and the sound speed are read at that place.
//
// Two materials in one cell (an iron core against a rock mantle, and wherever they are stirred)
// share its volume so that both have the cell's temperature and one pressure. That closure is
// solved here, once, when the pair is first asked for: tables of the mixture at mass fractions
// 0, 1/4, 1/2, 3/4 and 1 of the second material, in the same form as a material's own. A cell
// between two of them reads both, each at its own density, the two sharing its volume at one
// pressure ("A cell between two levels" below).
//
// Loading, the texture (binding 22, EOS_TAB, shared with the other tables) and the Hermite basis
// are eos/table.ts's. Its lookup (tableLookup) is not used: it reads one free energy, one column
// per temperature, whose derivatives are the pressure and the energy; here the pressure and the
// energy are tabulated themselves, side by side along a row with the cold curve after them, and
// a pair's levels are read each at its own density.
import { ANEOS_META as M } from './aneos_meta';
import { aneosUOfX, aneosXOfU } from './aneos_grid';
import { ANEOS_DIAG, ANEOS_FILE_WIDTH, ANEOS_WIDTH, withDiagnostics } from './aneos_diag';
import { bindTable, hermite as hb, hermite1 as hb1, loadTableData, type EosTable } from './table';

/** The materials there are tables of (src/eos/aneos/<name>.bin), in the order of their ids. */
export const ANEOS_MATERIALS = ['pyrolite', 'fe85si15', 'water', 'forsterite'] as const;
export type AneosMaterial = (typeof ANEOS_MATERIALS)[number];

export const ANEOS_LABELS: Record<AneosMaterial, string> = {
  pyrolite: 'Pyrolite (rock: a mantle)',
  fe85si15: 'Iron alloy Fe85Si15 (a core)',
  water: 'Water and ice',
  forsterite: 'Forsterite (rock)',
};

/** Whose model each table is, for the material menus (as M-ANEOS asks of those who use its tables). */
export const ANEOS_CREDITS: Record<AneosMaterial, string> = {
  pyrolite: 'Stewart 2022, ANEOS pyrolite SLVTv0.2G1, doi:10.5281/zenodo.6968539',
  fe85si15: 'Stewart 2020, ANEOS Fe85Si15 SLVTv0.2G1, doi:10.5281/zenodo.3866550',
  water: 'Stewart 2024, ANEOS water SLVTv0.3G1, doi:10.5281/zenodo.14226693',
  forsterite: 'Stewart et al. 2019, ANEOS forsterite SLVTv1.0G1, doi:10.5281/zenodo.3478631',
};
/** The code the tables come from, cited with each material's own record. */
export const ANEOS_CODE_CREDIT = 'Tables run through pyaneos (doi:10.5281/zenodo.20736271), the Python port of M-ANEOS (Thompson et al. 2019, doi:10.5281/zenodo.3525030; Thompson & Lauson 1972; Melosh 2007)';

// Each a literal, so the bundler ships the file and gives its address; fetched only when a run
// asks for the material.
const URLS: Record<AneosMaterial, URL> = {
  pyrolite: new URL('./aneos/pyrolite.bin', import.meta.url),
  fe85si15: new URL('./aneos/fe85si15.bin', import.meta.url),
  water: new URL('./aneos/water.bin', import.meta.url),
  forsterite: new URL('./aneos/forsterite.bin', import.meta.url),
};

const { x0: X0, y0: Y0, d: D, nr: NR, nt: NT, ps: PS } = M;
/** Texels per row: psi's NT, lam's NT, the cold curve, and the diagnostic block (eos/aneos_diag.ts). */
const W = ANEOS_WIDTH;
const LN10 = Math.LN10;
/** Per ln T, from per grid step (along rho a place's own: AtX.sx). */
const SC = 1 / (D * LN10);
/** A pair's tables are at mass fractions k / ANEOS_INTERVALS of its second material. */
export const ANEOS_INTERVALS = 4;
export const ANEOS_T_MIN = 10 ** Y0;
export const ANEOS_T_MAX = 10 ** (Y0 + D * (NT - 1));
export const ANEOS_RHO_MIN = 10 ** X0;
export const ANEOS_RHO_MAX = 10 ** aneosXOfU(NR - 1).x;
/** The least c^2 the equation of state returns, (cm/s)^2: inside the vapor dome it nearly vanishes. */
export const ANEOS_C2_MIN = 1e7;
/** And the most: 100 km/s. */
export const ANEOS_C2_MAX = 1e14;
/** The most (dp/de)_rho / rho may be (AN_GRUN_MAX in eos/aneos.wgsl, which says why). */
export const ANEOS_GRUN_MAX = 5;

/**
 * A table: one material (levels 1) or a pair at ANEOS_INTERVALS + 1 mass fractions, stacked
 * along the rows (levels x NR rows of W rgba texels). Its grid (x0 ... ny) is that of one level.
 */
export interface AneosTable extends EosTable {
  key: string;
  levels: number;
}

const materials = new Map<AneosMaterial, Float32Array>();
const loadingMaterial = new Map<AneosMaterial, Promise<Float32Array>>();
const tables = new Map<string, AneosTable>();
const loadingTable = new Map<string, Promise<AneosTable>>();

/** The key of a run's table: its material, or 'first+second'. */
export const aneosKey = (a: AneosMaterial, b?: AneosMaterial | null): string => (b && b !== a ? `${a}+${b}` : a);

/** The materials of a key. */
export function aneosMaterialsOf(key: string): AneosMaterial[] {
  const out = key.split('+') as AneosMaterial[];
  for (const m of out) if (!ANEOS_MATERIALS.includes(m)) throw new Error(`no ANEOS material '${m}' (there are: ${ANEOS_MATERIALS.join(', ')})`);
  return out;
}

async function loadMaterial(name: AneosMaterial): Promise<Float32Array> {
  const have = materials.get(name);
  if (have) return have;
  let p = loadingMaterial.get(name);
  if (!p) {
    p = loadTableData(URLS[name], NR * ANEOS_FILE_WIDTH * 4, `ANEOS table of ${name}`).then((file) => {
      const t = withDiagnostics(file);
      materials.set(name, t);
      return t;
    });
    loadingMaterial.set(name, p);
    p.catch(() => loadingMaterial.delete(name)); // a failed fetch is tried again
  }
  return p;
}

/** Load (once) the table of a material or of a pair ('a+b'), building the pair's if need be. */
export function loadAneos(key: string): Promise<AneosTable> {
  const have = tables.get(key);
  if (have) return Promise.resolve(have);
  let p = loadingTable.get(key);
  if (!p) loadingTable.set(key, (p = makeTable(key).finally(() => loadingTable.delete(key))));
  return p;
}

async function makeTable(key: string): Promise<AneosTable> {
  const names = aneosMaterialsOf(key);
  if (names.length > 2) throw new Error('an ANEOS run holds one material or two');
  const data = await Promise.all(names.map(loadMaterial));
  const levels = names.length === 1 ? 1 : ANEOS_INTERVALS + 1;
  const t: AneosTable = {
    key, levels, data: levels === 1 ? data[0] : await buildPairInWorkers(data[0], data[1]).catch(() => buildPair(data[0], data[1])),
    width: W, rows: levels * NR, x0: X0, dx: D, nx: NR, y0: Y0, dy: D, ny: NT,
  };
  if (levels > 1) markReferenceDensities(t.data, levels);
  tables.set(key, t);
  return t;
}

/** The table of a pair as the page has it, for a worker to take (adoptAneosPair) instead of building its own; undefined for one material. */
export const aneosPairKept = (key: string): AneosTable | undefined => (key.includes('+') ? tables.get(key) : undefined);
export const adoptAneosPair = (t: AneosTable) => void tables.set(t.key, t);

/**
 * Each level of a pair's reference density (g/cm^3): where its lowest isotherm's pressure is
 * P_REF, written into the third lane of the cold curve's texel of the level's first row (eos/
 * aneos.wgsl an_ref reads it). A cell between two levels starts each at the cell's density
 * scaled by the ratio of the level's to the mixture's (mixState).
 */
const P_REF = 1e9;
const REF_LANE = 2;
function markReferenceDensities(d: Float32Array, levels: number) {
  for (let l = 0; l < levels; l++) {
    const v: View = { d, lo: l * NR, hi: l * NR, w: 0 };
    let lo = 0;
    let hi = NR - 1;
    for (let k = 0; k < 60; k++) {
      const mid = 0.5 * (lo + hi);
      const x = Math.min(Math.max(mid, 0), NR - 1.0001);
      const i = Math.floor(x);
      if (PS * Math.sinh(column(v, 0, { i, u: x - i, thin: 1, sx: 0, A: hb(x - i) })[0]) > P_REF) hi = mid;
      else lo = mid;
    }
    d[((l * NR) * W + 2 * NT) * 4 + REF_LANE] = 10 ** aneosXOfU(0.5 * (lo + hi)).x;
  }
}

/** The table of a key, once loaded (loadAneos). */
export function aneosTable(key: string): AneosTable {
  const t = tables.get(key);
  if (!t) throw new Error(`the ANEOS table of ${key} is not loaded: await loadAneos() first`);
  return t;
}

// ---- Reading a table ----

/** A table read at one mass fraction of its second material: the two levels on either side, and the weight of the upper. */
interface View {
  d: Float32Array;
  lo: number;
  hi: number;
  w: number;
}

function view(t: AneosTable, xb: number): View {
  if (t.levels === 1) return { d: t.data, lo: 0, hi: 0, w: 0 };
  const f = Math.min(Math.max(xb, 0), 1) * (t.levels - 1);
  const l = Math.min(Math.floor(f), t.levels - 2);
  return { d: t.data, lo: l * NR, hi: (l + 1) * NR, w: f - l };
}

const tex = (v: View, col: number, row: number, c: number): number => {
  const a = v.d[((v.lo + row) * W + col) * 4 + c];
  return v.w > 0 ? a + v.w * (v.d[((v.hi + row) * W + col) * 4 + c] - a) : a;
};

/**
 * Where a density (g/cm^3) lies along x: the row below it, the place between rows, rho over the
 * table's least where it is below that, and what turns a slope per row into one per ln rho
 * (the rows are not evenly spaced: eos/aneos_grid.ts).
 */
interface AtX {
  i: number;
  u: number;
  thin: number;
  sx: number;
  /** the Hermite basis at u */
  A: readonly number[];
}

function atX(rho: number): AtX {
  const lx = Math.log10(rho);
  const g = aneosUOfX(lx);
  const thin = lx < X0 ? rho / ANEOS_RHO_MIN : 1;
  const xc = Math.min(Math.max(g.u, 0), NR - 1.0001);
  const i = Math.floor(xc);
  return { i, u: xc - i, thin, A: hb(xc - i), sx: 1 / (aneosXOfU(xc).s * LN10) };
}

/** A column of the table at a place along x: the value there and its slope along y, per grid step. */
function column(v: View, col: number, a: AtX): [number, number] {
  const A = a.A;
  return [
    A[0] * tex(v, col, a.i, 0) + A[1] * tex(v, col, a.i, 1) + A[2] * tex(v, col, a.i + 1, 0) + A[3] * tex(v, col, a.i + 1, 1),
    A[0] * tex(v, col, a.i, 2) + A[1] * tex(v, col, a.i, 3) + A[2] * tex(v, col, a.i + 1, 2) + A[3] * tex(v, col, a.i + 1, 3),
  ];
}

/**
 * The place along y (in grid steps, 0 to NT - 1) at which the block of columns starting at `off`
 * (0: psi, NT: lam) has the value `goal` at `a`. `its` Newton steps inside the cell: the
 * shader takes ANEOS_NEWTON, the mirror runs them out.
 */
export const ANEOS_NEWTON = 8;
function solveY(v: View, off: number, a: AtX, goal: number, its = 40): number {
  let lo = 0;
  let hi = NT - 1;
  let [glo, slo] = column(v, off, a);
  if (!(goal > glo)) return 0;
  let [ghi, shi] = column(v, off + NT - 1, a);
  if (!(goal < ghi)) return NT - 1;
  while (hi - lo > 1) {
    const mid = (lo + hi) >> 1;
    const [g, s] = column(v, off + mid, a);
    if (g <= goal) [lo, glo, slo] = [mid, g, s];
    else [hi, ghi, shi] = [mid, g, s];
  }
  // The cubic through the two nodes, with their slopes: Newton's method, kept inside the bracket
  // by a step of false position where it would leave (the slopes are limited, and may be zero at
  // a node), which halves the value at an end it has kept twice (the Illinois rule).
  let a0 = 0;
  let a1 = 1;
  let f0 = glo - goal;
  let f1 = ghi - goal;
  let side = 0;
  let t = ghi > glo ? (goal - glo) / (ghi - glo) : 0;
  for (let k = 0; k < its; k++) {
    const B = hb(t);
    const B1 = hb1(t);
    const f = B[0] * glo + B[1] * slo + B[2] * ghi + B[3] * shi - goal;
    if (f > 0) {
      a1 = t;
      f1 = f;
      if (side === 1) f0 *= 0.5;
      side = 1;
    } else {
      a0 = t;
      f0 = f;
      if (side === -1) f1 *= 0.5;
      side = -1;
    }
    const df = B1[0] * glo + B1[1] * slo + B1[2] * ghi + B1[3] * shi;
    let next = t - f / df;
    if (!(next > a0 && next < a1)) next = f1 > f0 ? a0 - (f0 * (a1 - a0)) / (f1 - f0) : 0.5 * (a0 + a1);
    if (next === t) break;
    t = next;
  }
  return lo + t;
}

/** psi and lam at a place, with their derivatives per ln rho and per ln T; and the cold curve there. */
interface At {
  psi: number;
  psiR: number;
  psiT: number;
  lam: number;
  lamR: number;
  lamT: number;
  /** E_c (erg/g) and dE_c/dln rho */
  ec: number;
  ecR: number;
}

function cold(v: View, a: AtX): [number, number] {
  const A = a.A;
  const A1 = hb1(a.u);
  const c = 2 * NT;
  const e0 = tex(v, c, a.i, 0);
  const s0 = tex(v, c, a.i, 1);
  const e1 = tex(v, c, a.i + 1, 0);
  const s1 = tex(v, c, a.i + 1, 1);
  // Thinner than the table: the cold curve of its least density, as a gas's is flat.
  if (a.thin < 1) return [e0, 0];
  return [A[0] * e0 + A[1] * s0 + A[2] * e1 + A[3] * s1, (A1[0] * e0 + A1[1] * s0 + A1[2] * e1 + A1[3] * s1) * a.sx];
}

function at(v: View, a: AtX, y: number): At {
  const j = Math.min(Math.floor(y), NT - 2);
  const t = y - j;
  const A = a.A;
  const A1 = hb1(a.u);
  const B = hb(t);
  const B1 = hb1(t);
  const comb = (off: number, P: readonly number[], Q: readonly number[]): number => {
    let s = 0;
    for (let p = 0; p < 2; p++)
      for (let q = 0; q < 2; q++) {
        const col = off + j + q;
        const row = a.i + p;
        s += P[2 * p] * Q[2 * q] * tex(v, col, row, 0) + P[2 * p + 1] * Q[2 * q] * tex(v, col, row, 1) + P[2 * p] * Q[2 * q + 1] * tex(v, col, row, 2) + P[2 * p + 1] * Q[2 * q + 1] * tex(v, col, row, 3);
      }
    return s;
  };
  const [ec, ecR] = cold(v, a);
  return {
    psi: comb(0, A, B), psiR: comb(0, A1, B) * a.sx, psiT: comb(0, A, B1) * SC,
    lam: comb(NT, A, B), lamR: comb(NT, A1, B) * a.sx, lamT: comb(NT, A, B1) * SC,
    ec, ecR,
  };
}

/** What the hydro needs of a state, cgs. */
export interface AneosState {
  /** pressure, dyn/cm^2 */
  p: number;
  /** energy per gram, erg/g (ANEOS's, plus the table's offset) */
  e: number;
  /** temperature, K */
  T: number;
  /** sound speed squared, (cm/s)^2 */
  c2: number;
}

/** A state with the slopes the mixture's solve needs: per ln rho (pR, eR) and per ln T (pT, eT). */
interface Full extends AneosState {
  pR: number;
  pT: number;
  eR: number;
  eT: number;
}

/**
 * The state at a place of the table. Thinner than the table's least density the gas is taken
 * as ideal: its pressure that of the least density times `thin`, its energy the same.
 */
function fullAt(v: View, a: AtX, y: number, rho: number): Full {
  const q = at(v, a, y);
  // The tables' pressures are positive (NOTENSION): so is what is read between their nodes.
  const psi = Math.max(q.psi, 0);
  const sh = Math.sinh(psi);
  const ch = Math.cosh(psi);
  const p = PS * sh * a.thin;
  const eth = Math.exp(q.lam);
  // Derivatives per ln rho and per ln T. Below the table p goes as rho and e does not change.
  const pT = PS * ch * q.psiT * a.thin;
  const pR = a.thin < 1 ? p : PS * ch * q.psiR;
  const eT = eth * q.lamT;
  const eR = a.thin < 1 ? 0 : q.ecR + eth * q.lamR;
  // c^2 = (dp/drho)_T + (dp/dT)^2 T / (rho^2 c_v), every term positive (an_full in
  // eos/aneos.wgsl says why not the form with the energy's slope along the density).
  let c2 = Math.max(pR, 0) / rho;
  if (eT > 0 && pT > 0) c2 += (Math.min(Math.max(pT / (eT * rho), 0), ANEOS_GRUN_MAX) * pT) / rho;
  c2 = Math.min(Math.max(c2, ANEOS_C2_MIN), ANEOS_C2_MAX);
  return { p, e: q.ec + eth, T: 10 ** (Y0 + D * y), c2, pR, pT, eR, eT };
}

function stateAt(v: View, a: AtX, y: number, rho: number): AneosState {
  const { p, e, T, c2 } = fullAt(v, a, y, rho);
  return { p, e, T, c2 };
}

// ---- A cell between two levels of a pair ----
//
// A pair's levels are the mixture at mass fractions k / ANEOS_INTERVALS (buildPair). A cell at a
// fraction between two is a mixture of those two, by mass (1 - w) and w, sharing its volume at
// one temperature and one pressure, as the levels' own two materials do. Reading both at the
// cell's density and blending the values, as the table was read until 2026-12, is not that: at
// the density of a rock-rich cell the water-rich level is crushed, and a cell of 99% rock and 1%
// water next to the icy world's core read 0.07 GPa, and one of 86% rock 0.66 GPa, where both
// materials were at 0.26 GPa, with energies up to five times their own: the plumes of vapor that
// tore the icy world's mantle off.
//
// So each level is read at its own density, set by how the two share the volume: the first
// holds the share 1 / (1 + e^-u), so rho_0 = m_0 rho (1 + e^-u) and rho_1 = m_1 rho (1 + e^u).
// u starts where the two would share it at P_REF (each at the cell's density scaled by its
// reference density over the mixture's), and is moved until the pressures agree (mixState).
// The pressure is then Reuss's mean, sum(phi p / K) / sum(phi / K), with K = dp/dln rho and the
// shares phi_k = m_k rho / rho_k; the sound speed is Wood's, 1 / (rho c^2) = sum phi_k /
// (rho_k c_k^2), and the energy the two's by mass. That makes a cell's state one function of
// its density and temperature, which the solves by energy and by pressure both search along the
// temperature, so that each is the other's inverse; and the balance must converge, since a state
// that is not one smooth function of the temperature is not one the solve can search (see
// mixState for what did not).

/** False position in the balance is on asinh(p / MIX_PS), dyn/cm^2: p spans too many decades. */
const MIX_PS = 1e6;
/**
 * The balance also stops once the pressures agree to this, dyn/cm^2: where both levels are
 * stretched below their reference densities both are vapor pressures, next to nothing, and
 * agreeing to a part in 1e4 there would take u to 1e-10.
 */
const MIX_P_ABS = 1e6;
/** The widest the volume-share logit goes: a level's share down to e^-40. */
const MIX_U_MAX = 40;
/** Steps of the pressure balance between two levels (AN_MIX_STEPS): most stop within three. */
export const ANEOS_MIX_STEPS = 20;
/** The least dp/dln rho the balance divides by, dyn/cm^2: a level in its vapor dome has next to none. */
const MIX_K_MIN = 1e3;
/** The balance stops once the two pressures agree to this, relative to them (AN_MIX_TOL). */
export const ANEOS_MIX_TOL = 1e-4;
/** Steps of false position inside a cell of the table, for a mixed cell's temperature (AN_MIX_Y). */
export const ANEOS_MIX_Y = 6;

const levelView = (d: Float32Array, row0: number): View => ({ d, lo: row0, hi: row0, w: 0 });
/** Whether a view reads one level (an end of a pair, or a material alone). */
const single = (v: View): boolean => !(v.w > 1e-6 && v.w < 1 - 1e-6);
/** The one level a single view reads. */
const only = (v: View): View => (v.w >= 1 - 1e-6 ? levelView(v.d, v.hi) : levelView(v.d, v.lo));
/** The reference densities of a view's two levels (markReferenceDensities), and the mixture's. */
function refs(v: View): [number, number, number] {
  const r0 = tex(levelView(v.d, v.lo), 2 * NT, 0, REF_LANE);
  const r1 = tex(levelView(v.d, v.hi), 2 * NT, 0, REF_LANE);
  return [r0, r1, 1 / ((1 - v.w) / r0 + v.w / r1)];
}

/** A mixed cell's state at temperature place y, and its levels' ln rho. */
interface Mix {
  s: AneosState;
  lnr: [number, number];
}

function mixState(v: View, rho: number, y: number): Mix {
  const L = [levelView(v.d, v.lo), levelView(v.d, v.hi)];
  const m = [1 - v.w, v.w];
  const [r0, r1, rm] = refs(v);
  // The place is u, the logit of the first level's share of the volume, phi = 1 / (1 + e^-u),
  // so rho_0 = m_0 rho (1 + e^-u) and rho_1 = m_1 rho (1 + e^u), as buildPair has it: the
  // balance is often where one level takes nearly all the volume (rock pressed onto its liquid
  // edge in water vapor), which a level's own ln rho reaches only asymptotically.
  const lm = [Math.log(m[0] * rho), Math.log(m[1] * rho)];
  const lnr: [number, number] = [0, 0];
  const softplus = (x: number) => (x > 0 ? x + Math.log1p(Math.exp(-x)) : Math.log1p(Math.exp(x)));
  const place = (u: number) => {
    lnr[0] = lm[0] + softplus(-u);
    lnr[1] = lm[1] + softplus(u);
  };
  const evalAt = (k: number): Full => {
    const r = Math.exp(lnr[k]);
    return fullAt(L[k], atX(r), y, r);
  };
  // p_1 - p_0 rises with u (the first let go, the second pressed), so the root is bracketed from
  // the start: at each end a level is at the table's greatest density. Newton's step on the
  // pressures where it stays inside the bracket (a condensed level's pressure is close to linear
  // in its ln rho near its edge, where the root often is), else false position on their asinh
  // (the Illinois rule) once both ends have been evaluated, else bisection; the bracket shrinks
  // with every step, and the steps stop once the two pressures agree. A level on the plateau of
  // its vapor dome or stretched below its reference density has next to no K, and Newton's step
  // from there is far outside.
  //
  // What did not work: moving one level's ln rho (z) instead of u, the root sits where that
  // level takes nearly all the volume, z -> ln(m rho), which no step reaches; capping the steps
  // at 0.5 or 1 in z and taking 6 or 8 of them, they ended unconverged in 7 to 14% of the mixed
  // states, and keeping the closest iterate made the state jump between neighboring
  // temperatures. The icy world's rock-ice interface blew apart by t = 0.4 with those, and a
  // giant impact took four times the steps.
  const lTop = Math.log(ANEOS_RHO_MAX);
  const span = (k: number) => {
    const q = lTop - lm[k];
    return q > 1e-4 ? Math.log(Math.expm1(q)) : -MIX_U_MAX;
  };
  let ul = Math.max(-span(0), -MIX_U_MAX);
  let uh = Math.max(Math.min(span(1), MIX_U_MAX), ul);
  let gl = NaN;
  let gh = NaN;
  let side = 0;
  // Start where the two share the volume as they would at P_REF: phi = m_0 rm / r0.
  const phi0 = Math.min(Math.max((m[0] * rm) / r0, 1e-12), 1 - 1e-7);
  let u = Math.min(Math.max(Math.log(phi0 / (1 - phi0)), ul), uh);
  place(u);
  let f = [evalAt(0), evalAt(1)];
  const phi = [0, 0];
  const K = [0, 0];
  const shares = () => {
    for (let k = 0; k < 2; k++) {
      phi[k] = (m[k] * rho) / Math.exp(lnr[k]);
      K[k] = Math.max(f[k].pR, MIX_K_MIN);
    }
  };
  for (let it = 0; it < ANEOS_MIX_STEPS; it++) {
    if (Math.abs(f[0].p - f[1].p) < ANEOS_MIX_TOL * (Math.abs(f[0].p) + Math.abs(f[1].p)) + MIX_P_ABS) break;
    shares();
    const g = Math.asinh(f[1].p / MIX_PS) - Math.asinh(f[0].p / MIX_PS);
    if (g < 0) {
      if (side === -1) gh *= 0.5;
      [ul, gl, side] = [u, g, -1];
    } else {
      if (side === 1) gl *= 0.5;
      [uh, gh, side] = [u, g, 1];
    }
    // d ln rho_0 / du = -phi_1, d ln rho_1 / du = phi_0.
    let next = u - (f[1].p - f[0].p) / (K[1] * phi[0] + K[0] * phi[1]);
    if (!(next > ul && next < uh)) next = gh > gl ? ul - (gl * (uh - ul)) / (gh - gl) : 0.5 * (ul + uh);
    u = next;
    place(u);
    f = [evalAt(0), evalAt(1)];
  }
  shares();
  let num = 0;
  let den = 0;
  for (let k = 0; k < 2; k++) {
    num += (phi[k] * f[k].p) / K[k];
    den += phi[k] / K[k];
  }
  const p = num / den;
  let wood = 0;
  for (let k = 0; k < 2; k++) wood += phi[k] / (Math.exp(lnr[k]) * f[k].c2);
  const e = m[0] * f[0].e + m[1] * f[1].e;
  const c2 = Math.min(Math.max(1 / (rho * wood), ANEOS_C2_MIN), ANEOS_C2_MAX);
  return { s: { p, e, T: 10 ** (Y0 + D * y), c2 }, lnr };
}

/**
 * The place along y at which a mixed cell's energy ('e') or pressure ('p'), each with its levels
 * balanced at that temperature (mixState), is `goal`: a cell's state is one function of rho and
 * y, so the solve by energy and the solve by pressure are each other's inverse. Both rise along y.
 * Bisection on the nodes, then false position inside the cell (the Illinois rule), as solveY.
 */
function mixSolve(v: View, rho: number, which: 'e' | 'p', goal: number): Mix {
  const at = (y: number): [number, Mix] => {
    const q = mixState(v, rho, y);
    return [(which === 'e' ? q.s.e : q.s.p) - goal, q];
  };
  let lo = 0;
  let hi = NT - 1;
  let [glo, q] = at(lo);
  if (!(glo < 0)) return q;
  let qhi: Mix;
  let ghi: number;
  [ghi, qhi] = at(hi);
  if (!(ghi > 0)) return qhi;
  while (hi - lo > 1) {
    const mid = (lo + hi) >> 1;
    const [gm] = at(mid);
    if (gm <= 0) [lo, glo] = [mid, gm];
    else [hi, ghi] = [mid, gm];
  }
  let a0 = lo;
  let a1 = hi;
  let side = 0;
  let y = lo + (ghi > glo ? -glo / (ghi - glo) : 0.5);
  for (let k = 0; k < ANEOS_MIX_Y; k++) {
    const [f] = at(y);
    if (f > 0) {
      a1 = y;
      ghi = f;
      if (side === 1) glo *= 0.5;
      side = 1;
    } else {
      a0 = y;
      glo = f;
      if (side === -1) ghi *= 0.5;
      side = -1;
    }
    y = ghi > glo ? a0 - (glo * (a1 - a0)) / (ghi - glo) : 0.5 * (a0 + a1);
  }
  return mixState(v, rho, Math.min(Math.max(y, 0), NT - 1));
}

/** The least energy per gram (erg/g) a state of density rho may have: the table's lowest isotherm's (eos_eint_floor in eos/aneos.wgsl). */
export function aneosEnergyFloor(t: AneosTable, rho: number, xb = 0): number {
  const v = view(t, xb);
  if (!single(v)) return mixState(v, rho, 0).s.e;
  const o = only(v);
  const a = atX(rho);
  return cold(o, a)[0] + Math.exp(column(o, NT, a)[0]);
}

/** The state of density rho (g/cm^3) and energy e (erg/g, with the table's offset), at mass fraction xb of the table's second material. */
export function aneosFromE(t: AneosTable, rho: number, e: number, xb = 0, its?: number): AneosState {
  const v = view(t, xb);
  if (!single(v)) return mixSolve(v, rho, 'e', e).s;
  const o = only(v);
  const a = atX(rho);
  const eth = e - cold(o, a)[0];
  const y = eth > 0 ? solveY(o, NT, a, Math.log(eth), its) : 0;
  return stateAt(o, a, y, rho);
}

/** The state of density rho and pressure p (dyn/cm^2). */
export function aneosFromP(t: AneosTable, rho: number, p: number, xb = 0, its?: number): AneosState {
  const v = view(t, xb);
  if (!single(v)) return mixSolve(v, rho, 'p', p).s;
  const o = only(v);
  const a = atX(rho);
  return stateAt(o, a, solveY(o, 0, a, Math.asinh(p / (PS * a.thin)), its), rho);
}

/** The state of density rho and temperature T (K). */
export function aneosFromT(t: AneosTable, rho: number, T: number, xb = 0): AneosState {
  const v = view(t, xb);
  const y = Math.min(Math.max((Math.log10(T) - Y0) / D, 0), NT - 1);
  if (!single(v)) return mixState(v, rho, y).s;
  return stateAt(only(v), atX(rho), y, rho);
}

/** A state on a principal Hugoniot: its temperature (K), pressure (dyn/cm^2), and particle and shock speeds (cm/s). */
export interface HugoniotState {
  rho: number;
  T: number;
  p: number;
  up: number;
  us: number;
}

/**
 * The principal Hugoniot of a table's material from rest at density rho0 (g/cm^3) and
 * temperature T0 (K), at density rho > rho0: the temperature at which the Rankine-Hugoniot
 * energy condition e - e0 = (p + p0) (1 / rho0 - 1 / rho) / 2 holds (bisection in ln T, from
 * the coldest temperature up), then up = sqrt((p - p0) (1 / rho0 - 1 / rho)) and
 * us = up / (1 - rho0 / rho). Null where no temperature of the table meets it.
 */
export function aneosHugoniot(t: AneosTable, rho0: number, T0: number, rho: number): HugoniotState | null {
  const s0 = aneosFromT(t, rho0, T0);
  const dv = 1 / rho0 - 1 / rho;
  const g = (lt: number) => {
    const s = aneosFromT(t, rho, Math.exp(lt));
    return s.e - s0.e - 0.5 * (s.p + s0.p) * dv;
  };
  let lo = Math.log(ANEOS_T_MIN);
  let hi = Math.log(ANEOS_T_MAX);
  if (g(lo) > 0 || g(hi) < 0) return null;
  for (let k = 0; k < 60; k++) {
    const mid = 0.5 * (lo + hi);
    if (g(mid) > 0) hi = mid;
    else lo = mid;
  }
  const T = Math.exp(0.5 * (lo + hi));
  const p = aneosFromT(t, rho, T).p;
  const up = Math.sqrt(Math.max(p - s0.p, 0) * dv);
  return { rho, T, p, up, us: up / (1 - rho0 / rho) };
}

/** The state on the principal Hugoniot (aneosHugoniot) that a particle speed up (cm/s) drives: bisection in the density. */
export function aneosHugoniotAtUp(t: AneosTable, rho0: number, T0: number, up: number): HugoniotState | null {
  let lo = rho0 * (1 + 1e-6);
  // The densest compression the table holds a Hugoniot state for (the hottest are past its 1e6 K).
  let hi = Math.min(rho0 * 6, ANEOS_RHO_MAX);
  let top = aneosHugoniot(t, rho0, T0, hi);
  while (!top && hi > lo * 1.01) top = aneosHugoniot(t, rho0, T0, (hi = lo + 0.9 * (hi - lo)));
  if (!top || top.up < up) return null;
  for (let k = 0; k < 60; k++) {
    const mid = 0.5 * (lo + hi);
    const h = aneosHugoniot(t, rho0, T0, mid);
    if (h && h.up < up) lo = mid;
    else hi = mid;
  }
  return aneosHugoniot(t, rho0, T0, 0.5 * (lo + hi));
}

/**
 * What a view shows besides the state: the specific entropy, erg/g/K (ANEOS's zero), and the
 * fraction of the mass in vapor, 0 to 1 (eos/aneos_diag.ts says how both are found), at density
 * rho (g/cm^3) and energy e (erg/g, with the table's offset). The shader's an_diag.
 */
export function aneosDiag(t: AneosTable, rho: number, e: number, xb = 0): { s: number; vapor: number } {
  const v0 = view(t, xb);
  if (!single(v0)) {
    // A mixed cell: its two levels at the densities its balance gives them, by mass.
    const q = mixSolve(v0, rho, 'e', e);
    const y = Math.min(Math.max((Math.log10(q.s.T) - Y0) / D, 0), NT - 1);
    const out = { s: 0, vapor: 0 };
    for (let k = 0; k < 2; k++) {
      const d = diagAt(levelView(v0.d, k === 0 ? v0.lo : v0.hi), atX(Math.exp(q.lnr[k])), y);
      const m = k === 0 ? 1 - v0.w : v0.w;
      out.s += m * d.s;
      out.vapor += m * d.vapor;
    }
    return out;
  }
  const v = only(v0);
  const a = atX(rho);
  const eth = e - cold(v, a)[0];
  const y = eth > 0 ? solveY(v, NT, a, Math.log(eth)) : 0;
  return diagAt(v, a, y);
}

function diagAt(v: View, a: AtX, y: number): { s: number; vapor: number } {
  const j = Math.min(Math.floor(y), NT - 2);
  const tt = y - j;
  const out = [0, 0];
  for (let c = 0; c < 2; c++) {
    const r0 = (1 - tt) * tex(v, ANEOS_DIAG + j, a.i, c) + tt * tex(v, ANEOS_DIAG + j + 1, a.i, c);
    const r1 = (1 - tt) * tex(v, ANEOS_DIAG + j, a.i + 1, c) + tt * tex(v, ANEOS_DIAG + j + 1, a.i + 1, c);
    out[c] = (1 - a.u) * r0 + a.u * r1;
  }
  return { s: out[0], vapor: out[1] };
}

// ---- Two materials ----

/** Slopes m of the values f along a line (per grid step), limited as tools/eos/aneos_table.py limits them. */
function limitLine(f: Float64Array, m: Float64Array, n: number, o: number, step: number) {
  for (let k = 0; k < n; k++) {
    const here = f[o + k * step];
    const dm = k > 0 ? here - f[o + (k - 1) * step] : f[o + step] - here;
    const dp = k < n - 1 ? f[o + (k + 1) * step] - here : dm;
    const i = o + k * step;
    if (!(dm * dp > 0)) m[i] = 0;
    else {
      const cap = 3 * Math.min(Math.abs(dm), Math.abs(dp));
      const s = Math.sign(dp);
      m[i] = s * Math.min(Math.max(s * m[i], 0), cap);
    }
  }
}

/**
 * The tables of a pair: at each node and each mass fraction X of the second material, the two
 * share the volume so that their pressures are equal at the node's temperature,
 *   (1 - X) / rho_a + X / rho_b = 1 / rho,   p_a(rho_a, T) = p_b(rho_b, T),
 * found by bisection on how the volume is shared: u = ln(phi / (1 - phi)) for the first's share
 * phi, so that rho_a = (1 - X) rho / phi and rho_b = X rho / (1 - phi) are both held to rounding
 * however small either share (a thin vapor of one around drops of the other is a share of
 * 1e-9; found by rho_a instead, the drops' density was right to a part in a thousand and their
 * pressure, 1e12 dyn/cm^2 times that, was noise of 1e4 to 1e9 in a mixture whose pressure is
 * nothing). The first's pressure falls as its share grows and the second's rises. The mixture's
 * pressure is the lesser of the two where the bisection ends (at the edge of a condensed phase
 * one of them is a cliff), and its energy the two's by mass. Its node slopes are differences
 * of its own nodes, limited as a material's are, and it has no cross derivative.
 *
 * The search takes 57 million pressures, seconds of work, so it goes column by column
 * (pairColumn), which workers can share (buildPairInWorkers).
 */
export function buildPair(ta: Float32Array, tb: Float32Array, columns = Array.from({ length: PAIR_COLUMNS }, (_, k) => pairColumn(ta, tb, k))): Float32Array {
  const out = new Float32Array((ANEOS_INTERVALS + 1) * NR * W * 4);
  out.set(ta, 0);
  out.set(tb, ANEOS_INTERVALS * NR * W * 4);
  const psi = new Float64Array(NR * NT);
  const lam = new Float64Array(NR * NT);
  const sx = new Float64Array(NR * NT);
  const sy = new Float64Array(NR * NT);
  const top = NR - 1;
  for (let l = 1; l < ANEOS_INTERVALS; l++) {
    const base = l * NR * W * 4;
    // The cold curve is the lowest isotherm's.
    const { ec } = columns[(l - 1) * NT];
    for (let j = 0; j < NT; j++) {
      const c = columns[(l - 1) * NT + j];
      for (let i = 0; i < NR; i++) {
        psi[i * NT + j] = Math.asinh(c.p[i] / PS);
        lam[i * NT + j] = Math.log(Math.max(c.e[i] - ec[i], 1e-30));
        const q = base + (i * W + ANEOS_DIAG + j) * 4;
        out[q] = c.s[i];
        out[q + 1] = c.vapor[i];
      }
    }
    for (const [off, f] of [[0, psi], [NT, lam]] as const) {
      // Slopes by central differences of the nodes, then limited, along x and along y.
      for (let i = 0; i < NR; i++)
        for (let j = 0; j < NT; j++) {
          const o = i * NT + j;
          sx[o] = i > 0 && i < top ? 0.5 * (f[o + NT] - f[o - NT]) : i === 0 ? f[o + NT] - f[o] : f[o] - f[o - NT];
          sy[o] = j > 0 && j < NT - 1 ? 0.5 * (f[o + 1] - f[o - 1]) : j === 0 ? f[o + 1] - f[o] : f[o] - f[o - 1];
        }
      for (let j = 0; j < NT; j++) limitLine(f, sx, NR, j, NT);
      for (let i = 0; i < NR; i++) limitLine(f, sy, NT, i * NT, 1);
      for (let i = 0; i < NR; i++)
        for (let j = 0; j < NT; j++) {
          const o = i * NT + j;
          const q = base + (i * W + off + j) * 4;
          out[q] = f[o];
          out[q + 1] = sx[o];
          out[q + 2] = sy[o];
          out[q + 3] = 0;
        }
    }
    for (let i = 0; i < NR; i++) {
      const q = base + (i * W + 2 * NT) * 4;
      out[q] = ec[i];
      out[q + 1] = i > 0 && i < top ? 0.5 * (ec[i + 1] - ec[i - 1]) : i === 0 ? ec[1] - ec[0] : ec[top] - ec[top - 1];
    }
  }
  return out;
}

/** Columns pairColumn has: NT node temperatures at each mass fraction between the two materials. */
const PAIR_COLUMNS = (ANEOS_INTERVALS - 1) * NT;

/** The mixture along the rows of one column: pressure, energy, entropy and vapor fraction, and its cold curve. */
interface PairColumn {
  p: Float64Array;
  e: Float64Array;
  s: Float64Array;
  vapor: Float64Array;
  ec: Float64Array;
}

/** Column k of a pair's tables (buildPair): temperature k mod NT, mass fraction by k / NT. */
export function pairColumn(ta: Float32Array, tb: Float32Array, k: number): PairColumn {
  const j = k % NT;
  const X = (Math.floor(k / NT) + 1) / ANEOS_INTERVALS;
  const la = Math.log10(1 - X);
  const lb = Math.log10(X);
  const top = NR - 1;
  // A material along x at a node column: the value by the cubic through the rows. A column's
  // values and slopes are first gathered together.
  const gather = (d: Float32Array, col: number): Float64Array => {
    const c = new Float64Array(2 * NR);
    for (let i = 0; i < NR; i++) {
      c[2 * i] = d[(i * W + col) * 4];
      c[2 * i + 1] = d[(i * W + col) * 4 + 1];
    }
    return c;
  };
  const along = (c: Float64Array, x: number): number => {
    const xc = Math.min(Math.max(x, 0), NR - 1.0001);
    const i = Math.floor(xc);
    // (eos/table.ts hermite, without its array: this is most of the work.)
    const t = xc - i;
    const t2 = t ** 2;
    const t3 = t ** 3;
    return (2 * t3 - 3 * t2 + 1) * c[2 * i] + (t3 - 2 * t2 + t) * c[2 * i + 1] + (-2 * t3 + 3 * t2) * c[2 * i + 2] + (t3 - t2) * c[2 * i + 3];
  };
  // Pressure at x (a row place, any value); as a gas below the table (whose rows are 0.025 dex
  // apart at its foot: eos/aneos_grid.ts).
  const pOf = (c: Float64Array, x: number): number => PS * Math.sinh(along(c, x)) * (x < 0 ? 10 ** (x * D) : 1);
  const [pa, pb] = [gather(ta, j), gather(tb, j)];
  const [ea, eb] = [gather(ta, NT + j), gather(tb, NT + j)];
  const [ca, cb] = [gather(ta, 2 * NT), gather(tb, 2 * NT)];
  // The diagnostic block (entropy, vapor fraction) of the mixture: the two's by mass, each read
  // between its rows at its own density.
  const lin = (d: Float32Array, x: number, c: number): number => {
    const xc = Math.min(Math.max(x, 0), NR - 1.0001);
    const i = Math.floor(xc);
    const u = xc - i;
    return (1 - u) * d[(i * W + ANEOS_DIAG + j) * 4 + c] + u * d[((i + 1) * W + ANEOS_DIAG + j) * 4 + c];
  };
  const out: PairColumn = { p: new Float64Array(NR), e: new Float64Array(NR), s: new Float64Array(NR), vapor: new Float64Array(NR), ec: new Float64Array(NR) };
  for (let i = 0; i < NR; i++) {
    // As row places: rho_a = (1 - X) rho / phi and rho_b = X rho / (1 - phi), with
    // phi = 1 / (1 + exp(-u)). A density past the table's densest reads as its densest.
    const lx = aneosXOfU(i).x;
    const xaOf = (u: number): number => Math.min(aneosUOfX(lx + la + Math.log10(1 + Math.exp(-u))).u, top);
    const xbOf = (u: number): number => Math.min(aneosUOfX(lx + lb + Math.log10(1 + Math.exp(u))).u, top);
    let lo = -60;
    let hi = 60;
    for (let n = 0; n < 52; n++) {
      const u = 0.5 * (lo + hi);
      if (pOf(pa, xaOf(u)) > pOf(pb, xbOf(u))) lo = u;
      else hi = u;
    }
    const u = 0.5 * (lo + hi);
    const xa = xaOf(u);
    const xb = xbOf(u);
    const eca = along(ca, Math.max(xa, 0));
    const ecb = along(cb, Math.max(xb, 0));
    out.p[i] = Math.min(pOf(pa, xa), pOf(pb, xb));
    out.ec[i] = (1 - X) * eca + X * ecb;
    out.e[i] = (1 - X) * (eca + Math.exp(along(ea, xa))) + X * (ecb + Math.exp(along(eb, xb)));
    out.s[i] = (1 - X) * lin(ta, xa, 0) + X * lin(tb, xb, 0);
    out.vapor[i] = (1 - X) * lin(ta, xa, 1) + X * lin(tb, xb, 1);
  }
  return out;
}

/** buildPair with its columns made by as many workers as there are cores to spare, each given more as it hands some in. Rejects where there are none. */
async function buildPairInWorkers(ta: Float32Array, tb: Float32Array): Promise<Float32Array> {
  const columns: PairColumn[] = [];
  const workers: Worker[] = [];
  const CHUNK = 6;
  let next = 0;
  try {
    const count = Math.min(12, navigator.hardwareConcurrency - 1);
    await Promise.all(Array.from({ length: count }, () => new Promise<void>((resolve, reject) => {
      const w = new Worker(new URL('./pair_worker.ts', import.meta.url), { type: 'module' });
      workers.push(w);
      let mine: number[] = [];
      const feed = (tables?: [Float32Array, Float32Array]) => {
        mine = Array.from({ length: Math.min(CHUNK, PAIR_COLUMNS - next) }, (_, i) => next + i);
        next += mine.length;
        if (mine.length) w.postMessage({ tables, columns: mine });
        else resolve();
      };
      w.onmessage = (e: MessageEvent<PairColumn[]>) => {
        e.data.forEach((c, i) => (columns[mine[i]] = c));
        feed();
      };
      w.onerror = reject;
      feed([ta, tb]);
    })));
  } finally {
    for (const w of workers) w.terminate();
  }
  if (columns.length < PAIR_COLUMNS) throw new Error('no workers');
  return buildPair(ta, tb, columns);
}

/** How a pair shares a cell at density rho, temperature T and mass fraction X of the second: the two densities and pressures (for the tests). */
export function aneosSplit(a: AneosTable, b: AneosTable, rho: number, T: number, X: number): { rhoA: number; rhoB: number; pA: number; pB: number } {
  // By the share of the volume, as buildPair does (which says why).
  const ra = (u: number): number => Math.min((1 - X) * rho * (1 + Math.exp(-u)), ANEOS_RHO_MAX);
  const rb = (u: number): number => Math.min(X * rho * (1 + Math.exp(u)), ANEOS_RHO_MAX);
  let lo = -60;
  let hi = 60;
  for (let k = 0; k < 80; k++) {
    const u = 0.5 * (lo + hi);
    if (aneosFromT(a, ra(u), T).p > aneosFromT(b, rb(u), T).p) lo = u;
    else hi = u;
  }
  const u = 0.5 * (lo + hi);
  return { rhoA: ra(u), rhoB: rb(u), pA: aneosFromT(a, ra(u), T).p, pB: aneosFromT(b, rb(u), T).p };
}

// ---- The GPU ----

/**
 * Ready a device for runs with the table of `key`: loaded (and built, for a pair), uploaded
 * once, and made the device's EOS_TAB (eos/table.ts bindTable) for the bind groups made from
 * here on.
 */
export async function prepareAneos(device: GPUDevice, key: string): Promise<void> {
  bindTable(device, `aneos ${key}`, await loadAneos(key));
}
