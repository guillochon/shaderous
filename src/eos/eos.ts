// Float64 mirrors of the WGSL equation-of-state modules, used to build initial conditions,
// by the CPU reference solver, and by the tests.
import { meanMolecularWeight, nuclearAverages, COMPOSITIONS, type Composition } from '../units/composition';
import { SI } from '../units/constants';
import { eosConstants, kelvinPerCodeT, toCode, unitOf, type UnitSystem } from '../units/units';
import { helmCoulombCold, helmSolve, helmThermo } from './helmholtz';
import { HHE_TABLES_SAY, hheSolve, hheSound2, hheTableFor, hheThermo } from './hhe';
import { ANEOS_MATERIALS, aneosDiag, aneosFromE, aneosFromP, aneosFromT, aneosKey, aneosTable } from './aneos';

export type EosKind = 'ideal' | 'barotropic' | 'liquid' | 'gas_radiation' | 'degenerate' | 'ionizing' | 'helmholtz' | 'hhe' | 'aneos';

/** The kind carries an energy of its own: its pressure is not a function of the density alone. */
export const eosHasEnergy = (kind: EosKind): boolean => kind !== 'barotropic' && kind !== 'liquid';

export interface EosParams {
  gamma: number;
  K: number; // barotropic constant (c_s^2 when gamma = 1)
  R: number; // gas constant in code units
  arad: number; // radiation constant in code units
  /** degenerate electrons (eos/degenerate.wgsl): the density at which p_F = m_e c, and the pressure scale A */
  degRho: number;
  degP: number;
  /**
   * Comoving coordinates: a^3 at which the CPU's conversions (initial conditions) take the
   * state's comoving densities, set by configFor to the starting scale factor's. The shaders
   * take theirs from the clock (comovingEosSlot).
   */
  comovingA3?: number;
  /**
   * Hydrogen ionization (eos/ionizing.wgsl): particles per atomic mass unit from hydrogen nuclei
   * and from the other species, both times the composition's mu; 13.6 eV / k in code
   * temperature; and the Saha density.
   */
  ionH: number;
  ionOther: number;
  ionT: number;
  ionRho: number;
  /**
   * The tabulated white dwarf equation of state (eos/helmholtz.wgsl), which works in cgs: g/cm^3,
   * erg/g and kelvin per code unit of density, specific energy and temperature; and the
   * reference composition's mu, Ye and ions per atomic mass unit (1 / Abar, which is
   * 1 / mu - Ye: the shader derives it from those two). helmCoulomb multiplies the ions'
   * Coulomb energy (eos/helmholtz.ts): 1 for all of it, 0 for none. helmRho, helmE and helmT are
   * also the cgs conversions of hydrogen and helium's table (eos/hhe.wgsl).
   */
  helmRho: number;
  helmE: number;
  helmT: number;
  helmMu: number;
  helmYe: number;
  helmIons: number;
  helmCoulomb: number;
  /**
   * Hydrogen and helium (eos/hhe.wgsl): the hydrogen mass fraction of the run's composition,
   * which picks the table (eos/hhe.ts, hheTableFor), and the multiplier of the radiation term
   * a T^4 (1, or 0 for gas alone; left out too while radiation transport carries it, arad = 0).
   */
  hheX: number;
  hheRad: number;
  /**
   * The weakly compressible liquid (eos/liquid.wgsl), p = c0^2 (rho - rho0): the density at
   * which its pressure is zero, and its sound speed.
   */
  liqRho: number;
  liqC: number;
  /**
   * ANEOS materials (eos/aneos.wgsl), by their place in ANEOS_MATERIALS: the run's material,
   * and a second one where the run holds two (-1 for none), whose mass fraction in a cell is
   * its second species' (species/mixture.ts). The conversions to cgs are helmRho, helmE and helmT.
   */
  aneosA: number;
  aneosB: number;
}

/** The key of the ANEOS table a run's parameters ask for (eos/aneos.ts). */
export function aneosKeyOf(p: Pick<EosParams, 'aneosA' | 'aneosB'>): string {
  const a = ANEOS_MATERIALS[p.aneosA] ?? ANEOS_MATERIALS[0];
  return aneosKey(a, p.aneosB >= 0 ? ANEOS_MATERIALS[p.aneosB] : null);
}

/** The equation of state `e` (of proper quantities) for a state of comoving ones, a^3 = `s` times them. */
export function comovingEos(e: Eos, s: number): Eos {
  return {
    ...e,
    pressure: (rho, eint) => s * e.pressure(rho / s, eint / s),
    soundSpeed: (rho, p) => e.soundSpeed(rho / s, p / s),
    eintFromP: (rho, p) => s * e.eintFromP(rho / s, p / s),
    temperature: (rho, eint) => e.temperature(rho / s, eint / s),
    eintFromT: (rho, T) => s * e.eintFromT(rho / s, T),
  };
}

export interface Eos {
  kind: EosKind;
  hasEnergy: boolean;
  params: EosParams;
  pressure(rho: number, eint: number): number;
  soundSpeed(rho: number, p: number): number;
  eintFromP(rho: number, p: number): number;
  temperature(rho: number, eint: number): number;
  eintFromT(rho: number, T: number): number;
  /** ANEOS only: the specific entropy, J/(kg K), and the vapor mass fraction, as the view's fields (eos/aneos_diag.ts). */
  diagnostics?(rho: number, eint: number): { entropy: number; vapor: number };
}

export const EOS_MODULES: Record<EosKind, string> = {
  ideal: 'eos/ideal.wgsl',
  barotropic: 'eos/barotropic.wgsl',
  liquid: 'eos/liquid.wgsl',
  gas_radiation: 'eos/gas_radiation.wgsl',
  degenerate: 'eos/degenerate.wgsl',
  ionizing: 'eos/ionizing.wgsl',
  helmholtz: 'eos/helmholtz.wgsl',
  hhe: 'eos/hhe.wgsl',
  aneos: 'eos/aneos.wgsl',
};

/** The functions of the equation-of-state interface that take densities (docs/numerics.md section 9). */
const EOS_SCALED = ['pressure', 'sound_speed', 'eint_from_p', 'temperature', 'eint_from_T', 'eint_floor', 'face', 'prim'];

/**
 * The equation-of-state slot of a run in comoving coordinates (docs/numerics.md
 * section 22). The state's densities and pressures are comoving, a^3 times the proper ones, while
 * specific energies and temperatures are proper; an equation of state relates proper
 * quantities. So the module's functions are renamed eosp_* and called through wrappers that
 * divide by a^3 on the way in and multiply on the way out, a^3 being cosmo_a3()
 * (hydro/common.wgsl). Every caller, the predictor's and the display's included, then goes
 * through them. An ideal gas's p = (gamma - 1) rho e is the same in both, so its module is used
 * as it stands. EOS_SCALES tells the expansion drag (gravity/frame_cosmo.wgsl) which it has, and
 * eos_pressure_a3 gives the comoving pressure at another scale factor.
 */
export function comovingEosSlot(kind: EosKind, files: Record<string, string>): string {
  const path = EOS_MODULES[kind];
  if (kind === 'ideal') {
    return `#include "${path}"
const EOS_SCALES = false;
fn eos_pressure_a3(rho: f32, eint: f32, a3: f32) -> f32 { return eos_pressure(rho, eint); }
`;
  }
  const re = new RegExp(`\\beos_(${EOS_SCALED.join('|')})\\b`, 'g');
  const src = files[path].replace(re, 'eosp_$1');
  return `// ---- ${path}, renamed to eosp_* (src/eos/eos.ts comovingEosSlot)
${src}
// ---- comoving wrappers
const EOS_SCALES = true;
fn eos_pressure_a3(rho: f32, eint: f32, a3: f32) -> f32 { return a3 * eosp_pressure(rho / a3, eint / a3); }
fn eos_pressure(rho: f32, eint: f32) -> f32 { return eos_pressure_a3(rho, eint, cosmo_a3()); }
fn eos_sound_speed(rho: f32, p: f32) -> f32 { let s = cosmo_a3(); return eosp_sound_speed(rho / s, p / s); }
fn eos_eint_from_p(rho: f32, p: f32) -> f32 { let s = cosmo_a3(); return s * eosp_eint_from_p(rho / s, p / s); }
fn eos_temperature(rho: f32, eint: f32) -> f32 { let s = cosmo_a3(); return eosp_temperature(rho / s, eint / s); }
fn eos_eint_from_T(rho: f32, T: f32) -> f32 { let s = cosmo_a3(); return s * eosp_eint_from_T(rho / s, T); }
fn eos_eint_floor(rho: f32) -> f32 { let s = cosmo_a3(); return s * eosp_eint_floor(rho / s); }
fn eos_face(rho: f32, p: f32) -> vec2<f32> { let s = cosmo_a3(); let r = eosp_face(rho / s, p / s); return vec2<f32>(r.x, s * r.y); }
fn eos_prim(rho: f32, eint: f32) -> vec2<f32> { let s = cosmo_a3(); let r = eosp_prim(rho / s, eint / s); return vec2<f32>(s * r.x, r.y); }
`;
}

export const EOS_LABELS: Record<EosKind, string> = {
  ideal: 'Ideal gas',
  barotropic: 'Barotropic',
  liquid: 'Liquid (weakly compressible)',
  gas_radiation: 'Gas + radiation',
  degenerate: 'Gas + radiation + degenerate electrons',
  ionizing: 'Ionizing hydrogen (Saha)',
  helmholtz: 'White dwarf matter (tabulated electrons, Helmholtz)',
  hhe: 'Hydrogen and helium (H2, ionization)',
  aneos: 'Rock, iron and water (tabulated, ANEOS)',
};

export const defaultEosParams = (): EosParams => ({
  gamma: 5 / 3, K: 1, R: 1, arad: 1, degRho: 1, degP: 1, ...ionParams(COMPOSITIONS.solar), ionT: 1, ionRho: 1,
  helmRho: 1, helmE: 1, helmT: 1, helmMu: 1.75, helmYe: 0.5, helmIons: 1 / 14, helmCoulomb: 1, hheX: hydrogenFraction(COMPOSITIONS.solar), hheRad: 1, liqRho: 1, liqC: 10, aneosA: 0, aneosB: -1,
});

/** The first vec4 of equation-of-state constants (Params.eos in hydro/common.wgsl). */
export function eosConstants1(kind: EosKind, p: EosParams): number[] {
  if (kind === 'helmholtz') return [p.helmRho, p.helmE, p.helmT, p.helmMu];
  if (kind === 'hhe') return [p.helmRho, p.helmE, p.helmT, hheRadiation(p)];
  if (kind === 'aneos') return [p.helmRho, p.helmE, p.helmT, 0];
  if (kind === 'liquid') return [p.liqRho, p.liqC, 0, 0];
  return [p.gamma, p.K, p.R, p.arad];
}

/** The second vec4 of equation-of-state constants (Params.eos2 in hydro/common.wgsl). */
export function eosConstants2(kind: EosKind, p: EosParams): number[] {
  if (kind === 'degenerate') return [p.degRho, p.degP, 0, 0];
  if (kind === 'helmholtz') return [p.degRho, p.degP, p.helmYe, p.helmCoulomb];
  if (kind === 'ionizing') return [p.ionH, p.ionOther, p.ionT, p.ionRho];
  return [0, 0, 0, 0];
}

/**
 * The mass fraction of hydrogen (atomic or molecular) in a composition, for hydrogen and
 * helium's table, which counts all that is not hydrogen as helium: -1 (no table) unless
 * nine tenths of the mass is hydrogen or helium.
 */
function hydrogenFraction(c: Composition): number {
  let h = 0;
  let he = 0;
  c.species.forEach((s, i) => {
    if (s.name === 'h1' || s.name === 'h2') h += c.X[i];
    else if (s.name === 'he3' || s.name === 'he4') he += c.X[i];
  });
  return h + he >= 0.9 ? h : -1;
}

/** The multiplier of hydrogen and helium's radiation term as the run has it: none while arad is 0. */
const hheRadiation = (p: EosParams): number => (p.arad > 0 ? p.hheRad : 0);

/**
 * Why a run with hydrogen and helium's tabulated equation of state cannot go as configured, or
 * null: the table is for gas of hydrogen and helium.
 */
export function hheUnsupported(kind: EosKind, p: EosParams, composition = 'this composition'): string | null {
  if (kind !== 'hhe' || hheTableFor(p.hheX)) return null;
  return `it is for ${HHE_TABLES_SAY}, not ${composition}`;
}

/** Particles per atomic mass unit from hydrogen nuclei and from everything else, times mu. */
function ionParams(c: Composition): { ionH: number; ionOther: number } {
  const mu = meanMolecularWeight(c);
  const ih = c.species.findIndex((s) => s.name === 'h1');
  let other = 0;
  c.species.forEach((s, i) => {
    if (i === ih) return;
    const z = c.ionization === 'full' ? s.Z : c.ionization === 'neutral' ? 0 : c.ionization[i];
    other += (c.X[i] * (1 + z)) / s.A;
  });
  return { ionH: mu * (ih >= 0 ? c.X[ih] : 0), ionOther: mu * other };
}

/**
 * The constants of the degenerate and ionizing equations of state for a problem's composition
 * (default: solar) and, if it has them, its units (which also fix the radiation constant). A
 * scale-free problem keeps code-unit values of 1 for the physical scales, which the user can
 * change.
 */
export function physicalEosParams(units: UnitSystem | undefined, comp: Composition = COMPOSITIONS.solar): Partial<EosParams> {
  const out: Partial<EosParams> = { ...ionParams(comp), hheX: hydrogenFraction(comp) };
  if (!units) return out;
  Object.assign(out, eosConstants(units, comp)); // the gas constant (1) and the radiation constant
  const mu = meanMolecularWeight(comp);
  const { ye } = nuclearAverages(comp);
  const mec = SI.me * SI.c;
  out.degRho = toCode(units, 'density', ((SI.mu * 8 * Math.PI) / 3) * (mec / SI.h) ** 3 / ye);
  out.degP = toCode(units, 'pressure', (Math.PI * SI.me ** 4 * SI.c ** 5) / (3 * SI.h ** 3));
  out.ionT = SI.chiH / SI.kB / kelvinPerCodeT(units, mu);
  out.ionRho = toCode(units, 'density', mu * SI.mu * ((2 * Math.PI * SI.me * SI.chiH) / SI.h ** 2) ** 1.5);
  out.helmRho = unitOf(units, 'density') * 1e-3;
  out.helmE = unitOf(units, 'specificEnergy') * 1e4;
  out.helmT = kelvinPerCodeT(units, mu);
  out.helmMu = mu;
  out.helmYe = ye;
  out.helmIons = 1 / mu - ye;
  return out;
}

/** (f(x), g(x)) of the degenerate electron gas, split as deg_fg in eos/degenerate.wgsl. */
export function degFG(x: number): [number, number] {
  if (x < 0.5) {
    const x2 = x * x;
    let xp = x2 * x2 * x;
    let c = 1;
    let b = 0.5;
    let f = 0;
    let g = 0;
    for (let k = 0; k < 12; k++) {
      const n = 5 + 2 * k;
      f += (8 * c * xp) / n;
      g += (8 * b - (8 * c) / n) * xp;
      c *= -(2 * k + 1) / (2 * k + 2);
      b *= (0.5 - (k + 1)) / (k + 2);
      xp *= x2;
    }
    return [f, g];
  }
  const s = Math.sqrt(1 + x * x);
  const f = x * (2 * x * x - 3) * s + 3 * Math.asinh(x);
  return [f, 8 * x ** 3 * (s - 1) - f];
}

/** Gamma_1 of gas plus radiation from the gas share of the pressure (eos/quartic.wgsl). */
function gamma1GasRad(beta: number, gamma: number): number {
  const g1 = gamma - 1;
  const k = 4 - 3 * beta;
  return beta + (k * k * g1) / (beta + 12 * g1 * (1 - beta));
}

/** Root of A T^4 + B T = C; same iteration as eos_quartic in gas_radiation.wgsl. */
export function quartic(A: number, B: number, C: number, iters = 8): number {
  let T = C / B;
  if (A > 0) T = Math.min(T, Math.sqrt(Math.sqrt(C / A)));
  for (let i = 0; i < iters; i++) {
    const T3 = T * T * T;
    T = (3 * A * T3 * T + C) / (4 * A * T3 + B);
  }
  return T;
}

/**
 * The constants of an equation of state for a cell of a mixture with moments `k`
 * (species/mixture.ts), as the WGSL modules derive them with a varying composition: gamma is
 * 1 + k[0] / k[3], the gas constant is scaled by k[0], the degenerate electrons' density scale
 * divided by k[1] (Ye relative to the reference's), and the ionizing gas's hydrogen nuclei are
 * k[2] and its other particles k[0] - zh1 k[2] (zh1 = 1 + z_H, hydrogenParticles()). The ideal
 * gas's temperature also takes k[0]; makeEos() applies that.
 */
export function mixtureParams(kind: EosKind, params: EosParams, k: readonly number[], zh1 = 2): EosParams {
  const out = { ...params };
  if (!eosHasEnergy(kind)) return out;
  out.gamma = 1 + k[0] / k[3];
  if (kind === 'gas_radiation' || kind === 'degenerate') out.R = params.R * k[0];
  if (kind === 'degenerate' || kind === 'helmholtz') out.degRho = params.degRho / k[1];
  if (kind === 'helmholtz') {
    out.helmYe = params.helmYe * k[1];
    out.helmIons = Math.max(k[0] / params.helmMu - out.helmYe, 1e-3);
  }
  if (kind === 'ionizing') {
    out.ionH = k[2];
    out.ionOther = k[0] - zh1 * k[2];
  }
  return out;
}

/**
 * An equation of state. With moments `k` (species/mixture.ts) it is that of a cell of a
 * mixture whose composition varies (`zh1` as for mixtureParams); without, the uniform one of
 * `params`.
 */
/**
 * The kinds whose eintFromP solves for it (a temperature by Newton's method on tables): the
 * initial conditions and the settling ask it once a cell, and most cells of a box with a star in
 * it are the same ambient gas.
 */
const SOLVED_EINT: ReadonlySet<EosKind> = new Set(['gas_radiation', 'ionizing', 'helmholtz', 'hhe', 'aneos']);
/** The kind's pressure comes of a solve for the temperature, cell by cell (microseconds a cell). */
export const eosSolves = (kind: EosKind): boolean => SOLVED_EINT.has(kind);

/**
 * eintFromP remembering its last two answers. It is a function of (rho, p) alone, so an answer
 * for the same two numbers is the answer: nothing is approximated. A row of ambient cells, or the
 * ambient gas between a star's cells, asks the same thing over and over (a 0.6 M_sun dwarf at
 * 128^3: 91% of the cells, and 20 s of a 28 s load).
 */
function rememberEint(eos: Eos): Eos {
  const f = eos.eintFromP;
  let r0 = NaN;
  let p0 = NaN;
  let e0 = 0;
  let r1 = NaN;
  let p1 = NaN;
  let e1 = 0;
  return {
    ...eos,
    eintFromP: (rho, p) => {
      if (rho === r0 && p === p0) return e0;
      if (rho === r1 && p === p1) {
        [r0, p0, e0, r1, p1, e1] = [r1, p1, e1, r0, p0, e0];
        return e0;
      }
      const e = f(rho, p);
      [r1, p1, e1] = [r0, p0, e0];
      [r0, p0, e0] = [rho, p, e];
      return e;
    },
  };
}

/**
 * makeEos for cell after cell of one run, the same equation of state for the same composition
 * moments: most cells share theirs (the ambient gas, a star's own), and an Eos of its own for each
 * left eintFromP nothing to remember (rememberEint). Exact: the moments are the key.
 */
export function eosForMoments(kind: EosKind, params: EosParams, zh1 = 2): (k: readonly number[]) => Eos {
  const seen = new Map<string, Eos>();
  return (k) => {
    const key = `${k[0]},${k[1]},${k[2]},${k[3]}`;
    let e = seen.get(key);
    if (!e) {
      if (seen.size >= 256) seen.clear();
      e = makeEos(kind, params, k, zh1);
      seen.set(key, e);
    }
    return e;
  };
}

export function makeEos(kind: EosKind, params: EosParams, k?: readonly number[], zh1 = 2): Eos {
  const eos = makeEosOf(kind, params, k, zh1);
  return SOLVED_EINT.has(kind) ? rememberEint(eos) : eos;
}

function makeEosOf(kind: EosKind, params: EosParams, k?: readonly number[], zh1 = 2): Eos {
  // Comoving coordinates: densities and pressures in, and energy densities out, are comoving,
  // a^3 times the proper ones the equation of state relates (comovingEosSlot).
  const s = params.comovingA3;
  if (s !== undefined && s !== 1 && kind !== 'ideal') return comovingEos(makeEos(kind, { ...params, comovingA3: undefined }, k, zh1), s);
  // ANEOS: a mixture's moment y is the mass fraction of the table's second material.
  if (kind === 'aneos') return aneosEos(params, k ? k[1] : 0);
  if (k) {
    const eos = makeEos(kind, mixtureParams(kind, params, k, zh1));
    if (kind !== 'ideal') return eos;
    const x = k[0];
    return { ...eos, temperature: (rho, eint) => eos.temperature(rho, eint) / x, eintFromT: (rho, T) => eos.eintFromT(rho, T * x) };
  }
  const { gamma: g, K, R, arad: a } = params;
  switch (kind) {
    case 'ideal':
      return {
        kind,
        hasEnergy: true,
        params,
        pressure: (_rho, eint) => (g - 1) * eint,
        soundSpeed: (rho, p) => Math.sqrt((g * p) / rho),
        eintFromP: (_rho, p) => p / (g - 1),
        temperature: (rho, eint) => ((g - 1) * eint) / rho,
        eintFromT: (rho, T) => (rho * T) / (g - 1),
      };
    case 'barotropic': {
      const pressure = (rho: number) => (g === 1 ? K * rho : K * Math.pow(rho, g));
      return {
        kind,
        hasEnergy: false,
        params,
        pressure,
        soundSpeed: (rho, p) => Math.sqrt((g * p) / rho),
        eintFromP: (_rho, p) => (g < 1.001 ? 1.5 * p : p / (g - 1)),
        temperature: (rho) => pressure(rho) / rho,
        eintFromT: (rho) => (g < 1.001 ? 1.5 : 1 / (g - 1)) * pressure(rho),
      };
    }
    case 'liquid': {
      const { liqRho: r0, liqC: c0 } = params;
      const k = r0 * c0 * c0;
      const pressure = (rho: number) => c0 * c0 * (rho - r0);
      // The elastic energy, to third order in p / (rho0 c0^2), as eos/liquid.wgsl has it.
      const elastic = (p: number) => 0.5 * k * (p / k) ** 2 * (1 - p / k / 3);
      return {
        kind,
        hasEnergy: false,
        params,
        pressure,
        soundSpeed: () => c0,
        eintFromP: (_rho, p) => elastic(p),
        temperature: () => c0 * c0,
        eintFromT: (rho) => elastic(pressure(rho)),
      };
    }
    case 'gas_radiation':
      return {
        kind,
        hasEnergy: true,
        params,
        pressure: (rho, eint) => {
          const T = quartic(a, (R * rho) / (g - 1), eint);
          return R * rho * T + (a * T ** 4) / 3;
        },
        soundSpeed: (rho, p) => {
          const T = quartic(a / 3, R * rho, p);
          const beta = Math.min(1, Math.max(0, (R * rho * T) / p));
          return Math.sqrt((gamma1GasRad(beta, g) * p) / rho);
        },
        eintFromP: (rho, p) => {
          const T = quartic(a / 3, R * rho, p);
          return (R * rho * T) / (g - 1) + a * T ** 4;
        },
        temperature: (rho, eint) => quartic(a, (R * rho) / (g - 1), eint),
        eintFromT: (rho, T) => (R * rho * T) / (g - 1) + a * T ** 4,
      };
    case 'degenerate': {
      const xOf = (rho: number) => Math.cbrt(rho / params.degRho);
      const deg = (rho: number): [number, number] => {
        const [f, gx] = degFG(xOf(rho));
        return [params.degP * f, params.degP * gx];
      };
      const thermalE = (rho: number, T: number) => (R * rho * T) / (g - 1) + a * T ** 4;
      return {
        kind,
        hasEnergy: true,
        params,
        pressure: (rho, eint) => {
          const [pd, ed] = deg(rho);
          const T = quartic(a, (R * rho) / (g - 1), Math.max(eint - ed, 0));
          return pd + R * rho * T + (a * T ** 4) / 3;
        },
        soundSpeed: (rho, p) => {
          const x = xOf(rho);
          const pd = params.degP * degFG(x)[0];
          const cd2 = (params.degP * 8 * x ** 5) / (3 * rho * Math.sqrt(1 + x * x));
          const pth = Math.max(p - pd, 0);
          let ct2 = 0;
          if (pth > 0) {
            const T = quartic(a / 3, R * rho, pth);
            ct2 = (gamma1GasRad(Math.min(1, Math.max(0, (R * rho * T) / pth)), g) * pth) / rho;
          }
          return Math.sqrt(cd2 + ct2);
        },
        eintFromP: (rho, p) => {
          const [pd, ed] = deg(rho);
          return ed + thermalE(rho, quartic(a / 3, R * rho, Math.max(p - pd, 0)));
        },
        temperature: (rho, eint) => quartic(a, (R * rho) / (g - 1), Math.max(eint - deg(rho)[1], 0)),
        eintFromT: (rho, T) => deg(rho)[1] + thermalE(rho, T),
      };
    }
    case 'ionizing':
      return ionizingEos(params);
    case 'helmholtz':
      return helmholtzEos(params);
    case 'hhe':
      return hheEos(params);
  }
}

/**
 * Float64 mirror of eos/aneos.wgsl in code units, at mass fraction xb of the table's second
 * material. Needs the table loaded (loadAneos in eos/aneos.ts, or loadEosTable in eos/tables.ts).
 */
function aneosEos(params: EosParams, xb: number): Eos {
  const { helmRho: cr, helmE: ce, helmT: cT } = params;
  // Asked for when first used: an equation of state may be made before its table has come.
  const key = aneosKeyOf(params);
  const t = () => aneosTable(key);
  const cp = cr * ce;
  return {
    kind: 'aneos',
    hasEnergy: true,
    params,
    pressure: (rho, eint) => aneosFromE(t(), rho * cr, (eint / rho) * ce, xb).p / cp,
    soundSpeed: (rho, p) => Math.sqrt(aneosFromP(t(), rho * cr, p * cp, xb).c2 / ce),
    eintFromP: (rho, p) => (rho * aneosFromP(t(), rho * cr, p * cp, xb).e) / ce,
    temperature: (rho, eint) => aneosFromE(t(), rho * cr, (eint / rho) * ce, xb).T / cT,
    eintFromT: (rho, T) => (rho * aneosFromT(t(), rho * cr, T * cT, xb).e) / ce,
    diagnostics: (rho, eint) => {
      const d = aneosDiag(t(), rho * cr, (eint / rho) * ce, xb);
      return { entropy: d.s * 1e-4, vapor: d.vapor };
    },
  };
}

/**
 * Float64 mirror of eos/helmholtz.wgsl in code units, with Newton's method run to convergence.
 * Needs the table loaded (loadHelmholtz in eos/helmholtz.ts).
 */
function helmholtzEos(params: EosParams): Eos {
  const { helmRho: cr, helmE: ce, helmT: cT, helmYe: ye, helmIons: ia, helmCoulomb: cm } = params;
  const xOf = (rho: number) => Math.cbrt(rho / params.degRho);
  // The zero-temperature matter: the electrons, and the cold part of the ions' Coulomb energy.
  // [pressure, energy density, dp/drho], code units.
  const deg = (rho: number): [number, number, number] => {
    const x = xOf(rho);
    const [f, gx] = degFG(x);
    const c = helmCoulombCold(rho * cr, ye, ia, cm);
    return [params.degP * f + (c.pr * rho) / ce, params.degP * gx + (c.e * rho) / ce, (params.degP * 8 * x ** 5) / (3 * rho * Math.sqrt(1 + x * x)) + c.dprho / ce];
  };
  const thermoAt = (rho: number, lnT: number) => helmThermo(rho * cr, lnT, ye, ia, cm);
  const lnTFromE = (rho: number, eint: number) => helmSolve(rho * cr, (Math.max(eint - deg(rho)[1], 0) / rho) * ce, ye, ia, false, cm);
  const lnTFromP = (rho: number, p: number) => helmSolve(rho * cr, (Math.max(p - deg(rho)[0], 0) / rho) * ce, ye, ia, true, cm);
  const lo = Math.log(1e4);
  const eintFromT = (rho: number, T: number) => {
    if (!(T > 0)) return deg(rho)[1];
    const lnT = Math.log(T * cT);
    const e = lnT < lo ? thermoAt(rho, lo).e * Math.exp(lnT - lo) : thermoAt(rho, Math.min(lnT, Math.log(1e11))).e;
    return deg(rho)[1] + (e * rho) / ce;
  };
  return {
    kind: 'helmholtz',
    hasEnergy: true,
    params,
    pressure: (rho, eint) => {
      const lnT = lnTFromE(rho, eint);
      return deg(rho)[0] + (Number.isFinite(lnT) ? (thermoAt(rho, lnT).pr * rho) / ce : 0);
    },
    soundSpeed: (rho, p) => {
      let c2 = deg(rho)[2];
      const lnT = lnTFromP(rho, p);
      if (Number.isFinite(lnT)) {
        const t = thermoAt(rho, lnT);
        c2 += (t.dprho + (t.dpr * t.dpr) / t.de) / ce;
      }
      return Math.sqrt(c2);
    },
    eintFromP: (rho, p) => {
      const lnT = lnTFromP(rho, p);
      return deg(rho)[1] + (Number.isFinite(lnT) ? (thermoAt(rho, lnT).e * rho) / ce : 0);
    },
    temperature: (rho, eint) => Math.exp(lnTFromE(rho, eint)) / cT,
    eintFromT,
  };
}

/**
 * Float64 mirror of eos/hhe.wgsl in code units, with Newton's method run to convergence. Needs
 * the composition's table loaded (loadEosTable in eos/tables.ts).
 */
function hheEos(params: EosParams): Eos {
  const { helmRho: cr, helmE: ce, helmT: cT } = params;
  const rad = hheRadiation(params);
  const name = hheTableFor(params.hheX);
  if (!name) throw new Error(`Hydrogen and helium: ${hheUnsupported('hhe', params)}`);
  const at = (rho: number, lnT: number) => hheThermo(name, rho * cr, lnT, rad);
  const lnTFromE = (rho: number, eint: number) => hheSolve(name, rho * cr, (eint / rho) * ce, false, rad);
  const lnTFromP = (rho: number, p: number) => hheSolve(name, rho * cr, (p / rho) * ce, true, rad);
  return {
    kind: 'hhe',
    hasEnergy: true,
    params,
    pressure: (rho, eint) => {
      const lnT = lnTFromE(rho, eint);
      return Number.isFinite(lnT) ? (at(rho, lnT).pr * rho) / ce : 0;
    },
    soundSpeed: (rho, p) => {
      const lnT = lnTFromP(rho, p);
      return Number.isFinite(lnT) ? Math.sqrt(hheSound2(at(rho, lnT)) / ce) : 0;
    },
    eintFromP: (rho, p) => {
      const lnT = lnTFromP(rho, p);
      return Number.isFinite(lnT) ? (at(rho, lnT).e * rho) / ce : 0;
    },
    temperature: (rho, eint) => Math.exp(lnTFromE(rho, eint)) / cT,
    eintFromT: (rho, T) => (T > 0 ? (at(rho, Math.log(T * cT)).e * rho) / ce : 0),
  };
}

/** Float64 mirror of eos/ionizing.wgsl: the same bracketed Newton, run to convergence. */
function ionizingEos(params: EosParams): Eos {
  const { gamma: g, ionH: h, ionOther: o, ionT: Ti, ionRho: rs } = params;
  const gm1 = g - 1;
  const ionX = (rho: number, T: number): [number, number] => {
    if (!(h > 0) || !(T > 0)) return [0, 0];
    const lnS = Math.log(rs / (h * rho)) + 1.5 * Math.log(T / Ti) - Ti / T;
    if (lnS < -80) return [0, 0];
    if (lnS > 80) return [1, 0];
    const x = 2 / (1 + Math.sqrt(1 + 4 * Math.exp(-lnS)));
    return [x, (x * (1 - x)) / (2 - x)];
  };
  const dxdT = (gx: number, T: number) => (gx > 0 ? (gx * (1.5 + Ti / T)) / T : 0);
  const N = (x: number) => h * (1 + x) + o;
  const solve = (rho: number, target: number, byP: boolean) => {
    let lo = byP ? target / (2 * h + o) : (Math.max(target - h * Ti, 0) * gm1) / (2 * h + o);
    let hi = byP ? target / (h + o) : (target * gm1) / (h + o);
    let T = hi;
    for (let i = 0; i < 200; i++) {
      const [x, gx] = ionX(rho, T);
      const n = N(x);
      const xT = dxdT(gx, T);
      const f = byP ? T * n - target : (T * n) / gm1 + h * x * Ti - target;
      const df = byP ? n + T * h * xT : n / gm1 + h * (T / gm1 + Ti) * xT;
      if (f > 0) hi = T;
      else lo = T;
      let next = T - f / df;
      if (!(next > lo && next < hi)) next = 0.5 * (lo + hi);
      if (next === T) break;
      T = next;
    }
    return T;
  };
  const eintFromT = (rho: number, T: number) => {
    const x = ionX(rho, T)[0];
    return rho * ((T * N(x)) / gm1 + h * x * Ti);
  };
  return {
    kind: 'ionizing',
    hasEnergy: true,
    params,
    pressure: (rho, eint) => {
      const T = solve(rho, eint / rho, false);
      return rho * T * N(ionX(rho, T)[0]);
    },
    soundSpeed: (rho, p) => {
      const T = solve(rho, p / rho, true);
      const [x, gx] = ionX(rho, T);
      const n = N(x);
      const xT = dxdT(gx, T);
      const w = T / gm1 + Ti;
      const pRho = T * (n - h * gx);
      const pT = rho * (n + T * h * xT);
      const uT = n / gm1 + h * w * xT;
      const dT = (T * n + h * gx * w) / (rho * uT);
      return Math.sqrt(Math.max(pRho + pT * dT, 0));
    },
    eintFromP: (rho, p) => eintFromT(rho, solve(rho, p / rho, true)),
    temperature: (rho, eint) => solve(rho, eint / rho, false),
    eintFromT,
  };
}

/** Hydrogen's ionized fraction under the ionizing equation of state, at code temperature T. */
export function ionizedFraction(params: EosParams, rho: number, T: number): number {
  const { ionH: h, ionT: Ti, ionRho: rs } = params;
  if (!(h > 0) || !(T > 0)) return 0;
  const lnS = Math.log(rs / (h * rho)) + 1.5 * Math.log(T / Ti) - Ti / T;
  return lnS > 80 ? 1 : 2 / (1 + Math.sqrt(1 + 4 * Math.exp(-lnS)));
}
