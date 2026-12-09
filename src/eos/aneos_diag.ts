// What a view shows of an ANEOS material beyond the pressure and the energy the table is built
// from: its specific entropy and its vapor fraction. The table has neither (it is made from
// ANEOS's p and e: tools/eos/aneos_table.py), so both are found from it, once, when a material
// is loaded, and stored as one more block of each row: NT texels (s, vapor fraction, 0, 0), read
// with bilinear weights. Nothing the hydro does depends on them.
//
// Entropy. The lowest isotherm's energy above the cold curve is T0 s(rho, T0) plus the cold
// texel's shift (aneos_table.py says why), and along an isochore ds = de / T, with
// e = E_c + exp(lam) and lam tabulated:
//   s(rho, T) = (exp(lam(rho, T0)) - shift) / T0 + integral of exp(lam) (dlam/dy) / T dy,
// by the trapezoid rule between nodes. Its zero is ANEOS's. erg/g/K.
//
// Vapor fraction. The vapor dome is where the pressure does not depend on density at a given
// temperature (ANEOS's Maxwell construction), so on each isotherm the dome is the run of nodes
// whose pressures are equal, rho_v at its low end and rho_l at its high end, and the fraction of
// the mass in vapor is the lever rule in specific volume:
//   (1 / rho - 1 / rho_l) / (1 / rho_v - 1 / rho_l).
// Below rho_v it is 1 (gas), above rho_l 0 (liquid or solid). Where the run reaches the table's
// least density the vapor is too thin for the table to resolve (a rock at 1000 K): rho_v is
// taken as 0 and the fraction in the dome as 0. Above the critical temperature there is no
// dome, and the fluid counts as vapor below the critical density (where the dome closed) and as
// liquid above it. The edges are at the table's nodes (0.025 dex apart, and 0.001 to 0.0025 where
// the solids and liquids reach zero pressure: eos/aneos_grid.ts).
import { ANEOS_META as M } from './aneos_meta';
import { aneosXOfU } from './aneos_grid';

const { y0: Y0, d: D, nr: NR, nt: NT, ps: PS } = M;
/** The texel at which a row's diagnostic block starts (after psi's, lam's and the cold curve). */
export const ANEOS_DIAG = 2 * NT + 1;
/** Texels per row of a table as the files hold it, and with the diagnostic block. */
export const ANEOS_FILE_WIDTH = 2 * NT + 1;
export const ANEOS_WIDTH = 3 * NT + 1;

/**
 * A run of nodes this flat in ln p per 0.025 dex of density is the dome: the gas side changes by
 * 0.025 ln 10 = 0.058 there.
 */
const FLAT = 0.01;
const FLAT_STEP = 0.025;
/** The shortest run that is a dome and not the noise at the critical point, in nodes. */
const MIN_RUN = 3;
/**
 * A dome's pressure is below this (dyn/cm^2, 10 GPa): the critical points are at 0.1 to 0.6 GPa.
 * Compressed solids have flat runs too: forsterite's at 7.8 g/cm^3 and 600 GPa, taken as its dome
 * at 6310 K, put its critical density there and made all of its hot fluid below it vapor.
 */
const P_DOME_MAX = 1e11;

/** Each isotherm's dome, as the nodes at its ends [vapor, liquid] (null where it has none), and each row's log10 rho. */
function domeRuns(d: Float32Array, width: number): { lx: Float64Array; runs: ([number, number] | null)[] } {
  const p = (i: number, j: number) => PS * Math.sinh(d[(i * width + j) * 4]);
  const lx = new Float64Array(NR);
  for (let i = 0; i < NR; i++) lx[i] = aneosXOfU(i).x;
  const runs: ([number, number] | null)[] = [];
  for (let j = 0; j < NT; j++) {
    // The longest run of nodes on the plateau.
    let best = 0;
    let bestStart = 0;
    let start = -1;
    for (let i = 1; i <= NR; i++) {
      let flat = false;
      if (i < NR) {
        const a = p(i - 1, j);
        const b = p(i, j);
        flat = (a <= 0 && b <= 0) || (b < P_DOME_MAX && Math.abs(Math.log(b / a)) < (FLAT * (lx[i] - lx[i - 1])) / FLAT_STEP);
      }
      if (flat && start < 0) start = i - 1;
      if (!flat && start >= 0) {
        if (i - start > best) [best, bestStart] = [i - start, start];
        start = -1;
      }
    }
    runs.push(best >= MIN_RUN ? [bestStart, bestStart + best - 1] : null);
  }
  return { lx, runs };
}

/** One isotherm of the dome a table holds: its temperature (K), its edges' densities (g/cm^3) and its pressure (dyn/cm^2). */
export interface DomeRow {
  T: number;
  rhoV: number;
  rhoL: number;
  p: number;
}

/**
 * The vapor dome as the vapor fraction finds it (aneosDiagnostics), for tests against ANEOS's
 * own: each isotherm with a dome, coldest first, and the critical point, the hottest of them at
 * its middle density. rhoV is 0 where the dome reaches the table's least density. The
 * pressure is the plateau's at its middle node.
 */
export function aneosDome(d: Float32Array, width = ANEOS_FILE_WIDTH): { rows: DomeRow[]; critical: DomeRow & { rho: number } } {
  const { lx, runs } = domeRuns(d, width);
  const p = (i: number, j: number) => PS * Math.sinh(d[(i * width + j) * 4]);
  const rows: DomeRow[] = [];
  for (let j = 0; j < NT; j++) {
    const run = runs[j];
    if (!run) continue;
    const [v, l] = run;
    rows.push({ T: 10 ** (Y0 + D * j), rhoV: v === 0 ? 0 : 10 ** lx[v], rhoL: 10 ** lx[l], p: p((v + l) >> 1, j) });
  }
  const top = rows[rows.length - 1];
  const jc = runs.length - 1 - [...runs].reverse().findIndex((r) => r);
  const ic = Math.round(0.5 * (runs[jc]![0] + runs[jc]![1]));
  return { rows, critical: { ...top, rho: 10 ** lx[ic] } };
}

/** Entropy (erg/g/K) and vapor fraction at every node of a material: arrays of NR * NT, row-major in rho. */
export function aneosDiagnostics(d: Float32Array, width = ANEOS_FILE_WIDTH): { s: Float64Array; vapor: Float64Array } {
  const s = new Float64Array(NR * NT);
  const vapor = new Float64Array(NR * NT);
  const T = (j: number) => 10 ** (Y0 + D * j);
  const eth = (i: number, j: number) => Math.exp(d[(i * width + NT + j) * 4]);
  // Between two nodes de / T is taken with the energy's change over the step times the mean of 1 / T that is exact
  // for a constant heat capacity: ln(T1 / T0) / (T1 - T0). (The tabulated slopes are limited, so not used.)
  const step = Math.log(10) * D;
  for (let i = 0; i < NR; i++) {
    let acc = (eth(i, 0) - d[(i * width + 2 * NT) * 4 + 3]) / T(0);
    s[i * NT] = acc;
    for (let j = 1; j < NT; j++) {
      acc += ((eth(i, j) - eth(i, j - 1)) * step) / (T(j) - T(j - 1));
      s[i * NT + j] = acc;
    }
  }
  const { lx, runs } = domeRuns(d, width);
  const rho = (i: number) => 10 ** lx[i];
  // The hottest isotherm with a dome is the critical point's: its middle is the critical density.
  let critical = -1;
  for (let j = NT - 1; j >= 0 && critical < 0; j--) if (runs[j]) critical = 0.5 * (runs[j]![0] + runs[j]![1]);
  for (let j = 0; j < NT; j++) {
    const run = runs[j];
    if (run) {
      const [v, l] = run;
      const iv = v === 0 ? Infinity : 1 / rho(v);
      const il = 1 / rho(l);
      for (let i = 0; i < NR; i++) {
        let f: number;
        if (i <= v && v > 0) f = 1;
        else if (i >= l) f = 0;
        else f = v === 0 ? 0 : (1 / rho(i) - il) / (iv - il);
        vapor[i * NT + j] = f;
      }
    } else {
      // Supercritical: by the critical density.
      for (let i = 0; i < NR; i++) vapor[i * NT + j] = critical < 0 ? 0 : i < critical ? 1 : 0;
    }
  }
  return { s, vapor };
}

/** A table in the files' layout, in the layout with the diagnostic block. */
export function withDiagnostics(d: Float32Array): Float32Array {
  const out = new Float32Array(NR * ANEOS_WIDTH * 4);
  const { s, vapor } = aneosDiagnostics(d);
  for (let i = 0; i < NR; i++) {
    out.set(d.subarray(i * ANEOS_FILE_WIDTH * 4, (i + 1) * ANEOS_FILE_WIDTH * 4), i * ANEOS_WIDTH * 4);
    for (let j = 0; j < NT; j++) {
      const q = (i * ANEOS_WIDTH + ANEOS_DIAG + j) * 4;
      out[q] = s[i * NT + j];
      out[q + 1] = vapor[i * NT + j];
    }
  }
  return out;
}
