// Nuclear burning by a trained network: the 13-isotope alpha chain (he4, c12, o16, ..., ni56;
// aprox13's reactions), stepped by a small neural network that learned the reference burner's
// steps (tools/burn: burner.py integrates the network of reactions at fixed density, the
// energy released heating the gas; train.py fits the network to its trajectories). The weights
// and the data its inputs are computed from are generated (aprox13_net.ts, by
// tools/burn/export_net.py); this file holds a float64 mirror of one step for the tests, the
// WGSL of its inputs, and the pass that applies it on either grid (hydro/burn_net.wgsl).
//
// One step of the network, over dt at density rho, from mass fractions X and temperature T:
//
//   inputs (61)  log rho, log T, log dt scaled to about [-1, 1]; X^(1/4) and log X of each
//                species; and the log of every term of the reference's dY/dt (each reaction,
//                forward and reverse, screened as the reference screens it: REACLIB fits,
//                pynucastro's screen5), which rise far more steeply with T than the network
//                could resolve from log T alone.
//   network      hidden layers of SiLU units (NET_DATA.layers; the shipped one: 10 x 128,
//                residual), 54 outputs: two stages of 27. A residual network (NET_DATA.residual,
//                'flow2fr') adds each hidden layer after the first to its input,
//                h <- h + SiLU(W h + b).
//   each stage   D = (1 - exp(-k dt)) (M g - X s): every species loses a share s_i = sigmoid(u_i)
//                of itself, and what is lost, M = sum X_i s_i, goes to the species by a
//                softmax g. k = 10^(5 + 5 z_0) per second. Mass is conserved exactly and no
//                species goes below zero, whatever the weights. The second stage starts from
//                what the first left.
//
// The simulator takes the network's steps inside the hybrid step (burn/hybrid.ts,
// hydro/burn_hybrid.wgsl): tabulated paths of the reference network for oxygen and silicon
// burning, blended with the network everywhere else (NetworkBurnSpec.tables).
//
// The energy released is the change in nuclear binding, Q . D, never predicted: energy and
// composition always agree. It goes into the gas's internal energy at fixed density, and the
// equation of state sets the new temperature, as the reference's self-heating does.
import { NET_DATA } from './aprox13_net';
import { loadAsset } from '../io/asset';
import { NET_REACTIONS } from './aprox13_reactions';
import { bindGroupUsed, computePipeline, type Bindable } from '../gpu/device';
import { assemble } from '../gpu/shaders';
import { speciesConst } from '../species/species';
import { COMPOSITIONS, meanMolecularWeight, type Composition } from '../units/composition';
import { kelvinPerCodeT, unitOf, type UnitSystem } from '../units/units';
import { halfToFloat } from '../io/arrays';
import { hybridBuffer, hybridSlot } from './hybrid';

/** The species of the network, in its order: a problem that burns with it carries exactly these. */
export const NET_SPECIES: readonly string[] = NET_DATA.names;

/** What a problem burns with the network (Problem.burn). */
export interface NetworkBurnSpec {
  network: 'aprox13';
  /**
   * Burn in cells the shock detector flags (default off): a captured shock is a few cells of
   * numerical smearing whose states no real gas visits (burn/burn.ts, BurnSpec.inShocks).
   */
  inShocks?: boolean;
  /** Coolest gas that burns, in kelvin (default 1e8, the coolest the network was trained on). */
  tMin?: number;
  /** Least density that burns, g/cm^3 (default 1e4, the least the network was trained on). */
  rhoMin?: number;
  /**
   * Burning limiter (Kushnir et al. 2013): no cell takes in more than f e / t_s of energy per
   * unit time, e its internal energy density and t_s = dx / c_s its sound-crossing time. They
   * use f = 0.1, and find it leaves the result alone for f up to about 0.4. 0 or none: no limit.
   */
  limiter?: number;
  /**
   * With only some of the network's species (WATCH_SPECIES: he4, c12, o16), nothing burns: the
   * run watches instead (NetWatchPass) and stops for the switch to all thirteen (stopped
   * 'burn') once the energy the network's reactions would release in a cell over a step passes
   * this share of the cell's internal energy (default 0.1).
   */
  switchAt?: number;
  /**
   * Evaluate the network a workgroup of cells at a time (hydro/burn_net_batch.wgsl; default on):
   * the same burn, about 1.7 to 5.7 times faster per network step than one thread per cell
   * (validation burn-network-speed), and a workgroup with no cell burning skips the network.
   */
  batched?: boolean;
  /**
   * The hybrid step (burn/hybrid.ts; default on): tabulated paths of the reference network for
   * oxygen burning (self-heated) and silicon burning (constant temperature), blended smoothly
   * with the network, which takes what they do not describe. It burns at the same pace whatever
   * the step, where the network alone burned silicon far too fast at long steps. Off: the
   * network alone, as before 2026-12.
   */
  tables?: boolean;
}

/** The species a run that watches for burning (NetworkBurnSpec.switchAt) carries: the network's first three. */
export const WATCH_SPECIES: readonly string[] = ['he4', 'c12', 'o16'];

/** A network burn with only the watched species: it watches, and does not burn. */
export const watchesOnly = (species: readonly string[] | undefined): boolean =>
  !!species && species.length === WATCH_SPECIES.length && species.every((k, i) => k === WATCH_SPECIES[i]);

/**
 * The <burn_grid> slot on a uniform grid: invocation gid is texel gid, and every cell is P.dx
 * across.
 */
export const BURN_GRID_UNIFORM = `struct BurnTexel { ok: bool, c: vec3<i32> }
fn burn_texel(gid: vec3<u32>) -> BurnTexel { return BurnTexel(all(gid < textureDimensions(U1)), vec3<i32>(gid)); }
fn burn_cell_dx(c: vec3<i32>) -> f32 { return P.dx; }
`;
/**
 * The <burn_grid> slot on the block atlas: the invocations cover the interior cells of the leaf
 * blocks (amr/list.wgsl's inv_interior, dispatched as NetBurnPass.encode does), the only cells
 * anything reads after the pass, as after the hydro update; and the size of the cells of the
 * block a texel belongs to.
 */
export const BURN_GRID_ATLAS = `#include "amr/grid.wgsl"
#include "amr/list.wgsl"
struct BurnTexel { ok: bool, c: vec3<i32> }
fn burn_texel(gid: vec3<u32>) -> BurnTexel {
  let i = inv_interior(gid);
  return BurnTexel(i.ok, atl(blk_origin(i.slot), i.l));
}
fn burn_cell_dx(c: vec3<i32>) -> f32 {
  let a = i32(P.amr.x);
  var s = vec3<i32>(c.x / PADW, c.y / PADW, c.z / PADW);
  if (is2d()) { s.z = c.z; }
  return blk_dx(s.x + a * (s.y + a * s.z));
}
`;

/** Longest step one application of the network takes, in seconds: longer steps are split. */
export const NET_MAX_DT = 0.01;
/** Most network steps per hydro step. */
export const NET_MAX_SUBSTEPS = 16;
/** Hottest temperature the network is given (kelvin), as train.roll clamps it. */
export const NET_T_MAX = 3e10;

const N = 13;
const LN10 = Math.LN10;

// ---- The weights ----

let weights: Float32Array | null = null;

/** Load the weights, which netWeights and netStep need. A run that burns with the network loads them as it is built. */
export function loadNetWeights(): Promise<Float32Array> {
  if (!loading) {
    loading = loadAsset(new URL('./aprox13_weights.bin', import.meta.url), 'The burning network').then((b) => (weights = Float32Array.from({ length: b.length / 2 }, (_, i) => halfToFloat(b[2 * i] | (b[2 * i + 1] << 8)))));
    loading.catch(() => (loading = null)); // a failed fetch is tried again
  }
  return loading;
}
let loading: Promise<Float32Array> | null = null;

export const netLoaded = () => weights !== null;

/** Every layer's weights (rows of outputs) and then its biases, one after another. */
export function netWeights(): Float32Array {
  if (!weights) throw new Error('the burning network is not loaded: await loadNetWeights() first');
  return weights;
}

const LAYERS = NET_DATA.layers as readonly (readonly [number, number])[];
/** Each hidden layer after the first added to its input (a 'flow2fr' network). */
export const NET_RESIDUAL: boolean = (NET_DATA as { residual?: boolean }).residual ?? false;

/** A network's layers ([inputs, outputs] each) and whether it is residual. */
export interface NetShape {
  layers: readonly (readonly [number, number])[];
  residual: boolean;
}
/** The shape of the network the simulator carries (aprox13_net.ts). */
export const NET_SHAPE: NetShape = { layers: LAYERS, residual: NET_RESIDUAL };
const N_IN = LAYERS[0][0];
const N_OUT = LAYERS[LAYERS.length - 1][1];

// ---- Float64 mirror ----

type Sets = readonly (readonly number[])[];

const lnReaclib = (sets: Sets, basis: number[]): number => {
  const v = sets.map((a) => a.reduce((s, c, i) => s + c * basis[i], 0));
  const m = Math.max(...v);
  return m + Math.log(v.reduce((s, x) => s + Math.exp(x - m), 0));
};
const logaddexp = (a: number, b: number): number => {
  const m = Math.max(a, b);
  return m === -Infinity ? m : m + Math.log(Math.exp(a - m) + Math.exp(b - m));
};

/** Constants of one screening pair, as screen5 has them. */
function pairConsts([z1, a1, z2, a2]: readonly number[]) {
  return {
    bb: z1 * z2,
    zs13: Math.cbrt(z1 + z2),
    zhat: (z1 + z2) ** (5 / 3) - z1 ** (5 / 3) - z2 ** (5 / 3),
    zhat2: (z1 + z2) ** (5 / 12) - z1 ** (5 / 12) - z2 ** (5 / 12),
    lzav: (5 / 3) * Math.log((z1 * z2) / (z1 + z2)),
    aznut: Math.cbrt((z1 ** 2 * z2 ** 2 * a1 * a2) / (a1 + a2)),
  };
}
const PAIRS = Object.fromEntries(Object.entries(NET_DATA.screenPairs).map(([k, v]) => [k, pairConsts(v)]));
const FACT = Math.cbrt(2);

/** ln of the factor screening multiplies a pair's rate by (pynucastro's screen5), float64. */
function screen5(T: number, rho: number, Y: number[], pair: ReturnType<typeof pairConsts>): number {
  let ytot = 0;
  let zy = 0;
  let z2y = 0;
  for (let i = 0; i < N; i++) {
    const y = Math.max(Y[i], 1e-30);
    ytot += y;
    zy += NET_DATA.Z[i] * y;
    z2y += NET_DATA.Z[i] ** 2 * y;
  }
  const zbar = zy / ytot;
  const z2bar = z2y / ytot;
  const rr = rho * ytot;
  const qlam0z = (1.88e8 / T) * Math.sqrt((rr / T) * (z2bar + zbar));
  const taufac = NET_DATA.co2 / Math.cbrt(T);
  let gamp = (NET_DATA.aaFac / T) * Math.cbrt(rr * zbar);
  const { bb, zs13, zhat, zhat2, lzav, aznut } = pair;
  let gamef = ((FACT * bb) / zs13) * gamp;
  const tau12 = taufac * aznut;
  let alph12 = gamef / tau12;
  if (alph12 > 1.6) {
    alph12 = 1.6;
    gamef = 1.6 * tau12;
    gamp = (gamef * zs13) / (FACT * bb);
  }
  const h12w = bb * qlam0z;
  const cc = 0.896434 * gamp * zhat - 3.4474 * gamp ** 0.25 * zhat2 - 0.5551 * (Math.log(gamp) + lzav) - 2.996;
  const a3 = alph12 ** 3;
  const ss = tau12 * (5 / 32 - alph12 * (0.014 + 0.0128 * alph12));
  const vv = gamef * alph12 * (0.0055 + alph12 * (-0.0098 + 0.0048 * alph12));
  const h12 = cc - a3 * (ss + vv) + Math.log(Math.max(1 - 0.0562 * a3, 0.77));
  const [gx, gs] = [0.3, 0.8];
  const h = gamef > gx ? (gamef <= gs ? (h12w * (gs - gamef) + h12 * (gamef - gx)) / (gs - gx) : h12) : h12w;
  return Math.max(h, 0);
}

const scale = (v: number, [lo, hi]: readonly number[]): number => (2 * (v - lo)) / (hi - lo) - 1;
const clamp = (v: number, lo: number, hi: number): number => Math.min(Math.max(v, lo), hi);

/** ln of every term of the reference's dY/dt (NET_DATA.terms; mol/g/s), unclamped, float64. */
function termLns(logRho: number, logT: number, X: readonly number[]): number[] {
  const T = 10 ** logT;
  const rho = 10 ** logRho;
  const T9 = clamp(T * 1e-9, 0.01, 10);
  const basis = [1, 1 / T9, T9 ** (-1 / 3), Math.cbrt(T9), T9, T9 ** (5 / 3), Math.log(T9)];
  const Y = X.map((x, i) => x / NET_DATA.A[i]);
  const lnY = Y.map((y) => Math.log(y + 1e-30));
  const scr: Record<string, number> = {};
  for (const k of Object.keys(PAIRS)) scr[k] = screen5(T, rho, Y, PAIRS[k]);
  return NET_DATA.terms.map((term) => {
    const r = term.rate as { sets: Sets | Record<string, Sets>; screen?: readonly string[]; approx?: string; alpha?: string; proton?: string };
    let lnLam: number;
    if (r.approx) {
      const s = r.sets as Record<string, Sets>;
      const ag = lnReaclib(s.ag, basis) + scr[r.alpha!];
      const ap = lnReaclib(s.ap, basis) + scr[r.alpha!];
      const pg = lnReaclib(s.pg, basis) + scr[r.proton!];
      const pa = lnReaclib(s.pa, basis) + scr[r.proton!];
      const both = logaddexp(pg, pa);
      lnLam = r.approx === 'fwd' ? logaddexp(ag, ap + pg - both) : logaddexp(lnReaclib(s.ga, basis), pa + lnReaclib(s.gp, basis) - both);
    } else {
      lnLam = lnReaclib(r.sets as Sets, basis);
      for (const k of r.screen!) lnLam += scr[k];
    }
    let ln = lnLam + Math.log(term.coef) + term.nrho * LN10 * logRho;
    for (const [i, n] of term.powers) ln += n * lnY[i];
    return ln;
  });
}

/** The network's 61 inputs (train.features, 'full'), float64. */
export function netFeatures(logRho: number, logT: number, logDt: number, Xin: readonly number[]): number[] {
  const X = Xin.map((x) => Math.max(x, 0));
  const f = [scale(logRho, NET_DATA.logRho), scale(logT, NET_DATA.logT), scale(logDt, NET_DATA.logDt)];
  for (const x of X) f.push(x ** 0.25);
  for (const x of X) f.push((clamp(Math.log10(x + 1e-30), -30, 0) + 15) / 15);
  for (const ln of termLns(logRho, logT, X)) f.push((clamp(ln / LN10, -30, 10) + 10) / 20);
  return f;
}

/**
 * The rate r (mol/g/s) of every term of the reference's dY/dt at a density (g/cm^3), temperature
 * (K) and 13 mass fractions, in NET_DATA.terms' order: each reaction's extent rate, forward and
 * backward (what each does: aprox13_reactions.ts), as the network takes them in (unclamped), float64.
 * A species the cell does not hold gives its reactions a rate of about 1e-30 per power, not 0.
 */
export function netReactionRates(logRho: number, logT: number, X: readonly number[]): number[] {
  return termLns(logRho, logT, X.map((x) => Math.max(x, 0))).map((ln) => Math.exp(ln));
}

/** The network's outputs for inputs f, float64. */
function netForward(f: readonly number[]): number[] {
  const w = netWeights();
  let x = [...f];
  let o = 0;
  LAYERS.forEach(([nin, nout], l) => {
    const y = new Array<number>(nout);
    for (let j = 0; j < nout; j++) {
      let s = w[o + nin * nout + j];
      for (let i = 0; i < nin; i++) s += w[o + j * nin + i] * x[i];
      y[j] = l < LAYERS.length - 1 ? s / (1 + Math.exp(-s)) : s;
      if (NET_RESIDUAL && l > 0 && l < LAYERS.length - 1) y[j] += x[j];
    }
    o += nin * nout + nout;
    x = y;
  });
  return x;
}

/** One stage's change in composition (Burner.flow_step) from its 27 outputs. */
function flowStage(z: readonly number[], X: readonly number[], logDt: number): number[] {
  const u = z.slice(1, 27).map((v) => 40 * Math.tanh(v / 40));
  const loss = X.map((x, i) => x / (1 + Math.exp(-u[i])));
  const M = loss.reduce((a, b) => a + b, 0);
  const g = u.slice(13);
  const gm = Math.max(...g);
  const e = g.map((v) => Math.exp(v - gm));
  const es = e.reduce((a, b) => a + b, 0);
  const kdt = 10 ** Math.min(5 + 5 * z[0] + logDt, 6);
  const c = -Math.expm1(-kdt);
  return X.map((_x, i) => c * ((M * e[i]) / es - loss[i]));
}

/** One step of the network: the change in mass fractions over dt seconds, float64. */
export function netStep(logRho: number, logT: number, logDt: number, Xin: readonly number[]): number[] {
  const X = Xin.map((x) => Math.max(x, 0));
  const z = netForward(netFeatures(logRho, logT, logDt, X));
  const D1 = flowStage(z.slice(0, 27), X, logDt);
  const X1 = X.map((x, i) => Math.max(x + D1[i], 0));
  const D2 = flowStage(z.slice(27, 54), X1, logDt);
  return D1.map((d, i) => d + D2[i]);
}

/** Energy released per gram (erg/g) by a change D in mass fractions. */
export const netEnergy = (D: readonly number[]): number => 1e18 * D.reduce((s, d, i) => s + d * NET_DATA.q[i], 0);

// ---- The energy rate of a cell of helium, carbon and oxygen ----
//
// A run that carries only he4, c12 and o16 (WATCH_SPECIES) does not burn, but watches for the
// moment burning would matter: the energy that the network's reactions release per gram and
// second at a cell's density, temperature and composition, eps = 1e18 sum_t Q_t r_t, where r_t
// is a reaction's rate (the term of the reference's dY/dt the network takes as an input, in
// mol/g/s) and Q_t = sum_i q_i A_i nu_i its release, nu_i the species it uses up and makes. In
// such a cell only the reactions whose reactants are all held have rates other than zero (eight
// of them). They are picked from the generated reaction table (aprox13_reactions.ts), the same
// that gives the terms' products, so the two cannot drift.

/**
 * The network's terms that a cell of he4, c12 and o16 runs, each with its release Q (1e18 erg per
 * mol) and, for C12 + C12, C12 + O16 and O16 + O16, the REACLIB sets of the reference's proton
 * exit (NET_DATA.watchExtra). The terms are the inputs' rates, the first reference's, which keep
 * only the alpha exits: alone they made the watch's C/O rate 1.78 times too low against the
 * network trained on the reference. A proton exit ends where the alpha exit does when (p,a)
 * wins, as it does here (Na23(p,a)Ne20, Al27(p,a)Mg24, P31(p,a)Si28), so it adds its rate at the
 * alpha exit's Q, with the same screening.
 */
export function watchTerms(): { term: number; Q: number; extra?: Sets }[] {
  const terms = NET_DATA.terms as readonly { powers: readonly (readonly number[])[]; nrho: number }[];
  const extra = (NET_DATA as { watchExtra?: Record<string, Sets> }).watchExtra ?? {};
  const held = new Set([0, 1, 2]); // he4, c12, o16: the first three of the network's species (WATCH_SPECIES)
  const out: { term: number; Q: number; extra?: Sets }[] = [];
  NET_REACTIONS.forEach((r, term) => {
    // a reaction runs in such a cell when every species it uses up is one the cell holds
    if (!r.nu.every(([i, n]) => n > 0 || held.has(i))) return;
    const Q = r.nu.reduce((q, [i, n]) => q + NET_DATA.q[i] * NET_DATA.A[i] * n, 0);
    out.push({ term, Q, extra: extra[JSON.stringify(terms[term].powers)] });
  });
  return out;
}

/** The energy (erg/g/s) the network's reactions release at a density (g/cm^3), temperature (K) and 13 mass fractions, from the eight a cell of he4, c12 and o16 runs, float64. */
export function netEnergyRate(logRho: number, logT: number, X: readonly number[]): number {
  const r = netReactionRates(logRho, logT, X);
  const T9 = clamp(10 ** logT * 1e-9, 0.01, 10);
  const basis = [1, 1 / T9, T9 ** (-1 / 3), Math.cbrt(T9), T9, T9 ** (5 / 3), Math.log(T9)];
  return 1e18 * watchTerms().reduce((e, { term, Q, extra }) => {
    if (!extra) return e + Q * r[term];
    // the proton exit's rate relative to the alpha exit's: screening, density and abundances cancel
    const alpha = (NET_DATA.terms[term].rate as { sets: Sets }).sets;
    return e + Q * r[term] * (1 + Math.exp(lnReaclib(extra, basis) - lnReaclib(alpha, basis)));
  }, 0);
}

/**
 * The <burn_watch> slot of hydro/burn_watch.wgsl: net_watch_rate(rho, T, xhe, xc, xo), the energy
 * (erg/g/s) the network's reactions release in a cell of he4, c12 and o16, as netEnergyRate.
 */
export function netWatchSlot(): string {
  const used = watchTerms();
  const lines: string[] = [];
  const screens = new Map<string, string>();
  const screen = (k: string): string => {
    let v = screens.get(k);
    if (!v) {
      const p = PAIRS[k];
      v = `s_${k}`;
      lines.push(`  let ${v} = screen5(sc, ${wf(p.bb)}, ${wf(p.zs13)}, ${wf(p.zhat)}, ${wf(p.zhat2)}, ${wf(p.lzav)}, ${wf(p.aznut)});`);
      screens.set(k, v);
    }
    return v;
  };
  const rate = (sets: Sets): string => {
    const terms = sets.map((a) => `dot(vec4<f32>(${wf(a[0])}, ${wf(a[1])}, ${wf(a[2])}, ${wf(a[3])}), b0) + dot(vec3<f32>(${wf(a[4])}, ${wf(a[5])}, ${wf(a[6])}), b1)`);
    return terms.length === 1 ? terms[0] : terms.slice(1).reduce((acc, t) => `logaddexp(${acc}, ${t})`, terms[0]);
  };
  const lny = ['lny0', 'lny1', 'lny2'];
  used.forEach(({ term, Q, extra }, k) => {
    const t = NET_DATA.terms[term] as { coef: number; nrho: number; powers: readonly (readonly number[])[]; rate: { sets: Sets; screen?: readonly string[] } };
    // the proton exit's sets with the alpha exit's: one rate, their sum (watchTerms)
    const lam = [rate([...t.rate.sets, ...(extra ?? [])]), ...(t.rate.screen ?? []).map(screen)].join(' + ');
    const ys = t.powers.map(([i, n]) => (n === 1 ? ` + ${lny[i]}` : ` + ${wf(n)} * ${lny[i]}`)).join('');
    const rho = t.nrho ? ` + ${wf(t.nrho)} * ln_rho` : '';
    lines.push(`  e += ${wf(Q)} * exp(min(${lam} + ${wf(Math.log(t.coef))}${rho}${ys}, 80.0)); // term ${term}`);
    void k;
  });
  // Screening sees the three species alone: the others are 1e-30, as the network's inputs have them.
  const zs = [NET_DATA.Z[0], NET_DATA.Z[1], NET_DATA.Z[2]];
  return `// Generated by src/burn/network.ts (netWatchSlot) from aprox13_net.ts.
const LN10: f32 = 2.30258509;
const SCREEN_CO2: f32 = ${wf(NET_DATA.co2)};
const SCREEN_AA: f32 = ${wf(NET_DATA.aaFac)};
fn net_watch_rate(rho: f32, T: f32, xhe: f32, xc: f32, xo: f32) -> f32 {
  let y0 = max(xhe, 0.0) / ${wf(NET_DATA.A[0])};
  let y1 = max(xc, 0.0) / ${wf(NET_DATA.A[1])};
  let y2 = max(xo, 0.0) / ${wf(NET_DATA.A[2])};
  let lny0 = log(y0 + 1e-30);
  let lny1 = log(y1 + 1e-30);
  let lny2 = log(y2 + 1e-30);
  let ytot = max(y0, 1e-30) + max(y1, 1e-30) + max(y2, 1e-30) + ${wf(10e-30)};
  let zy = ${wf(zs[0])} * max(y0, 1e-30) + ${wf(zs[1])} * max(y1, 1e-30) + ${wf(zs[2])} * max(y2, 1e-30);
  let z2y = ${wf(zs[0] ** 2)} * max(y0, 1e-30) + ${wf(zs[1] ** 2)} * max(y1, 1e-30) + ${wf(zs[2] ** 2)} * max(y2, 1e-30);
  let sc = screen_moments(T, rho, ytot, zy / ytot, z2y / ytot);
  let ln_rho = log(rho);
  let T9 = clamp(T * 1e-9, 0.01, 10.0);
  let t13 = pow(T9, 1.0 / 3.0);
  let b0 = vec4<f32>(1.0, 1.0 / T9, 1.0 / t13, t13);
  let b1 = vec3<f32>(T9, T9 * t13 * t13, log(T9));
  var e = 0.0;
${lines.join('\n')}
  return 1e18 * e;
}
`;
}

// ---- WGSL ----

const wf = (x: number): string => {
  if (!Number.isFinite(x)) throw new Error(`not a finite constant: ${x}`);
  const s = Math.fround(x).toPrecision(9);
  return /[.e]/.test(s) ? s : `${s}.0`;
};

/**
 * The <burn_net> slot of hydro/burn_net.wgsl: net_features(), the network's inputs, with every
 * rate fit and screening pair written in, and the layout of the weights.
 */
export function netSlot(shape: NetShape = NET_SHAPE): string {
  const LAYERS = shape.layers;
  const lines: string[] = [];
  const rates = new Map<string, string>();
  // ln of one rate's REACLIB fit, its sets summed (by logsumexp), once per distinct rate.
  const rate = (sets: Sets): string => {
    const key = JSON.stringify(sets);
    let v = rates.get(key);
    if (!v) {
      v = `r${rates.size}`;
      const terms = sets.map((a) => `dot(vec4<f32>(${wf(a[0])}, ${wf(a[1])}, ${wf(a[2])}, ${wf(a[3])}), b0) + dot(vec3<f32>(${wf(a[4])}, ${wf(a[5])}, ${wf(a[6])}), b1)`);
      if (terms.length === 1) lines.push(`  let ${v} = ${terms[0]};`);
      else {
        lines.push(`  var ${v} = ${terms[0]};`);
        for (const t of terms.slice(1)) lines.push(`  ${v} = logaddexp(${v}, ${t});`);
      }
      rates.set(key, v);
    }
    return v;
  };
  const screens = new Map<string, string>();
  const screen = (k: string): string => {
    let v = screens.get(k);
    if (!v) {
      const p = PAIRS[k];
      v = `s_${k}`;
      lines.push(`  let ${v} = screen5(sc, ${wf(p.bb)}, ${wf(p.zs13)}, ${wf(p.zhat)}, ${wf(p.zhat2)}, ${wf(p.lzav)}, ${wf(p.aznut)});`);
      screens.set(k, v);
    }
    return v;
  };
  NET_DATA.terms.forEach((term, j) => {
    const r = term.rate as { sets: Sets | Record<string, Sets>; screen?: readonly string[]; approx?: string; alpha?: string; proton?: string };
    let lam: string;
    if (r.approx) {
      const s = r.sets as Record<string, Sets>;
      const sa = screen(r.alpha!);
      const sp = screen(r.proton!);
      const pg = `(${rate(s.pg)} + ${sp})`;
      const pa = `(${rate(s.pa)} + ${sp})`;
      const both = `logaddexp(${pg}, ${pa})`;
      lam =
        r.approx === 'fwd'
          ? `logaddexp(${rate(s.ag)} + ${sa}, ${rate(s.ap)} + ${sa} + ${pg} - ${both})`
          : `logaddexp(${rate(s.ga)}, ${pa} + ${rate(s.gp)} - ${both})`;
    } else {
      lam = [rate(r.sets as Sets), ...r.screen!.map(screen)].join(' + ');
    }
    const ys = term.powers.map(([i, n]) => (n === 1 ? ` + lny[${i}]` : ` + ${wf(n)} * lny[${i}]`)).join('');
    const rho = term.nrho ? ` + ${wf(term.nrho)} * ln_rho` : '';
    lines.push(`  f[${29 + j}] = (clamp((${lam} + ${wf(Math.log(term.coef))}${rho}${ys}) / LN10, -30.0, 10.0) + 10.0) / 20.0;`);
  });
  const offs: number[] = [];
  let o = 0;
  for (const [nin, nout] of LAYERS) {
    offs.push(o);
    o += nin * nout + nout;
  }
  const A = NET_DATA.A.map(wf).join(', ');
  const Z = NET_DATA.Z.map(wf).join(', ');
  const Q = NET_DATA.q.map(wf).join(', ');
  return `// Generated by src/burn/network.ts (netSlot) from aprox13_net.ts.
const NET_IN: u32 = ${N_IN}u;
const NET_OUT: u32 = ${N_OUT}u;
const NET_HIDDEN: u32 = ${LAYERS[0][1]}u;
const NET_DEPTH: u32 = ${LAYERS.length - 1}u;
// Each hidden layer after the first added to its input ('flow2fr').
const NET_RESIDUAL: bool = ${shape.residual};
// Where each layer's weights start (then its biases, after nin * nout).
const NET_OFFSETS = array<u32, ${LAYERS.length}>(${offs.map((x) => `${x}u`).join(', ')});
const NET_A = array<f32, 13>(${A});
const NET_Z = array<f32, 13>(${Z});
// Energy per unit mass fraction moved into each species, relative to C12, in 1e18 erg/g.
const NET_Q = array<f32, 13>(${Q});
const LN10: f32 = 2.30258509;
const SCREEN_CO2: f32 = ${wf(NET_DATA.co2)};
const SCREEN_AA: f32 = ${wf(NET_DATA.aaFac)};

fn net_features(log_rho: f32, log_T: f32, log_dt: f32, X: array<f32, 13>) -> array<f32, ${N_IN}> {
  var f: array<f32, ${N_IN}>;
  f[0] = 2.0 * (log_rho - ${wf(NET_DATA.logRho[0])}) / ${wf(NET_DATA.logRho[1] - NET_DATA.logRho[0])} - 1.0;
  f[1] = 2.0 * (log_T - ${wf(NET_DATA.logT[0])}) / ${wf(NET_DATA.logT[1] - NET_DATA.logT[0])} - 1.0;
  f[2] = 2.0 * (log_dt - ${wf(NET_DATA.logDt[0])}) / ${wf(NET_DATA.logDt[1] - NET_DATA.logDt[0])} - 1.0;
  var lny: array<f32, 13>;
  var Y: array<f32, 13>;
  for (var i = 0u; i < 13u; i++) {
    let x = max(X[i], 0.0);
    f[3u + i] = sqrt(sqrt(x));
    f[16u + i] = (clamp(log(x + 1e-30) / LN10, -30.0, 0.0) + 15.0) / 15.0;
    Y[i] = x / NET_A[i];
    lny[i] = log(Y[i] + 1e-30);
  }
  let T = exp(LN10 * log_T);
  let ln_rho = LN10 * log_rho;
  let sc = screen_common(T, exp(ln_rho), Y);
  let T9 = clamp(T * 1e-9, 0.01, 10.0);
  let t13 = pow(T9, 1.0 / 3.0);
  let b0 = vec4<f32>(1.0, 1.0 / T9, 1.0 / t13, t13);
  let b1 = vec3<f32>(T9, T9 * t13 * t13, log(T9));
${lines.join('\n')}
  return f;
}
`;
}

// ---- The network evaluated a workgroup of cells at a time ----
//
// One thread per cell (net_eval) keeps each cell's activations in arrays indexed in loops, which
// the compilers put in per-thread memory far slower than registers, and reads every weight once
// per cell. Batched, a workgroup evaluates NET_BATCH_CELLS cells together: their activations live
// in workgroup memory, laid out [neuron][cell] (cells four to a vec4), and thread j computes
// neuron j of every layer for all of the cells, each weight it loads used NET_BATCH_CELLS times,
// its accumulators in registers (the loops over cells written out). Weights are transposed for
// it ([input][output], netWeightsTransposed), so a layer's threads read them consecutively.
// In half precision (shader-f16) the weights and activations are stored as f16, half the memory
// and its traffic; the sums are kept in f32.

/**
 * How the batched network stores what it reads: 'f32'; 'f16w', weights in f16 (half their
 * memory traffic), activations in f32; 'f16', both in f16. The sums are f32 in all three.
 */
export type NetPrecision = 'f32' | 'f16w' | 'f16';

/** Most cells a workgroup of the batched network evaluates. */
export const NET_BATCH_CELLS = 32;

/**
 * Cells per workgroup for a shape that fit `limit` bytes of workgroup memory (two buffers of the
 * widest layer's neurons by the cells): NET_BATCH_CELLS or fewer, a multiple of 4.
 */
export function netBatchCells(shape: NetShape = NET_SHAPE, precision: NetPrecision = 'f32', limit = 16384): number {
  const rows = Math.max(...shape.layers.flat());
  // (Two rows of activations, and with f16 ones the inputs in f32 besides: netBatchSlot.)
  const perCell = 2 * rows * (precision === 'f16' ? 2 : 4) + (precision === 'f16' ? 4 * shape.layers[0][0] : 0);
  return Math.max(4, Math.min(NET_BATCH_CELLS, Math.floor(limit / perCell / 4) * 4));
}

/** Every layer's weights transposed (rows of inputs, [i][j]) and then its biases, as netWeights' layout otherwise. */
export function netWeightsTransposed(w: Float32Array = netWeights(), shape: NetShape = NET_SHAPE): Float32Array {
  const out = new Float32Array(w.length);
  let o = 0;
  for (const [nin, nout] of shape.layers) {
    for (let j = 0; j < nout; j++) for (let i = 0; i < nin; i++) out[o + i * nout + j] = w[o + j * nin + i];
    for (let j = 0; j < nout; j++) out[o + nin * nout + j] = w[o + nin * nout + j];
    o += nin * nout + nout;
  }
  return out;
}

/** IEEE half-precision bits of a float (round to nearest even). */
export function floatToHalf(x: number): number {
  const f = new Float32Array([x]);
  const u = new Uint32Array(f.buffer)[0];
  const sign = (u >>> 16) & 0x8000;
  const exp = (u >>> 23) & 0xff;
  let mant = u & 0x7fffff;
  if (exp === 0xff) return sign | 0x7c00 | (mant ? 0x200 : 0);
  let e = exp - 127 + 15;
  if (e >= 0x1f) return sign | 0x7c00;
  if (e <= 0) {
    if (e < -10) return sign;
    mant |= 0x800000;
    const shift = 14 - e;
    let h = mant >>> shift;
    const rem = mant & ((1 << shift) - 1);
    const half = 1 << (shift - 1);
    if (rem > half || (rem === half && h & 1)) h++;
    return sign | h;
  }
  let h = (e << 10) | (mant >>> 13);
  const rem = mant & 0x1fff;
  if (rem > 0x1000 || (rem === 0x1000 && h & 1)) h++;
  return sign | h;
}

/** netWeightsTransposed as half-precision bits, for the f16 path. */
export function netWeightsTransposedF16(w: Float32Array = netWeights(), shape: NetShape = NET_SHAPE): Uint16Array {
  const t = netWeightsTransposed(w, shape);
  const out = new Uint16Array(t.length + (t.length & 1)); // a whole number of words
  for (let i = 0; i < t.length; i++) out[i] = floatToHalf(t[i]);
  return out;
}

/**
 * The <burn_net_batch> slot: the batched network (above) for a shape, its weights and
 * activations stored as `precision` says (with f16 the module must `enable f16`, the
 * <net_enable> slot). The caller puts each
 * cell's inputs with nb_put(c, i, v), has every thread of the workgroup call nb_layers(t)
 * after a workgroupBarrier(), and reads the outputs with nb_get(c, j). The workgroup has
 * NB_THREADS threads; WT (binding 12) holds netWeightsTransposed(F16).
 */
export function netBatchSlot(shape: NetShape = NET_SHAPE, precision: NetPrecision = 'f32', cells = NET_BATCH_CELLS): string {
  const TW = precision === 'f32' ? 'f32' : 'f16'; // weights
  const T = precision === 'f16' ? 'f16' : 'f32'; // activations
  const C = cells;
  if (C % 4 !== 0 || C < 4) throw new Error(`cells per workgroup must be a positive multiple of 4, not ${C}`);
  const V = C / 4; // vec4s per neuron row
  const layers = shape.layers;
  const rows = Math.max(...layers.flat());
  const threads = Math.max(C, ...layers.map(([, nout]) => nout));
  // Cells 4k to 4k + 3 of a neuron's row (starting at `row`) as a vec4.
  const load = (arr: string, row: string, k: number) => `vec4<f32>(${[0, 1, 2, 3].map((m) => `f32(${arr}[${row} + ${4 * k + m}u])`).join(', ')})`;
  // The cells' inputs: with f16 activations an array of their own in f32, since two cells' halves
  // share a word, and in Chrome 159 on Metal the threads that set them overwrote each other's.
  const input = T === 'f16' ? 'nb_in' : 'nb_a';
  const lines: string[] = [];
  let off = 0;
  let src = 'nb_a';
  let dst = 'nb_b';
  layers.forEach(([nin, nout], l) => {
    const last = l === layers.length - 1;
    const acc = [...Array(V).keys()];
    lines.push(`  // layer ${l}: ${nin} -> ${nout}${last ? ', linear' : shape.residual && l > 0 ? ', SiLU, added to its input' : ', SiLU'}`);
    lines.push(`  if (t < ${nout}u) {`);
    lines.push(`    let bias = f32(WT[${off + nin * nout}u + t]);`);
    for (const k of acc) lines.push(`    var a${k} = vec4<f32>(bias);`);
    lines.push(`    for (var i = 0u; i < ${nin}u; i++) {`);
    lines.push(`      let w = f32(WT[${off}u + i * ${nout}u + t]);`);
    lines.push(`      let r = i * ${C}u;`);
    for (const k of acc) lines.push(`      a${k} += w * ${load(l === 0 ? input : src, 'r', k)};`);
    lines.push('    }');
    for (const k of acc) {
      const act = last ? `a${k}` : `silu4(a${k})`;
      const res = !last && shape.residual && l > 0 ? ` + ${load(src, `t * ${C}u`, k)}` : '';
      lines.push(`    let o${k} = ${act}${res};`);
      for (let m = 0; m < 4; m++) lines.push(`    ${dst}[t * ${C}u + ${4 * k + m}u] = ${T}(o${k}[${m}]);`);
    }
    lines.push('  }');
    lines.push('  workgroupBarrier();');
    off += nin * nout + nout;
    [src, dst] = [dst, src];
  });
  return `// Generated by src/burn/network.ts (netBatchSlot): ${layers.map(([a, b]) => `${a}x${b}`).join(', ')}${shape.residual ? ', residual' : ''}, weights ${TW}, activations ${T}.
const NB_CELLS: u32 = ${C}u;
const NB_THREADS: u32 = ${threads}u;
@group(0) @binding(12) var<storage, read> WT: array<${TW}>;
// (Scalars, a neuron's row of cells after another: no two threads write parts of one vector.
// Each cell's thread used to set its own component of a vec4 shared with three other cells, and in
// Chrome 159 on Metal that became a whole-vector read-modify-write: of four cells' inputs one
// survived, and the network's outputs were off by a factor of 1e5.)
var<workgroup> nb_a: array<${T}, ${rows * C}>;
var<workgroup> nb_b: array<${T}, ${rows * C}>;${input === 'nb_a' ? '' : `
var<workgroup> nb_in: array<f32, ${layers[0][0] * C}>;`}
fn silu4(x: vec4<f32>) -> vec4<f32> { return x / (vec4<f32>(1.0) + exp(-x)); }
// Cell c's input i (before the barrier and nb_layers).
fn nb_put(c: u32, i: u32, v: f32) { ${input}[i * ${C}u + c] = ${input === 'nb_a' ? `${T}(v)` : 'v'}; }
// Cell c's output j (after nb_layers).
fn nb_get(c: u32, j: u32) -> f32 { return f32(${src}[j * ${C}u + c]); }
// Every layer, for the workgroup's cells: all of its threads call it, t their local index.
fn nb_layers(t: u32) {
${lines.join('\n')}
}
`;
}

/** Bytes of the NetBurn uniform of hydro/burn_net.wgsl. */
const NET_UNIFORM_BYTES = 64;

/** Conversions between the run's code units and the network's (cgs, kelvin, seconds). */
export interface NetUnits {
  /** g/cm^3 per code density unit */
  rho: number;
  /** kelvin per code temperature unit */
  T: number;
  /** seconds per code time unit */
  time: number;
  /** erg/g per code specific energy unit */
  specificEnergy: number;
}

/**
 * The conversions for a run's units and reference composition (whose mean molecular weight
 * fixes the kelvin scale: units/units.ts).
 */
export function netUnits(u: UnitSystem | undefined, comp: Composition = COMPOSITIONS.solar): NetUnits {
  if (!u) throw new Error('burning with the network needs a problem with physical units');
  return {
    rho: unitOf(u, 'density') * 1e-3,
    T: kelvinPerCodeT(u, meanMolecularWeight(comp)),
    time: u.time,
    specificEnergy: unitOf(u, 'specificEnergy') * 1e4,
  };
}

/** What the network's pass works on: one grid's textures (as burn/burn.ts's BurnTargets). */
export interface NetBurnTargets {
  dims: [number, number, number];
  stride: number;
  groups: number;
  slots: Record<string, string>;
  params: GPUBuffer;
  clock: GPUBuffer;
  state: GPUTexture[][];
  species: GPUTexture[];
  pb: GPUTexture;
  /** each texel's heating rate over the last step, written (r32float) */
  heat: GPUTexture;
  /** the composition moments' texture, where the species set the equation of state */
  comp?: GPUTexture;
  /** on the block atlas: the block table (binding 30), from which each cell's size is read */
  blockTable?: GPUBuffer;
  /** on the block atlas: the list of leaf blocks (binding 31), the only cells the pass visits */
  leaves?: GPUBuffer;
}

/**
 * The <burn_heat> slot of the burn passes: each texel's heating rate to the heat texture
 * (binding 11), if the device allows one more storage texture than the pass's `writes` others;
 * otherwise nowhere, and the heating reads 0. WebGPU guarantees 4, the network's pass with the
 * composition's moments writes 4 without it, and most adapters allow 8 (gpu/device.ts asks).
 */
export function burnHeatSlot(d: GPUDevice, writes: number): { slot: string; bound: boolean } {
  if (d.limits.maxStorageTexturesPerShaderStage > writes) {
    return {
      slot: '@group(0) @binding(11) var HO: texture_storage_3d<r32float, write>;\nfn store_heat(c: vec3<i32>, h: f32) { textureStore(HO, c, vec4<f32>(h, 0.0, 0.0, 0.0)); }\n',
      bound: true,
    };
  }
  return { slot: 'fn store_heat(c: vec3<i32>, h: f32) {}\n', bound: false };
}

/** The species a problem must carry to burn with the network, checked. */
export function checkNetSpecies(species: readonly string[] | undefined) {
  if (!species || species.length !== NET_SPECIES.length || species.some((s, i) => s !== NET_SPECIES[i])) {
    throw new Error(`burning with the network needs the species ${NET_SPECIES.join(', ')}, in that order`);
  }
}

/**
 * The network's burn pass on one grid: reads the state and species of one parity and writes
 * them, burned, to the other (and the composition moments, where they set the equation of
 * state). The caller flips both parities after encode().
 */
export class NetBurnPass {
  private constructor(
    private device: GPUDevice,
    private pipe: GPUComputePipeline,
    private groupsBy: GPUBindGroup[][],
    private dims: [number, number, number],
    private buffers: GPUBuffer[],
    /** batched: rows of texels a workgroup's tile covers (its cells / 8); 0: one thread per cell */
    private tileY = 0,
  ) {}

  /**
   * The pass's pipeline: the slowest of a run that burns (11 to 15 s, which Chrome does not cache),
   * so createSim (create.ts) asks for it before the run is built, and `create` finds it compiling.
   */
  static pipeline(d: GPUDevice, spec: NetworkBurnSpec, t: { comp: boolean; leaves: boolean; groups: number; slots: Record<string, string> }) {
    // Writes O1, O2, the species and, where the species set the equation of state, their moments.
    const heat = burnHeatSlot(d, t.comp ? 4 : 3);
    const slots = {
      eos: t.slots.eos, comp: t.slots.comp, species_n: speciesConst(t.groups), burn_net: netSlot(), burn_heat: heat.slot,
      burn_grid: t.leaves ? BURN_GRID_ATLAS : BURN_GRID_UNIFORM, burn_hybrid: hybridSlot(spec.tables !== false),
    };
    // Batched: tiles of 8 x (cells / 8) texels, the most cells (32, 16 or 8) whose activations fit.
    const fit = netBatchCells(NET_SHAPE, 'f32', d.limits.maxComputeWorkgroupStorageSize - 16);
    const cells = spec.batched === false ? 0 : fit >= 32 ? 32 : fit >= 16 ? 16 : 8;
    const code = cells
      ? assemble('hydro/burn_net_batch.wgsl', { ...slots, burn_net_batch: netBatchSlot(NET_SHAPE, 'f32', cells), net_enable: '\n' })
      : assemble('hydro/burn_net.wgsl', slots);
    return { pipe: computePipeline(d, code, cells ? 'burn network batched' : 'burn network'), cells, heat: heat.bound };
  }

  static async create(d: GPUDevice, spec: NetworkBurnSpec, species: readonly string[] | undefined, units: NetUnits, t: NetBurnTargets): Promise<NetBurnPass> {
    checkNetSpecies(species);
    const { pipe: pending, cells, heat } = NetBurnPass.pipeline(d, spec, { comp: !!t.comp, leaves: !!t.leaves, groups: t.groups, slots: t.slots });
    // The files (11 MB with the tables) come while the pass compiles.
    const [pipe, w, hbuf] = await Promise.all([pending, loadNetWeights(), spec.tables !== false ? hybridBuffer(d) : null]);
    const uniform = d.createBuffer({ label: 'burn network', size: NET_UNIFORM_BYTES, usage: GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST });
    const buf = new ArrayBuffer(NET_UNIFORM_BYTES);
    new Float32Array(buf, 0, 8).set([
      units.rho, units.T, units.time, 1 / units.specificEnergy,
      spec.tMin ?? 1e8, spec.rhoMin ?? 1e4, NET_MAX_DT, NET_T_MAX,
    ]);
    new Uint32Array(buf, 32, 4).set([t.stride, spec.inShocks ? 1 : 0, NET_MAX_SUBSTEPS, 0]);
    new Float32Array(buf, 48, 4).set([spec.limiter ?? 0, 0, 0, 0]);
    d.queue.writeBuffer(uniform, 0, buf);
    const wbuf = d.createBuffer({ label: 'burn network weights', size: w.byteLength, usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST });
    d.queue.writeBuffer(wbuf, 0, w as Float32Array<ArrayBuffer>);
    const wt = netWeightsTransposed(w);
    const wtbuf = d.createBuffer({ label: 'burn network weights, transposed', size: wt.byteLength, usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST });
    d.queue.writeBuffer(wtbuf, 0, wt as Float32Array<ArrayBuffer>);
    const v = (x: GPUTexture) => x.createView();
    const groupsBy = [0, 1].map((s) =>
      [0, 1].map((q) => {
        const r: Record<number, Bindable> = {
          0: t.params, 1: t.clock, 2: v(t.state[s][0]), 3: v(t.state[s][1]), 4: v(t.pb), 5: v(t.species[q]),
          6: v(t.state[1 - s][0]), 7: v(t.state[1 - s][1]), 8: v(t.species[1 - q]), 9: uniform, 10: wbuf, 12: wtbuf,
        };
        if (t.comp) r[26] = v(t.comp);
        if (heat) r[11] = v(t.heat);
        if (hbuf) r[13] = hbuf;
        // The limiter reads each cell's size from it (burn_cell_dx), on or off: the code is there either way.
        if (t.blockTable) r[30] = t.blockTable;
        if (t.leaves) r[31] = t.leaves;
        return bindGroupUsed(d, pipe, r, 'burn network');
      }),
    );
    return new NetBurnPass(d, pipe, groupsBy, t.dims, hbuf ? [uniform, wbuf, wtbuf, hbuf] : [uniform, wbuf, wtbuf], cells / 8);
  }

  /**
   * Burn the state of parity s with the species of parity q, into the other parities. On the
   * block atlas `dispatch` covers the leaves' interior cells in workgroups of 8 x 4 x 2
   * (AmrSim's burnDispatch); on a uniform grid the pass covers every texel.
   */
  encode(pass: GPUComputePassEncoder, s: number, q: number, dispatch?: (pass: GPUComputePassEncoder) => void) {
    pass.setPipeline(this.pipe);
    pass.setBindGroup(0, this.groupsBy[s][q]);
    const ty = this.tileY;
    if (dispatch) {
      if (!ty) return dispatch(pass);
      // The batched pass's tiles are 8 x ty x 1 where the dispatch counts 8 x 4 x 2.
      const k = 4 / ty;
      return dispatch({ dispatchWorkgroups: (x: number, y = 1, z = 1) => pass.dispatchWorkgroups(x, y * k, z * 2) } as GPUComputePassEncoder);
    }
    const [x, y, z] = this.dims;
    if (ty) pass.dispatchWorkgroups(Math.ceil(x / 8), Math.ceil(y / ty), z);
    else pass.dispatchWorkgroups(Math.ceil(x / 8), Math.ceil(y / 4), Math.ceil(z / 2));
  }

  destroy() {
    for (const b of this.buffers) b.destroy();
    void this.device;
  }
}
