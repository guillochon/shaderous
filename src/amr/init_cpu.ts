/**
 * The CPU half of building an adaptive run's initial state (AmrSim.reset): the refinement
 * indicator that shapes the starting mesh, and each leaf's conserved state and magnetic faces
 * from the problem's setup. Pure functions of the configuration, so the page and the workers of
 * amr/init_pool.ts run the very same code and get bit-identical results.
 */
import { domainLo } from '../domain';
import { BS } from './tree';
import type { Eos } from '../eos/eos';
import { eosForMoments, makeEos } from '../eos/eos';
import { burnIndicator, burnIndices, isNetworkBurn } from '../burn/burn';
import { cellMark, type Prim } from '../problems/types';
import { burnSpec, implicitPressure, metricOf, type SimConfig } from '../sim';
import { primToCons } from '../reference/sr';
import { FLAT, metricAt } from '../reference/gr_metric';
import { storedCons } from '../gr/stored';
import { primToCons as grPrimToCons } from '../reference/grmhd';
import { packSpecies, SPECIES_JUMP_SCALE } from '../species/species';
import { hydrogenParticles, mixMoments, type Moments } from '../species/mixture';
import { blockFaces } from '../mhd/amr_mhd';
import { diffusionFlux, splitPressure } from '../radiation/init';
import { radiationOn } from '../radiation/radiation';

/** Samples of the setup the indicator may take per pass over all leaves, in 2D and 3D. */
export const INDICATOR_SAMPLES_2D = 1 << 25;
export const INDICATOR_SAMPLES_3D = 1 << 24;

/** A block's place: its level and its coordinates in blocks of that level. */
export interface BlockAt {
  level: number;
  c: readonly number[];
}

/** One sample of the setup, as the indicator reads it. */
export type Sample = { rho: number; p: number; vx: number; vy: number; vz: number; X?: readonly number[]; erad?: number };
export type Setup = (x: number, y: number, z: number) => Prim;

/**
 * The pressure of a state from the setup: its own, or the equation of state's from the density
 * alone where the gas has no energy of its own (barotropic).
 */
export const pressureOf = (eos: Eos, w: { rho: number; p: number }): number => (eos.hasEnergy ? w.p : eos.pressure(w.rho, 0));

/**
 * The setup as the indicator samples it. An obstacle counts as a jump in density, so its surface
 * starts refined. The indicator reads each sample at once and keeps none, so one object is reused
 * for them all: the mesh takes tens of millions of samples for a large 3D start.
 */
export function surfaceOf(fn: Setup, eos: Eos): (x: number, y: number, z: number) => Sample {
  const sample = { rho: 0, p: 0, vx: 0, vy: 0, vz: 0, X: undefined as readonly number[] | undefined, erad: undefined as number | undefined };
  return (x, y, z) => {
    const w = fn(x, y, z);
    sample.rho = w.solid ? 4 * w.rho : w.rho;
    sample.p = pressureOf(eos, w);
    sample.vx = w.solid ? 0 : w.vx;
    sample.vy = w.solid ? 0 : w.vy;
    sample.vz = w.solid ? 0 : w.vz;
    sample.X = w.solid ? undefined : w.X;
    sample.erad = w.erad;
    return sample;
  };
}

/**
 * Where a 1D run's blocks take the setup (docs/numerics.md section 30): on the line y = 0, or at a
 * spherical run's equator (code y half the box: theta = pi / 2, as the uniform grid's one theta
 * cell has it).
 */
export const lineY = (c: SimConfig): number => (c.problem.geometry === 'spherical' ? c.problem.box / 2 : 0);

/**
 * Samples per cell side when building the starting mesh: down to the finest level, within a
 * budget. A few blocks share a total budget per pass, so a deep mesh still sees a feature a few
 * finest cells across (a blast) that coarse sampling of a root block would step over; many
 * blocks get the floor per block.
 */
export function samplesPerCell(cfg: SimConfig, levels: number, level: number, leaves: number): number {
  const three = cfg.ndim === 3;
  const floor = three ? 2 : 4;
  // The 3D budget was sized for grids up to 512^3. A finer grid gets more in proportion to its
  // cells, so the samples per finest cell stay as they were: a blast 3.5 finest cells across
  // at 1024^3 with 5 levels is otherwise stepped over at the root level, and never refined.
  const budget = three ? INDICATOR_SAMPLES_3D * Math.max(1, (cfg.n / 512) ** 3) : INDICATOR_SAMPLES_2D;
  const share = Math.floor(Math.pow(budget / Math.max(leaves, 1), 1 / cfg.ndim) / (BS + 2));
  return Math.min(1 << (levels - level), Math.max(floor, share > 0 ? 1 << Math.floor(Math.log2(share)) : 0));
}

/**
 * Refinement indicator of a block from the analytic setup, for building the initial mesh: the
 * same normalized jump across two cell widths that the GPU pass measures, but sampled more finely
 * than the block's own cells. A feature smaller than a coarse cell (a point explosion, say) would
 * otherwise fall between cell centers and never trigger refinement.
 */
export function indicator(cfg: SimConfig, dx0: number, b: BlockAt, fn: (x: number, y: number, z: number) => Sample, sub: number): number {
  const three = cfg.ndim === 3;
  const dx = dx0 / (1 << b.level);
  const lo = domainLo(cfg);
  const h = dx / sub;
  const m = (BS + 2) * sub; // one cell of margin on each side
  const mz = three ? m : 1;
  const at = (i: number, a: number) => b.c[a] * BS * dx + (i - sub + 0.5) * h + lo[a];
  // A 1D run's rows are all its line (lineY).
  const yAt = (j: number) => (cfg.ndim === 1 ? lineY(cfg) : at(j, 1));
  // Gas dense enough that the preset wants it at the finest level (stars): as amr/flag.wgsl.
  // Any sample above it decides the block, so with several samples per cell one per cell is
  // looked at first (the cell-centered ones of the full sampling below): a block inside a star
  // or disk is then settled at a small fraction of the cost.
  // About a black hole (general relativity): a block within 6 M of it, as amr/flag.wgsl.
  const hole = metricOf(cfg);
  if (hole) {
    const cyl = cfg.problem.geometry === 'cylindrical';
    let d2 = 0;
    for (let a = 0; a < cfg.ndim; a++) {
      const l = b.c[a] * BS * dx + lo[a] - hole.pos[cyl && a === 1 ? 1 : a];
      const q = Math.max(l, -(l + BS * dx), 0);
      d2 += q * q;
    }
    if (d2 < (6 * hole.mass) ** 2) return Infinity;
  }
  const dense = cfg.refineDense;
  if (dense > 0 && sub > 1) {
    const first = sub >> 1;
    for (let k = three ? first : 0; k < mz; k += sub)
      for (let j = first; j < m; j += sub)
        for (let i = first; i < m; i += sub) if (fn(at(i, 0), yAt(j), three ? at(k, 2) : 0).rho > dense) return Infinity;
  }
  const rho = new Float64Array(m * m * mz);
  const pr = new Float64Array(m * m * mz);
  // A liquid, or any gas with implicit pressure: its velocity too, and a liquid's pressure
  // against rho c^2 (amr/flag.wgsl has the reasons).
  const liquid = cfg.eos === 'liquid';
  const vel = liquid || implicitPressure(cfg) ? [0, 1, 2].map(() => new Float64Array(m * m * mz)) : null;
  const pScale = liquid ? 0.04 * cfg.eosParams.liqC ** 2 : 0;
  let vmax = 0;
  // The species' mass fractions, normalized as packSpecies stores them.
  const ns = cfg.problem.species?.length ?? 0;
  const xs = Array.from({ length: ns }, () => new Float64Array(m * m * mz));
  // With refinement on the radiation, the radiation energy a setup gives (amr/rad_flag.wgsl).
  // (Where it gives none, the radiation starts in equilibrium with the gas, and its jumps are the gas's.)
  const radFloor = radiationOn(cfg) && cfg.refineRad > 0 ? cfg.refineRad : 0;
  const erad = radFloor > 0 ? new Float64Array(m * m * mz) : null;
  for (let k = 0; k < mz; k++)
    for (let j = 0; j < m; j++)
      for (let i = 0; i < m; i++) {
        const w = fn(at(i, 0), yAt(j), three ? at(k, 2) : 0);
        if (dense > 0 && w.rho > dense) return Infinity;
        rho[(k * m + j) * m + i] = w.rho;
        pr[(k * m + j) * m + i] = w.p;
        if (vel) {
          vel[0][(k * m + j) * m + i] = w.vx;
          vel[1][(k * m + j) * m + i] = w.vy;
          vel[2][(k * m + j) * m + i] = w.vz;
          vmax = Math.max(vmax, Math.hypot(w.vx, w.vy, w.vz));
        }
        if (erad) erad[(k * m + j) * m + i] = w.erad ?? 0;
        if (ns) {
          let sum = 0;
          for (let s = 0; s < ns; s++) sum += Math.max(w.X?.[s] ?? 0, 0);
          for (let s = 0; s < ns; s++) xs[s][(k * m + j) * m + i] = sum > 0 ? Math.max(w.X?.[s] ?? 0, 0) / sum : s === 0 ? 1 : 0;
        }
      }
  // The normalized second derivative of amr/flag.wgsl, at the finest spacing sampled.
  let ind = 0;
  const strides = three ? [sub, sub * m, sub * m * m] : [sub, sub * m];
  const ns2 = strides.length;
  // `floor`: what a ripple is measured against where the quantity has no magnitude of its own.
  const lohner = (q: Float64Array, a: number, floor = 0) => {
    let num = 0;
    let den = 0;
    const q0 = q[a];
    for (let t = 0; t < ns2; t++) {
      const s = strides[t];
      const qp = q[a + s];
      const qm = q[a - s];
      num += (qp - 2 * q0 + qm) ** 2;
      den += (Math.abs(qp - q0) + Math.abs(q0 - qm) + (floor > 0 ? floor : 0.01 * (Math.abs(qp) + 2 * Math.abs(q0) + Math.abs(qm)))) ** 2;
    }
    return den > 0 ? Math.sqrt(num / den) : 0;
  };
  // The velocity's components together, against the largest speed sampled in the block. (The
  // GPU pass has the largest speed of the whole start; a setup's velocity, unlike a run's, is
  // exactly zero where the gas is at rest.)
  const shear = (a: number) => {
    let num = 0;
    let den = 0;
    for (let t = 0; t < ns2; t++) {
      const s = strides[t];
      for (const q of vel!) {
        num += (q[a + s] - 2 * q[a] + q[a - s]) ** 2;
        den += (Math.abs(q[a + s] - q[a]) + Math.abs(q[a] - q[a - s]) + 0.04 * vmax) ** 2;
      }
    }
    return den > 0 ? Math.sqrt(num / den) : 0;
  };
  // The mass fractions' jumps between neighbors, as species_indicator (species/species.ts).
  const jump = (q: Float64Array, a: number) => {
    let j = 0;
    for (const s of strides) j = Math.max(j, Math.abs(q[a + s] - q[a]), Math.abs(q[a] - q[a - s]));
    return SPECIES_JUMP_SCALE * j;
  };
  // How fast it burns, against the block's cells (burnIndicator, as amr/flag.wgsl).
  const spec = burnSpec(cfg);
  const burn = spec && !isNetworkBurn(spec) ? spec : null;
  const fuel = burn ? xs[burnIndices(burn, cfg.problem.species)[0]] : null;
  const eos = burn ? makeEos(cfg.eos, cfg.eosParams) : null;
  for (let k = three ? sub : 0; k < (three ? m - sub : 1); k++)
    for (let j = sub; j < m - sub; j++)
      for (let i = sub; i < m - sub; i++) {
        const a = (k * m + j) * m + i;
        ind = Math.max(ind, lohner(rho, a), lohner(pr, a, pScale * rho[a]));
        if (vel && vmax > 0) ind = Math.max(ind, shear(a));
        for (const x of xs) ind = Math.max(ind, jump(x, a));
        // (Twice Lohner's, at most 1, as the GPU pass: there across two cells, here across one of the finer samples.)
        if (erad && erad[a] > radFloor) ind = Math.max(ind, Math.min(2 * lohner(erad, a), 1));
        if (fuel) ind = Math.max(ind, burnIndicator(burn!, eos!, rho[a], pr[a], fuel[a], dx));
      }
  return ind;
}

/** A leaf's initial state, as AmrSim.reset writes it into the atlas. */
export interface LeafState {
  /** (rho, rho v) and (E, e, rho s, mark) of each cell, BS^3 (2D: BS^2) texels of four */
  u1: Float32Array<ArrayBuffer>;
  u2: Float32Array<ArrayBuffer>;
  /** the magnetic faces (amr_mhd.ts blockFaces' layout), with a field */
  faces: Float32Array<ArrayBuffer> | null;
  /** each cell's composition moments, where the species set the equation of state */
  km: Float32Array<ArrayBuffer> | null;
  /** the species' partial densities, groups of four */
  sp: Float32Array<ArrayBuffer> | null;
  /** the radiation (E, F), with radiation transport */
  rad?: Float32Array<ArrayBuffer> | null;
  /** the leaf's mass */
  mass: number;
  /** a cell of the leaf is inside an obstacle */
  solids: boolean;
  /** the largest speed among the block's cells */
  vmax: number;
  /** the gas cells' pressures: their sum, count, least and greatest */
  pstat: [number, number, number, number];
}

/** What the fill needs beyond the configuration, made once per reset. */
export interface FillContext {
  cfg: SimConfig;
  dx0: number;
  levels: number;
  fn: Setup;
  eos: Eos;
  /** the composition coefficients, where the species set the equation of state */
  kc: Moments[] | null;
  /** species groups of four */
  groups: number;
  mhd: boolean;
  /** radiation transport is on (radiation/radiation.ts) */
  rad?: boolean;
}

/** A leaf's conserved state (and magnetic faces) from the setup, at its cell centers. */
/** The equations of state of a fill's compositions, kept from block to block (eosForMoments). */
const eosCache = new WeakMap<FillContext, (k: readonly number[]) => Eos>();

export function leafState(x: FillContext, b: BlockAt): LeafState {
  const { cfg: c, fn, eos, kc, groups: G } = x;
  const three = c.ndim === 3;
  const depth = three ? BS : 1;
  const lo = domainLo(c);
  // (A 1D block is one row of cells: amr/grid.wgsl blk_origin.)
  const rows = c.ndim === 1 ? 1 : BS;
  const blockCells = BS * rows * depth;
  const u1 = new Float32Array(blockCells * 4);
  const u2 = new Float32Array(blockCells * 4);
  const sp = G ? new Float32Array(blockCells * 4 * G) : null;
  const km = kc ? new Float32Array(blockCells * 4) : null;
  // Radiation (radiation/init.ts): E and F as the problem gives them, or a T^4 at the gas's
  // temperature and its diffusion flux within the block.
  const rad = x.rad ? new Float32Array(blockCells * 4) : null;
  const radRho = rad ? new Float32Array(blockCells) : null;
  const radT = rad ? new Float32Array(blockCells) : null;
  const radGiven = rad ? new Uint8Array(blockCells) : null;
  const dx = x.dx0 / (1 << b.level);
  const vol = dx ** c.ndim;
  // A magnetic field: the leaf's faces, and their energy in each cell's total.
  const faces = x.mhd ? (blockFaces(c, b as never, x.dx0, x.levels) as Float32Array<ArrayBuffer>) : null;
  const W = BS + 1;
  const f = (a: number, ii: number, jj: number, kk: number) => faces![4 * ((kk * W + jj) * W + ii) + a];
  let mass = 0;
  let solids = false;
  let vmax = 0;
  const pstat: [number, number, number, number] = [0, 0, Infinity, 0];
  // On a hole's metric (general relativity), as the uniform grid's start (sim.ts).
  const hole = metricOf(c);
  const cyl = c.problem.geometry === 'cylindrical';
  let o = 0;
  for (let k = 0; k < depth; k++)
    for (let j = 0; j < rows; j++)
      for (let i = 0; i < BS; i++, o += 4) {
        const px = (b.c[0] * BS + i + 0.5) * dx + lo[0];
        const py = c.ndim === 1 ? lineY(c) : (b.c[1] * BS + j + 0.5) * dx + lo[1];
        const pz = three ? (b.c[2] * BS + k + 0.5) * dx + lo[2] : 0;
        const w = fn(px, py, pz);
        const p = pressureOf(eos, w);
        // Where the species set the equation of state, the cell's own.
        let ce = eos;
        if (km) {
          const mo = mixMoments(kc!, w.X);
          km.set(mo, o);
          let eosOf = eosCache.get(x);
          if (!eosOf) eosCache.set(x, (eosOf = eosForMoments(c.eos, c.eosParams, hydrogenParticles(c.problem.composition))));
          ce = eosOf(mo);
        }
        let eint = ce.eintFromP(w.rho, p);
        if (rad) {
          const moments = km ? [...km.subarray(o, o + 4)] : undefined;
          const sp = w.erad === undefined ? splitPressure(c, ce, w.rho, p, moments, km ? hydrogenParticles(c.problem.composition) : undefined) : { eint, T: ce.temperature(w.rho, eint) };
          eint = sp.eint;
          const q = o / 4;
          radRho![q] = w.rho;
          radT![q] = sp.T;
          rad[o] = w.erad ?? c.radA * sp.T ** 4;
          if (w.frad) {
            rad.set(w.frad, o + 1);
            radGiven![q] = 1;
          }
        }
        let mark = cellMark(w);
        // Its place from the hole, and the cells held inside the excised sphere and beyond the
        // outer one. (An (R, z) run is the plane y = 0, its vectors along (R, z, phi).)
        // (A stored metric, gr/stored.ts: the metric of this cell's center.)
        const sm = hole?.stored ? hole.stored(px - hole.pos[0], py - hole.pos[1], pz - hole.pos[2]) : null;
        let gm = hole && !sm ? metricAt({ mass: hole.mass, spin: hole.spin }, cyl ? [px - hole.pos[0], 0, py - hole.pos[1]] : [px - hole.pos[0], py - hole.pos[1], pz - hole.pos[2]]) : null;
        if (gm && cyl) gm = { ...gm, l: [gm.l[0], gm.l[2], gm.l[1]] };
        if (gm && !mark && (gm.r < hole!.excise || gm.r > hole!.outer)) mark = -1;
        if (mark) solids = true;
        else {
          vmax = Math.max(vmax, Math.hypot(w.vx, w.vy, w.vz));
          pstat[0] += p;
          pstat[1]++;
          pstat[2] = Math.min(pstat[2], p);
          pstat[3] = Math.max(pstat[3], p);
        }
        const go = mark > 0 ? 0 : 1; // the gas kept inside an obstacle is at rest
        mass += w.rho * vol;
        u1[o] = w.rho;
        u1[o + 1] = w.rho * w.vx * go;
        u1[o + 2] = w.rho * w.vy * go;
        u1[o + 3] = w.rho * w.vz * go;
        u2[o] = eint + 0.5 * w.rho * (w.vx * w.vx + w.vy * w.vy + w.vz * w.vz) * go;
        // (The cell's field: the mean of its faces.)
        const Bc: [number, number, number] = faces ? [0.5 * (f(0, i, j, k) + f(0, i + 1, j, k)), 0.5 * (f(1, i, j, k) + f(1, i, j + 1, k)), three ? 0.5 * (f(2, i, j, k) + f(2, i, j, k + 1)) : f(2, i, j, k)] : [0, 0, 0];
        if (faces) u2[o] += 0.5 * (Bc[0] * Bc[0] + Bc[1] * Bc[1] + Bc[2] * Bc[2]);
        // With implicit pressure on blocks a liquid's unused internal-energy slot carries the
        // solved pressure from step to step (amr/pressure/correct.wgsl): it starts as p(rho).
        u2[o + 1] = c.pressure === 'implicit' && !eos.hasEnergy ? p : eint;
        u2[o + 2] = w.rho * w.s;
        u2[o + 3] = mark;
        // Special relativity (docs/numerics.md section 29): the state (D, S, tau) of the setup's
        // (rho, v, p), and e beside it, as the uniform grid's (sim.ts).
        if (c.relativity === 'special' || c.relativity === 'general') {
          // (The cell's field as the solver takes it: in (R, z) the radial faces weighed by their radii, hydro/common.wgsl cyl_bcell_r.)
          const ig = b.c[0] * BS + i;
          const Bq: [number, number, number] = faces && cyl ? [(ig * f(0, i, j, k) + (ig + 1) * f(0, i + 1, j, k)) / (2 * ig + 1), Bc[1], Bc[2]] : Bc;
          let vx = w.vx * go;
          let vy = w.vy * go;
          let vz = w.vz * go;
          // (Inside the excised sphere, held: gas faster than the slicing's observers can see is held at rest to them, as sim.ts.)
          if (gm && mark === -1 && gm.r < hole!.excise && !(vx * vx + vy * vy + vz * vz + 2 * gm.H * (gm.l[0] * vx + gm.l[1] * vy + gm.l[2] * vz) ** 2 < 1)) vx = vy = vz = 0;
          const v2 = vx * vx + vy * vy + vz * vz;
          if (!(v2 < 1)) throw new Error(`Special relativity: gas moves at ${Math.sqrt(v2).toPrecision(4)}, not below the speed of light (1 in code units)`);
          const Wl = 1 / Math.sqrt(1 - v2);
          let st = primToCons({ rho: w.rho, u: [Wl * vx, Wl * vy, Wl * vz], p }, c.eosParams.gamma);
          // (On a metric the setup's velocity is the normal observer's, v = u~ / W with the metric's W.)
          if (sm) {
            const gc = storedCons(w.rho, [vx, vy, vz], p, sm, c.eosParams.gamma);
            st = { D: gc.D, S: gc.S, tau: gc.E, e: p / (c.eosParams.gamma - 1) };
          } else if (gm) {
            const vl = gm.l[0] * vx + gm.l[1] * vy + gm.l[2] * vz;
            const g2 = v2 + 2 * gm.H * vl * vl;
            if (!(g2 < 1)) throw new Error(`General relativity: gas moves at ${Math.sqrt(g2).toPrecision(4)} to the observers of the slicing, not below the speed of light`);
            const Wg = 1 / Math.sqrt(1 - g2);
            // (With a field, mhd/rel.wgsl: the momentum and the energy hold its part. A held cell
            // stores its gas without a field, mhd/common.wgsl mhd_prim_field.)
            const gc = grPrimToCons({ rho: w.rho, u: [Wg * vx, Wg * vy, Wg * vz], p, B: faces && mark !== -1 ? Bq : [0, 0, 0] }, gm, c.eosParams.gamma);
            st = { D: gc.D, S: gc.S, tau: gc.E, e: p / (c.eosParams.gamma - 1) };
          } else if (faces) {
            const mc = grPrimToCons({ rho: w.rho, u: [Wl * vx, Wl * vy, Wl * vz], p, B: Bq }, FLAT, c.eosParams.gamma);
            st = { D: mc.D, S: mc.S, tau: mc.E, e: p / (c.eosParams.gamma - 1) };
          }
          u1[o] = st.D;
          u1[o + 1] = st.S[0];
          u1[o + 2] = st.S[1];
          u1[o + 3] = st.S[2];
          u2[o] = st.tau;
          u2[o + 1] = st.e;
          u2[o + 2] = st.D * w.s;
          mass += (st.D - w.rho) * vol;
        }
        // (Special relativity: the species ride on D = rho W.)
        if (sp) packSpecies(sp, o, blockCells * 4, G, c.relativity === 'special' || c.relativity === 'general' ? u1[o] : w.rho, w.X);
      }
  // (One-sided differences at the block's own faces.)
  if (rad) diffusionFlux({ ...c, bcLo: [1, 1, 1] }, [BS, rows, depth], dx, rad, radRho!, radT!, radGiven!);
  return { u1, u2, faces, km, sp, rad, mass, solids, vmax, pstat };
}
