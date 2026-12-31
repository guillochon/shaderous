// The state of the gas as a set of blocks of primitive variables, independent of how a run
// stores it: what gets written to a file and read back, and how a run is started from one.
import { makeEos } from '../eos/eos';
import { closedForm } from '../reference/sr';
import { FLAT, type MetricAt } from '../reference/gr_metric';
import { recover } from '../reference/grmhd';
import { storedPrim } from '../gr/stored_prim';
import type { StoredMetric } from '../gr/stored';
import { hydrogenParticles, mixMoments, problemCoefficients } from '../species/mixture';
import type { PointMass, Prim } from '../problems';
import type { SimConfig } from '../sim';
import type { DebrisLedger } from '../debris/debris';

export const VARIABLES = ['rho', 'press', 'vel1', 'vel2', 'vel3', 'r0'] as const;
export type Variable = (typeof VARIABLES)[number];
/**
 * What slice() and probe() read besides the stored variables and the species: the refinement
 * level, and the temperature from the run's equation of state, in code units (temp) and in
 * kelvin (tempK, for a setup with physical units); for an ANEOS material also the specific
 * entropy in J/(kg K) (entropy) and the mass fraction in vapor (vapor), as the view's fields.
 */
export const DERIVED_VARIABLES = ['level', 'temp', 'tempK', 'entropy', 'vapor'] as const;

/** Light particles as a file keeps them (particles/particles.ts): the live ones, positions relative to the box center. */
export interface SnapshotParticles {
  pos: Float32Array;
  vel: Float32Array;
  mass: Float32Array;
  flags: Uint32Array;
}

export interface Snapshot {
  ndim: 1 | 2 | 3;
  /** cells along each axis of the root grid, and of every block */
  rootSize: number[];
  blockSize: number[];
  /** lower and upper edge of the domain along each axis */
  lo: number[];
  hi: number[];
  time: number;
  steps: number;
  /** refinement level and position (in blocks, at that level) of each block; leaves only */
  levels: Int32Array;
  locations: Int32Array; // 3 per block
  /**
   * one array per variable: blocks in order, each block as [z][y][x]. Besides VARIABLES, the
   * mass fraction of each species the run carries, under the species' name (Problem.species).
   */
  data: Partial<Record<Variable, Float32Array>> & Record<string, Float32Array | undefined>;
  /**
   * A magnetized run on blocks: every face of every block, (bx + 1) x (by + 1) x (bz + 1) texels
   * per block (bz + 1 is 1 in 2D) as [z][y][x], each holding the lower faces (b_x, b_y, b_z) of
   * the cell at that texel. The texels at index bx (by, bz) hold the block's upper faces. Written
   * to the file as the dataset "ShaderousFaces"; other readers ignore it.
   */
  faces?: Float32Array;
  /** light particles, if the run has any (ShaderousParticles in an .athdf file) */
  particles?: SnapshotParticles;
  /** black holes with the metric evolved (SimConfig.spacetime): the metric's own run, to go on from (ShaderousMetric in an .athdf file) */
  spacetime?: SnapshotSpacetime;
  /** fuzzy dark matter (Problem.quantum): the wavefunction (re, im) pairs, x fastest (ShaderousWavefunction in an .athdf file) */
  quantum?: Float32Array;
  /** a planet (Problem.globe): its own cells, to go on from (ShaderousGlobe in an .athdf file); the block holds the map of longitude and latitude */
  globe?: SnapshotGlobe;
  /** written by this program: enough to set the run up again exactly */
  meta?: SnapshotMeta;
  /**
   * An axisymmetric run (Problem.geometry): its x is R and its y is z, with the third velocity
   * component v_phi. Files hold it in Athena++'s cylindrical order (R, phi, z) (io/athdf.ts).
   */
  geometry?: 'cylindrical' | 'spherical';
  /**
   * A spherical run (geometry 'spherical'): x is r, y is theta, the third velocity v_phi, which
   * is Athena++'s spherical_polar order already. `lo` and `hi` are then (r_min, 0, 0) and
   * (r_max, pi, 2 pi) (in 3D (r_max, pi - theta_c, pi / 2) from (r_min, theta_c, -pi / 2)), and
   * x1rat the ratio of neighboring radial cells at the root level (1 for uniform spacing).
   */
  x1rat?: number;
  /**
   * A snapshot captured only to be sampled at points (capture()'s lazyPressure): `press` holds
   * NaN until SnapshotSampler.prim() works a cell's out with this and keeps it. Never written
   * to a file.
   */
  pressureAt?: (cell: number) => number;
  /**
   * The pressure left to whoever takes the snapshot (capture's deferPressure; fillPressure works
   * it out): no data.press, and each cell's internal energy density and what the pressure is
   * worked out from instead.
   */
  eint?: Float32Array;
  pressureSource?: PressureSource;
  /**
   * Read to be viewed only (io/view.ts): its blocks merged to `level`, and the blocks of its tree
   * (leaves and their ancestors), which the atlas is sized for, and the file's own finest
   * level. `baked`: the view holds one field (SimConfig.viewBaked), and the snapshot has no data,
   * only its block tables. Never written to a file.
   */
  view?: { level: number; nodes: number; fileLevel: number; baked?: boolean; faces?: boolean };
}

/**
 * Version of what our files carry. Raise it when a change makes an older file's settings read
 * differently in a way the alias tables in ui/link.ts cannot undo, and handle the older number
 * where the file is loaded.
 */
export const SNAPSHOT_FORMAT = 2;

export interface SnapshotMeta {
  program: 'shaderous';
  /** SNAPSHOT_FORMAT when written; absent in files from before it was numbered, which are format 1 */
  format?: number;
  build: string;
  /** the settings, as the query string of a shareable link */
  query: string;
  /**
   * The setup document the run's problem was compiled from (setup/spec.ts), which the query's
   * keys are settings on top of: the file then restarts as itself whatever the preset files
   * have become since. Files of format 1 have none, and are read through `query` alone.
   */
  setup?: unknown;
  /** the point masses, if the run has any */
  masses?: PointMass[];
  /** a rotating frame that follows a binary: its angular velocity and the rest of its state (src/sim.ts frameTrack) */
  frame?: number[];
  /** the angular velocity of a binary's orbit, as its stars' settling found it (src/sim.ts rotationOf) */
  orbitOmega?: number;
  /** files written before there could be several: position and velocity of the one mass */
  perturber?: { pos: number[]; vel: number[] };
  /** debris energies (debris/debris.ts): the mass that has left the box, per energy bin */
  debris?: DebrisLedger;
  /**
   * A magnetized run (mhd/mhd.ts): its grid, and the faces on the grid's upper boundary along
   * each axis that is not periodic (the data's Bf1-3 hold each cell's lower faces), as planes
   * [k][j], [k][i] and [j][i]; empty along a periodic axis. With these the face field comes back
   * exactly, divergence-free.
   */
  mhd?: { n: number; nz: number; upper: number[][] };
}

export const blockCells = (s: Snapshot) => s.blockSize[0] * s.blockSize[1] * s.blockSize[2];
export const blockCount = (s: Snapshot) => s.levels.length;
export const maxLevel = (s: Snapshot) => s.levels.reduce((m, l) => Math.max(m, l), 0);

/**
 * Primitive variables from interleaved conserved state (rho, m) and (E, e_int, rho s, 0), and
 * the species' mass fractions, one array per species. Where the species set the equation of
 * state, each cell's pressure is its own composition's, as the shaders have it and as a run
 * started from these primitives turns it back into an energy (Sim's initial state).
 */
/**
 * What a relativistic state's primitives need beside the state (primitivesFrom): each cell's
 * metric (general relativity; its vectors along the grid's axes) and its magnetic field.
 */
export interface RelCells {
  metric?: (i: number) => MetricAt;
  /** The metric of a run whose gas is on a stored one (gr/stored.ts), in place of `metric`; with the run's floors. */
  stored?: (i: number) => StoredMetric;
  B?: (i: number) => [number, number, number];
}

export function primitivesFrom(cfg: SimConfig, u1: Float32Array, u2: Float32Array, X: readonly Float32Array[] = [], lazyPressure = false, rel?: RelCells): Record<Variable, Float32Array> {
  const pressure = pressureOf(cfg, u1, u2, X);
  const count = u1.length / 4;
  const out = Object.fromEntries(VARIABLES.map((v) => [v, new Float32Array(count)])) as Record<Variable, Float32Array>;
  // Special relativity: the stored state is (D, S, tau) and the internal energy density e; the
  // primitives are the proper density, v = u / W and the pressure (reference/sr.ts closedForm).
  // On a metric or with a field (reference/grmhd.ts recover): the proper density and pressure of
  // the gas recovered with them, and the velocity u~ / W of the slicing's observers, as a setup
  // gives it. (A cell held inside the excised sphere stores its gas without a field.)
  // On a stored metric (a star's, evolving beside it): gr/stored.ts storedPrim.
  if (cfg.relativity === 'general' && rel?.stored && !rel.B) {
    const floors = { rhoFloor: cfg.problem.rhoFloor, pFloor: cfg.problem.pFloor };
    for (let i = 0; i < count; i++) {
      const D = u1[4 * i];
      const c = storedPrim({ D, S: [u1[4 * i + 1], u1[4 * i + 2], u1[4 * i + 3]], E: u2[4 * i] }, rel.stored(i), cfg.eosParams.gamma, floors);
      out.rho[i] = c.rho;
      out.vel1[i] = c.v[0];
      out.vel2[i] = c.v[1];
      out.vel3[i] = c.v[2];
      out.press[i] = c.p;
      out.r0[i] = u2[4 * i + 2] / D;
    }
    return out;
  }
  if ((cfg.relativity === 'special' || cfg.relativity === 'general') && rel && (rel.metric || rel.B)) {
    for (let i = 0; i < count; i++) {
      const D = u1[4 * i];
      const m = rel.metric ? rel.metric(i) : FLAT;
      const B = rel.B && u2[4 * i + 3] !== -1 ? rel.B(i) : ([0, 0, 0] as [number, number, number]);
      const c = recover({ D, S: [u1[4 * i + 1], u1[4 * i + 2], u1[4 * i + 3]], E: u2[4 * i], B }, m, cfg.eosParams.gamma);
      const lu = m.l[0] * c.u[0] + m.l[1] * c.u[1] + m.l[2] * c.u[2];
      const W = Math.sqrt(1 + c.u[0] * c.u[0] + c.u[1] * c.u[1] + c.u[2] * c.u[2] + 2 * m.H * lu * lu);
      out.rho[i] = c.rho;
      out.vel1[i] = c.u[0] / W;
      out.vel2[i] = c.u[1] / W;
      out.vel3[i] = c.u[2] / W;
      out.press[i] = c.p;
      out.r0[i] = u2[4 * i + 2] / D;
    }
    return out;
  }
  if (cfg.relativity === 'special') {
    for (let i = 0; i < count; i++) {
      const D = u1[4 * i];
      const c = closedForm({ D, S: [u1[4 * i + 1], u1[4 * i + 2], u1[4 * i + 3]], tau: u2[4 * i] }, u2[4 * i + 1], cfg.eosParams.gamma);
      const W = Math.sqrt(1 + c.u[0] * c.u[0] + c.u[1] * c.u[1] + c.u[2] * c.u[2]);
      out.rho[i] = c.rho;
      out.vel1[i] = c.u[0] / W;
      out.vel2[i] = c.u[1] / W;
      out.vel3[i] = c.u[2] / W;
      out.press[i] = c.p;
      out.r0[i] = u2[4 * i + 2] / D;
    }
    return out;
  }
  for (let i = 0; i < count; i++) {
    const rho = u1[4 * i];
    out.rho[i] = rho;
    out.vel1[i] = u1[4 * i + 1] / rho;
    out.vel2[i] = u1[4 * i + 2] / rho;
    out.vel3[i] = u1[4 * i + 3] / rho;
    out.press[i] = lazyPressure ? NaN : pressure(i);
    out.r0[i] = rho > 0 ? u2[4 * i + 2] / rho : 0;
  }
  return out;
}

/**
 * The pressure of cell i of interleaved conserved state, as primitivesFrom() gives it: from
 * the equation of state, which takes microseconds a cell with a tabulated one (Helmholtz), so
 * a snapshot that is only sampled at some points can leave it to be worked out there
 * (Snapshot.pressureAt).
 */
export function pressureOf(cfg: PressureSource, u1: Float32Array, u2: Float32Array, X: readonly Float32Array[] = []): (i: number) => number {
  const at = cellPressure(cfg, X);
  return (i) => at(u1[4 * i], u2[4 * i + 1], i);
}

/** The pressure of cell i from its density and internal energy density, its species in X. */
function cellPressure(cfg: PressureSource, X: readonly Float32Array[]): (rho: number, eint: number, i: number) => number {
  const eos = makeEos(cfg.eos, cfg.eosParams);
  const coeffs = X.length ? problemCoefficients(cfg.problem, cfg.eosParams.gamma) : null;
  const zh1 = hydrogenParticles(cfg.problem.composition);
  const x = new Array<number>(X.length);
  return (rho, eint, i) => {
    let ce = eos;
    if (coeffs) {
      for (let s = 0; s < X.length; s++) x[s] = X[s][i];
      ce = makeEos(cfg.eos, cfg.eosParams, mixMoments(coeffs, x), zh1);
    }
    return ce.hasEnergy ? ce.pressure(rho, eint) : ce.pressure(rho, 0);
  };
}

/** What a snapshot's pressure is worked out from (Snapshot.pressureSource): the run's equation of state and composition. */
export interface PressureSource {
  eos: SimConfig['eos'];
  eosParams: SimConfig['eosParams'];
  problem: Pick<SimConfig['problem'], 'species' | 'composition' | 'speciesGamma'>;
}

/**
 * Work out the pressure a snapshot was taken without (capture's deferPressure): data.press
 * from its density, Snapshot.eint and species, the same numbers primitivesFrom() gives, and
 * eint and pressureSource dropped. The equation of state's table must be loaded (loadEosTable).
 */
export function fillPressure(snap: Snapshot): void {
  const src = snap.pressureSource;
  const eint = snap.eint;
  if (!src || !eint) return;
  const rho = snap.data.rho!;
  const X = (src.problem.species ?? []).map((k) => snap.data[k]).filter((a): a is Float32Array => !!a);
  const at = cellPressure(src, X);
  const press = new Float32Array(rho.length);
  for (let i = 0; i < rho.length; i++) press[i] = at(rho[i], eint[i], i);
  snap.data.press = press;
  delete snap.eint;
  delete snap.pressureSource;
}

/**
 * Point lookup into a snapshot: the cell that contains a position, given as a fraction of the
 * domain along each axis. Leaves do not overlap, so the block that held the previous point is
 * tried first; most lookups come in runs through one block.
 */
export class SnapshotSampler {
  private index = new Map<number, number>();
  private last = -1;
  private readonly top: number;
  private readonly rootBlocks: number[];
  private readonly cells: number;

  constructor(readonly snap: Snapshot) {
    this.top = maxLevel(snap);
    this.rootBlocks = snap.rootSize.map((n, a) => n / snap.blockSize[a]);
    this.cells = blockCells(snap);
    for (let b = 0; b < snap.levels.length; b++) {
      this.index.set(this.key(snap.levels[b], snap.locations[3 * b], snap.locations[3 * b + 1], snap.locations[3 * b + 2]), b);
    }
    // (A view that holds one field gives the block tables alone: only level() is asked of it.)
    if (snap.view?.baked) return;
    for (const v of ['rho', 'press', 'vel1', 'vel2', 'vel3'] as const) {
      if (!snap.data[v]) throw new Error(`the file has no "${v}" variable`);
    }
  }

  private key(level: number, i: number, j: number, k: number): number {
    // Block positions fit 12 bits per axis up to level ~8 of a 16-block root; levels fit 4.
    return ((level * 4096 + k) * 4096 + j) * 4096 + i;
  }

  /** Index of the block holding the point and of the cell inside it, or -1 if none does. */
  private find(f: number[]): { block: number; cell: number } | null {
    const s = this.snap;
    const tryBlock = (b: number) => {
      const l = s.levels[b];
      let cell = 0;
      let stride = 1;
      for (let a = 0; a < 3; a++) {
        const g = Math.min(Math.floor(f[a] * (s.rootSize[a] << l)), (s.rootSize[a] << l) - 1);
        const local = g - s.locations[3 * b + a] * s.blockSize[a];
        if (local < 0 || local >= s.blockSize[a]) return -1;
        cell += local * stride;
        stride *= s.blockSize[a];
      }
      return cell;
    };
    if (this.last >= 0) {
      const cell = tryBlock(this.last);
      if (cell >= 0) return { block: this.last, cell };
    }
    for (let l = this.top; l >= 0; l--) {
      const at = [0, 1, 2].map((a) => Math.min(Math.floor(f[a] * (this.rootBlocks[a] << l)), (this.rootBlocks[a] << l) - 1));
      const b = this.index.get(this.key(l, at[0], at[1], at[2]));
      if (b === undefined) continue;
      this.last = b;
      return { block: b, cell: tryBlock(b) };
    }
    return null;
  }

  private where(fx: number, fy: number, fz: number) {
    const clamp = (v: number) => Math.min(Math.max(v, 0), 1 - 1e-7);
    // (An axis of one cell, z in 2D and y and z in 1D, is the same at every point along it.)
    const hit = this.find([clamp(fx), this.snap.rootSize[1] === 1 ? 0 : clamp(fy), this.snap.rootSize[2] === 1 ? 0 : clamp(fz)]);
    if (!hit) throw new Error('the file does not cover the whole domain');
    return hit;
  }

  /**
   * Primitive state at a point, with the mass fractions of `species` if the file has every one
   * of them (otherwise none).
   */
  prim(fx: number, fy: number, fz: number, species?: readonly string[]): Prim {
    const { block, cell } = this.where(fx, fy, fz);
    const o = block * this.cells + cell;
    const d = this.snap.data;
    let p = d.press![o];
    if (p !== p && this.snap.pressureAt) {
      // Read back from the array: rounded to float32, as when it was filled up front.
      d.press![o] = this.snap.pressureAt(o);
      p = d.press![o];
    }
    const w: Prim = { rho: d.rho![o], vx: d.vel1![o], vy: d.vel2![o], vz: d.vel3![o], p, s: d.r0 ? d.r0[o] : 0 };
    if (species?.length && species.every((k) => d[k])) w.X = species.map((k) => d[k]![o]);
    // Radiation (radiation/radiation.ts): the pressure is then the gas's alone.
    if (d.Er && d.Fr1 && d.Fr2 && d.Fr3) {
      w.erad = d.Er[o];
      w.frad = [d.Fr1[o], d.Fr2[o], d.Fr3[o]];
    }
    return w;
  }

  /** Refinement level of the block at a point. */
  level(fx: number, fy: number, fz: number): number {
    return this.snap.levels[this.where(fx, fy, fz).block];
  }
}

/** How a run is started from a snapshot instead of from its preset's initial conditions. */
/**
 * The run of an evolving metric (gr/metric_run.ts), as saved: the leaves of its mesh (level
 * and block coordinates on that level), each leaf's fields (`perBlock` numbers a leaf: every
 * field over the block's cells as [z][y][x], the fields in the order of reference/z4c.ts), and
 * what the run keeps beside them, as plain numbers (`info`: MetricRun.save).
 */
export interface SnapshotSpacetime {
  levels: Int32Array;
  locations: Int32Array; // 3 per leaf
  perBlock: number;
  fields: Float32Array;
  info: Record<string, unknown>;
}

/**
 * A planet's cells (src/sphere/): the grid's size, the layers of air (0 for one layer of fluid), and the rows of `cells`, each a
 * number for every cell in the grid's order: for each layer from the top `mass.K`, `momentumX.K`... (along the planet's own axes), `heat.K` and `vapor.K`, `cloud.K` and `falling.K` of air with clouds and falling rain, and `rise.K` and `zeta.K` of air with vertical acceleration, then the `rain`;
 * for one layer `depth`, the momenta and the `dye`.
 */
export interface SnapshotGlobe {
  /** `zoom`: the place that the grid's cells crowd around (a unit vector), and how many times (src/sphere/grid.ts GlobeZoom). */
  info: { n: number; layers: number; rows: string[]; zoom?: number[] };
  cells: Float32Array;
  /** Each cell's center on the unit sphere, three numbers a cell: for other readers, and not read back. */
  centers?: Float32Array;
}

export interface Restart {
  /** black holes with the metric evolved: the metric's run as saved, in place of new data */
  spacetime?: SnapshotSpacetime;
  /** a planet's cells, in place of the setup's */
  globe?: SnapshotGlobe;
  /** fuzzy dark matter: the wavefunction (re, im) pairs, in place of the preset's */
  quantum?: Float32Array;
  time: number;
  steps: number;
  /** the point masses' state, laid over the preset's */
  masses?: Partial<PointMass>[];
  /** a rotating frame that follows a binary: its state (src/sim.ts frameTrack) */
  frame?: number[];
  /** the angular velocity of a binary's orbit, as its stars' settling found it (src/sim.ts rotationOf) */
  orbitOmega?: number;
  /** refinement level the mesh should have at a position (adaptive runs) */
  levelAt?: (x: number, y: number, z: number) => number;
  /** debris energies: what had left the box by then, per energy bin */
  debris?: DebrisLedger;
  /** the state is the run's own, taken when the star tool gave a star a magnetic field (ui/app.ts) */
  tool?: boolean;
  /** light particles, in place of the problem's */
  particles?: SnapshotParticles;
}
