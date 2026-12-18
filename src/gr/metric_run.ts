/**
 * Black holes in vacuum as the page runs them (plans/evolving-metric.md stage 7): the metric on
 * refined blocks (gr/z4c_blocks.ts) with each level at its own pace, the holes followed and the
 * mesh rebuilt about them (gr/z4c_holes.ts), the data solved in a worker (gr/puncture_solve.ts),
 * and what a person is shown: the fields on a uniform box (MetricBlocks.show), each hole's
 * horizon, the wave at a sphere and the constraints.
 *
 * Lengths and times are in units of M (G = c = 1); the holes' center is the origin. Space is
 * the half z > 0 (the holes and their momenta lie in z = 0, their spins along z); with
 * `symmetry: 'halfturn'` (two equal holes, each the other turned half way about z) also only
 * the half y > 0.
 */
import { brillLindquist } from '../reference/z4c';
import { NF } from '../reference/z4c';
import type { Puncture } from '../reference/bowen_york';
import { solvePuncturesOffThread } from './puncture_solve';
import { MetricBlocks, type BlockEdge } from './z4c_blocks';
import { Holes, geometry, harmonics, horizon, psi4, radiated, type Horizon, type V3 } from './z4c_holes';
import { ball, buildMesh, fieldsOnLeaves, type MetricMesh } from './z4c_mesh';
import type { SnapshotSpacetime } from '../io/snapshot';
import type { MetricAbout } from './about';

export interface MetricRunConfig {
  holes: Puncture[];
  /** Half the side of the box. */
  extent: number;
  /** The root level's cell, and the levels of refinement about each hole: the finest cell is dx0 / 2^levels. */
  dx0: number;
  levels: number;
  /** Cells of a level from a hole to that level's edge (32: as the validation's runs; 16 is cheaper and coarser). */
  reach: number;
  symmetry: 'none' | 'halfturn';
  /** Out to this radius the cells are of dx0 / 8 at least, and the wave is read at 5/6 of it. */
  zone: number;
  /** The most GPU memory the metric may take, in bytes. */
  budget: number;
  /** The damping of the shift, and of the Kreiss-Oliger dissipation (reference/z4c.ts DEFAULTS otherwise). */
  eta?: number;
  sigma?: number;
}

/** A horizon as the page draws it: the surface r = sum of shape[k] Y_k(direction) about `center`. */
export interface ShownHorizon {
  center: V3;
  shape: Float64Array;
  mass: number;
  /** The dimensionless spin along z. */
  spin: number;
  common: boolean;
}

export interface MetricTallies {
  t: number;
  steps: number;
  blocks: number;
  capacity: number;
  finestCell: number;
  /** The Hamiltonian and momentum constraints' norms, the least lapse, whether every field is finite. */
  ham: number;
  mom: number;
  lapseMin: number;
  finite: boolean;
  /** Each hole followed: where it is. */
  holes: V3[];
  horizons: ShownHorizon[];
  /** When a horizon around both holes was first found. */
  mergedAt: number | null;
  /** The wave: where it is read, |psi4| of l = 2, m = 2 there times that radius, and the energy carried off in l = 2 so far as a fraction of the mass. */
  waveRadius: number;
  psi4: number;
  /** The real and imaginary parts of that mode, times the radius: the waveform. */
  psi4Re: number;
  psi4Im: number;
  radiated: number;
  /** The total mass of the data. */
  mass: number;
  /** The mesh wanted more blocks than fit, and is held as it was. */
  full: boolean;
  /** Seconds of the last advance per unit of time. */
  secondsPerM: number;
}

/** Whether the holes are two, each the other after half a turn about z through the origin. */
export function halfTurnSymmetric(holes: readonly Puncture[]): boolean {
  if (holes.length !== 2) return false;
  const [a, b] = holes;
  const near = (x: number, y: number) => Math.abs(x - y) <= 1e-9 * (1 + Math.abs(x) + Math.abs(y));
  const v = (p?: readonly number[]) => p ?? [0, 0, 0];
  return near(a.m, b.m) && near(a.at[0], -b.at[0]) && near(a.at[1], -b.at[1]) && near(a.at[2], b.at[2])
    && near(v(a.p)[0], -v(b.p)[0]) && near(v(a.p)[1], -v(b.p)[1]) && near(v(a.p)[2], v(b.p)[2])
    && near(v(a.s)[0], -v(b.s)[0]) && near(v(a.s)[1], -v(b.s)[1]) && near(v(a.s)[2], v(b.s)[2]);
}

/** Why holes cannot be run in the half z > 0, or null. */
export function mirrorRefusal(holes: readonly Puncture[]): string | null {
  for (const h of holes) {
    if (Math.abs(h.at[2]) > 1e-9 || Math.abs(h.p?.[2] ?? 0) > 1e-9) return 'The holes and their momenta lie in the plane z = 0, so far (the half z > 0 is evolved)';
    if (Math.abs(h.s?.[0] ?? 0) > 1e-9 || Math.abs(h.s?.[1] ?? 0) > 1e-9) return 'The spins are along z, so far (the half z > 0 is evolved)';
  }
  return null;
}

interface Layout {
  origin: V3;
  root: V3;
  edges: [BlockEdge, BlockEdge, BlockEdge, BlockEdge, BlockEdge, BlockEdge];
  turn: number;
  start: V3[];
  mesh: MetricMesh;
}

/** The box, the holes followed and the first mesh of a run. */
function layoutOf(c: MetricRunConfig): Layout {
  const half = c.symmetry === 'halfturn';
  const n = Math.max(2, 2 * Math.round(c.extent / (16 * c.dx0)));
  const e = (n * 16 * c.dx0) / 2;
  let origin: V3 = [-e, -e, 0];
  let root: V3 = [n, n, n / 2];
  let edges: Layout['edges'] = ['outgoing', 'outgoing', 'outgoing', 'outgoing', 'mirror', 'outgoing'];
  let start = c.holes.map((h) => [h.at[0], h.at[1], h.at[2]] as V3);
  let turn = -1;
  if (half) {
    // The half that holds the first hole whole: y > 0, or x > 0 if the holes lie along x.
    turn = Math.abs(c.holes[0].at[1]) >= Math.abs(c.holes[0].at[0]) ? 1 : 0;
    origin = turn === 1 ? [-e, 0, 0] : [0, -e, 0];
    root = turn === 1 ? [n, n / 2, n / 2] : [n / 2, n, n / 2];
    edges = turn === 1 ? ['outgoing', 'outgoing', 'halfturn', 'outgoing', 'mirror', 'outgoing'] : ['halfturn', 'outgoing', 'outgoing', 'outgoing', 'mirror', 'outgoing'];
    const inside = c.holes.find((h) => h.at[turn] > 0) ?? c.holes[0];
    start = [[inside.at[0], inside.at[1], inside.at[2]]];
  }
  const zone = ball([0, 0, 0], c.zone, 3, c.dx0, origin);
  const mesh = Holes.mesh(root, start, c.levels, c.reach, c.dx0, origin, zone, 16, turn);
  return { origin, root, edges, turn, start, mesh };
}

/** The mesh a saved run had: the tree whose leaves are the file's. */
function savedMesh(saved: SnapshotSpacetime, root: V3): MetricMesh {
  const info = saved.info as { root?: number[] };
  if (!info.root || info.root.some((r, a) => r !== root[a])) throw new Error('The file’s black holes were run in another box (its size, or half the space where this run takes the whole): load it with the setup it was saved from');
  const split = new Set<string>();
  let deep = 0;
  for (let b = 0; b < saved.levels.length; b++) {
    const l = saved.levels[b];
    deep = Math.max(deep, l);
    for (let s = 1; s <= l; s++) split.add(`${l - s},${saved.locations[3 * b] >> s},${saved.locations[3 * b + 1] >> s},${saved.locations[3 * b + 2] >> s}`);
  }
  const mesh = buildMesh(root, deep, (l, x, y, z) => split.has(`${l},${x},${y},${z}`));
  if (mesh.leaves.length !== saved.levels.length) throw new Error('The file’s metric does not hold a whole mesh');
  return mesh;
}

/** The blocks the first mesh of a run has, and the GPU memory a metric of that many takes with a fifth to spare: to refuse a run before making it. */
export function metricRunSize(c: MetricRunConfig): { blocks: number; bytes: number } {
  const blocks = layoutOf(c).mesh.leaves.length;
  return { blocks, bytes: MetricBlocks.bytes(Math.ceil(1.2 * blocks), true) };
}

export class MetricRun {
  t = 0;
  tallies: MetricTallies;
  /** Set while the data are solved and loaded: what is being done. */
  stage = '';
  private track!: Holes;
  private dt = 0;
  private chunk = 0;
  private textures: Float32Array[] | null = null;
  private history: { t: number[]; psi: [number, number][][] } = { t: [], psi: [] };
  private guesses = new Map<string, Float64Array>();
  private lastTally = -Infinity;
  private lastHorizon = -Infinity;
  private lastCommon = -Infinity;
  private busy = false;
  private destroyed = false;
  private readonly waveRadius: number;
  private adm = 1;
  private readonly start: V3[];

  private constructor(readonly m: MetricBlocks, readonly cfg: MetricRunConfig, private readonly lay: Layout) {
    this.waveRadius = (5 * cfg.zone) / 6;
    this.start = lay.start;
    this.tallies = this.blank();
  }

  private blank(): MetricTallies {
    return {
      t: 0, steps: 0, blocks: this.m.mesh.leaves.length, capacity: this.m.capacity, finestCell: this.m.dxFinest, ham: 0, mom: 0, lapseMin: 1, finite: true,
      holes: this.start.map((p) => [p[0], p[1], p[2]] as V3), horizons: [], mergedAt: null, waveRadius: this.waveRadius, psi4: 0, psi4Re: 0, psi4Im: 0, radiated: 0, mass: this.adm, full: false, secondsPerM: 0,
    };
  }

  /**
   * The run made and its data loaded. `onStage` is told what is being done (the solve takes
   * most of a minute for holes with momentum or spin).
   */
  static async create(device: GPUDevice, cfg: MetricRunConfig, onStage: (text: string) => void = () => {}, saved?: SnapshotSpacetime): Promise<MetricRun> {
    const refusal = mirrorRefusal(cfg.holes);
    if (refusal) throw new Error(refusal);
    if (cfg.symmetry === 'halfturn' && !halfTurnSymmetric(cfg.holes)) throw new Error('Half the space is enough only for two equal holes, each the other turned half way about z');
    const lay = layoutOf(cfg);
    const per = MetricBlocks.bytes(1000, true) / 1000;
    // (A hole on a corner of its blocks, as one at the origin is, has the fewest blocks about it
    // that it can: once it has moved at all it has more. Room is made for that.)
    const moved = Holes.mesh(lay.root, lay.start.map((p) => [p[0] + 1e-3, p[1] + 1e-3, p[2]] as V3), cfg.levels, cfg.reach, cfg.dx0, lay.origin, ball([0, 0, 0], cfg.zone, 3, cfg.dx0, lay.origin), 16, lay.turn).leaves.length;
    // A run saved: its mesh, in place of the first one (which a restart goes back to).
    const first = saved ? savedMesh(saved, lay.root) : lay.mesh;
    const wanted = Math.max(lay.mesh.leaves.length, moved, first.leaves.length);
    const capacity = Math.max(lay.mesh.leaves.length, Math.min(Math.ceil(1.25 * wanted), Math.floor(cfg.budget / per)));
    if (MetricBlocks.bytes(lay.mesh.leaves.length, true) > cfg.budget) {
      throw new Error(`These holes need ${lay.mesh.leaves.length} blocks, ${(MetricBlocks.bytes(lay.mesh.leaves.length, true) / 2 ** 30).toFixed(1)} GB of GPU memory, more than the ${(cfg.budget / 2 ** 30).toFixed(1)} GB allowed: fewer levels, a smaller box or wave zone, or half the space where the holes allow it`);
    }
    onStage('Compiling the equations');
    const params = { sigma: cfg.sigma ?? 0.2, ...(cfg.eta !== undefined ? { eta: cfg.eta } : {}) };
    const m = await MetricBlocks.create(device, { dx0: cfg.dx0, origin: lay.origin, edges: lay.edges, params, capacity }, first);
    const run = new MetricRun(m, cfg, lay);
    await Promise.all([m.enableBins(0.25), m.prepareShow()]);
    if (saved) {
      run.saved = { from: saved, mesh: first };
      await run.resume(saved, onStage);
    }
    else await run.load(onStage);
    return run;
  }

  /** The data onto the first mesh (solved once, kept for a restart). */
  private async load(onStage: (text: string) => void): Promise<void> {
    const { cfg, m } = this;
    if (!this.textures) {
      const still = cfg.holes.every((h) => !(h.p ?? [0, 0, 0]).some((v) => v !== 0) && !(h.s ?? [0, 0, 0]).some((v) => v !== 0));
      if (still) {
        onStage('Setting up the initial conditions');
        await new Promise((r) => setTimeout(r));
        // (Holes at rest without spin: the data are known in closed form.)
        this.textures = fieldsOnLeaves(m.layout, NF, brillLindquist(cfg.holes.map((h) => ({ m: h.m, at: h.at }))));
        this.adm = cfg.holes.reduce((s, h) => s + h.m, 0);
      } else {
        onStage('Solving for the black holes’ initial data (most of a minute)');
        const solved = await solvePuncturesOffThread(cfg.holes, {}, m.layout);
        this.textures = solved.textures!;
        this.adm = solved.adm;
      }
    }
    if (this.destroyed) return;
    onStage('Setting up the initial conditions');
    await m.setTexturesInParts(this.textures);
    this.track = new Holes(m, this.start, cfg.levels, cfg.reach, ball([0, 0, 0], cfg.zone, 3, cfg.dx0, this.lay.origin));
    this.track.bins = true;
    this.dt = 0.5 * m.dxFinest;
    this.chunk = m.binsDt(this.dt);
    this.t = 0;
    this.history = { t: [], psi: [] };
    this.guesses.clear();
    this.lastTally = this.lastHorizon = this.lastCommon = -Infinity;
    this.tallies = this.blank();
    await this.tally(true);
  }

  /**
   * The run as it stands, to save: the mesh's leaves, their fields, and the holes followed, the
   * wave's history (for the energy carried off) and the time. A run that goes on from it takes
   * its first step as a run's first (the per-level paces start anew), so it is the same run to
   * the scheme's accuracy, not to the bit.
   */
  async save(): Promise<SnapshotSpacetime> {
    while (this.busy) await new Promise((r) => setTimeout(r, 5));
    this.busy = true;
    try {
      const { m } = this;
      const leaves = m.mesh.leaves;
      const fields = await m.read();
      return {
        levels: Int32Array.from(leaves.map((l) => l.level)),
        locations: Int32Array.from(leaves.flatMap((l) => [l.x, l.y, l.z])),
        perBlock: fields.length / leaves.length,
        fields,
        info: {
          t: this.t, steps: m.steps, root: this.lay.root, holes: this.track.at.map((p) => [...p]), mass: this.adm, mergedAt: this.tallies.mergedAt,
          wave: { t: this.history.t, psi: this.history.psi }, levelsMax: this.cfg.levels, extent: this.cfg.extent, symmetry: this.cfg.symmetry,
        },
      };
    } finally {
      this.busy = false;
    }
  }

  /** Goes on from a run saved (save()): this metric's mesh is already that one's (create). */
  private async resume(saved: SnapshotSpacetime, onStage: (text: string) => void): Promise<void> {
    const { cfg, m } = this;
    const info = saved.info as { t: number; steps: number; holes: V3[]; mass: number; mergedAt: number | null; wave: { t: number[]; psi: [number, number][][] } };
    onStage('Loading the black holes’ saved state');
    await new Promise((r) => setTimeout(r));
    // Each leaf's fields to where the textures hold them (as fieldsOnLeaves lays them out).
    const { atlas: A, layers: Lz, block: B } = m.layout;
    const nx = A * B;
    const B3 = B ** 3;
    if (saved.perBlock !== NF * B3) throw new Error('The file’s metric is not one this version reads (its fields or its blocks differ)');
    const where = new Map<string, number>();
    for (let b = 0; b < saved.levels.length; b++) where.set(`${saved.levels[b]},${saved.locations[3 * b]},${saved.locations[3 * b + 1]},${saved.locations[3 * b + 2]}`, b);
    const tex = Array.from({ length: Math.ceil(NF / 4) }, () => new Float32Array(4 * nx * nx * Lz * B));
    m.mesh.leaves.forEach((l, slot) => {
      const b = where.get(`${l.level},${l.x},${l.y},${l.z}`);
      if (b === undefined) throw new Error('The file’s metric does not hold the mesh its own list of blocks gives');
      const sx = slot % A, sy = Math.floor(slot / A) % A, sz = Math.floor(slot / (A * A));
      for (let f = 0; f < NF; f++) {
        const src = saved.fields.subarray((b * NF + f) * B3, (b * NF + f + 1) * B3);
        const t = tex[f >> 2];
        for (let k = 0; k < B; k++) for (let j = 0; j < B; j++) {
          const row = 4 * (sx * B + nx * (sy * B + j + nx * (sz * B + k))) + (f & 3);
          const o = B * (j + B * k);
          for (let i = 0; i < B; i++) t[row + 4 * i] = src[o + i];
        }
      }
    });
    if (this.destroyed) return;
    await m.setTexturesInParts(tex);
    m.t = info.t;
    m.steps = info.steps;
    this.track = new Holes(m, info.holes, cfg.levels, cfg.reach, ball([0, 0, 0], cfg.zone, 3, cfg.dx0, this.lay.origin));
    this.track.bins = true;
    this.dt = 0.5 * Math.min(m.dxFinest, cfg.dx0 / 2 ** cfg.levels);
    this.chunk = m.binsDt(this.dt);
    this.t = info.t;
    this.adm = info.mass;
    this.history = { t: [...info.wave.t], psi: info.wave.psi.map((v) => v.map((c) => [c[0], c[1]] as [number, number])) };
    this.guesses.clear();
    this.lastTally = this.lastHorizon = this.lastCommon = -Infinity;
    this.tallies = this.blank();
    this.tallies.mergedAt = info.mergedAt;
    await this.tally(true);
  }

  private saved?: { from: SnapshotSpacetime; mesh: MetricMesh };

  /** Back to the start: the first mesh and the data again. */
  async reset(): Promise<void> {
    while (this.busy) await new Promise((r) => setTimeout(r, 5));
    this.busy = true;
    try {
      // (A run that went on from a file goes back to the file's state.)
      this.m.remesh(this.saved?.mesh ?? this.lay.mesh);
      if (this.saved) await this.resume(this.saved.from, () => {});
      else await this.load(() => {});
    } finally {
      this.busy = false;
    }
  }

  /** Whether an advance is under way (another is then not started). */
  get advancing(): boolean {
    return this.busy;
  }

  /** The time one advance covers: a whole step of the slowest blocks. */
  get stepTime(): number {
    return this.chunk;
  }

  /**
   * Forward by about `time` (whole steps of the slowest blocks, at least one), the holes
   * followed; then the tallies, as often as they are due.
   */
  async advance(time: number): Promise<void> {
    if (this.busy || this.destroyed || !this.tallies.finite) return;
    this.busy = true;
    const t0 = performance.now();
    try {
      const n = Math.max(1, Math.round(time / this.chunk));
      for (let q = 0; q < n && !this.destroyed; q++) {
        await this.track.advance(this.dt, Math.round(this.chunk / this.dt));
        this.t = this.m.t;
        await this.tally(false);
      }
      this.tallies.secondsPerM = (performance.now() - t0) / 1000 / (n * this.chunk);
    } finally {
      this.busy = false;
    }
  }

  private async tally(all: boolean): Promise<void> {
    const { m, tallies: y } = this;
    y.t = this.t;
    y.steps = m.steps;
    y.blocks = m.mesh.leaves.length;
    y.full = this.track.full;
    y.finestCell = m.dxFinest;
    y.holes = this.track.at.map((p) => [p[0], p[1], p[2]] as V3);
    // (Half the space: the twin is where the half turn puts it.)
    if (this.lay.turn >= 0) y.holes.push(...y.holes.map((p) => [-p[0], -p[1], p[2]] as V3));
    y.mass = this.adm;
    // The wave, every half M (its energy is an integral over time).
    if (all || this.t - (this.history.t[this.history.t.length - 1] ?? -Infinity) >= 0.5 - 1e-9) {
      const modes = await psi4(m, this.waveRadius);
      // (A run gone on from a file reads the wave again at the time its history ends.)
      if (this.history.t[this.history.t.length - 1] === this.t) {
        this.history.t.pop();
        this.history.psi.pop();
      }
      this.history.t.push(this.t);
      this.history.psi.push(modes);
      y.psi4 = this.waveRadius * Math.hypot(modes[4][0], modes[4][1]);
      y.psi4Re = this.waveRadius * modes[4][0];
      y.psi4Im = this.waveRadius * modes[4][1];
      let E = 0;
      for (let mm = 0; mm < 5; mm++) {
        const e = radiated(this.history.t, this.history.psi.map((v) => v[mm]), this.waveRadius);
        E += e[e.length - 1];
      }
      y.radiated = E / this.adm;
    }
    if (all || this.t - this.lastTally >= 1 - 1e-9) {
      this.lastTally = this.t;
      const n = await m.norms(0);
      y.ham = n.ham;
      y.mom = n.mom;
      y.lapseMin = n.alphaMin;
      y.finite = n.finite;
    }
    if (y.finite && (all || this.t - this.lastHorizon >= 2 - 1e-9)) {
      this.lastHorizon = this.lastCommon = this.t;
      y.horizons = await this.horizons();
    } else if (y.finite && this.near() && this.tallies.mergedAt === null && this.t - this.lastCommon >= 0.5 - 1e-9) {
      // Two holes near each other and no horizon about both yet: that one is looked for four
      // times as often as the others are found again, so that the time it first appears
      // (mergedAt) is known to half a unit of time.
      this.lastCommon = this.t;
      const both = await this.horizons(true);
      if (both.length) y.horizons = both;
    }
  }

  /** Two holes, within 2.5 of their mass of each other: a horizon about both is looked for. */
  private near(): boolean {
    const { cfg } = this;
    if (cfg.holes.length !== 2) return false;
    const at = this.track.at;
    const sep = this.lay.turn >= 0 ? 2 * Math.hypot(at[0][0], at[0][1]) : Math.hypot(at[0][0] - at[1][0], at[0][1] - at[1][1]);
    return sep < 2.5 * cfg.holes.reduce((s, q) => s + q.m, 0);
  }

  /** The horizons there are: one about both holes once there is one, else one about each. */
  private async horizons(commonOnly = false): Promise<ShownHorizon[]> {
    const { m, cfg } = this;
    const h = m.dxFinest;
    const total = cfg.holes.reduce((s, q) => s + q.m, 0);
    const out: ShownHorizon[] = [];
    const find = async (key: string, center: V3, rMin: number, rMax: number, nTheta: number, nPhi: number): Promise<Horizon | null> => {
      const guess = this.guesses.get(key);
      let z = await horizon(m, center, rMin, rMax, h, 40, nTheta, nPhi, guess ? { guess } : {});
      // (A surface carried over from the last search that no longer leads to one: look afresh.)
      if (!z.converged && guess) z = await horizon(m, center, rMin, rMax, h, 40, nTheta, nPhi);
      if (!z.converged || !z.shape) {
        this.guesses.delete(key);
        return null;
      }
      // (The surface is about the center it was found from: kept only for that center.)
      this.guesses.set(key, z.shape);
      return z;
    };
    const spinOf = (z: Horizon) => {
      const mass = Math.sqrt(z.mass ** 2 + z.spin[2] ** 2 / (4 * z.mass ** 2));
      return { mass, spin: z.spin[2] / (mass * mass) };
    };
    // Both holes: looked for once they are near, about the origin (their center).
    const twin = this.lay.turn >= 0;
    const at = this.track.at;
    if (this.near()) {
      const c = await find('common', [0, 0, 0], 0.2 * total, 2.5 * total, 8, 16);
      if (c) {
        if (this.tallies.mergedAt === null) this.tallies.mergedAt = this.t;
        return [{ center: [0, 0, 0], shape: c.shape!, ...spinOf(c), common: true }];
      }
    }
    if (this.tallies.mergedAt !== null || commonOnly) return [];
    for (let q = 0; q < at.length; q++) {
      const mass = cfg.holes[q].m;
      // (The search's center moves with the hole: the last surface is no start for it.)
      this.guesses.delete(`hole ${q}`);
      const z = await find(`hole ${q}`, [at[q][0], at[q][1], at[q][2]], 0.2 * mass, 2.4 * mass, 6, 12);
      if (!z) continue;
      const one: ShownHorizon = { center: [at[q][0], at[q][1], at[q][2]], shape: z.shape!, ...spinOf(z), common: false };
      out.push(one);
      // (Half the space: the twin's horizon is this one turned half way.)
      if (twin) out.push({ ...one, center: [-one.center[0], -one.center[1], one.center[2]], shape: turnedShape(z.shape!) });
    }
    return out;
  }

  /** The fields on the cells about a point, for the query readout's equations (MetricBlocks.about). */
  async about(p: Readonly<V3>): Promise<MetricAbout | null> {
    return this.destroyed ? null : this.m.about(p);
  }

  /** The lapse at points (anywhere: the mirrors and the half turn are followed), for the page's probe. */
  async lapseAt(points: readonly Readonly<V3>[]): Promise<Float64Array> {
    return (await geometry(this.m, points)).alpha;
  }

  /**
   * The fields on a uniform box of n cells, the first cell's center at `lo`, into a uniform
   * run's two state textures (gr/z4c_blocks_show.wgsl says what each channel holds).
   */
  show(out: readonly [GPUTexture, GPUTexture], lo: Readonly<V3>, cell: number, n: Readonly<V3>, derived: boolean): void {
    if (this.destroyed) return;
    this.m.show(out, lo, cell, n, derived);
  }

  /** The metric for a lensed view's rays, on a uniform box (MetricBlocks.lens). False while its pass compiles. */
  lens(out: readonly [GPUTexture, GPUTexture, GPUTexture], lo: Readonly<V3>, cell: number, n: Readonly<V3>): boolean {
    return !this.destroyed && this.m.lens(out, lo, cell, n);
  }

  /** GPU memory of the metric, in bytes. */
  get bytes(): number {
    return MetricBlocks.bytes(this.m.capacity, true);
  }

  destroy(): void {
    this.destroyed = true;
    const m = this.m;
    // (An advance under way reads the metric back: it is let finish first.)
    const wait = () => (this.busy ? setTimeout(wait, 20) : m.destroy());
    wait();
  }
}

/** The harmonics' degree a shape of nk coefficients has. */
function degreeOf(nk: number): number {
  return Math.round(Math.sqrt(nk)) - 1;
}

/** A surface's shape after half a turn about z: Y_lm changes sign for odd m. */
function turnedShape(shape: Float64Array): Float64Array {
  const L = degreeOf(shape.length);
  const out = new Float64Array(shape.length);
  for (let l = 0; l <= L; l++) for (let mm = -l; mm <= l; mm++) out[l * l + l + mm] = (Math.abs(mm) % 2 === 1 ? -1 : 1) * shape[l * l + l + mm];
  return out;
}

const scratch = new Map<number, Float64Array>();
/** The radius of a horizon's surface along a unit vector. */
export function horizonRadius(z: ShownHorizon, dir: Readonly<V3>): number {
  const nk = z.shape.length;
  let y = scratch.get(nk);
  if (!y) scratch.set(nk, (y = new Float64Array(nk)));
  harmonics(degreeOf(nk), dir, y);
  let r = 0;
  for (let k = 0; k < nk; k++) r += z.shape[k] * y[k];
  return r;
}
