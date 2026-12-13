// Gas and metric together (plans/evolving-metric.md stage 5): a Sim whose gas moves on a stored
// metric (gr/stored.ts) and a MetricGpu on the same uniform grid, each stepped with the other
// held, in turn (Strang splitting; second order in the step):
//
//   metric, half a step   the gas's conserved state held. What it weighs (gr/z4c_stress.wgsl) is
//                         found again from that state and the stage's own metric before each of
//                         the Runge-Kutta rates.
//   gas, a whole step     on the metric of mid-step, exported to the textures the gas reads
//                         (gr/z4c_export.wgsl) with its rate of change there, which is the
//                         source of the gas's energy (gr/metric.wgsl gst_source_t).
//   metric, half a step   with the new gas. (Two half steps that meet between two steps of the
//                         gas are taken as one.)
//
// Both take the same fixed step: the metric's stencils set it (a fraction of a cell, at the
// speed of light), and no gas is faster, so SimConfig.dtMax holds the gas to it.
import type { AmrSim } from '../amr/amr_sim';
import type { Data } from '../reference/z4c';
import type { BlockTree } from '../amr/tree';
import type { Sim } from '../sim';
import type { MetricGpu } from './z4c';
import type { MetricBlocks } from './z4c_blocks';
import { buildMesh, type MetricMesh, type Wants } from './z4c_mesh';

export class GasAndMetric {
  /** Steps taken, and the time they reach. */
  steps = 0;
  get t(): number {
    return this.steps * this.dt + this.extra;
  }
  /** Time taken in steps shorter than dt (stepShort: a run brought to a stop at a time between steps). */
  private extra = 0;

  private constructor(readonly sim: Sim, readonly metric: MetricGpu, readonly dt: number) {}

  /**
   * `sim`: general relativity on a stored metric with `metric.evolving`, `dtMax` this `dt`, on
   * the grid of `metric`, which has `matter`. `gamma`: the gas's adiabatic index.
   */
  static async create(sim: Sim, metric: MetricGpu, dt: number, gamma: number): Promise<GasAndMetric> {
    if (!sim.storedMetric || sim.storedMetric.targets.length !== 6) throw new Error('GasAndMetric: the gas needs a stored metric that evolves (SimConfig.metric.evolving)');
    if (!metric.cfg.matter) throw new Error('GasAndMetric: the metric needs matter (MetricConfig.matter)');
    const [nx, ny, nz] = metric.cfg.n;
    if (sim.nx !== nx || sim.ny !== ny || sim.nz !== nz) throw new Error('GasAndMetric: the gas and the metric need the same grid');
    await metric.prepareGas(gamma);
    const g = new GasAndMetric(sim, metric, Math.fround(dt));
    metric.onRate = (pass, set) => metric.encodeStress(pass, set, sim.state[sim.cur][0], sim.state[sim.cur][1]);
    // The gas starts on the metric's own fields (its rate, at a moment of rest or not, with them).
    metric.exportTo(sim.storedMetric.targets);
    return g;
  }

  /** `count` steps of the gas, the metric with it. */
  step(count = 1): void {
    const { sim, metric, dt } = this;
    metric.step(0.5 * dt);
    for (let q = 0; q < count; q++) {
      metric.exportTo(sim.storedMetric!.targets);
      sim.step(1);
      metric.step(q + 1 < count ? dt : 0.5 * dt);
    }
    // (What the gas's diagnostics and held cells read between calls: the metric of this time.)
    metric.exportTo(sim.storedMetric!.targets);
    this.steps += count;
  }

  /** One step shorter than dt, of `rest`: the gas's clock shortens its own to the stop it nears (hydro/clock.wgsl). */
  stepShort(rest: number): void {
    const { sim, metric } = this;
    metric.step(0.5 * rest);
    metric.exportTo(sim.storedMetric!.targets);
    sim.step(1);
    metric.step(0.5 * rest);
    metric.exportTo(sim.storedMetric!.targets);
    this.extra += rest;
  }

  /** After the metric and the gas are given a saved state's fields: where that run stood. */
  resume(steps: number, extra: number): void {
    this.steps = steps;
    this.extra = extra;
    this.metric.exportTo(this.sim.storedMetric!.targets);
  }
  /** What resume() takes, to save. */
  get place(): { steps: number; extra: number } {
    return { steps: this.steps, extra: this.extra };
  }

  /** After the metric is given its data again (MetricGpu.set) and the gas its own: the start. */
  restart(): void {
    this.steps = 0;
    this.extra = 0;
    this.metric.exportTo(this.sim.storedMetric!.targets);
  }
}

/**
 * The mesh of a metric beside gas on refined blocks: every block the gas's tree splits is split
 * (so the metric is nowhere coarser than the gas), and so is any block `also` asks for, down to
 * maxLevel. The metric's own balance, across edges and corners too, may split a few more.
 */
export function meshForGas(tree: BlockTree, roots: number, maxLevel: number, also?: Wants): MetricMesh {
  const split = new Set<string>();
  for (const b of tree.all()) if (b.children) split.add(`${b.level},${b.c[0]},${b.c[1]},${b.c[2]}`);
  return buildMesh([roots, roots, roots], maxLevel, (level, x, y, z) => split.has(`${level},${x},${y},${z}`) || !!also?.(level, x, y, z));
}

/**
 * Gas on its refined blocks (amr/amr_sim.ts) and the metric on its own (gr/z4c_blocks.ts), over
 * the same box and root blocks, stepped as GasAndMetric steps a uniform grid: the metric half a
 * step, the gas a whole one, the metric half a step, every block of both on the one timestep.
 * The trees are two. Each reads the other where its own cells are: what the gas weighs is
 * sampled from the gas's leaves at the metric's cells (gr/z4c_blocks_stress.wgsl), and the
 * metric and its rate are sampled from the metric's leaves at every texel of the gas's atlas
 * (gr/z4c_blocks_export.wgsl). When the gas re-meshes, the metric's mesh follows it.
 */
export class GasAndMetricBlocks {
  steps = 0;
  t = 0;
  /** The times the metric's mesh was rebuilt after the gas's. */
  remeshes = 0;
  private seen = 0;
  /** Blocks of the metric to split whatever the gas's tree (about a black hole, say). */
  also?: Wants;

  private constructor(readonly sim: AmrSim, readonly metric: MetricBlocks, public dt: number, readonly maxLevel: number) {}

  /**
   * `sim`: general relativity on a stored metric with `metric.evolving`, `dtMax` this `dt`, no
   * per-block timesteps. `metric`: on the mesh `meshForGas` gives for `sim.tree`, with `matter`.
   */
  static async create(sim: AmrSim, metric: MetricBlocks, dt: number, gamma: number, maxLevel: number, also?: Wants): Promise<GasAndMetricBlocks> {
    if (!sim.storedMetric) throw new Error('GasAndMetricBlocks: the gas needs a stored metric that evolves (SimConfig.metric.evolving)');
    await sim.compiled;
    await sim.settled;
    sim.flush();
    const tables = sim.meshTables;
    await metric.prepareGas(tables, gamma);
    const g = new GasAndMetricBlocks(sim, metric, Math.fround(dt), maxLevel);
    g.also = also;
    g.seen = sim.regrids;
    metric.onRate = (pass, set) => metric.encodeStress(pass, set, sim.state[sim.cur][0], sim.state[sim.cur][1]);
    metric.exportTo(sim.storedMetric.targets);
    return g;
  }

  /** The metric's mesh after the gas's, if the gas's changed. */
  private follow() {
    const { sim, metric } = this;
    sim.flush();
    if (sim.regrids === this.seen) return;
    this.seen = sim.regrids;
    const mesh = meshForGas(sim.tree, sim.meshTables.roots, this.maxLevel, this.also);
    const before = metric.mesh;
    metric.remesh(mesh);
    if (metric.mesh !== before) this.remeshes++;
  }

  /** The metric's half step taken, by this much, with the gas's step yet to come (stepNow). */
  private half: number | null = null;
  /**
   * One step submitted now, for a loop that cannot wait (the page's): false, and nothing
   * taken, while the gas awaits an answer (AmrSim.stepsResume). `dt` shorter than the run's
   * lands on a stop the gas's clock holds at.
   */
  stepNow(dt = this.dt): boolean {
    const { sim, metric } = this;
    if (sim.stepsResume()) return false;
    if (this.half === null) {
      this.follow();
      metric.step(0.5 * dt);
      metric.exportTo(sim.storedMetric!.targets);
      this.half = dt;
    }
    if (sim.step(1) < 1) return false;
    metric.step(0.5 * this.half);
    this.steps++;
    this.t += this.half;
    this.half = null;
    metric.exportTo(sim.storedMetric!.targets);
    return true;
  }
  /** After the metric and the gas are given a saved state's fields: where that run stood. */
  resume(steps: number, t: number): void {
    this.steps = steps;
    this.t = t;
    this.half = null;
    this.seen = this.sim.regrids;
    this.metric.exportTo(this.sim.storedMetric!.targets);
  }
  /** After the gas is given its start again (AmrSim.reset): the metric on the gas's mesh with `data`, the start. */
  restart(data: Data): void {
    const { sim, metric } = this;
    sim.flush();
    this.seen = sim.regrids;
    metric.remesh(meshForGas(sim.tree, sim.meshTables.roots, this.maxLevel, this.also));
    metric.set(data);
    this.steps = 0;
    this.t = 0;
    this.half = null;
    metric.exportTo(sim.storedMetric!.targets);
  }

  /** `count` steps of the gas, the metric with it. */
  async step(count = 1): Promise<void> {
    const { sim, metric, dt } = this;
    for (let q = 0; q < count; q++) {
      const wait = sim.stepsResume();
      if (wait) await wait;
      this.follow();
      metric.step(0.5 * dt);
      metric.exportTo(sim.storedMetric!.targets);
      sim.step(1);
      metric.step(0.5 * dt);
      this.steps++;
      this.t += dt;
    }
    // (What the gas's diagnostics read between calls: the metric of this time.)
    metric.exportTo(sim.storedMetric!.targets);
  }
}
