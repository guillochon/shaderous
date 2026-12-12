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
import type { Sim } from '../sim';
import type { MetricGpu } from './z4c';

export class GasAndMetric {
  /** Steps taken, and the time they reach. */
  steps = 0;
  get t(): number {
    return this.steps * this.dt;
  }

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
}
