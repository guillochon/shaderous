// What the four solvers behind the Simulation interface (sim.ts) do alike, whatever their grid.
// (Nothing of sim.ts is imported here but types: its classes extend these.)
import { readBack } from './gpu/device';
import { beginPass } from './gpu/timing';
import type { Diagnostics, SimConfig } from './sim';

export abstract class SimBase {
  abstract readonly device: GPUDevice;
  abstract cfg: SimConfig;
  protected abstract params: GPUBuffer;
  protected abstract clock: GPUBuffer;
  /** A copy of the clock, for the timestep of a step not yet taken (previewDt). */
  protected abstract clockPreview: GPUBuffer;
  /** A diagnostics readback is in flight. */
  protected stagingBusy = false;
  /** Set by destroy(): a readback that was waiting then must not encode work on what is gone. */
  protected destroyed = false;

  get paramBuffer(): GPUBuffer {
    return this.params;
  }
  get clockBuffer(): GPUBuffer {
    return this.clock;
  }

  abstract encodeSteps(enc: GPUCommandEncoder, count: number): number;
  /** Null if a readback is in flight already, so that a frame loop can call it freely. */
  abstract readDiagnostics(): Promise<Diagnostics | null>;
  /** Diagnostics, waiting for any in-flight readback first (tests). */
  async diagnostics(): Promise<Diagnostics> {
    for (;;) {
      const d = await this.readDiagnostics();
      if (d) return d;
      await new Promise((r) => setTimeout(r, 1));
    }
  }

  /** runToEnd's look at a clock read back: the steps taken if it stands at the end, null if the run goes on. */
  protected ended([dt, t, , steps]: Float32Array, maxSteps: number): number | null {
    if (!(dt === dt) || !(t === t)) throw new Error(`clock is NaN after ${steps} steps`);
    if (dt === 0 && t > 0) return steps;
    if (steps > maxSteps) throw new Error(`no convergence to tEnd after ${steps} steps (t = ${t})`);
    return null;
  }

  /**
   * Step until the clock reaches cfg.tEnd. Returns the number of steps taken.
   *
   * Steps are submitted in batches with one clock readback per batch. The batch grows while a
   * round trip is short (Firefox reports completion only every ~100 ms, so small batches would
   * be latency-bound) but never beyond the steps estimated to remain, since steps past tEnd
   * are no-ops that still cost a full pass over the grid. `least`: the batch a slow one shrinks to.
   */
  protected async stepToEnd(batch: number, maxSteps: number, least: number): Promise<number> {
    const d = this.device;
    const buf = d.createBuffer({ size: this.clock.size, usage: GPUBufferUsage.COPY_DST | GPUBufferUsage.MAP_READ });
    let size = batch;
    try {
      for (;;) {
        const enc = d.createCommandEncoder();
        this.encodeSteps(enc, size);
        enc.copyBufferToBuffer(this.clock, 0, buf, 0, buf.size);
        d.queue.submit([enc.finish()]);
        const t0 = performance.now();
        await buf.mapAsync(GPUMapMode.READ);
        const ms = performance.now() - t0;
        const c = new Float32Array(buf.getMappedRange().slice(0));
        buf.unmap();
        const steps = this.ended(c, maxSteps);
        if (steps !== null) return steps;
        const [dt, t] = c;
        if (ms < 150) size = Math.min(size * 2, 512);
        else if (ms > 400) size = Math.max(least, size >> 1);
        if (dt > 0) size = Math.max(1, Math.min(size, Math.ceil(((this.cfg.tEnd - t - dt) / dt) * 1.1) + 1));
      }
    } finally {
      buf.destroy();
    }
  }
}

/** The solvers with a grid of their own (hyper/sim_n.ts, sphere/globe_run.ts): their diagnostics' readback, and what they have no use for. */
export abstract class PlainSim extends SimBase {
  cur = 0;
  speciesCur = 0;
  readonly speciesStride = 0;
  readonly massCount = 0;
  readonly preparing = false;
  readonly fieldShader = 'render/field.wgsl';
  protected staging: GPUBuffer | null = null;
  protected last: Diagnostics | null = null;

  /** The fastest signal, into the clock's rate. */
  protected abstract encodeRate(pass: GPUComputePassEncoder): void;
  /** The clock's pass, on its copy. */
  protected abstract previewClock(pass: GPUComputePassEncoder): void;
  protected abstract encodeDiag(pass: GPUComputePassEncoder): void;
  /** The diagnostics' records, after the clock in the buffer they are read from. */
  protected abstract diagBuffer(): GPUBuffer;
  protected abstract diagnosticsFrom(a: Float32Array): Diagnostics;

  async readDiagnostics(): Promise<Diagnostics | null> {
    if (this.stagingBusy || this.destroyed) return null;
    this.stagingBusy = true;
    const d = this.device;
    const from = this.diagBuffer();
    const head = this.clock.size;
    const staging = (this.staging ??= d.createBuffer({ label: 'staging', size: head + from.size, usage: GPUBufferUsage.COPY_DST | GPUBufferUsage.MAP_READ }));
    const enc = d.createCommandEncoder();
    const pass = beginPass(enc);
    this.encodeDiag(pass);
    pass.end();
    enc.copyBufferToBuffer(this.clock, 0, staging, 0, head);
    enc.copyBufferToBuffer(from, 0, staging, head, from.size);
    d.queue.submit([enc.finish()]);
    try {
      await staging.mapAsync(GPUMapMode.READ);
      const a = new Float32Array(staging.getMappedRange().slice(0));
      staging.unmap();
      const diag = (this.last = this.diagnosticsFrom(a));
      if (diag.steps === 0 && diag.dt === 0 && !this.destroyed) diag.dt = await this.previewDt();
      return diag;
    } finally {
      this.stagingBusy = false;
    }
  }

  /** The step the run would take now, before it has taken any (as the uniform grid's previewDt). */
  private async previewDt(): Promise<number> {
    const dt = await readBack(this.device, 4, (enc, buf) => {
      enc.copyBufferToBuffer(this.clock, 0, this.clockPreview, 0, this.clock.size);
      const pass = beginPass(enc);
      this.encodeRate(pass);
      this.previewClock(pass);
      pass.end();
      enc.copyBufferToBuffer(this.clockPreview, 0, buf, 0, 4);
    });
    return new Float32Array(dt)[0];
  }

  submitted() {}
  stepsResume(): Promise<void> | null {
    return null;
  }

  // What such a grid has no use for: point masses, stars, sources, debris.
  refreshPotential() {}
  async placeStar() {}
  massChanged() {}
  addMass(): boolean {
    return false;
  }
  async readMasses() {
    return null;
  }
  removeAddedMasses() {}
  setTracerFixed() {}
  removeMasses() {}
  async readGasLumps() {
    return null;
  }
  retuneMasses() {}
  setSources() {}
  async debris() {
    return null;
  }
  async debrisLedger() {
    return null;
  }
}
