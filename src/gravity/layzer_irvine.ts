/**
 * The Layzer-Irvine integral of a run in comoving coordinates (docs/numerics.md section 22,
 * gravity/layzer_irvine.wgsl): the energy check of an expanding box, which has no conserved
 * energy. After every step the diagnostics' reduction is taken of the state where the step
 * ended, and one thread adds that step's share of the integral of H (2K + W + 3P) to a buffer;
 * the readback reports K + U + W + I against its starting value.
 */
import { assemble } from '../gpu/shaders';
import { bindGroup, computePipeline } from '../gpu/device';
import type { Diagnostics } from '../sim';

/** Floats of the integral's buffer (gravity/layzer_irvine.wgsl LI). */
export const LI_FLOATS = 8;

export class LayzerIrvine {
  readonly buf: GPUBuffer;
  /** The integral must be started again from the state as it stands (a load, a reset, a restart). */
  fresh = true;
  private gInit!: GPUBindGroup;
  private gStep!: GPUBindGroup;

  private constructor(
    private device: GPUDevice,
    private pInit: GPUComputePipeline,
    private pStep: GPUComputePipeline,
  ) {
    this.buf = device.createBuffer({ size: LI_FLOATS * 4, usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_SRC | GPUBufferUsage.COPY_DST, label: 'layzer-irvine' });
  }

  static async create(d: GPUDevice): Promise<LayzerIrvine> {
    const code = assemble('gravity/layzer_irvine.wgsl');
    const [pInit, pStep] = await Promise.all([
      computePipeline(d, code, 'layzer-irvine start', { INIT: 1 }),
      computePipeline(d, code, 'layzer-irvine step'),
    ]);
    return new LayzerIrvine(d, pInit, pStep);
  }

  /** Bind to the run's parameters, clock and diagnostics' reduction (again whenever that is rebuilt). */
  bind(params: GPUBuffer, clock: GPUBuffer, red: GPUBuffer) {
    const r = { 0: params, 1: red, 2: clock, 3: this.buf };
    this.gInit = bindGroup(this.device, this.pInit, r, 'layzer-irvine start');
    this.gStep = bindGroup(this.device, this.pStep, r, 'layzer-irvine step');
  }

  /**
   * After the diagnostics' reduction of the state where a step ended (or, if fresh, of the state
   * the run stands at before its next step): that step's share of the integral, or its start.
   */
  encode(pass: GPUComputePassEncoder) {
    pass.setPipeline(this.fresh ? this.pInit : this.pStep);
    pass.setBindGroup(0, this.fresh ? this.gInit : this.gStep);
    pass.dispatchWorkgroups(1);
    this.fresh = false;
  }

  destroy() {
    this.buf.destroy();
  }
}

/**
 * The Layzer-Irvine check from a readback of the buffer (`li`) and the diagnostics of the same
 * moment: K + U + W + I less its starting value, and that relative to K + U + |W| now.
 */
export function withLayzerIrvine(d: Diagnostics, li: Float32Array): Diagnostics {
  if (li[0] !== 1) return d;
  const now = d.eKin + d.eInt + d.eGrav;
  const integral = li[3] - li[4]; // the sum less its Kahan compensation
  const residual = now + integral - li[1];
  const scale = d.eKin + Math.max(d.eInt, 0) + Math.abs(d.eGrav);
  d.layzerIrvine = { energy: now, start: li[1], integral, residual, relative: scale > 0 ? residual / scale : 0, aStart: li[5] };
  return d;
}
