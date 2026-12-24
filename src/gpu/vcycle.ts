// The V-cycle of the two multigrid solvers on a uniform grid (gravity/multigrid.ts, pressure/multigrid.ts).

const PRE = 2; // smoothing sweeps before restriction
const POST = 2; // and after prolongation

export interface CycleLevel {
  /** cells along each axis (half along a mirrored axis of a rectangular grid) */
  dims: [number, number, number];
  smooth: GPUBindGroup[]; // [red, black]
  residual: GPUBindGroup;
  restrict?: GPUBindGroup; // from the next finer level into this one
  prolong?: GPUBindGroup; // from the next coarser level into this one
}

export abstract class VCycle<L extends CycleLevel> {
  levels: L[] = [];
  /** the passes' workgroups along z: 4 cells, or 1 */
  protected wz = 4;
  protected pSmooth!: GPUComputePipeline;
  protected pResidual!: GPUComputePipeline;
  protected pRestrict!: GPUComputePipeline;
  protected pProlong!: GPUComputePipeline;

  protected abstract solveCoarsest(pass: GPUComputePassEncoder): void;

  protected dispatch(pass: GPUComputePassEncoder, d: readonly number[], halfX = false) {
    pass.dispatchWorkgroups(Math.ceil(d[0] / (halfX ? 16 : 8)), Math.ceil(d[1] / 8), Math.ceil(d[2] / this.wz));
  }

  protected smooth(pass: GPUComputePassEncoder, lev: L, sweeps: number) {
    pass.setPipeline(this.pSmooth);
    for (let i = 0; i < sweeps; i++)
      for (const g of lev.smooth) {
        pass.setBindGroup(0, g);
        // Each color is half the cells; the shader spreads the dispatch over every other x.
        this.dispatch(pass, lev.dims, true);
      }
  }

  encodeVCycle(pass: GPUComputePassEncoder) {
    const L = this.levels;
    const last = L.length - 1;
    for (let l = 0; l < last; l++) {
      this.smooth(pass, L[l], PRE);
      pass.setPipeline(this.pResidual);
      pass.setBindGroup(0, L[l].residual);
      this.dispatch(pass, L[l].dims);
      pass.setPipeline(this.pRestrict);
      pass.setBindGroup(0, L[l + 1].restrict!);
      this.dispatch(pass, L[l + 1].dims);
    }
    this.solveCoarsest(pass);
    for (let l = last - 1; l >= 0; l--) {
      pass.setPipeline(this.pProlong);
      pass.setBindGroup(0, L[l].prolong!);
      this.dispatch(pass, L[l].dims);
      this.smooth(pass, L[l], POST);
    }
  }

  /** Residual on the finest level, left in levels[0].res. */
  encodeResidual(pass: GPUComputePassEncoder) {
    pass.setPipeline(this.pResidual);
    pass.setBindGroup(0, this.levels[0].residual);
    this.dispatch(pass, this.levels[0].dims);
  }
}
