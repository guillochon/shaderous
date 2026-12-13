// The lens box of a lensed view (plans/lensed-view.md stages 3 and 4; docs/numerics.md section
// 31): the metric of a run whose metric is stored or evolves, over the view's box, as
// render/rays_box.wgsl samples it. One rgba16float texture, ten boxes of n^3 texels stacked
// along z: alpha - 1, beta^i and gamma^ij - delta^ij, a texel the value and its gradient per
// cell. Filled by render/lens_box.wgsl from what the run gives (Simulation.lensSource).
import { bindGroupUsed, computePipeline, tex3d } from '../gpu/device';
import { assemble } from '../gpu/shaders';

/** The most cells along a side: ten boxes along z within a 3D texture's 2048, 168 MB at 128. */
export const LENS_MAX = 128;

/**
 * Where a lensed view's metric comes from. `version` changes when the metric has (a step
 * taken); the box is filled again then. Either `stored`, a uniform grid's three textures
 * (gr/stored.ts) of `dims` cells over the view's box, or `fill`, which writes the metric with
 * its inverse (render/lens_box.wgsl says how) at the n^3 cell centers of the view's box, or
 * returns false while it cannot yet.
 */
export interface LensSource {
  version: number;
  stored?: { fields: readonly GPUTexture[]; dims: readonly [number, number, number] };
  /** The stored grid is the octant above three planes of symmetry, and the view's box holds its images too. */
  mirrored?: boolean;
  fill?: (out: readonly [GPUTexture, GPUTexture, GPUTexture], n: number) => boolean;
}

/**
 * The cells of a stored metric of n cells a side to a cell of the lens box, and the box's
 * cells along a side (twice the grid's where it holds the grid's mirror images too).
 */
export function lensStride(n: number, mirrored = false): { stride: number; n: number } {
  const all = mirrored ? 2 * n : n;
  let stride = 1;
  while (all / stride > LENS_MAX || n % stride !== 0) stride++;
  return { stride, n: all / stride };
}

export class LensBox {
  /** What the rays sample. */
  readonly texture: GPUTexture;
  private mid: [GPUTexture, GPUTexture, GPUTexture];
  private pipes: Promise<{ values: GPUComputePipeline; gradients: GPUComputePipeline }>;
  private ready: { values: GPUComputePipeline; gradients: GPUComputePipeline } | null = null;
  /** What it was last filled from. */
  private filled: { source: unknown; version: number } | null = null;

  constructor(private device: GPUDevice, readonly n: number, readonly stride: number, readonly mirrored = false) {
    this.texture = tex3d(device, n, 'rgba16float', 'lens box', 10 * n, n);
    this.mid = [0, 1, 2].map((q) => tex3d(device, n, 'rgba32float', `lens box values ${q}`)) as [GPUTexture, GPUTexture, GPUTexture];
    const code = assemble('render/lens_box.wgsl');
    this.pipes = Promise.all([
      computePipeline(device, code, 'lens box values', { STRIDE: stride, MIRROR: mirrored ? 1 : 0 }, 'values'),
      computePipeline(device, code, 'lens box gradients', undefined, 'gradients'),
    ]).then(([values, gradients]) => (this.ready = { values, gradients }));
    this.pipes.catch((e) => console.warn('lens box:', e));
  }

  /** Once its passes are compiled. */
  get compiled(): Promise<unknown> {
    return this.pipes;
  }

  /**
   * The box filled from `src`, if it is not already from this version of it. `key`: whose
   * metric it is (the run). False while the passes compile, its own or the run's.
   */
  fill(key: unknown, src: LensSource): boolean {
    const p = this.ready;
    if (!p) return false;
    if (this.filled !== null && this.filled.source === key && this.filled.version === src.version) return true;
    const n = this.n;
    if (src.fill && !src.fill(this.mid, n)) return false;
    const enc = this.device.createCommandEncoder();
    const pass = enc.beginComputePass();
    if (src.stored) {
      pass.setPipeline(p.values);
      pass.setBindGroup(0, bindGroupUsed(this.device, p.values, {
        0: src.stored.fields[0].createView(), 1: src.stored.fields[1].createView(), 2: src.stored.fields[2].createView(),
        3: this.mid[0].createView(), 4: this.mid[1].createView(), 5: this.mid[2].createView(),
      }, 'lens box values'));
      pass.dispatchWorkgroups(Math.ceil(n / 4), Math.ceil(n / 4), Math.ceil(n / 4));
    }
    pass.setPipeline(p.gradients);
    pass.setBindGroup(0, bindGroupUsed(this.device, p.gradients, {
      6: this.mid[0].createView(), 7: this.mid[1].createView(), 8: this.mid[2].createView(), 9: this.texture.createView(),
    }, 'lens box gradients'));
    pass.dispatchWorkgroups(Math.ceil(n / 4), Math.ceil(n / 4), Math.ceil((10 * n) / 4));
    pass.end();
    this.device.queue.submit([enc.finish()]);
    this.filled = { source: key, version: src.version };
    return true;
  }

  destroy(): void {
    this.texture.destroy();
    for (const t of this.mid) t.destroy();
  }
}
