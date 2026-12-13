// The lens box of a lensed view (plans/lensed-view.md stages 3 and 4; docs/numerics.md section
// 31): the metric of a run whose metric is stored or evolves, over the view's box, as
// render/rays_box.wgsl samples it. One rgba16float texture, ten boxes of n^3 texels stacked
// along z: alpha - 1, beta^i and gamma^ij - delta^ij, a texel the value and its gradient per
// cell. Filled by render/lens_box.wgsl from what the run gives (Simulation.lensSource).
import { bindGroupUsed, computePipeline, tex3d } from '../gpu/device';
import { assemble } from '../gpu/shaders';

/** The most cells along a side: ten boxes along z within a 3D texture's 2048, 168 MB at 128. */
export const LENS_MAX = 128;
/** The cells along a side of the finer box about a hole, and the most such boxes. */
export const LENS_FINE = 64;
const FINE_BOXES = 2;

/** A cube of the view's box ([-0.5, 0.5]^3): its middle and half its side. */
export interface LensCube {
  center: readonly [number, number, number];
  half: number;
}
/**
 * The centers of the n^3 cells of a cube of the view's box (all of it, without `at`), in a
 * run's lengths: the first cell's center and a cell's side. `lo`, `side`: the view's box there.
 */
export function lensCells(lo: readonly number[], side: number, n: number, at?: LensCube): { first: [number, number, number]; cell: number } {
  const cell = ((at ? 2 * at.half : 1) * side) / n;
  const first = [0, 1, 2].map((a) => lo[a] + (at ? at.center[a] + 0.5 - at.half : 0) * side + 0.5 * cell) as [number, number, number];
  return { first, cell };
}

/**
 * Where a lensed view's metric comes from. `version` changes when the metric has (a step
 * taken); the box is filled again then. Either `stored`, a uniform grid's three textures
 * (gr/stored.ts) of `dims` cells over the view's box, or `fill`, which writes the metric with
 * its inverse (render/lens_box.wgsl says how) at the n^3 cell centers of the view's box, or
 * returns false while it cannot yet. `fill` with `at` writes a cube of the view's box
 * instead: about each of `holes` (their places in the view's box, their masses in its
 * lengths) the rays read a finer box.
 */
export interface LensSource {
  version: number;
  stored?: { fields: readonly GPUTexture[]; dims: readonly [number, number, number] };
  /** The stored grid is the octant above three planes of symmetry, and the view's box holds its images too. */
  mirrored?: boolean;
  fill?: (out: readonly [GPUTexture, GPUTexture, GPUTexture], n: number, at?: LensCube) => boolean;
  holes?: { center: readonly [number, number, number]; mass: number }[];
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
  /** The finer boxes about holes (render/rays_box.wgsl FINE; a texel where there are none), and where they are (FineBoxes). */
  readonly fine: GPUTexture;
  readonly fineAt: GPUBuffer;
  private mid: [GPUTexture, GPUTexture, GPUTexture];
  private fineMid: [GPUTexture, GPUTexture, GPUTexture] | null;
  private pipes: Promise<{ values: GPUComputePipeline; gradients: GPUComputePipeline[] }>;
  private ready: { values: GPUComputePipeline; gradients: GPUComputePipeline[] } | null = null;
  /** What it was last filled from. */
  private filled: { source: unknown; version: number } | null = null;

  /** `holes`: with finer boxes about holes. */
  constructor(private device: GPUDevice, readonly n: number, readonly stride: number, readonly mirrored = false, readonly holes = false) {
    this.texture = tex3d(device, n, 'rgba16float', 'lens box', 10 * n, n);
    const nf = holes ? LENS_FINE : 1;
    this.fine = tex3d(device, nf, 'rgba16float', 'lens box about holes', 10 * FINE_BOXES * nf, nf);
    this.fineMid = holes ? ([0, 1, 2].map((q) => tex3d(device, nf, 'rgba32float', `lens box about a hole, values ${q}`)) as [GPUTexture, GPUTexture, GPUTexture]) : null;
    this.fineAt = device.createBuffer({ label: 'lens box: the boxes about holes', size: 48, usage: GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST });
    device.queue.writeBuffer(this.fineAt, 0, new Float32Array([0, 0, 0, 0, 0, 0, 0, 0, nf, 0, 0, 0]));
    this.mid = [0, 1, 2].map((q) => tex3d(device, n, 'rgba32float', `lens box values ${q}`)) as [GPUTexture, GPUTexture, GPUTexture];
    const code = assemble('render/lens_box.wgsl');
    this.pipes = Promise.all([
      computePipeline(device, code, 'lens box values', { STRIDE: stride, MIRROR: mirrored ? 1 : 0 }, 'values'),
      ...[0, 1].map((b) => computePipeline(device, code, 'lens box gradients', { OFFSET: 10 * b }, 'gradients')),
    ]).then(([values, ...gradients]) => (this.ready = { values, gradients }));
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
    // The finer boxes: three masses to a side about each hole, no less than eight cells of the
    // lens box and no more than a quarter of it.
    const at = new Float32Array(12);
    at[8] = this.fineMid ? LENS_FINE : 1;
    const holes = this.fineMid && src.fill ? (src.holes ?? []).slice(0, FINE_BOXES) : [];
    holes.forEach((h, b) => {
      const cube = { center: h.center, half: Math.min(0.125, Math.max(3 * h.mass, 4 / n)) };
      if (!src.fill!(this.fineMid!, LENS_FINE, cube)) return;
      at.set([...cube.center, cube.half], 4 * b);
      const enc = this.device.createCommandEncoder();
      const pass = enc.beginComputePass();
      pass.setPipeline(p.gradients[b]);
      pass.setBindGroup(0, bindGroupUsed(this.device, p.gradients[b], {
        6: this.fineMid![0].createView(), 7: this.fineMid![1].createView(), 8: this.fineMid![2].createView(), 9: this.fine.createView(),
      }, 'lens box gradients about a hole'));
      pass.dispatchWorkgroups(LENS_FINE / 4, LENS_FINE / 4, (10 * LENS_FINE) / 4);
      pass.end();
      this.device.queue.submit([enc.finish()]);
    });
    this.device.queue.writeBuffer(this.fineAt, 0, at);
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
    pass.setPipeline(p.gradients[0]);
    pass.setBindGroup(0, bindGroupUsed(this.device, p.gradients[0], {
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
    this.fine.destroy();
    this.fineAt.destroy();
    for (const t of [...this.mid, ...(this.fineMid ?? [])]) t.destroy();
  }
}
