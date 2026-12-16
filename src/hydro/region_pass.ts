// A stencil pass over a uniform grid: one pipeline over the whole grid.
//
// Every load of a stencil pass goes through the boundary mapping, but only a thin shell of
// cells can reach a boundary: a pass sets g_inner (hydro/common.wgsl) for a cell whose whole
// stencil is inside the grid, and its loads then skip the mapping at run time. The passes were
// once compiled twice instead, with the mapping compiled out for the interior and in general form
// for the shell. That is no longer done: WGSL lets a compiler fuse and reassociate floating-point
// arithmetic (15.7.5) and Dawn compiles Metal shaders in relaxed math mode, so two pipelines
// compiled from one source need not round alike. In Chrome 159 on an Apple M4 Pro the two
// predictors did not: a relativistic blast that is uniform along z lost that by 7e-3 of its
// density, from the layers next to the z faces, and its mirror symmetry with it (sr-blast-2d).
// One pipeline is no slower (the predict pass of a 1024^2 relativistic blast: 0.46 ms against
// 0.51; a 128^3 Sedov blast: 1.28 ms both ways).
//
// The shape of the workgroup hardly matters (Apple M4 Pro, Chrome: every shape of 64 to 256
// invocations within a few percent of the defaults), so a pass with a face-flux tile in
// workgroup memory (hydro/tile.wgsl) takes whichever shape lets its tile fit.
import { bindGroup, computePipeline, type Bindable } from '../gpu/device';

const FACE_BYTES = 48; // one face flux in the tile of hydro/tile.wgsl, viscous part included

/** Bytes of workgroup memory the face-flux tile of hydro/tile.wgsl takes for workgroup `wg`. */
export function tileBytes(wg: number[], flat: boolean): number {
  const [x, y, z] = wg;
  return FACE_BYTES * ((x + 1) * y * z + x * (y + 1) * z + (flat ? 0 : x * y * (z + 1)));
}

/** The workgroup size of a pass over a grid of `dims` cells. */
export function passWorkgroup(dims: number[], tile = false): number[] {
  const flat = dims[2] === 1;
  // A 1D run (docs/numerics.md section 30): one row, its workgroups along it.
  const line = flat && dims[1] === 1;
  // 256 invocations per workgroup either way; a single layer gets them all in the plane. A 3D
  // face-flux tile for 8 x 8 x 4 would take 42 KB, more than devices offer: half as many.
  return line ? [64, 1, 1] : flat ? [16, 16, 1] : tile ? [8, 4, 4] : [8, 8, 4];
}

/** Bind group 0 of one set of resources. */
export type RegionGroups = GPUBindGroup;

export class RegionPass {
  private constructor(
    private device: GPUDevice,
    private pipeline: GPUComputePipeline,
    private count: number[],
  ) {}

  /**
   * `tile`: the shader includes hydro/tile.wgsl, which computes each face once per workgroup
   * if the tile fits in the device's workgroup memory, and gathers if not.
   */
  static async create(device: GPUDevice, code: string, label: string, dims: number[], constants: Record<string, number> = {}, tile = false): Promise<RegionPass> {
    const { wg, pipeline } = RegionPass.variant(device, code, label, dims, constants, tile);
    return new RegionPass(device, await pipeline, dims.map((c, a) => Math.ceil(c / wg[a])));
  }

  /**
   * Ask for the pipeline create() would build with these arguments, and build nothing else: it
   * compiles in the background, and a later create() finds it compiled or compiling
   * (gpu/device.ts keeps pipelines by their code and constants).
   */
  static prefetch(device: GPUDevice, code: string, label: string, dims: number[], constants: Record<string, number> = {}, tile = false) {
    RegionPass.variant(device, code, label, dims, constants, tile).pipeline.catch(() => {});
  }

  /** The workgroup size of a pass and its pipeline, asked for. */
  private static variant(device: GPUDevice, code: string, label: string, dims: number[], constants: Record<string, number>, tile: boolean) {
    const wg = passWorkgroup(dims, tile);
    if (tile) {
      const flat = dims[2] === 1;
      const fits = tileBytes(wg, flat) <= device.limits.maxComputeWorkgroupStorageSize;
      constants = { TILE: fits ? 1 : 0, TILE_FLAT: flat ? 1 : 0, ...constants };
    }
    const pipeline = computePipeline(device, code, `${label} (${wg.join('x')})`, { ...constants, WGX: wg[0], WGY: wg[1], WGZ: wg[2] });
    return { wg, pipeline };
  }

  groups(resources: Record<number, Bindable>): RegionGroups {
    return bindGroup(this.device, this.pipeline, resources);
  }

  encode(pass: GPUComputePassEncoder, g: RegionGroups) {
    pass.setPipeline(this.pipeline);
    pass.setBindGroup(0, g);
    pass.dispatchWorkgroups(this.count[0], this.count[1], this.count[2]);
  }
}
