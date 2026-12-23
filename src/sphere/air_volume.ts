// A planet's air in many layers, for the view in depth (render/air_volume.wgsl): the field shown, taken at even
// heights over every cell (air/lift.wgsl), then on a grid of longitude, latitude and height (air/volume.wgsl).
// Made when that view is first drawn, and again on each frame that draws it.
import { bindGroupUsed } from '../gpu/device';
import { airVolumeDims } from './shape';
import type { Pipe } from './globe_run';

export interface AirVolumeParts {
  device: GPUDevice;
  n: number;
  cells: number;
  uniform: GPUBuffer;
  find: GPUBuffer;
  /** The state, by the run's parity, and what goes with it. */
  U: GPUBuffer[];
  H: GPUBuffer[];
  /** Moist air's vapor. */
  V?: GPUBuffer[];
  phi: GPUBuffer;
  std: GPUBuffer;
  cell: GPUBuffer;
  pipes: { lift: Pipe; spread: Pipe; volume: Pipe };
}

export class AirVolume {
  private made: { texture: GPUTexture; lift: GPUBuffer; near: GPUBuffer; spread: GPUBindGroup } | null = null;
  private groups: { view: GPUBuffer; range: GPUBuffer; lift: GPUBindGroup[]; volume: GPUBindGroup } | null = null;
  private spreadDone = false;
  /** `thickness`: the height of the air shown, over the planet's radius. */
  constructor(private readonly p: AirVolumeParts, readonly thickness: number) {}

  private make() {
    const { device: d, n, cells, uniform, find, pipes } = this.p;
    const size = airVolumeDims(n);
    const texture = d.createTexture({ label: 'air in depth', size, dimension: '3d', format: 'rgba16float', usage: GPUTextureUsage.STORAGE_BINDING | GPUTextureUsage.TEXTURE_BINDING | GPUTextureUsage.COPY_SRC });
    const buf = (label: string, bytes: number) => d.createBuffer({ label, size: bytes, usage: GPUBufferUsage.STORAGE });
    const near = buf('air in depth: cells', 16 * size[0] * size[1]);
    return { texture, near, lift: buf('air in depth: columns', 4 * cells * size[2]), spread: bindGroupUsed(d, pipes.spread, { 0: uniform, 1: find, 2: texture.createView(), 3: near }) };
  }
  get texture(): GPUTexture {
    return (this.made ??= this.make()).texture;
  }

  /** Fill the texture from the state of parity `cur`, for the field and color scale in `view` (the renderer's), its range into `range`. */
  encode(pass: GPUComputePassEncoder, cur: number, view: GPUBuffer, range: GPUBuffer) {
    const { device: d, n, cells, uniform, U, H, V, phi, std, cell, pipes } = this.p;
    const m = (this.made ??= this.make());
    if (this.groups?.view !== view || this.groups.range !== range) {
      this.groups = {
        view, range,
        lift: [0, 1].map((q) => bindGroupUsed(d, pipes.lift, { 0: uniform, 1: U[q], 2: H[q], 3: phi, 4: std, 5: cell, 6: m.lift, 7: view, 8: range, 9: V?.[q] ?? U[q] })),
        volume: bindGroupUsed(d, pipes.volume, { 0: uniform, 1: m.lift, 2: m.near, 3: view, 4: m.texture.createView() }),
      };
    }
    const [w, h, z] = airVolumeDims(n);
    const go = (pipe: Pipe, group: GPUBindGroup, x: number, y: number, k: number) => {
      pass.setPipeline(pipe);
      pass.setBindGroup(0, group);
      pass.dispatchWorkgroups(x, y, k);
    };
    if (!this.spreadDone) go(pipes.spread, m.spread, w / 8, h / 8, 1);
    this.spreadDone = true;
    go(pipes.lift, this.groups.lift[cur], Math.ceil(cells / 128), 1, 1);
    go(pipes.volume, this.groups.volume, w / 8, h / 8, z / 4);
  }

  destroy() {
    this.made?.texture.destroy();
    this.made?.near.destroy();
    this.made?.lift.destroy();
    this.made = this.groups = null;
  }
}
