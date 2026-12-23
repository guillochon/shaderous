// The clouds and the rain of a planet's moist air for the view from space (render/earth.wgsl): what each column holds (air/sky.wgsl), on the
// map of longitude and latitude (air/sky_map.wgsl), and the wind that carries the small clouds (air/sky_wind.wgsl). Made when that view is
// first shown, and drawn again on each frame that shows it.
import { bindGroupUsed, computePipeline } from '../gpu/device';
import { assemble } from '../gpu/shaders';
import type { AirVolumeParts } from './air_volume';
import type { Pipe } from './globe_run';

/** Points of the map of the carrying wind: every 5 degrees. */
export const SKY_WIND = [72, 36] as const;

export interface SkyParts extends Omit<AirVolumeParts, 'pipes' | 'phi' | 'std' | 'V'> {
  V: GPUBuffer[];
  /** The ground's pressure, then the rain. */
  ps: GPUBuffer;
  /** The map's width and height. */
  map: readonly [number, number];
  /** A meter a second in the code's units, and the air's gas constant over the vapor's. */
  speed: number;
  ratio: number;
  spread: Pipe;
}

export class Sky {
  private made: { clouds: GPUTexture; winds: GPUTexture; wind: GPUTexture; near: GPUBuffer; sky: GPUBuffer; pipes: Pipe[]; spread: GPUBindGroup; column: GPUBindGroup[]; map: GPUBindGroup; carry: GPUBindGroup } | null = null;
  private making: Promise<void> | null = null;
  private spreadDone = false;
  private gone = false;
  constructor(private readonly p: SkyParts) {}

  /** The textures, once they can be filled; until then this starts making them. */
  get textures(): { clouds: GPUTexture; wind: GPUTexture } | null {
    this.making ??= this.make();
    return this.made;
  }
  private async make() {
    const { device: d, cells, uniform, find, U, H, V, ps, cell, map, spread, speed, ratio } = this.p;
    const pipe = (name: string, constants?: Record<string, number>) => computePipeline(d, assemble(`sphere/air/${name}.wgsl`), `globe ${name}`, constants);
    const pipes = await Promise.all([pipe('sky', { SPEED: speed, RATIO: ratio }), pipe('sky_map'), pipe('sky_wind')]);
    if (this.gone) return;
    const usage = GPUTextureUsage.STORAGE_BINDING | GPUTextureUsage.TEXTURE_BINDING;
    const tex = (label: string) => d.createTexture({ label, size: [map[0], map[1], 1], dimension: '3d', format: 'rgba16float', usage: usage | GPUTextureUsage.COPY_SRC });
    const buf = (label: string, size: number) => d.createBuffer({ label, size, usage: GPUBufferUsage.STORAGE });
    const [clouds, winds] = [tex('clouds'), tex('winds under the clouds')];
    const wind = d.createTexture({ label: 'wind that carries the clouds', size: [...SKY_WIND], format: 'rgba16float', usage: usage | GPUTextureUsage.COPY_SRC });
    const [near, sky] = [buf('clouds: cells', 16 * map[0] * map[1]), buf('clouds: columns', 32 * cells)];
    this.made = {
      clouds, winds, wind, near, sky, pipes,
      spread: bindGroupUsed(d, spread, { 0: uniform, 1: find, 2: clouds.createView(), 3: near }),
      column: [0, 1].map((q) => bindGroupUsed(d, pipes[0], { 0: uniform, 1: U[q], 2: H[q], 3: V[q], 4: ps, 5: cell, 6: sky })),
      map: bindGroupUsed(d, pipes[1], { 0: uniform, 1: sky, 2: near, 3: clouds.createView(), 4: winds.createView() }),
      carry: bindGroupUsed(d, pipes[2], { 0: find, 1: winds.createView(), 2: wind.createView() }),
    };
  }

  /** Fill the textures from the state of parity `cur`. */
  encode(pass: GPUComputePassEncoder, cur: number) {
    const m = this.made;
    if (!m) return;
    const [w, h] = this.p.map;
    const go = (pipe: Pipe, group: GPUBindGroup, x: number, y: number) => {
      pass.setPipeline(pipe);
      pass.setBindGroup(0, group);
      pass.dispatchWorkgroups(x, y);
    };
    if (!this.spreadDone) go(this.p.spread, m.spread, w / 8, h / 8);
    this.spreadDone = true;
    const many = Math.ceil(this.p.cells / 128);
    go(m.pipes[0], m.column[cur], Math.min(many, 65535), Math.ceil(many / 65535));
    go(m.pipes[1], m.map, w / 8, h / 8);
    go(m.pipes[2], m.carry, SKY_WIND[0] / 8, Math.ceil(SKY_WIND[1] / 8));
  }

  destroy() {
    this.gone = true;
    for (const x of this.made ? [this.made.clouds, this.made.winds, this.made.wind, this.made.near, this.made.sky] : []) x.destroy();
    this.made = null;
  }
}
