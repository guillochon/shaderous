// The live stream's frame made on the GPU from the running state (plans/live-stream.md,
// section 2.1): the run (AmrSim, or Sim on a uniform grid) merges the blocks to send on the GPU
// (stream/pack.wgsl) and encodes their records there (stream/gpu_encode.ts GpuQuantizer), at a
// cycle's end or at once between runs, and reads them back while the run goes on. This plans
// those blocks from the mesh the GPU holds then, as stream/job.ts plans them from a snapshot,
// and assembles the frame.
import { countAtCap } from '../io/view';
import { GpuQuantizer, streamVars, type QuantResult, type StreamPackPlan, type StreamPacked, type StreamPackPlanner } from './gpu_encode';
import type { StreamRequest } from './job';
import { regionCaps } from './regions.js';
import { joinFrame, type FrameJson } from './wire.js';

export interface FramePlan extends Omit<StreamPackPlan, 'finish'> {
  vars: string[];
  level: number;
  fileLevel: number;
  /** the first `leaves` blocks are the frame's leaves; the rest the blocks over its regions (FrameJson.inner) */
  leaves: number;
  nodes: number;
  caps: { leaves: number; nodes: number }[];
  regions: StreamRequest['regions'];
}

/** A run whose frames are made on the GPU (AmrSim, Sim). */
export interface StreamSource {
  readonly canStreamPack: boolean;
  /** its mesh's grid as frames cut it (a uniform grid in blocks of 16), its finest level, and the variables it packs by code */
  streamGrid(): { rootSize: number[]; blockSize: number[]; fileLevel: number; vars: Record<string, number> };
  streamPack(plan: StreamPackPlanner): Promise<StreamPacked>;
}

export const isStreamSource = (s: unknown): s is StreamSource => !!s && typeof (s as StreamSource).streamPack === 'function';

/**
 * The blocks a frame sends for `req` from a mesh's leaves: each leaf merged to the base level,
 * or finer in the regions (graded, stream/regions.js), then the blocks over the regions' finer
 * leaves down to the base level, as packFrame sends them. `fileLevel`: the run's finest level;
 * `available`: the variables the run packs, by code.
 */
export function framePlan(
  mesh: { levels: Int32Array; locations: Int32Array },
  grid: { rootSize: number[]; blockSize: number[] },
  fileLevel: number,
  req: StreamRequest,
  available: Record<string, number> = streamVars(false),
): FramePlan {
  const m = { ...mesh, rootSize: grid.rootSize, blockSize: grid.blockSize };
  const level = Math.max(0, Math.min(req.level, fileLevel));
  const regions = (req.regions ?? []).filter((g) => g.level > level).map((g) => ({ ...g, level: Math.min(g.level, fileLevel) }));
  const n = mesh.levels.length;
  const caps = regions.length ? regionCaps(m, level, regions) : Int32Array.from(mesh.levels, (l) => Math.min(l, level));
  const at = new Map<string, number>();
  const levels: number[] = [];
  const locations: number[] = [];
  const depth: number[] = [];
  const add = (b: number, l: number) => {
    const s = mesh.levels[b] - l;
    const c = [mesh.locations[3 * b] >> s, mesh.locations[3 * b + 1] >> s, mesh.locations[3 * b + 2] >> s];
    const k = `${l}/${c[0]}/${c[1]}/${c[2]}`;
    const i = at.get(k);
    if (i !== undefined) depth[i] = Math.max(depth[i], s);
    else {
      at.set(k, levels.length);
      levels.push(l);
      locations.push(c[0], c[1], c[2]);
      depth.push(s);
    }
  };
  for (let b = 0; b < n; b++) add(b, caps[b]);
  const leaves = levels.length;
  if (regions.length) for (let b = 0; b < n; b++) for (let l = level; l < caps[b]; l++) add(b, l);
  const vars = ['rho', ...req.vars.filter((v) => v !== 'rho' && v in available)];
  return {
    levels: Int32Array.from(levels),
    locations: Int32Array.from(locations),
    depth: Int32Array.from(depth),
    codes: vars.map((v) => available[v]),
    vars,
    level,
    fileLevel,
    leaves,
    nodes: countAtCap({ ...m, levels: Int32Array.from(levels.slice(0, leaves)), locations: Int32Array.from(locations.slice(0, 3 * leaves)) }, fileLevel).nodes,
    caps: Array.from({ length: fileLevel + 1 }, (_, l) => countAtCap(m, l)),
    regions,
  };
}

/** The leaves of a uniform grid of `cells` cells a side as frames cut it (io/view.ts blocksOfUniform): blocks of 16 at the finest level. */
export function uniformMesh(cells: number[]) {
  const act = [0, 1, 2].filter((a) => cells[a] > 1);
  if (act.some((a) => cells[a] % 16 !== 0)) throw new Error(`a uniform grid of ${cells.join(' x ')} cells is not streamed on the GPU: each side must be a multiple of 16`);
  let m = 0;
  while (act.every((a) => (cells[a] >> (m + 1)) % 16 === 0 && cells[a] % (16 << (m + 1)) === 0)) m++;
  const nb = [0, 1, 2].map((a) => (act.includes(a) ? cells[a] / 16 : 1));
  const blocks = nb[0] * nb[1] * nb[2];
  const locations = new Int32Array(3 * blocks);
  for (let b = 0; b < blocks; b++) locations.set([b % nb[0], Math.floor(b / nb[0]) % nb[1], Math.floor(b / (nb[0] * nb[1]))], 3 * b);
  return {
    rootSize: [0, 1, 2].map((a) => (act.includes(a) ? cells[a] >> m : 1)),
    blockSize: [0, 1, 2].map((a) => (act.includes(a) ? 16 : 1)),
    fileLevel: m,
    levels: new Int32Array(blocks).fill(m),
    locations,
  };
}

/**
 * The job's encoder of frames made on the GPU: as stream/codec.ts FrameEncoder (whose
 * sequence `counter` it shares, so the stream's frames count on whichever made them), what the
 * viewers hold kept on the GPU.
 */
export class GpuFrameEncoder {
  private quant: GpuQuantizer;
  readonly device: GPUDevice;
  /** what the last frame held, by kind: for the runner's log */
  last = { same: 0, uniform: 0, quant: 0, raw: 0, bytes: 0 };
  /** the last frame's step and blocks: a frame of the same, every block the same, is not sent */
  private lastKey = '';

  constructor(
    device: GPUDevice,
    private counter: { seq: number },
  ) {
    this.device = device;
    this.quant = new GpuQuantizer(device);
  }

  reset() {
    this.quant.reset();
    this.lastKey = '';
  }

  /**
   * A frame of `src` for `req`; null when it would say nothing new: packed before the run took
   * another step (frames asked for faster than it steps), with the same blocks, all the same.
   */
  async frame(src: StreamSource, req: StreamRequest): Promise<Uint8Array | null> {
    await this.quant.ready();
    const g = src.streamGrid();
    let fp: FramePlan | undefined;
    const packed = await src.streamPack((mesh) => {
      const p = framePlan(mesh, g, g.fileLevel, req, g.vars);
      fp = p;
      return { ...p, finish: (enc, values, cells) => this.quant.encode(enc, values, cells, { levels: p.levels, locations: p.locations, vars: p.vars, bits: req.bits }) };
    });
    const p = fp!;
    const q = packed.result as QuantResult;
    const n = p.levels.length;
    const key = `${packed.steps}|${p.vars.join()}|${p.levels.join()}|${p.locations.join()}`;
    const same = q.counts.same === n && key === this.lastKey;
    this.lastKey = key;
    if (same) return null;
    const json: FrameJson = {
      time: packed.time,
      steps: packed.steps,
      level: p.level,
      fileLevel: p.fileLevel,
      caps: p.caps,
      nodes: p.nodes,
      regions: p.regions,
      inner: n - p.leaves,
      seq: ++this.counter.seq,
      cells: g.blockSize[0] * g.blockSize[1] * g.blockSize[2],
      vars: p.vars,
      log: q.log,
      bits: req.bits,
      levels: Array.from(p.levels),
      locations: Array.from(p.locations),
    };
    const out = joinFrame(json, q.records);
    this.last = { ...q.counts, bytes: out.length };
    return out;
  }
}
