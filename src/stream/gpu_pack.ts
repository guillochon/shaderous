// The live stream's frame packed on the GPU from the running state (plans/live-stream.md,
// section 2.1): AmrSim.streamPack merges the blocks to send on the GPU (amr/field.wgsl `pack`)
// at a cycle's end and reads them back while the run goes on; this plans those blocks from the
// mesh the GPU holds then, as stream/job.ts plans them from a snapshot, and encodes the frame.
import type { StreamPackPlan, StreamPacked } from '../amr/amr_sim';
import { countAtCap } from '../io/view';
import type { FrameEncoder } from './codec';
import type { StreamRequest } from './job';
import { regionCaps } from './regions.js';

/** The variables the GPU pack makes, by field.wgsl `pack`'s codes. */
export const GPU_VARS: Record<string, number> = { rho: 0, press: 1, vel1: 2, vel2: 3, vel3: 4, r0: 5 };

export interface FramePlan extends StreamPackPlan {
  vars: string[];
  level: number;
  fileLevel: number;
  /** the first `leaves` blocks are the frame's leaves; the rest the blocks over its regions (FrameJson.inner) */
  leaves: number;
  nodes: number;
  caps: { leaves: number; nodes: number }[];
  regions: StreamRequest['regions'];
}

/**
 * The blocks a frame sends for `req` from a mesh's leaves: each leaf merged to the base level,
 * or finer in the regions (graded, stream/regions.js), then the blocks over the regions' finer
 * leaves down to the base level, as packFrame sends them. `fileLevel`: the run's finest level.
 */
export function framePlan(mesh: { levels: Int32Array; locations: Int32Array }, grid: { rootSize: number[]; blockSize: number[] }, fileLevel: number, req: StreamRequest): FramePlan {
  const m = { ...mesh, ...grid };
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
  const vars = ['rho', ...req.vars.filter((v) => v !== 'rho' && v in GPU_VARS)];
  return {
    levels: Int32Array.from(levels),
    locations: Int32Array.from(locations),
    depth: Int32Array.from(depth),
    codes: vars.map((v) => GPU_VARS[v]),
    vars,
    level,
    fileLevel,
    leaves,
    nodes: countAtCap({ ...grid, levels: Int32Array.from(levels.slice(0, leaves)), locations: Int32Array.from(locations.slice(0, 3 * leaves)) }, fileLevel).nodes,
    caps: Array.from({ length: fileLevel + 1 }, (_, l) => countAtCap(m, l)),
    regions,
  };
}

/** A frame of a pack read back, encoded by `enc` (which remembers what it sent before). */
export function encodePacked(p: StreamPacked, bits: number, enc: FrameEncoder): Uint8Array {
  const plan = p.plan as FramePlan;
  const n = plan.levels.length;
  const nv = plan.vars.length;
  const cells = n ? p.data.length / (n * nv) : 0;
  const data: Record<string, Float32Array> = {};
  plan.vars.forEach((v, k) => {
    const a = new Float32Array(n * cells);
    for (let t = 0; t < n; t++) a.set(p.data.subarray((t * nv + k) * cells, (t * nv + k + 1) * cells), t * cells);
    data[v] = a;
  });
  return enc.encode({ levels: plan.levels, locations: plan.locations, data }, plan.vars, bits, {
    time: p.time,
    steps: p.steps,
    level: plan.level,
    fileLevel: plan.fileLevel,
    caps: plan.caps,
    nodes: plan.nodes,
    regions: plan.regions,
    inner: n - plan.leaves,
  });
}
