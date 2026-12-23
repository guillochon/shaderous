// The job's side of the live stream (plans/live-stream.md, stage 0): a frame of the run's state,
// its blocks merged to the level the viewers can hold, the variables they asked for, packed by
// stream/codec.ts, from the run's snapshot (app.snapshot(): every leaf read back from the GPU,
// the step pipeline drained). Runs make their frames on the GPU instead, without stopping
// (stream/gpu_pack.ts); this is the check they are held to (StreamRequest.cpu) and what a run
// the GPU cannot pack (a uniform grid whose sides are not multiples of 16) falls back on.
import type { AthdfReader } from '../io/athdf';
import { blockCells, maxLevel, type Snapshot } from '../io/snapshot';
import { blocksOfUniform, countAtCap, streamForView, type ViewBatch } from '../io/view';
import { FrameEncoder, type ShowRanges } from './codec';
import { regionCaps, type Region } from './regions.js';

/** What the viewers want of the job, as the relay sums it up (tools/stream/relay.mjs). */
export interface StreamRequest {
  /** variables to send (density is always among them) */
  vars: string[];
  /** the finest level to send: blocks finer are merged into their ancestors at it */
  level: number;
  /** bits per value (1 to 16; anything else sends float32) */
  bits: number;
  /** boxes to send finer than `level`, each to its own level (stage 1: where viewers look) */
  regions?: Region[];
  /** send integers predicted from their neighbours (PRED records, smaller once compressed): every viewer can undo it */
  predict?: boolean;
  /** the colour ranges viewers show the variables in (codec.ts ShowRanges): what precision each needs */
  ranges?: ShowRanges;
  /** pack from the run's snapshot on the CPU even where the GPU could (stopping the run; a check) */
  cpu?: boolean;
}

/** A snapshot held in memory as a reader of a file in parts, so io/view.ts merges it as it would a file. */
export function snapshotReader(s: Snapshot): AthdfReader {
  const cells = blockCells(s);
  const variables = Object.keys(s.data).filter((v) => s.data[v]);
  return {
    blocks: s.levels.length,
    cells,
    variables,
    hasFaces: false,
    facesPerBlock: 0,
    header: () => ({ ...s, data: {}, faces: undefined, particles: undefined, quantum: undefined, globe: undefined }),
    read: (name, b0, b1) => s.data[name]!.subarray(b0 * cells, b1 * cells),
    readSlab: (name, block, z, y, x) => {
      const [bx, by] = s.blockSize;
      const a = s.data[name]!;
      const out = new Float32Array((z[1] - z[0]) * (y[1] - y[0]) * (x[1] - x[0]));
      let o = 0;
      for (let k = z[0]; k < z[1]; k++) for (let j = y[0]; j < y[1]; j++) for (let i = x[0]; i < x[1]; i++) out[o++] = a[block * cells + (k * by + j) * bx + i];
      return out;
    },
    readFaces: () => new Float32Array(0),
    readParticles: () => null,
    readSpacetime: () => null,
    readQuantum: () => null,
    readGlobe: () => null,
    finish: (t) => t,
    close: () => {},
  };
}

/** What a viewer needs once to set up its mesh: the snapshot's fields but its blocks and data. */
export type StreamHeader = Omit<Snapshot, 'levels' | 'locations' | 'data' | 'faces' | 'particles' | 'quantum' | 'pressureAt' | 'view'>;

export function streamHeader(s: Snapshot): StreamHeader {
  // (A uniform grid's as frames cut it: blocks of 16, its root grid that many blocks.)
  const { levels: _l, locations: _p, data: _d, faces: _f, particles: _q, quantum: _w, pressureAt: _a, view: _v, ...rest } = blocksOfUniform(snapshotReader(s)).header();
  return rest;
}

/** A frame of `s` for `req`, packed by `enc` (which remembers what it sent before). */
export function packFrame(s: Snapshot, req: StreamRequest, enc: FrameEncoder): Uint8Array {
  // A uniform grid is one block: cut into blocks of 16 as a viewer's mesh has them.
  const r = blocksOfUniform(snapshotReader(s));
  const head = r.header();
  const fileLevel = maxLevel(head);
  const level = Math.max(0, Math.min(req.level, fileLevel));
  const vars = ['rho', ...req.vars.filter((v) => v !== 'rho' && r.variables.includes(v))];
  const batches: ViewBatch[] = [];
  // Finer inside the regions viewers look at (stage 1), graded to keep the mesh balanced.
  const regions = (req.regions ?? []).filter((g) => g.level > level).map((g) => ({ ...g, level: Math.min(g.level, fileLevel) }));
  const capOf = regions.length ? regionCaps(head, level, regions) : null;
  streamForView(r, level, { vars, faces: false, emit: (b) => batches.push(b), ...(capOf ? { capOf: (b: number) => capOf[b] } : {}) });
  const leaves = batches.reduce((m, b) => m + b.levels.length, 0);
  // The blocks over the regions' finer leaves, from the base level down: the relay serves each
  // viewer its own regions (within these) by picking blocks, not merging them (`inner`).
  if (capOf) {
    const want = new Set<string>();
    let deepest = level;
    for (let b = 0; b < capOf.length; b++)
      for (let l = level; l < capOf[b]; l++) {
        const s = head.levels[b] - l;
        want.add(`${l}/${head.locations[3 * b] >> s}/${head.locations[3 * b + 1] >> s}/${head.locations[3 * b + 2] >> s}`);
        deepest = Math.max(deepest, l);
      }
    for (let l = level; l <= deepest && want.size; l++)
      streamForView(r, l, {
        vars,
        faces: false,
        capOf: (b: number) => Math.min(capOf[b], l),
        emit: (b) => {
          const keep: number[] = [];
          for (let i = 0; i < b.levels.length; i++) if (b.levels[i] === l && want.has(`${l}/${b.locations[3 * i]}/${b.locations[3 * i + 1]}/${b.locations[3 * i + 2]}`)) keep.push(i);
          if (!keep.length) return;
          const cells = r.cells;
          const data: Record<string, Float32Array> = {};
          for (const v of vars) {
            data[v] = new Float32Array(keep.length * cells);
            keep.forEach((i, j) => data[v].set(b.data[v].subarray(i * cells, (i + 1) * cells), j * cells));
          }
          batches.push({ levels: Int32Array.from(keep.map((i) => b.levels[i])), locations: Int32Array.from(keep.flatMap((i) => [...b.locations.subarray(3 * i, 3 * i + 3)])), data });
        },
      });
  }
  const n = batches.reduce((m, b) => m + b.levels.length, 0);
  const levels = new Int32Array(n);
  const locations = new Int32Array(3 * n);
  const data: Record<string, Float32Array> = {};
  for (const v of vars) data[v] = new Float32Array(n * r.cells);
  let o = 0;
  for (const b of batches) {
    levels.set(b.levels, o);
    locations.set(b.locations, 3 * o);
    for (const v of vars) data[v].set(b.data[v], o * r.cells);
    o += b.levels.length;
  }
  const caps = Array.from({ length: fileLevel + 1 }, (_, l) => countAtCap(head, l));
  // The tree the viewer builds for this mesh: its leaves and their ancestors (its atlas's slots).
  const nodes = countAtCap({ ...head, levels: levels.subarray(0, leaves), locations: locations.subarray(0, 3 * leaves) }, fileLevel).nodes;
  return enc.encode({ levels, locations, data }, vars, req.bits, { time: s.time, steps: s.steps, level, fileLevel, caps, nodes, regions, inner: n - leaves }, req.predict && head.blockSize[0] <= 255 ? head.blockSize[0] : 0, req.ranges);
}
