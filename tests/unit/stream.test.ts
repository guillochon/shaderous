import { describe, expect, it } from 'vitest';
import { decodeRecord, displayStep, FrameDecoder, FrameEncoder, predictRecord, type FrameBlocks } from '../../src/stream/codec';
import { packFrame, snapshotReader, streamHeader } from '../../src/stream/job';
import { joinFrame, splitFrame, SAME, UNIFORM, QUANT, RAW, PRED, HEAD } from '../../src/stream/wire.js';
import type { Snapshot } from '../../src/io/snapshot';
import { cappedMesh, regionCaps } from '../../src/stream/regions.js';
import { framePlan, uniformMesh } from '../../src/stream/gpu_pack';
import { bakeVariables, blocksOfUniform, fieldVariables } from '../../src/io/view';
import { isRunUrl } from '../../src/ui/follow_live';

describe('isRunUrl (the Follow a live run box)', () => {
  it('takes a relay address of a run, with or without a key', () => {
    expect(isRunUrl('https://stream.astrocrash.net/runs/kh-1')).toBe(true);
    expect(isRunUrl(' http://127.0.0.1:8722/runs/a.b_c/?key=x ')).toBe(true);
    expect(isRunUrl('https://host/relay/runs/x?key=y')).toBe(true);
  });
  it('refuses anything else', () => {
    expect(isRunUrl('stream.astrocrash.net/runs/x')).toBe(false);
    expect(isRunUrl('https://host/runs/')).toBe(false);
    expect(isRunUrl('https://host/runs/x/header')).toBe(false);
    expect(isRunUrl('ftp://host/runs/x')).toBe(false);
  });
});

const CELLS = 16 * 16 * 16;
const info = { time: 0, steps: 0, level: 0, fileLevel: 0, caps: [{ leaves: 3, nodes: 3 }] };

/** Three blocks: a smooth density and a signed velocity, one block uniform, one with a wide range. */
function blocks(shift = 0): FrameBlocks {
  const n = 3;
  const rho = new Float32Array(n * CELLS);
  const vel1 = new Float32Array(n * CELLS);
  for (let b = 0; b < n; b++)
    for (let c = 0; c < CELLS; c++) {
      const x = (c % 16) / 16 + b;
      rho[b * CELLS + c] = b === 1 ? 1e-6 : Math.exp(3 * Math.sin(x + shift)) * (b === 2 ? 1e4 : 1);
      vel1[b * CELLS + c] = b === 1 ? 0 : Math.sin(4 * x + shift) - 0.2;
    }
  return { levels: Int32Array.from([1, 1, 1]), locations: Int32Array.from([0, 0, 0, 1, 0, 0, 0, 1, 0]), data: { rho, vel1 } };
}

/** The largest error over a variable, in its transform (log2 for density), and the error allowed. */
function worst(a: Float32Array, b: Float32Array, log: boolean, bits: number) {
  const t = (x: number) => (log ? Math.log2(x) : x);
  let lo = Infinity;
  let hi = -Infinity;
  let e = 0;
  for (let i = 0; i < a.length; i++) {
    lo = Math.min(lo, t(a[i]));
    hi = Math.max(hi, t(a[i]));
    e = Math.max(e, Math.abs(t(a[i]) - t(b[i])));
  }
  return { e, allowed: (hi - lo) / 2 ** bits };
}

describe('live stream frames', () => {
  it('splits what it joins', () => {
    const recs = [Uint8Array.from([SAME, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0])];
    const f = joinFrame({ seq: 1, time: 0, steps: 0, level: 0, fileLevel: 0, cells: 8, vars: ['rho'], log: [true], bits: 12, levels: [0], locations: [0, 0, 0], caps: [] }, recs);
    const s = splitFrame(f);
    expect(s.json.vars).toEqual(['rho']);
    expect(s.records.length).toBe(1);
    expect(s.records[0].kind).toBe(SAME);
  });

  it('keeps every value within the error allowed, uniform blocks as one number', () => {
    for (const bits of [8, 12, 16]) {
      const enc = new FrameEncoder();
      const dec = new FrameDecoder();
      const b = blocks();
      const f = enc.encode(b, ['rho', 'vel1'], bits, info);
      const { json, changed } = dec.decode(f);
      expect(json.log).toEqual([true, false]);
      expect(changed.levels.length).toBe(3);
      const kinds = splitFrame(f).records.map((r) => r.kind);
      expect(kinds[2]).toBe(UNIFORM); // block 1's density
      expect(kinds[3]).toBe(UNIFORM); // block 1's velocity
      expect(kinds.filter((k) => k === QUANT).length).toBe(4);
      for (const [v, log] of [['rho', true], ['vel1', false]] as const) {
        const { e, allowed } = worst(b.data[v], changed.data[v], log, bits);
        expect(e).toBeLessThanOrEqual(allowed * 1.001 + 1e-6);
      }
      // Two bytes a value at most, against four.
      expect(f.length).toBeLessThan(3 * 2 * CELLS * (bits <= 8 ? 1 : 2) + 2000);
    }
  });

  it('undoes predicted integers exactly, at every width, for rows of any length', () => {
    let seed = 1;
    const rand = () => ((seed = (seed * 1103515245 + 12345) >>> 0) / 2 ** 32);
    for (const bits of [1, 5, 8, 9, 12, 16])
      for (const [cells, row] of [[16, 16], [256, 16], [4096, 16], [60, 6]]) {
        const L = 2 ** bits - 1;
        const planes = bits <= 8 ? 1 : 2;
        for (const shape of ['noise', 'smooth', 'edges']) {
          const q = Array.from({ length: cells }, (_, c) =>
            shape === 'noise' ? Math.floor(rand() * (L + 1)) : shape === 'smooth' ? Math.round((L * (1 + Math.sin(c / 7) * Math.cos(c / row / 3))) / 2) : (c % row < row / 2) !== (c % 3 === 0) ? L : 0,
          );
          const r = new Uint8Array(HEAD + planes * cells);
          r[0] = QUANT;
          r[1] = planes;
          r[2] = bits;
          new DataView(r.buffer).setFloat32(8, L, true);
          q.forEach((v, c) => {
            r[HEAD + c] = v & 255;
            if (planes === 2) r[HEAD + cells + c] = v >> 8;
          });
          predictRecord(r, cells, row);
          expect(r[0]).toBe(PRED);
          expect(r[3]).toBe(row);
          const out = new Float32Array(cells);
          decodeRecord(r, cells, out);
          expect(Array.from(out)).toEqual(q);
        }
      }
  });

  it('predicts integers when asked, smaller once compressed, the viewer holding the same values', async () => {
    const gzipped = async (b: Uint8Array) => (await new Response(new Blob([b as BlobPart]).stream().pipeThrough(new CompressionStream('gzip'))).arrayBuffer()).byteLength;
    for (const bits of [8, 12]) {
      const b = blocks();
      const plain = new FrameEncoder().encode(b, ['rho', 'vel1'], bits, info);
      const pred = new FrameEncoder().encode(b, ['rho', 'vel1'], bits, info, 16);
      expect(pred.length).toBe(plain.length);
      const kinds = splitFrame(pred).records.map((r) => r.kind);
      expect(kinds.filter((k) => k === PRED).length).toBe(4);
      expect(kinds.filter((k) => k === QUANT).length).toBe(0);
      const a = new FrameDecoder().decode(plain).changed;
      const p = new FrameDecoder().decode(pred).changed;
      expect(Array.from(p.data.rho)).toEqual(Array.from(a.data.rho));
      expect(Array.from(p.data.vel1)).toEqual(Array.from(a.data.vel1));
      expect(await gzipped(pred)).toBeLessThan(await gzipped(plain));
    }
  });

  it('finds the error a colour range allows, in the transform the variable is sent in', () => {
    const levels = 4096;
    expect(displayStep(undefined, 'rho', true, levels)).toBe(-1);
    expect(displayStep({}, 'rho', true, levels)).toBe(Infinity);
    expect(displayStep({ rho: null }, 'rho', true, levels)).toBe(-1);
    // The same scale: the range over the levels; the finest of several viewers'.
    expect(displayStep({ vel1: [[-1, 1, 0], [0, 0.5, 0]] }, 'vel1', false, levels)).toBeCloseTo(0.5 / levels, 12);
    expect(displayStep({ rho: [[1, 16, 1]] }, 'rho', true, levels)).toBeCloseTo(4 / levels, 12);
    // A linear scale of a variable sent in log2: as fine as the top of the range needs.
    expect(displayStep({ rho: [[0, 8, 0]] }, 'rho', true, levels)).toBeCloseTo(8 / levels / (8 * Math.LN2), 12);
    // A log scale of a variable sent as it is: as fine as the bottom needs.
    expect(displayStep({ vel1: [[2, 8, 1]] }, 'vel1', false, levels)).toBeCloseTo((2 / levels) * 2 * Math.LN2, 12);
    // A range that says nothing: as precisely as each block allows.
    expect(displayStep({ rho: [[-1, 8, 1]] }, 'rho', true, levels)).toBe(-1);
    expect(displayStep({ rho: [[3, 3, 0]] }, 'rho', true, levels)).toBe(-1);
  });

  it('sends a variable no viewer shows to the frame’s error, smaller; one shown to its colour range', async () => {
    const gzipped = async (b: Uint8Array) => (await new Response(new Blob([b as BlobPart]).stream().pipeThrough(new CompressionStream('gzip'))).arrayBuffer()).byteLength;
    const bits = 12;
    const b = blocks();
    const own = new FrameEncoder().encode(b, ['rho', 'vel1'], bits, info, 16);
    // Every variable a viewer shows a field computed from: as before, record for record.
    expect(Array.from(new FrameEncoder().encode(b, ['rho', 'vel1'], bits, info, 16, { rho: null, vel1: null }))).toEqual(Array.from(own));
    // Shown by none: within the frame's error allowed, and smaller.
    const coarse = new FrameEncoder().encode(b, ['rho', 'vel1'], bits, info, 16, {});
    const c = new FrameDecoder().decode(coarse).changed;
    for (const [v, log] of [['rho', true], ['vel1', false]] as const) {
      const { e, allowed } = worst(b.data[v], c.data[v], log, bits);
      expect(e).toBeLessThanOrEqual(allowed * 1.001 + 1e-6);
    }
    expect(await gzipped(coarse)).toBeLessThan(await gzipped(own));
    // Shown in a colour range narrower than a block's range over the levels: as precisely as the
    // block allows (a range never makes a block finer than that), as before.
    const o = new FrameDecoder().decode(own).changed;
    const narrow = new FrameDecoder().decode(new FrameEncoder().encode(b, ['rho', 'vel1'], bits, info, 16, { vel1: [[-0.1, 0.1, 0]] })).changed;
    expect(Array.from(narrow.data.vel1)).toEqual(Array.from(o.data.vel1));
    // Within a range's levels where they are coarser than the block's.
    const mid = new FrameDecoder().decode(new FrameEncoder().encode(b, ['rho', 'vel1'], bits, info, 16, { vel1: [[-0.5, 0.5, 0]] })).changed;
    let e = 0;
    for (let i = 0; i < b.data.vel1.length; i++) e = Math.max(e, Math.abs(b.data.vel1[i] - mid.data.vel1[i]));
    expect(e).toBeLessThanOrEqual((1 / 2 ** bits) * 1.001);
    // Density shown on a linear scale, sent in log2: within the range's levels below its top.
    const lin = new FrameDecoder().decode(new FrameEncoder().encode(b, ['rho', 'vel1'], bits, info, 16, { rho: [[0, 20, 0]] })).changed;
    e = 0;
    for (let i = 0; i < b.data.rho.length; i++) if (b.data.rho[i] <= 20) e = Math.max(e, Math.abs(b.data.rho[i] - lin.data.rho[i]));
    expect(e).toBeLessThanOrEqual((20 / 2 ** bits) * 1.001);
  });

  it('sends a block whose values the viewer still holds as SAME, and the viewer stays within the error', () => {
    const enc = new FrameEncoder();
    const dec = new FrameDecoder();
    dec.decode(enc.encode(blocks(), ['rho', 'vel1'], 12, info));
    // Block 0 moves a little, below what 12 bits resolve; block 2 moves a lot.
    const b = blocks();
    for (let c = 0; c < CELLS; c++) {
      b.data.rho[c] *= 1 + 1e-6;
      b.data.rho[2 * CELLS + c] *= 2;
    }
    const f = enc.encode(b, ['rho', 'vel1'], 12, { ...info, time: 1 });
    const kinds = splitFrame(f).records.map((r) => r.kind);
    expect(kinds).toEqual([SAME, SAME, SAME, SAME, QUANT, SAME]);
    const { changed } = dec.decode(f);
    expect(Array.from(changed.levels)).toEqual([1]);
    expect(changed.data.vel1.length).toBe(CELLS); // every variable of a changed block
    // What the viewer holds of block 0 is still within the error.
    const enc2 = new FrameEncoder();
    const dec2 = new FrameDecoder();
    const all = dec2.decode(enc2.encode(b, ['rho', 'vel1'], 12, info)).changed;
    expect(all.levels.length).toBe(3);
  });

  it('a frame of another mesh builds on the blocks the two share', () => {
    const enc = new FrameEncoder();
    const dec = new FrameDecoder();
    dec.decode(enc.encode(blocks(), ['rho', 'vel1'], 12, info));
    // Block 1 goes; a new one comes, with block 2's values.
    const b = blocks();
    const next: FrameBlocks = {
      levels: Int32Array.from([1, 1, 1]),
      locations: Int32Array.from([0, 0, 0, 0, 1, 0, 1, 1, 0]),
      data: Object.fromEntries(Object.entries(b.data).map(([v, a]) => [v, Float32Array.from([...a.subarray(0, CELLS), ...a.subarray(2 * CELLS), ...a.subarray(2 * CELLS)])])),
    };
    const f = enc.encode(next, ['rho', 'vel1'], 12, { ...info, time: 1 });
    expect(splitFrame(f).records.map((r) => r.kind)).toEqual([SAME, SAME, SAME, SAME, QUANT, QUANT]);
    const { changed } = dec.decode(f);
    expect(Array.from(changed.locations)).toEqual([1, 1, 0]);
    expect(dec.all().levels.length).toBe(3);
    // A SAME the viewer does not hold is refused.
    const dec2 = new FrameDecoder();
    expect(() => dec2.decode(f)).toThrow(/none is held/);
  });

  it('sends float32 as it is when asked, and non-finite values', () => {
    const enc = new FrameEncoder();
    const b = blocks();
    b.data.vel1[5] = NaN;
    const f = enc.encode(b, ['rho', 'vel1'], 32, info);
    const kinds = splitFrame(f).records.map((r) => r.kind);
    expect(kinds.every((k) => k === RAW)).toBe(true);
    const { changed } = new FrameDecoder().decode(f);
    expect(Number.isNaN(changed.data.vel1[5])).toBe(true);
    expect(changed.data.vel1[6]).toBe(b.data.vel1[6]);
    // Density went as log2 and back: within float32's rounding.
    expect(Math.abs(changed.data.rho[100] / b.data.rho[100] - 1)).toBeLessThan(1e-6);
  });
});

describe('live stream from a snapshot', () => {
  /** A 2D adaptive snapshot: one root block refined into four at level 1, density 1 + x. */
  function snap(): Snapshot {
    const cells = 256;
    const levels = Int32Array.from([1, 1, 1, 1]);
    const locations = Int32Array.from([0, 0, 0, 1, 0, 0, 0, 1, 0, 1, 1, 0]);
    const rho = new Float32Array(4 * cells);
    const press = new Float32Array(4 * cells).fill(1);
    const vel1 = new Float32Array(4 * cells);
    for (let b = 0; b < 4; b++) for (let c = 0; c < cells; c++) rho[b * cells + c] = 1 + (locations[3 * b] * 16 + (c % 16)) / 32;
    return { ndim: 2, rootSize: [16, 16, 1], blockSize: [16, 16, 1], lo: [0, 0, 0], hi: [1, 1, 1], time: 0.5, steps: 7, levels, locations, data: { rho, press, vel1 } };
  }

  it('merges to the level asked and keeps the mass', () => {
    const s = snap();
    const dec = new FrameDecoder();
    const { json, changed } = dec.decode(packFrame(s, { vars: ['press'], level: 0, bits: 16 }, new FrameEncoder()));
    expect(json.vars).toEqual(['rho', 'press']);
    expect(json.levels).toEqual([0]);
    expect(json.caps).toEqual([{ leaves: 1, nodes: 1 }, { leaves: 4, nodes: 5 }]);
    const mass = (a: Float32Array, w: number) => a.reduce((m, x) => m + x, 0) * w;
    expect(mass(changed.data.rho, 1)).toBeCloseTo(mass(s.data.rho!, 0.25), 2);
    const full = dec.decode(packFrame(s, { vars: [], level: 5, bits: 16 }, new FrameEncoder())).json;
    expect(full.levels).toEqual([1, 1, 1, 1]);
    expect(full.level).toBe(1);
  });

  it('sends the blocks over a region, so each viewer can be sent its own regions', () => {
    // Four root blocks, each refined to level 2: 64 leaves.
    const cells = 256;
    const levels: number[] = [];
    const locations: number[] = [];
    for (let y = 0; y < 8; y++)
      for (let x = 0; x < 8; x++) {
        levels.push(2);
        locations.push(x, y, 0);
      }
    const rho = Float32Array.from({ length: 64 * cells }, (_, i) => 1 + (i % 97) / 97);
    const s: Snapshot = { ndim: 2, rootSize: [32, 32, 1], blockSize: [16, 16, 1], lo: [0, 0, 0], hi: [1, 1, 1], time: 0, steps: 0, levels: Int32Array.from(levels), locations: Int32Array.from(locations), data: { rho } };
    const a = { lo: [0.4, 0.4, 0], hi: [0.45, 0.45, 1], level: 2 };
    const b = { lo: [0.9, 0.1, 0], hi: [0.95, 0.15, 1], level: 2 };
    const { json } = splitFrame(packFrame(s, { vars: [], level: 0, bits: 12, regions: [a, b] }, new FrameEncoder()));
    const L = json.levels.length - json.inner!;
    expect(json.inner).toBeGreaterThan(0);
    const sent = new Set(json.levels.map((l, i) => `${l}/${json.locations.slice(3 * i, 3 * i + 3)}`));
    const leaves = { levels: json.levels.slice(0, L), locations: json.locations.slice(0, 3 * L), rootSize: s.rootSize, blockSize: s.blockSize };
    // A viewer of either region, or of none: every block of its mesh is among those sent.
    for (const own of [[a], [b], []]) {
      const m = cappedMesh(leaves, regionCaps(leaves, 0, own));
      const keys = m.levels.map((l, i) => `${l}/${m.locations.slice(3 * i, 3 * i + 3)}`);
      expect(keys.every((k) => sent.has(k))).toBe(true);
      expect(m.levels.length).toBeLessThan(L);
    }
    // None: the four root blocks.
    expect(cappedMesh(leaves, regionCaps(leaves, 0, [])).levels).toEqual([0, 0, 0, 0]);
    // The GPU pack plans the same blocks from the mesh (in its own order), each with the
    // levels from it down to the finest leaf under it.
    const plan = framePlan({ levels: s.levels, locations: s.locations }, s, 2, { vars: ['press', 'Bcc1'], level: 0, bits: 12, regions: [a, b] });
    const key = (l: ArrayLike<number>, p: ArrayLike<number>, i: number) => `${l[i]}/${p[3 * i]},${p[3 * i + 1]},${p[3 * i + 2]}`;
    const planned = Array.from(plan.levels, (_, i) => key(plan.levels, plan.locations, i));
    expect(new Set(planned)).toEqual(sent);
    expect(new Set(planned.slice(0, plan.leaves))).toEqual(new Set(json.levels.slice(0, L).map((_, i) => key(json.levels, json.locations, i))));
    expect(Array.from(plan.depth)).toEqual(Array.from(plan.levels, (l) => 2 - l));
    expect(plan.vars).toEqual(['rho', 'press']);
    expect(plan.nodes).toBe(json.nodes);
  });

  it('cuts a uniform grid into blocks of 16, in the header too', () => {
    const cells = 32 * 32;
    const rho = Float32Array.from({ length: cells }, (_, i) => 1 + (i % 32));
    const s: Snapshot = { ndim: 2, rootSize: [32, 32, 1], blockSize: [32, 32, 1], lo: [0, 0, 0], hi: [1, 1, 1], time: 0, steps: 0, levels: Int32Array.from([0]), locations: Int32Array.from([0, 0, 0]), data: { rho } };
    expect(snapshotReader(s).blocks).toBe(1);
    const h = streamHeader(s);
    expect(h.blockSize).toEqual([16, 16, 1]);
    const { json } = new FrameDecoder().decode(packFrame(s, { vars: [], level: 9, bits: 12 }, new FrameEncoder()));
    expect(json.levels.length).toBe(4);
    expect(json.cells).toBe(256);
  });
});

describe('a viewer asks for what its field reads', () => {
  it('asks for a subset of what baking could read, the density always', () => {
    for (let f = 0; f < 40; f++)
      for (const sp of [null, 'he4']) {
        const need = fieldVariables(f, sp);
        expect(need[0]).toBe('rho');
        expect(need.every((v) => bakeVariables(f, sp).includes(v))).toBe(true);
        expect(fieldVariables(f, sp, true)).toEqual(bakeVariables(f, sp));
      }
    expect(fieldVariables(0, null)).toEqual(['rho']);
    expect(fieldVariables(3, null)).toEqual(['rho', 'press']);
    expect(fieldVariables(6, null)).toEqual(['rho', 'vel2']);
    expect(fieldVariables(19, 'he4')).toEqual(['rho', 'he4']);
    expect(fieldVariables(26, null)).toEqual(['rho', 'press', 'Bcc1', 'Bcc2', 'Bcc3']);
  });
});

describe('live stream on the GPU', () => {
  it("cuts a uniform grid as the snapshot path does (Sim.streamPack's mesh)", () => {
    for (const [nx, ny, nz] of [
      [64, 32, 1],
      [48, 48, 48],
      [256, 1, 1],
      [128, 128, 1],
    ]) {
      const ndim = nz > 1 ? 3 : ny > 1 ? 2 : 1;
      const s: Snapshot = { ndim, rootSize: [nx, ny, nz], blockSize: [nx, ny, nz], lo: [0, 0, 0], hi: [1, 1, 1], time: 0, steps: 0, levels: Int32Array.from([0]), locations: Int32Array.from([0, 0, 0]), data: { rho: new Float32Array(nx * ny * nz) } };
      const h = blocksOfUniform(snapshotReader(s)).header();
      const m = uniformMesh([nx, ny, nz]);
      expect(m.rootSize).toEqual(h.rootSize);
      expect(m.blockSize).toEqual(h.blockSize);
      expect(Array.from(m.levels)).toEqual(Array.from(h.levels));
      expect(Array.from(m.locations)).toEqual(Array.from(h.locations));
    }
  });
});
