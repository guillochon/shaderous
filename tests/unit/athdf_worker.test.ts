import { existsSync, mkdtempSync, readFileSync, readdirSync, rmSync } from 'node:fs';
import os from 'node:os';
import path from 'node:path';
import { afterAll, describe, expect, it } from 'vitest';
import h5wasm from 'h5wasm/node';

import { readAthdfFile, writeAthdfFile, type H5 } from '../../src/io/athdf';
import type { Snapshot } from '../../src/io/snapshot';
// The headless runner's: checkpoints written by a worker thread while the run carries on.
// @ts-expect-error a JavaScript module of the runner's, without types
import { writeAthdfInWorker } from '../../tools/headless/athdf_writer.mjs';
// @ts-expect-error a JavaScript module of the runner's, without types
import { athdfWritten, startAthdf } from '../../tools/headless/session.mjs';

const h5 = h5wasm as unknown as H5;
const dir = mkdtempSync(path.join(os.tmpdir(), 'athdf-worker-'));
afterAll(() => rmSync(dir, { recursive: true, force: true }));

const BS = 8;
/** A 3D mesh of 8-cell blocks, one root block refined in part, with species, a face field, particles and settings. */
function sample(seed = 1): Snapshot {
  const blocks = [[0, 1, 0, 0], ...[0, 1].flatMap((i) => [0, 1].flatMap((j) => [0, 1].map((k) => [1, i, j, k])))];
  const n = blocks.length;
  const cells = BS ** 3;
  const data: Record<string, Float32Array> = {};
  ['rho', 'press', 'vel1', 'vel2', 'vel3', 'r0', 'he4', 'c12'].forEach((v, iv) => {
    const a = new Float32Array(n * cells);
    for (let c = 0; c < a.length; c++) a[c] = 1 + Math.sin(0.01 * c * (iv + 1) + seed);
    data[v] = a;
  });
  const faces = new Float32Array(n * (BS + 1) ** 3 * 3).map((_, i) => Math.cos(i * 1e-3));
  const np = 5;
  return {
    ndim: 3, rootSize: [2 * BS, BS, BS], blockSize: [BS, BS, BS], lo: [0, 0, 0], hi: [2, 1, 1], time: 0.25 * seed, steps: 40 * seed,
    levels: Int32Array.from(blocks.map((b) => b[0])),
    locations: Int32Array.from(blocks.flatMap((b) => b.slice(1))),
    data, faces,
    particles: {
      pos: new Float32Array(3 * np).map((_, i) => 0.1 * i),
      vel: new Float32Array(3 * np).map((_, i) => -0.2 * i),
      mass: new Float32Array(np).fill(0.01),
      flags: new Uint32Array(np).fill(1),
    },
    meta: { setup: 'problem=sedov&dim=3' } as unknown as Snapshot['meta'],
  };
}

describe('checkpoints written by a worker thread', () => {
  it('writes the same bytes as the writer on this thread, and moves the arrays rather than copying them', async () => {
    const here = path.join(dir, 'here.athdf');
    const there = path.join(dir, 'there.athdf');
    await writeAthdfFile(here, sample(), h5, 1);
    const s = sample();
    const rho = s.data.rho!;
    const bytes = await writeAthdfInWorker(there, s, 1);
    expect(rho.byteLength).toBe(0); // given to the worker
    const a = readFileSync(here);
    const b = readFileSync(there);
    expect(bytes).toBe(b.length);
    // The same file but for HDF5's object times (to the second) and the header checksums over
    // them: two writes on one thread a second apart differ so too.
    expect(b.length).toBe(a.length);
    let differ = 0;
    for (let i = 0; i < a.length; i++) if (a[i] !== b[i]) differ++;
    expect(differ).toBeLessThan(200);
    // And it reads back as it was written: species, face field and particles included.
    const r = await readAthdfFile(there, h5);
    const want = sample();
    for (const k of Object.keys(want.data)) expect(Array.from(r.data[k]!)).toEqual(Array.from(want.data[k]!));
    expect(Array.from(r.faces!)).toEqual(Array.from(want.faces!));
    expect(Array.from(r.particles!.mass)).toEqual(Array.from(want.particles!.mass));
    expect(r.time).toBeCloseTo(want.time, 6);
    expect(readdirSync(dir).filter((f) => f.endsWith('.part'))).toEqual([]);
  });

  it('reports a write that fails, and leaves no part of the file', async () => {
    const file = path.join(dir, 'no-such-folder', 'x.athdf');
    await expect(writeAthdfInWorker(file, sample(), 1)).rejects.toThrow(/x\.athdf/);
    expect(existsSync(`${file}.part`)).toBe(false);
    expect(existsSync(file)).toBe(false);
  });

  it('holds one checkpoint at a time: the next is taken out of the page only once the last is written', async () => {
    const events: string[] = [];
    const snaps = new Map<string, Snapshot>();
    let taken = 0;
    // A page as startAthdf sees it, with the snapshot's arrays handed over in pieces.
    const call = Object.assign(
      async (name: string, ...args: unknown[]) => {
        if (name === 'snapshotOut') {
          const s = sample(++taken);
          const { levels, locations, data, faces, ...header } = s;
          const arrays: [string, Int32Array | Float32Array][] = [['levels', levels], ['locations', locations], ...Object.entries(data).map(([k, a]) => [`data.${k}`, a!] as [string, Float32Array]), ['faces', faces!]];
          snaps.set(String(taken), s);
          (call as unknown as { arrays: Map<string, Int32Array | Float32Array> }).arrays = new Map(arrays);
          events.push(`out ${taken}`);
          return { name: `s-${taken}.athdf`, header, arrays: arrays.map(([key, a]) => ({ key, type: a instanceof Int32Array ? 'int32' : 'float32', length: a.length })) };
        }
        if (name === 'snapshotChunk') {
          const [key, offset, size] = args as [string, number, number];
          const a = (call as unknown as { arrays: Map<string, Int32Array | Float32Array> }).arrays.get(key)!;
          const b = Buffer.from(a.buffer, a.byteOffset, a.byteLength);
          const end = Math.min(b.length, offset + size);
          return { base64: b.subarray(offset, end).toString('base64'), end };
        }
        if (name === 'snapshotDone') return null;
        throw new Error(`no call ${name}`);
      },
      { loadModule: () => { throw new Error('not used'); } },
    );
    const first = await startAthdf(call, path.join(dir, 'first.athdf'));
    first.written.then(() => events.push('written 1'));
    const second = await startAthdf(call, (name: string) => path.join(dir, `second-${name}`));
    second.written.then(() => events.push('written 2'));
    await athdfWritten();
    await second.written;
    expect(events).toEqual(['out 1', 'written 1', 'out 2', 'written 2']);
    expect(second.file).toBe(path.join(dir, 'second-s-2.athdf'));
    const r = await readAthdfFile(second.file, h5);
    expect(r.steps).toBe(80);
    expect(Array.from(r.data.he4!)).toEqual(Array.from(sample(2).data.he4!));
  });
});
