import { afterAll, beforeAll, describe, expect, it } from 'vitest';
import h5wasm from 'h5wasm/node';

import { readAthdfFile, writeAthdfFile, type H5 } from '../../src/io/athdf';
import { fillPressure, pressureOf, type PressureSource, type Snapshot } from '../../src/io/snapshot';
import { defaultEosParams, makeEos, physicalEosParams } from '../../src/eos/eos';
import { loadHelmholtz } from '../../src/eos/helmholtz';
import { COMPOSITIONS } from '../../src/units/composition';
import { WD_UNITS } from '../../src/problems/white_dwarf';
// @ts-expect-error JavaScript, without types: Node's files (the project is checked without Node's types)
import { base64, exists, join, list, readBytes, remove, tempDir } from './node_files.mjs';
// The headless runner's: checkpoints written by a worker thread while the run carries on.
// @ts-expect-error a JavaScript module of the runner's, without types
import { writeAthdfInWorker } from '../../tools/headless/athdf_writer.mjs';
// @ts-expect-error a JavaScript module of the runner's, without types
import { athdfWritten, startAthdf } from '../../tools/headless/session.mjs';

const h5 = h5wasm as unknown as H5;
const dir: string = tempDir('athdf-worker-');
afterAll(() => remove(dir));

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
    const here = join(dir, 'here.athdf');
    const there = join(dir, 'there.athdf');
    await writeAthdfFile(here, sample(), h5, 1);
    const s = sample();
    const rho = s.data.rho!;
    const bytes = await writeAthdfInWorker(there, s, 1);
    expect(rho.byteLength).toBe(0); // given to the worker
    const a: Uint8Array = readBytes(here);
    const b: Uint8Array = readBytes(there);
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
    expect((list(dir) as string[]).filter((f) => f.endsWith('.part'))).toEqual([]);
  });

  it('reports a write that fails, and leaves no part of the file', async () => {
    const file = join(dir, 'no-such-folder', 'x.athdf');
    await expect(writeAthdfInWorker(file, sample(), 1)).rejects.toThrow(/x\.athdf/);
    expect(exists(`${file}.part`)).toBe(false);
    expect(exists(file)).toBe(false);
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
          const b = new Uint8Array(a.buffer, a.byteOffset, a.byteLength);
          const end = Math.min(b.length, offset + size);
          return { base64: base64(b.subarray(offset, end)), end };
        }
        if (name === 'snapshotDone') return null;
        throw new Error(`no call ${name}`);
      },
      { loadModule: () => { throw new Error('not used'); } },
    );
    const first = await startAthdf(call, join(dir, 'first.athdf'));
    first.written.then(() => events.push('written 1'));
    const second = await startAthdf(call, (name: string) => join(dir, `second-${name}`));
    second.written.then(() => events.push('written 2'));
    await athdfWritten();
    await second.written;
    expect(events).toEqual(['out 1', 'written 1', 'out 2', 'written 2']);
    expect(second.file).toBe(join(dir, 'second-s-2.athdf'));
    const r = await readAthdfFile(second.file, h5);
    expect(r.steps).toBe(80);
    expect(Array.from(r.data.he4!)).toEqual(Array.from(sample(2).data.he4!));
  });

  describe('with the pressure left to the writer (capture deferPressure)', () => {
    beforeAll(async () => {
      await loadHelmholtz();
    });
    /** A carbon-oxygen white dwarf's gas with helium in places: the Helmholtz equation of state and species. */
    const source: PressureSource = {
      eos: 'helmholtz',
      eosParams: { ...defaultEosParams(), ...physicalEosParams(WD_UNITS, COMPOSITIONS.carbonOxygen) },
      problem: { species: ['he4', 'c12', 'o16'], composition: COMPOSITIONS.carbonOxygen },
    };
    /** sample() as capture() gives it with deferPressure: no pressure, each cell's internal energy instead. */
    function deferred(): { snap: Snapshot; u1: Float32Array; u2: Float32Array; X: Float32Array[] } {
      const snap = sample();
      const n = snap.data.rho!.length;
      const eos = makeEos('helmholtz', source.eosParams);
      const X = ['he4', 'c12', 'o16'].map((k, s) => Float32Array.from({ length: n }, (_, i) => [0.1 + 0.3 * Math.sin(i) ** 2, 0.5, 0.4][s]));
      snap.data = { ...snap.data, he4: X[0], c12: X[1], o16: X[2] };
      const eint = new Float32Array(n);
      const u1 = new Float32Array(4 * n);
      const u2 = new Float32Array(4 * n);
      for (let i = 0; i < n; i++) {
        const rho = snap.data.rho![i];
        eint[i] = eos.eintFromP(rho, 0.3 * rho ** 1.5 * (1 + 0.5 * Math.cos(i)));
        u1[4 * i] = rho;
        u2[4 * i + 1] = eint[i];
      }
      delete snap.data.press;
      return { snap: { ...snap, eint, pressureSource: source }, u1, u2, X };
    }

    it('works out the same pressures the page would, bit for bit', () => {
      const { snap, u1, u2, X } = deferred();
      const at = pressureOf(source, u1, u2, X);
      fillPressure(snap);
      expect(snap.eint).toBeUndefined();
      expect(snap.pressureSource).toBeUndefined();
      const p = snap.data.press!;
      expect(p.every((x) => Number.isFinite(x) && x > 0)).toBe(true);
      expect(Array.from(p)).toEqual(Array.from(p, (_, i) => Math.fround(at(i))));
    });

    it('writes the file with them from the worker thread', async () => {
      const want = deferred();
      fillPressure(want.snap);
      const file = join(dir, 'deferred.athdf');
      await writeAthdfInWorker(file, deferred().snap, 1);
      const r = await readAthdfFile(file, h5);
      expect(Array.from(r.data.press!)).toEqual(Array.from(want.snap.data.press!));
      expect(r.data.eint).toBeUndefined();
      expect(Array.from(r.data.he4!)).toEqual(Array.from(want.snap.data.he4!));
    });
  });
});
