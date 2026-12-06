import { describe, expect, it } from 'vitest';
import { HEAD, QUANT, SAME, joinFrame } from '../../src/stream/wire.js';
// @ts-expect-error: plain JavaScript for Node, without types
import { RecordStore, gzipParts } from '../../tools/stream/store.mjs';

const CELLS = 4096;
/** A QUANT record of two planes whose bytes say which block, variable and frame it is. */
function record(block: number, v: number, frame: number): Uint8Array {
  const r = new Uint8Array(HEAD + 2 * CELLS);
  r[0] = QUANT;
  r[1] = 2;
  for (let i = HEAD; i < r.length; i++) r[i] = (block * 31 + v * 7 + frame * 13 + i) & 255;
  return r;
}
const same = () => new Uint8Array(HEAD).fill(SAME);
const VARS = ['rho', 'press'];
/** A frame of blocks 0 to n-1 (at level 3, x = the block), `kind(b, v)` choosing SAME or a new record. */
function frame(seq: number, n: number, sameOf: (b: number, v: number) => boolean = () => false) {
  const levels = Array.from({ length: n }, () => 3);
  const locations = Array.from({ length: n }, (_, b) => [b, 0, 0]).flat();
  const records: Uint8Array[] = [];
  for (let b = 0; b < n; b++) for (let v = 0; v < VARS.length; v++) records.push(sameOf(b, v) ? same() : record(b, v, seq));
  return joinFrame({ seq, time: seq, steps: seq, level: 3, fileLevel: 3, cells: CELLS, vars: VARS, log: [false, false], bits: 12, levels, locations, caps: [] }, records);
}
async function gunzip(data: Uint8Array): Promise<Uint8Array> {
  const stream = new Blob([data as Uint8Array<ArrayBuffer>]).stream().pipeThrough(new DecompressionStream('gzip'));
  return new Uint8Array(await new Response(stream).arrayBuffer());
}

describe('the relay store (tools/stream/store.mjs)', () => {
  it('holds the newest record of each block and variable, SAME keeping the one before', () => {
    const s = new RecordStore();
    s.take(frame(1, 4));
    s.take(frame(2, 4, (b) => b % 2 === 0));
    expect([...s.get('3/0/0/0', 'rho').bytes]).toEqual([...record(0, 0, 1)]);
    expect(s.get('3/0/0/0', 'rho').changed).toBe(1);
    expect([...s.get('3/1/0/0', 'press').bytes]).toEqual([...record(1, 1, 2)]);
    expect(s.get('3/1/0/0', 'press').changed).toBe(2);
  });

  it('drops blocks a frame does not list, and refuses SAME for one it does not hold, changing nothing', () => {
    const s = new RecordStore();
    s.take(frame(1, 4));
    s.take(frame(2, 2));
    expect(s.has('3/3/0/0', 'rho')).toBe(false);
    expect(s.records).toBe(4);
    expect(() => s.take(frame(3, 3, (b) => b === 2))).toThrow(/SAME/);
    expect(s.records).toBe(4);
    expect([...s.get('3/1/0/0', 'rho').bytes]).toEqual([...record(1, 0, 2)]);
  });

  it('copies out what is left of frames mostly replaced, so it holds at most about twice its records', () => {
    const s = new RecordStore();
    const n = 200; // frames of 3.3 MB
    s.take(frame(1, n));
    for (let f = 2; f <= 12; f++) {
      // A different tenth of the blocks unchanged each time.
      s.take(frame(f, n, (b) => b % 10 === f % 10));
      const h = s.held();
      expect(h.buffers).toBeLessThanOrEqual(2 * h.live + 2 * (HEAD + 2 * CELLS));
    }
    for (let b = 0; b < n; b++) {
      const e = s.get(`3/${b}/0/0`, 'rho');
      expect([...e.bytes]).toEqual([...record(b, 0, e.changed)]);
    }
  });

  it('gzips parts as the whole they make, across several runs of deflate', async () => {
    const parts: Uint8Array[] = [new Uint8Array([1, 2, 3])];
    for (let b = 0; b < 1200; b++) parts.push(record(b, b % 2, 1)); // 9.8 MB: three runs
    const whole = new Uint8Array(parts.reduce((n, p) => n + p.length, 0));
    let o = 0;
    for (const p of parts) whole.set(p, o), (o += p.length);
    const back = await gunzip(gzipParts(parts));
    expect(back.length).toBe(whole.length);
    expect(back.every((x, i) => x === whole[i])).toBe(true);
    expect([...(await gunzip(gzipParts([])))]).toEqual([]);
  });
});
