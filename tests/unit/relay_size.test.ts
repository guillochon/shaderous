import { afterAll, beforeAll, describe, expect, it } from 'vitest';
// @ts-expect-error: plain JavaScript for Node, without types
import { deflate, startRelay } from './relay_proc.mjs';
import { HEAD, QUANT, joinFrame } from '../../src/stream/wire.js';

// The relay's frame budget (tools/stream/relay.mjs SHADEROUS_RELAY_FRAME_MB): the job is asked for
// no finer a level than a frame fits, and a frame past half as much again is refused, the relay
// going on. Run as a process, as on the server.
const CELLS = 4096;
let BASE = '';
const TOKEN = 'job-token-for-the-test';
const job = { authorization: `Bearer ${TOKEN}` };
let relay: { base: string; stop: () => void } | null = null;

/** A frame of n blocks at `level` (x = the block), each variable a QUANT record of 8 kB; caps say what each level would hold. */
function frame(seq: number, n: number, level: number, vars: string[], caps: { leaves: number; nodes: number }[]) {
  const records: Uint8Array[] = [];
  for (let b = 0; b < n; b++)
    for (let v = 0; v < vars.length; v++) {
      const r = new Uint8Array(HEAD + 2 * CELLS);
      r[0] = QUANT;
      r[1] = 2;
      for (let i = HEAD; i < r.length; i++) r[i] = (b * 31 + v * 7 + seq * 13 + i * 101) & 255;
      records.push(r);
    }
  const levels = Array.from({ length: n }, () => level);
  const locations = Array.from({ length: n }, (_, b) => [b, 0, 0]).flat();
  return deflate(joinFrame({ seq, time: seq, steps: seq, level, fileLevel: 2, cells: CELLS, vars, log: vars.map(() => false), bits: 12, levels, locations, caps }, records));
}
const post = (what: string, body: Uint8Array | string, headers: Record<string, string> = {}) =>
  fetch(`${BASE}/${what}`, { method: what === 'header' ? 'PUT' : 'POST', body: body as BodyInit, headers: { ...job, ...headers } });
const interest = async () => (await fetch(`${BASE}/interest`, { headers: job })).json();
const want = (viewer: string, vars: string[], level: number) => post(`viewers/${viewer}`, JSON.stringify({ vars, level, bits: 12, everyMs: 200 }));

beforeAll(async () => {
  const r: { base: string; stop: () => void } = await startRelay({ SHADEROUS_RELAY_JOB_TOKEN: TOKEN, SHADEROUS_RELAY_VIEW_TOKEN: '', SHADEROUS_RELAY_FRAME_MB: '1' });
  relay = r;
  BASE = `${r.base}/runs/sized`;
});
afterAll(() => relay?.stop());

describe('the relay keeps frames within its budget (tools/stream/relay.mjs)', () => {
  // Level 0: 4 blocks; 1: 32; 2: 256. A record is some 8 kB: two variables at level 1 come to
  // 0.5 MB, at level 2 to 4 MB.
  const caps = [{ leaves: 4, nodes: 4 }, { leaves: 32, nodes: 36 }, { leaves: 256, nodes: 292 }];

  it('asks for the coarsest level before a frame says how big each level is', async () => {
    // Before a header (as after the relay restarted), what the viewers want is a 409: the job
    // sends its header again, which no viewer can bring about (it can not follow without one).
    expect((await fetch(`${BASE}/interest`, { headers: job })).status).toBe(409);
    expect((await post('header', JSON.stringify({ ndim: 3, rootSize: [4, 1, 1], blockSize: [16, 16, 16] }), { 'content-type': 'application/json' })).status).toBe(200);
    await want('v1', ['rho', 'press'], 2);
    const i = await interest();
    expect(i.level).toBe(0);
    expect(i.capped).toBe(2);
  });

  it('then the finest level whose frame fits', async () => {
    const res = await post('frame', frame(1, 4, 0, ['rho', 'press'], caps), { 'content-encoding': 'deflate' });
    expect(res.status).toBe(200);
    const i = await interest();
    expect(i.level).toBe(1);
    expect(i.capped).toBe(2);
    // One viewer that holds less asks for less for all.
    await want('v1', ['rho', 'press'], 1);
    expect((await interest()).capped).toBeUndefined();
  });

  it('refuses a frame past half as much again, asks for a level coarser, and goes on', async () => {
    await want('v1', ['rho', 'press'], 1);
    expect((await interest()).level).toBe(1);
    // 120 blocks of two variables: 2 MB unpacked, past 1.5 MB.
    const res = await post('frame', frame(2, 120, 1, ['rho', 'press'], caps), { 'content-encoding': 'deflate' });
    expect(res.status).toBe(413);
    expect((await interest()).level).toBe(0);
    // The relay still takes frames that fit.
    expect((await post('frame', frame(3, 4, 0, ['rho', 'press'], caps), { 'content-encoding': 'deflate' })).status).toBe(200);
  });
});
