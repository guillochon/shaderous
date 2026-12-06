import { describe, expect, it } from 'vitest';
import { acceptKey, encodeFrame, FrameReader } from '../../tools/stream/ws.mjs';

const enc = (s: string) => new TextEncoder().encode(s);
const dec = (b: Uint8Array) => new TextDecoder().decode(b);
const cat = (parts: Uint8Array[]) => {
  const out = new Uint8Array(parts.reduce((n, p) => n + p.length, 0));
  let at = 0;
  for (const p of parts) {
    out.set(p, at);
    at += p.length;
  }
  return out;
};

/** A frame as a browser sends it: masked. */
function clientFrame(opcode: number, payload: Uint8Array, fin = true) {
  const mask = [0x37, 0xfa, 0x21, 0x3d];
  const n = payload.length;
  const b0 = (fin ? 0x80 : 0) | opcode;
  const big = [0, 0, 0, 0, (n >>> 24) & 255, (n >>> 16) & 255, (n >>> 8) & 255, n & 255];
  const head = n < 126 ? [b0, 0x80 | n] : n < 65536 ? [b0, 0x80 | 126, n >> 8, n & 255] : [b0, 0x80 | 127, ...big];
  return cat([Uint8Array.from(head), Uint8Array.from(mask), payload.map((b, i) => b ^ mask[i & 3])]);
}

describe('the relay WebSocket (tools/stream/ws.mjs)', () => {
  it('answers the handshake as RFC 6455 says', () => {
    expect(acceptKey('dGhlIHNhbXBsZSBub25jZQ==')).toBe('s3pPLMBiTxaQ9kYGzzhZRbK+xOo=');
  });

  it('writes frames of each length form', () => {
    for (const n of [0, 125, 126, 65535, 65536]) {
      const f = encodeFrame(2, new Uint8Array(n).fill(7));
      const v = new DataView(f.buffer, f.byteOffset, f.byteLength);
      expect(f[0]).toBe(0x82);
      const len = f[1] < 126 ? f[1] : f[1] === 126 ? v.getUint16(2) : Number(v.getBigUint64(2));
      expect(len).toBe(n);
      expect(f.length).toBe(n + (n < 126 ? 2 : n < 65536 ? 4 : 10));
    }
  });

  it('reads masked messages split anywhere, and joins continuations', () => {
    const got: [number, string][] = [];
    const r = new FrameReader((op, p) => got.push([op, dec(p)]));
    const long = 'x'.repeat(300);
    const bytes = cat([
      clientFrame(1, enc('{"t":"next"}')),
      clientFrame(1, enc('hel'), false),
      clientFrame(9, enc('p')),
      clientFrame(0, enc('lo'), true),
      clientFrame(1, enc(long)),
    ]);
    for (let i = 0; i < bytes.length; i += 5) r.push(bytes.subarray(i, i + 5));
    expect(got).toEqual([
      [1, '{"t":"next"}'],
      [9, 'p'],
      [1, 'hello'],
      [1, long],
    ]);
  });

  it('reads a large masked binary message (a frame from the page) in uneven chunks, and one after it', () => {
    const got: [number, Uint8Array][] = [];
    const r = new FrameReader((op, p) => got.push([op, p]), 4 << 20);
    const payload = Uint8Array.from({ length: 1_000_003 }, (_, i) => (i * 2654435761) >>> 24);
    const bytes = cat([clientFrame(2, payload), clientFrame(1, enc('ok'))]);
    // Uneven chunks, so the payload starts at every alignment of the bytes it is copied from.
    for (let i = 0, k = 1; i < bytes.length; i += k, k = (k * 7 + 3) % 65521) r.push(bytes.subarray(i, i + k));
    expect(got.length).toBe(2);
    expect(got[0][0]).toBe(2);
    expect(got[0][1].length).toBe(payload.length);
    expect(got[0][1].every((b, i) => b === payload[i])).toBe(true);
    expect([got[1][0], dec(got[1][1])]).toEqual([1, 'ok']);
  });

  it('refuses a message larger than allowed', () => {
    const r = new FrameReader(() => {}, 100);
    expect(() => r.push(clientFrame(1, new Uint8Array(200)))).toThrow(/too large/);
  });
});
