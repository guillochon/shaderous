import { describe, expect, it } from 'vitest';
import { toBase64 } from '../../src/io/base64';

/** Standard base64, written out plainly (tests/ has no Node types, so no Buffer). */
function reference(b: Uint8Array): string {
  let s = '';
  for (const x of b) s += String.fromCharCode(x);
  return btoa(s);
}

describe('toBase64 (src/io/base64.ts)', () => {
  it('matches btoa for every length mod 3 and every byte value', async () => {
    for (const n of [0, 1, 2, 3, 4, 5, 255, 256, 257, 100_000]) {
      const b = new Uint8Array(n);
      for (let i = 0; i < n; i++) b[i] = (i * 151 + (i >> 8)) & 255;
      expect(await toBase64(b)).toBe(reference(b));
    }
  });
});
