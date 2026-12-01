import { describe, expect, it } from 'vitest';
import { hybridSlot, hybridTables } from '../../src/burn/hybrid';
import { HYBRID_META as M } from '../../src/burn/hybrid_meta';

// The hybrid burning step's tables (tools/burn/export_hybrid.py): unpacked as they were written.
describe('hybrid burning tables', () => {
  it('unpack to the layout hybrid_meta.ts gives', async () => {
    const w = await hybridTables();
    expect(w.length).toBe(M.words);
    const f = new Float32Array(w.buffer);
    const o = M.offsets;
    // the silicon table's nodes: a path or not
    let valid = 0;
    for (let k = 0; k < M.si.logRho[2] * M.si.T9[2]; k++) {
      expect([0, 1]).toContain(f[o.SI_VALID + k]);
      valid += f[o.SI_VALID + k];
    }
    expect(valid).toBeGreaterThan(500);
    // the continuation's times: 0, then 1e-13 s at five to a decade
    expect(f[o.O_TAU]).toBe(0);
    for (let k = 1; k < M.o.tauN; k++) expect(f[o.O_TAU + k] / 10 ** (-13 + (k - 1) / 5)).toBeCloseTo(1, 5);
    // every oxygen record's levels sum to 1 (the 16-bit fractions keep each level's mass)
    const paths = M.o.paths;
    for (let p = 0; p < paths; p += 97) {
      const first = w[o.O_PATH + 4 * p];
      const x = w[o.O_PATH + 4 * p + 2];
      for (let l = first; l <= M.o.end; l++) {
        let s = 0;
        for (let j = 0; j < 7; j++) {
          const v = w[o.O_X + x + 7 * (l - first) + j];
          s += (v & 0xffff) + (j < 6 ? v >>> 16 : 0);
        }
        expect(Math.abs(s - 65535)).toBeLessThanOrEqual(1);
      }
    }
  });

  it('writes the shader constants, or the network alone', () => {
    const s = hybridSlot();
    expect(s).toContain('const HYB_ON = true;');
    expect(s).toContain(`const H_O_END: u32 = ${M.o.end}u;`);
    expect(s).toContain('#include "hydro/burn_hybrid.wgsl"');
    expect(hybridSlot(false)).toBe('hydro/burn_hybrid_off.wgsl');
  });
});
