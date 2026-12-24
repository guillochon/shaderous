import { beforeAll, describe, expect, it } from 'vitest';
import CASES from '../../src/burn/aprox13_net_cases.json';
import { floatToHalf, NET_SHAPE, NET_SPECIES, netBatchCells, netBatchSlot, netEnergy, netFeatures, netSlot, netStep, netWeights, netWeightsTransposed, loadNetWeights } from '../../src/burn/network';
import { halfToFloat } from '../../src/io/arrays';

// Steps of the trained network computed by PyTorch (tools/burn/export_net.py), with the same
// half-precision weights: the float64 mirror must reproduce its inputs and its steps.
interface Case {
  logRho: number;
  logT: number;
  logDt: number;
  X: number[];
  features: number[];
  D: number[];
}
const cases = CASES as Case[];

describe('aprox13 network', () => {
  beforeAll(loadNetWeights);
  it('has the weights of 61 -> 10 x 128 -> 54, residual', () => {
    const H = 128;
    expect(netWeights().length).toBe(61 * H + H + 9 * (H * H + H) + H * 54 + 54);
    expect(NET_SHAPE.residual).toBe(true);
    expect(NET_SPECIES.length).toBe(13);
  });

  it('computes the inputs as training did', () => {
    for (const c of cases) {
      const f = netFeatures(c.logRho, c.logT, c.logDt, c.X);
      expect(f.length).toBe(61);
      for (let i = 0; i < 61; i++) expect(Math.abs(f[i] - c.features[i])).toBeLessThan(2e-4);
    }
  });

  it('steps the composition as PyTorch does', () => {
    for (const c of cases) {
      const D = netStep(c.logRho, c.logT, c.logDt, c.X);
      const size = c.D.reduce((s, d) => s + Math.abs(d), 0);
      const err = D.reduce((s, d, i) => s + Math.abs(d - c.D[i]), 0);
      expect(err).toBeLessThan(1e-6 + 2e-3 * size);
      // Mass is conserved whatever the weights.
      expect(Math.abs(D.reduce((s, d) => s + d, 0))).toBeLessThan(1e-12);
    }
  });

  it('releases energy burning carbon and oxygen', () => {
    const X = [0, 0.5, 0.5, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0];
    const D = netStep(7, Math.log10(3e9), -3, X);
    expect(D[1]).toBeLessThan(-0.1);
    expect(netEnergy(D)).toBeGreaterThan(1e17);
  });

  it('generates its WGSL', () => {
    const s = netSlot();
    expect(s).toContain('fn net_features');
    expect(s.match(/f\[\d+\] = \(clamp/g)!.length).toBe(32);
  });

  it('rounds floats to half precision as the GPU stores them', () => {
    for (const x of [0, 1, -2.5, 0.1, 65504, 1e-5, 6e-8, -3.14159, 1234.567]) {
      const h = halfToFloat(floatToHalf(x));
      expect(Math.abs(h - x)).toBeLessThanOrEqual(Math.max(Math.abs(x) * 2 ** -11, 2 ** -24));
    }
    expect(floatToHalf(1e6)).toBe(0x7c00);
  });

  it('transposes every layer of the weights for the batched network', () => {
    const w = netWeights();
    const t = netWeightsTransposed(w);
    let o = 0;
    for (const [nin, nout] of NET_SHAPE.layers) {
      expect(t[o + 3 * nout + 5]).toBe(w[o + 5 * nin + 3]);
      expect(t[o + nin * nout + 7]).toBe(w[o + nin * nout + 7]);
      o += nin * nout + nout;
    }
  });

  it('generates the batched network for the workgroup memory it has', () => {
    expect(netBatchCells(NET_SHAPE, 'f32', 32768)).toBe(32);
    expect(netBatchCells(NET_SHAPE, 'f32', 16384)).toBe(16);
    expect(netBatchCells(NET_SHAPE, 'f16', 32768)).toBe(32);
    const s = netBatchSlot(NET_SHAPE, 'f16', 32);
    expect(s).toContain('array<f16>');
    expect(s.match(/workgroupBarrier\(\)/g)!.length).toBe(NET_SHAPE.layers.length);
    expect(() => netBatchSlot(NET_SHAPE, 'f32', 30)).toThrow();
  });
});
