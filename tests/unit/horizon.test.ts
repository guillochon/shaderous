import { describe, expect, it } from 'vitest';
import { harmonics, horizon, type Geometry, type GeometryOf, type V3 } from '../../src/gr/z4c_holes';
import { dg4, g4, g4inv, metricAt, type BlackHole } from '../../src/reference/gr_metric';

const SYM = [0, 1, 2, 1, 3, 4, 2, 4, 5];

/** A Kerr black hole in Kerr-Schild coordinates as a slice: the metric of space and K_ij = (D_i beta_j + D_j beta_i) / 2 alpha. */
function kerrSchild(bh: BlackHole): GeometryOf {
  return async (points) => {
    const n = points.length;
    const out: Geometry = { g: new Float64Array(6 * n), k: new Float64Array(6 * n), alpha: new Float64Array(n), beta: new Float64Array(3 * n) };
    points.forEach((x, p) => {
      const m = metricAt(bh, [x[0], x[1], x[2]]);
      const g = g4(m), gi = g4inv(m), dg = dg4(m);
      const alpha = 1 / Math.sqrt(-gi[0][0]);
      // gamma^ij = g^ij + beta^i beta^j / alpha^2, beta^i = alpha^2 g^0i.
      const bu = [0, 1, 2].map((i) => alpha * alpha * gi[0][i + 1]);
      for (let i = 0; i < 3; i++) for (let j = i; j < 3; j++) {
        let k = dg[i][0][j + 1] + dg[j][0][i + 1];
        // - 2 Gamma_kij beta^k
        for (let c = 0; c < 3; c++) k -= bu[c] * (dg[i][c + 1][j + 1] + dg[j][c + 1][i + 1] - dg[c][i + 1][j + 1]);
        out.g[6 * p + SYM[3 * i + j]] = g[i + 1][j + 1];
        out.k[6 * p + SYM[3 * i + j]] = k / (2 * alpha);
      }
      out.alpha[p] = alpha;
      out.beta.set(bu, 3 * p);
    });
    return out;
  };
}

describe('the apparent horizon', () => {
  it('real harmonics are orthonormal over the sphere', () => {
    const L = 6, nk = (L + 1) ** 2;
    const sum = new Float64Array(nk * nk);
    const y = new Float64Array(nk);
    const nt = 64, np = 64;
    for (let i = 0; i < nt; i++) for (let j = 0; j < np; j++) {
      const th = (Math.PI * (i + 0.5)) / nt, ph = (2 * Math.PI * (j + 0.5)) / np;
      harmonics(L, [Math.sin(th) * Math.cos(ph), Math.sin(th) * Math.sin(ph), Math.cos(th)], y);
      const w = Math.sin(th) * (Math.PI / nt) * ((2 * Math.PI) / np);
      for (let a = 0; a < nk; a++) for (let b = 0; b < nk; b++) sum[a * nk + b] += w * y[a] * y[b];
    }
    for (let a = 0; a < nk; a++) for (let b = 0; b < nk; b++) expect(Math.abs(sum[a * nk + b] - (a === b ? 1 : 0))).toBeLessThan(2e-3);
  });

  it('finds a hole without spin from a center that is not its own', async () => {
    const off: V3 = [0.3, 0.2, -0.1];
    const h = await horizon(kerrSchild({ mass: 1, spin: 0 }), off, 1.2, 3, 0.01);
    expect(h.converged).toBe(true);
    expect(Math.abs(h.mass - 1)).toBeLessThan(1e-3);
    expect(h.residual!).toBeLessThan(1e-3);
  });

  it('finds a spinning hole, whose surface is not a sphere, with its area and spin', async () => {
    const a = 0.7;
    const rp = 1 + Math.sqrt(1 - a * a);
    const h = await horizon(kerrSchild({ mass: 1, spin: a }), [0.1, 0, 0.05], 1, 3, 0.01);
    expect(h.converged).toBe(true);
    // Area 8 pi M r+; the angular momentum a M about the axis through the hole.
    expect(Math.abs(h.mass - Math.sqrt(rp / 2))).toBeLessThan(1e-3);
    const about = await horizon(kerrSchild({ mass: 1, spin: a }), [0, 0, 0], 1, 3, 0.01);
    expect(about.converged).toBe(true);
    expect(Math.abs(about.spin[2] - a)).toBeLessThan(2e-3);
    expect(Math.abs(about.spin[0]) + Math.abs(about.spin[1])).toBeLessThan(1e-3);
  });
});
