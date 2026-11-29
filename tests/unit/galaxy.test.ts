import { describe, expect, it } from 'vitest';
import { galaxyAccel, galaxyDphi, galaxyKappa2, galaxyPhi, galaxyVc2, packGalaxy, spiralAmplitude, spiralPhi, expDiskVc2, type GalaxySpec } from '../../src/gravity/galaxy';

// The reference galaxy of plans/hybrid-particles.md G3, in its code units (kpc, 10 km/s, G = 1).
const MW: GalaxySpec = { halo: { v0: 22, rc: 6, q: 0.9 }, disk: { gm: 1720, a: 3, b: 0.3 }, bulge: { gm: 430, a: 0.5 } };
const points = [
  [8, 0, 0], [3, -4, 0.2], [0.3, 0.1, -0.05], [12, 5, 1.5], [-1, 2, 0.01],
];

describe('the galaxy potential', () => {
  it('pulls as minus the gradient of its potential', () => {
    for (const p of points) {
      const a = galaxyAccel(MW, p[0], p[1], p[2]);
      for (let k = 0; k < 3; k++) {
        const h = 1e-5;
        const e = [0, 0, 0];
        e[k] = h;
        const g = -(galaxyPhi(MW, p[0] + e[0], p[1] + e[1], p[2] + e[2]) - galaxyPhi(MW, p[0] - e[0], p[1] - e[1], p[2] - e[2])) / (2 * h);
        expect(a[k]).toBeCloseTo(g, 6);
      }
    }
  });

  it('forms the difference between nearby points without cancellation', () => {
    for (const p of points) {
      for (const d of [[0.03, 0, 0], [0, -0.03, 0.01], [1e-3, 2e-3, -1e-3], [0.5, 0.2, 0.1]]) {
        const plain = galaxyPhi(MW, p[0] + d[0], p[1] + d[1], p[2] + d[2]) - galaxyPhi(MW, p[0], p[1], p[2]);
        expect(Math.abs(galaxyDphi(MW, p, d) - plain)).toBeLessThan(1e-10 * Math.abs(galaxyPhi(MW, p[0], p[1], p[2])));
      }
    }
  });

  it('has a Milky Way rotation curve, and its epicyclic frequency', () => {
    // About 220 to 240 km/s at the Sun's radius, rising from the center.
    const v8 = Math.sqrt(galaxyVc2(MW, 8));
    expect(v8).toBeGreaterThan(21);
    expect(v8).toBeLessThan(25);
    expect(Math.sqrt(galaxyVc2(MW, 0.2))).toBeLessThan(v8);
    // A flat curve alone (the halo far out): kappa = sqrt(2) Omega.
    const flat: GalaxySpec = { halo: { v0: 22, rc: 0.01 } };
    const R = 10;
    expect(Math.sqrt(galaxyKappa2(flat, R)) / (22 / R)).toBeCloseTo(Math.SQRT2, 4);
  });

  it('packs P.gal: on, and each part where it is', () => {
    const p = packGalaxy(MW);
    expect(p.length).toBe(16);
    expect(p.slice(0, 4)).toEqual([484, 36, 1 / 0.81, 1]);
    expect(p.slice(4, 7)).toEqual([1720, 3, 0.3]);
    expect(p.slice(8, 10)).toEqual([430, 0.5]);
    expect(packGalaxy(undefined).every((v) => v === 0)).toBe(true);
  });
});

describe('the spiral', () => {
  const S: GalaxySpec = { ...MW, spiral: { strength: 0.05, arms: 2, pitch: 15, r0: 8, rIn: 1, zs: 0.5, ramp: 2.9 } };
  it('pulls 5% of a flat curve at the arms, and has m-fold symmetry', () => {
    const a0 = spiralAmplitude(S);
    // radial pull amplitude A0 m cot(i) T / R at R = 8 against vc(8)^2 / 8
    const k = 1 / Math.tan((15 * Math.PI) / 180);
    expect((a0 * 2 * k * (64 / 65)) / 8 / (galaxyVc2(MW, 8) / 8)).toBeCloseTo(0.05 * (64 / 65), 6);
    for (const [x, y] of [[8, 1], [3, -4], [0.5, 6]]) expect(spiralPhi(S, -x, -y, 0)).toBeCloseTo(spiralPhi(S, x, y, 0), 9);
  });
  it('packs its numbers', () => {
    const p = packGalaxy(S);
    expect([p[7], p[10], p[11], p[13]]).toEqual([0.5, 2.9, 1, 2]);
    expect(p[12]).toBeCloseTo(spiralAmplitude(S), 12);
    expect(p[14]).toBeCloseTo(1 / Math.tan((15 * Math.PI) / 180), 12);
  });
});

describe('a thin exponential disk', () => {
  it('has Freeman’s rotation curve: a peak of 0.62 sqrt(G M / rd) at 2.2 rd, Keplerian far out', () => {
    const sigma0 = 1;
    const rd = 3;
    const M = 2 * Math.PI * sigma0 * rd * rd;
    let best = 0;
    let at = 0;
    for (let R = 0.1; R < 20; R += 0.01) {
      const v = Math.sqrt(expDiskVc2(1, sigma0, rd, R));
      if (v > best) [best, at] = [v, R];
    }
    expect(at / rd).toBeCloseTo(2.15, 1);
    expect(best / Math.sqrt(M / rd)).toBeCloseTo(0.623, 2);
    // Near Keplerian far out (a flat disk pulls a little more than its mass at its center: 0.5% at 30 rd),
    // and continuous where the Bessel functions give way to their asymptotic series, at R = 24 rd.
    expect((expDiskVc2(1, sigma0, rd, 30 * rd) * 30 * rd) / M).toBeCloseTo(1.005, 3);
    expect(expDiskVc2(1, sigma0, rd, 23.999 * rd) / expDiskVc2(1, sigma0, rd, 24.001 * rd)).toBeCloseTo(1, 3);
  });
});

describe('the galaxy presets’ initial states', () => {
  it('are finite everywhere, the axis above a hole in the disk too', async () => {
    const { presetSpec } = await import('../../src/presets/index');
    const { compileSetup } = await import('../../src/setup/compile');
    const { configFor } = await import('../../src/sim');
    const { makeEos } = await import('../../src/eos/eos');
    for (const id of ['galaxy-disk', 'galaxy-disk-3d', 'galaxy-gas', 'galaxy-ism']) {
      const problem = compileSetup(presetSpec(id)!).problem;
      const cfg = configFor(problem, 128, { ndim: problem.supports2d === false ? 3 : 2 });
      const at = problem.init(128, makeEos(cfg.eos, cfg.eosParams), cfg.ndim, cfg.params);
      for (const [x, y, z] of [[0, 0, 0], [0.1, 0.1, 9], [-0.2, 0.1, -15], [8, 0, 0], [0, 19, 19], [1, 1, 0.05]]) {
        const w = at(x, y, cfg.ndim === 3 ? z : 0);
        for (const v of [w.rho, w.vx, w.vy, w.vz, w.p]) expect(Number.isFinite(v), `${id} at (${x}, ${y}, ${z})`).toBe(true);
      }
    }
  }, 60_000);
});
