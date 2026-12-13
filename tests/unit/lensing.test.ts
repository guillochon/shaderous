// Light's paths on the Kerr metric: the float64 reference of the lensed view (plans/lensed-view.md section 6).
import { describe, expect, it } from 'vitest';
import { horizon, type BlackHole, type V3 } from '../../src/reference/gr_metric';
import { defaultView, lensOf } from '../../src/render/renderer';
import type { SimConfig } from '../../src/sim';
import { RAY_DEFAULTS, kerrRayRate, kerrSlice, latticeSlice, photonOrbitLz, photonOrbits, rayRate, traceRay, type TraceOptions } from '../../src/reference/lensing';

const angle = (a: V3, b: V3) => Math.acos(Math.max(-1, Math.min(1, (a[0] * b[0] + a[1] * b[1] + a[2] * b[2]) / (Math.hypot(...a) * Math.hypot(...b)))));
// (Far finer than the shader steps, and the midpoint: a second way to the same answers.)
const FINE: TraceOptions = { turn: 0.002, far: 0.01, steps: 400000, rk4: false };

/** The offset at which rays from (D, 0, 0) aimed at (0, y, 0) stop being caught, between y = lo (caught) and hi (not). */
function edge(bh: BlackHole, D: number, lo: number, hi: number, o: TraceOptions) {
  let last = traceRay(bh, [D, 0, 0], [-D, lo, 0], o);
  for (let i = 0; i < 40; i++) {
    const mid = 0.5 * (lo + hi);
    const t = traceRay(bh, [D, 0, 0], [-D, mid, 0], o);
    if (t.end === 'hole') { lo = mid; last = t; } else hi = mid;
  }
  return { y: lo, lz: last.lz };
}

describe('light on the Kerr metric', () => {
  it('has the same rates from the closed form as from the metric and its gradients', () => {
    const p: V3 = [0.3, -0.8, 0.52];
    for (const bh of [{ mass: 1, spin: 0 }, { mass: 1, spin: 0.9375 }, { mass: 2.5, spin: -1.7 }])
      for (const x of [[3, 0, 0], [1.2, -2.7, 0.4], [10, 20, -5], [-6, 2, 0.001], [300, -100, 250]] as V3[]) {
        const a = kerrRayRate(bh, x, p);
        const b = rayRate(kerrSlice(bh)(x), p);
        for (let i = 0; i < 3; i++) {
          expect(Math.abs(a.dx[i] - b.dx[i])).toBeLessThan(1e-13);
          expect(Math.abs(a.dp[i] - b.dp[i])).toBeLessThan(1e-13);
        }
      }
  });

  it('turns a far ray by 4M/b and the next term', () => {
    const bh = { mass: 1, spin: 0 };
    const D = 1e6;
    const t = traceRay(bh, [D, 0, 0], [-D, 100, 0], { ...FINE, sky: D });
    expect(t.end).toBe('sky');
    const b = Math.abs(t.lz);
    const turn = angle(t.dir, [-D, 100, 0]);
    // 4M/b + (15 pi / 4) (M/b)^2; the third term is 4e-5 at b = 100.
    expect(Math.abs(turn - (4 / b + ((15 * Math.PI) / 4) / (b * b)))).toBeLessThan(6e-5);
    expect(Math.abs(turn - 4 / b)).toBeGreaterThan(1e-3);
    // As the shader steps (fourth order, 13 steps): to a ten-thousandth of a radian.
    const s = traceRay(bh, [D, 0, 0], [-D, 100, 0], { sky: D });
    expect(Math.abs(angle(s.dir, [-D, 100, 0]) - turn)).toBeLessThan(1e-4);
  });

  it('catches the rays inside b = 3 sqrt(3) M of a hole without spin', () => {
    const bh = { mass: 1, spin: 0 };
    const e = edge(bh, 1000, 4, 7, { ...FINE, stop: 1.01 });
    expect(Math.abs(Math.abs(e.lz) - 3 * Math.sqrt(3))).toBeLessThan(2e-3);
    // As the shader steps, and in single precision.
    for (const single of [false, true]) {
      const s = edge(bh, 1000, 4, 7, { single });
      expect(Math.abs(Math.abs(s.lz) - 3 * Math.sqrt(3))).toBeLessThan(3e-3);
    }
  });

  it('has the shadow of a spinning hole end at the two orbits of light in its equator', () => {
    const bh = { mass: 1, spin: 0.9 };
    const [pro, retro] = photonOrbits(bh);
    expect(photonOrbitLz(bh, pro)).toBeCloseTo(2.8447, 3);
    expect(photonOrbitLz(bh, retro)).toBeCloseTo(-6.8320, 3);
    // (Light with L_z > 0 passes on the side y < 0 of an eye on the x axis.)
    const a = edge(bh, 1000, 0, -6, { ...FINE, stop: 1.01 });
    const b = edge(bh, 1000, 0, 10, { ...FINE, stop: 1.01 });
    expect(Math.abs(a.lz - photonOrbitLz(bh, pro))).toBeLessThan(3e-3);
    expect(Math.abs(b.lz - photonOrbitLz(bh, retro))).toBeLessThan(3e-3);
    const sa = edge(bh, 1000, 0, -6, {});
    const sb = edge(bh, 1000, 0, 10, {});
    expect(Math.abs(sa.lz - photonOrbitLz(bh, pro))).toBeLessThan(4e-3);
    expect(Math.abs(sb.lz - photonOrbitLz(bh, retro))).toBeLessThan(4e-3);
  });

  it('keeps the angular momentum and Carter\'s constant, in single precision too', () => {
    const bh = { mass: 1, spin: 0.9375 };
    // Out of the equator, past the hole at 4 to 12 M and around it.
    for (const aim of [[0, 6, 3], [0, -4.5, 2], [0, 12, -7], [0, 3.2, 5.5]] as V3[]) {
      const x0: V3 = [60, 5, 25];
      const dir: V3 = [aim[0] - x0[0], aim[1] - x0[1], aim[2] - x0[2]];
      const d = traceRay(bh, x0, dir, { sky: 80 });
      const f = traceRay(bh, x0, dir, { sky: 80, single: true });
      expect(d.end).toBe('sky');
      expect(f.end).toBe('sky');
      // (L_z / E of 3 to 11, Q / E^2 of 8 to 70.)
      for (const t of [d, f]) {
        expect(t.drift.lz).toBeLessThan(1e-3);
        expect(t.drift.carter).toBeLessThan(1e-2);
      }
      expect(angle(d.dir, f.dir)).toBeLessThan(1e-5);
    }
  });

  it('leaves in nearly the same direction with the metric read from a lens box', () => {
    // What render/rays_box.wgsl does: the metric and its inverse at the points of a lattice,
    // each with its gradient by central differences, both trilinear between; fourth-order
    // steps of up to four cells. Of second order in the cell: a ray passing at 8 M is off by
    // 1.4e-3 radians at cells of M / 2 and 5e-4 at M / 4, one at 6.5 M by 1e-2 and 3e-3 (at
    // 5.5 M, where a ray nearly circles the hole, by 0.5 and 0.16).
    const bh = { mass: 1, spin: 0.5 };
    const x0: V3 = [40.3, 3.1, 10.7];
    const off = (aim: V3, h: number) => {
      const dir: V3 = [aim[0] - x0[0], aim[1] - x0[1], aim[2] - x0[2]];
      const exact = traceRay(bh, x0, dir, { ds: 0.02, sky: 60 });
      const lat = traceRay(bh, x0, dir, { sky: 60, far: 1e9, ds: 4 * h, slice: latticeSlice(kerrSlice(bh), h) });
      expect(lat.end).toBe('sky');
      return angle(exact.dir, lat.dir);
    };
    expect(off([0, -12, 5], 0.5)).toBeLessThan(5e-4);
    expect(off([0, 20, -6], 0.5)).toBeLessThan(1e-4);
    expect(off([0, 8, 2], 0.5)).toBeLessThan(3e-3);
    expect(off([0, 8, 2], 0.25)).toBeLessThan(1e-3);
    expect(off([0, 6.5, 1], 0.25)).toBeLessThan(6e-3);
  });

  it('ends every ray within the limit of steps', () => {
    const bh = { mass: 1, spin: 0.9375 };
    const rh = horizon(bh);
    let most = 0;
    for (let i = 0; i < 41; i++)
      for (let j = 0; j < 21; j++) {
        const t = traceRay(bh, [50, 0, 12], [-50, (i - 20) * 0.5, -12 + (j - 10) * 0.5], { sky: 80, steps: 400 });
        expect(t.end).not.toBe('limit');
        if (t.end === 'hole') expect(Math.hypot(...t.x)).toBeLessThan(RAY_DEFAULTS.stop * rh + 1);
        most = Math.max(most, t.steps);
      }
    // (The shader's limit is RAY_STEPS, 256.)
    expect(most).toBeLessThan(256);
  });
});

describe('the hole of a lensed view', () => {
  const cfg = (over: Record<string, unknown>) => ({ n: 64, ndim: 3, amrLevels: 0, relativity: 'general', metric: { mass: 2, spin: 1.5 }, problem: { box: 40 }, ...over }) as unknown as SimConfig;
  const v = defaultView();

  it('is at the middle of the box, in its units', () => {
    expect(lensOf(cfg({}), v)).toEqual({ center: [0, 0, 0], mass: 0.05, spin: 0.0375 });
    const off = lensOf(cfg({ metric: { mass: 1, pos: [4, -8, 10] } }), v)!;
    expect(off.center.map((c) => +c.toFixed(12))).toEqual([0.1, -0.2, 0.25]);
  });

  it('is on the axis of an (R, z) run revolved, whose box is 2 R_max across', () => {
    const rz = lensOf(cfg({ ndim: 2, problem: { box: 40, geometry: 'cylindrical' }, metric: { mass: 2, pos: [0, 8] } }), v)!;
    expect(rz).toEqual({ center: [0, 0, 0.1], mass: 0.025, spin: 0 });
  });

  it('is none without a closed-form Kerr metric or a marched view', () => {
    expect(lensOf(cfg({ relativity: 'off' }), v)).toBeNull();
    expect(lensOf(cfg({ metric: { mass: 1, stored: 'kerr-schild' } }), v)).toBeNull();
    expect(lensOf(cfg({}), { ...v, mode: 'slice' })).toBeNull();
  });
});
