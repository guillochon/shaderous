// The views of an axisymmetric (R, z) run (issue #17): the slice across the axis, the volume
// revolved about it, and profile lines that cross it.
import { describe, expect, it } from 'vitest';
import { AXIS_ODD_FIELDS, axisFold, axisMirrored, axisUnfold, marchedView, revolvable, revolvedPoint } from '../../src/render/renderer';
import { clipSegment, decodeProfileLines, profileAxisFold, profileAxisSigned } from '../../src/ui/profile';
import { MAGNETIC_FIELDS } from '../../src/problems/types';

const cyl = { ndim: 2 as const, problem: { geometry: 'cylindrical' } };
const flat = { ndim: 2 as const, problem: {} };

describe('(R, z) views', () => {
  it('only a 2D cylindrical run is revolved or mirrored across its axis', () => {
    expect(revolvable(cyl)).toBe(true);
    expect(revolvable(flat)).toBe(false);
    expect(revolvable({ ndim: 1, problem: { geometry: 'cylindrical' } })).toBe(false);
    expect(marchedView(cyl, { mode: 'volume' })).toBe(true);
    expect(marchedView(flat, { mode: 'volume' })).toBe(false);
    expect(axisMirrored(cyl, { mode: 'slice', mirrorImages: true })).toBe(true);
    expect(axisMirrored(cyl, { mode: 'slice', mirrorImages: false })).toBe(false);
    expect(axisMirrored(cyl, { mode: 'volume', mirrorImages: true })).toBe(false);
  });

  it('folds the mirrored square onto the half-plane, and back', () => {
    expect(axisFold(0.75, 0.5)).toEqual({ r: 0.5, z: 0.5, side: 1 });
    expect(axisFold(0.25, 0.5)).toEqual({ r: 0.5, z: 0.5, side: -1 });
    expect(axisFold(0.5, 0.1)).toBeNull(); // below the run's z
    expect(axisFold(0.5, 0.8)).toBeNull(); // above it
    for (const [r, z, side] of [[0.3, 0.2, 1], [0.7, 0.9, -1]] as const) {
      const [a, b] = axisUnfold(r, z, side);
      const f = axisFold(a, b)!;
      expect(f.r).toBeCloseTo(r, 12);
      expect(f.z).toBeCloseTo(z, 12);
      expect(f.side).toBe(side);
    }
  });

  it('samples the revolved volume at the distance from the axis', () => {
    const q = revolvedPoint([0.5 + 0.3 * Math.cos(1), 0.5 + 0.3 * Math.sin(1), 0.5])!;
    expect(q.r).toBeCloseTo(0.6, 12);
    expect(q.z).toBeCloseTo(0.5, 12);
    expect(q.phi).toBeCloseTo(1, 12);
    expect(revolvedPoint([0.95, 0.95, 0.5])).toBeNull(); // outside the cylinder
    expect(revolvedPoint([0.5, 0.5, 0.9])).toBeNull(); // above the run's z
  });

  it('flips the components that turn with the azimuth', () => {
    expect([...AXIS_ODD_FIELDS].sort((a, b) => a - b)).toEqual([5, 7, 11, MAGNETIC_FIELDS[0], MAGNETIC_FIELDS[2]].sort((a, b) => a - b));
  });

  it('clips and samples a profile line across the axis with R signed', () => {
    expect(clipSegment([-0.5, 0.5], [0.5, 0.5], 2)).toEqual([[0, 0.5, 0], [0.5, 0.5, 0]]);
    expect(clipSegment([-0.5, 0.5], [0.5, 0.5], 2, -1)).toEqual([[-0.5, 0.5, 0], [0.5, 0.5, 0]]);
    expect(clipSegment([-1.5, 0.5], [0.5, 0.5], 2, -1)).toEqual([[-1, 0.5, 0], [0.5, 0.5, 0]]);
    expect(decodeProfileLines('-0.5,0.5,0.5,0.5', 2)).toBeNull();
    expect(decodeProfileLines('-0.5,0.5,0.5,0.5', 2, -1)).toEqual([[[-0.5, 0.5, 0], [0.5, 0.5, 0]]]);
    const pts = new Float32Array([-0.25, 0.5, 0, 0, 0.25, 0.5, 0, 0]);
    const neg = profileAxisFold(pts);
    expect([...pts]).toEqual([0.25, 0.5, 0, 0, 0.25, 0.5, 0, 0]);
    expect([...neg]).toEqual([1, 0]);
    expect([...profileAxisSigned(new Float32Array([2, 2]), neg, true)]).toEqual([-2, 2]);
    expect([...profileAxisSigned(new Float32Array([2, 2]), neg, false)]).toEqual([2, 2]);
  });
});
