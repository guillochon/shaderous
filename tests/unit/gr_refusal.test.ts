// What the simulators refuse about a black hole's metric (sim.ts relativityUnsupported), from the
// random setup testing (tools/random-test).
import { describe, expect, it } from 'vitest';
import { compileSetup } from '../../src/setup/compile';
import { presetSpec } from '../../src/presets';
import { cloneSetup } from '../../src/setup/spec';
import { configFor, refusal } from '../../src/sim';

const refusalOf = (box: number) => {
  const doc = cloneSetup(presetSpec('gr-torus-rz')!);
  doc.domain = { ...doc.domain, box, n: 256, amr: 0 };
  const { problem } = compileSetup(doc);
  return refusal(configFor(problem, 256, { ndim: 2, amrLevels: 0 }));
};
const refusalWith = (id: string, lo: number[], hi: number[]) => {
  const doc = cloneSetup(presetSpec(id)!);
  const ndim = doc.domain!.ndim!;
  doc.domain = { ...doc.domain, n: 64, amr: 0, bc: { lo, hi } as never };
  const { problem } = compileSetup(doc);
  return refusal(configFor(problem, 64, { ndim, amrLevels: 0 }));
};

describe('a box about a black hole', () => {
  it('is refused when every cell lies inside the excised sphere (random test seed 60064: a torus’s box 0.5 across, about a hole of mass 1, ran to its end in one step)', () => {
    expect(refusalOf(0.5)).toMatch(/excised sphere/);
  });
  it('is taken when the box reaches past it', () => {
    expect(refusalOf(presetSpec('gr-torus-rz')!.domain!.box!)).toBeNull();
    expect(refusalOf(8)).toBeNull();
  });
});

describe('the faces of a box about a black hole', () => {
  it('must be open: a wall or a periodic face is refused (random test: a uniform field about a hole with walls, and seed 61091, piled gas up at the corners until it went non-finite)', () => {
    expect(refusalWith('gr-torus', [2, 1, 1], [1, 1, 1])).toMatch(/must be open/);
    expect(refusalWith('gr-torus', [0, 0, 0], [0, 0, 0])).toMatch(/must be open/);
    expect(refusalWith('gr-torus', [1, 3, 1], [3, 1, 1])).toBeNull();
  });
  it('takes the (R, z) axis, which is a wall of its own', () => {
    expect(refusalWith('gr-torus-rz', [2, 1, 0], [1, 1, 0])).toBeNull();
  });
});
