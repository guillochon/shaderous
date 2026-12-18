// The D-dimensional solver's CPU side (src/hyper/): the grid's shape and buffer packing, the
// passes' generated WGSL, the setup document's domain.hyper, its initial states, and what such a
// run turns away. Its GPU checks are the validation tests hyper-vs-sim and hyper-higher.
import { describe, expect, it } from 'vitest';
import { groups2, hyperCode, hyperGrid, packing, predFields, stateFields } from '../../src/hyper/gen';
import { hyperOfSetup, shellModes } from '../../src/hyper/init';
import { gridSize, hyperBytes, hyperDims, hyperSides, hyperUnsupported, setSpecDims, specDims } from '../../src/hyper/shape';
import { readSetup, formatSetup } from '../../src/setup/codec';
import { compileSetup } from '../../src/setup/compile';
import { emptySetup, type SetupSpec } from '../../src/setup/spec';
import { assembleCode } from '../../src/gpu/shaders';
import { configFor, refusal } from '../../src/sim';

const box4 = (over: Partial<SetupSpec> = {}): SetupSpec => ({
  ...emptySetup(),
  domain: { ndim: 3, n: 16, box: 1, hyper: { dims: 4, nw: 8, init: { kind: 'modes', amp: 0.5, seed: 2 } } },
  physics: { eos: 'barotropic', eosParams: { gamma: 1, K: 1 } },
  ...over,
});

describe('the grid', () => {
  it('lays out x fastest, n along x, y, z and nw past them', () => {
    const { problem } = compileSetup(box4());
    const cfg = configFor(problem, 16, { ndim: 3 });
    expect(hyperSides(cfg)).toEqual([16, 16, 16, 8]);
    expect(hyperDims(cfg)).toEqual([16, 16, 16]);
    const g = hyperGrid([16, 16, 16, 8]);
    expect(g.strides).toEqual([1, 16, 256, 4096]);
    expect(g.cells).toBe(32768);
  });

  it('packs the fields into as few buffers as a binding holds', () => {
    // rho and four momenta of 64^4 cells: 4 fields of 67 MB to a 256 MB binding.
    const p = packing(stateFields(4), 64 ** 4, 2 ** 28);
    expect(p.perBuffer).toBe(4);
    expect(p.buffers).toBe(2);
    expect(packing(predFields(4), 64 ** 4, 2 ** 31).buffers).toBe(1);
  });

  it('splits a dispatch over two dimensions past 65535 workgroups', () => {
    expect(groups2(100)).toEqual([100, 1]);
    const [x, y] = groups2(200000);
    expect(x).toBeLessThanOrEqual(65535);
    expect(x * y).toBeGreaterThanOrEqual(200000);
  });
});

describe('the generated passes', () => {
  for (const D of [1, 2, 3, 4, 5, 6]) {
    it(`assemble for ${D} dimensions, with no array indexed at run time`, () => {
      const sides = [...Array(D).keys()].map(() => 8);
      const g = hyperGrid(sides);
      const code = hyperCode(g, packing(stateFields(D), g.cells, 2 ** 28), packing(predFields(D), g.cells, 2 ** 28), [8, D > 1 ? 8 : 1, D > 2 ? 8 : 1]);
      for (const [name, src] of Object.entries(code)) {
        const out = assembleCode(src, { eos: 'eos/barotropic.wgsl', limiter: 'hydro/limiters/koren.wgsl' });
        expect(out, name).toMatch(/@compute/);
        // (Local arrays of the passes' own: none, the lanes are named.)
        expect(out, name).not.toMatch(/var\s+\w+\s*:\s*array</);
      }
    });
  }
});

describe('the setup document', () => {
  it('round-trips domain.hyper and compiles it to Problem.hyper', () => {
    const spec = box4();
    expect(readSetup(formatSetup(spec)).spec).toEqual(spec);
    const h = compileSetup(spec).problem.hyper!;
    expect(h.dims).toBe(4);
    expect(h.nw).toBe(8);
    const at = h.init!({});
    const w = at([0.1, -0.2, 0.3, 0.05]);
    expect(w.rho).toBe(1);
    expect(w.v).toHaveLength(4);
  });

  it('runs where stage 1 can, and turns away what it cannot yet', () => {
    const ok = configFor(compileSetup(box4()).problem, 16, { ndim: 3 });
    expect(refusal(ok)).toBeNull();
    const ideal = configFor(compileSetup(box4({ physics: { eos: 'ideal' } })).problem, 16, { ndim: 3 });
    expect(hyperUnsupported(ideal)).toMatch(/barotropic/);
    expect(refusal(ideal)).not.toBeNull();
    const amr = configFor(compileSetup(box4()).problem, 16, { ndim: 3, amrLevels: 2 });
    expect(hyperUnsupported(amr)).toMatch(/adaptive/);
    const seven = configFor({ ...compileSetup(box4()).problem, hyper: { dims: 7 } }, 8, { ndim: 3 });
    expect(hyperUnsupported(seven)).toMatch(/1 to 6/);
  });
});

describe('the initial states', () => {
  it('draws distinct shell wavevectors, one of each pair', () => {
    let seed = 0.3;
    const rand = () => (seed = (seed * 9301 + 0.49297) % 1);
    const modes = shellModes(4, 1, 2, 50, rand);
    const keys = modes.map((k) => k.join());
    expect(new Set(keys).size).toBe(modes.length);
    for (const k of modes) {
      const k2 = k.reduce((s, x) => s + x * x, 0);
      expect(k2).toBeGreaterThanOrEqual(1);
      expect(k2).toBeLessThanOrEqual(4);
      expect(keys).not.toContain(k.map((x) => -x).join());
    }
  });

  it('gives the random modes the rms Mach number asked for, with no divergence', () => {
    const D = 4;
    const n = 12;
    const at = hyperOfSetup({ dims: D, init: { kind: 'modes', amp: 0.7, count: 10, seed: 5 } }, { rho0: 1, cs: 2, box: 1 }).init!({});
    let v2 = 0;
    let div = 0;
    let cells = 0;
    const h = 1e-4;
    const x = new Array<number>(D).fill(0);
    const visit = (a: number) => {
      if (a === D) {
        const v = at(x).v;
        v2 += v.reduce((s, c) => s + c * c, 0);
        // The divergence, by centered differences.
        let d = 0;
        for (let i = 0; i < D; i++) {
          const [p, m] = [[...x], [...x]];
          p[i] += h;
          m[i] -= h;
          d += (at(p).v[i] - at(m).v[i]) / (2 * h);
        }
        div = Math.max(div, Math.abs(d));
        cells++;
        return;
      }
      for (let i = 0; i < n; i++) {
        x[a] = (i + 0.5) / n - 0.5;
        visit(a + 1);
      }
    };
    visit(0);
    expect(Math.sqrt(v2 / cells) / 2).toBeCloseTo(0.7, 6);
    expect(div).toBeLessThan(1e-6);
  });
});

describe('the page\'s words for the box', () => {
  it('writes its size with its own exponent', () => {
    expect(gridSize(64, 4)).toBe('64⁴');
    expect(gridSize(32, 6, 32)).toBe('32⁶');
    expect(gridSize(64, 4, 32)).toBe('64³ × 32');
    expect(gridSize(64, 5, 16)).toBe('64³ × 16²');
  });

  it('counts its memory as SimN allocates it', () => {
    // 64^4, D = 4: the state (5 fields) twice and the half step (7 fields).
    expect(hyperBytes(4, 64 ** 4)).toBe(4 * 64 ** 4 * 17);
  });

  it('moves a document between the usual grid and a box past three dimensions', () => {
    const s = box4();
    expect(specDims(s)).toBe(4);
    setSpecDims(s, 6);
    expect(s.domain!.hyper).toMatchObject({ dims: 6, nw: 8 });
    expect(s.domain!.ndim).toBe(3);
    setSpecDims(s, 2);
    expect(s.domain!.hyper).toBeUndefined();
    expect(specDims(s)).toBe(2);
    const plain: SetupSpec = { ...emptySetup(), domain: { ndim: 3, amr: 2, bc: { lo: [1, 1, 1], hi: [1, 1, 1] } } };
    setSpecDims(plain, 4);
    // (No refinement, and the faces left to the box's own default, periodic.)
    expect(plain.domain).toEqual({ ndim: 3, hyper: { dims: 4 } });
    expect(compileSetup({ ...plain, physics: { eos: 'barotropic' } }).problem.bcLo).toEqual([0, 0, 0]);
  });
});
