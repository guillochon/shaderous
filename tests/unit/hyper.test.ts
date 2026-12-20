// The D-dimensional solver's CPU side (src/hyper/): the grid's shape and buffer packing, the
// passes' generated WGSL, the setup document's domain.hyper, its initial states, and what such a
// run turns away, and its driving. Its GPU checks are the validation tests hyper-vs-sim,
// hyper-higher and hyper-driving.
import { describe, expect, it } from 'vitest';
import { groups2, hyperCode, hyperGrid, packing, predFields, stateFields } from '../../src/hyper/gen';
import { hyperOfSetup, shellModes } from '../../src/hyper/init';
import { hyperBounds } from '../../src/hyper/sim_n';
import { flows as rtFlows } from '../../src/setup/parts/flows/rayleigh_taylor';
import { flows } from '../../src/setup/parts/flows/kelvin_helmholtz';
import { gridSize, hyperBytes, hyperDims, hyperSides, hyperStore, hyperUnsupported, setSpecDims, specDims } from '../../src/hyper/shape';
import { fromHalfBits, roundHalf, toHalfBits } from '../../src/hyper/half';
import { readSetup, formatSetup } from '../../src/setup/codec';
import { compileSetup } from '../../src/setup/compile';
import { emptySetup, type SetupSpec } from '../../src/setup/spec';
import { assembleCode } from '../../src/gpu/shaders';
import { configFor, refusal } from '../../src/sim';
import { driveModes, packDrive, type DriveParams } from '../../src/hydro/drive';
import { HYPER_DRIVE_MODES, hyperDriveModes, hyperProject, packHyperDrive } from '../../src/hyper/drive';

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
  for (const D of [1, 2, 3, 4, 5, 6]) for (const energy of [false, true]) for (const half of [false, true]) {
    it(`assemble for ${D} dimensions, ${energy ? 'an ideal' : 'a barotropic'} gas at ${half ? 'f16' : 'f32'}, with no array indexed at run time`, () => {
      const sides = [...Array(D).keys()].map(() => 8);
      const g = hyperGrid(sides);
      const bytes = half ? 2 : 4;
      const code = hyperCode(g, packing(stateFields(D, energy), g.cells, 2 ** 28, bytes), packing(predFields(D, energy), g.cells, 2 ** 28, bytes), [8, D > 1 ? 8 : 1, D > 2 ? 8 : 1], { energy, half });
      for (const [name, src] of Object.entries(code)) {
        // (The hypervolume only past three dimensions.)
        if (name === 'project' && D <= 3) {
          expect(src).toBe('');
          continue;
        }
        const out = assembleCode(src, { eos: energy ? 'eos/ideal.wgsl' : 'eos/barotropic.wgsl', limiter: 'hydro/limiters/koren.wgsl' });
        // (Half precision: the passes over the state enable f16, first.)
        if (half && name !== 'reduce' && name !== 'drive') expect(out.replace(/^\s*\/\/.*\n/gm, '').trimStart(), name).toMatch(/^enable f16;/);
        expect(out, name).toMatch(/@compute/);
        // (Local arrays of the passes' own: none, the lanes are named.)
        expect(out, name).not.toMatch(/var\s+\w+\s*:\s*array</);
      }
    });
  }
});

describe('the passes with faces, obstacles and a field', () => {
  const obstacles = [
    { shape: 'ball' as const, center: [0.1, -0.2], radius: 0.15 },
    { shape: 'ball' as const, radius: 0.1, axes: [0, 2] },
    { shape: 'box' as const, min: [null, -0.3], max: [0.2, null] },
    { shape: 'torus' as const, center: [0.1], radius: 0.2, tube: 0.05, axes: [0, 1] as [number, number], radius2: 0.15, axes2: [2, 3] as [number, number] },
  ];
  for (const D of [2, 3, 4, 5]) for (const energy of [false, true]) {
    it(`assemble for ${D} dimensions, ${energy ? 'an ideal' : 'a barotropic'} gas, every face kind, obstacles and gravity`, () => {
      const sides = [...Array(D).keys()].map(() => 8);
      const g = hyperGrid(sides);
      const lo = [...Array(D).keys()].map((a) => [1, 2, 4, 3, 0][a % 5]);
      const hi = lo.map((k, a) => (k === 0 ? 0 : [2, 3, 1, 4][a % 4]));
      const bounds = { lo, hi, obstacles, dx: 1 / 8, gravity: true, painted: true };
      const code = hyperCode(g, packing(stateFields(D, energy), g.cells, 2 ** 28, 4), packing(predFields(D, energy), g.cells, 2 ** 28, 4), [8, D > 1 ? 8 : 1, D > 2 ? 8 : 1], { energy, half: false }, bounds);
      for (const [name, src] of Object.entries(code)) {
        // (The hypervolume only past three dimensions.)
        if (name === 'project' && D <= 3) {
          expect(src).toBe('');
          continue;
        }
        const out = assembleCode(src, { eos: energy ? 'eos/ideal.wgsl' : 'eos/barotropic.wgsl', limiter: 'hydro/limiters/koren.wgsl' });
        expect(out, name).toMatch(/@compute/);
        expect(out, name).not.toMatch(/var\s+\w+\s*:\s*array</);
      }
      expect(code.update).toMatch(/P\.gext/);
      expect(code.update).toMatch(/solid_c/);
      expect(code.update).toMatch(/painted_u/);
      expect(code.brush).toMatch(/atomicOr/);
      expect(code.tracers).toMatch(/gas_vel/);
      if (D > 3) expect(code.project).toMatch(/peak_of/);
    });
  }

  it('turns away a periodic face paired with another kind, and a face it does not have', () => {
    const g = hyperGrid([8, 8, 8, 8]);
    const make = (lo: number[], hi: number[]) => () => hyperCode(g, packing(stateFields(4, true), g.cells, 2 ** 28, 4), packing(predFields(4, true), g.cells, 2 ** 28, 4), [8, 8, 8], { energy: true, half: false }, { lo, hi, obstacles: [], dx: 1 / 8, gravity: false });
    expect(make([0, 0, 0, 0], [0, 0, 0, 2])).toThrow();
    expect(make([0, 0, 0, 5], [0, 0, 0, 5])).toThrow();
    expect(make([0, 0, 0, 2], [0, 0, 0, 4])).not.toThrow();
  });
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

  it('round-trips the faces past z and the obstacles, and hands them and the field to the solver', () => {
    const spec = box4({
      domain: { ndim: 3, n: 16, box: 1, bc: { lo: [0, 0, 2], hi: [0, 0, 2] } as never, hyper: { dims: 5, bc: { lo: [1, 0], hi: [4, 0] }, obstacles: [{ shape: 'ball', center: [0.1], radius: 0.2, axes: [0, 1, 3] }, { shape: 'box', min: [null, null, null, 0] }] } },
      physics: { eos: 'ideal', gravity: 'off', gext: { down: 0.5 } },
    });
    const back = readSetup(formatSetup(spec));
    expect(back.report.error).toBeUndefined();
    expect(back.spec!.domain!.hyper).toEqual(spec.domain!.hyper);
    const { problem } = compileSetup(spec);
    expect(problem.hyper!.bc).toEqual({ lo: [1, 0], hi: [4, 0] });
    expect(problem.hyper!.obstacles).toHaveLength(2);
    const cfg = configFor(problem, 16, { ndim: 3, eos: 'ideal' });
    expect(hyperUnsupported(cfg)).toBeNull();
    const b = hyperBounds(cfg);
    expect(b.lo).toEqual([0, 0, 2, 1, 0]);
    expect(b.hi).toEqual([0, 0, 2, 4, 0]);
    expect(b.gravity).toBe(true);
    expect(b.dx).toBe(1 / 16);
  });

  it('turns away a periodic face paired with a wall, a moving wall and too many obstacles', () => {
    const at = (h: object) => configFor({ ...compileSetup(box4()).problem, hyper: { dims: 4, ...h } }, 16, { ndim: 3 });
    expect(hyperUnsupported(at({ bc: { lo: [2], hi: [2] } }))).toBeNull();
    expect(hyperUnsupported(at({ bc: { lo: [0], hi: [2] } }))).toMatch(/periodic/);
    expect(hyperUnsupported(at({ bc: { lo: [5], hi: [5] } }))).not.toBeNull();
    const ball = { shape: 'ball', radius: 0.1 };
    expect(hyperUnsupported(at({ obstacles: Array(8).fill(ball) }))).toBeNull();
    expect(hyperUnsupported(at({ obstacles: Array(9).fill(ball) }))).not.toBeNull();
  });

  it('runs a barotropic or ideal gas, and turns away what it cannot', () => {
    const ok = configFor(compileSetup(box4()).problem, 16, { ndim: 3 });
    expect(refusal(ok)).toBeNull();
    const ideal = configFor(compileSetup(box4({ physics: { eos: 'ideal' } })).problem, 16, { ndim: 3, eos: 'ideal' });
    expect(hyperUnsupported(ideal)).toBeNull();
    expect(hyperStore(ideal)).toEqual({ energy: true, half: false, hll: false });
    const liquid = configFor(compileSetup(box4()).problem, 16, { ndim: 3, eos: 'liquid' });
    expect(hyperUnsupported(liquid)).toMatch(/ideal gas only/);
    // Half precision: an even number of cells along x.
    const half = (n: number) => configFor({ ...compileSetup(box4()).problem, hyper: { dims: 4, precision: 'f16' } }, n, { ndim: 3 });
    expect(hyperUnsupported(half(16))).toBeNull();
    expect(hyperStore(half(16)).half).toBe(true);
    expect(hyperUnsupported(half(15))).toMatch(/even/);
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
    const at = hyperOfSetup({ dims: D, init: { kind: 'modes', amp: 0.7, count: 10, seed: 5 } }, { rho0: 1, p0: 1, cs: 2, box: 1 }).init!({});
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
  it('makes the shear layer at D = 3 the uniform grid\'s Kelvin-Helmholtz, cell for cell', () => {
    const flow = flows.find((f) => f.name === 'kelvin-helmholtz')!;
    const params = Object.fromEntries(Object.entries(flow.fields).map(([k, f]) => [k, f.default])) as never;
    const grid = flow.init!({} as never, params);
    const at = hyperOfSetup({ dims: 3, init: { kind: 'shear' } }, { rho0: 1, p0: 2.5, cs: 1, box: 1 }).init!({});
    for (const x of [[0.1, 0.24, -0.3], [-0.4, 0.26, 0.05], [0.33, -0.25, 0.45], [0, 0, 0], [0.2, -0.3, -0.1]]) {
      const g = grid(x[0], x[1], x[2]);
      const h = at(x);
      expect(h.rho).toBe(g.rho);
      expect(h.p).toBe(g.p);
      expect(h.v[0]).toBe(g.vx);
      expect(h.v[1]).toBeCloseTo(g.vy, 15);
      expect(h.v[2]).toBe(0);
    }
    // In 4D the kick varies along w as along z.
    const at4 = hyperOfSetup({ dims: 4, init: { kind: 'shear' } }, { rho0: 1, p0: 2.5, cs: 1, box: 1 }).init!({});
    const [a, b] = [at4([0.1, 0.25, 0, 0]).v[1], at4([0.1, 0.25, 0, 0.5]).v[1]];
    expect(b / a).toBeCloseTo(0.8 / 1.2, 12);
  });

  it('makes the layers at D = 3 the uniform grid\'s Rayleigh-Taylor, in hydrostatic balance in any number of dimensions', () => {
    const flow = rtFlows[0];
    const params = Object.fromEntries(Object.entries(flow.fields).map(([k, f]) => [k, f.default])) as never;
    const grid = flow.init!({ ndim: 3, spec: { physics: { gext: { down: 0.5 } } } } as never, params);
    const ctx = { rho0: 1, p0: 2.5, cs: 1, box: 1, g: [0, 0, -0.5] as [number, number, number] };
    const at = hyperOfSetup({ dims: 3, init: { kind: 'layers' } }, ctx).init!({});
    for (const x of [[0.1, 0.24, -0.3], [-0.4, 0.26, 0.05], [0.33, -0.25, 0.45], [0, 0, 0.01], [0.2, -0.3, -0.1]]) {
      const g = grid(x[0], x[1], x[2]);
      const h = at(x);
      expect(h.rho).toBe(g.rho);
      expect(h.p).toBeCloseTo(g.p, 14);
      expect(h.v[2]).toBeCloseTo(g.vz, 15);
    }
    for (const D of [4, 5]) {
      const atD = hyperOfSetup({ dims: D, init: { kind: 'layers' } }, ctx).init!({});
      const x = new Array(D).fill(0.13);
      const dz = 1e-6;
      const up = atD(x);
      const dn = atD(x.map((xi, a) => (a === 2 ? xi - dz : xi)));
      expect((up.p! - dn.p!) / dz).toBeCloseTo(-0.5 * 2, 6);
      // The seed varies along w as along x, and vanishes a quarter of the box from its peak.
      expect(atD(x.map((xi, a) => (a === 3 ? 0.25 : xi))).v[2]).toBeCloseTo(0, 15);
      const xw = x.map((xi, a) => (a === 0 ? 0.3 : xi));
      const wx = x.map((xi, a) => (a === 3 ? 0.3 : xi));
      expect(atD(wx).v[2]).toBeCloseTo(atD(xw).v[2], 15);
    }
  });

  it('makes two rippled slabs that close on each other along the chosen axis', () => {
    const ctx = { rho0: 1, p0: 0.7, cs: 1, box: 1 };
    for (const [D, axis] of [[4, 2], [4, 3], [3, 0]]) {
      const at = hyperOfSetup({ dims: D, init: { kind: 'branes', axis, amp: 0 } }, ctx).init!({});
      const x = (s: number) => new Array(D).fill(0.1).map((xi, a) => (a === axis ? s : xi));
      expect(at(x(-0.25))).toMatchObject({ rho: 10, p: 0.7 });
      expect(at(x(-0.25)).v[axis]).toBe(1);
      expect(at(x(0.25)).v[axis]).toBe(-1);
      expect(at(x(0)).rho).toBe(1);
      expect(at(x(0)).v.every((v) => v === 0)).toBe(true);
      // Every other component of a slab's velocity is zero.
      expect(at(x(0.25)).v.filter((_, a) => a !== axis).every((v) => v === 0)).toBe(true);
    }
    // The ripple moves the slabs' faces: the lower slab's middle is at -0.25 + amp * prod cos, the
    // upper one's shifted a quarter wavelength along x.
    const at = hyperOfSetup({ dims: 4, init: { kind: 'branes', axis: 2, amp: 0.04, width: 0.1 } }, ctx).init!({});
    expect(at([0, 0, -0.25 + 0.04 + 0.049, 0]).rho).toBe(10);
    expect(at([0, 0, -0.25 + 0.04 - 0.049, 0]).rho).toBe(10);
    expect(at([0, 0, -0.25 + 0.04 - 0.051, 0]).rho).toBe(1);
    expect(at([0, 0, 0.25 + 0.049, 0]).rho).toBe(10);
    expect(at([0, 0, 0.25 + 0.051, 0]).rho).toBe(1);
  });

  it('puts the blast\'s energy into the box in any number of dimensions, and makes the pulse a sound wave', () => {
    for (const D of [3, 4, 5]) {
      const n = 32;
      const ctx = { rho0: 1, p0: 1e-5, cs: Math.sqrt(1.4e-5), box: 1 };
      const at = hyperOfSetup({ dims: D, init: { kind: 'blast', energy: 1, sigma: 0.05 } }, ctx).init!({});
      // The heat over the cells near the centre (the Gaussian is gone by 4 sigma), over gamma - 1.
      const m = Math.ceil(0.2 * n);
      let heat = 0;
      const x = new Array<number>(D);
      const visit = (a: number) => {
        if (a === D) return void (heat += (at(x).p! - 1e-5) / 0.4 / n ** D);
        for (let i = -m; i < m; i++) {
          x[a] = (i + 0.5) / n;
          visit(a + 1);
        }
      };
      visit(0);
      expect(heat).toBeCloseTo(1, 4);
    }
    const pulse = hyperOfSetup({ dims: 4, init: { kind: 'pulse', amp: 0.01, sigma: 0.04 } }, { rho0: 2, p0: 3, cs: 1.5, box: 1 }).init!({});
    for (const x of [[0, 0, 0, 0], [0.03, -0.02, 0.01, 0.05], [0.3, 0.1, 0, 0]]) {
      const s = pulse(x);
      expect(s.p! - 3).toBeCloseTo(1.5 ** 2 * (s.rho - 2), 12);
      expect(s.v).toEqual([0, 0, 0, 0]);
    }
    expect(pulse([0, 0, 0, 0]).rho).toBeCloseTo(2.02, 12);
  });

  it('sets shock tubes along the diagonal, the two states meeting where the sum of the coordinates is 0 and 1/2', () => {
    const at = hyperOfSetup({ dims: 4, init: { kind: 'tube' } }, { rho0: 1, p0: 1, cs: 1, box: 1 }).init!({});
    expect(at([0.1, 0.1, 0.1, 0.1]).rho).toBe(1); // s = 0.4
    expect(at([0.2, 0.2, 0.1, 0.1]).rho).toBe(0.125); // s = 0.6
    expect(at([-0.3, 0.1, 0.05, 0.1]).rho).toBe(0.125); // s = -0.05: 0.95
    expect(at([0.125, 0.125, 0.125, 0.125]).rho).toBeCloseTo(0.5625, 12); // on the tube at 1/2
    expect(at([0.125, 0.125, 0.125, 0.125]).p).toBeCloseTo(0.55, 12);
    expect(at([0.2, 0.2, 0.1, 0.1]).v).toEqual([0, 0, 0, 0]);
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
    // 64^4, D = 4, barotropic: the state (5 fields) twice and the half step (rho, v, flags: 6).
    expect(hyperBytes(4, 64 ** 4)).toBe(4 * 64 ** 4 * 16);
    // An ideal gas: the energy in both (6 fields twice, 7).
    expect(hyperBytes(4, 64 ** 4, { energy: true, half: false })).toBe(4 * 64 ** 4 * 19);
    // 128^4 at half precision: 8 GiB isothermal, 9.5 GiB adiabatic.
    expect(hyperBytes(4, 128 ** 4, { energy: false, half: true }) / 2 ** 30).toBe(8);
    expect(hyperBytes(4, 128 ** 4, { energy: true, half: true }) / 2 ** 30).toBe(9.5);
  });

  it('rounds values to half precision and back', () => {
    const v = new Float32Array([0, 1, -2.5, 1 / 3, 65504, 1e5, 6e-8, 1e-9, 1.0009765625, 1.00048828125]);
    const back = fromHalfBits(toHalfBits(v));
    expect([...back]).toEqual([0, 1, -2.5, 0.333251953125, 65504, Infinity, 2 ** -24, 0, 1.0009765625, 1]);
    // (Ties to even: 1 + 2^-11 is halfway between 1 and 1 + 2^-10, and rounds to 1.)
    expect(roundHalf(1 + 3 * 2 ** -11)).toBe(1 + 2 ** -9);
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

describe('the driving in D dimensions', () => {
  const drive = (over: Partial<DriveParams> = {}): DriveParams => ({ accel: 2, tau: 0.5, kMin: 1, kMax: 2, zeta: 1, seed: 3, ...over });

  it('has the 3D driving\'s modes and first amplitudes in three dimensions', () => {
    expect(hyperDriveModes(3, 1, 2)).toEqual(driveModes(3, 1, 2));
    for (const zeta of [1, 0.5, 0]) {
      const a = new Float32Array(packDrive(drive({ zeta }), 3, 1));
      const b = new Float32Array(packHyperDrive(drive({ zeta }), [1, 1, 1]));
      expect(new Uint32Array(b.buffer)[0]).toBe(16);
      for (let m = 0; m < 16; m++) {
        for (const part of [0, 1, 2]) for (let c = 0; c < 3; c++) expect(b[8 + 24 * m + 8 * part + c]).toBe(a[8 + 12 * m + 4 * part + c]);
      }
    }
  });

  it('lists one of each pair of the band, shortest first, at most the cap', () => {
    const counts = [4, 5, 6].map((D) => hyperDriveModes(D, 1, 2).length);
    // (|n|^2 = 1, 2, 3, 4 in 4D: 8 + 24 + 32 + 24 vectors, half of them; in 5D 10 + 40 + 80 + 90.)
    expect(counts).toEqual([44, 110, 242]);
    const six = hyperDriveModes(6, 1, 2);
    const keys = new Set(six.map((n) => n.join()));
    expect(keys.size).toBe(six.length);
    for (const n of six) {
      expect(keys.has(n.map((c) => -c).join())).toBe(false);
      const r = Math.hypot(...n);
      expect(r >= 1 && r <= 2).toBe(true);
    }
    expect(hyperDriveModes(6, 1, 3)).toHaveLength(HYPER_DRIVE_MODES);
  });

  it('draws amplitudes across k when solenoidal, along it when compressive', () => {
    const D = 5;
    for (const zeta of [1, 0]) {
      const f = new Float32Array(packHyperDrive(drive({ zeta }), new Array(D).fill(1)));
      const n = new Uint32Array(f.buffer)[0];
      expect(n).toBe(110);
      for (let m = 0; m < n; m++) {
        const k = [...f.subarray(8 + 24 * m, 8 + 24 * m + D)];
        for (const part of [1, 2]) {
          const a = [...f.subarray(8 + 24 * m + 8 * part, 8 + 24 * m + 8 * part + D)];
          const dot = a.reduce((s, c, i) => s + c * k[i], 0) / Math.hypot(...k);
          const size = Math.hypot(...a);
          if (zeta === 1) expect(Math.abs(dot)).toBeLessThan(1e-5 * (size + 1));
          else expect(Math.abs(Math.abs(dot) - size)).toBeLessThan(1e-5 * (size + 1));
        }
      }
    }
    expect(hyperProject([1, 2, 3, 4], [1, 0, 0, 0], 0.5)).toEqual([0.5, 1, 1.5, 2]);
  });

  it('is run, not turned away, in four dimensions', () => {
    const c = configFor(compileSetup(box4({ physics: { eos: 'barotropic', driving: { accel: 2, tau: 0.5, kMin: 1, kMax: 2, zeta: 1, seed: 1 } } })).problem, 16, { ndim: 3 });
    expect(c.driving.accel).toBe(2);
    expect(refusal(c)).toBeNull();
  });
});
