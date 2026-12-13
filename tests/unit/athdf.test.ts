import { describe, expect, it } from 'vitest';
import h5wasm from 'h5wasm/node';
import { readAthdf, sphericalGrid, writeAthdf, type H5 } from '../../src/io/athdf';
import { SnapshotSampler, VARIABLES, type Snapshot } from '../../src/io/snapshot';
import { restartFrom } from '../../src/io/capture';
import type { Problem } from '../../src/problems';

const h5 = h5wasm as unknown as H5;

/** Two root blocks along x; the second is refined once in the plane (a 2D mesh, 4-cell blocks). */
function sample(): Snapshot {
  const blocks = [
    [0, 0, 0, 0],
    [1, 2, 0, 0], [1, 3, 0, 0], [1, 2, 1, 0], [1, 3, 1, 0],
  ];
  const cells = 4 * 4;
  const data = Object.fromEntries(VARIABLES.map((v, q) => [v, Float32Array.from({ length: blocks.length * cells }, (_, i) => q * 1000 + i + 0.25)]));
  return {
    ndim: 2, rootSize: [8, 4, 1], blockSize: [4, 4, 1], lo: [-1, -0.5, -0.5], hi: [1, 0.5, 0.5],
    time: 1.5, steps: 42,
    levels: Int32Array.from(blocks.map((b) => b[0])),
    locations: Int32Array.from(blocks.flatMap((b) => b.slice(1))),
    data,
    meta: { program: 'shaderous', build: 'test', query: 'problem=sedov&dim=2&n=128', perturber: { pos: [1, 2, 3], vel: [4, 5, 6] } },
  };
}

describe('Athena++ HDF5 snapshots', () => {
  it('round-trips blocks, variables, grid and settings', async () => {
    const s = sample();
    const back = await readAthdf(await writeAthdf(s, h5), h5);
    expect(back.ndim).toBe(2);
    expect(back.rootSize).toEqual(s.rootSize);
    expect(back.blockSize).toEqual(s.blockSize);
    expect(back.lo).toEqual(s.lo);
    expect(back.hi).toEqual(s.hi);
    expect([back.time, back.steps]).toEqual([1.5, 42]);
    expect(Array.from(back.levels)).toEqual(Array.from(s.levels));
    expect(Array.from(back.locations)).toEqual(Array.from(s.locations));
    for (const v of VARIABLES) expect(Array.from(back.data[v]!)).toEqual(Array.from(s.data[v]!));
    expect(back.meta).toEqual(s.meta);
  });

  it('writes an axisymmetric run in cylindrical coordinates (R, phi, z) and reads it back', async () => {
    const cells = 4 * 4;
    const data = Object.fromEntries(VARIABLES.map((v, q) => [v, Float32Array.from({ length: 4 * cells }, (_, i) => q * 1000 + i + 0.25)]));
    const s: Snapshot = {
      ndim: 2, rootSize: [8, 8, 1], blockSize: [4, 4, 1], lo: [0, -0.5, -0.5], hi: [1, 0.5, 0.5], time: 1, steps: 3,
      levels: new Int32Array(4), locations: Int32Array.from([0, 0, 0, 1, 0, 0, 0, 1, 0, 1, 1, 0]), data, geometry: 'cylindrical',
    };
    const bytes = await writeAthdf(s, h5);
    const back = await readAthdf(bytes, h5);
    expect(back.geometry).toBe('cylindrical');
    expect([back.ndim, back.rootSize, back.blockSize, back.lo.slice(0, 2), back.hi.slice(0, 2)]).toEqual([2, [8, 8, 1], [4, 4, 1], [0, -0.5], [1, 0.5]]);
    expect(Array.from(back.locations)).toEqual(Array.from(s.locations));
    for (const v of VARIABLES) expect(Array.from(back.data[v]!)).toEqual(Array.from(s.data[v]!));
  });

  it('round-trips species as variables named after them', async () => {
    const s = sample();
    const n = s.levels.length * 16;
    s.data.he4 = Float32Array.from({ length: n }, (_, i) => i / n);
    s.data.c12 = Float32Array.from({ length: n }, (_, i) => 1 - i / n);
    const bytes = await writeAthdf(s, h5);
    const back = await readAthdf(bytes, h5);
    expect(Array.from(back.data.he4!)).toEqual(Array.from(s.data.he4));
    expect(Array.from(back.data.c12!)).toEqual(Array.from(s.data.c12));
    const sampler = new SnapshotSampler(back);
    // Root block, cell (1, 2) is cell 9 of block 0.
    expect(sampler.prim(0.1875, 0.625, 0, ['c12', 'he4']).X).toEqual([back.data.c12![9], back.data.he4![9]]);
    // A species the file lacks: none of them are read.
    expect(sampler.prim(0.1875, 0.625, 0, ['c12', 'o16']).X).toBeUndefined();
    (await h5.ready).FS.writeFile('species.athdf', bytes);
    const f = new h5wasm.File('species.athdf', 'r');
    expect(f.attrs.VariableNames.value).toEqual([...VARIABLES, 'he4', 'c12']);
    f.close();
    (await h5.ready).FS.unlink('species.athdf');
  });

  it('writes the layout other tools expect', async () => {
    const bytes = await writeAthdf(sample(), h5);
    (await h5.ready).FS.writeFile('check.athdf', bytes);
    const f = new h5wasm.File('check.athdf', 'r');
    expect((f.get('prim') as { shape: number[] }).shape).toEqual([6, 5, 1, 4, 4]);
    expect((f.get('x1f') as { shape: number[] }).shape).toEqual([5, 5]);
    expect((f.get('LogicalLocations') as { shape: number[] }).shape).toEqual([5, 3]);
    expect(f.attrs.DatasetNames.value).toEqual(['prim']);
    expect(f.attrs.VariableNames.value).toEqual([...VARIABLES]);
    expect(Array.from(f.attrs.NumVariables.value as Int32Array)).toEqual([6]);
    // The refined block at (2, 0) starts at x = 0 and its cells are 0.125 wide.
    const x1f = (f.get('x1f') as { value: Float32Array }).value;
    expect(Array.from(x1f.slice(5, 10))).toEqual([0, 0.125, 0.25, 0.375, 0.5]);
    f.close();
    (await h5.ready).FS.unlink('check.athdf');
  });

  it('writes a spherical run as spherical_polar, its radial faces logarithmic', async () => {
    const cells = 4 * 4;
    const data = Object.fromEntries(VARIABLES.map((v) => [v, new Float32Array(2 * cells).fill(1)]));
    const rat = Math.exp(Math.log(8) / 8);
    const s: Snapshot = {
      ndim: 2, rootSize: [8, 4, 1], blockSize: [4, 4, 1], lo: [1, 0, 0], hi: [8, Math.PI, 2 * Math.PI], time: 0, steps: 0,
      levels: new Int32Array(2), locations: Int32Array.from([0, 0, 0, 1, 0, 0]), data, geometry: 'spherical', x1rat: rat,
    };
    (await h5.ready).FS.writeFile('sph.athdf', await writeAthdf(s, h5));
    const f = new h5wasm.File('sph.athdf', 'r');
    expect(f.attrs.Coordinates.value).toBe('spherical_polar');
    expect(Array.from(f.attrs.RootGridX1.value as Float32Array)).toEqual(Array.from(Float32Array.from([1, 8, rat])));
    const x1f = (f.get('x1f') as { value: Float32Array }).value;
    // The second block's faces go on from the first's: r = rat^4 to rat^8 = 8.
    expect(x1f[5]).toBeCloseTo(rat ** 4, 5);
    expect(x1f[9]).toBeCloseTo(8, 5);
    const x2f = (f.get('x2f') as { value: Float32Array }).value;
    expect(x2f[4]).toBeCloseTo(Math.PI, 6);
    f.close();
    (await h5.ready).FS.unlink('sph.athdf');
  });

  /** A spherical (r, theta) mesh: four root blocks, the last refined once (2D, 4-cell blocks). */
  function spherical2d(x1rat: number): Snapshot {
    const blocks = [
      [0, 0, 0, 0], [0, 1, 0, 0], [0, 0, 1, 0],
      [1, 2, 2, 0], [1, 3, 2, 0], [1, 2, 3, 0], [1, 3, 3, 0],
    ];
    const cells = 16;
    const data = Object.fromEntries(VARIABLES.map((v, q) => [v, Float32Array.from({ length: blocks.length * cells }, (_, i) => q * 1000 + i + 0.5)]));
    return {
      ndim: 2, rootSize: [8, 8, 1], blockSize: [4, 4, 1], lo: [0.1, 0, 0], hi: [x1rat === 1 ? 1.1 : 0.1 * x1rat ** 8, Math.PI, 2 * Math.PI], time: 0.25, steps: 7,
      levels: Int32Array.from(blocks.map((b) => b[0])), locations: Int32Array.from(blocks.flatMap((b) => b.slice(1))), data, geometry: 'spherical', x1rat,
    };
  }

  for (const [name, rat] of [['uniform', 1], ['logarithmic', Math.exp(Math.log(10) / 8)]] as const) {
    it(`round-trips a spherical run on blocks, r ${name}`, async () => {
      const s = spherical2d(rat);
      const back = await readAthdf(await writeAthdf(s, h5), h5);
      expect(back.geometry).toBe('spherical');
      expect([back.ndim, back.rootSize, back.blockSize]).toEqual([2, [8, 8, 1], [4, 4, 1]]);
      expect(back.lo[0]).toBeCloseTo(s.lo[0], 6);
      expect(back.hi[0]).toBeCloseTo(s.hi[0], 5);
      expect([back.lo[1], back.lo[2], back.hi[1], back.hi[2]]).toEqual([0, 0, Math.PI, 2 * Math.PI]);
      expect(back.x1rat).toBeCloseTo(rat, 6);
      expect(Array.from(back.levels)).toEqual(Array.from(s.levels));
      expect(Array.from(back.locations)).toEqual(Array.from(s.locations));
      for (const v of VARIABLES) expect(Array.from(back.data[v]!)).toEqual(Array.from(s.data[v]!));
    });
  }

  it('writes a refined block’s radial faces as Athena++ does, on a logarithmic grid', async () => {
    const rat = Math.exp(Math.log(10) / 8);
    (await h5.ready).FS.writeFile('sphamr.athdf', await writeAthdf(spherical2d(rat), h5));
    const f = new h5wasm.File('sphamr.athdf', 'r');
    const x1f = (f.get('x1f') as { value: Float32Array }).value;
    // Block 3 is (2, 2) at level 1: its r runs over root cells 4 to 6, each split in two with ratio rat^(1/2).
    for (let i = 0; i <= 4; i++) expect(x1f[3 * 5 + i]).toBeCloseTo(0.1 * rat ** (4 + i / 2), 6);
    f.close();
    (await h5.ready).FS.unlink('sphamr.athdf');
  });

  it('round-trips a 3D spherical run, its poles cut out, on the uniform grid', async () => {
    const n = 4;
    const cut = (10 * Math.PI) / 180;
    const data = Object.fromEntries(VARIABLES.map((v, q) => [v, Float32Array.from({ length: n ** 3 }, (_, i) => q + i / 7)]));
    const s: Snapshot = {
      ndim: 3, rootSize: [n, n, n], blockSize: [n, n, n], lo: [0.2, cut, -Math.PI / 2], hi: [1.2, Math.PI - cut, Math.PI / 2], time: 0, steps: 0,
      levels: new Int32Array(1), locations: new Int32Array(3), data, geometry: 'spherical', x1rat: 1,
    };
    const back = await readAthdf(await writeAthdf(s, h5), h5);
    expect([back.geometry, back.ndim, back.x1rat]).toEqual(['spherical', 3, 1]);
    for (let a = 0; a < 3; a++) {
      expect(back.lo[a]).toBeCloseTo(s.lo[a], 6);
      expect(back.hi[a]).toBeCloseTo(s.hi[a], 6);
    }
    for (const v of VARIABLES) expect(Array.from(back.data[v]!)).toEqual(Array.from(s.data[v]!));
  });

  it('reads an Athena++ spherical_polar file: phi from 0, single-precision ratio', () => {
    const rat = Math.fround(Math.exp(Math.log(100) / 64));
    const g = sphericalGrid([64, 32, 1], [[1, 100, rat], [0, Math.fround(Math.PI), 1], [0, Math.fround(2 * Math.PI), 1]]);
    expect(g.lo).toEqual([1, 0, 0]);
    expect(g.hi).toEqual([100, Math.PI, 2 * Math.PI]);
    expect(g.x1rat).toBeCloseTo(Math.exp(Math.log(100) / 64), 12);
    // 3D over phi 0 to pi: taken as -pi/2 to pi/2.
    const g3 = sphericalGrid([16, 16, 16], [[1, 2, 1], [0.2, Math.PI - 0.2, 1], [0, Math.PI, 1]]);
    expect([g3.lo[1], g3.lo[2], g3.hi[2]]).toEqual([0.2, -Math.PI / 2, Math.PI / 2]);
  });

  it('refuses spherical grids a run cannot have', () => {
    const pole = [0, Math.PI, 1];
    const phi = [0, 2 * Math.PI, 1];
    expect(() => sphericalGrid([8, 8, 1], [[0, 1, 1], pole, phi])).toThrow(/above zero/);
    expect(() => sphericalGrid([8, 8, 1], [[1, 10, 1.5], pole, phi])).toThrow(/grow by/);
    expect(() => sphericalGrid([8, 8, 1], [[1, 2, 1], [0, Math.PI / 2, 1], phi])).toThrow(/pole to pole/);
    expect(() => sphericalGrid([8, 8, 8], [[1, 2, 1], [0.2, Math.PI - 0.3, 1], [0, Math.PI, 1]])).toThrow(/equal cones/);
    expect(() => sphericalGrid([8, 8, 8], [[1, 2, 1], [0.2, Math.PI - 0.2, 1], [0, 2 * Math.PI, 1]])).toThrow(/half a turn/);
  });

  it('samples the finest block that covers a point', async () => {
    const s = new SnapshotSampler(sample());
    expect(s.level(0.1, 0.5, 0.5)).toBe(0);
    expect(s.level(0.9, 0.9, 0.5)).toBe(1);
    // Root block, cell (1, 2): fractions 0.5 * (1.5 / 4), (2.5 / 4).
    expect(s.prim(0.1875, 0.625, 0).rho).toBe(2 * 4 + 1 + 0.25);
    // Refined block 3 at (2, 1): its cell (0, 0) sits at fractions (0.5 + 1/32, 0.5 + 1/16).
    expect(s.prim(0.5 + 1 / 32, 0.5 + 1 / 16, 0).rho).toBe(3 * 16 + 0.25);
  });

  it('reads back compressed files, which are smaller', async () => {
    const s = sample();
    // Mostly uniform data, as a quiet region of a run would be.
    for (const v of VARIABLES) s.data[v]!.fill(1.5, 16);
    const plain = await writeAthdf(s, h5);
    const packed = await writeAthdf(s, h5, 1);
    expect(packed.length).toBeLessThan(plain.length);
    const back = await readAthdf(packed, h5);
    for (const v of VARIABLES) expect(Array.from(back.data[v]!)).toEqual(Array.from(s.data[v]!));
  });

  it('writes particles compressed, and reads them back', async () => {
    const s = sample();
    const n = 70000;
    s.particles = {
      pos: Float32Array.from({ length: 3 * n }, (_, i) => (i % 97) / 97 - 0.5),
      vel: Float32Array.from({ length: 3 * n }, (_, i) => i % 13),
      mass: new Float32Array(n).fill(0.5),
      flags: Uint32Array.from({ length: n }, (_, i) => (i % 3 === 0 ? 32 : 0)),
    };
    const back = await readAthdf(await writeAthdf(s, h5, 1), h5);
    expect(back.particles!.mass.length).toBe(n);
    expect(Array.from(back.particles!.pos.subarray(0, 300))).toEqual(Array.from(s.particles.pos.subarray(0, 300)));
    expect(back.particles!.vel[3 * n - 1]).toBe(s.particles.vel[3 * n - 1]);
    expect(Array.from(back.particles!.flags.subarray(0, 9))).toEqual([32, 0, 0, 32, 0, 0, 32, 0, 0]);
  });

  it('keeps an evolving metric’s run, compressed or not', async () => {
    for (const gzip of [0, 1]) {
      const s = sample();
      const perBlock = 24 * 8;
      const leaves = [[1, 0, 0, 0], [1, 1, 0, 0], [0, 1, 0, 0]];
      s.spacetime = {
        levels: Int32Array.from(leaves.map((l) => l[0])),
        locations: Int32Array.from(leaves.flatMap((l) => l.slice(1))),
        perBlock,
        fields: Float32Array.from({ length: leaves.length * perBlock }, (_, i) => Math.sin(i)),
        info: { t: 1.5, holes: [[1, 0, 0]], wave: { t: [0, 0.5], psi: [[[1, 2]], [[3, 4]]] } },
      };
      const back = await readAthdf(await writeAthdf(s, h5, gzip), h5);
      expect(Array.from(back.spacetime!.levels)).toEqual([1, 1, 0]);
      expect(Array.from(back.spacetime!.locations)).toEqual(Array.from(s.spacetime.locations));
      expect(back.spacetime!.perBlock).toBe(perBlock);
      expect(Array.from(back.spacetime!.fields)).toEqual(Array.from(s.spacetime.fields));
      expect(back.spacetime!.info).toEqual(s.spacetime.info);
    }
    expect((await readAthdf(await writeAthdf(sample(), h5), h5)).spacetime).toBeUndefined();
  });

  it('keeps a fuzzy dark matter wavefunction, compressed or not', async () => {
    for (const gzip of [0, 1]) {
      const n = 4;
      const cells = n ** 3;
      const data = Object.fromEntries(VARIABLES.map((v, q) => [v, Float32Array.from({ length: cells }, (_, i) => q * 100 + i + 0.5)]));
      const quantum = Float32Array.from({ length: 2 * cells }, (_, i) => Math.cos(0.3 * i));
      const s: Snapshot = {
        ndim: 3, rootSize: [n, n, n], blockSize: [n, n, n], lo: [-5, -5, -5], hi: [5, 5, 5],
        time: 0.25, steps: 12, levels: new Int32Array(1), locations: new Int32Array(3), data, quantum,
      };
      const back = await readAthdf(await writeAthdf(s, h5, gzip), h5);
      expect(Array.from(back.quantum!)).toEqual(Array.from(quantum));
    }
    expect((await readAthdf(await writeAthdf(sample(), h5), h5)).quantum).toBeUndefined();
  });

  it('rejects files that are not snapshots', async () => {
    await expect(readAthdf(new Uint8Array([1, 2, 3, 4]), h5)).rejects.toThrow(/not an HDF5 file/);
  });
});

describe('restarting a spherical run from a file', () => {
  const snap = (): Snapshot => {
    const n = 8;
    const rho = Float32Array.from({ length: n * n }, (_, c) => (c % n) + 100 * Math.floor(c / n));
    const data = Object.fromEntries(VARIABLES.map((v) => [v, v === 'rho' ? rho : new Float32Array(n * n).fill(1)]));
    return { ndim: 2, rootSize: [n, n, 1], blockSize: [n, n, 1], lo: [0.1, 0, 0], hi: [1.1, Math.PI, 2 * Math.PI], time: 0.5, steps: 3, levels: new Int32Array(1), locations: new Int32Array(3), data, geometry: 'spherical', x1rat: 1 };
  };
  const problem = (over: Partial<Problem> = {}) => ({ box: 1, geometry: 'spherical', sphere: { rMin: 0.1 }, init: () => () => ({ rho: 1, p: 1, vx: 0, vy: 0, vz: 0 }), ...over }) as unknown as Problem;

  it('gives each cell the file’s at its (r, theta), and the mesh the file’s levels at code positions', async () => {
    const s = snap();
    // Blocks: the upper half in theta refined once (4-cell blocks at level 1).
    s.blockSize = [4, 4, 1];
    s.levels = Int32Array.from([0, 0, 1, 1, 1, 1, 1, 1, 1, 1]);
    s.locations = Int32Array.from([0, 0, 0, 1, 0, 0, ...[0, 1, 2, 3].flatMap((i) => [i, 2, 0, i, 3, 0])]);
    for (const v of VARIABLES) s.data[v] = new Float32Array(10 * 16).fill(1);
    // Block 0's cell (1, 2) and block 2's (level 1, at (0, 2)) cell (3, 1).
    s.data.rho![2 * 4 + 1] = 7;
    s.data.rho![2 * 16 + 1 * 4 + 3] = 9;
    for (const log of [false, true]) {
      s.x1rat = log ? Math.exp(Math.log(11) / 8) : 1;
      const back = await readAthdf(await writeAthdf(s, h5), h5);
      const r = (f: number) => (log ? 0.1 * 11 ** f : 0.1 + f);
      const cfg = restartFrom(back, problem({ sphere: { rMin: 0.1, log } } as Partial<Problem>), true, 8);
      const init = cfg.problem.init(8, {} as never, 2, {} as never);
      expect(init(r(1.5 / 8), (2.5 / 8) * Math.PI, 0).rho).toBe(7);
      expect(init(r(3.5 / 16), (9.5 / 16) * Math.PI, 0).rho).toBe(9);
      // The mesh: code x from r_min over the box, code y from 0 over it.
      expect(cfg.restart!.levelAt!(0.1 + 0.3, 0.2, 0)).toBe(0);
      expect(cfg.restart!.levelAt!(0.1 + 0.3, 0.7, 0)).toBe(1);
    }
  });

  it('refuses a run whose grid is not the file’s', async () => {
    const back = await readAthdf(await writeAthdf(snap(), h5), h5);
    expect(() => restartFrom(back, problem({ sphere: { rMin: 0.2 } } as Partial<Problem>), false, 8)).toThrow(/r runs from/);
    expect(() => restartFrom(back, problem({ sphere: { rMin: 0.1, log: true } } as Partial<Problem>), false, 8)).toThrow(/uniformly/);
    expect(() => restartFrom(back, problem({ geometry: undefined }), false, 8)).toThrow(/spherical setup/);
  });
});
