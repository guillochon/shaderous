import { describe, expect, it } from 'vitest';
import h5wasm from 'h5wasm/node';
import { readAthdf, writeAthdf, type H5 } from '../../src/io/athdf';
import { SnapshotSampler, VARIABLES, type Snapshot } from '../../src/io/snapshot';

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

  it('rejects files that are not snapshots', async () => {
    await expect(readAthdf(new Uint8Array([1, 2, 3, 4]), h5)).rejects.toThrow(/not an HDF5 file/);
  });
});
