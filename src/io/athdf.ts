// Snapshots as HDF5 files in the layout Athena++ writes (.athdf), which yt, VisIt and others
// read: https://github.com/PrincetonUniversity/athena/wiki/HDF5-Format
//
//   root attributes  NumCycles, Time, Coordinates, RootGridX1..3 (min, max, ratio),
//                    RootGridSize, NumMeshBlocks, MeshBlockSize, MaxLevel,
//                    NumVariables, DatasetNames, VariableNames
//   Levels           int32  [blocks]
//   LogicalLocations int64  [blocks, 3]     position at the block's own level
//   x1f, x2f, x3f    float32 [blocks, n+1]  cell faces;   x1v, x2v, x3v  [blocks, n]  centers
//   prim             float32 [variables, blocks, nx3, nx2, nx1]
//
// A uniform grid is one block. The passive scalar is the variable "r0" of "prim", and each
// species' mass fraction the variable named after the species ("he4", "c12"). Files this
// program writes also carry a "Shaderous" attribute (JSON) with the settings of the run.
//
// HDF5 itself comes from h5wasm (the HDF5 library compiled to WebAssembly), loaded on first
// use: it is several megabytes and most visits never need it.
import { blockCells, blockCount, maxLevel, VARIABLES, type Snapshot, type SnapshotMeta } from './snapshot';

// The part of h5wasm used here, so a caller (the unit tests, under Node) can supply its build.
export interface H5 {
  /** resolves to the module, whose in-memory file system holds the files being read or written */
  ready: Promise<{ FS: H5Files }>;
  File: new (name: string, mode: string) => H5File;
}
interface H5Files {
  writeFile(path: string, data: Uint8Array): void;
  readFile(path: string): Uint8Array;
  unlink(path: string): void;
  // Emscripten's: the web build mounts a File without copying it, in a worker (io/view_worker.ts).
  mkdir?(path: string): void;
  mount?(type: unknown, opts: unknown, path: string): void;
  unmount?(path: string): void;
  filesystems?: Record<string, unknown>;
}
export interface Library {
  File: H5['File'];
  FS: H5Files;
}
interface H5Attr {
  value: unknown;
  json_value?: unknown;
}
interface H5Dataset {
  shape: number[] | null;
  value: unknown;
  slice(ranges: (number | null)[][]): unknown;
  write_slice(ranges: (number | null)[][], data: unknown): void;
  resize(shape: number[]): number;
}
interface H5File {
  attrs: Record<string, H5Attr>;
  get(name: string): unknown;
  keys(): string[];
  create_attribute(name: string, data: unknown, shape?: number[] | null, dtype?: string | null): void;
  create_dataset(args: Record<string, unknown>): H5Dataset;
  flush(): void;
  close(): unknown;
}

let loaded: Promise<Library> | null = null;
export async function library(h5?: H5): Promise<Library> {
  if (h5) return { File: h5.File, FS: (await h5.ready).FS };
  loaded ??= import('h5wasm').then(async (m) => {
    const lib = (m.default ?? m) as unknown as H5;
    return { File: lib.File, FS: (await lib.ready).FS };
  });
  return loaded;
}

/**
 * Load the HDF5 library ahead of the first file. The page does this soon after it starts: a
 * page left open across a new release can no longer fetch its own build's files, and a state
 * that could not be saved for that reason is a run lost.
 */
export const warm = (): Promise<unknown> => library();

let counter = 0;

/**
 * An axisymmetric snapshot (x = R, y = z, v_z = v_phi) relabeled into Athena++'s cylindrical
 * order (R, phi, z), one cell in phi spanning 2 pi, and back: the cells keep their memory order
 * (a block's [1][nz][nR] is its [nz][1][nR]), and only the axes' names, the second and third
 * velocity and field components and the block tables move.
 */
function swapAxes23(s: Snapshot, toFile: boolean): Snapshot {
  const at = (v: number[], phi: number) => (toFile ? [v[0], phi, v[1]] : [v[0], v[2], phi]);
  const loc = new Int32Array(s.locations.length);
  for (let b = 0; b < s.locations.length / 3; b++) {
    const l = [s.locations[3 * b], s.locations[3 * b + 1], s.locations[3 * b + 2]];
    loc.set(toFile ? [l[0], 0, l[1]] : [l[0], l[2], 0], 3 * b);
  }
  const data = { ...s.data };
  [data.vel2, data.vel3] = [s.data.vel3, s.data.vel2];
  return {
    ...s,
    rootSize: at(s.rootSize, 1),
    blockSize: at(s.blockSize, 1),
    lo: at(s.lo, 0),
    hi: at(s.hi, toFile ? 2 * Math.PI : 0),
    locations: loc,
    data,
  };
}

/**
 * @param gzip compression level for the cell data, 1 (fastest) to 9; 0 writes it uncompressed.
 *             gzip is HDF5's standard filter, so every reader handles it.
 */
export async function writeAthdf(s0: Snapshot, h5?: H5, gzip = 0): Promise<Uint8Array> {
  const lib = await library(h5);
  const name = `write-${counter++}.athdf`;
  writeInto(lib, name, s0, gzip);
  const bytes = lib.FS.readFile(name);
  lib.FS.unlink(name);
  return bytes;
}

/**
 * The same, written straight to `file` by a build of HDF5 whose files are the computer's own
 * (h5wasm/node), so no copy of the file is ever held in memory: the runner writes a checkpoint
 * of gigabytes so.
 */
export async function writeAthdfFile(file: string, s: Snapshot, h5: H5, gzip = 0): Promise<void> {
  writeInto(await library(h5), file, s, gzip);
}

/** Blocks of the face field written or read at a time, so HDF5's memory holds a part of it only. */
const FACE_SLAB = 2048;
/**
 * Blocks of the face field read at a time in parts (AthdfReader.readFaces): 7 MB in 3D. HDF5
 * reads into WebAssembly's memory, where after some reads in a browser's worker a run of 60 MB
 * (1,024 blocks) could not be found.
 */
const FACE_READ_SLAB = 128;

function writeInto(lib: Library, name: string, s0: Snapshot, gzip: number): void {
  const cyl = s0.geometry === 'cylindrical';
  const s = cyl ? swapAxes23(s0, true) : s0;
  const f = new lib.File(name, 'w');
  const nb = blockCount(s);
  const [nx, ny, nz] = s.blockSize;
  // The primitives first, in their order, then the species.
  const present = [...VARIABLES.filter((v) => s.data[v]), ...Object.keys(s.data).filter((k) => !(VARIABLES as readonly string[]).includes(k) && s.data[k])];

  f.create_attribute('NumCycles', s.steps, null, '<i4');
  f.create_attribute('Time', s.time, null, '<f4');
  // Strings are fixed-length byte strings, as Athena++ writes them: yt decodes them as bytes.
  // (A spherical run's axes are Athena++'s spherical_polar order (r, theta, phi) as they are.)
  const sph = s0.geometry === 'spherical';
  const coords = sph ? 'spherical_polar' : cyl ? 'cylindrical' : 'cartesian';
  f.create_attribute('Coordinates', coords, null, `S${coords.length}`);
  for (let a = 0; a < 3; a++) f.create_attribute(`RootGridX${a + 1}`, new Float32Array([s.lo[a], s.hi[a], a === 0 && sph ? (s.x1rat ?? 1) : 1]), [3], '<f4');
  f.create_attribute('RootGridSize', new Int32Array(s.rootSize), [3], '<i4');
  f.create_attribute('NumMeshBlocks', nb, null, '<i4');
  f.create_attribute('MeshBlockSize', new Int32Array(s.blockSize), [3], '<i4');
  f.create_attribute('MaxLevel', maxLevel(s), null, '<i4');
  f.create_attribute('NumVariables', new Int32Array([present.length]), [1], '<i4');
  f.create_attribute('DatasetNames', ['prim'], [1], 'S21');
  f.create_attribute('VariableNames', present as unknown as string[], [present.length], 'S21');
  if (s.meta) f.create_attribute('Shaderous', JSON.stringify(s.meta));

  f.create_dataset({ name: 'Levels', data: s.levels, shape: [nb], dtype: '<i4' });
  f.create_dataset({ name: 'LogicalLocations', data: BigInt64Array.from(s.locations, (v) => BigInt(v)), shape: [nb, 3], dtype: '<q' });
  for (let a = 0; a < 3; a++) {
    const n = s.blockSize[a];
    const faces = new Float32Array(nb * (n + 1));
    const centers = new Float32Array(nb * n);
    for (let b = 0; b < nb; b++) {
      const dx = (s.hi[a] - s.lo[a]) / (s.rootSize[a] << s.levels[b]);
      const x0 = s.lo[a] + s.locations[3 * b + a] * n * dx;
      for (let i = 0; i <= n; i++) faces[b * (n + 1) + i] = x0 + i * dx;
      for (let i = 0; i < n; i++) centers[b * n + i] = x0 + (i + 0.5) * dx;
      if (sph && a < 2) {
        // Spherical: r's faces from x1rat, and the volume-weighted
        // centers Athena++ writes for r and theta.
        // (A block at level l has 2^l cells to each root cell: its ratio is x1rat^(1 / 2^l), as Athena++'s.)
        const rat = s.x1rat ?? 1;
        const ff = (i: number) => (a === 1 || rat === 1 ? x0 + i * dx : s.lo[0] * Math.exp((Math.log(rat) * (s.locations[3 * b] * n + i)) / (1 << s.levels[b])));
        for (let i = 0; i <= n; i++) faces[b * (n + 1) + i] = ff(i);
        for (let i = 0; i < n; i++) {
          const [l, h] = [ff(i), ff(i + 1)];
          centers[b * n + i] = a === 0 ? (0.75 * (h ** 4 - l ** 4)) / (h ** 3 - l ** 3) : (Math.sin(h) - h * Math.cos(h) - Math.sin(l) + l * Math.cos(l)) / (Math.cos(l) - Math.cos(h));
        }
      }
    }
    f.create_dataset({ name: `x${a + 1}f`, data: faces, shape: [nb, n + 1], dtype: '<f4' });
    f.create_dataset({ name: `x${a + 1}v`, data: centers, shape: [nb, n], dtype: '<f4' });
  }

  // The cell data is written one variable at a time, so no second copy of all of it is needed:
  // the dataset starts with the first variable and grows along its first axis.
  const perVar = [nb, nz, ny, nx];
  const chunkBlocks = Math.max(1, Math.min(nb, Math.floor((1 << 22) / blockCells(s))));
  const prim = f.create_dataset({
    name: 'prim',
    data: s.data[present[0]]!,
    shape: [1, ...perVar],
    maxshape: [present.length, ...perVar],
    chunks: [1, chunkBlocks, nz, ny, nx],
    dtype: '<f4',
    ...(gzip > 0 ? { compression: 'gzip', compression_opts: gzip } : {}),
  });
  if (present.length > 1) prim.resize([present.length, ...perVar]);
  for (let v = 1; v < present.length; v++) prim.write_slice([[v, v + 1], [], [], [], []], s.data[present[v]]!);
  if (s.faces) {
    // A magnetized run on blocks: the face field (Snapshot.faces), for a restart.
    // Written a slab of blocks at a time: at tens of thousands of blocks the whole of it is
    // gigabytes, and HDF5's memory (WebAssembly's) holds at most 4 GB.
    const shape = [nb, nz === 1 ? 1 : nz + 1, ny + 1, nx + 1, 3];
    const per = shape[1] * shape[2] * shape[3] * 3;
    const first = Math.min(nb, FACE_SLAB);
    const set = f.create_dataset({
      name: 'ShaderousFaces',
      data: s.faces.subarray(0, first * per),
      shape: [first, ...shape.slice(1)],
      maxshape: shape,
      chunks: [1, ...shape.slice(1)],
      dtype: '<f4',
      ...(gzip > 0 ? { compression: 'gzip', compression_opts: gzip } : {}),
    });
    if (nb > first) set.resize(shape);
    for (let b = first; b < nb; b += FACE_SLAB) {
      const e = Math.min(nb, b + FACE_SLAB);
      set.write_slice([[b, e], [], [], [], []], s.faces.subarray(b * per, e * per));
    }
  }

  if (s.spacetime) {
    // An evolving metric's own run (Snapshot.spacetime), for a restart: a few leaves at a time.
    const m = s.spacetime;
    const nl = m.levels.length;
    const slab = Math.max(1, Math.floor((64 << 20) / (4 * m.perBlock)));
    const first = Math.min(nl, slab);
    const set = f.create_dataset({
      name: 'ShaderousMetric',
      data: m.fields.subarray(0, first * m.perBlock),
      shape: [first, m.perBlock],
      maxshape: [nl, m.perBlock],
      chunks: [1, m.perBlock],
      dtype: '<f4',
      ...(gzip > 0 ? { compression: 'gzip', compression_opts: gzip } : {}),
    });
    if (nl > first) set.resize([nl, m.perBlock]);
    for (let b = first; b < nl; b += slab) {
      const e = Math.min(nl, b + slab);
      set.write_slice([[b, e], []], m.fields.subarray(b * m.perBlock, e * m.perBlock));
    }
    const where = new Int32Array(4 * nl);
    for (let b = 0; b < nl; b++) where.set([m.levels[b], m.locations[3 * b], m.locations[3 * b + 1], m.locations[3 * b + 2]], 4 * b);
    f.create_dataset({ name: 'ShaderousMetricBlocks', data: where, shape: [nl, 4], dtype: '<i4' });
    f.create_attribute('ShaderousMetricInfo', JSON.stringify(m.info));
  }

  if (s.quantum) {
    // A fuzzy dark matter run's wavefunction (Snapshot.quantum), (re, im) pairs per cell, a few z-slabs at a time.
    const per = 2 * nx * ny;
    const slab = Math.max(1, Math.floor((64 << 20) / (4 * per)));
    const first = Math.min(nz, slab);
    const set = f.create_dataset({
      name: 'ShaderousWavefunction',
      data: s.quantum.subarray(0, first * per),
      shape: [first, per],
      maxshape: [nz, per],
      chunks: [1, per],
      dtype: '<f4',
      ...(gzip > 0 ? { compression: 'gzip', compression_opts: gzip } : {}),
    });
    if (nz > first) set.resize([nz, per]);
    for (let k = first; k < nz; k += slab) {
      const e = Math.min(nz, k + slab);
      set.write_slice([[k, e], []], s.quantum.subarray(k * per, e * per));
    }
  }

  if (s.globe) {
    // A planet's cells (Snapshot.globe): a row a variable and layer.
    const { info, cells, centers } = s.globe;
    const rows = info.rows.length;
    const per = cells.length / rows;
    const chunked = (n: number) => ({ chunks: [1, n], ...(gzip > 0 ? { compression: 'gzip', compression_opts: gzip } : {}) });
    const set = f.create_dataset({ name: 'ShaderousGlobe', data: cells.subarray(0, per), shape: [1, per], maxshape: [rows, per], dtype: '<f4', ...chunked(per) });
    if (rows > 1) set.resize([rows, per]);
    for (let r = 1; r < rows; r++) set.write_slice([[r, r + 1], []], cells.subarray(r * per, (r + 1) * per));
    if (centers) f.create_dataset({ name: 'ShaderousGlobeCenters', data: centers, shape: [per, 3], dtype: '<f4' });
    f.create_attribute('ShaderousGlobeInfo', JSON.stringify(info));
  }

  if (s.particles && s.particles.mass.length > 0) {
    // Light particles (Snapshot.particles): position, velocity and mass a row, and their flags.
    const p = s.particles;
    const n = p.mass.length;
    const rows = new Float32Array(7 * n);
    for (let i = 0; i < n; i++) {
      rows.set([p.pos[3 * i], p.pos[3 * i + 1], p.pos[3 * i + 2], p.vel[3 * i], p.vel[3 * i + 1], p.vel[3 * i + 2], p.mass[i]], 7 * i);
    }
    // (Compression needs chunks: HDF5 refuses it on a contiguous dataset, which broke the first
    // checkpoint of a run with particles written compressed. Rows of up to 2^16 particles.)
    const chunked = gzip > 0 ? { chunks: [Math.min(n, 1 << 16), 7], compression: 'gzip', compression_opts: gzip } : {};
    f.create_dataset({ name: 'ShaderousParticles', data: rows, shape: [n, 7], dtype: '<f4', ...chunked });
    f.create_dataset({ name: 'ShaderousParticleFlags', data: Int32Array.from(p.flags), shape: [n], dtype: '<i4' });
  }

  f.flush();
  f.close();
}

export async function readAthdf(bytes: Uint8Array, h5?: H5): Promise<Snapshot> {
  // Every HDF5 file starts with this signature; the library's own complaint is less clear.
  const signature = [0x89, 0x48, 0x44, 0x46, 0x0d, 0x0a, 0x1a, 0x0a];
  if (bytes.length < 8 || signature.some((b, i) => bytes[i] !== b)) throw new Error('this is not an HDF5 file');
  const lib = await library(h5);
  const name = `read-${counter++}.athdf`;
  lib.FS.writeFile(name, bytes);
  try {
    return readFrom(lib, name);
  } finally {
    lib.FS.unlink(name);
  }
}

/** The same, read straight from `file` by a build of HDF5 whose files are the computer's own (h5wasm/node). */
export async function readAthdfFile(file: string, h5: H5): Promise<Snapshot> {
  return readFrom(await library(h5), file);
}

function readFrom(lib: Library, name: string): Snapshot {
  const r = openAthdf(lib, name);
  try {
    const snap = r.header();
    for (const v of r.variables) snap.data[v] = r.read(v, 0, r.blocks);
    if (r.hasFaces) snap.faces = r.readFaces(0, r.blocks);
    const particles = r.readParticles();
    if (particles) snap.particles = particles;
    const spacetime = r.readSpacetime();
    if (spacetime) snap.spacetime = spacetime;
    const quantum = r.readQuantum();
    if (quantum) snap.quantum = quantum;
    const globe = r.readGlobe();
    if (globe) snap.globe = globe;
    return r.finish(snap);
  } finally {
    r.close();
  }
}

/**
 * An .athdf file open for reading in parts (io/view.ts reads one too large to hold): its header
 * as a snapshot without data, and any variable or the face field over a range of blocks.
 */
export interface AthdfReader {
  /** blocks in the file */
  readonly blocks: number;
  /** cells per block */
  readonly cells: number;
  /** every variable of the file, the primitives and the species, by name */
  readonly variables: string[];
  /** the file has a magnetized run's faces (Snapshot.faces) */
  readonly hasFaces: boolean;
  /** texels of faces per block, when it has them */
  readonly facesPerBlock: number;
  /** a new snapshot of the header (no data, in the file's own axis order) */
  header(): Snapshot;
  /** variable `name` for blocks b0 to b1 (exclusive), each block as [z][y][x] */
  read(name: string, b0: number, b1: number): Float32Array;
  /** variable `name` in one block, cells [z0, z1) x [y0, y1) x [x0, x1), as [z][y][x] */
  readSlab(name: string, block: number, z: number[], y: number[], x: number[]): Float32Array;
  /** the faces of blocks b0 to b1, three per texel */
  readFaces(b0: number, b1: number): Float32Array;
  /** the light particles, if the file has any (ShaderousParticles) */
  readParticles(): Snapshot['particles'] | null;
  /** an evolving metric's run, if the file has one (ShaderousMetric) */
  readSpacetime(): Snapshot['spacetime'] | null;
  /** a fuzzy dark matter run's wavefunction, if the file has one (ShaderousWavefunction) */
  readQuantum(): Snapshot['quantum'] | null;
  /** a planet's cells, if the file has them (ShaderousGlobe) */
  readGlobe(): Snapshot['globe'] | null;
  /** turn a snapshot read from this file into the program's axis order (a cylindrical file's) */
  finish(s: Snapshot): Snapshot;
  close(): void;
}

/**
 * A spherical_polar file's grid as a spherical run has it (Snapshot.x1rat), or an error saying
 * why it has no such run: r from r_min > 0, uniform or logarithmic (Athena++'s x1rat, the ratio
 * of neighboring radial cells, which must then take the grid from r_min to r_max in its cells);
 * in 1D and 2D theta from pole to pole, phi one cell; in 3D theta from a cut theta_c to
 * pi - theta_c and phi over half a turn, which is taken as the run's -pi/2 to pi/2 (with
 * reflecting phi faces the half-turns are the same grid turned about the axis, and the vector
 * components are local to each cell).
 */
export function sphericalGrid(rootSize: number[], grid: number[][]): { lo: number[]; hi: number[]; x1rat: number } {
  const [[rMin, rMax, rat], [t0, t1], [p0, p1]] = grid;
  const near = (a: number, b: number) => Math.abs(a - b) < 1e-5;
  if (!(rMin > 0) || !(rMax > rMin)) throw new Error(`a spherical file is read when its r starts above zero (this one spans ${rMin} to ${rMax})`);
  let x1rat = 1;
  if (Math.abs(rat - 1) > 1e-6) {
    // (The file's ratio is single precision: the ends give it exactly.)
    const exact = Math.exp(Math.log(rMax / rMin) / rootSize[0]);
    if (!(rat > 0) || Math.abs(Math.log(rat) / Math.log(exact) - 1) > 1e-3) throw new Error(`this spherical file's radial cells grow by ${rat} each, which does not take ${rootSize[0]} of them from r = ${rMin} to ${rMax}`);
    x1rat = exact;
  }
  if (rootSize[2] === 1) {
    if (!near(t0, 0) || !near(t1, Math.PI)) throw new Error(`a 1D or 2D spherical file is read when its theta runs from pole to pole (this one, ${t0} to ${t1})`);
    return { lo: [rMin, 0, 0], hi: [rMax, Math.PI, 2 * Math.PI], x1rat };
  }
  if (!(t0 > 0) || !near(t0 + t1, Math.PI)) throw new Error(`a 3D spherical file is read when its theta leaves out equal cones about both poles (this one runs from ${t0} to ${t1})`);
  if (!near(p1 - p0, Math.PI)) throw new Error(`a 3D spherical file is read when its phi spans half a turn (this one, ${p0} to ${p1})`);
  if (rootSize[1] !== rootSize[0] || rootSize[2] !== rootSize[0]) throw new Error('a 3D spherical file is read when its root grid has as many cells along r, theta and phi');
  return { lo: [rMin, t0, -Math.PI / 2], hi: [rMax, Math.PI - t0, Math.PI / 2], x1rat };
}

/** Open an .athdf file in the library's file system for reading in parts (readFrom reads it whole). */
export function openAthdf(lib: Library, name: string): AthdfReader {
  let f: H5File;
  try {
    f = new lib.File(name, 'r');
  } catch {
    throw new Error('this is not an HDF5 file');
  }
  try {
    const attr = (key: string): unknown => {
      const a = f.attrs[key];
      if (!a) throw new Error(`not an Athena++ HDF5 file: it has no "${key}" attribute`);
      return a.value;
    };
    const numbers = (key: string): number[] => {
      const v = attr(key);
      return typeof v === 'number' || typeof v === 'bigint' ? [Number(v)] : Array.from(v as ArrayLike<number | bigint>, Number);
    };
    const strings = (key: string): string[] => {
      const v = attr(key);
      return (Array.isArray(v) ? v : [v]).map((x) => String(x).replace(/\0+$/, '').trim());
    };
    const dataset = (key: string): H5Dataset => {
      const d = f.get(key) as H5Dataset | null;
      if (!d || !d.shape) throw new Error(`not an Athena++ HDF5 file: it has no "${key}" dataset`);
      return d;
    };

    const coords = strings('Coordinates')[0].toLowerCase();
    // Cylindrical files are read when they are axisymmetric: one cell in phi.
    const cyl = coords === 'cylindrical' && numbers('RootGridSize')[1] === 1;
    const sph = coords === 'spherical_polar';
    if (coords !== 'cartesian' && !cyl && !sph) throw new Error(`only Cartesian grids, axisymmetric cylindrical ones and spherical_polar ones can be read (this file is ${strings('Coordinates')[0]})`);
    const rootSize = numbers('RootGridSize');
    const blockSize = numbers('MeshBlockSize');
    const nb = numbers('NumMeshBlocks')[0];
    const grid = [1, 2, 3].map((a) => numbers(`RootGridX${a}`));
    // (A spherical grid's r may be spaced logarithmically: sphericalGrid checks it.)
    if (grid.some((g, a) => !(sph && a === 0) && Math.abs(g[2] - 1) > 1e-6)) throw new Error('only uniformly spaced grids can be read');
    const sphere = sph ? sphericalGrid(rootSize, grid) : null;

    const head: Snapshot = {
      ndim: rootSize[2] !== 1 ? 3 : rootSize[1] !== 1 ? 2 : 1,
      rootSize,
      blockSize,
      lo: sphere ? sphere.lo : grid.map((g) => g[0]),
      hi: sphere ? sphere.hi : grid.map((g) => g[1]),
      ...(sphere ? { geometry: 'spherical' as const, x1rat: sphere.x1rat } : {}),
      time: numbers('Time')[0],
      steps: f.attrs.NumCycles ? numbers('NumCycles')[0] : 0,
      levels: Int32Array.from(dataset('Levels').value as ArrayLike<number>),
      locations: Int32Array.from(dataset('LogicalLocations').value as ArrayLike<number | bigint>, Number),
      data: {},
    };
    if (head.levels.length !== nb || head.locations.length !== 3 * nb) throw new Error('the block tables do not match NumMeshBlocks');
    const meta = f.attrs.Shaderous?.value;
    if (typeof meta === 'string') {
      try {
        const parsed = JSON.parse(meta) as SnapshotMeta;
        if (parsed.program === 'shaderous' && typeof parsed.query === 'string') head.meta = parsed;
      } catch {
        // Not ours after all; read it as any other file.
      }
    }

    // Variables are listed dataset by dataset; find each one we use (the first of a name).
    const names = strings('VariableNames');
    const counts = numbers('NumVariables');
    const sets = strings('DatasetNames');
    const cells = blockCells(head);
    const where = new Map<string, { set: H5Dataset; index: number }>();
    let first = 0;
    for (let d = 0; d < sets.length; d++) {
      for (let v = 0; v < counts[d]; v++) {
        const variable = names[first + v];
        if (!variable || where.has(variable)) continue;
        const set = dataset(sets[d]);
        if (set.shape!.length !== 5 || set.shape![1] !== nb || set.shape![2] * set.shape![3] * set.shape![4] !== cells) throw new Error(`"${sets[d]}" does not have the shape the header describes`);
        where.set(variable, { set, index: v });
      }
      first += counts[d];
    }
    const faces = f.get('ShaderousFaces') as H5Dataset | null;
    const facesPerBlock = faces?.shape ? faces.shape.slice(1, 4).reduce((a, b) => a * b, 1) : 0;
    const asF32 = (got: unknown) => (got instanceof Float32Array ? got : Float32Array.from(got as ArrayLike<number>));
    return {
      blocks: nb,
      cells,
      variables: [...where.keys()],
      hasFaces: facesPerBlock > 0,
      facesPerBlock,
      header: () => ({ ...head, levels: head.levels.slice(), locations: head.locations.slice(), data: {} }),
      read(name, b0, b1) {
        const w = where.get(name);
        if (!w) throw new Error(`the file has no variable "${name}"`);
        const got = asF32(w.set.slice([[w.index, w.index + 1], [b0, b1], [], [], []]));
        if (got.length !== (b1 - b0) * cells) throw new Error(`"${name}" does not have the shape the header describes`);
        return got;
      },
      readSlab(name, block, z, y, x) {
        const w = where.get(name);
        if (!w) throw new Error(`the file has no variable "${name}"`);
        return asF32(w.set.slice([[w.index, w.index + 1], [block, block + 1], z, y, x]));
      },
      readFaces(b0, b1) {
        // A slab of blocks at a time.
        const out = new Float32Array((b1 - b0) * facesPerBlock * 3);
        for (let b = b0; b < b1; b += FACE_READ_SLAB) {
          const e = Math.min(b1, b + FACE_READ_SLAB);
          out.set(faces!.slice([[b, e], [], [], [], []]) as ArrayLike<number>, (b - b0) * facesPerBlock * 3);
        }
        return out;
      },
      readParticles() {
        const rows = f.get('ShaderousParticles') as H5Dataset | null;
        const fl = f.get('ShaderousParticleFlags') as H5Dataset | null;
        if (!rows?.shape || rows.shape[1] !== 7) return null;
        const n = rows.shape[0];
        const r = asF32(rows.value);
        const flags = fl ? Uint32Array.from(fl.value as ArrayLike<number>) : new Uint32Array(n);
        const out = { pos: new Float32Array(3 * n), vel: new Float32Array(3 * n), mass: new Float32Array(n), flags };
        for (let i = 0; i < n; i++) {
          out.pos.set(r.subarray(7 * i, 7 * i + 3), 3 * i);
          out.vel.set(r.subarray(7 * i + 3, 7 * i + 6), 3 * i);
          out.mass[i] = r[7 * i + 6];
        }
        return out;
      },
      readSpacetime() {
        const set = f.get('ShaderousMetric') as H5Dataset | null;
        const blocks = f.get('ShaderousMetricBlocks') as H5Dataset | null;
        const info = f.attrs.ShaderousMetricInfo?.value;
        if (!set?.shape || !blocks?.shape || typeof info !== 'string') return null;
        const [nl, perBlock] = set.shape;
        const where = Int32Array.from(blocks.value as ArrayLike<number>);
        const levels = new Int32Array(nl);
        const locations = new Int32Array(3 * nl);
        for (let b = 0; b < nl; b++) {
          levels[b] = where[4 * b];
          locations.set(where.subarray(4 * b + 1, 4 * b + 4), 3 * b);
        }
        const fields = new Float32Array(nl * perBlock);
        const slab = Math.max(1, Math.floor((64 << 20) / (4 * perBlock)));
        for (let b = 0; b < nl; b += slab) {
          const e = Math.min(nl, b + slab);
          fields.set(set.slice([[b, e], []]) as ArrayLike<number>, b * perBlock);
        }
        return { levels, locations, perBlock, fields, info: JSON.parse(info) as Record<string, unknown> };
      },
      readQuantum() {
        const set = f.get('ShaderousWavefunction') as H5Dataset | null;
        if (!set?.shape || set.shape.length !== 2) return null;
        const [nz, per] = set.shape;
        const out = new Float32Array(nz * per);
        const slab = Math.max(1, Math.floor((64 << 20) / (4 * per)));
        for (let k = 0; k < nz; k += slab) {
          const e = Math.min(nz, k + slab);
          out.set(set.slice([[k, e], []]) as ArrayLike<number>, k * per);
        }
        return out;
      },
      readGlobe() {
        const set = f.get('ShaderousGlobe') as H5Dataset | null;
        if (!set?.shape || set.shape.length !== 2) return null;
        const [rows, per] = set.shape;
        const out = new Float32Array(rows * per);
        for (let r = 0; r < rows; r++) out.set(set.slice([[r, r + 1], []]) as ArrayLike<number>, r * per);
        return { info: JSON.parse(String(attr('ShaderousGlobeInfo'))), cells: out };
      },
      finish: (s) => (cyl ? { ...swapAxes23(s, false), ndim: 2, geometry: 'cylindrical' } : s),
      close: () => void f.close(),
    };
  } catch (e) {
    f.close();
    throw e;
  }
}
