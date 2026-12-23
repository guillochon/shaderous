// Snapshots of a running simulation, and runs started from snapshots.
import { domainHi, domainLo } from '../domain';
import { AmrSim } from '../amr/amr_sim';
import { GlobeRun } from '../sphere/globe_run';
import { BS } from '../amr/tree';
import type { Problem } from '../problems';
import { metricOf, Sim, type SimConfig, type Simulation } from '../sim';
import { metricAt } from '../reference/gr_metric';
import { spherical, sphGrid } from '../spherical';
import { eosSolves } from '../eos/eos';
import { pressureOf, primitivesFrom, type RelCells, SNAPSHOT_FORMAT, SnapshotSampler, type PressureSource, type Restart, type Snapshot, type SnapshotMeta } from './snapshot';

/**
 * Read the state back from the GPU as blocks of primitive variables. With `lazyPressure`, for
 * a snapshot that is only to be sampled at points (the scripting API's slice and probe), the
 * pressure is worked out cell by cell as it is sampled (Snapshot.pressureAt) instead of
 * everywhere at once, which with a tabulated equation of state takes seconds on a large mesh.
 * With `deferPressure`, an equation of state that is solved for the temperature (eosSolves)
 * leaves the pressure out, for whoever takes the snapshot to work out (fillPressure): the
 * headless runner, off the page's thread, while the run steps on.
 */
export interface CaptureOptions {
  lazyPressure?: boolean;
  deferPressure?: boolean;
}

/** The internal energy density of each cell, from interleaved conserved state (u2's second). */
function eintOf(u2: Float32Array): Float32Array {
  const out = new Float32Array(u2.length / 4);
  for (let i = 0; i < out.length; i++) out[i] = u2[4 * i + 1];
  return out;
}

/** What fillPressure needs of the run, as plain data. */
function pressureSourceOf(cfg: SimConfig): PressureSource {
  const { species, composition, speciesGamma } = cfg.problem;
  return { eos: cfg.eos, eosParams: cfg.eosParams, problem: { species, composition, speciesGamma } };
}

export async function capture(sim: Simulation, meta?: Omit<SnapshotMeta, 'masses' | 'perturber'>, opts: CaptureOptions = {}): Promise<Snapshot> {
  refuseBaked(sim);
  if (sim instanceof GlobeRun && !opts.lazyPressure) return captureGlobe(sim, meta);
  const cfg = sim.cfg;
  const flat = cfg.ndim < 3;
  let u1: Float32Array;
  let u2: Float32Array;
  let X: Float32Array[];

  if (sim instanceof AmrSim) {
    // Leaves come back block by block, each as [z][y][x]: the layout a snapshot uses (in the
    // order of tree.leaves(), as the head lists them).
    ({ u1, u2 } = await sim.readLeaves());
    X = await sim.readLeafSpecies();
  } else if (sim instanceof Sim) {
    // A uniform grid is a single block.
    ({ u1, u2 } = await sim.readState());
    X = await sim.readSpecies();
  } else {
    throw new Error('this kind of simulation cannot be exported');
  }

  // A magnetic field: cell-centered for analysis (Bcc1-3, as Athena++ names them), and each
  // cell's lower faces (Bf1-3) with the upper boundary faces in the metadata, for a restart.
  const mag: Record<string, Float32Array> = {};
  let mhdMeta: SnapshotMeta['mhd'];
  let faces: Float32Array | undefined;
  // Relativity on the uniform grid: what its primitives need (snapshot.ts primitivesFrom).
  const rel: RelCells = {};
  if (sim instanceof AmrSim && sim.mhd) {
    // Blocks: every face of every leaf (Snapshot.faces), and the cell-centered field from them.
    const leaves = sim.tree.leaves();
    const W = BS + 1;
    const D = flat ? 1 : W;
    const per = W * W * D;
    const atlas = await sim.leafFaces(leaves);
    faces = new Float32Array(leaves.length * per * 3);
    for (const k of ['Bcc1', 'Bcc2', 'Bcc3']) mag[k] = new Float32Array(leaves.length * BS * BS * (flat ? 1 : BS));
    for (let b = 0; b < leaves.length; b++) {
      const src = atlas[b];
      for (let t = 0; t < per; t++) for (let a = 0; a < 3; a++) faces[3 * (b * per + t) + a] = src[4 * t + a];
      let o = b * BS * BS * (flat ? 1 : BS);
      for (let k = 0; k < (flat ? 1 : BS); k++)
        for (let j = 0; j < BS; j++)
          for (let i = 0; i < BS; i++, o++) {
            const t = (k * W + j) * W + i;
            const up = [t + 1, t + W, flat ? t : t + W * W];
            for (let a = 0; a < 3; a++) mag[`Bcc${a + 1}`][o] = 0.5 * (src[4 * t + a] + src[4 * up[a] + a]);
          }
    }
  }
  if (sim instanceof Sim && sim.mhd) {
    const f = await sim.mhd.readFaces(sim.cur);
    const n = sim.n;
    const ny = sim.ny;
    const nz = sim.nz;
    const fx = n + 1;
    const texel = (i: number, j: number, k: number) => 4 * ((k * (ny + 1) + j) * fx + i);
    const up = (a: number, m: number, len: number) => (m + 1 === len && cfg.bcLo[a] === 0 ? 0 : m + 1);
    for (const k of ['Bf1', 'Bf2', 'Bf3', 'Bcc1', 'Bcc2', 'Bcc3']) mag[k] = new Float32Array(n * ny * nz);
    for (let k = 0; k < nz; k++)
      for (let j = 0; j < ny; j++)
        for (let i = 0; i < n; i++) {
          const o = (k * ny + j) * n + i;
          const hi = [texel(up(0, i, n), j, k), texel(i, up(1, j, ny), k), texel(i, j, nz === 1 ? 0 : up(2, k, nz))];
          for (let a = 0; a < 3; a++) {
            const lo = f[texel(i, j, k) + a];
            mag[`Bf${a + 1}`][o] = lo;
            mag[`Bcc${a + 1}`][o] = 0.5 * (lo + f[hi[a] + a]);
          }
        }
    mhdMeta = uniformMhdMeta(sim, f);
    // (The cell's field as the solver takes it: in (R, z) the radial faces weighed by their areas, mhd/bcell.wgsl.)
    if (cfg.relativity === 'special' || cfg.relativity === 'general') {
      const cyl = cfg.problem.geometry === 'cylindrical';
      rel.B = (o) => {
        const i = o % n;
        const br = cyl ? (i * mag.Bf1[o] + (i + 1) * (2 * mag.Bcc1[o] - mag.Bf1[o])) / (2 * i + 1) : mag.Bcc1[o];
        return [br, mag.Bcc2[o], mag.Bcc3[o]];
      };
    }
  }
  // Relativity on blocks: the same for each leaf's cells, in the order of the gas's (leaf by leaf).
  if (sim instanceof AmrSim && (cfg.relativity === 'special' || cfg.relativity === 'general')) {
    const leaves = sim.tree.leaves();
    const cyl = cfg.problem.geometry === 'cylindrical';
    const per = BS * BS * (flat ? 1 : BS);
    const W = BS + 1;
    const perF = W * W * (flat ? 1 : W);
    const at = (o: number) => {
      const b = Math.floor(o / per);
      const q = o - b * per;
      return { b, i: q % BS, j: Math.floor(q / BS) % BS, k: Math.floor(q / (BS * BS)) };
    };
    if (sim.mhd && faces) {
      const fc = faces;
      rel.B = (o) => {
        const { b, i, j, k } = at(o);
        if (!cyl) return [mag.Bcc1[o], mag.Bcc2[o], mag.Bcc3[o]];
        // (The radial faces weighed by their radii, as the solver's cell field: mhd/amr_common.wgsl faces_at.)
        const t = (k * W + j) * W + i;
        const ig = leaves[b].c[0] * BS + i;
        return [(ig * fc[3 * (b * perF + t)] + (ig + 1) * fc[3 * (b * perF + t + 1)]) / (2 * ig + 1), mag.Bcc2[o], mag.Bcc3[o]];
      };
    }
    const bh = metricOf(cfg);
    if (bh) {
      const lo = domainLo(cfg);
      rel.metric = (o) => {
        const { b, i, j, k } = at(o);
        const h = sim.dx0 / (1 << leaves[b].level);
        const x = (leaves[b].c[0] * BS + i + 0.5) * h + lo[0] - bh.pos[0];
        const y = (leaves[b].c[1] * BS + j + 0.5) * h + lo[1] - bh.pos[1];
        const z = flat ? -bh.pos[2] : (leaves[b].c[2] * BS + k + 0.5) * h + lo[2] - bh.pos[2];
        const m = metricAt(bh, cyl ? [x, 0, y] : [x, y, z]);
        return cyl ? { ...m, l: [m.l[0], m.l[2], m.l[1]] } : m;
      };
    }
  }
  const hole = sim instanceof Sim ? metricOf(cfg) : null;
  if (sim instanceof Sim && hole) {
    // (An (R, z) run is the plane y = 0, its vectors along (R, z, phi): gr/metric.wgsl gr_xc.)
    const cyl = cfg.problem.geometry === 'cylindrical';
    const lo = domainLo(cfg);
    const dx = sim.dx;
    rel.metric = (o) => {
      const i = o % sim.n;
      const j = Math.floor(o / sim.n) % sim.ny;
      const k = Math.floor(o / (sim.n * sim.ny));
      const x = (i + 0.5) * dx + lo[0] - hole.pos[0];
      const y = (j + 0.5) * dx + lo[1] - hole.pos[1];
      const z = sim.nz === 1 ? -hole.pos[2] : (k + 0.5) * dx + lo[2] - hole.pos[2];
      const m = metricAt(hole, cyl ? [x, 0, y] : [x, y, z]);
      return cyl ? { ...m, l: [m.l[0], m.l[2], m.l[1]] } : m;
    };
  }
  // A stored metric (a star's, evolving beside the gas): each cell's as the textures hold it now.
  if (sim instanceof Sim && sim.storedMetric) rel.stored = await sim.storedMetric.read([sim.n, sim.ny, sim.nz]);
  if (sim instanceof AmrSim && sim.storedMetric && sim.together) rel.stored = await sim.readLeafMetric();
  // Radiation (radiation/passes.ts): its energy and flux, in the gas's frame, as Er and Fr1-3.
  const rad: Record<string, Float32Array> = {};
  if ((sim instanceof Sim || sim instanceof AmrSim) && sim.rad) {
    // (Blocks: leaf by leaf, in the order of the gas's cells.)
    const R = sim instanceof AmrSim ? await sim.readLeafRadiation() : await sim.rad.read();
    const count = R.length / 4;
    for (const k of ['Er', 'Fr1', 'Fr2', 'Fr3']) rad[k] = new Float32Array(count);
    for (let i = 0; i < count; i++) {
      rad.Er[i] = R[4 * i];
      rad.Fr1[i] = R[4 * i + 1];
      rad.Fr2[i] = R[4 * i + 2];
      rad.Fr3[i] = R[4 * i + 3];
    }
  }
  const head = await headOf(sim, meta, mhdMeta);
  // Light particles: the live ones (the dead have left the run and are counted, not kept).
  let particles: Snapshot['particles'];
  if (sim.particles) {
    const p = await sim.particles.read();
    const live = [...p.flags.keys()].filter((i) => !(p.flags[i] & 1));
    particles = {
      pos: Float32Array.from(live.flatMap((i) => [p.pos[3 * i], p.pos[3 * i + 1], p.pos[3 * i + 2]])),
      vel: Float32Array.from(live.flatMap((i) => [p.vel[3 * i], p.vel[3 * i + 1], p.vel[3 * i + 2]])),
      mass: Float32Array.from(live.map((i) => p.mass[i])),
      flags: Uint32Array.from(live.map((i) => p.flags[i])),
    };
  }
  // The pressure left to the snapshot's taker (Snapshot.pressureSource): an equation of state
  // solved for the temperature cell by cell takes microseconds a cell, half a minute on a mesh of
  // 6 million cells, all that time on the page's one thread, which drives the run too.
  const defer = !!opts.deferPressure && cfg.relativity !== 'special' && eosSolves(cfg.eos);
  // Black holes with the metric evolved: the metric's own run (the cells above are its picture).
  // (A star whose metric evolves beside it: the metric and the gas's state as it is, Sim.saveTogether.)
  const spacetime = sim instanceof Sim && sim.spacetime ? await sim.spacetime.save() : (sim instanceof Sim || sim instanceof AmrSim) && sim.together ? await sim.saveTogether() : undefined;
  // Fuzzy dark matter: the wavefunction itself (the cells above are its fluid fields).
  const quantum = sim instanceof Sim && sim.quantum ? await sim.quantum.readPsi() : undefined;
  const prim = primitivesFrom(cfg, u1, u2, X, opts.lazyPressure || defer, rel);
  if (defer) delete (prim as Partial<typeof prim>).press;
  return {
    ...head,
    data: { ...prim, ...Object.fromEntries((cfg.problem.species ?? []).map((k, i) => [k, X[i]])), ...mag, ...rad },
    ...(faces ? { faces } : {}),
    ...(particles ? { particles } : {}),
    ...(spacetime ? { spacetime } : {}),
    ...(quantum ? { quantum } : {}),
    ...(opts.lazyPressure ? { pressureAt: pressureOf(cfg, u1, u2, X) } : {}),
    ...(defer ? { eint: eintOf(u2), pressureSource: pressureSourceOf(cfg) } : {}),
  };
}

/**
 * A planet: its cells (Snapshot.globe), which a run goes on from, and as the one block of the file the map of longitude and
 * latitude in degrees, which any reader of these files can draw: the depth (or the pressure at the ground, in units of 1000 hPa) as the density, the wind
 * east and north as the velocity, and what else the page shows there. Of air in many layers it is the level the view is cut at.
 */
async function captureGlobe(sim: GlobeRun, meta?: Omit<SnapshotMeta, 'masses' | 'perturber'>): Promise<Snapshot> {
  const { time, steps, globe } = await sim.saveCells();
  const [w, h] = sim.displayDims;
  const maps = await sim.readMaps();
  const air = sim.cfg.problem.globe!.air;
  const moist = sim.cfg.problem.globe!.moist;
  // (Where the grid's cells crowd around a place its map is of the even grid; the file's is of longitude and latitude.)
  const from = sim.globeZoom ? Uint32Array.from({ length: w * h }, (_, o) => { const [a, b] = sim.texelAt([((o % w) + 0.5) / w, (Math.floor(o / w) + 0.5) / h]); return b * w + a; }) : null;
  const pick = (m: number, i: number, f: (v: number, o: number) => number = (v) => v) => {
    const out = new Float32Array(w * h);
    for (let o = 0; o < out.length; o++) out[o] = f(maps[m][4 * (from ? from[o] : o) + i], o);
    return out;
  };
  const rho = pick(0, 0);
  const g = sim.cfg.problem.globe!.g;
  return {
    ndim: 2, rootSize: [w, h, 1], blockSize: [w, h, 1], lo: [-180, -90, 0], hi: [180, 90, 1], time, steps,
    levels: new Int32Array(1), locations: new Int32Array(3),
    data: {
      rho, press: air ? rho.slice() : rho.map((v) => 0.5 * g * v * v),
      vel1: pick(0, 1, (v, o) => v / rho[o]), vel2: pick(0, 2, (v, o) => v / rho[o]), vel3: new Float32Array(w * h),
      vorticity: pick(2, 0), ...(air ? { temperature: pick(1, 0) } : {}), ...(moist ? { vapor: pick(1, 2), rain: pick(2, 3, (v) => v - 2) } : {}),
    },
    globe,
    meta: meta ? { format: SNAPSHOT_FORMAT, ...meta, masses: [] } : undefined,
  };
}

/**
 * A snapshot without its cells (`data` empty, no faces or particles): the grid, the blocks (an
 * adaptive mesh's leaves), the time and the run's metadata, as capture() gives them. What the
 * live stream's header needs (stream/job.ts streamHeader): milliseconds, where capture() reads
 * back and converts every cell (minutes on a mesh of 10^8 cells with a tabulated equation of
 * state, the run stopped meanwhile). A magnetized uniform grid still has its faces read, for
 * the upper boundary planes its metadata holds.
 */
export async function captureHead(sim: Simulation, meta?: Omit<SnapshotMeta, 'masses' | 'perturber'>): Promise<Snapshot> {
  refuseBaked(sim);
  if (!(sim instanceof AmrSim) && !(sim instanceof Sim)) throw new Error('this kind of simulation cannot be exported');
  const mhdMeta = sim instanceof Sim && sim.mhd ? uniformMhdMeta(sim, await sim.mhd.readFaces(sim.cur)) : undefined;
  return headOf(sim, meta, mhdMeta);
}

function refuseBaked(sim: Simulation) {
  if (sim.cfg.viewBaked) throw new Error('this checkpoint is open for viewing with one field held, not its state: probe() reads the file; slices, statistics and saved states need it opened with its state (viewAthdf with oneField: false, if it fits)');
}

/** A magnetized uniform grid's metadata: its upper boundary faces along each axis that is not periodic, from its faces `f` (MHD readFaces). */
function uniformMhdMeta(sim: Sim, f: Float32Array): NonNullable<SnapshotMeta['mhd']> {
  const cfg = sim.cfg;
  const n = sim.n;
  const ny = sim.ny;
  const nz = sim.nz;
  const fx = n + 1;
  const texel = (i: number, j: number, k: number) => 4 * ((k * (ny + 1) + j) * fx + i);
  const upper = [0, 1, 2].map((a) => {
    if (cfg.bcLo[a] === 0 || (a === 2 && nz === 1)) return [];
    const plane: number[] = [];
    const [l1, l2] = a === 2 ? [n, ny] : a === 0 ? [ny, nz] : [n, nz];
    for (let q = 0; q < l2; q++)
      for (let p = 0; p < l1; p++) {
        const t = a === 0 ? texel(n, p, q) : a === 1 ? texel(p, ny, q) : texel(p, q, nz);
        plane.push(f[t + a]);
      }
    return plane;
  });
  return { n, nz, upper };
}

/** What capture() and captureHead() share: all but the cells. */
async function headOf(sim: AmrSim | Sim, meta: Omit<SnapshotMeta, 'masses' | 'perturber'> | undefined, mhdMeta: SnapshotMeta['mhd']): Promise<Snapshot> {
  const cfg = sim.cfg;
  const flat = cfg.ndim < 3;
  const line = cfg.ndim === 1;
  let rootSize: number[];
  let blockSize: number[];
  let levels: Int32Array;
  let locations: Int32Array;
  if (sim instanceof AmrSim) {
    const leaves = sim.tree.leaves();
    const n0 = sim.n >> cfg.amrLevels;
    rootSize = [n0, line ? 1 : n0, flat ? 1 : n0];
    blockSize = [BS, line ? 1 : BS, flat ? 1 : BS];
    levels = Int32Array.from(leaves.map((b) => b.level));
    locations = Int32Array.from(leaves.flatMap((b) => [b.c[0], b.c[1], flat ? 0 : b.c[2]]));
  } else {
    // A uniform grid is a single block (rectangular along a halved mirrored axis: gridDims).
    rootSize = [sim.nx, sim.ny, sim.nz];
    blockSize = rootSize.slice();
    levels = new Int32Array(1);
    locations = new Int32Array(3);
  }
  const restart = await sim.readRestart();
  const debris = await sim.debrisLedger();
  return {
    ndim: cfg.ndim,
    rootSize,
    blockSize,
    lo: domainLo(cfg),
    hi: domainHi(cfg),
    time: restart.time,
    steps: Math.round(restart.steps),
    levels,
    locations,
    data: {},
    meta: meta ? { format: SNAPSHOT_FORMAT, ...meta, masses: restart.masses, ...(restart.frame ? { frame: restart.frame } : {}), ...(restart.orbitOmega !== undefined ? { orbitOmega: restart.orbitOmega } : {}), ...(debris ? { debris } : {}), ...(mhdMeta ? { mhd: mhdMeta } : {}) } : undefined,
    ...(cfg.problem.geometry === 'cylindrical' && cfg.ndim < 3 ? { geometry: 'cylindrical' as const } : {}),
    ...(spherical(cfg) ? sphericalAxes(cfg, rootSize[0]) : {}),
  };
}

/**
 * A spherical run's axes as the file has them: (r, theta, phi) (Snapshot.x1rat). x1rat is the
 * ratio of the `root` cells of the root grid, as Athena++'s: on blocks, not the finest level's.
 */
function sphericalAxes(cfg: SimConfig, root: number): Pick<Snapshot, 'geometry' | 'lo' | 'hi' | 'x1rat'> {
  const g = sphGrid(cfg);
  const x1rat = g.dlog > 0 ? Math.exp((g.dlog * g.n) / root) : 1;
  // (3D, docs/numerics.md: theta from the cut, phi from -pi/2 to pi/2.)
  if (cfg.ndim === 3) return { geometry: 'spherical', lo: [g.rMin, g.thetaCut, -Math.PI / 2], hi: [g.rMax, Math.PI - g.thetaCut, Math.PI / 2], x1rat };
  return { geometry: 'spherical', lo: [g.rMin, 0, 0], hi: [g.rMax, Math.PI, 2 * Math.PI], x1rat };
}

/**
 * A spherical file and run, once the file is found to hold the run's grid (its r from the same
 * r_min to the same r_max, spaced the same way, and in 3D the same cones about the poles left
 * out): the fraction of the grid's cells along each axis at a code position (`code`, which the
 * mesh asks at: its cells' fractions times the box, src/spherical.ts sphSetup) and at a point
 * (r, theta, phi) (`coords`, which the setup is asked at). null for neither spherical; any
 * other pairing is refused, as its cells' places would mean something else.
 */
type Frac = (x: number, axis: number) => number;
function sphericalMatch(snap: Snapshot, problem: Problem): { code: Frac; coords: Frac } | null {
  const run = problem.geometry === 'spherical';
  const file = snap.geometry === 'spherical';
  if (!run && !file) return null;
  if (!run) throw new Error('this file holds a spherical (r, theta) run: load it with a spherical setup');
  if (!file) throw new Error('a spherical run starts only from a spherical file');
  const s = problem.sphere!;
  const rMin = s.rMin;
  const rMax = rMin + problem.box;
  const near = (a: number, b: number) => Math.abs(a - b) <= 1e-5 * Math.max(Math.abs(a), Math.abs(b), 1e-30);
  if (!near(snap.lo[0], rMin) || !near(snap.hi[0], rMax)) throw new Error(`the file's r runs from ${snap.lo[0]} to ${snap.hi[0]}, the run's from ${rMin} to ${rMax}`);
  const fileLog = (snap.x1rat ?? 1) !== 1;
  if (fileLog !== !!s.log) throw new Error(`the file's radial cells are spaced ${fileLog ? 'logarithmically' : 'uniformly'}, the run's ${s.log ? 'logarithmically' : 'uniformly'}`);
  if (snap.ndim === 3 && Math.abs(snap.lo[1] - (s.thetaCut ?? 0)) > 1e-5) {
    throw new Error(`the file leaves out cones of ${((snap.lo[1] * 180) / Math.PI).toFixed(3)} degrees about the poles, the run ${(((s.thetaCut ?? 0) * 180) / Math.PI).toFixed(3)}`);
  }
  const lo = domainLo({ problem });
  const t0 = snap.ndim === 3 ? (s.thetaCut ?? 0) : 0;
  const span = Math.log(rMax / rMin);
  return {
    code: (x, a) => (x - lo[a]) / problem.box,
    coords: (x, a) => (a === 0 ? (s.log ? Math.log(x / rMin) / span : (x - rMin) / problem.box) : a === 1 ? (x - t0) / (Math.PI - 2 * t0) : x / Math.PI + 0.5),
  };
}

/** What to change in a configuration so the run starts from a snapshot. */
export function restartFrom(snap: Snapshot, problem: Problem, adaptive: boolean, rootCells: number): Pick<SimConfig, 'problem' | 'restart'> {
  if (snap.globe) return { problem, restart: { globe: snap.globe, time: snap.time, steps: snap.steps, masses: [] } };
  const sampler = new SnapshotSampler(snap);
  const box = problem.box;
  // Fractions of the file's own box, from its lower corner (an octant's starts at the origin).
  const flo = snap.lo ?? [-box / 2, -box / 2, -box / 2];
  // A rectangular grid's file (a half or quadrant run, gridDims) is half the box along its
  // halved axes: fractions are of its own extent there.
  const side = [0, 1, 2].map((a) => (snap.hi ? snap.hi[a] - flo[a] : box));
  const sph = sphericalMatch(snap, problem);
  // (A spherical run's setup takes (r, theta, phi), its mesh code positions: sphericalMatch.)
  const frac = sph ? sph.code : (x: number, a: number) => (Math.abs(side[a] - box) < 1e-9 * box ? x / box - flo[a] / box : (x - flo[a]) / side[a]);
  const cellFrac = sph ? sph.coords : frac;
  const restart: Restart = { ...(snap.spacetime ? { spacetime: snap.spacetime } : {}), ...(snap.quantum ? { quantum: snap.quantum } : {}), time: snap.time, steps: snap.steps, masses: snap.meta?.masses ?? (snap.meta?.perturber ? [snap.meta.perturber] : undefined), debris: snap.meta?.debris, ...(snap.meta?.frame ? { frame: snap.meta.frame } : {}), ...(snap.meta?.orbitOmega !== undefined ? { orbitOmega: snap.meta.orbitOmega } : {}), ...(snap.particles ? { particles: snap.particles } : {}) };
  if (adaptive) {
    // Levels count from the root grid, and the file's root may not be the run's.
    const shift = Math.round(Math.log2(snap.rootSize[0] / rootCells));
    restart.levelAt = (x, y, z) => Math.max(0, sampler.level(frac(x, 0), frac(y, 1), frac(z, 2)) + shift);
  }
  // A magnetic field comes back face by face, which needs the grid it was saved on.
  let mhd = problem.mhd;
  if (mhd && adaptive && snap.view?.baked) {
    // A view that holds one field keeps no faces: its field is baked from the file (AmrSim.bake).
  } else if (mhd && adaptive) {
    // Blocks: each leaf's faces from the file, which must hold that very leaf (the mesh is
    // rebuilt from the file's levels, so it is the file's mesh).
    const faces = snap.faces;
    const shift = Math.round(Math.log2(snap.rootSize[0] / rootCells));
    if (!faces || shift !== 0 || snap.blockSize[0] !== BS) {
      throw new Error('a magnetized run on blocks restarts only from a file it wrote itself, with the same root grid');
    }
    const flat = snap.ndim === 2;
    const W = BS + 1;
    const per = W * W * (flat ? 1 : W);
    const index = new Map<string, number>();
    for (let b = 0; b < snap.levels.length; b++) index.set(`${snap.levels[b]}:${snap.locations[3 * b]},${snap.locations[3 * b + 1]},${flat ? 0 : snap.locations[3 * b + 2]}`, b);
    mhd = {
      block: (level, c) => {
        const b = index.get(`${level}:${c[0]},${c[1]},${flat ? 0 : c[2]}`);
        if (b === undefined) throw new Error(`the file has no block at level ${level}, [${c}]: a magnetized run restarts only on the mesh it was saved on`);
        const out = new Float32Array(per * 4);
        for (let t = 0; t < per; t++) for (let a = 0; a < 3; a++) out[4 * t + a] = faces[3 * (b * per + t) + a];
        return out;
      },
    };
  } else if (mhd) {
    const m = snap.meta?.mhd;
    const d = snap.data;
    if (!m || !d.Bf1 || !d.Bf2 || !d.Bf3 || m.n !== rootCells || snap.rootSize[0] !== rootCells) {
      throw new Error('a magnetized run restarts only from a file it wrote itself, on the same uniform grid');
    }
    mhd = {
      faces: (n, nz) => {
        if (n !== m.n || nz !== m.nz) throw new Error('a magnetized run restarts only on the grid it was saved on');
        // (A 1D run's grid has one row: snap.rootSize[1].)
        const ny = snap.rootSize[1] === 1 ? 1 : n;
        const fx = n + 1;
        const fz = nz === 1 ? 1 : nz + 1;
        const f = new Float32Array(fx * (ny + 1) * fz * 4);
        const texel = (i: number, j: number, k: number) => 4 * ((k * (ny + 1) + j) * fx + i);
        const B = [d.Bf1!, d.Bf2!, d.Bf3!];
        for (let k = 0; k < nz; k++)
          for (let j = 0; j < ny; j++)
            for (let i = 0; i < n; i++) for (let a = 0; a < 3; a++) f[texel(i, j, k) + a] = B[a][(k * ny + j) * n + i];
        m.upper.forEach((plane, a) => {
          if (!plane.length) return;
          const [l1, l2] = a === 2 ? [n, ny] : a === 0 ? [ny, nz] : [n, nz];
          for (let q = 0; q < l2; q++)
            for (let p = 0; p < l1; p++) {
              const t = a === 0 ? texel(n, p, q) : a === 1 ? texel(p, ny, q) : texel(p, q, nz);
              f[t + a] = plane[q * l1 + p];
            }
        });
        return f;
      },
    };
  }
  return {
    // The same preset, except that its initial conditions are read out of the snapshot.
    // (Its obstacles and inflow are not in the file: they come from the preset again.)
    problem: {
      ...problem,
      ...(mhd ? { mhd } : {}),
      init: (n, eos, ndim, params) => {
        const preset = problem.init(n, eos, ndim, params);
        return (x, y, z) => {
          const { solid, fixed, X } = preset(x, y, z);
          // Species the file lacks start as the preset has them.
          const w = sampler.prim(cellFrac(x, 0), cellFrac(y, 1), cellFrac(z, 2), problem.species);
          return { ...w, X: w.X ?? X, solid, fixed };
        };
      },
    },
    restart,
  };
}
