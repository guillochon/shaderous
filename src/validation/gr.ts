// General-relativistic hydrodynamics on the GPU (docs/numerics.md section 31;
// gr/metric.wgsl, hydro/sr.wgsl): gas on a black hole's fixed Kerr-Schild metric against the
// steady solutions it should hold, the Bondi-Michel inflow and the Fishbone-Moncrief torus
// (reference/gr_solutions.ts), and a ring of gas on circular geodesics.
// Registered through validation/frames.ts.
import { capture } from '../io/capture';
import { OUTFLOW, PERIODIC, REFLECT } from '../problems/boundaries';
import { all, type Problem } from '../problems/types';
import { keplerOmega, metricAt, type BlackHole, type MetricAt } from '../reference/gr_metric';
import { bondi, fmTorus } from '../reference/gr_solutions';
import { kinematics, recover, recoverHydro, type GrPrim } from '../reference/grmhd';
import { tov } from '../reference/tov';
import { conformallyFlat, type MetricField } from '../gr/stored';
import { grCell as cellOf } from '../setup/parts/flows/gr';
import type { Sim, SimConfig } from '../sim';
import { withAmr, withSim, type TestDef } from './tests';

type V3 = [number, number, number];

/** Gas around a hole at the origin of a box of side `box`, from the reference's gas at each point. */
const grProblem = (id: string, tEnd: number, box: number, gamma: number, bh: BlackHole, gas: (x: V3, m: MetricAt) => GrPrim): Problem =>
  ({
    id, label: id, blurb: '', eos: 'ideal', eosParams: { gamma }, bcLo: all(OUTFLOW), bcHi: all(OUTFLOW),
    gravity: 'off', G: 0, box, tEnd, supports2d: false,
    init: () => (x: number, y: number, z: number) => {
      const m = metricAt(bh, [x, y, z]);
      return cellOf(gas([x, y, z], m), m);
    },
  }) as Problem;

/** The solver the runs here take unless told: HLLE, or HLLD ('hllc') while grmhd-hlld reruns the magnetized ones. */
let RIEMANN: SimConfig['riemann'] = 'hll';
const GR = (bh: BlackHole, excise: number, outer?: number): Partial<SimConfig> => ({
  relativity: 'general', metric: { mass: bh.mass, spin: bh.spin, excise, outer }, riemann: RIEMANN, limiter: 'mc', cfl: 0.4, ndim: 3, rhoFloor: 1e-12, pFloor: 1e-16,
});

/** The same on the stored metric (gr/stored.ts) sampled from the hole's own: what a run's `over` takes. */
const STORED = (bh: BlackHole, excise: number, outer?: number): Partial<SimConfig> => ({ metric: { mass: bh.mass, spin: bh.spin, excise, outer, stored: 'kerr-schild' } });

interface GrCell { x: V3; r: number; q: GrPrim; held: boolean }
/** Every cell of a run: its place from the hole, its Kerr-Schild radius, and its gas recovered in float64. */
async function cellsOf(sim: Sim, bh: BlackHole): Promise<GrCell[]> {
  const { u1, u2 } = await sim.readState();
  const n = sim.cfg.n;
  const dx = sim.cfg.problem.box / n;
  const gamma = sim.cfg.eosParams.gamma;
  const out: GrCell[] = [];
  for (let q = 0; q < n * n * n; q++) {
    const x: V3 = [((q % n) + 0.5) * dx - sim.cfg.problem.box / 2, ((Math.floor(q / n) % n) + 0.5) * dx - sim.cfg.problem.box / 2, (Math.floor(q / (n * n)) + 0.5) * dx - sim.cfg.problem.box / 2];
    const m = metricAt(bh, x);
    const o = 4 * q;
    const rec = recoverHydro({ D: u1[o], S: [u1[o + 1], u1[o + 2], u1[o + 3]], E: u2[o], B: [0, 0, 0] }, m, gamma);
    out.push({ x, r: m.r, q: rec, held: Math.abs(u2[o + 3]) > 0.5 });
  }
  return out;
}

/** The Bondi flow held for `t`: the L1 error of the density over rLo < r < rHi, relative, and the largest. */
async function bondiRun(gpu: Parameters<TestDef['run']>[0], n: number, t: number, over: Partial<SimConfig> = {}) {
  const bh = { mass: 1, spin: 0 };
  const gamma = 4 / 3;
  const flow = bondi(bh, { rCrit: 8, K: 1, gamma });
  const box = 16;
  const pr = grProblem('gr-bondi', t, box, gamma, bh, (x) => flow(x));
  return withSim(gpu, pr, n, { ...GR(bh, 1.2, 7.4), ...over }, async (sim) => {
    const steps = await sim.runToEnd();
    const d = await sim.diagnostics();
    const cells = await cellsOf(sim, bh);
    let sum = 0;
    let cnt = 0;
    let worst = 0;
    let inner = 0;
    for (const c of cells) {
      if (c.held) continue;
      const e = Math.abs(c.q.rho / flow(c.x).rho - 1);
      if (c.r > 3 && c.r < 7) {
        sum += e;
        cnt++;
        worst = Math.max(worst, e);
      } else if (c.r > 1.7 && c.r <= 3) inner = Math.max(inner, e);
    }
    // The tally through the horizon against the flow's own rates (as bondiFieldRun).
    const xh: V3 = [2.25, 0, 0];
    const qh = flow(xh);
    const kh = kinematics({ ...qh, B: [0, 0, 0] }, metricAt(bh, xh));
    const mdot = -4 * Math.PI * 2.25 ** 2 * qh.rho * kh.ui[0];
    const hole = d.hole!;
    return { l1: sum / cnt, worst, inner, steps, floored: d.floored, t: d.t, mdot: hole.mdot / mdot - 1, edot: hole.edot / hole.mdot / ((1 + (gamma / (gamma - 1)) * qh.p / qh.rho) * kh.mut) - 1 };
  });
}

/**
 * The Bondi flow of bondiRun on refined blocks, `levels` levels below a finest cell of box / n:
 * the density's error over 3 M < r < 7 M weighed by volume, the cells' sizes there, the mass.
 */
async function bondiAmrRun(gpu: Parameters<TestDef['run']>[0], n: number, t: number, levels: number, box = 32, rOut = 15, rHi = 12) {
  const bh = { mass: 1, spin: 0 };
  const gamma = 4 / 3;
  const flow = bondi(bh, { rCrit: 8, K: 1, gamma });
  const pr = grProblem('gr-amr-bondi', t, box, gamma, bh, (x) => flow(x));
  return withAmr(gpu, pr, n, { ...GR(bh, 1.2, rOut), amrLevels: levels }, async (sim) => {
    const steps = await sim.runToEnd();
    const d = await sim.diagnostics();
    const c = await sim.readLeaves();
    let sum = 0;
    let vol = 0;
    let worst = 0;
    let fine = Infinity;
    let coarse = 0;
    let bad = 0;
    let dmin = Infinity;
    let dmax = 0;
    for (let q = 0; q < c.count; q++) {
      dmin = Math.min(dmin, c.dx[q]);
      dmax = Math.max(dmax, c.dx[q]);
      const x: V3 = [c.x[q], c.y[q], c.z[q]];
      const m = metricAt(bh, x);
      if (!Number.isFinite(c.u1[4 * q] + c.u2[4 * q])) bad++;
      if (Math.abs(c.u2[4 * q + 3]) > 0.5 || !(m.r > 3 && m.r < rHi)) continue;
      const rec = recoverHydro({ D: c.u1[4 * q], S: [c.u1[4 * q + 1], c.u1[4 * q + 2], c.u1[4 * q + 3]], E: c.u2[4 * q], B: [0, 0, 0] }, m, gamma);
      const e = Math.abs(rec.rho / flow(x).rho - 1);
      const v = c.dx[q] ** 3;
      sum += e * v;
      vol += v;
      worst = Math.max(worst, e);
      fine = Math.min(fine, c.dx[q]);
      coarse = Math.max(coarse, c.dx[q]);
    }
    // The tally through the horizon against the flow's own rate (as bondiRun).
    const xh: V3 = [2.25, 0, 0];
    const qh = flow(xh);
    const kh = kinematics({ ...qh, B: [0, 0, 0] }, metricAt(bh, xh));
    const mdot = d.hole!.mdot / (-4 * Math.PI * 2.25 ** 2 * qh.rho * kh.ui[0]) - 1;
    return { mdot, dmin, dmax, regrids: sim.regrids, l1: sum / vol, worst, fine, coarse, bad, steps, cells: c.count, floored: d.floored, t: d.t };
  });
}

/**
 * The Bondi flow threaded by a radial field, B^i = C x^i / r^3 (a split-free monopole: the flow
 * is along the field, which then exerts no force, so the gas's solution is the same and the field
 * stays as it is). Each face holds the exact flux through it (the solid angle it subtends at the
 * hole), so the field's divergence starts at rounding. `beta`: the gas pressure over b^2 / 2 at
 * r = 3 M. The errors of the density as bondiRun's, and of the radial field over the same shell.
 */
async function bondiFieldRun(gpu: Parameters<TestDef['run']>[0], n: number, t: number, beta: number) {
  const bh = { mass: 1, spin: 0 };
  const gamma = 4 / 3;
  const flow = bondi(bh, { rCrit: 8, K: 1, gamma });
  const box = 16;
  const dx = box / n;
  // C from beta at r = 3: b^2 of the unit monopole there.
  const x3: V3 = [3, 0, 0];
  const q3 = flow(x3);
  const b2 = kinematics({ ...q3, B: [1 / 9, 0, 0] }, metricAt(bh, x3)).b2;
  const C = Math.sqrt((2 * q3.p) / (beta * b2));
  const corner = (X: number, u: number, v: number) => (X === 0 ? 0 : Math.atan((u * v) / (X * Math.sqrt(X * X + u * u + v * v))));
  const face = (axis: number, x: number, y: number, z: number) => {
    const c = [x, y, z];
    const X = c[axis];
    const u = c[(axis + 1) % 3];
    const v = c[(axis + 2) % 3];
    const h = dx / 2;
    return (C * (corner(X, u + h, v + h) - corner(X, u - h, v + h) - corner(X, u + h, v - h) + corner(X, u - h, v - h))) / (dx * dx);
  };
  const pr = { ...grProblem('grmhd-bondi', t, box, gamma, bh, (x) => flow(x)), mhd: { face: () => face } } as Problem;
  return withSim(gpu, pr, n, GR(bh, 1.2, 7.4), async (sim) => {
    const steps = await sim.runToEnd();
    const d = await sim.diagnostics();
    const { u1, u2 } = await sim.readState();
    const f = await sim.mhd!.readFaces(sim.cur);
    const texel = (i: number, j: number, k: number) => 4 * ((k * (n + 1) + j) * (n + 1) + i);
    let sum = 0;
    let bsum = 0;
    let cnt = 0;
    let worst = 0;
    let bworst = 0;
    let sigma = 0;
    let floored = 0;
    // The field's divergence over the cells outside the excised sphere (the monopole's charge is in the eight cells at the center), as a share of |B| / dx there.
    let div = 0;
    for (let k = 0; k < n; k++)
      for (let j = 0; j < n; j++)
        for (let i = 0; i < n; i++) {
          const x: V3 = [(i + 0.5) * dx - box / 2, (j + 0.5) * dx - box / 2, (k + 0.5) * dx - box / 2];
          const m = metricAt(bh, x);
          const B: V3 = [0.5 * (f[texel(i, j, k)] + f[texel(i + 1, j, k)]), 0.5 * (f[texel(i, j, k) + 1] + f[texel(i, j + 1, k) + 1]), 0.5 * (f[texel(i, j, k) + 2] + f[texel(i, j, k + 1) + 2])];
          if (m.r > 1.2) div = Math.max(div, Math.abs(f[texel(i + 1, j, k)] - f[texel(i, j, k)] + f[texel(i, j + 1, k) + 1] - f[texel(i, j, k) + 1] + f[texel(i, j, k + 1) + 2] - f[texel(i, j, k) + 2]) / Math.hypot(...B));
          if (!(m.r > 3 && m.r < 7)) continue;
          const o = 4 * ((k * n + j) * n + i);
          const rec = recover({ D: u1[o], S: [u1[o + 1], u1[o + 2], u1[o + 3]], E: u2[o], B }, m, gamma);
          if (rec.floored) floored++;
          const e = Math.abs(rec.rho / flow(x).rho - 1);
          const Br = ((B[0] * x[0] + B[1] * x[1] + B[2] * x[2]) * m.r) / C;
          const eb = Math.abs(Br - 1);
          sum += e;
          bsum += eb;
          cnt++;
          worst = Math.max(worst, e);
          bworst = Math.max(bworst, eb);
          sigma = Math.max(sigma, kinematics({ rho: rec.rho, u: rec.u, p: rec.p, B }, m).b2 / rec.rho);
        }
    // The tally through the horizon (mhd/diagnostics.wgsl) against the flow's own: the rest mass
    // 4 pi r^2 rho (-u^r), the same at every radius, and half the monopole's flux, 2 pi C.
    const xh: V3 = [2.25, 0, 0];
    const qh = flow(xh);
    const mdot = -4 * Math.PI * 2.25 ** 2 * qh.rho * kinematics({ ...qh, B: [0, 0, 0] }, metricAt(bh, xh)).ui[0];
    const hole = d.hole!;
    // (The energy per unit rest mass going in: the flow's Bernoulli constant h (-u_t); the field along the flow carries none.)
    const bern = (1 + (gamma / (gamma - 1)) * qh.p / qh.rho) * kinematics({ ...qh, B: [0, 0, 0] }, metricAt(bh, xh)).mut;
    return { l1: sum / cnt, worst, field: bsum / cnt, fieldWorst: bworst, sigma, steps, floored, t: d.t, divB: div, mdot: hole.mdot / mdot - 1, flux: hole.flux / (2 * Math.PI * C) - 1, wMax: d.maxMach, edot: hole.edot / hole.mdot / bern - 1, ldot: hole.ldot / hole.mdot };
  });
}

/**
 * The inflow along a monopole of bondiFieldRun on refined blocks, as bondiAmrRun: the density's
 * error over 3 M < r < rHi by volume (each cell recovered with the monopole's own field at its
 * center, which the flow leaves as it is), and the tallies through the horizon.
 */
async function bondiFieldAmrRun(gpu: Parameters<TestDef['run']>[0], n: number, t: number, levels: number, beta: number, box = 32, rOut = 15, rHi = 12, over: Partial<SimConfig> = {}) {
  const bh = { mass: 1, spin: 0 };
  const gamma = 4 / 3;
  const flow = bondi(bh, { rCrit: 8, K: 1, gamma });
  const dx = box / n;
  const x3: V3 = [3, 0, 0];
  const q3 = flow(x3);
  const C = Math.sqrt((2 * q3.p) / (beta * kinematics({ ...q3, B: [1 / 9, 0, 0] }, metricAt(bh, x3)).b2));
  const corner = (X: number, u: number, v: number) => (X === 0 ? 0 : Math.atan((u * v) / (X * Math.sqrt(X * X + u * u + v * v))));
  // (The flux through a face of the finest cells: a coarser face is the mean of its four.)
  const face = (axis: number, x: number, y: number, z: number) => {
    const c = [x, y, z];
    const X = c[axis];
    const u = c[(axis + 1) % 3];
    const v = c[(axis + 2) % 3];
    const h = dx / 2;
    return (C * (corner(X, u + h, v + h) - corner(X, u - h, v + h) - corner(X, u + h, v - h) + corner(X, u - h, v - h))) / (dx * dx);
  };
  const pr = { ...grProblem('grmhd-amr-bondi', t, box, gamma, bh, (x) => flow(x)), mhd: { face: () => face } } as Problem;
  return withAmr(gpu, pr, n, { ...GR(bh, 1.2, rOut), amrLevels: levels, ...over }, async (sim) => {
    // (The monopole's charge is in the eight cells at the center, held: the largest divergence
    // is theirs, and stays as it started if the faces around every other cell keep theirs.)
    const div0 = (await sim.diagnostics()).magnetic?.divB ?? -1;
    const steps = await sim.runToEnd();
    // (Per-block timesteps: the slowest bin in use, and the block updates done against those of one timestep.)
    const binsNow = await sim.readBins();
    const topBin = Math.max(...sim.tree.leaves().map((l) => binsNow[l.slot]));
    const work = over.timeBins ? await sim.binWork() : null;
    const d = await sim.diagnostics();
    const c = await sim.readLeaves();
    let sum = 0;
    let vol = 0;
    let worst = 0;
    let fine = Infinity;
    let coarse = 0;
    let bad = 0;
    for (let q = 0; q < c.count; q++) {
      const x: V3 = [c.x[q], c.y[q], c.z[q]];
      const m = metricAt(bh, x);
      if (!Number.isFinite(c.u1[4 * q] + c.u2[4 * q])) bad++;
      if (Math.abs(c.u2[4 * q + 3]) > 0.5 || !(m.r > 3 && m.r < rHi)) continue;
      const B: V3 = [(C * x[0]) / m.r ** 3, (C * x[1]) / m.r ** 3, (C * x[2]) / m.r ** 3];
      const rec = recover({ D: c.u1[4 * q], S: [c.u1[4 * q + 1], c.u1[4 * q + 2], c.u1[4 * q + 3]], E: c.u2[4 * q], B }, m, gamma);
      const e = Math.abs(rec.rho / flow(x).rho - 1);
      const v = c.dx[q] ** 3;
      sum += e * v;
      vol += v;
      worst = Math.max(worst, e);
      fine = Math.min(fine, c.dx[q]);
      coarse = Math.max(coarse, c.dx[q]);
    }
    // A saved state's primitives from the blocks (io/capture.ts): the proper density and
    // pressure recovered with each leaf cell's metric and field, against the flow's.
    const snap = (await capture(sim)).data;
    let ssum = 0;
    let psum = 0;
    for (let q = 0; q < c.count; q++) {
      const x: V3 = [c.x[q], c.y[q], c.z[q]];
      const r = metricAt(bh, x).r;
      if (Math.abs(c.u2[4 * q + 3]) > 0.5 || !(r > 3 && r < rHi)) continue;
      const v = c.dx[q] ** 3;
      ssum += v * Math.abs(snap.rho![q] / flow(x).rho - 1);
      psum += v * Math.abs(snap.press![q] / flow(x).p - 1);
    }
    const xh: V3 = [2.25, 0, 0];
    const qh = flow(xh);
    const mdot = -4 * Math.PI * 2.25 ** 2 * qh.rho * kinematics({ ...qh, B: [0, 0, 0] }, metricAt(bh, xh)).ui[0];
    const hole = d.hole!;
    return { topBin, work: work ? work.updates / work.single : 1, snapRho: ssum / vol, snapP: psum / vol, l1: sum / vol, worst, fine, coarse, bad, steps, cells: c.count, floored: d.floored, t: d.t, regrids: sim.regrids, divB: (d.magnetic?.divB ?? -1) / div0 - 1, eMag: d.magnetic?.eMag ?? 0, mdot: hole.mdot / mdot - 1, flux: hole.flux / (2 * Math.PI * C) - 1 };
  });
}

/**
 * A flow about a hole in an axisymmetric (R, z) run (stage 5): the plane y = 0 of the Cartesian
 * Kerr-Schild coordinates, R to `box` and z to half of it either way, the gas's velocity along
 * (R, z, phi).
 */
const rzProblem = (id: string, tEnd: number, box: number, gamma: number, bh: BlackHole, gas: (x: V3, m: MetricAt) => GrPrim): Problem =>
  ({
    id, label: id, blurb: '', eos: 'ideal', eosParams: { gamma }, bcLo: [REFLECT, OUTFLOW, PERIODIC], bcHi: [OUTFLOW, OUTFLOW, PERIODIC],
    gravity: 'off', G: 0, box, tEnd, supports2d: true, geometry: 'cylindrical',
    init: () => (R: number, z: number) => {
      const m = metricAt(bh, [R, 0, z]);
      const q = cellOf(gas([R, 0, z], m), m);
      return { ...q, vy: q.vz, vz: q.vy };
    },
  }) as Problem;

/** The cells of an (R, z) run: as cellsOf, each at (R, 0, z) with its gas's velocity along (x, y, z) there. */
async function cellsOfRz(sim: Sim, bh: BlackHole): Promise<GrCell[]> {
  const { u1, u2 } = await sim.readState();
  const n = sim.cfg.n;
  const dx = sim.cfg.problem.box / n;
  const gamma = sim.cfg.eosParams.gamma;
  const out: GrCell[] = [];
  for (let q = 0; q < n * n; q++) {
    const x: V3 = [((q % n) + 0.5) * dx, 0, (Math.floor(q / n) + 0.5) * dx - sim.cfg.problem.box / 2];
    const m = metricAt(bh, x);
    const o = 4 * q;
    const rec = recoverHydro({ D: u1[o], S: [u1[o + 1], u1[o + 3], u1[o + 2]], E: u2[o], B: [0, 0, 0] }, m, gamma);
    out.push({ x, r: m.r, q: { rho: rec.rho, u: rec.u, p: rec.p, B: [0, 0, 0] }, held: u2[o + 3] !== 0 });
  }
  return out;
}

/** As cellsOfRz with a magnetic field: each cell's field (along x, y, z at its place) from its faces, weighed as mhd/bcell.wgsl does. */
async function cellsOfRzField(sim: Sim, bh: BlackHole): Promise<GrCell[]> {
  const { u1, u2 } = await sim.readState();
  const f = await sim.mhd!.readFaces(sim.cur);
  const n = sim.cfg.n;
  const dx = sim.cfg.problem.box / n;
  const gamma = sim.cfg.eosParams.gamma;
  const texel = (i: number, j: number) => 4 * (j * (n + 1) + i);
  const out: GrCell[] = [];
  for (let j = 0; j < n; j++)
    for (let i = 0; i < n; i++) {
      const x: V3 = [(i + 0.5) * dx, 0, (j + 0.5) * dx - sim.cfg.problem.box / 2];
      const m = metricAt(bh, x);
      const o = 4 * (j * n + i);
      const held = u2[o + 3] !== 0;
      const br = (i * f[texel(i, j)] + (i + 1) * f[texel(i + 1, j)]) / (2 * i + 1);
      const B: V3 = held ? [0, 0, 0] : [br, f[texel(i, j) + 2], 0.5 * (f[texel(i, j) + 1] + f[texel(i, j + 1) + 1])];
      const rec = recover({ D: u1[o], S: [u1[o + 1], u1[o + 3], u1[o + 2]], E: u2[o], B }, m, gamma);
      out.push({ x, r: m.r, q: { rho: rec.rho, u: rec.u, p: rec.p, B }, held });
    }
  return out;
}

/**
 * The magnetized Bondi flow of bondiFieldRun in (R, z): the monopole's faces from its flux
 * function Psi = -C z / r (B_R = -d_z Psi / R, B_z = d_R Psi / R, each face holding the exact
 * flux through it), n cells to R = 16.
 */
async function bondiFieldRzRun(gpu: Parameters<TestDef['run']>[0], n: number, t: number, beta: number) {
  const bh = { mass: 1, spin: 0 };
  const gamma = 4 / 3;
  const flow = bondi(bh, { rCrit: 8, K: 1, gamma });
  const box = 16;
  const dx = box / n;
  const x3: V3 = [3, 0, 0];
  const q3 = flow(x3);
  const C = Math.sqrt((2 * q3.p) / (beta * kinematics({ ...q3, B: [1 / 9, 0, 0] }, metricAt(bh, x3)).b2));
  const psi = (R: number, z: number) => { const r = Math.hypot(R, z); return r > 0 ? (-C * z) / r : 0; };
  const face = (axis: number, R: number, z: number) => {
    const h = dx / 2;
    if (axis === 0) return R > 1e-9 * dx ? -(psi(R, z + h) - psi(R, z - h)) / (R * dx) : 0;
    if (axis === 1) return (psi(R + h, z) - psi(R - h, z)) / (R * dx);
    return 0;
  };
  const pr = { ...rzProblem('grmhd-rz-bondi', t, box, gamma, bh, (x) => flow(x)), mhd: { face: () => face } } as Problem;
  return withSim(gpu, pr, n, { ...GR(bh, 1.2, 7.4), ndim: 2 }, async (sim) => {
    const steps = await sim.runToEnd();
    const d = await sim.diagnostics();
    const cells = await cellsOfRzField(sim, bh);
    let sum = 0;
    let bsum = 0;
    let cnt = 0;
    let worst = 0;
    let bphi = 0;
    for (const c of cells) {
      if (c.held || !(c.r > 3 && c.r < 7)) continue;
      const e = Math.abs(c.q.rho / flow(c.x).rho - 1);
      const br = (c.q.B[0] * c.x[0] + c.q.B[2] * c.x[2]) / c.r;
      sum += e * c.x[0];
      bsum += Math.abs((br * c.r * c.r) / C - 1) * c.x[0];
      cnt += c.x[0];
      worst = Math.max(worst, e);
      bphi = Math.max(bphi, Math.abs(c.q.B[1]) * c.r * c.r / C);
    }
    const xh: V3 = [2.25, 0, 0];
    const qh = flow(xh);
    const mdot = -4 * Math.PI * 2.25 ** 2 * qh.rho * kinematics({ ...qh, B: [0, 0, 0] }, metricAt(bh, xh)).ui[0];
    const hole = d.hole!;
    // A saved state's primitives (io/capture.ts): the proper density and pressure of the gas
    // recovered with the metric and the field, against the flow's.
    const snap = (await capture(sim)).data;
    let ssum = 0;
    let psum = 0;
    for (let q = 0; q < cells.length; q++) {
      const c = cells[q];
      if (c.held || !(c.r > 3 && c.r < 7)) continue;
      ssum += Math.abs(snap.rho![q] / flow(c.x).rho - 1) * c.x[0];
      psum += Math.abs(snap.press![q] / flow(c.x).p - 1) * c.x[0];
    }
    return { snapRho: ssum / cnt, snapP: psum / cnt, l1: sum / cnt, worst, field: bsum / cnt, bphi, steps, floored: d.floored, divB: d.magnetic!.divB, mdot: hole.mdot / mdot - 1, flux: hole.flux / (2 * Math.PI * C) - 1 };
  });
}

/** The Bondi-Michel flow of bondiRun in (R, z), n cells to R = 16: the same measures, and the momentum about the axis. */
async function bondiRzRun(gpu: Parameters<TestDef['run']>[0], n: number, t: number) {
  const bh = { mass: 1, spin: 0 };
  const gamma = 4 / 3;
  const flow = bondi(bh, { rCrit: 8, K: 1, gamma });
  const pr = rzProblem('gr-rz-bondi', t, 16, gamma, bh, (x) => flow(x));
  return withSim(gpu, pr, n, { ...GR(bh, 1.2, 7.4), ndim: 2 }, async (sim) => {
    const steps = await sim.runToEnd();
    const d = await sim.diagnostics();
    const cells = await cellsOfRz(sim, bh);
    let sum = 0;
    let cnt = 0;
    let worst = 0;
    let spin = 0;
    for (const c of cells) {
      if (c.held) continue;
      const e = Math.abs(c.q.rho / flow(c.x).rho - 1);
      if (c.r > 3 && c.r < 7) {
        // (Each ring weighs its volume.)
        sum += e * c.x[0];
        cnt += c.x[0];
        worst = Math.max(worst, e);
        spin = Math.max(spin, Math.abs(c.q.u[1]));
      }
    }
    const xh: V3 = [2.25, 0, 0];
    const qh = flow(xh);
    const kh = kinematics({ ...qh, B: [0, 0, 0] }, metricAt(bh, xh));
    const mdot = -4 * Math.PI * 2.25 ** 2 * qh.rho * kh.ui[0];
    const hole = d.hole!;
    return { l1: sum / cnt, worst, spin, steps, floored: d.floored, t: d.t, mdot: hole.mdot / mdot - 1, edot: hole.edot / hole.mdot / ((1 + (gamma / (gamma - 1)) * qh.p / qh.rho) * kh.mut) - 1 };
  });
}

/**
 * A Fishbone-Moncrief torus about a hole of spin 0.9375 (inner edge 5 M, pressure maximum 9 M: it
 * reaches 18.9 M in the plane and 5.4 M above it), in thin gas at rest to the slicing's observers,
 * which falls in. After `orbits` turns of the pressure maximum: the density's change summed over
 * the grid as a share of the torus's mass, the largest density, and the change of the mass.
 */
async function torusRun(gpu: Parameters<TestDef['run']>[0], n: number, orbits: number, over: Partial<SimConfig> = {}) {
  const bh = { mass: 1, spin: 0.9375 };
  const gamma = 4 / 3;
  const torus = fmTorus(bh, { rIn: 5, rMax: 9, gamma });
  const period = (2 * Math.PI) / keplerOmega(bh, 9);
  const air = (m: MetricAt): GrPrim => ({ rho: 1e-6 * m.r ** -1.5, u: [0, 0, 0], p: 1e-9 * m.r ** -2.5, B: [0, 0, 0] });
  const pr = grProblem('gr-torus', orbits * period, 48, gamma, bh, (x, m) => torus.at(x) ?? air(m));
  return withSim(gpu, pr, n, { ...GR(bh, 1.0), ...over }, async (sim) => {
    const a = await cellsOf(sim, bh);
    const steps = await sim.runToEnd();
    const d = await sim.diagnostics();
    const b = await cellsOf(sim, bh);
    let diff = 0;
    let m0 = 0;
    let m1 = 0;
    let peak = 0;
    let peak0 = 0;
    let wmax = 0;
    for (let q = 0; q < a.length; q++) {
      if (a[q].held) continue;
      diff += Math.abs(b[q].q.rho - a[q].q.rho);
      m0 += a[q].q.rho;
      m1 += b[q].q.rho;
      peak = Math.max(peak, b[q].q.rho);
      peak0 = Math.max(peak0, a[q].q.rho);
      wmax = Math.max(wmax, Math.hypot(...b[q].q.u));
    }
    return { l1: diff / m0, mass: m1 / m0 - 1, peak, peak0, steps, floored: d.floored, t: d.t, umax: wmax };
  });
}

/**
 * The torus of torusRun in (R, z), n cells to R = 48 M (the 3D run's cell at the same n): the
 * same measures with each ring weighed by its volume, and the change of the angular momentum
 * about the axis, sum of R S_phi over the volume, which the lever arm conserves.
 */
async function torusRzRun(gpu: Parameters<TestDef['run']>[0], n: number, orbits: number, floors?: [number, number], over: Partial<SimConfig> = {}) {
  const bh = { mass: 1, spin: 0.9375 };
  const gamma = 4 / 3;
  const torus = fmTorus(bh, { rIn: 5, rMax: 9, gamma });
  const period = (2 * Math.PI) / keplerOmega(bh, 9);
  const air = (m: MetricAt): GrPrim => ({ rho: 1e-6 * m.r ** -1.5, u: [0, 0, 0], p: 1e-9 * m.r ** -2.5, B: [0, 0, 0] });
  const pr = rzProblem('gr-rz-torus', orbits * period, 48, gamma, bh, (x, m) => torus.at(x) ?? air(m));
  return withSim(gpu, pr, n, { ...GR(bh, 1.0), ndim: 2, ...(floors ? { rhoFloor: floors[0], pFloor: floors[1] } : {}), ...over }, async (sim) => {
    const a = await cellsOfRz(sim, bh);
    const ang = async () => {
      const { u1 } = await sim.readState();
      let s = 0;
      for (let q = 0; q < n * n; q++) if (!a[q].held) s += a[q].x[0] * a[q].x[0] * u1[4 * q + 3];
      return s;
    };
    const l0 = await ang();
    const steps = await sim.runToEnd();
    const d = await sim.diagnostics();
    const b = await cellsOfRz(sim, bh);
    const l1 = await ang();
    let diff = 0;
    let m0 = 0;
    let m1 = 0;
    let peak = 0;
    let peak0 = 0;
    // (The air far out: the mean of its density over what it started with, beyond 30 M.)
    let far = 0;
    let nfar = 0;
    for (let q = 0; q < a.length; q++) {
      if (a[q].held) continue;
      const R = a[q].x[0];
      if (a[q].r > 30 && a[q].q.rho < 1e-7) {
        far += b[q].q.rho / a[q].q.rho;
        nfar++;
      }
      diff += R * Math.abs(b[q].q.rho - a[q].q.rho);
      m0 += R * a[q].q.rho;
      m1 += R * b[q].q.rho;
      peak = Math.max(peak, b[q].q.rho);
      peak0 = Math.max(peak0, a[q].q.rho);
    }
    return { far: far / nfar, l1: diff / m0, mass: m1 / m0 - 1, peak, peak0, steps, floored: d.floored, t: d.t, ang: l1 / l0 - 1, mdot: d.hole!.mdot };
  });
}

/**
 * The magnetized torus of grmhd-torus in (R, z), n cells to R = 48 M, for one turn of its
 * pressure maximum: the growth of the magnetic energy, the changes of the mass and of the
 * angular momentum about the axis (sum of R S_phi, the gas's and the field's), the divergence.
 */
async function torusFieldRzRun(gpu: Parameters<TestDef['run']>[0], n: number) {
  const { pr, bh, box } = torusFieldRzProblem();
  const dx = box / n;
  return withSim(gpu, pr, n, { ...GR(bh, 1.0), ndim: 2 }, async (sim) => {
    const sums = async () => {
      const { u1, u2 } = await sim.readState();
      let m = 0;
      let l = 0;
      let bad = 0;
      for (let q = 0; q < n * n; q++) {
        const R = ((q % n) + 0.5) * dx;
        if (!Number.isFinite(u1[4 * q] + u1[4 * q + 3] + u2[4 * q])) bad++;
        if (u2[4 * q + 3] !== 0) continue;
        m += R * u1[4 * q];
        l += R * R * u1[4 * q + 3];
      }
      return { m, l, bad };
    };
    const a = await sums();
    const d0 = await sim.diagnostics();
    const steps = await sim.runToEnd();
    const d = await sim.diagnostics();
    const b = await sums();
    return { growth: d.magnetic!.eMag / d0.magnetic!.eMag, mass: b.m / a.m - 1, ang: b.l / a.l - 1, divB: d.magnetic!.divB, bad: b.bad, steps, wMax: d.maxMach, mdot: d.hole!.mdot };
  });
}

/**
 * The magnetorotational instability in the torus of grmhd-rz-torus: a uniform vertical field B0
 * through the torus's dense part (from A_phi = B0 R^2 w / 2, w rising from 0 to 1 between
 * densities of 0.1 and 0.4 of the peak, so the field closes inside the torus and the thin gas
 * has none), which the orbits do not wind up where it is uniform. The radial field there starts
 * at zero and grows as the channel modes do. Returns, every `dt`, the root mean square of B_R
 * and of B_phi over B0 in the cells with 8 M < R < 10 M and |z| < 1 M.
 */
async function mriRzRun(gpu: Parameters<TestDef['run']>[0], n: number, tEnd: number, dt: number, B0: number, over: Partial<SimConfig> = {}) {
  const bh = { mass: 1, spin: 0.9375 };
  const gamma = 4 / 3;
  const box = 48;
  const torus = fmTorus(bh, { rIn: 5, rMax: 9, gamma });
  const air = (m: MetricAt): GrPrim => ({ rho: 1e-6 * m.r ** -1.5, u: [0, 0, 0], p: 1e-9 * m.r ** -2.5, B: [0, 0, 0] });
  const w = (R: number, z: number) => {
    const s = Math.min(1, Math.max(0, ((torus.at([R, 0, z])?.rho ?? 0) - 0.1) / 0.3));
    return s * s * (3 - 2 * s);
  };
  const pr = {
    ...rzProblem('grmhd-rz-mri', dt, box, gamma, bh, (x, m) => torus.at(x) ?? air(m)),
    bcLo: [REFLECT, 3, PERIODIC], bcHi: [3, 3, PERIODIC],
    mhd: { potential: () => (R: number, z: number): V3 => [0, 0, 0.5 * B0 * R * w(R, z)] },
  } as Problem;
  const dx = box / n;
  return withSim(gpu, pr, n, { ...GR(bh, 1.0), ndim: 2, ...over }, async (sim) => {
    const tx = (i: number, j: number) => 4 * (j * (n + 1) + i);
    const amp = async () => {
      const f = await sim.mhd!.readFaces(sim.cur);
      let sr = 0;
      let sp = 0;
      let sz = 0;
      let c = 0;
      let bad = 0;
      for (let j = 0; j < n; j++) {
        const z = (j + 0.5) * dx - box / 2;
        if (Math.abs(z) > 1) continue;
        for (let i = 0; i < n; i++) {
          const R = (i + 0.5) * dx;
          if (R < 8 || R > 10) continue;
          const bR = 0.5 * (f[tx(i, j)] + f[tx(i + 1, j)]);
          const bZ = 0.5 * (f[tx(i, j) + 1] + f[tx(i, j + 1) + 1]);
          const bP = f[tx(i, j) + 2];
          if (!Number.isFinite(bR + bP + bZ)) bad++;
          sr += bR * bR;
          sp += bP * bP;
          sz += bZ * bZ;
          c++;
        }
      }
      return { r: Math.sqrt(sr / c) / B0, p: Math.sqrt(sp / c) / B0, z: Math.sqrt(sz / c) / B0, bad };
    };
    const series: { t: number; r: number; p: number; z: number; bad: number }[] = [{ t: 0, ...(await amp()) }];
    let steps = 0;
    for (let t = dt; t <= tEnd + 1e-9; t += dt) {
      sim.cfg.tEnd = t;
      sim.writeParams();
      steps = await sim.runToEnd();
      series.push({ t, ...(await amp()) });
    }
    const d = await sim.diagnostics();
    return { series, steps, floored: d.floored, divB: d.magnetic!.divB, wMax: d.maxMach };
  });
}

/** The magnetized torus of grmhd-rz-torus as a problem, to tEnd (one turn of its pressure maximum unless given). */
function torusFieldRzProblem(tEnd?: number) {
  const bh = { mass: 1, spin: 0.9375 };
  const gamma = 4 / 3;
  const box = 48;
  const torus = fmTorus(bh, { rIn: 5, rMax: 9, gamma });
  const period = (2 * Math.PI) / keplerOmega(bh, 9);
  const air = (m: MetricAt): GrPrim => ({ rho: 1e-6 * m.r ** -1.5, u: [0, 0, 0], p: 1e-9 * m.r ** -2.5, B: [0, 0, 0] });
  const aphi = (R: number, z: number) => Math.max((torus.at([R, 0, z])?.rho ?? 0) - 0.2, 0);
  let b2 = 0;
  let pMax = 0;
  for (let i = 1; i < 2000; i++) {
    const R = 5 + (i * 20) / 2000;
    const g = torus.at([R, 0, 0]);
    if (!g) continue;
    const h = 1e-5 * R;
    b2 = Math.max(b2, kinematics({ ...g, B: [0, 0, (aphi(R + h, 0) - aphi(R - h, 0)) / (2 * h * R)] }, metricAt(bh, [R, 0, 0])).b2);
    pMax = Math.max(pMax, g.p);
  }
  const amp = Math.sqrt((2 * pMax) / (100 * b2));
  const pr = {
    ...rzProblem('grmhd-rz-torus', tEnd ?? period, box, gamma, bh, (x, m) => torus.at(x) ?? air(m)),
    bcLo: [REFLECT, 3, PERIODIC], bcHi: [3, 3, PERIODIC],
    mhd: { potential: () => (R: number, z: number): V3 => [0, 0, R > 0 ? (amp * aphi(R, z)) / R : 0] },
  } as Problem;
  return { pr, bh, box, gamma };
}

/**
 * Cooling on a metric: the torus in (R, z), with or without its field, for a time t far shorter
 * than its turn, with the cooling function rate rho^2 T^(1/2) and without. The gas hardly
 * moves, so each cell's internal energy with cooling over that without is the decay of gas at
 * rest in its own frame, sqrt(T) = sqrt(T_0) - (gamma - 1) rate rho tau / 2, over its proper
 * time tau = t / u^t. Returns that ratio's error over the cells denser than 0.1, in the mean
 * and at worst, and the same if the time were dilated by the Lorentz factor W of the normal
 * observer alone (no lapse), which is what the check has to tell apart.
 */
async function coolRzRun(gpu: Parameters<TestDef['run']>[0], n: number, field: boolean, blocks = false) {
  const t = 2;
  const rate = 0.05;
  const f = torusFieldRzProblem(t);
  const bh = f.bh;
  const gamma = f.gamma;
  const base = field ? f.pr : ({ ...f.pr, mhd: undefined, bcLo: [REFLECT, OUTFLOW, PERIODIC], bcHi: [OUTFLOW, OUTFLOW, PERIODIC] } as Problem);
  const run = async (cool: boolean) => {
    const pr = (cool ? { ...base, cooling: 'power', coolParams: { rate, alpha: 0.5, heat: 0, tFloor: 0 } } : base) as Problem;
    const cfg = { ...GR(bh, 1.0), ndim: 2 as const };
    if (blocks)
      return withAmr(gpu, pr, n, { ...cfg, amrLevels: 1 }, async (sim) => {
        await sim.runToEnd();
        const c = await sim.readLeaves();
        const m = new Map<string, number>();
        for (let q = 0; q < c.count; q++) m.set(`${c.x[q].toFixed(4)},${c.y[q].toFixed(4)}`, c.u2[4 * q + 1]);
        return { e: m, floored: (await sim.diagnostics()).floored };
      });
    return withSim(gpu, pr, n, cfg, async (sim) => {
      await sim.runToEnd();
      const { u2 } = await sim.readState();
      const dx = f.box / n;
      const m = new Map<string, number>();
      for (let q = 0; q < n * n; q++) m.set(`${(((q % n) + 0.5) * dx).toFixed(4)},${((Math.floor(q / n) + 0.5) * dx - f.box / 2).toFixed(4)}`, u2[4 * q + 1]);
      return { e: m, floored: (await sim.diagnostics()).floored };
    });
  };
  const off = await run(false);
  const on = await run(true);
  const torus = fmTorus(bh, { rIn: 5, rMax: 9, gamma });
  let sum = 0;
  let worst = 0;
  let flat = 0;
  let cnt = 0;
  let least = 1;
  for (const [key, e0] of off.e) {
    const [R, z] = key.split(',').map(Number);
    const x: V3 = [R, 0, z];
    const g = torus.at(x);
    const e1 = on.e.get(key);
    if (!g || !(g.rho > 0.1) || e1 === undefined) continue;
    const k = kinematics(g, metricAt(bh, x));
    const law = (tau: number) => (1 - (0.5 * (gamma - 1) * rate * g.rho * tau) / Math.sqrt(g.p / g.rho)) ** 2;
    const err = Math.abs(e1 / e0 / law(t / k.ut) - 1);
    sum += err;
    worst = Math.max(worst, err);
    flat += Math.abs(e1 / e0 / law(t / k.W) - 1);
    least = Math.min(least, e1 / e0);
    cnt++;
  }
  return { mean: sum / cnt, worst, flat: flat / cnt, least, cells: cnt, floored: on.floored };
}

export const GR_TESTS: TestDef[] = [
  {
    id: 'gr-bondi',
    name: 'General relativity: Bondi-Michel inflow through the horizon',
    criterion: 'Gas falling radially onto a Schwarzschild hole (M = 1, gamma 4/3, sonic radius 8), in a box of side 16 M, cells within 1.2 M of the center and beyond 7.4 M held at the exact flow, to t = 30 M (the flow crosses the box): the density over 3 M < r < 7 M stays within a mean 0.1% of the exact solution at 64^3 (cells of 0.25 M; measured 0.04%), the error falling by more than 3 from 32^3 (4.6), and no cell is floored',
    async run(gpu) {
      const lo = await bondiRun(gpu, 32, 30);
      const hi = await bondiRun(gpu, 64, 30);
      const ratio = lo.l1 / hi.l1;
      return {
        pass: hi.l1 < 0.001 && ratio > 3 && hi.floored === 0 && lo.floored === 0 && Math.abs(hi.mdot) < 0.05 && Math.abs(hi.edot) < 0.01,
        metrics: { l1_64: hi.l1, l1_32: lo.l1, ratio, worst_64: hi.worst, near_horizon_64: hi.inner, horizon_mdot_64: hi.mdot, horizon_mdot_32: lo.mdot, horizon_energy_per_mass_64: hi.edot, steps_64: hi.steps, t: hi.t, floored: hi.floored },
      };
    },
  },
  {
    id: 'gr-rz-bondi',
    name: 'General relativity: Bondi-Michel inflow in axisymmetric (R, z)',
    criterion: 'The inflow of gr-bondi in an axisymmetric (R, z) run, the plane y = 0 of the Cartesian Kerr-Schild coordinates with the areas of the faces and the source of the radial momentum T^phi_phi / R of the grid, to t = 30 M: the mean density error over 3 M < r < 7 M below 0.1% at 128 cells to R = 16 M (the cell of the 64 cubed run) and falling at least 3 times from 64; no floors; the rest mass through the horizon within 5% and the energy per unit mass within 1% of the flow itself',
    async run(gpu) {
      const lo = await bondiRzRun(gpu, 64, 30);
      const hi = await bondiRzRun(gpu, 128, 30);
      const ratio = lo.l1 / hi.l1;
      return {
        pass: hi.l1 < 0.001 && ratio > 3 && hi.floored === 0 && lo.floored === 0 && Math.abs(hi.mdot) < 0.05 && Math.abs(hi.edot) < 0.01,
        metrics: { l1_128: hi.l1, l1_64: lo.l1, ratio, worst_128: hi.worst, spin_128: hi.spin, horizon_mdot_128: hi.mdot, horizon_mdot_64: lo.mdot, horizon_energy_per_mass_128: hi.edot, steps_128: hi.steps, t: hi.t, floored: hi.floored },
      };
    },
  },
  {
    id: 'gr-rz-torus',
    name: 'General relativity: a Fishbone-Moncrief torus in axisymmetric (R, z)',
    criterion: 'The torus of gr-torus (spin 0.9375, inner edge 5 M, pressure maximum 9 M) in an (R, z) run to R = 48 M, held for one turn of its pressure maximum: at 128 cells (the cell of the 128 cubed run) the density change summed over the volume below 7% of the mass and falling at least 2.5 times from 64 cells; the peak density within 5%; the mass within 0.1%; the angular momentum about the axis, which the lever arm conserves, within 0.1%; no floors',
    async run(gpu) {
      const lo = await torusRzRun(gpu, 64, 1);
      const hi = await torusRzRun(gpu, 128, 1);
      return {
        pass: hi.l1 < 0.07 && lo.l1 / hi.l1 > 2.5 && Math.abs(hi.peak / hi.peak0 - 1) < 0.05 && Math.abs(hi.mass) < 1e-3 && Math.abs(hi.ang) < 1e-3 && hi.floored === 0 && lo.floored === 0,
        metrics: { l1_128: hi.l1, l1_64: lo.l1, ratio: lo.l1 / hi.l1, peak_128: hi.peak, peak_start: hi.peak0, mass_128: hi.mass, angular_momentum_128: hi.ang, angular_momentum_64: lo.ang, horizon_mdot_128: hi.mdot, steps_128: hi.steps, floored_128: hi.floored, floored_64: lo.floored, t: hi.t },
      };
    },
  },
  {
    id: 'gr-amr-bondi',
    name: 'General relativity on refined blocks: Bondi-Michel inflow',
    criterion: 'The inflow of gr-bondi in a box of 32 M on blocks, cells of 0.25 M within 8 M of the hole and 0.5 M beyond, to t = 30 M: every cell finite; the density error over 3 M < r < 12 M, weighed by volume, below 0.2% in the mean and 2% at worst, across the edge between the levels; both levels still there; the rest mass through the horizon per unit time within 1% of the flow’s',
    async run(gpu) {
      const r = await bondiAmrRun(gpu, 128, 30, 2);
      return {
        pass: r.bad === 0 && r.l1 < 0.002 && r.worst < 0.02 && r.t > 29.9 && r.fine === 0.25 && r.coarse === 0.5 && Math.abs(r.mdot) < 0.01,
        metrics: { l1: r.l1, mdot_error: r.mdot, worst: r.worst, dmin: r.dmin, dmax: r.dmax, regrids: r.regrids, finest_cell: r.fine, coarsest_cell: r.coarse, cells: r.cells, steps: r.steps, floored: r.floored, t: r.t },
      };
    },
  },
  {
    id: 'grmhd-amr-bondi',
    name: 'General relativity on refined blocks: Bondi-Michel inflow along a radial magnetic field',
    criterion: 'The inflow of gr-amr-bondi threaded by the monopole of grmhd-bondi (beta = 1 at 3 M), cells of 0.25 M within 8 M of the hole and 0.5 M beyond, to t = 30 M: every cell finite; the density error over 3 M < r < 12 M, by volume, below 0.3% in the mean and 3% at worst across the level edge; the rest mass and the magnetic flux through the horizon within 2% of the flow\u2019s; the largest divergence of the field (the monopole\u2019s own charge, in the held cells at the center) as at the start to 1e-4; a saved state’s proper density and pressure within 0.3% of the flow’s in the mean',
    async run(gpu) {
      const r = await bondiFieldAmrRun(gpu, 128, 30, 2, 1);
      return {
        pass: r.bad === 0 && r.l1 < 0.003 && r.worst < 0.03 && r.t > 29.9 && r.fine === 0.25 && r.coarse === 0.5 && Math.abs(r.mdot) < 0.02 && Math.abs(r.flux) < 0.02 && Math.abs(r.divB) < 1e-4 && r.snapRho < 0.003 && r.snapP < 0.003,
        metrics: { l1: r.l1, worst: r.worst, saved_density: r.snapRho, saved_pressure: r.snapP, mdot_error: r.mdot, flux_error: r.flux, divB_change: r.divB, finest_cell: r.fine, coarsest_cell: r.coarse, regrids: r.regrids, cells: r.cells, steps: r.steps, floored: r.floored, t: r.t },
      };
    },
  },
  {
    id: 'grmhd-amr-bins',
    name: 'General relativity with a magnetic field: per-block timesteps',
    criterion: 'The inflow of grmhd-amr-bondi to t = 12 M with blocks stepping up to 4 times less often than the fastest (timeBins 2): blocks in a slower bin (few: the inflow is as fast in the coarse blocks of a box this small); every cell finite; the density error over 3 M < r < 12 M below 0.3% in the mean and 3% at worst, and within a tenth of the error with one timestep; the rest mass and the flux through the horizon within 2%; the largest divergence over the largest field within 0.2% of its start.',
    async run(gpu) {
      const one = await bondiFieldAmrRun(gpu, 128, 12, 2, 1);
      const e = await bondiFieldAmrRun(gpu, 128, 12, 2, 1, 32, 15, 12, { timeBins: 2, timeBinsAlways: true });
      return {
        pass: e.bad === 0 && e.topBin >= 1 && e.work < 1 && e.l1 < 0.003 && e.worst < 0.03 && Math.abs(e.l1 / one.l1 - 1) < 0.1 && Math.abs(e.mdot) < 0.02 && Math.abs(e.flux) < 0.02 && Math.abs(e.divB) < 2e-3 && e.t > 11.9,
        metrics: {
          l1: e.l1, l1_one_timestep: one.l1, worst: e.worst, worst_one_timestep: one.worst, mdot_error: e.mdot, mdot_error_one_timestep: one.mdot, flux_error: e.flux, flux_error_one_timestep: one.flux,
          divB_change: e.divB, slowest_bin: e.topBin, block_updates: e.work, steps: e.steps, steps_one_timestep: one.steps, floored: e.floored, cells: e.cells,
        },
      };
    },
  },
  {
    id: 'gr-hllc',
    name: 'General relativity: HLLC through the frame of each face',
    criterion: 'The flux of the relativistic HLLC solver in the orthonormal frame of the normal observer at each face, in place of HLLE. The inflow of gr-bondi at 32 and 64 cells: the mean density error below 0.1% and falling at least 3 times, the rest mass through the horizon within 5%, no cell on a floor. The torus of gr-rz-torus at 128 cells for one turn: the density change no more than with HLLE, the mass within 0.1%, no cell on a floor',
    async run(gpu) {
      const C: Partial<SimConfig> = { riemann: 'hllc' };
      const lo = await bondiRun(gpu, 32, 30, C);
      const hi = await bondiRun(gpu, 64, 30, C);
      const e = await bondiRun(gpu, 64, 30);
      const tc = await torusRzRun(gpu, 128, 1, undefined, C);
      const te = await torusRzRun(gpu, 128, 1);
      const ratio = lo.l1 / hi.l1;
      return {
        pass: hi.l1 < 0.001 && ratio > 3 && hi.floored === 0 && lo.floored === 0 && Math.abs(hi.mdot) < 0.05 && tc.l1 <= te.l1 && Math.abs(tc.mass) < 1e-3 && tc.floored === 0,
        metrics: {
          bondi_l1_64: hi.l1, bondi_l1_32: lo.l1, ratio, bondi_l1_64_hlle: e.l1, bondi_worst_64: hi.worst, bondi_worst_64_hlle: e.worst, horizon_mdot_64: hi.mdot, steps_64: hi.steps,
          torus_l1: tc.l1, torus_l1_hlle: te.l1, torus_peak: tc.peak / tc.peak0, torus_peak_hlle: te.peak / te.peak0, torus_mass: tc.mass, torus_angular_momentum: tc.ang, torus_steps: tc.steps, floored: hi.floored + lo.floored + tc.floored,
        },
      };
    },
  },
  {
    id: 'gr-cooling',
    name: 'General relativity: optically thin cooling over the proper time of the gas',
    criterion: 'The torus of gr-rz-torus at 128 cells with Lambda = 0.05 rho^2 T^(1/2) for 2 M, against the same run without cooling: over the cells denser than 0.1 the internal energy has fallen by the decay law of gas at rest in its own frame over the proper time t / u^t, to 1% in the mean and 3% at worst (the densest by a fifth or more); with the lapse left out of the time the mean is off by more than 2%. The same with the loop of field of grmhd-rz-torus (the MHD update), and on refined blocks with and without the field',
    async run(gpu) {
      const gas = await coolRzRun(gpu, 128, false);
      const mag = await coolRzRun(gpu, 128, true);
      const gasB = await coolRzRun(gpu, 256, false, true);
      const magB = await coolRzRun(gpu, 256, true, true);
      const ok = (r: typeof gas) => r.mean < 0.01 && r.worst < 0.03 && r.flat > 0.02 && r.least < 0.85 && r.cells > 100;
      return {
        pass: ok(gas) && ok(mag) && ok(gasB) && ok(magB),
        metrics: {
          mean: gas.mean, worst: gas.worst, mean_without_lapse: gas.flat, least_ratio: gas.least, cells: gas.cells,
          field_mean: mag.mean, field_worst: mag.worst, field_mean_without_lapse: mag.flat,
          blocks_mean: gasB.mean, blocks_worst: gasB.worst, blocks_cells: gasB.cells,
          blocks_field_mean: magB.mean, blocks_field_worst: magB.worst, blocks_field_cells: magB.cells,
        },
      };
    },
  },
  {
    id: 'gr-rz-floors',
    name: 'General relativity: floors that fall with radius',
    criterion: 'The torus of gr-rz-torus at 128 cells with floors of 3e-7 in density and 3e-10 in pressure, a third of its air at r = M, for one orbit. The floors fall as r^-3/2 and r^-5/2, so the air beyond 30 M, 5e-9 and thinner, keeps within a factor of 3 of its start in the mean (a floor of one value would raise it 50 times and more); the torus changes as without (below 2% of the mass), and the mass within 0.1%',
    async run(gpu) {
      const r = await torusRzRun(gpu, 128, 1, [3e-7, 3e-10]);
      return {
        pass: r.far > 1 / 3 && r.far < 3 && r.l1 < 0.02 && Math.abs(r.mass) < 1e-3,
        metrics: { far_air_over_start: r.far, density_change: r.l1, mass: r.mass, floored: r.floored, steps: r.steps },
      };
    },
  },
  {
    id: 'grmhd-hlld',
    name: 'General relativity with a magnetic field: HLLD through the frame of each face',
    criterion: 'The five-wave solver of relativistic MHD (srmhd-hlld) in the orthonormal frame of the normal observer at each face, in place of HLLE. The inflow along a monopole of grmhd-bondi at 32 and 64 cubed: the mean density error below 0.2% and falling more than 3 times, the field within 0.2% of its start, the rest mass and the flux through the horizon within 5%, no cell on a floor. The same in (R, z) at 128 cells and on refined blocks (grmhd-rz-bondi, grmhd-amr-bondi) within their own bounds, but for the largest divergence over the largest field on blocks, within 0.2% of its start (the largest field, in the cells beside the excised sphere, moves 0.09%). The magnetized torus of grmhd-rz-torus for one turn: every cell finite, the magnetic energy grown at least 3 times, mass and angular momentum within 0.1%.',
    async run(gpu) {
      const e = await bondiFieldRun(gpu, 64, 30, 1);
      const te = await torusFieldRzRun(gpu, 128);
      RIEMANN = 'hllc';
      try {
        const lo = await bondiFieldRun(gpu, 32, 30, 1);
        const hi = await bondiFieldRun(gpu, 64, 30, 1);
        const rz = await bondiFieldRzRun(gpu, 128, 30, 1);
        const blk = await bondiFieldAmrRun(gpu, 128, 30, 2, 1);
        const t = await torusFieldRzRun(gpu, 128);
        const ratio = lo.l1 / hi.l1;
        return {
          pass: hi.l1 < 0.002 && ratio > 3 && hi.field < 0.002 && hi.floored === 0 && lo.floored === 0 && hi.divB < 1e-5 && Math.abs(hi.mdot) < 0.05 && Math.abs(hi.flux) < 0.05
            && rz.l1 < 0.002 && rz.field < 0.002 && rz.bphi < 1e-6 && rz.floored === 0 && Math.abs(rz.mdot) < 0.02 && Math.abs(rz.flux) < 0.02
            && blk.bad === 0 && blk.l1 < 0.003 && blk.worst < 0.03 && Math.abs(blk.mdot) < 0.02 && Math.abs(blk.flux) < 0.02 && Math.abs(blk.divB) < 2e-3
            && t.bad === 0 && t.growth > 3 && Math.abs(t.mass) < 1e-3 && Math.abs(t.ang) < 1e-3 && t.divB < 1e-5,
          metrics: {
            bondi_l1_64: hi.l1, bondi_l1_32: lo.l1, ratio, bondi_l1_64_hlle: e.l1, bondi_worst_64: hi.worst, bondi_worst_64_hlle: e.worst, bondi_field_64: hi.field, bondi_field_64_hlle: e.field, horizon_mdot_64: hi.mdot, horizon_flux_64: hi.flux, bondi_steps_64: hi.steps, bondi_steps_64_hlle: e.steps, divB: hi.divB,
            rz_l1: rz.l1, rz_field: rz.field, rz_bphi: rz.bphi, rz_mdot: rz.mdot, rz_flux: rz.flux,
            blocks_l1: blk.l1, blocks_worst: blk.worst, blocks_mdot: blk.mdot, blocks_flux: blk.flux, blocks_divB_change: blk.divB,
            torus_growth: t.growth, torus_growth_hlle: te.growth, torus_mass: t.mass, torus_angular_momentum: t.ang, torus_divB: t.divB, torus_lorentz_max: t.wMax, torus_lorentz_max_hlle: te.wMax, torus_steps: t.steps, torus_steps_hlle: te.steps,
            floored: hi.floored + lo.floored + rz.floored,
          },
        };
      } finally {
        RIEMANN = 'hll';
      }
    },
  },
  {
    id: 'grmhd-rz-bondi',
    name: 'General relativity: Bondi-Michel inflow along a radial magnetic field in (R, z)',
    criterion: 'The inflow of grmhd-bondi (a monopole field with beta = 1 at 3 M, which exerts no force on gas flowing along it) in an axisymmetric (R, z) run, to t = 30 M: the mean density error over 3 M < r < 7 M below 0.2% at 128 cells and falling at least 3 times from 64; the radial field within 0.2% of its start in the mean and no field about the axis; the rest mass and the magnetic flux through the horizon within 2%; a saved state gives the proper density and pressure within 0.2% of the flow; no floors',
    async run(gpu) {
      const lo = await bondiFieldRzRun(gpu, 64, 30, 1);
      const hi = await bondiFieldRzRun(gpu, 128, 30, 1);
      const ratio = lo.l1 / hi.l1;
      return {
        pass: hi.l1 < 0.002 && ratio > 3 && hi.field < 0.002 && hi.snapRho < 0.002 && hi.snapP < 0.002 && hi.bphi < 1e-6 && hi.floored === 0 && lo.floored === 0 && Math.abs(hi.mdot) < 0.02 && Math.abs(hi.flux) < 0.02,
        metrics: { l1_128: hi.l1, l1_64: lo.l1, ratio, worst_128: hi.worst, saved_density_128: hi.snapRho, saved_pressure_128: hi.snapP, field_128: hi.field, field_64: lo.field, bphi_128: hi.bphi, divB: hi.divB, horizon_mdot_128: hi.mdot, horizon_flux_128: hi.flux, steps_128: hi.steps, floored: hi.floored },
      };
    },
  },
  {
    id: 'grmhd-rz-torus',
    name: 'General relativity: a magnetized torus in (R, z)',
    criterion: 'The torus of grmhd-torus (spin 0.9375, a loop of field with beta = 100) in an axisymmetric (R, z) run of 128 cells to R = 48 M, with faces that let gas out only, for one turn of its pressure maximum: every cell finite; the magnetic energy grown at least 3 times as the orbits wind the loop up; the mass within 0.1% and the angular momentum about the axis (the gas and the field) within 0.1%; div B below 1e-5 of the largest field over a cell',
    async run(gpu) {
      const r = await torusFieldRzRun(gpu, 128);
      return {
        pass: r.bad === 0 && r.growth > 3 && Math.abs(r.mass) < 1e-3 && Math.abs(r.ang) < 1e-3 && r.divB < 1e-5,
        metrics: { magnetic_energy_growth: r.growth, mass: r.mass, angular_momentum: r.ang, divB: r.divB, lorentz_max: r.wMax, horizon_mdot: r.mdot, steps: r.steps },
      };
    },
  },
  {
    id: 'grmhd-rz-mri',
    name: 'General relativity: the magnetorotational instability in a torus',
    criterion: 'The torus of grmhd-rz-torus (spin 0.9375) in (R, z) at 512 cells, threaded by a uniform vertical field B0 = 0.0088 where it is dense, to 160 M, with HLLE and with HLLD: the radial field between 8 M and 10 M near the midplane starts at zero and passes B0; its growth from 0.1 B0 to B0 is exponential at a rate between 0.025 and 0.045 per M (linear theory: half of |dOmega/dlnR|, 0.025 at 10 M to 0.034 at 8 M, times a factor between 1 and 4/3 in the Kerr metric (Gammie 2004)); the two solvers agree within 20%; no cell fails',
    async run(gpu) {
      const rate = (series: { t: number; r: number }[]) => {
        const hi = series.findIndex((q) => q.r > 1);
        if (hi < 0) return 0;
        let lo = 0;
        for (let k = 0; k < hi; k++) if (series[k].r < 0.1) lo = k;
        const pts = series.slice(lo, hi + 1).filter((q) => q.r > 0);
        const mt = pts.reduce((a, q) => a + q.t, 0) / pts.length;
        const my = pts.reduce((a, q) => a + Math.log(q.r), 0) / pts.length;
        return pts.reduce((a, q) => a + (q.t - mt) * (Math.log(q.r) - my), 0) / pts.reduce((a, q) => a + (q.t - mt) ** 2, 0);
      };
      const a = await mriRzRun(gpu, 512, 160, 5, 0.0088, { riemann: 'hll' });
      const b = await mriRzRun(gpu, 512, 160, 5, 0.0088, { riemann: 'hllc' });
      const ga = rate(a.series);
      const gb = rate(b.series);
      const bad = [...a.series, ...b.series].reduce((m, q) => m + q.bad, 0);
      const peak = (r: typeof a) => r.series.reduce((m, q) => Math.max(m, q.r), 0);
      return {
        pass: bad === 0 && ga > 0.025 && ga < 0.045 && gb > 0.025 && gb < 0.045 && Math.abs(ga - gb) < 0.2 * ga && peak(a) > 1 && peak(b) > 1,
        metrics: { rate_hlle: ga, rate_hlld: gb, peak_hlle: peak(a), peak_hlld: peak(b), early_hlle: a.series[4].r, bad_cells: bad, steps_hlle: a.steps, steps_hlld: b.steps, div_b: Math.max(a.divB, b.divB) },
      };
    },
  },
  {
    id: 'grmhd-bondi',
    name: 'General relativity: Bondi-Michel inflow along a radial magnetic field',
    criterion: 'The inflow of gr-bondi threaded by a monopole field, as strong as the gas pressure at 3 M (beta = 1 there), which exerts no force on gas flowing along it, to t = 30 M: the mean density error over 3 M < r < 7 M below 0.2% at 64 cubed and falling by more than 3 from 32 cubed; the radial field within 0.2% of its start in the mean; the divergence of the field outside the excised cells at rounding (1e-5 of |B| / dx); no cell at a floor',
    async run(gpu) {
      const lo = await bondiFieldRun(gpu, 32, 30, 1);
      const hi = await bondiFieldRun(gpu, 64, 30, 1);
      const ratio = lo.l1 / hi.l1;
      return {
        pass: hi.l1 < 0.002 && ratio > 3 && hi.field < 0.002 && hi.floored === 0 && lo.floored === 0 && hi.divB < 1e-5 && Math.abs(hi.mdot) < 0.05 && Math.abs(hi.flux) < 0.05 && Math.abs(hi.edot) < 0.01 && Math.abs(hi.ldot) < 0.01,
        metrics: { l1_64: hi.l1, l1_32: lo.l1, ratio, worst_64: hi.worst, field_64: hi.field, field_32: lo.field, field_worst_64: hi.fieldWorst, sigma_max: hi.sigma, divB: hi.divB, horizon_mdot_64: hi.mdot, horizon_mdot_32: lo.mdot, horizon_flux_64: hi.flux, horizon_flux_32: lo.flux, horizon_energy_per_mass_64: hi.edot, horizon_angular_momentum_per_mass_64: hi.ldot, lorentz_max: hi.wMax, steps_64: hi.steps, t: hi.t, floored: hi.floored },
      };
    },
  },
  {
    id: 'grmhd-torus',
    name: 'General relativity: a magnetized torus about a spinning hole',
    criterion: 'The torus of gr-torus with a loop of weak field inside it (A_phi = max(rho - 0.2, 0), gas pressure 100 times the magnetic at their largest), 64 cubed, for one orbit of its pressure maximum: every cell finite; the divergence of the field outside the excised cells at rounding (1e-5 of the largest |B| over a cell); the magnetic energy grown by more than 3 (the orbits wind the loop up); the mass within 0.5% of its start',
    async run(gpu) {
      const bh = { mass: 1, spin: 0.9375 };
      const gamma = 4 / 3;
      const n = 64;
      const box = 48;
      const dx = box / n;
      const torus = fmTorus(bh, { rIn: 5, rMax: 9, gamma });
      const period = (2 * Math.PI) / keplerOmega(bh, 9);
      const air = (m: MetricAt): GrPrim => ({ rho: 1e-6 * m.r ** -1.5, u: [0, 0, 0], p: 1e-9 * m.r ** -2.5, B: [0, 0, 0] });
      const aphi = (x: number, y: number, z: number) => Math.max((torus.at([x, y, z])?.rho ?? 0) - 0.2, 0);
      // The loop's strength from the largest b^2 in the equatorial plane (as the flow gr-torus-field).
      let b2 = 0;
      let pMax = 0;
      for (let i = 1; i < 2000; i++) {
        const R = 5 + (i * 20) / 2000;
        const g = torus.at([R, 0, 0]);
        if (!g) continue;
        const h = 1e-5 * R;
        const bz = (aphi(R + h, 0, 0) - aphi(R - h, 0, 0)) / (2 * h * R);
        b2 = Math.max(b2, kinematics({ ...g, B: [0, 0, bz] }, metricAt(bh, [R, 0, 0])).b2);
        pMax = Math.max(pMax, g.p);
      }
      const amp = Math.sqrt((2 * pMax) / (100 * b2));
      const pr = {
        ...grProblem('grmhd-torus', period, box, gamma, bh, (x, m) => torus.at(x) ?? air(m)),
        mhd: { potential: () => (x: number, y: number, z: number): V3 => { const R2 = x * x + y * y; const a = R2 > 0 ? (amp * aphi(x, y, z)) / R2 : 0; return [-a * y, a * x, 0]; } },
      } as Problem;
      return withSim(gpu, pr, n, GR(bh, 1.0), async (sim) => {
        const texel = (i: number, j: number, k: number) => 4 * ((k * (n + 1) + j) * (n + 1) + i);
        const sums = async () => {
          const { u1, u2 } = await sim.readState();
          const f = await sim.mhd!.readFaces(sim.cur);
          let mass = 0;
          let emag = 0;
          let bad = 0;
          let div = 0;
          let bmax = 0;
          let sigma = 0;
          let wmax = 0;
          for (let k = 0; k < n; k++)
            for (let j = 0; j < n; j++)
              for (let i = 0; i < n; i++) {
                const x: V3 = [(i + 0.5) * dx - box / 2, (j + 0.5) * dx - box / 2, (k + 0.5) * dx - box / 2];
                const m = metricAt(bh, x);
                const o = 4 * ((k * n + j) * n + i);
                const B: V3 = [0.5 * (f[texel(i, j, k)] + f[texel(i + 1, j, k)]), 0.5 * (f[texel(i, j, k) + 1] + f[texel(i, j + 1, k) + 1]), 0.5 * (f[texel(i, j, k) + 2] + f[texel(i, j, k + 1) + 2])];
                if (!(Number.isFinite(u1[o] + u1[o + 1] + u1[o + 2] + u1[o + 3] + u2[o]) && Number.isFinite(B[0] + B[1] + B[2]))) { bad++; continue; }
                if (m.r < 1.0) continue;
                div = Math.max(div, Math.abs(f[texel(i + 1, j, k)] - f[texel(i, j, k)] + f[texel(i, j + 1, k) + 1] - f[texel(i, j, k) + 1] + f[texel(i, j, k + 1) + 2] - f[texel(i, j, k) + 2]));
                bmax = Math.max(bmax, Math.hypot(...B));
                const rec = recover({ D: u1[o], S: [u1[o + 1], u1[o + 2], u1[o + 3]], E: u2[o], B }, m, gamma);
                const kk = kinematics({ rho: rec.rho, u: rec.u, p: rec.p, B }, m);
                mass += u1[o];
                emag += 0.5 * kk.b2;
                sigma = Math.max(sigma, kk.b2 / rec.rho);
                wmax = Math.max(wmax, kk.W);
              }
          return { mass, emag, bad, div: div / bmax, sigma, wmax };
        };
        const a = await sums();
        const steps = await sim.runToEnd();
        const b = await sums();
        const m = { magnetic_energy_growth: b.emag / a.emag, mass: b.mass / a.mass - 1, divB: b.div, divB_start: a.div, not_finite: b.bad, sigma_max: b.sigma, lorentz_max: b.wmax, steps };
        return { pass: m.not_finite === 0 && m.divB < 1e-5 && m.magnetic_energy_growth > 3 && Math.abs(m.mass) < 5e-3, metrics: m };
      });
    },
  },
  {
    id: 'gr-torus',
    name: 'General relativity: a Fishbone-Moncrief torus about a spinning hole',
    criterion: 'A torus in balance between pressure, rotation and the gravity of a hole of spin 0.9375 (inner edge 5 M, pressure maximum 9 M, gamma 4/3), in a box of side 48 M, in thin gas that falls in, held for one turn of its pressure maximum (175.5 M): at 128^3 (cells of 0.375 M) the density’s change summed over the grid is < 7% of the torus’s mass (measured 4.5%), more than 2.5 times less than at 64^3 (3.4), its peak stays within 5% and the mass within 0.1%, and no more than 4 cells on a floor (none on an RTX A5000; on Apple metal-3 2 at 128^3, in gas thrown out of the torus at r = 17 M at a quarter of c and so cold its internal energy is 3e-9 of its kinetic, below float32: float64 recovers a pressure of 1e-14 from the same state, float32 a negative one)',
    async run(gpu) {
      const lo = await torusRun(gpu, 64, 1);
      const hi = await torusRun(gpu, 128, 1);
      return {
        pass: hi.l1 < 0.07 && lo.l1 / hi.l1 > 2.5 && Math.abs(hi.peak / hi.peak0 - 1) < 0.05 && Math.abs(hi.mass) < 1e-3 && hi.floored + lo.floored <= 4,
        metrics: { l1_128: hi.l1, l1_64: lo.l1, ratio: lo.l1 / hi.l1, peak_128: hi.peak, peak_64: lo.peak, peak_start: hi.peak0, mass_128: hi.mass, mass_64: lo.mass, steps_128: hi.steps, umax: hi.umax, floored_128: hi.floored, floored_64: lo.floored, t: hi.t },
      };
    },
  },
  {
    id: 'gr-stored-bondi',
    name: 'General relativity on a stored metric: Bondi-Michel inflow',
    criterion: 'The inflow of gr-bondi with the metric read from stored fields (lapse, shift and spatial metric sampled from Kerr-Schild at the cell centers; faces by the fourth-order mean, the source by fourth-order differences) in place of the closed form, at 32 and 64 cells: gr-bondi’s own bounds (mean density error below 0.1%, falling at least 3 times, the rest mass through the horizon within 5%, no cell on a floor), and the error at 64 within 2% of the closed form’s, with HLLE and with HLLC; and the same again with the cells held where the stored lapse is below 0.612 (its value at 1.2 M) in place of a radius',
    async run(gpu) {
      const bh = { mass: 1, spin: 0 };
      const S = STORED(bh, 1.2, 7.4);
      const lo = await bondiRun(gpu, 32, 30, S);
      const hi = await bondiRun(gpu, 64, 30, S);
      const ks = await bondiRun(gpu, 64, 30);
      const hc = await bondiRun(gpu, 64, 30, { ...S, riemann: 'hllc' });
      const kc = await bondiRun(gpu, 64, 30, { riemann: 'hllc' });
      // Held by the lapse: alpha = 1 / sqrt(1 + 2 M / r) is 0.612 at r = 1.2 M.
      const lf = await bondiRun(gpu, 64, 30, { metric: { mass: 1, spin: 0, excise: 0.3, outer: 7.4, stored: 'kerr-schild', lapseFloor: 1 / Math.sqrt(1 + 2 / 1.2) } });
      const ratio = lo.l1 / hi.l1;
      const ok = (r: typeof hi, k: typeof hi) => r.l1 < 0.001 && r.floored === 0 && Math.abs(r.mdot) < 0.05 && Math.abs(r.l1 / k.l1 - 1) < 0.02;
      return {
        pass: ok(hi, ks) && ok(hc, kc) && ok(lf, ks) && ratio > 3 && lo.floored === 0 && Math.abs(hi.edot) < 0.01,
        metrics: {
          l1_64: hi.l1, l1_32: lo.l1, ratio, l1_64_closed_form: ks.l1, worst_64: hi.worst, worst_64_closed_form: ks.worst, near_horizon_64: hi.inner, near_horizon_64_closed_form: ks.inner,
          horizon_mdot_64: hi.mdot, horizon_mdot_64_closed_form: ks.mdot, horizon_energy_per_mass_64: hi.edot, hllc_l1_64: hc.l1, hllc_l1_64_closed_form: kc.l1, hllc_worst_64: hc.worst, hllc_mdot_64: hc.mdot,
          lapse_held_l1_64: lf.l1, lapse_held_mdot_64: lf.mdot, steps_64: hi.steps, steps_64_closed_form: ks.steps, floored: hi.floored + lo.floored + hc.floored + lf.floored,
        },
      };
    },
  },
  {
    id: 'gr-stored-torus',
    name: 'General relativity on a stored metric: a torus about a spinning hole',
    criterion: 'The torus of gr-torus (spin 0.9375, one turn of its pressure maximum) with the metric read from stored fields sampled from Kerr-Schild: gr-torus’s own bounds at 64^3 and 128^3 (the density’s change below 7% of the torus’s mass and more than 2.5 times less than at 64^3, the peak within 5%, the rest mass within 0.1%), the change at 128^3 within 2% of the closed form’s, and no more than 4 cells on a floor (the closed form has none; 2 measured)',
    async run(gpu) {
      const S = STORED({ mass: 1, spin: 0.9375 }, 1.0);
      const lo = await torusRun(gpu, 64, 1, S);
      const hi = await torusRun(gpu, 128, 1, S);
      const ks = await torusRun(gpu, 128, 1);
      return {
        pass: hi.l1 < 0.07 && lo.l1 / hi.l1 > 2.5 && Math.abs(hi.peak / hi.peak0 - 1) < 0.05 && Math.abs(hi.mass) < 1e-3 && Math.abs(hi.l1 / ks.l1 - 1) < 0.02 && hi.floored <= 4 && lo.floored <= 4,
        metrics: { l1_128: hi.l1, l1_64: lo.l1, ratio: lo.l1 / hi.l1, l1_128_closed_form: ks.l1, peak_128: hi.peak / hi.peak0, peak_128_closed_form: ks.peak / ks.peak0, mass_128: hi.mass, mass_128_closed_form: ks.mass, steps_128: hi.steps, steps_128_closed_form: ks.steps, umax: hi.umax, floored_128: hi.floored, floored_64: lo.floored },
      };
    },
  },
  {
    id: 'gr-tov',
    name: 'General relativity on a stored metric: a star in its own frozen metric',
    criterion: 'A star in equilibrium (Tolman-Oppenheimer-Volkoff; p = 100 rho^2, central density 1.28e-3, 1.4 solar masses: the model of Font et al. 2002) in isotropic coordinates, its own metric stored and not evolved, in thin gas (1e-8 of the central density) in a box of side 24 (the star’s radius 8.12), at 64^3 for 600 and at 128^3 for 300 (8 and 4 periods of its fundamental radial mode): the central density never more than 2.5% and 1.5% from its start and within 0.5% at the end, the rest mass within 0.1%, no cell on a floor; the oscillation the truncation error starts has the fundamental mode within 3% of the published 2.696 kHz at both, and at 128^3 the first overtone within 3% of 4.534 kHz',
    async run(gpu) {
      // (Half the periods this first ran, 16 and 8, which took over the suite's 5 minutes a test
      // on an Apple GPU. With these: F 2.688 and 2.643 kHz, H1 at 128^3 4.498 kHz, in 2.5 minutes.)
      const a = await tovRun(gpu, 64, 600);
      const b = await tovRun(gpu, 128, 300);
      const m: Record<string, string | number> = {};
      for (const [k, v] of Object.entries(a)) m[`${k}_64`] = v;
      for (const [k, v] of Object.entries(b)) m[`${k}_128`] = v;
      const f = (r: typeof a, lim: number) => r.drift_largest < lim && Math.abs(r.drift) < 0.005 && Math.abs(r.mass) < 1e-3 && r.floored === 0 && Math.abs(r.F_kHz / 2.696 - 1) < 0.03;
      return { pass: f(a, 0.025) && f(b, 0.015) && Math.abs(b.H1_kHz / 4.534 - 1) < 0.03, metrics: m };
    },
  },
];

/**
 * A star in equilibrium (reference/tov.ts: K = 100, Gamma = 2, central density 1.28e-3, the model
 * of Font et al. 2002) in its own metric, stored and not evolved (the Cowling approximation), in
 * isotropic coordinates in a box of side 24 with n cells, to time t: the central density's
 * history and the frequency of its largest oscillation.
 */
async function tovRun(gpu: Parameters<TestDef['run']>[0], n: number, t: number) {
  const K = 100;
  const rhoC = 1.28e-3;
  const star = tov(rhoC, K, 2);
  const air = 1e-8 * rhoC;
  const box = 24;
  const pr = {
    id: 'gr-tov', label: 'gr-tov', blurb: '', eos: 'ideal', eosParams: { gamma: 2 }, bcLo: all(OUTFLOW), bcHi: all(OUTFLOW), gravity: 'off', G: 0, box, tEnd: t, supports2d: false,
    init: () => (x: number, y: number, z: number) => {
      const q = star.at(Math.hypot(x, y, z));
      const rho = Math.max(q.rho, air);
      return { rho, vx: 0, vy: 0, vz: 0, p: K * rho * rho };
    },
  } as unknown as Problem;
  const field: MetricField = (x, y, z) => {
    const q = star.at(Math.hypot(x, y, z));
    return conformallyFlat(q.alpha, q.psi);
  };
  const cfg: Partial<SimConfig> = { relativity: 'general', metric: { mass: 0, stored: field }, riemann: 'hllc', limiter: 'mc', cfl: 0.4, ndim: 3, rhoFloor: 1e-3 * air, pFloor: 1e-6 * K * air * air };
  return withSim(gpu, pr, n, cfg, async (sim) => {
    const psi6 = star.at(0).psi ** 6;
    const ts: number[] = [];
    const rc: number[] = [];
    let mass0 = 0, mass = 0;
    const h = n / 2;
    // The mass, from the whole state: at the start and the end only (not the whole state read
    // back every 20 steps, 64 MB at 128^3).
    const massOf = async () => {
      const { u1 } = await sim.readState();
      let m = 0;
      for (let q = 0; q < n * n * n; q++) m += u1[4 * q];
      return m;
    };
    // The eight cells about the center, read one by one: D = sqrt(gamma) rho W there, the gas almost at rest.
    const center = async () => {
      let c = 0;
      for (let q = 0; q < 8; q++) {
        const at = [q & 1, (q >> 1) & 1, q >> 2].map((b) => (h - 1 + b + 0.5) / n) as [number, number, number];
        c += (await sim.probe(at))!.u1[0];
      }
      return c / 8 / psi6;
    };
    const rho0 = await center();
    mass0 = await massOf();
    let steps = 0;
    let d = await sim.diagnostics();
    while (d.t < t && steps < 200000) {
      sim.step(20);
      steps += 20;
      d = await sim.diagnostics();
      ts.push(d.t);
      rc.push((await center()) / rho0 - 1);
    }
    mass = await massOf();
    // The frequency: the largest of the least-squares power of the detrended history.
    const mean = rc.reduce((a, b) => a + b, 0) / rc.length;
    let slope = 0, den = 0;
    const tm = ts.reduce((a, b) => a + b, 0) / ts.length;
    ts.forEach((tt, i) => { slope += (tt - tm) * (rc[i] - mean); den += (tt - tm) ** 2; });
    slope /= den;
    const y = rc.map((v, i) => v - mean - slope * (ts[i] - tm));
    const kHz = (w: number) => w / (2 * Math.PI) / 4.925491e-6 / 1000;
    const pw: [number, number][] = [];
    for (let w = 0.02; w < 0.25; w += 0.0002) {
      let cs = 0, sn = 0;
      y.forEach((v, i) => { cs += v * Math.cos(w * ts[i]); sn += v * Math.sin(w * ts[i]); });
      pw.push([w, (2 * Math.hypot(cs, sn)) / y.length]);
    }
    // The peaks of the spectrum, largest first.
    const peaks = pw.filter((v, i) => i > 0 && i < pw.length - 1 && v[1] > pw[i - 1][1] && v[1] >= pw[i + 1][1]).sort((u, v) => v[1] - u[1]).slice(0, 4);
    const near = (f0: number) => peaks.map((v) => kHz(v[0])).sort((u, v) => Math.abs(u - f0) - Math.abs(v - f0))[0];
    // (G M_sun / c^3 = 4.925491e-6 s.)
    return {
      F_kHz: near(2.696), F_published_kHz: 2.696, H1_kHz: near(4.534), H1_published_kHz: 4.534, peaks_kHz_amplitude: peaks.map((v) => `${kHz(v[0]).toFixed(3)}: ${v[1].toExponential(2)}`).join(', '),
      drift: rc[rc.length - 1], drift_largest: Math.max(...rc.map(Math.abs)), mass: mass / mass0 - 1,
      star_mass: star.mass, star_radius: star.radiusIso, cells_per_radius: star.radiusIso / (box / n), steps, floored: d.floored, t: d.t, history: rc.filter((_, i) => i % 20 === 19).map((v) => v.toExponential(2)).join(' '),
    };
  });
}
