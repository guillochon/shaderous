// Ideal MHD on the uniform grid (docs/numerics.md section 21): the van Leer predictor-corrector with
// constrained transport (Stone & Gardiner 2009), the Gardiner & Stone (2005) edge electric
// fields, and HLLE or HLLD fluxes. A step is, after the timestep:
//
//   stage 1: fluxes (first order, from the state at the start), edge fields, half-step update
//   stage 2: fluxes (reconstructed from the half-step state), edge fields, full update
//
// The magnetic field lives on the faces of the cells (mhd/common.wgsl); the conserved state
// keeps its layout, with the magnetic energy B^2 / 2 in the total energy. The half-step state
// uses the hydro predictor's two textures and a face texture of its own.
import { domainLo } from '../domain';
import { assemble } from '../gpu/shaders';
import { bindGroup, bindGroupUsed, computePipeline, readTexture, tex3d, writeTexture } from '../gpu/device';
import { MAX, Reducer, SUM } from '../gpu/reduce';
import type { SimConfig } from '../sim';
import { PERIODIC } from '../problems/types';

/** The run evolves a magnetic field. */
export const mhdOn = (c: SimConfig): boolean => c.problem.mhd !== undefined;

/** The MHD Riemann solver for the run's choice: HLLE for HLL, HLLD (which resolves contacts) otherwise. */
// (With relativity HLLD is Mignone, Ugliano & Bodo's, mhd/riemann/rel_hlld.wgsl.)
export const mhdRiemann = (c: SimConfig): string => (c.riemann === 'hll' ? 'mhd/riemann/hlle.wgsl' : c.relativity !== 'off' ? 'mhd/riemann/rel_hlld.wgsl' : 'mhd/riemann/hlld.wgsl');

/**
 * Why this configuration cannot run with a magnetic field, or null if it can. Every physics option
 * couples to the field (docs/numerics.md section 21); this stays as the one place to
 * refuse a future option that does not.
 */
export function mhdUnsupported(c: SimConfig): string | null {
  // Gravity, point masses, cooling, species, viscosity and conduction all act on a field
  // (docs/numerics.md section 21). Obstacles and inflows do not: the MHD fluxes know no solid or
  // fixed cell (mhd/flux.wgsl), and gas flowed into an obstacle (a random setup gained 0.14% of
  // its mass in 200 steps between walls).
  if ((c.problem.setup?.parts ?? []).some((p) => p.kind === 'obstacle' || p.kind === 'inflow')) return 'obstacles and inflows are not available with a magnetic field yet';
  return null;
}

/** Annuli of a disk's Reynolds stress (mhd/mri.wgsl DISK_BINS). */
const DISK_BINS = 8;
/**
 * Magnetic diagnostics channels: magnetic energy, max |div B| dx, max |B|, max 1 / beta; then,
 * with a point mass, a disk's sums (mhd/mri.wgsl disk_channels): Maxwell stress, pressure,
 * rho Q_z, rho Q_phi and rho where beta >= 1, and per annulus rho v_R v_phi, rho v_R, rho v_phi
 * and rho; then, around a black hole, the rest mass and half the absolute magnetic flux crossing
 * the horizon, the largest Lorentz factor and the floored cells of relativity, and the energy and
 * angular momentum crossing the horizon (mhd/diagnostics.wgsl).
 */
export const MAG_OPS = [SUM, MAX, MAX, MAX, ...new Array<number>(5 + 4 * DISK_BINS).fill(SUM), SUM, SUM, MAX, SUM, SUM, SUM];

export interface MagDiagnostics {
  /** total magnetic energy, sum of B^2 / 2 over the cells */
  eMag: number;
  /** largest |div B| dx of any cell over the largest |B| on the grid */
  divB: number;
  /** largest |B| at a cell center */
  bMax: number;
  /** least plasma beta, 2p / B^2, of any cell (Infinity where there is no field) */
  betaMin: number;
  /**
   * For a disk around a point mass (Problem.disk), between the sink and the damping zone: the
   * Shakura-Sunyaev alphas, the volume-summed Maxwell stress -B_R B_phi and Reynolds stress
   * rho dv_R dv_phi over the summed pressure, the velocities measured from the mean flow of each
   * of eight annuli; and the MRI quality factors Q_z and Q_phi, mass-weighted over the gas where
   * beta >= 1 (mhd/mri.wgsl).
   */
  disk?: { alphaMaxwell: number; alphaReynolds: number; qz: number; qphi: number };
  /**
   * Around a black hole (SimConfig.metric), through a shell two cells thick just outside the
   * horizon: `mdot`, the rest mass falling in per unit time; `flux`, half the absolute magnetic
   * flux through the horizon (that of one hemisphere of a field threading the hole); and `phi`,
   * flux / sqrt(mdot), the dimensionless flux that saturates near 15 in these units (50 in
   * Gaussian ones) in a magnetically arrested disk; `edot` and `ldot`, the energy (rest mass
   * included) and the angular momentum about the spin axis going in per unit time, so that
   * 1 - edot / mdot is the efficiency of the accretion (negative edot: the hole is being spun
   * down faster than it is fed).
   */
  hole?: { mdot: number; flux: number; phi: number; edot: number; ldot: number };
  /**
   * With relativity: the largest Lorentz factor and the number of cells on a floor or limit of
   * the recovery, of the gas recovered with its field (Diagnostics.maxMach and .floored take them).
   */
  rel?: { wMax: number; floored: number };
}

/** The magnetic diagnostics from their reduction (MAG_OPS order); a disk's with `disk`. */
export function magneticFrom(r: Float32Array, disk = false, hole = false, rel = false): MagDiagnostics {
  const m: MagDiagnostics = { eMag: r[0], divB: r[2] > 0 ? r[1] / r[2] : 0, bMax: r[2], betaMin: r[3] > 0 ? 1 / r[3] : Infinity };
  if (disk && r[5] > 0) {
    // Each annulus's Reynolds stress about its mean flow: sum rho v_R v_phi - (sum rho v_R)(sum rho v_phi) / sum rho.
    let reynolds = 0;
    for (let b = 0; b < DISK_BINS; b++) {
      const [s, f, g, mass] = r.slice(9 + 4 * b, 13 + 4 * b);
      if (mass > 0) reynolds += s - (f * g) / mass;
    }
    m.disk = { alphaMaxwell: r[4] / r[5], alphaReynolds: reynolds / r[5], qz: r[8] > 0 ? r[6] / r[8] : 0, qphi: r[8] > 0 ? r[7] / r[8] : 0 };
  }
  if (rel) m.rel = { wMax: r[11 + 4 * DISK_BINS], floored: r[12 + 4 * DISK_BINS] };
  if (hole) {
    const o = 9 + 4 * DISK_BINS;
    m.hole = { mdot: r[o], flux: r[o + 1], phi: r[o] > 0 ? r[o + 1] / Math.sqrt(r[o]) : 0, edot: r[o + 4], ldot: r[o + 5] };
  }
  return m;
}

/**
 * The face field of the problem's initial conditions: texel (i, j, k) of a grid with one more
 * texel than cells along each axis (one along z in 2D) holds (b_x on the lower x face of cell
 * (i, j, k), b_y on its lower y face, b_z on its lower z face, 0). From a vector potential A,
 * b = curl A with A at the edge centers, so the divergence of every cell is zero up to
 * round-off; or the problem's face values directly.
 */
export function initialFaces(c: SimConfig, n: number, nz: number, dx: number): Float32Array {
  const spec = c.problem.mhd!;
  const dlo = domainLo(c);
  const fx = n + 1;
  // (A 1D run has one row of cells, so two rows of faces, laid out with the same stride.)
  const fy = faceRows(c, n);
  const fz = nz === 1 ? 1 : nz + 1;
  const out = new Float32Array(fx * fy * fz * 4);
  const flat = nz === 1;
  if (spec.faces) {
    const f = spec.faces(n, nz);
    if (f.length !== out.length) throw new Error(`MHD: the face field is for another grid (${f.length / 4} texels, not ${out.length / 4})`);
    return f;
  }
  // Face (lower) and center positions along an axis.
  const lo = (i: number, a: number) => i * dx + dlo[a];
  const mid = (i: number, a: number) => (i + 0.5) * dx + dlo[a];
  const zc = (k: number) => (flat ? 0 : mid(k, 2));
  const zl = (k: number) => (flat ? 0 : lo(k, 2));
  if (spec.potential) {
    const cyl = c.problem.geometry === 'cylindrical';
    const A = spec.potential(c.params, c.ndim);
    const ax = (i: number, j: number, k: number) => A(mid(i, 0), lo(j, 1), zl(k))[0];
    const ay = (i: number, j: number, k: number) => A(lo(i, 0), mid(j, 1), zl(k))[1];
    const az = (i: number, j: number, k: number) => A(lo(i, 0), lo(j, 1), zc(k))[2];
    for (let k = 0; k < fz; k++)
      for (let j = 0; j < fy; j++)
        for (let i = 0; i < fx; i++) {
          const o = 4 * ((k * fy + j) * fx + i);
          const dzAy = flat ? 0 : ay(i, j, k + 1) - ay(i, j, k);
          const dzAx = flat ? 0 : ax(i, j, k + 1) - ax(i, j, k);
          out[o] = (az(i, j + 1, k) - az(i, j, k) - dzAy) / dx;
          // An axisymmetric run's B_z = (1/R) d(R A_phi) / dR, its edges weighed by their radii
          // over the face's (as mhd/update.wgsl evolves it), so that the cylindrical divergence
          // starts at round-off.
          out[o + 1] = cyl ? (dzAx - ((i + 1) * az(i + 1, j, k) - i * az(i, j, k)) / (i + 0.5)) / dx : (dzAx - (az(i + 1, j, k) - az(i, j, k))) / dx;
          out[o + 2] = (ay(i + 1, j, k) - ay(i, j, k) - (ax(i, j + 1, k) - ax(i, j, k))) / dx;
        }
  }
  if (spec.face) {
    // With a potential too (a uniform field through a star's or a disk's own), the two add.
    const both = !!spec.potential;
    const F = spec.face(c.params, c.ndim);
    for (let k = 0; k < fz; k++)
      for (let j = 0; j < fy; j++)
        for (let i = 0; i < fx; i++) {
          const o = 4 * ((k * fy + j) * fx + i);
          const f = [F(0, lo(i, 0), mid(j, 1), zc(k)), F(1, mid(i, 0), lo(j, 1), zc(k)), F(2, mid(i, 0), mid(j, 1), zl(k))];
          for (let a = 0; a < 3; a++) out[o + a] = both ? out[o + a] + f[a] : f[a];
        }
  }
  // A 1D run's only divergence-free field has the same b_x on every x face: a potential or face
  // function that varies along x gives it its mean (a random 1D setup of a seed field started
  // with div B = 0.006). Along a periodic x texel n is never read and is left out of the mean.
  if (c.ndim === 1) {
    const faces = c.bcLo[0] === PERIODIC ? n : fx;
    let sum = 0;
    for (let i = 0; i < faces; i++) sum += out[4 * i];
    const mean = sum / faces;
    for (let j = 0; j < fy; j++) for (let i = 0; i < fx; i++) out[4 * (j * fx + i)] = mean;
  }
  return out;
}

/** Rows of face texels along y on a uniform grid of side n: one more than its rows of cells. */
export const faceRows = (c: { ndim: number }, n: number) => (c.ndim === 1 ? 2 : n + 1);

/** Cell-centered field of cell (i, j, k) from face texels as initialFaces lays them out. */
export function cellField(c: SimConfig, faces: Float32Array, n: number, nz: number, i: number, j: number, k: number): [number, number, number] {
  const fx = n + 1;
  const fy = faceRows(c, n);
  const up = (a: number, m: number, len: number) => (m + 1 === len && c.bcLo[a] === PERIODIC ? 0 : m + 1);
  const at = (a: number, ii: number, jj: number, kk: number) => faces[4 * ((kk * fy + jj) * fx + ii) + a];
  const kz = nz === 1 ? 0 : up(2, k, nz);
  return [
    0.5 * (at(0, i, j, k) + at(0, up(0, i, n), j, k)),
    0.5 * (at(1, i, j, k) + at(1, i, up(1, j, fy - 1), k)),
    0.5 * (at(2, i, j, k) + at(2, i, j, kz)),
  ];
}

interface MhdDeps {
  device: GPUDevice;
  cfg: SimConfig;
  n: number;
  /** rows of cells along y: n, or 1 in a 1D run */
  ny: number;
  nz: number;
  params: GPUBuffer;
  clock: GPUBuffer;
  /** state[parity] = [U1, U2] */
  state: GPUTexture[][];
  /** the half-step conserved state (the hydro predictor's textures) */
  half: GPUTexture[];
  /** slots of the hydro passes (equation of state, limiter, composition) */
  slots: Record<string, string>;
  /** the composition texture binding, if the composition varies */
  comp: Record<number, GPUTextureView>;
  /** gravity: self-gravity's field texture, and the point masses (mhd/update.wgsl) */
  gfield: GPUTexture;
  bh: GPUBuffer;
  /** with species: the face mass fluxes the species pass reads (hydro/species.wgsl) */
  massFlux?: GPUBuffer;
  /** with radiation: its two parities, which the timestep's rates read (binding 41) */
  radR?: GPUTexture[];
  /** the editing brush's uniform (edit/brush_core.wgsl), which the field brushes read */
  brush: GPUBuffer;
}

/** Bytes the flux and edge buffers of one slab may take, which sets how many layers it has. */
let slabBytes = 192 * 1024 ** 2;
/** Change it for runs built from now on (validation: many thin slabs on a small grid); null restores the default. */
export function setMhdSlabBytes(b: number | null) {
  slabBytes = b ?? 192 * 1024 ** 2;
}

/** Cells the list of the flux correction (mhd/fofc.wgsl) holds in one step, and its workgroups. */
const FOFC_LIST = 1 << 18;
const FOFC_GROUPS = 16;
const FOFC_ROUNDS = 2;

/** Layers of cells per slab of a 3D grid of side n (the whole grid if it fits). */
export function slabLayers(n: number, nz: number): number {
  if (nz === 1) return 1;
  const layer = 3 * (n + 4) ** 2 * 48 + (n + 1) ** 2 * 16;
  return Math.max(4, Math.min(nz, Math.floor(slabBytes / layer) - 4));
}

export class MhdPasses {
  /** face fields, faces[parity] with the state's parity */
  faces: GPUTexture[] = [];
  /** what each face's float32 rounding has left out (mhd/update.wgsl), by parity */
  comps: GPUTexture[] = [];
  /** half-step face field */
  halfFaces!: GPUTexture;
  private flux: GPUBuffer[] = [];
  private emf!: GPUBuffer;
  /** per slab: its first layer, its layers, and its (first layer, layers, last) uniform */
  private slabs: { z0: number; nz: number; buf: GPUBuffer }[] = [];
  /** The first-order flux correction after the update (mhd/fofc.wgsl): the list of cells it corrects. */
  private fofc!: GPUBuffer;
  /** [round 0's fix, round 1's] */
  private pFix: GPUComputePipeline[] = [];
  /** [the redo that lists more, the last round's] */
  private pRedo: GPUComputePipeline[] = [];
  /** [parity][slab]: the fix and the redo */
  private gFix: GPUBindGroup[][][] = [];
  private gRedo: GPUBindGroup[][][] = [];
  private pFlux: GPUComputePipeline[] = [];
  private pEmf: GPUComputePipeline[] = [];
  private pUpdate: GPUComputePipeline[] = [];
  /** A shearing box (mhd/shear.wgsl): [stage][mode] pipelines, [parity][stage][mode][slab] bind groups. */
  private shearScratch?: GPUBuffer;
  private pShear: GPUComputePipeline[][] = [];
  private gShear: GPUBindGroup[][][][] = [];
  pRates!: GPUComputePipeline;
  /** [parity][stage][slab] bind groups of each pass */
  private gFlux: GPUBindGroup[][][] = [];
  private gEmf: GPUBindGroup[][][] = [];
  private gUpdate: GPUBindGroup[][][] = [];
  gRates: GPUBindGroup[] = [];
  /** The field brushes (edit/field_brush.wgsl): faces, then energy; [parity] bind groups. */
  private pBrush: GPUComputePipeline[] = [];
  private gBrush: GPUBindGroup[][] = [];
  private redMag!: Reducer;
  /** The magnetic diagnostics' reduction result (MAG_OPS order), for the display's magnetic fields. */
  get magResult(): GPUBuffer {
    return this.redMag.result;
  }
  /** Reduce the magnetic diagnostics of the state at `parity` into magResult (the display's). */
  encodeMagnetic(pass: GPUComputePassEncoder, parity: number) {
    this.redMag.encode(pass, parity);
  }
  private dep: MhdDeps;

  /**
   * Bytes per cell of the MHD textures: five face textures (two parities of the field and of its
   * compensation, and the half step). The flux and edge buffers hold one slab of layers at a
   * time (slabLayers) and are not counted per cell.
   */
  static readonly cellBytes = 5 * 16;

  private constructor(dep: MhdDeps) {
    this.dep = dep;
  }

  static async create(dep: MhdDeps, rates: GPUBuffer): Promise<MhdPasses> {
    const m = new MhdPasses(dep);
    const { device: d, n, ny, nz } = dep;
    const fz = nz === 1 ? 1 : nz + 1;
    for (let p = 0; p < 2; p++) m.faces.push(tex3d(d, n + 1, 'rgba32float', `face field ${p}`, fz, ny + 1));
    for (let p = 0; p < 2; p++) m.comps.push(tex3d(d, n + 1, 'rgba32float', `face compensation ${p}`, fz, ny + 1));
    m.halfFaces = tex3d(d, n + 1, 'rgba32float', 'half-step face field', fz, ny + 1);
    const S = slabLayers(n, nz);
    const flux = (n + 4) * (ny + 4) * (nz === 1 ? 1 : S + 4) * 3 * 16;
    for (let a = 0; a < 3; a++) m.flux.push(d.createBuffer({ label: `MHD fluxes ${'xyz'[a]}`, size: flux, usage: GPUBufferUsage.STORAGE }));
    m.emf = d.createBuffer({ label: 'edge impulses', size: (n + 1) * (ny + 1) * (nz === 1 ? 1 : S + 1) * 16, usage: GPUBufferUsage.STORAGE });
    // A shearing box: the means of the two x planes' faces and edges (mhd/shear.wgsl), two vec4
    // per (side, layer, row).
    if (dep.cfg.problem.shear) m.shearScratch = d.createBuffer({ label: 'shearing box planes', size: 2 * (n + 1) * (nz === 1 ? 1 : S + 1) * 2 * 16, usage: GPUBufferUsage.STORAGE });
    for (let z0 = 0; z0 < nz; z0 += S) {
      const k = Math.min(S, nz - z0);
      const buf = d.createBuffer({ label: `MHD slab ${z0}`, size: 16, usage: GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST });
      d.queue.writeBuffer(buf, 0, new Int32Array([z0, k, z0 + k >= nz ? 1 : 0, 0]));
      m.slabs.push({ z0, nz: k, buf });
    }
    // The list holds up to FOFC_LIST cells a step; past that a cell is left as the step made it.
    m.fofc = d.createBuffer({ label: 'flux correction', size: 16 + 4 * Math.min(n * n * nz, FOFC_LIST), usage: GPUBufferUsage.STORAGE });
    await m.build(rates);
    return m;
  }

  /** Rebuild the pipelines after a change of the equation of state, limiter or Riemann solver. */
  async rebuild(rates: GPUBuffer, slots: Record<string, string>, comp: Record<number, GPUTextureView>) {
    this.dep.slots = slots;
    this.dep.comp = comp;
    await this.build(rates);
  }

  private async build(rates: GPUBuffer) {
    const { device: d, cfg, params, clock, state, half, comp } = this.dep;
    const slots = { ...this.dep.slots, mhd_riemann: mhdRiemann(cfg) };
    const v = (t: GPUTexture) => t.createView();
    const [f1, f2, e1, e2, u1, u2, prates, red, bf, be, fix, fixLast, redo, redoLast] = await Promise.all([
      computePipeline(d, assemble('mhd/flux.wgsl', slots), 'MHD fluxes 1', { STAGE: 1 }),
      computePipeline(d, assemble('mhd/flux.wgsl', slots), 'MHD fluxes 2', { STAGE: 2 }),
      computePipeline(d, assemble('mhd/emf.wgsl', slots), 'edge impulses 1', { STAGE: 1 }),
      computePipeline(d, assemble('mhd/emf.wgsl', slots), 'edge impulses 2', { STAGE: 2 }),
      computePipeline(d, assemble('mhd/update.wgsl', slots), 'MHD update 1', { STAGE: 1 }),
      computePipeline(d, assemble('mhd/update.wgsl', slots), 'MHD update 2', { STAGE: 2, SPECIES_FLUX: this.dep.massFlux ? 1 : 0 }),
      computePipeline(d, assemble('mhd/rates.wgsl', slots), 'MHD timestep rates'),
      Reducer.create(
        d,
        [this.dep.n, this.dep.ny, this.dep.nz],
        MAG_OPS,
        'mhd/diagnostics.wgsl',
        slots,
        [0, 1].map((p) => ({ 0: params, 1: v(this.dep.state[p][0]), 2: v(this.dep.state[p][1]), 4: v(this.faces[p]), 5: this.dep.bh, ...comp })),
        'magnetic diagnostics',
      ),
      computePipeline(d, assemble('edit/field_brush.wgsl', slots), 'field brush faces', undefined, 'faces'),
      computePipeline(d, assemble('edit/field_brush.wgsl', slots), 'field brush energy', undefined, 'energy'),
      computePipeline(d, assemble('mhd/flux.wgsl', slots), 'MHD flux correction fix', { STAGE: 2 }, 'fix_main'),
      computePipeline(d, assemble('mhd/flux.wgsl', slots), 'MHD flux correction fix, last round', { STAGE: 2, FOFC_ALL_LEVELS: 1 }, 'fix_main'),
      computePipeline(d, assemble('mhd/update.wgsl', slots), 'MHD flux correction redo', { STAGE: 2, SPECIES_FLUX: this.dep.massFlux ? 1 : 0, FOFC_LIST_MORE: 1 }, 'redo_main'),
      computePipeline(d, assemble('mhd/update.wgsl', slots), 'MHD flux correction redo, last round', { STAGE: 2, SPECIES_FLUX: this.dep.massFlux ? 1 : 0 }, 'redo_main'),
    ]);
    this.pFix = [fix, fixLast];
    this.pRedo = [redo, redoLast];
    this.pBrush = [bf, be];
    this.gBrush = [0, 1].map((p) => {
      const o = 1 - p;
      return [
        bindGroup(d, bf, { 0: params, 1: this.dep.brush, 2: v(this.faces[p]), 3: v(this.comps[p]), 4: v(this.faces[o]), 5: v(this.comps[o]) }),
        bindGroup(d, be, { 0: params, 2: v(this.faces[p]), 6: v(this.faces[o]), 7: v(state[p][0]), 8: v(state[p][1]), 9: v(state[o][0]), 10: v(state[o][1]) }),
      ];
    });
    if (this.shearScratch) {
      this.pShear = await Promise.all([1, 2].map((st) => Promise.all([0, 1, 2, 3].map((mode) => computePipeline(d, assemble('mhd/shear.wgsl', slots), `shearing box planes ${st}/${mode}`, { STAGE: st, MODE: mode })))));
    }
    this.pFlux = [f1, f2];
    this.pEmf = [e1, e2];
    this.pUpdate = [u1, u2];
    this.pRates = prates;
    this.redMag = red;
    const fl = { 5: this.flux[0], 6: this.flux[1], 7: this.flux[2] };
    this.gFlux = [];
    this.gShear = [];
    this.gEmf = [];
    this.gUpdate = [];
    this.gRates = [];
    this.gFix = [];
    this.gRedo = [];
    const fofc = { 34: this.fofc };
    for (let p = 0; p < 2; p++) {
      const o = 1 - p;
      const start = { 2: v(state[p][0]), 3: v(state[p][1]), 4: v(this.faces[p]) };
      const mid = { 2: v(half[0]), 3: v(half[1]), 4: v(this.halfFaces) };
      // The start again, for stage 2's first-order flux correction (mhd/face_flux.wgsl).
      const startAgain = { 9: v(state[p][0]), 10: v(state[p][1]), 11: v(this.faces[p]) };
      const perSlab = (fn: (slab: GPUBuffer) => GPUBindGroup) => this.slabs.map((s) => fn(s.buf));
      this.gFlux.push([
        perSlab((sb) => bindGroup(d, f1, { 0: params, 1: clock, ...start, ...fl, 14: sb, ...comp, ...startAgain, ...fofc })),
        perSlab((sb) => bindGroup(d, f2, { 0: params, 1: clock, ...mid, ...fl, 14: sb, ...comp, ...startAgain, ...fofc })),
      ]);
      // The fix reads the start of the step and writes the slab's fluxes; [round][slab].
      this.gFix.push([fix, fixLast].map((pipe) => this.slabs.map((sl) => bindGroupUsed(d, pipe, { 0: params, 1: clock, ...mid, ...fl, 14: sl.buf, ...comp, ...startAgain, ...fofc }, 'MHD flux correction fix'))));
      // The edges read the density, momentum and faces (mhd/emf.wgsl), and the energy (3) for
      // relativity's velocity (mhd/rel.wgsl; the shader names it either way, so it is bound),
      // but not, as they run no equation of state, the composition.
      this.gEmf.push([
        perSlab((sb) => bindGroup(d, e1, { 0: params, 1: clock, 2: start[2], 3: start[3], 4: start[4], ...fl, 8: this.emf, 14: sb })),
        perSlab((sb) => bindGroup(d, e2, { 0: params, 1: clock, 2: mid[2], 3: mid[3], 4: mid[4], ...fl, 8: this.emf, 14: sb })),
      ]);
      // Stage 1 writes the half-step state, so its unused half-step inputs (12, 13) take the
      // start's, and its unused compensation output (16) the other parity's, which stage 2
      // overwrites.
      const upd = (pipe: GPUComputePipeline, out: Record<number, GPUTextureView>, h: GPUTexture[]) =>
        perSlab((sb) =>
          bindGroup(d, pipe, {
            0: params, 1: clock, ...start, ...fl, 8: this.emf, ...out, 12: v(h[0]), 13: v(h[1]), 14: sb, 15: v(this.comps[p]), 16: v(this.comps[o]), ...comp,
            17: v(this.dep.gfield), 20: this.dep.bh, 18: this.dep.massFlux ?? this.noFlux(), ...fofc,
          }),
        );
      // The shearing box's passes read the stage's faces (for B_x) and rewrite the x fluxes and
      // the edges.
      if (this.shearScratch) {
        const sh = this.shearScratch;
        this.gShear.push([start, mid].map((st, s) => this.pShear[s].map((pipe) => perSlab((sb) => bindGroup(d, pipe, { 0: params, 1: clock, 4: st[4], 5: this.flux[0], 8: this.emf, 14: sb, 19: sh })))));
      }
      this.gUpdate.push([
        upd(u1, { 9: v(half[0]), 10: v(half[1]), 11: v(this.halfFaces) }, state[p]),
        upd(u2, { 9: v(state[o][0]), 10: v(state[o][1]), 11: v(this.faces[o]) }, half),
      ]);
      // The redo reads the new faces the update wrote (37), and writes cells alone.
      // [round kind][slab]: each redo pipeline has its own layout.
      this.gRedo.push(
        [redo, redoLast].map((pipe) =>
          this.slabs.map((sl) =>
            bindGroupUsed(d, pipe, {
              0: params, 1: clock, ...start, ...fl, 8: this.emf, 9: v(state[o][0]), 10: v(state[o][1]), 12: v(half[0]), 13: v(half[1]), 14: sl.buf, 15: v(this.comps[p]), ...comp,
              17: v(this.dep.gfield), 20: this.dep.bh, 18: this.dep.massFlux ?? this.noFlux(), ...fofc, 37: v(this.faces[o]),
            }, 'MHD flux correction redo'),
          ),
        ),
      );
      // (One for each parity of the radiation too, with it: gRates[2 p + q].)
      for (let q = 0; q < 2; q++)
        this.gRates.push(bindGroup(d, prates, { 0: params, 1: v(state[p][0]), 2: v(state[p][1]), 4: v(this.faces[p]), 5: v(this.dep.gfield), 6: rates, 20: this.dep.bh, ...comp, ...((this.dep.radR ? { 41: v(this.dep.radR[q]) } : {}) as Record<number, GPUTextureView>) }));
    }
  }

  private dispatch(pass: GPUComputePassEncoder, dims: number[]) {
    pass.dispatchWorkgroups(Math.ceil(dims[0] / 8), Math.ceil(dims[1] / 8), Math.ceil(dims[2] / 4));
  }

  /** Without species, the update's mass-flux binding: one word that nothing reads. */
  private placeholderFlux?: GPUBuffer;
  private noFlux(): GPUBuffer {
    this.placeholderFlux ??= this.dep.device.createBuffer({ size: 16, usage: GPUBufferUsage.STORAGE });
    return this.placeholderFlux;
  }

  /**
   * A field brush (edit/field_brush.wgsl, the Brush uniform already written): the faces from
   * `parity` into the other, changed inside the brush, then the cells, their energy changed
   * with the field's.
   */
  encodeFieldBrush(pass: GPUComputePassEncoder, parity: number) {
    const { n, ny, nz } = this.dep;
    pass.setPipeline(this.pBrush[0]);
    pass.setBindGroup(0, this.gBrush[parity][0]);
    this.dispatch(pass, [n + 1, ny + 1, nz === 1 ? 1 : nz + 1]);
    pass.setPipeline(this.pBrush[1]);
    pass.setBindGroup(0, this.gBrush[parity][1]);
    this.dispatch(pass, [n, ny, nz]);
  }

  /**
   * Copy the faces and their compensations from parity `from` to `to`: where a pass outside the
   * step (the second half kick, a brush) has moved the cell state to the other parity, the
   * field goes with it.
   */
  copyFaces(enc: GPUCommandEncoder, from: number, to: number) {
    for (const t of [this.faces, this.comps]) {
      enc.copyTextureToTexture({ texture: t[from] }, { texture: t[to] }, [t[from].width, t[from].height, t[from].depthOrArrayLayers]);
    }
  }

  /**
   * Encode the two stages of a step from the state at `parity` into the other parity (the clock
   * already holds dt). Each stage runs slab by slab; stage 2 starts once stage 1 has written the
   * whole half-step state, which its stencils reach across slabs for.
   */
  encode(pass: GPUComputePassEncoder, parity: number) {
    const { n, ny, nz } = this.dep;
    const flat = nz === 1;
    for (let s = 0; s < 2; s++) {
      this.slabs.forEach((sl, i) => {
        const last = sl.z0 + sl.nz >= nz;
        pass.setPipeline(this.pFlux[s]);
        pass.setBindGroup(0, this.gFlux[parity][s][i]);
        this.dispatch(pass, [n + 4, ny + 4, flat ? 1 : sl.nz + 4]);
        this.encodeShear(pass, parity, s, i, [0, 1], flat ? 1 : sl.nz);
        pass.setPipeline(this.pEmf[s]);
        pass.setBindGroup(0, this.gEmf[parity][s][i]);
        this.dispatch(pass, [n + 1, ny + 1, flat ? 1 : sl.nz + 1]);
        this.encodeShear(pass, parity, s, i, [2, 3], flat ? 1 : sl.nz + 1);
        pass.setPipeline(this.pUpdate[s]);
        pass.setBindGroup(0, this.gUpdate[parity][s][i]);
        this.dispatch(pass, [n + 1, ny + 1, flat ? 1 : sl.nz + (last ? 1 : 0)]);
        if (s === 1) {
          // The first-order flux correction (mhd/fofc.wgsl), in its rounds, which end at once if no
          // cell was flagged.
          for (let r = 0; r < FOFC_ROUNDS; r++) {
            const last = r === FOFC_ROUNDS - 1 ? 1 : 0;
            pass.setPipeline(this.pFix[last]);
            pass.setBindGroup(0, this.gFix[parity][last][i]);
            pass.dispatchWorkgroups(FOFC_GROUPS);
            pass.setPipeline(this.pRedo[last]);
            pass.setBindGroup(0, this.gRedo[parity][last][i]);
            pass.dispatchWorkgroups(FOFC_GROUPS);
          }
        }
      });
    }
  }

  /** A shearing box: the given modes of mhd/shear.wgsl for stage s on slab i, over `layers` layers. */
  private encodeShear(pass: GPUComputePassEncoder, parity: number, s: number, i: number, modes: number[], layers: number) {
    if (!this.shearScratch) return;
    for (const mode of modes) {
      pass.setPipeline(this.pShear[s][mode]);
      pass.setBindGroup(0, this.gShear[parity][s][mode][i]);
      pass.dispatchWorkgroups(Math.ceil((this.dep.n + 1) / 8), Math.ceil(layers / 8), 2);
    }
  }

  /** Encode the first stage of the timestep reduction for the state at `parity`. */
  encodeRates(pass: GPUComputePassEncoder, parity: number, radParity = 0) {
    pass.setPipeline(this.pRates);
    pass.setBindGroup(0, this.gRates[2 * parity + radParity]);
    const { n, ny, nz } = this.dep;
    this.dispatch(pass, [n, ny, nz]);
  }

  /** Upload a face field (initialFaces' layout) as the state at `parity`, with nothing to compensate. */
  setFaces(faces: Float32Array, parity = 0) {
    const { n, ny, nz } = this.dep;
    const fz = nz === 1 ? 1 : nz + 1;
    writeTexture(this.dep.device, this.faces[parity], n + 1, 4, faces, fz, ny + 1);
    writeTexture(this.dep.device, this.comps[parity], n + 1, 4, new Float32Array(faces.length), fz, ny + 1);
  }

  /** The face field at `parity`, in initialFaces' layout (slow: tests and snapshots). */
  readFaces(parity: number): Promise<Float32Array> {
    const { n, ny, nz } = this.dep;
    return readTexture(this.dep.device, this.faces[parity], n + 1, 4, nz === 1 ? 1 : nz + 1, ny + 1);
  }

  /** Magnetic energy and divergence of the state at `parity`. */
  async diagnostics(parity: number): Promise<MagDiagnostics> {
    const d = this.dep.device;
    const enc = d.createCommandEncoder();
    const pass = enc.beginComputePass();
    this.redMag.encode(pass, parity);
    pass.end();
    const size = 4 * MAG_OPS.length;
    const buf = d.createBuffer({ size, usage: GPUBufferUsage.COPY_DST | GPUBufferUsage.MAP_READ });
    enc.copyBufferToBuffer(this.redMag.result, 0, buf, 0, size);
    d.queue.submit([enc.finish()]);
    await buf.mapAsync(GPUMapMode.READ);
    const r = new Float32Array(buf.getMappedRange().slice(0));
    buf.unmap();
    buf.destroy();
    // (A shearing box's in its local frame: mhd/mri.wgsl.)
    return magneticFrom(r, !!this.dep.cfg.problem.disk || !!this.dep.cfg.problem.shear, this.dep.cfg.relativity === 'general', this.dep.cfg.relativity !== 'off');
  }

  destroy() {
    for (const t of [...this.faces, ...this.comps]) t.destroy();
    this.halfFaces?.destroy();
    for (const sl of this.slabs) sl.buf.destroy();
    this.fofc?.destroy();
    for (const b of this.flux) b.destroy();
    this.emf?.destroy();
  }
}
