// A periodic box of D dimensions (Problem.hyper; plans/four-dimensional.md), behind the same
// Simulation interface as the uniform and adaptive grids. Its passes are written for the run's D
// (src/hyper/gen.ts): the uniform grid's scheme for a barotropic gas or an ideal one, on storage
// buffers in place of 3D textures (a 128^4 grid folded into a texture would be 16384 deep), at
// single precision or half (HyperSpec.precision).
//
// The page sees a 3D box: the cut through the grid at a cell along each axis past z, written
// after every batch of steps into two textures laid out as the uniform grid's state
// (u1 = (rho, rho v), u2 = (E, rho e, 0, 0)), which render/field.wgsl reads as it reads that
// grid's. Probes, slices, projections and profiles therefore work on the cut unchanged.
import { HYPER_DRIVE_BYTES, hyperDriveOn, packHyperDrive } from './drive';
import type { Gpu } from '../gpu/device';
import { bindGroupUsed, computePipeline } from '../gpu/device';
import { assemble, assembleCode } from '../gpu/shaders';
import { beginPass } from '../gpu/timing';
import { EOS_MODULES, makeEos } from '../eos/eos';
import { writeDrive } from '../hydro/drive';
import { domainLo } from '../domain';
import type { HyperSpec } from '../problems/types';
import { CLOCK_BYTES, clockState, MASS_FLOATS, packParams, PARAM_BYTES, readTexels, uniformField, type BrushOp, type CellProbe, type Diagnostics, type SimConfig, type Simulation } from '../sim';
import { BIND, DIAG_CHUNK, DIAG_MAXES, diagSums, groups2, HYPER_BRUSH_BYTES, PEAK_KEYS, PROJECT_BYTES, hyperCode, hyperGrid, packing, predFields, stateFields, valueBytes, WG, type HyperBounds, type HyperGrid, type Packing, type StoreOpts } from './gen';
import { hyperBrushes, HyperTracers, packHyperBrush, type CutGeometry } from './tools';
import { fromHalfBits, toHalfBits } from './half';
import { hyperBytes, hyperDims, hyperSides, hyperStore, hyperUnsupported } from './shape';

type Pipe = GPUComputePipeline;

/**
 * A run's faces, obstacles and gravity, as the passes are written for them (src/hyper/gen.ts):
 * the faces of x, y and z the run's, those past z its box's (HyperSpec.bc, periodic by default),
 * and the uniform field where it has a part along the box's axes.
 */
export function hyperBounds(c: SimConfig): HyperBounds {
  const h = c.problem.hyper as HyperSpec;
  const D = h.dims;
  const face = (three: readonly number[], past: readonly number[] | undefined) => [...Array(D).keys()].map((a) => (a < 3 ? three[a] : (past?.[a - 3] ?? 0)));
  const g = uniformField(c);
  return {
    lo: face(c.bcLo, h.bc?.lo),
    hi: face(c.bcHi, h.bc?.hi),
    obstacles: h.obstacles ?? [],
    dx: c.problem.box / c.n,
    gravity: g.slice(0, Math.min(D, 3)).some((x) => x !== 0),
  };
}

export class SimN implements Simulation {
  readonly device: GPUDevice;
  cfg: SimConfig;
  readonly n: number;
  readonly nz: number;
  readonly D: number;
  readonly grid: HyperGrid;
  readonly dx: number;
  cur = 0;
  speciesCur = 0;
  readonly speciesStride = 0;
  readonly massCount = 0;
  readonly preparing = false;
  readonly fieldShader = 'render/field.wgsl';
  readonly displayDims: [number, number, number];
  /** The cut's cell along each axis past z. */
  cutAt: number[];
  /** The run is stirred (src/hyper/drive.ts). */
  private get driven(): boolean {
    return hyperDriveOn(this.cfg.driving);
  }
  /** How far the cut's x axis is turned toward w, in degrees (0 to 90): display only. */
  tilt = 0;
  /** An energy equation (an ideal gas), and half-precision storage. */
  readonly store: StoreOpts;

  private params: GPUBuffer;
  private clock: GPUBuffer;
  private clockPreview: GPUBuffer;
  private bh: GPUBuffer;
  private red: GPUBuffer;
  private rates: GPUBuffer;
  private dg: GPUBuffer;
  private cutUni: GPUBuffer;
  /** The turbulence driving's modes (src/hyper/drive.ts). */
  private hdrive: GPUBuffer;
  private mag: GPUBuffer;
  private none: GPUTexture;
  /** The state's buffers, by parity, and the half-step state's. */
  private U: GPUBuffer[][];
  private R: GPUBuffer[];
  private pu: Packing;
  private pr: Packing;
  /** The cut, as the uniform grid's state textures. */
  private C1: GPUTexture;
  private C2: GPUTexture;
  /** The cut's momenta along w, v and u (zero for those the box lacks). */
  private C3: GPUTexture;
  private staging: GPUBuffer;
  private stagingBusy = false;
  private destroyed = false;
  private disp: [number, number];
  private diagGroups: [number, number];

  private p!: { rates: Pipe; reduce: Pipe; predict: Pipe; update: Pipe; diag: Pipe; cut: Pipe; drive: Pipe; clock: Pipe; clockPreview: Pipe; brush: Pipe; tracers: Pipe; project: Pipe | null };
  private g!: { rates: GPUBindGroup[]; reduce: GPUBindGroup; predict: GPUBindGroup[]; update: GPUBindGroup[]; diag: GPUBindGroup[]; cut: GPUBindGroup[]; drive: GPUBindGroup; clock: GPUBindGroup; clockPreview: GPUBindGroup; brush: GPUBindGroup[]; tracers: GPUBindGroup[]; project: GPUBindGroup[] };
  /** The hypervolume's uniform: its rotation and the peak's key. */
  private projUni: GPUBuffer;
  /**
   * The hypervolume (D > 3): the page's box shows every axis past z at once, each texel the cell
   * where `peak` is largest along the fourth direction (turned by `rotation`, degrees in the xw,
   * yw and zw planes) and over v and u, and the renderer hues it by where along w that lies.
   */
  hypervolume: { on: boolean; rotation: [number, number, number]; peak: (typeof PEAK_KEYS)[number] } = { on: false, rotation: [0, 0, 0], peak: 'density' };
  /** The renderer hues the volume by the peak's place along w (render/raymarch.wgsl). */
  get hyperHue(): boolean {
    return this.D > 3 && this.hypervolume.on && !!this.p?.project;
  }
  /** The hypervolume's hue, as the drawn box (BIND.hue). */
  readonly hue: GPUTexture;
  /** The drawn obstacles: a bit per cell of x, y and z (src/hyper/gen.ts BIND.mask). */
  private mask: GPUBuffer;
  /** The brush's uniform. */
  private brushUni: GPUBuffer;
  /** Obstacles have been drawn since the run was built: the passes read the mask. */
  private painted = false;
  /** Brushes that wait for passes being built. */
  private waiting: BrushOp[] = [];
  /** The query tool's tracers (src/hyper/tools.ts). */
  readonly tools: HyperTracers;
  readonly toolTracers = true;

  private constructor(gpu: Gpu, cfg: SimConfig) {
    const d = gpu.device;
    this.device = d;
    this.cfg = cfg;
    const h = cfg.problem.hyper as HyperSpec;
    this.D = h.dims;
    this.grid = hyperGrid(hyperSides(cfg));
    this.n = cfg.n;
    this.dx = cfg.problem.box / cfg.n;
    this.displayDims = hyperDims(cfg);
    this.nz = this.displayDims[2];
    this.cutAt = this.grid.sides.slice(3).map((s) => Math.floor(s / 2));
    const cells = this.grid.cells;
    this.store = hyperStore(cfg);
    if (this.store.half && !d.features.has('shader-f16')) throw new Error('half-precision storage needs a GPU with 16-bit floats in shaders (shader-f16), which this one does not offer');
    const bytes = valueBytes(this.store.half);
    const maxBinding = d.limits.maxStorageBufferBindingSize;
    this.pu = packing(stateFields(this.D, this.store.energy), cells, maxBinding, bytes);
    this.pr = packing(predFields(this.D, this.store.energy), cells, maxBinding, bytes);
    const bound = 2 * this.pu.buffers + this.pr.buffers;
    if (bound > d.limits.maxStorageBuffersPerShaderStage) {
      throw new Error(`a ${this.D}-dimensional grid of ${cells} cells needs ${bound} storage buffers in its update; this GPU binds ${d.limits.maxStorageBuffersPerShaderStage}`);
    }
    const storage = GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST | GPUBufferUsage.COPY_SRC;
    const buffers = (p: Packing, label: string) =>
      [...Array(p.buffers).keys()].map((b) => d.createBuffer({ label: `${label} ${b}`, size: bytes * cells * Math.min(p.perBuffer, p.fields - b * p.perBuffer), usage: storage }));
    this.U = [buffers(this.pu, 'D-dim state 0'), buffers(this.pu, 'D-dim state 1')];
    this.R = buffers(this.pr, 'D-dim half step');
    this.params = d.createBuffer({ label: 'D-dim params', size: PARAM_BYTES, usage: GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST });
    this.clock = d.createBuffer({ label: 'D-dim clock', size: CLOCK_BYTES, usage: storage });
    this.clockPreview = d.createBuffer({ label: 'D-dim clock preview', size: CLOCK_BYTES, usage: storage });
    this.bh = d.createBuffer({ label: 'D-dim (no point masses)', size: MASS_FLOATS * 4, usage: storage | GPUBufferUsage.STORAGE });
    this.red = d.createBuffer({ label: 'D-dim rate', size: 16, usage: storage });
    this.disp = groups2(Math.ceil(cells / WG));
    this.rates = d.createBuffer({ label: 'D-dim rates', size: 4 * this.disp[0] * this.disp[1], usage: storage });
    this.diagGroups = groups2(Math.ceil(cells / (WG * DIAG_CHUNK)));
    const rec = diagSums(this.D) + DIAG_MAXES;
    this.dg = d.createBuffer({ label: 'D-dim diagnostics', size: 4 * rec * this.diagGroups[0] * this.diagGroups[1], usage: storage });
    this.staging = d.createBuffer({ label: 'D-dim staging', size: CLOCK_BYTES + this.dg.size, usage: GPUBufferUsage.COPY_DST | GPUBufferUsage.MAP_READ });
    this.cutUni = d.createBuffer({ label: 'D-dim cut', size: 32, usage: GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST });
    this.hdrive = d.createBuffer({ label: 'D-dim driving', size: HYPER_DRIVE_BYTES, usage: GPUBufferUsage.UNIFORM | GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST });
    this.mag = d.createBuffer({ label: 'D-dim (no field)', size: 16, usage: GPUBufferUsage.STORAGE });
    const tex = (label: string, size: [number, number, number]) =>
      d.createTexture({ label, size, dimension: '3d', format: 'rgba32float', usage: GPUTextureUsage.STORAGE_BINDING | GPUTextureUsage.TEXTURE_BINDING | GPUTextureUsage.COPY_SRC });
    this.C1 = tex('D-dim cut u1', this.displayDims);
    this.C2 = tex('D-dim cut u2', this.displayDims);
    this.C3 = tex('D-dim cut momenta past z', this.displayDims);
    this.none = tex('D-dim placeholder', [1, 1, 1]);
    const maskCells = this.grid.sides.slice(0, 3).reduce((p, n) => p * n, 1);
    this.mask = d.createBuffer({ label: 'D-dim drawn obstacles', size: 4 * Math.max(1, Math.ceil(maskCells / 32)), usage: storage });
    this.hue = d.createTexture({ label: 'D-dim hypervolume hue', size: this.displayDims, dimension: '3d', format: 'rgba16float', usage: GPUTextureUsage.STORAGE_BINDING | GPUTextureUsage.TEXTURE_BINDING | GPUTextureUsage.COPY_SRC });
    this.projUni = d.createBuffer({ label: 'D-dim hypervolume', size: PROJECT_BYTES, usage: GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST });
    this.brushUni = d.createBuffer({ label: 'D-dim brush', size: HYPER_BRUSH_BYTES, usage: GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST });
    this.tools = new HyperTracers(d, () => this.geometry());
    this.writeParams();
  }

  /** Where the cut lies (src/hyper/tools.ts). */
  private geometry(): CutGeometry {
    return { D: this.D, sides: this.grid.sides, cutAt: this.cutAt, tilt: this.tilt, dx: this.dx, lo: domainLo(this.cfg) };
  }

  /** The faces, obstacles and field the passes are to be written for. */
  private bounds(): HyperBounds {
    return { ...hyperBounds(this.cfg), ...(this.painted ? { painted: true } : {}) };
  }

  /** Build the passes again (new faces, field or drawn obstacles): steps wait for them. */
  private rebuild() {
    const done: Promise<void> = this.buildHydro().finally(() => {
      if (this.rebuilding === done) this.rebuilding = null;
    });
    this.rebuilding = done;
  }

  static async create(gpu: Gpu, cfg: SimConfig): Promise<SimN> {
    // (As Sim.create and AmrSim.create: self-gravity, say, was dropped without a word.)
    const why = hyperUnsupported(cfg);
    if (why) throw new Error(`${cfg.problem.hyper?.dims}-dimensional box: ${why}`);
    const sim = new SimN(gpu, cfg);
    // (The device's driving buffer is a shared binding the clock pipeline's bind group needs: it
    // holds no modes here, as the run drives with its own.)
    writeDrive(sim.device, { ...cfg.driving, accel: 0 }, Math.min(sim.D, 3) as 1 | 2 | 3, cfg.problem.box);
    await sim.buildHydro();
    sim.reset();
    return sim;
  }

  get paramBuffer(): GPUBuffer {
    return this.params;
  }
  get clockBuffer(): GPUBuffer {
    return this.clock;
  }

  /** Bytes the grid's buffers take on the GPU. */
  static bytes(D: number, cells: number, store?: StoreOpts): number {
    return hyperBytes(D, cells, store);
  }

  writeParams() {
    const buf = packParams(this.cfg, { dims: this.displayDims, dx: this.dx, rhoMean: 0, selfGravity: false, masses: 0 });
    this.device.queue.writeBuffer(this.params, 0, buf);
    // (The passes are written for the faces and whether the field acts: new ones when they change.)
    if (this.builtFor !== undefined && JSON.stringify(this.bounds()) !== this.builtFor) this.rebuild();
    this.onParams?.();
  }
  /** The faces and field the passes were written for (hyperBounds, as JSON). */
  private builtFor?: string;
  /** New passes being built, after a change of the faces or the field. */
  private rebuilding: Promise<void> | null = null;
  onParams?: () => void;

  async buildHydro(): Promise<void> {
    const d = this.device;
    const bounds = this.bounds();
    this.builtFor = JSON.stringify(bounds);
    const code = hyperCode(this.grid, this.pu, this.pr, this.displayDims, this.store, bounds);
    const slots = { eos: EOS_MODULES[this.cfg.eos], limiter: `hydro/limiters/${this.cfg.limiter}.wgsl` };
    const pipe = (src: string, label: string) => computePipeline(d, assembleCode(src, slots), `${this.D}-dim ${label}`);
    const [rates, reduce, predict, update, diag, cut, drive, clock, clockPreview, brush, tracers, project] = await Promise.all([
      pipe(code.rates, 'rates'),
      computePipeline(d, code.reduce, `${this.D}-dim rate reduction`),
      pipe(code.predict, 'predictor'),
      pipe(code.update, 'update'),
      pipe(code.diag, 'diagnostics'),
      pipe(code.cut, 'cut'),
      pipe(code.drive, 'driving'),
      // (The device's driving is not this run's: the drive pass advances its own.)
      computePipeline(d, assemble('hydro/clock.wgsl'), 'clock', { ADVANCE_DRIVE: 0 }),
      computePipeline(d, assemble('hydro/clock.wgsl'), 'clock preview', { ADVANCE_DRIVE: 0 }),
      pipe(code.brush, 'brush'),
      pipe(code.tracers, 'tracers'),
      code.project ? pipe(code.project, 'hypervolume') : Promise.resolve(null),
    ]);
    if (this.destroyed) return;
    this.p = { rates, reduce, predict, update, diag, cut, drive, clock, clockPreview, brush, tracers, project };
    const set = (bufs: GPUBuffer[], base: number) => Object.fromEntries(bufs.map((b, i) => [base + i, b]));
    const both = [0, 1];
    const common = { 0: this.params, [BIND.clock]: this.clock, [BIND.mask]: this.mask };
    this.g = {
      rates: both.map((q) => bindGroupUsed(d, rates, { ...common, ...set(this.U[q], BIND.u), [BIND.rates]: this.rates })),
      reduce: bindGroupUsed(d, reduce, { [BIND.rates]: this.rates, [BIND.red]: this.red }),
      predict: both.map((q) => bindGroupUsed(d, predict, { ...common, ...set(this.U[q], BIND.u), ...set(this.R, BIND.r) })),
      update: both.map((q) => bindGroupUsed(d, update, { ...common, ...set(this.U[q], BIND.u), ...set(this.R, BIND.r), ...set(this.U[1 - q], BIND.o), [BIND.drive]: this.hdrive })),
      diag: both.map((q) => bindGroupUsed(d, diag, { ...common, ...set(this.U[q], BIND.u), [BIND.diag]: this.dg })),
      cut: both.map((q) => bindGroupUsed(d, cut, { ...common, ...set(this.U[q], BIND.u), [BIND.cut1]: this.C1.createView(), [BIND.cut2]: this.C2.createView(), [BIND.cut3]: this.C3.createView(), [BIND.cutAt]: this.cutUni })),
      drive: bindGroupUsed(d, drive, { ...common, [BIND.drive]: this.hdrive }),
      clock: bindGroupUsed(d, clock, { 0: this.params, 1: this.red, 2: this.clock, 3: this.bh }),
      clockPreview: bindGroupUsed(d, clockPreview, { 0: this.params, 1: this.red, 2: this.clockPreview, 3: this.bh }),
      brush: both.map((q) => bindGroupUsed(d, brush, { ...common, ...set(this.U[q], BIND.u), [BIND.brush]: this.brushUni })),
      tracers: both.map((q) => bindGroupUsed(d, tracers, { ...common, ...set(this.U[q], BIND.u), [BIND.tracers]: this.tools.buffer })),
      project: project ? both.map((q) => bindGroupUsed(d, project, { ...common, ...set(this.U[q], BIND.u), [BIND.cut1]: this.C1.createView(), [BIND.cut2]: this.C2.createView(), [BIND.cut3]: this.C3.createView(), [BIND.project]: this.projUni, [BIND.hue]: this.hue.createView() })) : [],
    };
    // (Brushes that waited for these passes: the drawn obstacles' first.)
    const waiting = this.waiting;
    this.waiting = [];
    for (const op of waiting) this.applyBrush(op);
  }

  /**
   * One of the page's brushes: gas added or taken away, its velocity set or its temperature
   * scaled in a ball of D dimensions about the point of the cut, or an obstacle drawn through x,
   * y and z along the line of sight and through every axis past z (src/hyper/tools.ts). Applied
   * at once, in its own submission (the first obstacle once the passes that read the mask are
   * built); the cut is drawn again.
   */
  encodeBrush(_enc: GPUCommandEncoder, op: BrushOp) {
    if (!hyperBrushes(op) || this.destroyed) return;
    if (op.kind === 'obstacle' && op.amount > 0 && !this.painted) {
      this.painted = true;
      this.waiting.push(op);
      this.rebuild();
      return;
    }
    if (this.rebuilding) {
      this.waiting.push(op);
      return;
    }
    this.applyBrush(op);
  }

  private applyBrush(op: BrushOp) {
    const d = this.device;
    d.queue.writeBuffer(this.brushUni, 0, packHyperBrush(op, this.geometry()));
    const enc = d.createCommandEncoder();
    const pass = enc.beginComputePass();
    pass.setPipeline(this.p.brush);
    pass.setBindGroup(0, this.g.brush[this.cur]);
    pass.dispatchWorkgroups(...this.disp);
    this.encodeCut(pass);
    pass.end();
    d.queue.submit([enc.finish()]);
  }

  /** Load the initial conditions: the problem's, painted on the CPU slab by slab. */
  reset() {
    const d = this.device;
    const c = this.cfg;
    const { D, grid } = this;
    const [s0, s1, s2] = [grid.sides[0], grid.sides[1] ?? 1, grid.sides[2] ?? 1];
    const slab = s0 * s1 * s2;
    const slabs = grid.cells / slab;
    const lo = [...domainLo(c).slice(0, Math.min(D, 3)), ...grid.sides.slice(3).map((s) => (-s * this.dx) / 2)];
    const h = c.problem.hyper as HyperSpec;
    const own = h.init?.(c.params);
    const eos = makeEos(c.eos, c.eosParams);
    const fn3 = own ? null : c.problem.init(c.n, eos, Math.min(D, 3) as 1 | 2 | 3, c.params);
    const { energy } = this.store;
    const F = stateFields(D, energy);
    const fields = [...Array(F).keys()].map(() => new Float32Array(slab));
    const half16 = new Uint16Array(slab);
    const x = new Array<number>(D).fill(0);
    const pos = (a: number, i: number) => (i + 0.5) * this.dx + lo[a];
    for (let o = 0; o < slabs; o++) {
      // The slab's coordinates along the axes past z.
      let rest = o;
      for (let a = 3; a < D; a++) {
        x[a] = pos(a, rest % grid.sides[a]);
        rest = Math.floor(rest / grid.sides[a]);
      }
      let q = 0;
      for (let k = 0; k < s2; k++) {
        if (D > 2) x[2] = pos(2, k);
        for (let j = 0; j < s1; j++) {
          if (D > 1) x[1] = pos(1, j);
          for (let i = 0; i < s0; i++, q++) {
            x[0] = pos(0, i);
            let rho: number;
            let v: readonly number[];
            let pr: number | undefined;
            if (own) ({ rho, v, p: pr } = own(x));
            else {
              const w = fn3!(x[0], D > 1 ? x[1] : 0, D > 2 ? x[2] : 0);
              rho = w.rho;
              v = [w.vx, w.vy, w.vz];
              pr = w.p;
            }
            fields[0][q] = rho;
            let v2 = 0;
            for (let a = 0; a < D; a++) {
              const va = v[a] ?? 0;
              fields[1 + a][q] = rho * va;
              v2 += va * va;
            }
            // (The total energy, from the pressure, which a state for a gas with energy must give.)
            if (energy) {
              if (pr === undefined) throw new Error('the initial state gives no pressure, which an ideal gas needs');
              fields[D + 1][q] = eos.eintFromP(rho, pr) + 0.5 * rho * v2;
            }
          }
        }
      }
      for (let f = 0; f < F; f++) {
        const b = Math.floor(f / this.pu.perBuffer);
        const off = ((f % this.pu.perBuffer) * grid.cells + o * slab) * this.bytes;
        d.queue.writeBuffer(this.U[0][b], off, this.stored(fields[f], half16));
      }
    }
    this.cur = 0;
    // The run's driving (its modes' amplitudes drawn anew from the seed), and the device's, which
    // the clock pass reads: no modes there.
    d.queue.writeBuffer(this.hdrive, 0, packHyperDrive(c.driving, grid.sides.map((s) => s * this.dx)));
    writeDrive(d, { ...c.driving, accel: 0 }, Math.min(D, 3) as 1 | 2 | 3, c.problem.box);
    d.queue.writeBuffer(this.clock, 0, clockState(c));
    // (No drawn obstacles, no tracers: the run as it starts.)
    d.queue.writeBuffer(this.mask, 0, new Uint8Array(this.mask.size));
    this.tools.clear();
    this.refreshCut();
  }

  /** Bytes of a stored value. */
  private get bytes(): number {
    return valueBytes(this.store.half);
  }

  /** Values as the state stores them: the floats themselves, or their half-precision bits (into `half`, as long). */
  private stored(v: Float32Array<ArrayBuffer>, half?: Uint16Array<ArrayBuffer>): Float32Array<ArrayBuffer> | Uint16Array<ArrayBuffer> {
    return this.store.half ? toHalfBits(v, half ?? new Uint16Array(v.length)) as Uint16Array<ArrayBuffer> : v;
  }

  /** Load a state given cell by cell (tests): the density, momenta and (an ideal gas) total energy, each `cells` long, x fastest. */
  loadState(fields: Float32Array<ArrayBuffer>[]) {
    for (let f = 0; f < fields.length; f++) {
      const b = Math.floor(f / this.pu.perBuffer);
      this.device.queue.writeBuffer(this.U[this.cur][b], (f % this.pu.perBuffer) * this.grid.cells * this.bytes, this.stored(fields[f]));
    }
    this.refreshCut();
  }

  /** The state cell by cell (tests): the density, momenta and (an ideal gas) total energy, each `cells` long, x fastest. */
  async readState(): Promise<Float32Array[]> {
    const d = this.device;
    const bytes = this.grid.cells * this.bytes;
    const F = stateFields(this.D, this.store.energy);
    const buf = d.createBuffer({ size: F * bytes, usage: GPUBufferUsage.COPY_DST | GPUBufferUsage.MAP_READ });
    const enc = d.createCommandEncoder();
    for (let f = 0; f < F; f++) enc.copyBufferToBuffer(this.U[this.cur][Math.floor(f / this.pu.perBuffer)], (f % this.pu.perBuffer) * bytes, buf, f * bytes, bytes);
    d.queue.submit([enc.finish()]);
    await buf.mapAsync(GPUMapMode.READ);
    const raw = buf.getMappedRange().slice(0);
    const all = this.store.half ? fromHalfBits(new Uint16Array(raw)) : new Float32Array(raw);
    buf.unmap();
    buf.destroy();
    return [...Array(F).keys()].map((f) => all.subarray(f * this.grid.cells, (f + 1) * this.grid.cells));
  }

  /** Move the cut: its place along each axis past z, as a fraction of the box. */
  setCut(fractions: readonly number[]) {
    this.cutAt = this.grid.sides.slice(3).map((s, j) => Math.min(s - 1, Math.max(0, Math.floor((fractions[j] ?? 0.5) * s))));
    this.refreshCut();
  }

  /** Turn the cut's x axis toward w, by `degrees` (0 to 90; a box of four or more dimensions). */
  setTilt(degrees: number) {
    this.tilt = this.D > 3 ? Math.min(90, Math.max(0, degrees)) : 0;
    this.refreshCut();
  }

  private refreshCut() {
    const enc = this.device.createCommandEncoder();
    const pass = enc.beginComputePass();
    this.encodeCut(pass);
    pass.end();
    this.device.queue.submit([enc.finish()]);
  }

  /** The hypervolume's hue texel at a cell of the drawn box (BIND.hue; validation). */
  async readHue(at: [number, number, number]): Promise<number[]> {
    const d = this.device;
    const buf = d.createBuffer({ size: 8, usage: GPUBufferUsage.COPY_DST | GPUBufferUsage.MAP_READ });
    const enc = d.createCommandEncoder();
    enc.copyTextureToBuffer({ texture: this.hue, origin: at }, { buffer: buf }, [1, 1, 1]);
    d.queue.submit([enc.finish()]);
    await buf.mapAsync(GPUMapMode.READ);
    const out = [...fromHalfBits(new Uint16Array(buf.getMappedRange().slice(0)))];
    buf.unmap();
    buf.destroy();
    return out;
  }

  /** Show every axis past z at once, or the cut (D > 3): see `hypervolume`. */
  setHypervolume(h: Partial<SimN['hypervolume']>) {
    this.hypervolume = { ...this.hypervolume, ...h };
    this.refreshCut();
  }

  /** The hypervolume's rotation: the xw, then yw, then zw turn (columns: the drawn axes and the fourth direction in the grid). */
  static rotation(deg: readonly number[]): number[] {
    let m = [1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1];
    // (m * the turn of axis a toward w, column-major.)
    deg.forEach((g, a) => {
      if (!g) return;
      const t = (g * Math.PI) / 180;
      const [c, s] = g === 90 ? [0, 1] : [Math.cos(t), Math.sin(t)];
      const r = [1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1];
      r[a * 4 + a] = c;
      r[a * 4 + 3] = s;
      r[12 + a] = -s;
      r[15] = c;
      const out = new Array(16).fill(0);
      for (let i = 0; i < 4; i++) for (let j = 0; j < 4; j++) for (let k = 0; k < 4; k++) out[j * 4 + i] += m[k * 4 + i] * r[j * 4 + k];
      m = out;
    });
    return m;
  }

  private encodeCut(pass: GPUComputePassEncoder) {
    if (this.hypervolume.on && this.p?.project) {
      const b = new ArrayBuffer(PROJECT_BYTES);
      new Float32Array(b, 0, 16).set(SimN.rotation(this.hypervolume.rotation));
      new Uint32Array(b, 64, 1)[0] = Math.max(0, PEAK_KEYS.indexOf(this.hypervolume.peak));
      this.device.queue.writeBuffer(this.projUni, 0, b);
      pass.setPipeline(this.p.project);
      pass.setBindGroup(0, this.g.project[this.cur]);
      const [a, bb, c] = this.displayDims;
      pass.dispatchWorkgroups(Math.ceil(a / 8), Math.ceil(bb / 8), Math.ceil(c / 4));
      return;
    }
    const u = new Uint32Array(8);
    u.set(this.cutAt.slice(0, 4));
    const t = (this.tilt * Math.PI) / 180;
    // (Exact at 0 and 90 degrees, so that the cut is the cells.)
    new Float32Array(u.buffer, 16, 2).set(this.tilt === 0 ? [1, 0] : this.tilt === 90 ? [0, 1] : [Math.cos(t), Math.sin(t)]);
    this.device.queue.writeBuffer(this.cutUni, 0, u);
    pass.setPipeline(this.p.cut);
    pass.setBindGroup(0, this.g.cut[this.cur]);
    const [a, b, c] = this.displayDims;
    pass.dispatchWorkgroups(Math.ceil(a / 8), Math.ceil(b / 8), Math.ceil(c / 4));
  }

  private encodeRate(pass: GPUComputePassEncoder) {
    pass.setPipeline(this.p.rates);
    pass.setBindGroup(0, this.g.rates[this.cur]);
    pass.dispatchWorkgroups(...this.disp);
    pass.setPipeline(this.p.reduce);
    pass.setBindGroup(0, this.g.reduce);
    pass.dispatchWorkgroups(1);
  }

  encodeSteps(enc: GPUCommandEncoder, count: number): number {
    const pass = beginPass(enc);
    for (let i = 0; i < count; i++) {
      const q = this.cur;
      this.encodeRate(pass);
      pass.setPipeline(this.p.clock);
      pass.setBindGroup(0, this.g.clock);
      pass.dispatchWorkgroups(1);
      // (The driving's amplitudes, over the step the clock has just set.)
      if (this.driven) {
        pass.setPipeline(this.p.drive);
        pass.setBindGroup(0, this.g.drive);
        pass.dispatchWorkgroups(1);
      }
      pass.setPipeline(this.p.predict);
      pass.setBindGroup(0, this.g.predict[q]);
      pass.dispatchWorkgroups(...this.disp);
      pass.setPipeline(this.p.update);
      pass.setBindGroup(0, this.g.update[q]);
      pass.dispatchWorkgroups(...this.disp);
      // (The tracers, with the gas as the step leaves it.)
      if (this.tools.count) {
        pass.setPipeline(this.p.tracers);
        pass.setBindGroup(0, this.g.tracers[1 - q]);
        pass.dispatchWorkgroups(1);
      }
      this.cur = 1 - q;
    }
    if (count > 0) this.encodeCut(pass);
    pass.end();
    return count;
  }

  submitted() {}
  stepsResume(): Promise<void> | null {
    return this.rebuilding;
  }

  async readDiagnostics(): Promise<Diagnostics | null> {
    if (this.stagingBusy || this.destroyed) return null;
    this.stagingBusy = true;
    const d = this.device;
    const enc = d.createCommandEncoder();
    const pass = beginPass(enc);
    pass.setPipeline(this.p.diag);
    pass.setBindGroup(0, this.g.diag[this.cur]);
    pass.dispatchWorkgroups(...this.diagGroups);
    pass.end();
    enc.copyBufferToBuffer(this.clock, 0, this.staging, 0, CLOCK_BYTES);
    enc.copyBufferToBuffer(this.dg, 0, this.staging, CLOCK_BYTES, this.dg.size);
    d.queue.submit([enc.finish()]);
    try {
      await this.staging.mapAsync(GPUMapMode.READ);
      const a = new Float32Array(this.staging.getMappedRange().slice(0));
      this.staging.unmap();
      const diag = this.diagnosticsFrom(a);
      if (diag.steps === 0 && diag.dt === 0 && !this.destroyed) diag.dt = await this.previewDt();
      return diag;
    } finally {
      this.stagingBusy = false;
    }
  }

  private diagnosticsFrom(a: Float32Array): Diagnostics {
    const { D } = this;
    const ns = diagSums(D);
    const nr = ns + DIAG_MAXES;
    const recs = this.diagGroups[0] * this.diagGroups[1];
    const s = new Float64Array(ns);
    const m = new Array<number>(DIAG_MAXES).fill(-Infinity);
    for (let w = 0; w < recs; w++) {
      const r = a.subarray(CLOCK_BYTES / 4 + w * nr);
      for (let i = 0; i < ns; i++) s[i] += r[i];
      for (let i = 0; i < DIAG_MAXES; i++) m[i] = Math.max(m[i], r[ns + i]);
    }
    const vol = this.dx ** D;
    const mom = [...s.subarray(5, 5 + D)].map((v) => v * vol);
    const eKin = s[1] * vol;
    const eInt = s[2] * vol;
    const eGrav = s[4] * vol;
    return {
      t: a[1] + a[0],
      dt: a[0],
      steps: a[3] + (a[0] > 0 ? 1 : 0),
      held: a[10] !== 0,
      mass: s[0] * vol,
      momentum: [mom[0] ?? 0, mom[1] ?? 0, mom[2] ?? 0],
      ...(D > 3 ? { momentumExtra: mom.slice(3) } : {}),
      machRms: Math.sqrt(s[3] / this.grid.cells),
      eKin,
      eInt,
      eGrav,
      eTot: eKin + eInt + eGrav,
      maxMach: m[0],
      floored: 0,
      jeansUnresolved: 0,
      nuclearHeating: 0,
      com: [0, 0, 0],
      perturber: null,
      masses: [],
      // Density, temperature, passive scalar, pressure, speed (FIELDS' first five).
      ranges: [
        [-m[1], m[2]],
        [-m[5], m[6]],
        [0, 0],
        [-m[3], m[4]],
        [0, m[7]],
      ],
    };
  }

  /** The step the run would take now, before it has taken any (as the uniform grid's previewDt). */
  private async previewDt(): Promise<number> {
    const d = this.device;
    const enc = d.createCommandEncoder();
    enc.copyBufferToBuffer(this.clock, 0, this.clockPreview, 0, CLOCK_BYTES);
    const pass = beginPass(enc);
    this.encodeRate(pass);
    pass.setPipeline(this.p.clockPreview);
    pass.setBindGroup(0, this.g.clockPreview);
    pass.dispatchWorkgroups(1);
    pass.end();
    const buf = d.createBuffer({ size: 4, usage: GPUBufferUsage.COPY_DST | GPUBufferUsage.MAP_READ });
    enc.copyBufferToBuffer(this.clockPreview, 0, buf, 0, 4);
    d.queue.submit([enc.finish()]);
    await buf.mapAsync(GPUMapMode.READ);
    const dt = new Float32Array(buf.getMappedRange())[0];
    buf.unmap();
    buf.destroy();
    return dt;
  }

  async diagnostics(): Promise<Diagnostics> {
    for (;;) {
      const r = await this.readDiagnostics();
      if (r) return r;
      await new Promise((res) => setTimeout(res, 1));
    }
  }

  /** Step until the clock reaches cfg.tEnd (as the uniform grid's runToEnd). */
  async runToEnd(batch = 16, maxSteps = 1e6): Promise<number> {
    if (!Number.isFinite(this.cfg.tEnd)) throw new Error('runToEnd needs a finite tEnd');
    const d = this.device;
    const buf = d.createBuffer({ size: CLOCK_BYTES, usage: GPUBufferUsage.COPY_DST | GPUBufferUsage.MAP_READ });
    let size = batch;
    try {
      for (;;) {
        const enc = d.createCommandEncoder();
        this.encodeSteps(enc, size);
        enc.copyBufferToBuffer(this.clock, 0, buf, 0, CLOCK_BYTES);
        d.queue.submit([enc.finish()]);
        const t0 = performance.now();
        await buf.mapAsync(GPUMapMode.READ);
        const ms = performance.now() - t0;
        const c = new Float32Array(buf.getMappedRange().slice(0));
        buf.unmap();
        const [dt, t] = c;
        const steps = c[3];
        if (!(dt === dt) || !(t === t)) throw new Error(`clock is NaN after ${steps} steps`);
        if (dt === 0 && t > 0) return steps;
        if (steps > maxSteps) throw new Error(`no convergence to tEnd after ${steps} steps (t = ${t})`);
        if (ms < 150) size = Math.min(size * 2, 512);
        else if (ms > 400) size = Math.max(1, size >> 1);
        if (dt > 0) size = Math.max(1, Math.min(size, Math.ceil(((this.cfg.tEnd - t - dt) / dt) * 1.1) + 1));
      }
    } finally {
      buf.destroy();
    }
  }

  async probe(f: [number, number, number]): Promise<CellProbe | null> {
    const dims = this.displayDims;
    const index = dims.map((n, a) => Math.min(n - 1, Math.max(0, Math.floor(f[a] * n)))) as [number, number, number];
    const [u1, u2, u3] = await readTexels(this.device, [this.C1, this.C2, this.C3], index);
    const lo = domainLo(this.cfg);
    const pos = index.map((i, a) => (a < this.D ? (i + 0.5) * this.dx + lo[a] : 0)) as [number, number, number];
    const extra = this.cutAt.length;
    if (this.hypervolume.on && this.p?.project) {
      // The hypervolume: the peak's place along w is what the texel holds (u2.z); v and u are not
      // kept, so the position stops at w (and, turned, it is the drawn box's, not the cell's).
      const sides = this.grid.sides;
      const k = Math.min(sides[3] - 1, Math.floor(u2[2] * sides[3]));
      return { pos, index: [...index, k], dx: this.dx, u1: [...u1], u2: [...u2], past: { pos: [(k + 0.5 - sides[3] / 2) * this.dx], mom: [...u3].slice(0, extra) } };
    }
    // (Tilted: the point the cut's cell samples, x and w turned about the middle cell, w wrapped
    // into the box.)
    const t = (this.tilt * Math.PI) / 180;
    const sides = this.grid.sides;
    const mid = Math.floor(sides[0] / 2);
    const s = index[0] - mid;
    if (this.tilt) pos[0] = (mid + 0.5 + s * Math.cos(t)) * this.dx + lo[0];
    const wrap = (x: number, n: number) => ((((x + n / 2) % n) + n) % n) - n / 2;
    const at = this.cutAt.map((c, j) => (j === 0 && this.tilt ? wrap(c + 0.5 - sides[3] / 2 + s * Math.sin(t), sides[3]) : c + 0.5 - sides[3 + j] / 2) * this.dx);
    const past = extra ? { pos: at, mom: [...u3].slice(0, extra) } : undefined;
    // (Tilted, the cell nearest the point: the sample is a blend of its neighbors.)
    const cells = [...index.slice(0, Math.min(this.D, 3)), ...this.cutAt];
    if (this.tilt) {
      const n = (x: number, m: number) => ((Math.round(x) % m) + m) % m;
      cells[0] = n(mid + s * Math.cos(t), sides[0]);
      cells[3] = n(this.cutAt[0] + s * Math.sin(t), sides[3]);
    }
    return { pos, index: cells, dx: this.dx, u1: [...u1], u2: [...u2], ...(past ? { past } : {}) };
  }

  fieldResources(): Record<number, GPUBuffer | GPUTextureView> {
    const none = this.none.createView();
    return { 2: this.C1.createView(), 3: this.C2.createView(), 7: none, 10: none, 13: none, 14: this.mag, 15: none, 16: none, 17: this.C3.createView(), 20: this.bh };
  }

  status(): string {
    if (this.D <= 3) return 'on the D-dimensional solver';
    const names = ['w', 'v', 'u'];
    if (this.hypervolume.on) {
      const r = this.hypervolume.rotation;
      const turned = r.some((x) => x) ? `, turned ${r.map((x, a) => (x ? `${x}° in ${'xyz'[a]}w` : '')).filter(Boolean).join(', ')}` : '';
      return `hypervolume: the peak ${this.hypervolume.peak === 'density' ? 'density' : 'of the field'} over every ${names.slice(0, this.D - 3).join(', ')}${turned}; color: where along w`;
    }
    const tilt = this.tilt ? `, x turned ${this.tilt.toFixed(this.tilt % 1 ? 1 : 0)}° toward w` : '';
    return `cut at ${this.cutAt.map((c, j) => `${names[j]} = ${((c + 0.5) / this.grid.sides[3 + j]).toFixed(3)}`).join(', ')}${tilt}`;
  }

  destroy() {
    this.destroyed = true;
    for (const b of [...this.U.flat(), ...this.R, this.params, this.clock, this.clockPreview, this.bh, this.red, this.rates, this.dg, this.cutUni, this.hdrive, this.mag, this.mask, this.brushUni, this.projUni]) b.destroy();
    this.hue.destroy();
    this.tools.destroy();
    for (const t of [this.C1, this.C2, this.C3, this.none]) t.destroy();
  }

  // What a box of more dimensions has no use for: point masses, stars, sources, debris.
  refreshPotential() {}
  async placeStar() {}
  async settleStar(): Promise<string> {
    return 'A star cannot be placed in a box of more than three dimensions';
  }
  massChanged() {}
  addMass(): boolean {
    return false;
  }
  async readMasses() {
    return null;
  }
  removeAddedMasses() {}
  setTracerFixed() {}
  removeMasses() {}
  async readGasLumps() {
    return null;
  }
  retuneMasses() {}
  setSources() {}
  async debris() {
    return null;
  }
  async debrisLedger() {
    return null;
  }
}
