// A thin layer of fluid on a turning planet (Problem.globe; plans/planet-weather.md), behind the same
// Simulation interface as the other grids: the shallow-water equations on a Goldberg grid of
// hexagons (src/sphere/grid.ts), by finite volumes whose cells and sides are listed in storage
// buffers and found by tables. src/reference/shallow.ts is the same scheme on the CPU.
//
// The page sees a 2D grid: a map of longitude (x, from -180 degrees) and latitude (y, from the
// south pole), written after every batch of steps into two textures laid out as the uniform grid's state,
// with the depth as the density and the winds east and north as the velocity. The globe view
// (render/globe.wgsl) wraps the same map around a sphere.
import type { Gpu } from '../gpu/device';
import { bindGroupUsed, computePipeline } from '../gpu/device';
import { assemble } from '../gpu/shaders';
import { beginPass } from '../gpu/timing';
import type { GlobeSpec } from '../problems/types';
import { globeMeans } from '../reference/shallow';
import { CLOCK_BYTES, clockState, MASS_FLOATS, packParams, PARAM_BYTES, readTexels, type BrushOp, type CellProbe, type Diagnostics, type SimConfig, type Simulation } from '../sim';
import { writeDrive } from '../hydro/drive';
import { globeWeights, type GlobeWeights } from './fit';
import { holdStorm, longestStep, NO_FORCING, packForcing, type GlobeForcing } from './forcing';
import { buildGlobe, diamondCorners, type GlobeGrid } from './grid';
import { globeMap } from './shape';

type Pipe = GPUComputePipeline;
/** Cells a workgroup of the solver's passes takes, and an invocation of the diagnostics. */
const WG = 256;
const DIAG_REC = 20;
const NONE = 0xffffffff;

/** The last grid built, with its weights: a run started again on it does not wait for them. */
let kept: { grid: GlobeGrid; w: GlobeWeights } | null = null;
export function globeTables(n: number): { grid: GlobeGrid; w: GlobeWeights } {
  if (kept?.grid.n !== n) {
    const grid = buildGlobe(n);
    kept = { grid, w: globeWeights(grid, 'quadratic') };
  }
  return kept;
}

/** The uniform of globe_find() (src/sphere/find.wgsl): n, and the corners of the icosahedron's 20 triangles. */
export const FIND_BYTES = 16 * 61;
export function packFind(n: number): ArrayBuffer {
  const b = new ArrayBuffer(FIND_BYTES);
  new Uint32Array(b, 0, 1)[0] = n;
  const f = new Float32Array(b);
  for (let d = 0; d < 10; d++) {
    const c = diamondCorners(d);
    [c[0], c[1], c[2], c[3], c[2], c[1]].forEach((p, i) => f.set(p, 4 + 4 * (6 * d + i)));
  }
  return b;
}

const groups = (count: number): [number, number] => {
  const g = Math.ceil(count / WG);
  const x = Math.min(g, 65535);
  return [x, Math.ceil(g / x)];
};

export class SphereRun implements Simulation {
  readonly device: GPUDevice;
  cfg: SimConfig;
  /** The map's width (cfg.n is the grid's own: cells along a diamond's side). */
  readonly n: number;
  readonly nz = 1;
  cur = 0;
  speciesCur = 0;
  readonly speciesStride = 0;
  readonly massCount = 0;
  readonly preparing = false;
  readonly fieldShader = 'render/field.wgsl';
  readonly displayDims: [number, number, number];
  readonly grid: GlobeGrid;
  readonly spec: GlobeSpec;
  /** The page's cell size, which the clock takes: the nearest two cells' distance. */
  readonly dx: number;
  onParams?: () => void;

  private params: GPUBuffer;
  private globe: GPUBuffer;
  /** What the globe view finds the cell under a pixel by (render/globe.wgsl). */
  readonly globeFind: GPUBuffer;
  private clock: GPUBuffer;
  private clockPreview: GPUBuffer;
  private bh: GPUBuffer;
  private red: GPUBuffer;
  private mag: GPUBuffer;
  private staging: GPUBuffer;
  private U: GPUBuffer[];
  /** The dye the layer carries, its fluxes and values at the sides: made with the first dye there is. */
  private dye: { D: GPUBuffer[]; side: GPUBuffer; flux: GPUBuffer } | null = null;
  private noDye: GPUBuffer;
  private brush: GPUBuffer;
  private b: Record<'side' | 'slope' | 'flux' | 'rates' | 'geom' | 'nbr' | 'grad' | 'face' | 'slots' | 'normal' | 'mid' | 'cellSide' | 'index' | 'diag', GPUBuffer>;
  private M: GPUTexture[];
  private none: GPUTexture;
  private cellGroups: [number, number];
  private sideGroups: [number, number];
  private diagGroups: number;
  private stagingBusy = false;
  private destroyed = false;
  private indexed = false;
  private p!: Record<'rates' | 'reduce' | 'clock' | 'clockPreview' | 'predict' | 'flux' | 'update' | 'diag' | 'index' | 'map' | 'dyeSide' | 'dyeFlux' | 'dyeUpdate' | 'brush', Pipe>;
  private g!: { rates: GPUBindGroup[]; reduce: GPUBindGroup; clock: GPUBindGroup; clockPreview: GPUBindGroup; predict: GPUBindGroup[]; flux: GPUBindGroup; update: GPUBindGroup[]; diag: GPUBindGroup[]; index: GPUBindGroup; map: GPUBindGroup[]; dyeSide: GPUBindGroup[]; dyeFlux: GPUBindGroup | null; dyeUpdate: GPUBindGroup[]; brush: GPUBindGroup[] };

  private constructor(gpu: Gpu, cfg: SimConfig) {
    const d = gpu.device;
    this.device = d;
    this.cfg = cfg;
    this.spec = cfg.problem.globe as GlobeSpec;
    const { grid, w } = globeTables(cfg.n);
    this.grid = grid;
    this.dx = grid.minSpacing * this.spec.radius;
    this.displayDims = globeMap(cfg.n);
    this.n = this.displayDims[0];
    const { cells, edges } = grid;
    this.cellGroups = groups(cells);
    this.sideGroups = groups(edges);
    this.diagGroups = Math.ceil(cells / WG);
    const S = GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST | GPUBufferUsage.COPY_SRC;
    const buf = (label: string, size: number, usage = S) => d.createBuffer({ label: `globe ${label}`, size, usage });
    const table = (label: string, data: Float32Array<ArrayBuffer> | Uint32Array<ArrayBuffer>) => {
      const b = buf(label, data.byteLength);
      d.queue.writeBuffer(b, 0, data);
      return b;
    };
    const uni = GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST;
    this.params = buf('params', PARAM_BYTES, uni);
    this.globe = buf('uniform', 96, uni);
    this.brush = buf('brush', 32, uni);
    this.noDye = buf('(no dye)', 16);
    this.globeFind = buf('lookup', FIND_BYTES, uni);
    d.queue.writeBuffer(this.globeFind, 0, packFind(cfg.n));
    this.clock = buf('clock', CLOCK_BYTES);
    this.clockPreview = buf('clock preview', CLOCK_BYTES);
    this.bh = buf('(no point masses)', MASS_FLOATS * 4);
    this.red = buf('rate', 16);
    this.mag = buf('(no field)', 16);
    this.U = [buf('state 0', 16 * cells), buf('state 1', 16 * cells)];

    const four = (v: Float64Array, last: (i: number) => number) => {
      const n = v.length / 3;
      const o = new Float32Array(4 * n);
      for (let i = 0; i < n; i++) {
        o[4 * i] = v[3 * i];
        o[4 * i + 1] = v[3 * i + 1];
        o[4 * i + 2] = v[3 * i + 2];
        o[4 * i + 3] = last(i);
      }
      return o;
    };
    const slots = new Uint32Array(2 * edges);
    const cellSide = new Uint32Array(6 * cells);
    for (let c = 0; c < cells; c++)
      for (let k = 0; k < 6; k++) {
        const e = grid.cellEdge[6 * c + k];
        if (e < 0) {
          cellSide[6 * c + k] = NONE;
          continue;
        }
        const second = grid.edgeCell[2 * e] === c ? 0 : 1;
        cellSide[6 * c + k] = 2 * e + second;
        slots[2 * e + second] = 6 * c + k;
      }
    this.b = {
      side: buf('side values', 96 * cells),
      slope: buf('slopes', 48 * cells),
      flux: buf('fluxes', 16 * edges),
      rates: buf('rates', 4 * this.cellGroups[0] * this.cellGroups[1]),
      geom: table('centers', four(grid.center, (i) => 1 / grid.area[i])),
      nbr: table('neighbors', Uint32Array.from(grid.nbr)),
      grad: table('slope weights', Float32Array.from(w.grad)),
      face: table('side weights', Float32Array.from(w.face)),
      slots: table('sides of cells', slots),
      normal: table('normals', four(grid.normal, (i) => grid.length[i])),
      mid: table('midpoints', four(grid.mid, () => 0)),
      cellSide: table('cells of sides', cellSide),
      index: buf('map index', 4 * this.displayDims[0] * this.displayDims[1]),
      diag: buf('diagnostics', 4 * DIAG_REC * this.diagGroups),
    };
    this.staging = buf('staging', CLOCK_BYTES + this.b.diag.size, GPUBufferUsage.COPY_DST | GPUBufferUsage.MAP_READ);
    const tex = (label: string, size: [number, number, number]) =>
      d.createTexture({ label: `globe ${label}`, size, dimension: '3d', format: 'rgba32float', usage: GPUTextureUsage.STORAGE_BINDING | GPUTextureUsage.TEXTURE_BINDING | GPUTextureUsage.COPY_SRC });
    this.M = [0, 1, 2].map((i) => tex(`map ${i}`, this.displayDims));
    this.none = tex('placeholder', [1, 1, 1]);
    this.writeParams();
  }

  static async create(gpu: Gpu, cfg: SimConfig): Promise<SphereRun> {
    const sim = new SphereRun(gpu, cfg);
    // (The device's driving buffer is a shared binding of the clock pass: no modes here.)
    writeDrive(sim.device, { ...cfg.driving, accel: 0 }, 2, cfg.problem.box);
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

  writeParams() {
    const { forcing, omega } = this.spec;
    const dtMax = Math.min(this.cfg.dtMax ?? Infinity, longestStep(forcing?.(this.cfg.params) ?? NO_FORCING, omega));
    this.device.queue.writeBuffer(this.params, 0, packParams({ ...this.cfg, dtMax }, { dims: this.displayDims, dx: this.dx, rhoMean: 0, selfGravity: false, masses: 0 }));
    this.onParams?.();
  }

  async buildHydro(): Promise<void> {
    const d = this.device;
    const pass = (name: string, k?: Record<string, number>) => computePipeline(d, assemble(`sphere/${name}.wgsl`), `globe ${name}`, k);
    const [rates, reduce, clock, clockPreview, predict, flux, update, diag, index, map, dyeSide, dyeFlux, dyeUpdate, brush] = await Promise.all([
      pass('rates'), pass('reduce'),
      computePipeline(d, assemble('hydro/clock.wgsl'), 'clock', { ADVANCE_DRIVE: 0 }),
      computePipeline(d, assemble('hydro/clock.wgsl'), 'clock preview', { ADVANCE_DRIVE: 0 }),
      pass('predict'), pass('flux'), pass('update'), pass('diag'), pass('index'), pass('map'),
      pass('dye_side'), pass('dye_flux'), pass('dye_update'), pass('brush'),
    ]);
    if (this.destroyed) return;
    this.p = { rates, reduce, clock, clockPreview, predict, flux, update, diag, index, map, dyeSide, dyeFlux, dyeUpdate, brush };
    this.bindAll();
  }

  private bindAll() {
    const d = this.device;
    const { rates, reduce, clock, clockPreview, predict, flux, update, diag, index, map, dyeSide, dyeFlux, dyeUpdate, brush } = this.p;
    const { U, b, dye } = this;
    const G = { 0: this.globe };
    const M = { 6: this.M[0].createView(), 7: this.M[1].createView(), 8: this.M[2].createView() };
    const both = [0, 1];
    const bind = (p: Pipe, r: Record<number, GPUBuffer | GPUTextureView>) => bindGroupUsed(d, p, { ...G, ...r });
    this.g = {
      rates: both.map((q) => bind(rates, { 1: U[q], 2: b.rates })),
      reduce: bind(reduce, { 2: b.rates, 3: this.red }),
      clock: bindGroupUsed(d, clock, { 0: this.params, 1: this.red, 2: this.clock, 3: this.bh }),
      clockPreview: bindGroupUsed(d, clockPreview, { 0: this.params, 1: this.red, 2: this.clockPreview, 3: this.bh }),
      predict: both.map((q) => bind(predict, { 1: U[q], 2: this.clock, 3: b.geom, 4: b.nbr, 5: b.grad, 6: b.face, 7: b.side, 8: b.slope })),
      flux: bind(flux, { 1: b.side, 2: b.slots, 3: b.normal, 4: b.mid, 5: b.flux, 6: b.slope }),
      update: both.map((q) => bind(update, { 1: U[q], 2: this.clock, 3: b.geom, 4: b.cellSide, 5: b.normal, 6: b.flux, 7: U[1 - q] })),
      diag: both.map((q) => bind(diag, { 1: U[q], 3: b.geom, 4: b.nbr, 5: b.grad, 6: b.diag })),
      index: bind(index, { 1: this.globeFind, 2: b.index }),
      map: both.map((q) => bind(map, { 1: U[q], 2: b.index, 3: b.geom, 4: b.nbr, 5: b.grad, ...M, 9: dye ? dye.D[q] : this.noDye })),
      dyeSide: dye ? both.map((q) => bind(dyeSide, { 1: U[q], 2: this.clock, 3: b.nbr, 4: b.grad, 5: b.face, 6: dye.D[q], 7: dye.side })) : [],
      dyeFlux: dye ? bind(dyeFlux, { 1: b.slots, 2: b.normal, 3: b.flux, 4: dye.side, 5: dye.flux }) : null,
      dyeUpdate: dye ? both.map((q) => bind(dyeUpdate, { 1: U[q], 2: this.clock, 3: b.geom, 4: b.cellSide, 5: dye.flux, 6: dye.D[q], 7: dye.D[1 - q] })) : [],
      brush: both.map((q) => bind(brush, { 1: this.brush, 2: b.geom, 3: U[q], 4: dye ? dye.D[q] : this.noDye })),
    };
  }

  /** The initial state: the setup's, as means over the cells. */
  reset() {
    const m = globeMeans(this.grid, this.spec.init(this.cfg.params));
    let s = 0;
    for (let c = 0; c < this.grid.cells; c++) s += m[4 * c] * this.grid.area[c];
    const dye = this.spec.dye?.(this.cfg.params);
    if (dye) this.makeDye();
    if (this.dye) {
      const { center } = this.grid;
      this.device.queue.writeBuffer(this.dye.D[0], 0, Float32Array.from({ length: this.grid.cells }, (_, c) => (dye ? dye(center[3 * c], center[3 * c + 1], center[3 * c + 2]) : 0)));
    }
    this.load(Float32Array.from(m), s / (4 * Math.PI));
  }

  /** The buffers of the dye, where there are none yet: empty of it. */
  private makeDye() {
    if (this.dye) return;
    const S = GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST | GPUBufferUsage.COPY_SRC;
    const buf = (label: string, size: number) => this.device.createBuffer({ label: `globe ${label}`, size, usage: S });
    const { cells, edges } = this.grid;
    this.dye = { D: [buf('dye 0', 4 * cells), buf('dye 1', 4 * cells)], side: buf('dye at sides', 24 * cells), flux: buf('dye fluxes', 8 * edges) };
    this.bindAll();
  }

  /** What drives the layer. */
  get forcing(): GlobeForcing {
    return this.spec.forcing?.(this.cfg.params) ?? NO_FORCING;
  }

  private load(u: Float32Array<ArrayBuffer>, h0: number) {
    const d = this.device;
    const b = new ArrayBuffer(96);
    new Uint32Array(b, 0, 4).set([this.grid.cells, this.grid.edges, WG * this.cellGroups[0], WG * this.sideGroups[0]]);
    new Float32Array(b, 16, 4).set([this.spec.radius, this.spec.omega, this.spec.g, h0]);
    new Uint32Array(b, 32, 2).set(this.displayDims.slice(0, 2));
    new Float32Array(b, 48, 12).set(packForcing(this.forcing));
    d.queue.writeBuffer(this.globe, 0, b);
    this.cur = 0;
    d.queue.writeBuffer(this.U[0], 0, u);
    d.queue.writeBuffer(this.clock, 0, clockState(this.cfg));
    const enc = d.createCommandEncoder();
    const pass = enc.beginComputePass();
    if (!this.indexed) {
      pass.setPipeline(this.p.index);
      pass.setBindGroup(0, this.g.index);
      pass.dispatchWorkgroups(this.displayDims[0] / 8, this.displayDims[1] / 8);
      this.indexed = true;
    }
    this.encodeMap(pass);
    pass.end();
    d.queue.submit([enc.finish()]);
  }

  /** The state cell by cell: depth and momentum, four numbers a cell in the grid's order. */
  readState(): Promise<Float32Array> {
    return this.readBuffer(this.U[this.cur]);
  }
  /** The dye's share of each cell's fluid, or null where the layer carries none. */
  async readDye(): Promise<Float32Array | null> {
    return this.dye ? this.readBuffer(this.dye.D[this.cur]) : null;
  }
  private async readBuffer(from: GPUBuffer): Promise<Float32Array> {
    const d = this.device;
    const size = from.size;
    const buf = d.createBuffer({ size, usage: GPUBufferUsage.COPY_DST | GPUBufferUsage.MAP_READ });
    const enc = d.createCommandEncoder();
    enc.copyBufferToBuffer(from, 0, buf, 0, size);
    d.queue.submit([enc.finish()]);
    await buf.mapAsync(GPUMapMode.READ);
    const out = new Float32Array(buf.getMappedRange().slice(0));
    buf.destroy();
    return out;
  }

  private encodeMap(pass: GPUComputePassEncoder) {
    pass.setPipeline(this.p.map);
    pass.setBindGroup(0, this.g.map[this.cur]);
    pass.dispatchWorkgroups(this.displayDims[0] / 8, this.displayDims[1] / 8);
  }

  private encodeRate(pass: GPUComputePassEncoder) {
    pass.setPipeline(this.p.rates);
    pass.setBindGroup(0, this.g.rates[this.cur]);
    pass.dispatchWorkgroups(...this.cellGroups);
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
      pass.setPipeline(this.p.predict);
      pass.setBindGroup(0, this.g.predict[q]);
      pass.dispatchWorkgroups(...this.cellGroups);
      pass.setPipeline(this.p.flux);
      pass.setBindGroup(0, this.g.flux);
      pass.dispatchWorkgroups(...this.sideGroups);
      pass.setPipeline(this.p.update);
      pass.setBindGroup(0, this.g.update[q]);
      pass.dispatchWorkgroups(...this.cellGroups);
      if (this.dye) {
        pass.setPipeline(this.p.dyeSide);
        pass.setBindGroup(0, this.g.dyeSide[q]);
        pass.dispatchWorkgroups(...this.cellGroups);
        pass.setPipeline(this.p.dyeFlux);
        pass.setBindGroup(0, this.g.dyeFlux!);
        pass.dispatchWorkgroups(...this.sideGroups);
        pass.setPipeline(this.p.dyeUpdate);
        pass.setBindGroup(0, this.g.dyeUpdate[q]);
        pass.dispatchWorkgroups(...this.cellGroups);
      }
      this.cur = 1 - q;
    }
    if (count > 0) this.encodeMap(pass);
    pass.end();
    return count;
  }

  submitted() {}
  stepsResume(): Promise<void> | null {
    return null;
  }

  async readDiagnostics(): Promise<Diagnostics | null> {
    if (this.stagingBusy || this.destroyed) return null;
    this.stagingBusy = true;
    const d = this.device;
    const enc = d.createCommandEncoder();
    const pass = beginPass(enc);
    pass.setPipeline(this.p.diag);
    pass.setBindGroup(0, this.g.diag[this.cur]);
    pass.dispatchWorkgroups(Math.ceil(this.diagGroups / 16));
    pass.end();
    enc.copyBufferToBuffer(this.clock, 0, this.staging, 0, CLOCK_BYTES);
    enc.copyBufferToBuffer(this.b.diag, 0, this.staging, CLOCK_BYTES, this.b.diag.size);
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
    const s = new Float64Array(6);
    const m = new Array<number>(DIAG_REC - 6).fill(-Infinity);
    for (let w = 0; w < this.diagGroups; w++) {
      const r = CLOCK_BYTES / 4 + w * DIAG_REC;
      for (let i = 0; i < 6; i++) s[i] += a[r + i];
      for (let i = 0; i < m.length; i++) m[i] = Math.max(m[i], a[r + 6 + i]);
    }
    const area = 4 * Math.PI * this.spec.radius ** 2;
    const g = this.spec.g;
    const [lo, hi] = [-m[0], m[1]];
    const none: [number, number] = [0, 0];
    // In FIELDS' order: depth, temperature (none), dye (the whole of its scale), pressure, wind speed, and the wind east and north.
    const ranges: [number, number][] = [[lo, hi], none, this.dye ? [0, 1] : none, [0.5 * g * lo * lo, 0.5 * g * hi * hi], [0, m[2]]];
    return {
      t: a[1] + a[0],
      dt: a[0],
      steps: a[3] + (a[0] > 0 ? 1 : 0),
      held: a[10] !== 0,
      mass: s[0],
      momentum: [0, 0, 0],
      globe: { angularMomentum: s[3], enstrophy: s[4], maxWind: m[2], vorticity: [-m[8], m[9]], potentialVorticity: [-m[12], m[13]] },
      machRms: Math.sqrt(s[5] / area),
      eKin: s[1],
      eInt: s[2],
      eGrav: 0,
      eTot: s[1] + s[2],
      maxMach: m[3],
      floored: 0,
      jeansUnresolved: 0,
      nuclearHeating: 0,
      com: [0, 0, 0],
      perturber: null,
      masses: [],
      ranges,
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

  /** The texel of the map under a point, in fractions of it: longitude from -180 degrees and latitude from the south pole. */
  async probe(f: [number, number, number]): Promise<CellProbe | null> {
    const [w, h] = this.displayDims;
    const at: [number, number, number] = [Math.min(w - 1, Math.max(0, Math.floor(f[0] * w))), Math.min(h - 1, Math.max(0, Math.floor(f[1] * h))), 0];
    const [u1, u2, u3] = await readTexels(this.device, this.M, at);
    const lon = ((at[0] + 0.5) / w - 0.5) * 360;
    const lat = ((at[1] + 0.5) / h - 0.5) * 180;
    return { pos: [lon, lat, 0], index: [at[0], at[1]], dx: this.dx, u1: [...u1], u2: [...u2], globe: { lon, lat, vorticity: u3[0], potentialVorticity: u3[1], divergence: u3[2] } };
  }

  fieldResources(): Record<number, GPUBuffer | GPUTextureView> {
    const none = this.none.createView();
    return { 2: this.M[0].createView(), 3: this.M[1].createView(), 7: none, 10: none, 13: none, 14: this.mag, 15: none, 16: none, 17: this.M[2].createView(), 20: this.bh };
  }

  status(): string {
    return 'hexagons on a globe';
  }

  destroy() {
    this.destroyed = true;
    for (const b of [...this.U, ...Object.values(this.b), ...(this.dye ? [...this.dye.D, this.dye.side, this.dye.flux] : []), this.noDye, this.brush, this.params, this.globe, this.globeFind, this.clock, this.clockPreview, this.bh, this.red, this.mag, this.staging]) b.destroy();
    for (const t of [...this.M, this.none]) t.destroy();
  }

  /** Depth added or taken away, a storm, or dye (brush.wgsl). The place is a fraction of the map, the radius a share of its width. */
  encodeBrush(enc: GPUCommandEncoder, op: BrushOp) {
    const kind = (['mass', 'storm', 'dye'] as const).findIndex((k) => k === op.kind);
    if (kind < 0) return;
    if (kind === 2) this.makeDye();
    const lon = 2 * Math.PI * (op.pos[0] - 0.5);
    const lat = Math.PI * (op.pos[1] - 0.5);
    const at = [Math.cos(lat) * Math.cos(lon), Math.cos(lat) * Math.sin(lon), Math.sin(lat)] as const;
    const size = Math.max(2 * Math.PI * op.radius, 1e-3);
    const amount = kind === 1 ? holdStorm({ at, size, wind: op.amount }, this.spec).wind : op.amount;
    const b = new ArrayBuffer(32);
    new Float32Array(b).set([...at, size]);
    new Uint32Array(b)[4] = kind;
    new Float32Array(b).set([amount, op.softness], 5);
    new Uint32Array(b)[7] = op.atRest ? 1 : 0;
    this.device.queue.writeBuffer(this.brush, 0, b);
    const pass = beginPass(enc);
    pass.setPipeline(this.p.brush);
    pass.setBindGroup(0, this.g.brush[this.cur]);
    pass.dispatchWorkgroups(...this.cellGroups);
    this.encodeMap(pass);
    pass.end();
  }

  // What a globe has no use for: point masses, stars, sources, debris.
  refreshPotential() {}
  async placeStar() {}
  async settleStar(): Promise<string> {
    return 'A star cannot be placed on a globe';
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
