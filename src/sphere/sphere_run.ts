// A thin layer of fluid on a turning planet (Problem.globe; plans/planet-weather.md), behind the same
// Simulation interface as the other grids: the shallow-water equations on a Goldberg grid of
// hexagons (src/sphere/grid.ts), by finite volumes whose cells and sides are listed in storage
// buffers and found by tables. src/reference/shallow.ts is the same scheme on the CPU.
// The parts it shares with the air in many layers are globe_run.ts's.
import type { Gpu } from '../gpu/device';
import { bindGroupUsed } from '../gpu/device';
import { beginPass } from '../gpu/timing';
import type { GlobeSpec } from '../problems/types';
import { bedMeans, globeMeans } from '../reference/shallow';
import { CLOCK_BYTES, type BrushOp, type CellProbe, type Diagnostics, type SimConfig } from '../sim';
import { holdStorm, longestStep, NO_FORCING, packForcing, type GlobeForcing } from './forcing';
import { globeSlots, GlobeRun, groups, WG, type Pipe } from './globe_run';

const DIAG_REC = 20;
/** Bands of latitude of the mean wind (readZonal). */
const ZONAL_BANDS = 90;
/** The rows of a saved layer (Snapshot.globe), before the dye. */
const LAYER_ROWS = ['depth', 'momentumX', 'momentumY', 'momentumZ'];

export class SphereRun extends GlobeRun {
  readonly spec: GlobeSpec;

  private globe: GPUBuffer;
  private U: GPUBuffer[];
  /** The dye the layer carries, its fluxes and values at the sides: made with the first dye there is. */
  private dye: { D: GPUBuffer[]; side: GPUBuffer; flux: GPUBuffer } | null = null;
  private noDye: GPUBuffer;
  private brush: GPUBuffer;
  private b: Record<'side' | 'slope' | 'flux' | 'rates' | 'geom' | 'nbr' | 'grad' | 'face' | 'slots' | 'normal' | 'mid' | 'cellSide' | 'diag', GPUBuffer>;
  private cellGroups: [number, number];
  private sideGroups: [number, number];
  private diagGroups: number;
  private indexed = false;
  /** Whether the ground under the layer is uneven. */
  private uneven = false;
  private highest = 1e-9;
  private p!: Record<'rates' | 'reduce' | 'clock' | 'clockPreview' | 'predict' | 'flux' | 'update' | 'diag' | 'index' | 'map' | 'dyeSide' | 'dyeFlux' | 'dyeUpdate' | 'brush', Pipe>;
  private g!: { rates: GPUBindGroup[]; reduce: GPUBindGroup; clock: GPUBindGroup; clockPreview: GPUBindGroup; predict: GPUBindGroup[]; flux: GPUBindGroup; update: GPUBindGroup[]; diag: GPUBindGroup[]; index: GPUBindGroup; map: GPUBindGroup[]; dyeSide: GPUBindGroup[]; dyeFlux: GPUBindGroup | null; dyeUpdate: GPUBindGroup[]; brush: GPUBindGroup[] };

  private constructor(gpu: Gpu, cfg: SimConfig) {
    const spec = cfg.problem.globe as GlobeSpec;
    super(gpu, cfg, spec.radius);
    this.spec = spec;
    const { grid, w } = this;
    const { cells, edges } = grid;
    this.cellGroups = groups(cells);
    this.sideGroups = groups(edges);
    this.diagGroups = Math.ceil(cells / WG);
    const buf = (label: string, size: number, usage?: number) => this.buf(label, size, usage);
    const table = (label: string, data: Float32Array<ArrayBuffer> | Uint32Array<ArrayBuffer>) => this.table(label, data);
    const uni = GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST;
    this.globe = buf('uniform', 96, uni);
    this.brush = buf('brush', 32, uni);
    this.noDye = buf('(no dye)', 16);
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
    const { slots, cellSide } = globeSlots(grid);
    // (The ground under each cell after the neighbors: the passes that need it have no binding to spare.)
    const under = this.spec.ground?.(cfg.params);
    const nbr = new Uint32Array((under ? 7 : 6) * cells);
    nbr.set(Uint32Array.from(grid.nbr));
    if (under) {
      const bed = bedMeans(grid, under);
      for (const b of bed) if (b > this.highest) this.highest = b;
      new Float32Array(nbr.buffer).set(bed, 6 * cells);
    }
    this.uneven = !!under;
    this.b = {
      side: buf('side values', 96 * cells),
      slope: buf('slopes', 48 * cells),
      flux: buf('fluxes', 16 * edges),
      rates: buf('rates', 4 * this.cellGroups[0] * this.cellGroups[1]),
      geom: table('centers', four(grid.center, (i) => 1 / grid.area[i])),
      nbr: table('neighbors', nbr),
      grad: table('slope weights', Float32Array.from(w.grad)),
      face: table('side weights', Float32Array.from(w.face)),
      slots: table('sides of cells', slots),
      normal: table('normals', four(grid.normal, (i) => grid.length[i])),
      mid: table('midpoints', four(grid.mid, () => 0)),
      cellSide: table('cells of sides', cellSide),
      diag: buf('diagnostics', 4 * DIAG_REC * this.diagGroups),
    };
  }

  static async create(gpu: Gpu, cfg: SimConfig): Promise<SphereRun> {
    return new SphereRun(gpu, cfg).begin();
  }

  protected heights() {
    return this.uneven ? { buffer: this.b.nbr, first: 6 * this.grid.cells, highest: this.highest, shore: 0.004 * this.highest } : null;
  }
  protected starStill(): boolean {
    return this.forcing.heat === 'locked';
  }
  get omega(): number {
    return this.spec.omega;
  }

  protected longest(): number {
    return longestStep(this.forcing, this.spec.omega);
  }

  async buildHydro(): Promise<void> {
    const pass = (name: string) => this.pass(name);
    const over = (name: string) => this.pass(name, { GROUND: this.uneven ? 1 : 0 });
    const [rates, reduce, [clock, clockPreview], predict, flux, update, diag, index, map, dyeSide, dyeFlux, dyeUpdate, brush] = await Promise.all([
      pass('rates'), pass('reduce'), this.clocks(),
      over('predict'), pass('flux'), over('update'), over('diag'), pass('index'), over('map'),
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
    const [m0, m1, m2] = this.maps();
    const M = { 6: m0, 7: m1, 8: m2 };
    const both = [0, 1];
    const bind = (p: Pipe, r: Record<number, GPUBuffer | GPUTextureView>) => bindGroupUsed(d, p, { ...G, ...r });
    this.g = {
      rates: both.map((q) => bind(rates, { 1: U[q], 2: b.rates })),
      reduce: bind(reduce, { 2: b.rates, 3: this.red }),
      clock: this.clockGroup(clock, this.clock),
      clockPreview: this.clockGroup(clockPreview, this.clockPreview),
      predict: both.map((q) => bind(predict, { 1: U[q], 2: this.clock, 3: b.geom, 4: b.nbr, 5: b.grad, 6: b.face, 7: b.side, 8: b.slope })),
      flux: bind(flux, { 1: b.side, 2: b.slots, 3: b.normal, 4: b.mid, 5: b.flux, 6: b.slope }),
      update: both.map((q) => bind(update, { 1: U[q], 2: this.clock, 3: b.geom, 4: b.cellSide, 5: b.normal, 6: b.flux, 7: U[1 - q], 8: b.nbr })),
      diag: both.map((q) => bind(diag, { 1: U[q], 3: b.geom, 4: b.nbr, 5: b.grad, 6: b.diag })),
      index: bind(index, { 1: this.globeFind, 2: this.index }),
      map: both.map((q) => bind(map, { 1: U[q], 2: this.index, 3: b.geom, 4: b.nbr, 5: b.grad, ...M, 9: dye ? dye.D[q] : this.noDye })),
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
    const saved = this.savedRows();
    if (saved) {
      const names = LAYER_ROWS.map(saved);
      for (let c = 0; c < this.grid.cells; c++) for (let i = 0; i < 4; i++) m[4 * c + i] = names[i][c];
      if (this.cfg.restart!.globe!.info.rows.includes('dye')) {
        this.makeDye();
        this.device.queue.writeBuffer(this.dye!.D[0], 0, saved('dye') as Float32Array<ArrayBuffer>);
      }
      return this.load(Float32Array.from(m), s / (4 * Math.PI));
    }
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
    const buf = (label: string, size: number) => this.buf(label, size);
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
    this.resetClock();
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
  /** The mean over longitude of the wind east (code units), in bands of latitude from the south: NaN where a band holds no cell. */
  async readZonal(): Promise<Float32Array> {
    const u = await this.readState();
    const { center, area, cells } = this.grid;
    const sum = new Float64Array(ZONAL_BANDS);
    const weight = new Float64Array(ZONAL_BANDS);
    for (let c = 0; c < cells; c++) {
      const [x, y, z] = [center[3 * c], center[3 * c + 1], center[3 * c + 2]];
      const r = Math.hypot(x, y);
      const b = Math.min(ZONAL_BANDS - 1, Math.floor((Math.asin(Math.max(-1, Math.min(1, z))) / Math.PI + 0.5) * ZONAL_BANDS));
      if (r > 1e-6) sum[b] += (area[c] * (x * u[4 * c + 2] - y * u[4 * c + 1])) / (r * u[4 * c]);
      weight[b] += area[c];
    }
    return Float32Array.from(sum, (s, b) => (weight[b] > 0 ? s / weight[b] : NaN));
  }
  protected async cellRows() {
    const N = this.grid.cells;
    const [u, dye] = [await this.readState(), await this.readDye()];
    const cells = new Float32Array((dye ? 5 : 4) * N);
    for (let c = 0; c < N; c++) for (let i = 0; i < 4; i++) cells[i * N + c] = u[4 * c + i];
    if (dye) cells.set(dye, 4 * N);
    return { layers: 0, rows: [...LAYER_ROWS, ...(dye ? ['dye'] : [])], cells };
  }
  protected encodeMap(pass: GPUComputePassEncoder) {
    pass.setPipeline(this.p.map);
    pass.setBindGroup(0, this.g.map[this.cur]);
    pass.dispatchWorkgroups(this.displayDims[0] / 8, this.displayDims[1] / 8);
  }

  protected encodeRate(pass: GPUComputePassEncoder) {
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
    if (count > 0 && !this.unseen) this.encodeMap(pass);
    pass.end();
    return count;
  }

  protected encodeDiag(pass: GPUComputePassEncoder) {
    pass.setPipeline(this.p.diag);
    pass.setBindGroup(0, this.g.diag[this.cur]);
    pass.dispatchWorkgroups(Math.ceil(this.diagGroups / 16));
  }
  protected diagBuffer(): GPUBuffer {
    return this.b.diag;
  }
  protected previewClock(pass: GPUComputePassEncoder) {
    pass.setPipeline(this.p.clockPreview);
    pass.setBindGroup(0, this.g.clockPreview);
    pass.dispatchWorkgroups(1);
  }

  protected diagnosticsFrom(a: Float32Array): Diagnostics {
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

  /** The texel of the map under a point, in fractions of it: longitude from -180 degrees and latitude from the south pole. */
  async probe(f: [number, number, number]): Promise<CellProbe | null> {
    const { at, u: [u1, u2, u3], lon, lat } = await this.probeTexel(f);
    return { pos: [lon, lat, 0], index: [at[0], at[1]], dx: this.dx, u1: [...u1], u2: [...u2], globe: { lon, lat, vorticity: u3[0], potentialVorticity: u3[1], divergence: u3[2] } };
  }

  status(): string {
    return 'hexagons on a globe';
  }

  protected own(): GPUBuffer[] {
    return [...this.U, ...Object.values(this.b), ...(this.dye ? [...this.dye.D, this.dye.side, this.dye.flux] : []), this.noDye, this.brush, this.globe];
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
}
