// A planet's air in many layers (Problem.globe.air; plans/planet-weather.md section 10, docs/numerics.md
// section 33) on the GPU: src/reference/atmosphere.ts is the same scheme on the CPU, and says what a step does.
// Layers are taken a few at a time where memory is dear: the values and fluxes at their sides share buffers.
// Pressures, heights and the hand-over are worked out as departures from a standard column, in single precision.
import type { Gpu } from '../gpu/device';
import { bindGroupUsed } from '../gpu/device';
import { beginPass } from '../gpu/timing';
import type { GlobeSpec } from '../problems/types';
import { REMAP_EVERY, standardColumn } from '../reference/atmosphere';
import { CLOCK_BYTES, type CellProbe, type Diagnostics, type SimConfig } from '../sim';
import { airLevels, airMeans, meanExner, type AirLevel, type AirSpec } from './air';
import { driveTable } from './drive';
import { globeCellAt } from './grid';
import { AirVolume } from './air_volume';
import { airVolumeDims } from './shape';
import { GlobeRun, globeSlots, groups, WG, type Pipe } from './globe_run';

const DIAG_REC = 14;
/** Cells of one layer that an invocation of the diagnostics takes (air/diag.wgsl). */
const DIAG_SPAN = 1024;
const SIDE_BYTES = 144 + 60 + 60; // a cell and layer: six sides, its slopes, three fluxes
const CELL_BYTES = 288;
const UNIFORM = 96;
/** Bands of latitude of the mean over longitude (readSection). */
export const AIR_BANDS = 90;

/** The mean over longitude: for each layer from the top, in bands of latitude from the south, the wind east, temperature (K), height (km) and potential temperature (K). */
export interface AirSection {
  bands: number;
  layers: number;
  mean: Float32Array;
  t: number;
}
/** The air over one place, from the top layer down: pressure (hPa), height (km), temperature (K), and the wind east and north (code units). */
export interface AirColumn {
  lon: number;
  lat: number;
  pressure: number[];
  height: number[];
  temperature: number[];
  east: number[];
  north: number[];
}

const PASSES = ['air/columns_now', 'air/columns_half', 'air/rates', 'reduce', 'air/predict', 'air/flux', 'air/carry', 'air/force', 'air/due', 'air/shift', 'air/remap', 'air/copy', 'air/drive', 'air/map', 'air/diag', 'air/section', 'air/index', 'air/lift', 'air/spread', 'air/volume'] as const;
type PassName = (typeof PASSES)[number];

export class AirRun extends GlobeRun {
  /** Bytes that the values and fluxes at the sides of the layers in hand may take together (a test sets its own). */
  static scratch = 2 ** 28;
  readonly spec: GlobeSpec;
  readonly air: AirSpec;
  private level: AirLevel = { by: 'pressure', at: 850 };
  /** Layers in hand at once, and the groups they come in. */
  private readonly count: number;
  private readonly parts: { uniform: GPUBuffer; count: number }[] = [];
  private readonly U: GPUBuffer[];
  private readonly H: GPUBuffer[];
  private readonly b: Record<'phi' | 'half' | 'ps' | 'ground' | 'std' | 'cell' | 'sides' | 'side' | 'slope' | 'flux' | 'rates' | 'args' | 'diag' | 'order' | 'mean' | 'drive' | 'driveTable', GPUBuffer>;
  private readonly diagGroups: number;
  private indexed = false;
  private ready = false;
  private p!: Record<PassName, Pipe> & { clock: Pipe; clockPreview: Pipe };
  private g!: Record<'columns' | 'rates' | 'shift' | 'map' | 'diag' | 'section' | 'force' | 'remap' | 'copy' | 'drive', GPUBindGroup[]> & { half: GPUBindGroup; reduce: GPUBindGroup; clock: GPUBindGroup; clockPreview: GPUBindGroup; due: GPUBindGroup; index: GPUBindGroup; parts: { predict: GPUBindGroup[]; flux: GPUBindGroup[]; carry: GPUBindGroup[] }[] };
  /** The air in depth, for the view that marches rays through it. */
  airVolume?: AirVolume;
  private std: { phi: Float64Array; pi: Float64Array; heat: Float64Array } = { phi: new Float64Array(0), pi: new Float64Array(0), heat: new Float64Array(0) };

  private constructor(gpu: Gpu, cfg: SimConfig) {
    const spec = cfg.problem.globe as GlobeSpec;
    super(gpu, cfg, spec.radius);
    this.spec = spec;
    this.air = spec.air!(cfg.params);
    const { grid, w } = this;
    const { cells, edges } = grid;
    const K = this.air.layers;
    const N = cells * K;
    const most = Math.min(AirRun.scratch / SIDE_BYTES, gpu.device.limits.maxStorageBufferBindingSize / 144) / cells;
    this.count = Math.min(K, Math.max(1, Math.floor(most)));
    for (let k = 0; k < K; k += this.count) this.parts.push({ uniform: this.buf('air uniform', UNIFORM, GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST), count: Math.min(this.count, K - k) });
    this.diagGroups = Math.ceil(cells / DIAG_SPAN) * K;

    const table = new ArrayBuffer(CELL_BYTES * cells);
    const f = new Float32Array(table);
    const u = new Uint32Array(table);
    const { slots, cellSide } = globeSlots(grid);
    for (let c = 0; c < cells; c++) {
      const o = (CELL_BYTES / 4) * c;
      for (let a = 0; a < 3; a++) f[o + a] = grid.center[3 * c + a];
      f[o + 3] = 1 / grid.area[c];
      for (let k = 0; k < 6; k++) {
        u[o + 4 + k] = grid.nbr[6 * c + k];
        u[o + 10 + k] = cellSide[6 * c + k];
      }
      for (let k = 0; k < 18; k++) f[o + 16 + k] = w.grad[18 * c + k];
      for (let k = 0; k < 36; k++) f[o + 34 + k] = w.face[36 * c + k];
    }
    const side = new ArrayBuffer(48 * edges);
    const sf = new Float32Array(side);
    const su = new Uint32Array(side);
    for (let e = 0; e < edges; e++) {
      for (let a = 0; a < 3; a++) {
        sf[12 * e + a] = grid.normal[3 * e + a];
        sf[12 * e + 4 + a] = grid.mid[3 * e + a];
      }
      sf[12 * e + 3] = grid.length[e];
      su[12 * e + 7] = slots[2 * e];
      su[12 * e + 8] = slots[2 * e + 1];
    }
    // The cells by bands of latitude, after each band's first place among them.
    const band = (c: number) => Math.min(AIR_BANDS - 1, Math.floor((Math.asin(Math.max(-1, Math.min(1, grid.center[3 * c + 2]))) / Math.PI + 0.5) * AIR_BANDS));
    const order = new Uint32Array(AIR_BANDS + 1 + cells);
    for (let c = 0; c < cells; c++) order[band(c) + 1]++;
    for (let i = 0; i < AIR_BANDS; i++) order[i + 1] += order[i];
    const next = order.slice(0, AIR_BANDS);
    for (let c = 0; c < cells; c++) order[AIR_BANDS + 1 + next[band(c)]++] = c;

    this.U = [0, 1].map((i) => this.buf(`air ${i}`, 16 * N));
    this.H = [0, 1].map((i) => this.buf(`heat ${i}`, 4 * N));
    const [gx, gy] = groups(N);
    const driven = this.air.drive && driveTable(this.air.drive);
    const table_ = driven?.table ?? new Float32Array(4);
    this.b = {
      phi: this.buf('potentials', 8 * N),
      half: this.buf('half step', 8 * N),
      ps: this.buf('ground pressure', 4 * cells),
      ground: this.buf('ground', 4 * cells),
      std: this.buf('standard column', 32 * K),
      cell: this.table('cells', table),
      sides: this.table('sides', side),
      side: this.buf('side values', 144 * cells * this.count),
      slope: this.buf('slopes', 60 * cells * this.count),
      flux: this.buf('fluxes', 20 * edges * this.count),
      rates: this.buf('rates', 4 * gx * gy),
      args: this.buf('dispatches', 24, GPUBufferUsage.STORAGE | GPUBufferUsage.INDIRECT),
      diag: this.buf('diagnostics', 4 * DIAG_REC * this.diagGroups),
      order: this.table('cells by latitude', order),
      mean: this.buf('means', 16 * AIR_BANDS * K),
      drive: this.buf('drive', 32, GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST),
      driveTable: this.table('drive table', table_),
    };
  }

  private get driven(): boolean {
    return !!this.air.drive;
  }

  static async create(gpu: Gpu, cfg: SimConfig): Promise<AirRun> {
    return new AirRun(gpu, cfg).begin();
  }

  protected longest(): number {
    return 0.5 / Math.max(Math.abs(this.air.omega), 1e-30);
  }

  async buildHydro(): Promise<void> {
    const [clocks, pipes] = await Promise.all([this.clocks(), Promise.all(PASSES.map((n) => this.pass(n)))]);
    if (this.destroyed) return;
    this.p = { ...(Object.fromEntries(PASSES.map((n, i) => [n, pipes[i]])) as Record<PassName, Pipe>), clock: clocks[0], clockPreview: clocks[1] };
    const { U, H, b, p } = this;
    const bind = (name: PassName, r: Record<number, GPUBuffer | GPUTextureView>, uniform = this.parts[0].uniform) => bindGroupUsed(this.device, p[name], { 0: uniform, ...r });
    const both = (make: (q: number) => GPUBindGroup) => [0, 1].map(make);
    const [m0, m1, m2] = this.maps();
    const columns = { 3: b.ground, 4: b.std, 5: b.phi, 6: b.ps };
    this.g = {
      columns: both((q) => bind('air/columns_now', { 1: U[q], 2: H[q], ...columns })),
      half: bind('air/columns_half', { 1: b.half, ...columns }),
      rates: both((q) => bind('air/rates', { 1: U[q], 2: H[q], 3: b.phi, 4: b.std, 5: b.rates })),
      reduce: bindGroupUsed(this.device, p.reduce, { 2: b.rates, 3: this.red }),
      clock: this.clockGroup(p.clock, this.clock),
      clockPreview: this.clockGroup(p.clockPreview, this.clockPreview),
      parts: this.parts.map(({ uniform }) => ({
        predict: both((q) => bind('air/predict', { 1: U[q], 2: H[q], 3: b.phi, 4: this.clock, 5: b.cell, 6: b.side, 7: b.slope, 8: b.half }, uniform)),
        flux: both((q) => bind('air/flux', { 1: b.side, 2: b.slope, 3: b.sides, 4: b.phi, 5: H[q], 6: b.flux }, uniform)),
        carry: both((q) => bind('air/carry', { 1: U[q], 2: H[q], 3: this.clock, 4: b.cell, 5: b.flux, 6: U[1 - q], 7: H[1 - q] }, uniform)),
      })),
      force: both((q) => bind('air/force', { 1: U[q], 2: b.half, 3: b.phi, 4: this.clock, 5: b.cell, 6: U[1 - q] })),
      due: bind('air/due', { 1: this.clock, 2: b.args }),
      // (The half step's buffer is free by then.)
      shift: both((q) => bind('air/shift', { 1: U[q], 2: b.std, 3: b.half })),
      remap: both((q) => bind('air/remap', { 1: U[q], 2: H[q], 3: b.half, 4: U[1 - q], 5: H[1 - q] })),
      copy: both((q) => bind('air/copy', { 1: U[q], 2: H[q], 3: U[1 - q], 4: H[1 - q] })),
      drive: both((q) => bind('air/drive', { 1: U[q], 2: H[q], 3: this.clock, 4: b.cell, 5: b.driveTable, 6: b.drive })),
      map: both((q) => bind('air/map', { 1: U[q], 2: H[q], 3: b.phi, 4: b.std, 5: b.cell, 6: this.index, 7: b.ps, 8: m0, 9: m1, 10: m2 })),
      diag: both((q) => bind('air/diag', { 1: U[q], 2: H[q], 3: b.phi, 4: b.std, 5: b.cell, 6: b.ps, 7: b.diag, 8: b.ground })),
      section: both((q) => bind('air/section', { 1: U[q], 2: H[q], 3: b.phi, 4: b.std, 5: b.cell, 6: b.order, 7: b.mean })),
      index: bind('air/index', { 1: this.globeFind, 2: this.index }),
    };
    this.airVolume = new AirVolume({ device: this.device, n: this.grid.n, cells: this.grid.cells, uniform: this.parts[0].uniform, find: this.globeFind, U, H, phi: b.phi, std: b.std, cell: b.cell, pipes: { lift: p['air/lift'], spread: p['air/spread'], volume: p['air/volume'] } }, this.topOfView() / this.radiusKm());
    this.ready = true;
  }

  /** The height (km) the view in depth reaches: some 30 km on the Earth, over which 1% of the air lies. */
  private topOfView(): number {
    const { air } = this;
    const s = new Float64Array(5 * air.layers);
    air.init.sample(1, 0, 0, s);
    const c = airColumn(air, [1, 0, 0], Array.from({ length: 4 * air.layers }, (_, i) => s[5 * (i >> 2) + (i & 3)]), Array.from({ length: air.layers }, (_, k) => s[5 * k + 4] / s[5 * k]));
    return c.height[Math.max(0, c.pressure.findIndex((p) => p >= 10))];
  }
  /** The planet's radius (km): a meter a second is `speed` radii a day. */
  private radiusKm(): number {
    return (86.4 * this.air.radius) / this.air.speed;
  }

  /** The initial state: the setup's, as means over the cells. */
  reset() {
    const { grid, air } = this;
    const d = this.device;
    const K = air.layers;
    const m = airMeans(grid, K, air.init);
    for (let q = 0; q < m.h.length; q++) m.h[q] /= m.u[4 * q];
    this.std = standardColumn(grid, air, m.h);
    const sigma = airLevels(K);
    const std = new Float32Array(8 * K);
    for (let k = 0; k < K; k++) std.set([sigma[k + 1] - sigma[k], sigma[k + 1], sigma[k + 1] ** air.kappa, this.std.pi[k], this.std.heat[k], this.std.phi[k]], 8 * k);
    d.queue.writeBuffer(this.b.std, 0, std);
    d.queue.writeBuffer(this.b.ground, 0, Float32Array.from(m.ground));
    this.cur = 0;
    d.queue.writeBuffer(this.U[0], 0, Float32Array.from(m.u));
    d.queue.writeBuffer(this.H[0], 0, Float32Array.from(m.h));
    if (air.drive) d.queue.writeBuffer(this.b.drive, 0, driveTable(air.drive).uniform);
    this.writeUniforms();
    this.resetClock();
    this.drawMap();
  }

  private writeUniforms() {
    const { grid, air, level } = this;
    let first = 0;
    for (const part of this.parts) {
      const b = new ArrayBuffer(UNIFORM);
      new Uint32Array(b, 0, 8).set([grid.cells, grid.edges, air.layers, WG * 65535, first, part.count, REMAP_EVERY, AIR_BANDS]);
      // (Ertel's potential vorticity, g (f + zeta) d theta / dp, from a rate per day, p in units of 1e5 Pa and
      // cp theta: in units of 1e-6 K m^2 / (kg s). Gravity in m/s^2 is its potential a meter over a speed squared.)
      new Float32Array(b, 32, 8).set([air.radius, air.omega, air.kappa, air.wave, air.cp, air.gravity * 1000, ((air.gravity / air.speed ** 2) * 1e6) / (86400 * 1e5 * air.cp), 0]);
      new Uint32Array(b, 64, 2).set(this.displayDims.slice(0, 2));
      new Float32Array(b, 80, 2).set(level.by === 'height' ? [1, level.at * 1000 * air.gravity] : [0, level.at / 1000]);
      new Float32Array(b, 88, 2).set([this.topOfView() * 1000 * air.gravity, airVolumeDims(grid.n)[2]]);
      this.device.queue.writeBuffer(part.uniform, 0, b);
      first += part.count;
    }
  }

  /** Show the air at another pressure or height. */
  setLevel(level: AirLevel) {
    if (level.by === this.level.by && level.at === this.level.at) return;
    this.level = { ...level };
    if (!this.ready || this.destroyed) return;
    this.writeUniforms();
    this.drawMap();
  }
  private drawMap() {
    const enc = this.device.createCommandEncoder();
    const pass = enc.beginComputePass();
    if (!this.indexed) {
      pass.setPipeline(this.p['air/index']);
      pass.setBindGroup(0, this.g.index);
      pass.dispatchWorkgroups(this.displayDims[0] / 8, this.displayDims[1] / 8);
      this.indexed = true;
    }
    this.encodeMap(pass);
    pass.end();
    this.device.queue.submit([enc.finish()]);
  }

  private run(pass: GPUComputePassEncoder, name: PassName | 'clock' | 'clockPreview', group: GPUBindGroup, items: number) {
    pass.setPipeline(this.p[name]);
    pass.setBindGroup(0, group);
    pass.dispatchWorkgroups(...groups(items));
  }
  private encodeColumns(pass: GPUComputePassEncoder) {
    this.run(pass, 'air/columns_now', this.g.columns[this.cur], this.grid.cells);
  }

  protected encodeMap(pass: GPUComputePassEncoder) {
    this.encodeColumns(pass);
    pass.setPipeline(this.p['air/map']);
    pass.setBindGroup(0, this.g.map[this.cur]);
    pass.dispatchWorkgroups(this.displayDims[0] / 8, this.displayDims[1] / 8);
  }

  protected encodeRate(pass: GPUComputePassEncoder) {
    this.encodeColumns(pass);
    this.run(pass, 'air/rates', this.g.rates[this.cur], this.grid.cells * this.air.layers);
    this.run(pass, 'reduce', this.g.reduce, 1);
  }

  encodeSteps(enc: GPUCommandEncoder, count: number): number {
    const pass = beginPass(enc);
    const { g, grid, air } = this;
    const N = grid.cells * air.layers;
    for (let i = 0; i < count; i++) {
      const q = this.cur;
      this.encodeRate(pass);
      this.run(pass, 'clock', g.clock, 1);
      this.parts.forEach((part, j) => {
        this.run(pass, 'air/predict', g.parts[j].predict[q], grid.cells * part.count);
        this.run(pass, 'air/flux', g.parts[j].flux[q], grid.edges * part.count);
        this.run(pass, 'air/carry', g.parts[j].carry[q], grid.cells * part.count);
      });
      this.run(pass, 'air/columns_half', g.half, grid.cells);
      this.run(pass, 'air/force', g.force[q], N);
      // The hand-over, where it is due: into the old state's buffers, and back.
      this.run(pass, 'air/due', g.due, 1);
      const turn = (name: PassName, group: GPUBindGroup, at: number) => {
        pass.setPipeline(this.p[name]);
        pass.setBindGroup(0, group);
        pass.dispatchWorkgroupsIndirect(this.b.args, at);
      };
      turn('air/shift', g.shift[1 - q], 0);
      turn('air/remap', g.remap[1 - q], 12);
      turn('air/copy', g.copy[q], 12);
      if (this.driven) this.run(pass, 'air/drive', g.drive[1 - q], grid.cells);
      this.cur = 1 - q;
    }
    if (count > 0) this.encodeMap(pass);
    pass.end();
    return count;
  }

  protected encodeDiag(pass: GPUComputePassEncoder) {
    this.encodeColumns(pass);
    pass.setPipeline(this.p['air/diag']);
    pass.setBindGroup(0, this.g.diag[this.cur]);
    pass.dispatchWorkgroups(Math.ceil(this.diagGroups / 16));
  }
  protected diagBuffer(): GPUBuffer {
    return this.b.diag;
  }
  protected previewClock(pass: GPUComputePassEncoder) {
    this.run(pass, 'clockPreview', this.g.clockPreview, 1);
  }

  /** The state layer by layer from the top: mass and momentum, four numbers a cell, and the heat (cp times the potential temperature). */
  async readState(): Promise<{ u: Float32Array; h: Float32Array }> {
    const q = this.cur;
    const [u, h] = await Promise.all([this.readBuffer(this.U[q]), this.readBuffer(this.H[q])]);
    return { u, h };
  }

  /** The mean over longitude of each layer, against latitude. */
  async readSection(): Promise<AirSection | null> {
    if (!this.ready || this.destroyed) return null;
    const enc = this.device.createCommandEncoder();
    const pass = enc.beginComputePass();
    this.encodeColumns(pass);
    pass.setPipeline(this.p['air/section']);
    pass.setBindGroup(0, this.g.section[this.cur]);
    pass.dispatchWorkgroups(Math.ceil(AIR_BANDS / 8), Math.ceil(this.air.layers / 4));
    pass.end();
    this.device.queue.submit([enc.finish()]);
    const [mean, clock] = await Promise.all([this.readBuffer(this.b.mean), this.readBuffer(this.clock)]);
    return { bands: AIR_BANDS, layers: this.air.layers, mean, t: clock[0] + clock[1] };
  }

  /** The air over a place: every layer of the cell under a point of the map (fractions of it). */
  async readColumn(f: readonly [number, number, ...number[]]): Promise<AirColumn | null> {
    if (!this.ready || this.destroyed) return null;
    const { grid, air } = this;
    // (At the middle of the map's texel, as the probe.)
    const [lon, lat] = f.slice(0, 2).map((x, i) => (2 - i) * Math.PI * ((Math.min(this.displayDims[i] - 1, Math.max(0, Math.floor(x * this.displayDims[i]))) + 0.5) / this.displayDims[i] - 0.5));
    const c = globeCellAt(grid.n, [Math.cos(lat) * Math.cos(lon), Math.cos(lat) * Math.sin(lon), Math.sin(lat)]);
    const K = air.layers;
    const d = this.device;
    const out = d.createBuffer({ size: 20 * K, usage: GPUBufferUsage.COPY_DST | GPUBufferUsage.MAP_READ });
    const enc = d.createCommandEncoder();
    for (let k = 0; k < K; k++) {
      enc.copyBufferToBuffer(this.U[this.cur], 16 * (grid.cells * k + c), out, 16 * k, 16);
      enc.copyBufferToBuffer(this.H[this.cur], 4 * (grid.cells * k + c), out, 16 * K + 4 * k, 4);
    }
    d.queue.submit([enc.finish()]);
    await out.mapAsync(GPUMapMode.READ);
    const a = new Float32Array(out.getMappedRange().slice(0));
    out.destroy();
    return airColumn(air, grid.center.subarray(3 * c, 3 * c + 3), a.subarray(0, 4 * K), a.subarray(4 * K));
  }

  protected diagnosticsFrom(a: Float32Array): Diagnostics {
    const s = new Float64Array(6);
    const m = new Array<number>(DIAG_REC - 6).fill(-Infinity);
    for (let w = 0; w < this.diagGroups; w++) {
      const r = CLOCK_BYTES / 4 + w * DIAG_REC;
      for (let i = 0; i < 6; i++) s[i] += a[r + i];
      for (let i = 0; i < m.length; i++) m[i] = Math.max(m[i], a[r + 6 + i]);
    }
    const none: [number, number] = [0, 0];
    const ground: [number, number] = [1 - m[0], 1 + m[1]];
    const temperature: [number, number] = [-m[4], m[5]];
    return {
      t: a[1] + a[0],
      dt: a[0],
      steps: a[3] + (a[0] > 0 ? 1 : 0),
      held: a[10] !== 0,
      mass: s[0],
      momentum: [0, 0, 0],
      globe: { angularMomentum: s[3], enstrophy: s[4], maxWind: m[2], vorticity: [-m[6], m[7]], potentialVorticity: none, air: { ground, temperature } },
      machRms: Math.sqrt(s[5] / Math.max(s[0], 1e-30)),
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
      // In FIELDS' order: the ground's pressure, temperature, dye (none), pressure (none), wind speed.
      ranges: [ground, temperature, none, none, [0, m[2]]],
    };
  }

  async probe(f: [number, number, number]): Promise<CellProbe | null> {
    const [{ at, u: [u1, u2, u3], lon, lat }, column] = await Promise.all([this.probeTexel(f), this.readColumn(f)]);
    return { pos: [lon, lat, 0], index: [at[0], at[1]], dx: this.dx, u1: [...u1], u2: [...u2], globe: { lon, lat, vorticity: u3[0], potentialVorticity: u3[1], divergence: u3[2], air: { temperature: u2[0], level: u2[1], by: this.level.by, column: column ?? undefined } } };
  }

  status(): string {
    return `${this.air.layers} layers of hexagons on a globe`;
  }

  protected own(): GPUBuffer[] {
    return [...this.U, ...this.H, ...Object.values(this.b), ...this.parts.map((p) => p.uniform)];
  }

  destroy() {
    super.destroy();
    this.airVolume?.destroy();
  }

  /** (The tools add fluid to one layer: none here yet.) */
  encodeBrush() {}
}

/** A column's layers from its cell's state: mass and momentum, four a layer from the top, and heat. */
export function airColumn(air: AirSpec, r: ArrayLike<number>, u: ArrayLike<number>, h: ArrayLike<number>): AirColumn {
  const K = air.layers;
  const [x, y, z] = [r[0], r[1], r[2]];
  const rc = Math.max(Math.hypot(x, y), 1e-9);
  const out: AirColumn = { lon: (Math.atan2(y, x) * 180) / Math.PI, lat: (Math.asin(Math.max(-1, Math.min(1, z))) * 180) / Math.PI, pressure: [], height: [], temperature: [], east: [], north: [] };
  let p = 0;
  const pi: [number, number, number][] = [];
  for (let k = 0; k < K; k++) {
    const d = u[4 * k];
    const m = meanExner(p, p + d, air.kappa);
    pi.push([p ** air.kappa, m, (p + d) ** air.kappa]);
    out.pressure.push(1000 * (p + 0.5 * d));
    out.temperature.push((h[k] * m) / air.cp);
    out.east.push((x * u[4 * k + 2] - y * u[4 * k + 1]) / rc / d);
    out.north.push(u[4 * k + 3] / rc / d);
    p += d;
  }
  let f = air.init.ground?.(x, y, z) ?? 0;
  for (let k = K - 1; k >= 0; k--) {
    out.height[k] = (f + h[k] * (pi[k][2] - pi[k][1])) / (1000 * air.gravity);
    f += h[k] * (pi[k][2] - pi[k][0]);
  }
  return out;
}
