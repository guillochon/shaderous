// What the solvers of a globe share (sphere_run.ts: one layer of fluid; air_run.ts: air in many layers): the
// grid and its lookup, the clock, the map the page is shown, and the parts of a Simulation
// that a planet has no use for.
//
// The page sees a 2D grid: a map of longitude (x, from -180 degrees) and latitude (y, from the
// south pole), written after every batch of steps into textures laid out as the uniform grid's state,
// with the winds east and north as the velocity. The globe view (render/globe.wgsl) wraps the same map
// around a sphere.
import type { Gpu } from '../gpu/device';
import { bindGroupUsed, computePipeline } from '../gpu/device';
import type { Slots } from '../gpu/preprocess';
import { assemble } from '../gpu/shaders';
import { beginPass } from '../gpu/timing';
import { CLOCK_BYTES, clockState, MASS_FLOATS, packParams, PARAM_BYTES, readTexels, type BrushOp, type CellProbe, type Diagnostics, type SimConfig, type Simulation } from '../sim';
import type { SnapshotGlobe } from '../io/snapshot';
import { writeDrive } from '../hydro/drive';
import { globeWeights, type GlobeWeights } from './fit';
import { buildGlobe, diamondCorners, unzoomedMap, zoomedMap, type GlobeGrid, type GlobeZoom } from './grid';
import { globeMap } from './shape';

export type Pipe = GPUComputePipeline;
/** Invocations of a workgroup of the solvers' passes. */
export const WG = 256;
export const NONE = 0xffffffff;

/** The last grid built, with its weights: a run started again on it does not wait for them. */
let kept: { zoom: string; grid: GlobeGrid; w: GlobeWeights } | null = null;
export function globeTables(n: number, zoom: GlobeZoom | null = null): { grid: GlobeGrid; w: GlobeWeights } {
  const key = JSON.stringify(zoom);
  if (kept?.grid.n !== n || kept.zoom !== key) {
    const grid = buildGlobe(n, zoom);
    kept = { zoom: key, grid, w: globeWeights(grid, 'quadratic') };
  }
  return kept;
}

/** The uniform of globe_find() (src/sphere/find.wgsl): n, the corners of the icosahedron's 20 triangles, and what the cells crowd around. */
export const FIND_BYTES = 16 * 62;
export function packFind(n: number, zoom: GlobeZoom | null = null): ArrayBuffer {
  const b = new ArrayBuffer(FIND_BYTES);
  new Uint32Array(b, 0, 1)[0] = n;
  const f = new Float32Array(b);
  for (let d = 0; d < 10; d++) {
    const c = diamondCorners(d);
    [c[0], c[1], c[2], c[3], c[2], c[1]].forEach((p, i) => f.set(p, 4 + 4 * (6 * d + i)));
  }
  f.set(zoom ? [...zoom.at, zoom.by] : [0, 0, 1, 1], 4 * 61);
  return b;
}

/** Workgroups for so many invocations, in rows no longer than a dispatch takes. */
export const groups = (count: number): [number, number] => {
  const g = Math.ceil(count / WG);
  const x = Math.min(g, 65535);
  return [x, Math.ceil(g / x)];
};

/** A cell's place in the table of its sides (twice the side, plus 1 where the normal points in), and a side's in its two cells'. */
export function globeSlots(grid: GlobeGrid): { slots: Uint32Array<ArrayBuffer>; cellSide: Uint32Array<ArrayBuffer> } {
  const slots = new Uint32Array(2 * grid.edges);
  const cellSide = new Uint32Array(6 * grid.cells);
  for (let c = 0; c < grid.cells; c++)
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
  return { slots, cellSide };
}

const STORAGE = () => GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST | GPUBufferUsage.COPY_SRC;

export abstract class GlobeRun implements Simulation {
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
  /** The place that the cells crowd around, if any: the map is then of the even grid (grid.ts zoomedMap). */
  readonly globeZoom: GlobeZoom | null;
  protected readonly w: GlobeWeights;
  /** The page's cell size, which the clock takes: the nearest two cells' distance. */
  readonly dx: number;
  onParams?: () => void;

  protected params: GPUBuffer;
  /** What the globe view finds the cell under a pixel by (render/globe.wgsl). */
  readonly globeFind: GPUBuffer;
  protected clock: GPUBuffer;
  protected clockPreview: GPUBuffer;
  protected bh: GPUBuffer;
  protected red: GPUBuffer;
  protected mag: GPUBuffer;
  /** The cell under each texel of the map. */
  protected index: GPUBuffer;
  protected M: GPUTexture[];
  protected none: GPUTexture;
  /** The height of the ground on the map: a single texel over level ground. */
  protected ground: GPUTexture | null = null;
  private last: Diagnostics | null = null;
  protected stagingBusy = false;
  protected destroyed = false;

  constructor(gpu: Gpu, cfg: SimConfig, radius: number) {
    const d = gpu.device;
    this.device = d;
    this.cfg = cfg;
    this.globeZoom = cfg.problem.globe!.zoom?.(cfg.params) ?? null;
    const { grid, w } = globeTables(cfg.n, this.globeZoom);
    this.grid = grid;
    this.w = w;
    this.dx = grid.minSpacing * radius;
    this.displayDims = globeMap(cfg.n);
    this.n = this.displayDims[0];
    this.params = this.buf('params', PARAM_BYTES, GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST);
    this.globeFind = this.buf('lookup', FIND_BYTES, GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST);
    d.queue.writeBuffer(this.globeFind, 0, packFind(cfg.n, this.globeZoom));
    this.clock = this.buf('clock', CLOCK_BYTES);
    this.clockPreview = this.buf('clock preview', CLOCK_BYTES);
    this.bh = this.buf('(no point masses)', MASS_FLOATS * 4);
    this.red = this.buf('rate', 16);
    this.mag = this.buf('(no field)', 16);
    this.index = this.buf('map index', 4 * this.displayDims[0] * this.displayDims[1]);
    const tex = (label: string, size: [number, number, number]) =>
      d.createTexture({ label: `globe ${label}`, size, dimension: '3d', format: 'rgba32float', usage: GPUTextureUsage.STORAGE_BINDING | GPUTextureUsage.TEXTURE_BINDING | GPUTextureUsage.COPY_SRC });
    this.M = [0, 1, 2].map((i) => tex(`map ${i}`, this.displayDims));
    this.none = tex('placeholder', [1, 1, 1]);
  }

  protected buf(label: string, size: number, usage = STORAGE()): GPUBuffer {
    return this.device.createBuffer({ label: `globe ${label}`, size, usage });
  }
  protected table(label: string, data: Float32Array<ArrayBuffer> | Uint32Array<ArrayBuffer> | ArrayBuffer): GPUBuffer {
    const b = this.buf(label, data.byteLength);
    this.device.queue.writeBuffer(b, 0, data);
    return b;
  }

  /** The longest step (days) the planet's own clocks allow, whatever its cells do. */
  protected abstract longest(): number;
  abstract buildHydro(): Promise<void>;
  abstract reset(): void;
  /** The page's map is drawn after them, but in runToEnd (`unseen`). */
  abstract encodeSteps(enc: GPUCommandEncoder, count: number): number;
  protected unseen = false;
  protected abstract encodeMap(pass: GPUComputePassEncoder): void;
  /** The fastest signal, into the clock's rate. */
  protected abstract encodeRate(pass: GPUComputePassEncoder): void;
  protected abstract encodeDiag(pass: GPUComputePassEncoder): void;
  /** The diagnostics' records, after the clock in the buffer they are read from. */
  protected abstract diagBuffer(): GPUBuffer;
  /** The heights of the ground under the cells, from `first` in a buffer, and the highest: null where it is level. */
  protected abstract heights(): { buffer: GPUBuffer; first: number; highest: number; shore: number } | null;
  /** Whether the star that heats the planet stands still over longitude 0 (else it goes around as the planet turns). */
  protected abstract starStill(): boolean;
  /** The planet's spin, radians a day. */
  protected abstract get omega(): number;
  protected abstract diagnosticsFrom(a: Float32Array): Diagnostics;
  protected abstract previewClock(pass: GPUComputePassEncoder): void;
  protected abstract own(): GPUBuffer[];
  abstract status(): string;
  abstract encodeBrush(enc: GPUCommandEncoder, op: BrushOp): void;

  get paramBuffer(): GPUBuffer {
    return this.params;
  }
  get clockBuffer(): GPUBuffer {
    return this.clock;
  }

  protected async begin(): Promise<this> {
    // (The device's driving buffer is a shared binding of the clock pass: no modes here.)
    writeDrive(this.device, { ...this.cfg.driving, accel: 0 }, 2, this.cfg.problem.box);
    this.writeParams();
    await this.buildHydro();
    this.reset();
    await this.mapGround();
    return this;
  }

  private async mapGround() {
    const h = this.heights();
    const [w, tall] = this.displayDims;
    this.ground = this.device.createTexture({ label: 'globe ground', size: h ? [w, tall] : [1, 1], format: 'r32float', usage: GPUTextureUsage.STORAGE_BINDING | GPUTextureUsage.TEXTURE_BINDING });
    if (!h) return;
    const pipe = await this.pass('ground_map', { FIRST: h.first });
    if (this.destroyed) return;
    const enc = this.device.createCommandEncoder();
    const pass = enc.beginComputePass();
    pass.setPipeline(pipe);
    pass.setBindGroup(0, bindGroupUsed(this.device, pipe, { 0: this.index, 1: h.buffer, 2: this.ground.createView() }));
    pass.dispatchWorkgroups(Math.ceil(w / 8), Math.ceil(tall / 8));
    pass.end();
    this.device.queue.submit([enc.finish()]);
  }

  get globeLook() {
    return { wind: this.M[0], ground: this.ground!, at: (t: number) => this.lookAt(t) };
  }
  private lookAt(t: number): { relief: [number, number]; star: [number, number]; fastest: number } {
    const h = this.heights();
    const depth = this.last?.ranges?.[0];
    const layer = !this.cfg.problem.globe!.air;
    // (Mountains stand on a few cells and slope steeply; a layer's surface rises and falls over much of the planet.)
    const relief: [number, number] = h ? [0.12 / h.highest, h.shore] : [layer && depth && depth[1] > depth[0] ? 0.4 / Math.max(depth[1] - depth[0], 1e-4) : 0, 0];
    const a = this.starStill() ? 0 : -this.omega * t;
    return { relief, star: [Math.cos(a), Math.sin(a)], fastest: Math.max(this.last?.globe?.maxWind ?? 0, 1e-6) };
  }

  writeParams() {
    const dtMax = Math.min(this.cfg.dtMax ?? Infinity, this.longest());
    this.device.queue.writeBuffer(this.params, 0, packParams({ ...this.cfg, dtMax }, { dims: this.displayDims, dx: this.dx, rhoMean: 0, selfGravity: false, masses: 0 }));
    this.onParams?.();
  }

  protected pass(name: string, constants?: Record<string, number>, slots?: Slots): Promise<Pipe> {
    return computePipeline(this.device, assemble(`sphere/${name}.wgsl`, slots), `globe ${name}`, constants);
  }
  protected clocks(): Promise<[Pipe, Pipe]> {
    const make = (label: string) => computePipeline(this.device, assemble('hydro/clock.wgsl'), label, { ADVANCE_DRIVE: 0 });
    return Promise.all([make('clock'), make('clock preview')]);
  }
  protected clockGroup(pipe: Pipe, clock: GPUBuffer): GPUBindGroup {
    return bindGroupUsed(this.device, pipe, { 0: this.params, 1: this.red, 2: clock, 3: this.bh });
  }
  protected maps(): GPUTextureView[] {
    return this.M.map((t) => t.createView());
  }

  protected resetClock() {
    this.device.queue.writeBuffer(this.clock, 0, clockState(this.cfg, this.cfg.restart?.time ?? 0, this.cfg.restart?.steps ?? 0));
  }

  async readBuffer(from: GPUBuffer): Promise<Float32Array> {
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

  submitted() {}
  stepsResume(): Promise<void> | null {
    return null;
  }

  private staging: GPUBuffer | null = null;
  async readDiagnostics(): Promise<Diagnostics | null> {
    if (this.stagingBusy || this.destroyed) return null;
    this.stagingBusy = true;
    const d = this.device;
    const from = this.diagBuffer();
    const staging = (this.staging ??= this.buf('staging', CLOCK_BYTES + from.size, GPUBufferUsage.COPY_DST | GPUBufferUsage.MAP_READ));
    const enc = d.createCommandEncoder();
    const pass = beginPass(enc);
    this.encodeDiag(pass);
    pass.end();
    enc.copyBufferToBuffer(this.clock, 0, staging, 0, CLOCK_BYTES);
    enc.copyBufferToBuffer(from, 0, staging, CLOCK_BYTES, from.size);
    d.queue.submit([enc.finish()]);
    try {
      await staging.mapAsync(GPUMapMode.READ);
      const a = new Float32Array(staging.getMappedRange().slice(0));
      staging.unmap();
      const diag = this.diagnosticsFrom(a);
      this.last = diag;
      if (diag.steps === 0 && diag.dt === 0 && !this.destroyed) diag.dt = await this.previewDt();
      return diag;
    } finally {
      this.stagingBusy = false;
    }
  }

  /** The step the run would take now, before it has taken any (as the uniform grid's previewDt). */
  private async previewDt(): Promise<number> {
    const d = this.device;
    const enc = d.createCommandEncoder();
    enc.copyBufferToBuffer(this.clock, 0, this.clockPreview, 0, CLOCK_BYTES);
    const pass = beginPass(enc);
    this.encodeRate(pass);
    this.previewClock(pass);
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
    const bufs = [0, 1].map(() => d.createBuffer({ size: CLOCK_BYTES, usage: GPUBufferUsage.COPY_DST | GPUBufferUsage.MAP_READ }));
    let size = batch;
    // Two batches are in flight, so that the GPU has the next while the page reads the last one's clock. The map is drawn at the end.
    const flying: { buf: GPUBuffer; mapped: Promise<void>; at: number; steps: number }[] = [];
    // (How many steps the clock last read leaves; steps past the end are held, and change nothing.)
    let left = size;
    let last = performance.now();
    const send = () => {
      const steps = Math.max(1, Math.min(size, left));
      left -= steps;
      const buf = bufs.find((b) => !flying.some((f) => f.buf === b))!;
      const enc = d.createCommandEncoder();
      this.unseen = true;
      this.encodeSteps(enc, steps);
      this.unseen = false;
      enc.copyBufferToBuffer(this.clock, 0, buf, 0, CLOCK_BYTES);
      d.queue.submit([enc.finish()]);
      const mapped = buf.mapAsync(GPUMapMode.READ);
      mapped.catch(() => {});
      flying.push({ buf, mapped, at: performance.now(), steps });
    };
    try {
      for (;;) {
        do send(); while (flying.length < 2 && left > 0);
        const f = flying.shift()!;
        await f.mapped;
        const now = performance.now();
        const ms = now - Math.max(f.at, last);
        last = now;
        const c = new Float32Array(f.buf.getMappedRange().slice(0));
        f.buf.unmap();
        const [dt, t] = c;
        const steps = c[3];
        if (!(dt === dt) || !(t === t)) throw new Error(`clock is NaN after ${steps} steps`);
        if (dt === 0 && t > 0) {
          await flying[0]?.mapped;
          const enc = d.createCommandEncoder();
          const pass = enc.beginComputePass();
          this.encodeMap(pass);
          pass.end();
          d.queue.submit([enc.finish()]);
          return steps;
        }
        if (steps > maxSteps) throw new Error(`no convergence to tEnd after ${steps} steps (t = ${t})`);
        if (ms < 150) size = Math.min(size * 2, 512);
        else if (ms > 400) size = Math.max(1, size >> 1);
        left = dt > 0 ? Math.ceil(((this.cfg.tEnd - t - dt) / dt) * 1.1) + 1 - flying.reduce((s, x) => s + x.steps, 0) : size;
      }
    } finally {
      for (const b of bufs) b.destroy();
    }
  }

  /** The cells row by row, and their rows' names (Snapshot.globe). */
  protected abstract cellRows(): Promise<{ layers: number; rows: string[]; cells: Float32Array }>;
  /** The run as it stands, to be saved: a run that starts from it goes on as this one does. */
  async saveCells(): Promise<{ time: number; steps: number; globe: SnapshotGlobe }> {
    const { t: time, steps } = await this.diagnostics();
    const { layers, rows, cells } = await this.cellRows();
    return { time, steps, globe: { info: { n: this.cfg.n, layers, rows, ...(this.globeZoom ? { zoom: [...this.globeZoom.at, this.globeZoom.by] } : {}) }, cells, centers: Float32Array.from(this.grid.center) } };
  }
  /** The saved cells this run starts from, as a reader of their rows; null for a new run. */
  protected savedRows(): ((name: string) => Float32Array) | null {
    const saved = this.cfg.restart?.globe;
    if (!saved) return null;
    const N = this.grid.cells;
    return (name) => {
      const r = saved.info.rows.indexOf(name);
      if (r < 0) throw new Error(`the saved planet has no ${name}`);
      return saved.cells.subarray(r * N, (r + 1) * N);
    };
  }
  /** The three textures of the map, four numbers a texel. */
  async readMaps(): Promise<Float32Array[]> {
    const [w, h] = this.displayDims;
    const d = this.device;
    const bufs = this.M.map(() => d.createBuffer({ size: 16 * w * h, usage: GPUBufferUsage.COPY_DST | GPUBufferUsage.MAP_READ }));
    const enc = d.createCommandEncoder();
    // (A row is 16 bytes a texel, and the map 8n texels wide: a multiple of 256.)
    this.M.forEach((t, i) => enc.copyTextureToBuffer({ texture: t }, { buffer: bufs[i], bytesPerRow: 16 * w, rowsPerImage: h }, [w, h, 1]));
    d.queue.submit([enc.finish()]);
    return Promise.all(bufs.map(async (b) => {
      await b.mapAsync(GPUMapMode.READ);
      const out = new Float32Array(b.getMappedRange().slice(0));
      b.destroy();
      return out;
    }));
  }

  /** The map's textures, for a test to read. */
  fieldTextures(): GPUTexture[] {
    return this.M;
  }

  /** The texel of the map under a point, in fractions of it, and its longitude and latitude in degrees. */
  protected async probeTexel(f: [number, number, number]) {
    const [w, h] = this.displayDims;
    const at = this.texelAt(f);
    const u = await readTexels(this.device, this.M, [...at, 0]);
    const place = zoomedMap(this.globeZoom, [(at[0] + 0.5) / w, (at[1] + 0.5) / h]);
    return { at, u, lon: (place[0] - 0.5) * 360, lat: (place[1] - 0.5) * 180 };
  }
  /** The texel of the map under a longitude and latitude, in fractions from -180 and -90 degrees. */
  texelAt(f: readonly number[]): [number, number] {
    const on = unzoomedMap(this.globeZoom, f);
    return [0, 1].map((i) => Math.min(this.displayDims[i] - 1, Math.max(0, Math.floor(on[i] * this.displayDims[i])))) as [number, number];
  }
  abstract probe(f: [number, number, number]): Promise<CellProbe | null>;

  fieldResources(): Record<number, GPUBuffer | GPUTextureView> {
    const none = this.none.createView();
    return { 2: this.M[0].createView(), 3: this.M[1].createView(), 7: none, 10: none, 13: none, 14: this.mag, 15: none, 16: none, 17: this.M[2].createView(), 20: this.bh };
  }

  destroy() {
    this.destroyed = true;
    for (const b of [...this.own(), this.params, this.globeFind, this.clock, this.clockPreview, this.bh, this.red, this.mag, this.index, this.staging]) b?.destroy();
    for (const t of [...this.M, this.none, this.ground]) t?.destroy();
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
