// A planet's air in many layers (Problem.globe.air; plans/planet-weather.md section 10, docs/numerics.md
// section 33) on the GPU: src/reference/atmosphere.ts is the same scheme on the CPU, and says what a step does.
// Layers are taken a few at a time where memory is dear: the values and fluxes at their sides share buffers.
// Pressures, heights and the hand-over are worked out as departures from a standard column, in single precision.
import type { Gpu } from '../gpu/device';
import { bindGroupUsed, readBack } from '../gpu/device';
import type { Slots } from '../gpu/preprocess';
import { setLoadStage } from '../gpu/progress';
import { beginPass } from '../gpu/timing';
import type { GlobeSpec } from '../problems/types';
import { remapEvery, standardColumn } from '../reference/atmosphere';
import { riseGravity } from '../reference/rise';
import { type CellProbe, type Diagnostics, type SimConfig } from '../sim';
import { airLevels, airMeans, meanExner, dropsStart, vaporStart, type AirLevel, type AirSpec } from './air';
import { driveOf, driveTable } from './drive';
import { aroundTable, MOIST_BYTES, moistUniform, SHORE, surfaceTable, VAPOR } from './moist';
import { globeCellAt, zoomed } from './grid';
import { AirVolume } from './air_volume';
import { Sky } from './sky';
import { airVolumeDims } from './shape';
import { GlobeRun, globeSlots, groups, WG, type Pipe } from './globe_run';

const DIAG_REC = 14;
/** Cells of one layer that an invocation of the diagnostics takes (air/diag.wgsl). */
const DIAG_SPAN = 1024;
const SIDE_BYTES = 144 + 60 + 60; // a cell and layer: six sides, its slopes, three fluxes
const CELL_BYTES = 288;
const UNIFORM = 96;
/** The rows of each saved layer (Snapshot.globe), before the vapor. */
const AIR_ROWS = ['mass', 'momentumX', 'momentumY', 'momentumZ', 'heat'];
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
  /** Vapor (g/kg), in moist air. */
  vapor?: number[];
  east: number[];
  north: number[];
}

const PASSES = ['air/columns_now', 'air/columns_half', 'air/rates', 'reduce', 'air/predict', 'air/flux', 'air/carry', 'air/force', 'air/due', 'air/shift', 'air/remap', 'air/copy', 'air/drive', 'air/map', 'air/diag', 'air/section', 'air/index', 'air/lift', 'air/spread', 'air/volume'] as const;
/** Those that only moist air has. */
const WATER = ['air/vapor_side', 'air/vapor_carry', 'air/vapor_remap', 'air/vapor_copy', 'air/mix_rate', 'air/mix', 'air/moist'] as const;
/** Those of air with clouds and falling rain (AirMoist.clouds). */
const DROPS = ['air/drops_side', 'air/drops_carry', 'air/drops_remap', 'air/drops_copy', 'air/drops_mix', 'air/drops'] as const;
type DropsName = (typeof DROPS)[number];
/** Those of air that may speed up and down (AirSpec.vertical). */
const RISING = ['air/rise_stand_now', 'air/rise_stand_half', 'air/rise_side', 'air/rise_carry', 'air/rise_solve', 'air/rise_remap'] as const;
type RisingName = (typeof RISING)[number];
type WaterName = (typeof WATER)[number];
type PassName = (typeof PASSES)[number];

/** Storage buffers a pass must be able to bind to do wind and vapor in one, and those with cloud and falling drops too (WebGPU promises 8; most graphics cards allow more). */
const JOINED_BUFFERS = 10;
const JOINED_BUFFERS_DROPS = 13;
/** And with what the wind brings to the surfaces of air that speeds up and down. */
const JOINED_BUFFERS_RISE = 16;
const NOTHING = { vapor_bindings: '\n', vapor_start: '\n', vapor_neighbor: '\n', vapor_end: '\n' };
/**
 * What air/vapor_side.wgsl and air/vapor_carry.wgsl do, as part of air/predict.wgsl and air/carry.wgsl, which read the same tables
 * and neighbors: the same numbers to the bit in a third less time.
 */
const VAPOR_TOO: Record<string, Slots> = {
  'air/predict': {
    vapor_bindings: `@group(0) @binding(9) var<storage, read> VAPOR: array<f32>;
@group(0) @binding(10) var<storage, read_write> VSIDE: array<f32>;
fn put_vapor(j: u32, slot: u32, x: f32) {
  if (slot != NONE) { VSIDE[by_side(j, slot)] = x; }
}`,
    vapor_start: `let vq = VAPOR[q];
  var vs = vec3<f32>(0.0);
  var vlo = 0.0;
  var vhi = 0.0;
  var va = vec3<f32>(0.0);
  var vb = vec3<f32>(0.0);`,
    vapor_neighbor: `let vd = VAPOR[b] - vq;
    vlo = min(vlo, vd);
    vhi = max(vhi, vd);
    vs += vd * vec3<f32>(gx, gy, gz);
    va += vd * vec3<f32>(a0, a1, a2);
    vb += vd * vec3<f32>(a3, a4, a5);`,
    vapor_end: `let vtop = max(max(max(va.x, va.y), va.z), max(max(vb.x, vb.y), vb.z));
  let vlow = min(min(min(va.x, va.y), va.z), min(min(vb.x, vb.y), vb.z));
  var phi = 1.0;
  if (vtop > vhi) { phi = min(phi, vhi / max(vtop, 1.0e-30)); }
  if (vlow < vlo) { phi = min(phi, vlo / min(vlow, -1.0e-30)); }
  let vbase = vq - 0.5 * CLOCK[0] * phi * dot(u.yzw / u.x, vs) / A.radius;
  let l3 = vec3<f32>(vq + vlo);
  let h3 = vec3<f32>(vq + vhi);
  va = clamp(vec3<f32>(vbase) + phi * va, l3, h3);
  vb = clamp(vec3<f32>(vbase) + phi * vb, l3, h3);
  put_vapor(j, CELL[c].side[0], va.x);
  put_vapor(j, CELL[c].side[1], va.y);
  put_vapor(j, CELL[c].side[2], va.z);
  put_vapor(j, CELL[c].side[3], vb.x);
  put_vapor(j, CELL[c].side[4], vb.y);
  put_vapor(j, CELL[c].side[5], vb.z);`,
  },
  'air/carry': {
    vapor_bindings: `@group(0) @binding(8) var<storage, read> VAPOR: array<f32>;
@group(0) @binding(9) var<storage, read> VSIDE: array<f32>;
@group(0) @binding(10) var<storage, read_write> VOUT: array<f32>;`,
    vapor_start: `let vq = VAPOR[q];
  var vm = 0.0;
  var vd = 0.0;`,
    vapor_neighbor: `let vx = VSIDE[upwind(k, e, f.x)];
    let vf = select(f.x, -f.x, (e & 1u) != 0u);
    vm += vf;
    vd += vf * (vx - vq);`,
    vapor_end: 'VOUT[q] = vq + w * vd / max(u.x + w * vm, 0.05 * u.x);',
  },
};
/** The same of air/drops_side.wgsl and air/drops_carry.wgsl, after the vapor's. */
const DROPS_TOO: Record<string, Slots> = {
  'air/predict': {
    vapor_bindings: `@group(0) @binding(11) var<storage, read> DROPS: array<vec2<f32>>;
@group(0) @binding(12) var<storage, read_write> DSIDE: array<vec2<f32>>;
fn put_drops(j: u32, slot: u32, x: vec2<f32>) {
  if (slot != NONE) { DSIDE[by_side(j, slot)] = x; }
}`,
    vapor_start: `let cq = DROPS[q];
  var along_c = vec2<f32>(0.0);
  var clo = vec2<f32>(0.0);
  var chi = vec2<f32>(0.0);
  var c0 = vec2<f32>(0.0);
  var c1 = vec2<f32>(0.0);
  var c2 = vec2<f32>(0.0);
  var c3 = vec2<f32>(0.0);
  var c4 = vec2<f32>(0.0);
  var c5 = vec2<f32>(0.0);`,
    vapor_neighbor: `let cd = DROPS[b] - cq;
    clo = min(clo, cd);
    chi = max(chi, cd);
    along_c += cd * dot(now.yzw, vec3<f32>(gx, gy, gz));
    c0 += cd * a0;
    c1 += cd * a1;
    c2 += cd * a2;
    c3 += cd * a3;
    c4 += cd * a4;
    c5 += cd * a5;`,
    vapor_end: `let ctop = max(max(max(c0, c1), max(c2, c3)), max(c4, c5));
  let clow = min(min(min(c0, c1), min(c2, c3)), min(c4, c5));
  let one = vec2<f32>(1.0);
  let cphi = min(select(one, chi / max(ctop, vec2<f32>(1.0e-30)), ctop > chi), select(one, clo / min(clow, vec2<f32>(-1.0e-30)), clow < clo));
  let cbase = cq - 0.5 * CLOCK[0] * cphi * along_c / A.radius;
  put_drops(j, CELL[c].side[0], clamp(cbase + cphi * c0, cq + clo, cq + chi));
  put_drops(j, CELL[c].side[1], clamp(cbase + cphi * c1, cq + clo, cq + chi));
  put_drops(j, CELL[c].side[2], clamp(cbase + cphi * c2, cq + clo, cq + chi));
  put_drops(j, CELL[c].side[3], clamp(cbase + cphi * c3, cq + clo, cq + chi));
  put_drops(j, CELL[c].side[4], clamp(cbase + cphi * c4, cq + clo, cq + chi));
  put_drops(j, CELL[c].side[5], clamp(cbase + cphi * c5, cq + clo, cq + chi));`,
  },
  'air/carry': {
    vapor_bindings: `@group(0) @binding(11) var<storage, read> DROPS: array<vec2<f32>>;
@group(0) @binding(12) var<storage, read> DSIDE: array<vec2<f32>>;
@group(0) @binding(13) var<storage, read_write> DOUT: array<vec2<f32>>;`,
    vapor_start: `let cq = DROPS[q];
  var cd = vec2<f32>(0.0);`,
    vapor_neighbor: 'cd += vf * (DSIDE[upwind(k, e, f.x)] - cq);',
    vapor_end: 'DOUT[q] = cq + w * cd / max(u.x + w * vm, 0.05 * u.x);',
  },
};
/** What air/rise_carry.wgsl does, as part of air/carry.wgsl, after the drops'. */
const RISE_TOO: Slots = {
  vapor_bindings: `@group(0) @binding(14) var<storage, read> RISE: array<vec4<f32>>;
@group(0) @binding(15) var<storage, read> RSIDE: array<vec2<f32>>;
@group(0) @binding(16) var<storage, read_write> MOVED: array<vec4<f32>>;`,
  vapor_start: `let deep = A.first + k + 1u < A.layers;
  let high = RISE[q].xw;
  var low = vec2<f32>(0.0);
  if (deep) { low = RISE[q + A.cells].xw; }
  let over = (A.first + k) % SURFACES;
  let under = (A.first + k + 1u) % SURFACES;
  var rs = vec4<f32>(0.0);`,
  vapor_neighbor: `let own = (f.x >= 0.0) == ((e & 1u) == 0u);
    let there = (A.first + k) * A.cells + select(CELL[c].nbr[j], c, own);
    let half_f = 0.5 * vf;
    rs += vec4<f32>(half_f * (RSIDE[upwind(over, e, f.x)] + (RISE[there].xw - high)), 0.0, 0.0);
    if (deep) { rs += vec4<f32>(0.0, 0.0, half_f * (RSIDE[upwind(under, e, f.x)] + (RISE[there + A.cells].xw - low))); }`,
  vapor_end: 'MOVED[q] = w * rs;',
};
const withToo = (a: Slots, b: Slots): Slots => Object.fromEntries(Object.keys(a).map((k) => [k, `${a[k]}\n${b[k]}`]));

export class AirRun extends GlobeRun {
  /** Do wind, vapor and drops in one pass where the GPU can (a test turns it off). */
  static join = true;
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
  private readonly b: Record<'phi' | 'tops' | 'half' | 'ps' | 'ground' | 'std' | 'cell' | 'sides' | 'side' | 'slope' | 'flux' | 'rates' | 'args' | 'diag' | 'order' | 'mean' | 'drive' | 'driveTable', GPUBuffer>;
  private readonly diagGroups: number;
  /** Moist air: its vapor, now and next, and that at the cells' sides. */
  private readonly wet: { V: GPUBuffer[]; side: GPUBuffer; around: GPUBuffer; uniform: GPUBuffer } | null;
  /** Its wind and vapor are done in one pass. */
  private readonly joined: boolean;
  /** Its clouds and drops too. */
  private readonly joinedDrops: boolean;
  /** And what it carries to the surfaces between the layers. */
  private readonly joinedRise: boolean;
  private wp!: { p: Record<WaterName, Pipe>; parts: { side: GPUBindGroup[]; carry: GPUBindGroup[] }[]; remap: GPUBindGroup[]; copy: GPUBindGroup[]; rate: GPUBindGroup[]; mix: GPUBindGroup[]; column: GPUBindGroup[] };
  /** Its clouds and falling drops, now and next, and those at the cells' sides. */
  private readonly drops: { D: GPUBuffer[]; side: GPUBuffer } | null;
  private dp!: { p: Record<DropsName, Pipe>; parts: { side: GPUBindGroup[]; carry: GPUBindGroup[] }[]; remap: GPUBindGroup[]; copy: GPUBindGroup[]; mix: GPUBindGroup[]; column: GPUBindGroup[] };
  /** Air that may speed up and down: its speeds up and what goes with them (air/rise.wgsl), those at the cells' sides, and what the wind brings. */
  private readonly rise: { R: GPUBuffer; side: GPUBuffer; moved: GPUBuffer } | null;
  private rp!: { p: Record<RisingName, Pipe>; now: GPUBindGroup[]; half: GPUBindGroup; parts: { side: GPUBindGroup[]; carry: GPUBindGroup }[]; solve: GPUBindGroup[]; remap: GPUBindGroup[] };
  private indexed = false;
  private ready = false;
  private p!: Record<PassName, Pipe> & { clock: Pipe; clockPreview: Pipe };
  private g!: Record<'columns' | 'rates' | 'shift' | 'map' | 'diag' | 'section' | 'force' | 'remap' | 'copy' | 'drive', GPUBindGroup[]> & { half: GPUBindGroup; reduce: GPUBindGroup; clock: GPUBindGroup; clockPreview: GPUBindGroup; due: GPUBindGroup; index: GPUBindGroup; parts: { predict: GPUBindGroup[]; flux: GPUBindGroup[]; carry: GPUBindGroup[] }[] };
  /** The air in depth, for the view that marches rays through it. */
  airVolume?: AirVolume;
  sky?: Sky;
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
    const { cellSide } = globeSlots(grid);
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
      f[o + 70] = grid.minSpacing / grid.spacing[c];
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
      su[12 * e + 7] = grid.edgeCell[2 * e];
      su[12 * e + 8] = grid.edgeCell[2 * e + 1];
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
    const drive = driveOf(this.air);
    const driven = drive && driveTable(drive);
    const table_ = driven?.table ?? new Float32Array(4);
    this.b = {
      // (And after them, where the air may speed up and down, two numbers a layer more: air/lean.wgsl.)
      phi: this.buf('potentials', 8 * (N + (this.air.vertical ? 2 * Math.ceil(N / 2) : 0))),
      tops: this.buf('tops', this.air.vertical ? 4 * N : 4),
      half: this.buf('half step', 8 * N),
      ps: this.buf('ground pressure and rain', 8 * cells),
      // (And after the heights the sea's temperature, where the water has a map of it.)
      ground: this.buf('ground', (this.air.moist?.surface ? 8 : 4) * cells),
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
    this.wet = this.air.moist ? { V: [0, 1].map((i) => this.buf(`vapor ${i}`, 4 * N)), side: this.buf('vapor at the sides', 24 * cells * this.count), around: this.buf('around the cells', 72 * cells), uniform: this.buf('water', MOIST_BYTES, GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST) } : null;
    this.drops = this.air.moist?.clouds ? { D: [0, 1].map((i) => this.buf(`clouds and rain ${i}`, 8 * N)), side: this.buf('clouds and rain at the sides', 48 * cells * this.count) } : null;
    this.rise = this.air.vertical ? { R: this.buf('rising air', 16 * N), side: this.buf('rising air at the sides', 48 * cells * (this.count + 1)), moved: this.buf('rising air: carried', 16 * N) } : null;
    this.joined = AirRun.join && !!this.wet && gpu.device.limits.maxStorageBuffersPerShaderStage >= JOINED_BUFFERS;
    this.joinedDrops = this.joined && !!this.drops && gpu.device.limits.maxStorageBuffersPerShaderStage >= JOINED_BUFFERS_DROPS;
    this.joinedRise = this.joinedDrops && !!this.rise && gpu.device.limits.maxStorageBuffersPerShaderStage >= JOINED_BUFFERS_RISE;
  }

  private get driven(): boolean {
    return !!driveOf(this.air);
  }

  static async create(gpu: Gpu, cfg: SimConfig): Promise<AirRun> {
    const start = cfg.problem.globe!.forecast;
    if (start) {
      const stage = 'Fetching the weather';
      setLoadStage(stage);
      await start(cfg.params).prepare((share) => setLoadStage(`${stage}: ${Math.round(100 * share)}%`));
      setLoadStage('Setting up the air');
    }
    return new AirRun(gpu, cfg).begin();
  }

  protected longest(): number {
    return 0.5 / Math.max(Math.abs(this.air.omega), 1e-30);
  }

  /** What a pass of the wind does of the other passes' work. */
  private also(name: string): Slots {
    if (!this.joined) return NOTHING;
    const wet = this.joinedDrops ? withToo(VAPOR_TOO[name], DROPS_TOO[name]) : VAPOR_TOO[name];
    return this.joinedRise && name === 'air/carry' ? withToo(wet, RISE_TOO) : wet;
  }

  async buildHydro(): Promise<void> {
    const { wet, rise, drops } = this;
    const make = (n: string) => this.pass(n, n.startsWith('air/') ? { MOIST: wet ? 1 : 0, VERTICAL: rise ? 1 : 0, CLOUDS: drops ? 1 : 0, SURFACES: this.count + 1 } : undefined, n in VAPOR_TOO ? this.also(n) : undefined);
    const [clocks, pipes, water, rising, falling] = await Promise.all([this.clocks(), Promise.all(PASSES.map(make)), Promise.all((wet ? WATER : []).map(make)), Promise.all((rise ? RISING : []).map(make)), Promise.all((drops ? DROPS : []).map(make))]);
    if (this.destroyed) return;
    this.p = { ...(Object.fromEntries(PASSES.map((n, i) => [n, pipes[i]])) as Record<PassName, Pipe>), clock: clocks[0], clockPreview: clocks[1] };
    const { U, H, b, p } = this;
    const bind = (name: PassName, r: Record<number, GPUBuffer | GPUTextureView>, uniform = this.parts[0].uniform) => bindGroupUsed(this.device, p[name], { 0: uniform, ...r });
    const both = (make: (q: number) => GPUBindGroup) => [0, 1].map(make);
    const [m0, m1, m2] = this.maps();
    const columns = { 3: b.ground, 4: b.std, 5: b.phi, 6: b.ps, 7: b.tops };
    this.g = {
      columns: both((q) => bind('air/columns_now', { 1: U[q], 2: H[q], ...columns })),
      half: bind('air/columns_half', { 1: b.half, ...columns }),
      rates: both((q) => bind('air/rates', { 1: U[q], 2: H[q], 3: b.phi, 4: b.std, 5: b.rates, 6: b.cell })),
      reduce: bindGroupUsed(this.device, p.reduce, { 2: b.rates, 3: this.red }),
      clock: this.clockGroup(p.clock, this.clock),
      clockPreview: this.clockGroup(p.clockPreview, this.clockPreview),
      parts: this.parts.map(({ uniform }) => ({
        predict: both((q) => bind('air/predict', { 1: U[q], 2: H[q], 3: b.phi, 4: this.clock, 5: b.cell, 6: b.side, 7: b.slope, 8: b.half, 9: wet?.V[q] ?? b.half, 10: wet?.side ?? b.half, 11: drops?.D[q] ?? b.half, 12: drops?.side ?? b.half }, uniform)),
        flux: both((q) => bind('air/flux', { 1: b.side, 2: b.slope, 3: b.sides, 4: b.phi, 5: H[q], 6: b.flux }, uniform)),
        carry: both((q) => bind('air/carry', { 1: U[q], 2: H[q], 3: this.clock, 4: b.cell, 5: b.flux, 6: U[1 - q], 7: H[1 - q], 8: wet?.V[q] ?? b.half, 9: wet?.side ?? b.half, 10: wet?.V[1 - q] ?? b.half, 11: drops?.D[q] ?? b.half, 12: drops?.side ?? b.half, 13: drops?.D[1 - q] ?? b.half, 14: rise?.R ?? b.half, 15: rise?.side ?? b.half, 16: rise?.moved ?? b.half }, uniform)),
      })),
      force: both((q) => bind('air/force', { 1: U[q], 2: b.half, 3: b.phi, 4: this.clock, 5: b.cell, 6: U[1 - q] })),
      due: bind('air/due', { 1: this.clock, 2: b.args }),
      // (The half step's buffer is free by then.)
      shift: both((q) => bind('air/shift', { 1: U[q], 2: b.std, 3: b.half })),
      remap: both((q) => bind('air/remap', { 1: U[q], 2: H[q], 3: b.half, 4: U[1 - q], 5: H[1 - q] })),
      copy: both((q) => bind('air/copy', { 1: U[q], 2: H[q], 3: U[1 - q], 4: H[1 - q] })),
      drive: both((q) => bind('air/drive', { 1: U[q], 2: H[q], 3: this.clock, 4: b.cell, 5: b.driveTable, 6: b.drive })),
      map: both((q) => bind('air/map', { 1: U[q], 2: H[q], 3: b.phi, 4: b.std, 5: b.cell, 6: this.index, 7: b.ps, 8: m0, 9: m1, 10: m2, 11: wet?.V[q] ?? H[q] })),
      diag: both((q) => bind('air/diag', { 1: U[q], 2: H[q], 3: b.phi, 4: b.std, 5: b.cell, 6: b.ps, 7: b.diag, 8: b.ground })),
      section: both((q) => bind('air/section', { 1: U[q], 2: H[q], 3: b.phi, 4: b.std, 5: b.cell, 6: b.order, 7: b.mean, 8: wet?.V[q] ?? H[q] })),
      index: bind('air/index', { 1: this.globeFind, 2: this.index }),
    };
    if (wet) {
      const { V, side } = wet;
      const w = Object.fromEntries(WATER.map((n, i) => [n, water[i]])) as Record<WaterName, Pipe>;
      const group = (name: WaterName, r: Record<number, GPUBuffer>, uniform = this.parts[0].uniform) => bindGroupUsed(this.device, w[name], { 0: uniform, ...r });
      this.wp = {
        p: w,
        parts: this.parts.map(({ uniform }) => ({
          side: both((q) => group('air/vapor_side', { 1: U[q], 2: V[q], 3: this.clock, 4: b.cell, 5: side }, uniform)),
          carry: both((q) => group('air/vapor_carry', { 1: U[q], 2: V[q], 3: this.clock, 4: b.cell, 5: b.flux, 6: side, 7: V[1 - q] }, uniform)),
        })),
        remap: both((q) => group('air/vapor_remap', { 1: U[q], 2: V[q], 3: b.half, 4: V[1 - q] })),
        copy: both((q) => group('air/vapor_copy', { 1: V[q], 2: V[1 - q] })),
        // (The half step's buffer is free by then here too.)
        rate: both((q) => group('air/mix_rate', { 1: U[q], 2: this.clock, 3: wet.around, 4: b.cell, 5: b.half, 6: wet.uniform })),
        mix: both((q) => group('air/mix', { 1: U[q], 2: H[q], 3: V[q], 4: wet.around, 5: b.half, 6: U[1 - q], 7: H[1 - q], 8: V[1 - q] })),
        column: both((q) => group('air/moist', { 1: U[q], 2: H[q], 3: V[q], 4: this.clock, 5: b.cell, 6: b.ps, 7: b.half, 8: b.ground, 9: wet.uniform })),
      };
    }
    if (drops) {
      const { D, side } = drops;
      const r = Object.fromEntries(DROPS.map((n, i) => [n, falling[i]])) as Record<DropsName, Pipe>;
      const group = (name: DropsName, r_: Record<number, GPUBuffer>, uniform = this.parts[0].uniform) => bindGroupUsed(this.device, r[name], { 0: uniform, ...r_ });
      this.dp = {
        p: r,
        parts: this.parts.map(({ uniform }) => ({
          side: both((q) => group('air/drops_side', { 1: U[q], 2: D[q], 3: this.clock, 4: b.cell, 5: side }, uniform)),
          carry: both((q) => group('air/drops_carry', { 1: U[q], 2: D[q], 3: this.clock, 4: b.cell, 5: b.flux, 6: side, 7: D[1 - q] }, uniform)),
        })),
        remap: both((q) => group('air/drops_remap', { 1: U[q], 2: D[q], 3: b.half, 4: D[1 - q] })),
        copy: both((q) => group('air/drops_copy', { 1: D[q], 2: D[1 - q] })),
        mix: both((q) => group('air/drops_mix', { 1: U[q], 2: D[q], 3: wet!.around, 4: b.half, 5: D[1 - q] })),
        column: both((q) => group('air/drops', { 1: U[q], 2: H[q], 3: wet!.V[q], 4: D[q], 5: this.clock, 6: b.ps, 7: wet!.uniform })),
      };
    }
    if (rise) {
      const { R, side, moved } = rise;
      const r = Object.fromEntries(RISING.map((n, i) => [n, rising[i]])) as Record<RisingName, Pipe>;
      const group = (name: RisingName, r_: Record<number, GPUBuffer>, uniform = this.parts[0].uniform) => bindGroupUsed(this.device, r[name], { 0: uniform, ...r_ });
      const stand = { 3: b.tops, 4: b.std, 5: b.phi, 6: R };
      this.rp = {
        p: r,
        now: both((q) => group('air/rise_stand_now', { 1: U[q], 2: H[q], ...stand, 7: drops?.D[q] ?? b.std })),
        half: group('air/rise_stand_half', { 1: b.half, ...stand }),
        parts: this.parts.map(({ uniform }) => ({
          side: both((q) => group('air/rise_side', { 1: U[q], 2: R, 3: this.clock, 4: b.cell, 5: side }, uniform)),
          carry: group('air/rise_carry', { 1: R, 2: this.clock, 3: b.cell, 4: b.flux, 5: side, 6: moved }, uniform),
        })),
        // (Of the new state.)
        solve: both((q) => group('air/rise_solve', { 1: U[q], 2: H[q], 3: b.tops, 4: b.std, 5: b.phi, 6: R, 7: this.clock, 8: moved })),
        remap: both((q) => group('air/rise_remap', { 1: U[q], 2: b.half, 3: R })),
      };
    }
    this.airVolume = new AirVolume({ device: this.device, n: this.grid.n, cells: this.grid.cells, uniform: this.parts[0].uniform, find: this.globeFind, U, H, V: wet?.V, phi: b.phi, std: b.std, cell: b.cell, pipes: { lift: p['air/lift'], spread: p['air/spread'], volume: p['air/volume'] } }, this.topOfView() / this.radiusKm());
    if (wet) this.sky = new Sky({ device: this.device, n: this.grid.n, cells: this.grid.cells, uniform: this.parts[0].uniform, find: this.globeFind, U, H, V: wet.V, ps: b.ps, cell: b.cell, map: [this.displayDims[0], this.displayDims[1]], speed: this.air.speed, ratio: this.air.moist!.R / VAPOR.R, spread: p['air/spread'] });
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

  /** The highest ground (its potential), 0 where all of it is level. */
  private highest = 0;
  protected heights() {
    return this.highest > 0 ? { buffer: this.b.ground, first: 0, highest: this.highest, shore: SHORE * this.air.gravity } : null;
  }
  protected starStill(): boolean {
    return this.air.drive?.pattern === 'locked';
  }
  get omega(): number {
    return this.air.omega;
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
    this.highest = 0;
    for (const b of m.ground) if (b > this.highest) this.highest = b;
    this.cur = 0;
    d.queue.writeBuffer(this.U[0], 0, Float32Array.from(m.u));
    d.queue.writeBuffer(this.H[0], 0, Float32Array.from(m.h));
    if (air.moist && this.wet) {
      d.queue.writeBuffer(this.wet.V[0], 0, Float32Array.from(vaporStart(grid, air)));
      d.queue.writeBuffer(this.wet.uniform, 0, moistUniform(air.moist, air));
      if (air.moist.surface) d.queue.writeBuffer(this.b.ground, 4 * grid.cells, surfaceTable(air.moist, grid));
      d.queue.writeBuffer(this.wet.around, 0, aroundTable(grid, m.ground, air));
      d.queue.writeBuffer(this.b.ps, 0, new Float32Array(2 * grid.cells));
    }
    if (this.drops) d.queue.writeBuffer(this.drops.D[0], 0, Float32Array.from(dropsStart(grid, air)));
    if (this.rise) d.queue.writeBuffer(this.rise.R, 0, new Float32Array(4 * grid.cells * K));
    this.loadSaved();
    const drive = driveOf(air);
    if (drive) d.queue.writeBuffer(this.b.drive, 0, driveTable(drive).uniform);
    this.writeUniforms();
    this.resetClock();
    this.drawMap();
  }

  /** The saved cells over the setup's, whose standard levels the run keeps. */
  private loadSaved() {
    const saved = this.savedRows();
    if (!saved) return;
    const N = this.grid.cells;
    const d = this.device;
    const u = new Float32Array(4 * N);
    for (let k = 0; k < this.air.layers; k++) {
      const rows = AIR_ROWS.map((r) => saved(`${r}.${k}`));
      for (let c = 0; c < N; c++) for (let i = 0; i < 4; i++) u[4 * c + i] = rows[i][c];
      d.queue.writeBuffer(this.U[0], 16 * N * k, u);
      d.queue.writeBuffer(this.H[0], 4 * N * k, rows[4] as Float32Array<ArrayBuffer>);
      if (this.wet) d.queue.writeBuffer(this.wet.V[0], 4 * N * k, saved(`vapor.${k}`) as Float32Array<ArrayBuffer>);
      // (A file of air whose rain fell at once has no clouds: they form anew.)
      if (this.drops && this.cfg.restart!.globe!.info.rows.includes('cloud.0')) {
        const pair = [saved(`cloud.${k}`), saved(`falling.${k}`)];
        d.queue.writeBuffer(this.drops.D[0], 8 * N * k, Float32Array.from({ length: 2 * N }, (_, i) => pair[i & 1][i >> 1]));
      }
      // (A file of air in balance has no speeds up: it goes on from rest.)
      if (this.rise && this.cfg.restart!.globe!.info.rows.includes('rise.0')) {
        const [w, zeta] = [saved(`rise.${k}`), saved(`zeta.${k}`)];
        d.queue.writeBuffer(this.rise.R, 16 * N * k, Float32Array.from({ length: 4 * N }, (_, i) => (i % 4 === 0 ? w[i >> 2] : i % 4 === 1 ? zeta[i >> 2] : 0)));
      }
    }
    if (this.wet) d.queue.writeBuffer(this.b.ps, 4 * N, saved('rain') as Float32Array<ArrayBuffer>);
  }
  protected async cellRows() {
    const N = this.grid.cells;
    const K = this.air.layers;
    const { u, h } = await this.readState();
    const wet = await this.readWater();
    const rise = await this.readRise();
    const drops = wet?.drops;
    const each = 5 + (wet ? 1 : 0) + (drops ? 2 : 0) + (rise ? 2 : 0);
    const cells = new Float32Array((each * K + (wet ? 1 : 0)) * N);
    const rows: string[] = [];
    for (let k = 0; k < K; k++) {
      const at = each * k * N;
      for (let c = 0; c < N; c++) for (let i = 0; i < 4; i++) cells[at + i * N + c] = u[4 * (k * N + c) + i];
      cells.set(h.subarray(k * N, (k + 1) * N), at + 4 * N);
      if (wet) cells.set(wet.q.subarray(k * N, (k + 1) * N), at + 5 * N);
      if (drops) for (let c = 0; c < N; c++) for (const i of [0, 1]) cells[at + (6 + i) * N + c] = drops[2 * (k * N + c) + i];
      if (rise) [rise.w, rise.zeta].forEach((x, i) => cells.set(x.subarray(k * N, (k + 1) * N), at + (each - 2 + i) * N));
      rows.push(...AIR_ROWS.map((r) => `${r}.${k}`), ...(wet ? [`vapor.${k}`] : []), ...(drops ? [`cloud.${k}`, `falling.${k}`] : []), ...(rise ? [`rise.${k}`, `zeta.${k}`] : []));
    }
    if (wet) {
      cells.set(wet.rain, each * K * N);
      rows.push('rain');
    }
    return { layers: K, rows, cells };
  }

  private writeUniforms() {
    const { grid, air, level } = this;
    let first = 0;
    for (const part of this.parts) {
      const b = new ArrayBuffer(UNIFORM);
      new Uint32Array(b, 0, 8).set([grid.cells, grid.edges, air.layers, WG * 65535, first, part.count, remapEvery(air), AIR_BANDS]);
      // (Ertel's potential vorticity, g (f + zeta) d theta / dp, from a rate per day, p in units of 1e5 Pa and
      // cp theta: in units of 1e-6 K m^2 / (kg s). Gravity in m/s^2 is its potential a meter over a speed squared.)
      new Float32Array(b, 32, 8).set([air.radius, air.omega, air.kappa, air.wave, air.cp, air.gravity * 1000, ((air.gravity / air.speed ** 2) * 1e6) / (86400 * 1e5 * air.cp), riseGravity(air)]);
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
  private water(pass: GPUComputePassEncoder, name: WaterName, group: GPUBindGroup, items: number) {
    pass.setPipeline(this.wp.p[name]);
    pass.setBindGroup(0, group);
    pass.dispatchWorkgroups(...groups(items));
  }
  private falling(pass: GPUComputePassEncoder, name: DropsName, group: GPUBindGroup, items: number) {
    pass.setPipeline(this.dp.p[name]);
    pass.setBindGroup(0, group);
    pass.dispatchWorkgroups(...groups(items));
  }
  private rising(pass: GPUComputePassEncoder, name: RisingName, group: GPUBindGroup, items: number) {
    pass.setPipeline(this.rp.p[name]);
    pass.setBindGroup(0, group);
    pass.dispatchWorkgroups(...groups(items));
  }
  private encodeColumns(pass: GPUComputePassEncoder) {
    this.run(pass, 'air/columns_now', this.g.columns[this.cur], this.grid.cells);
    if (this.rise) this.rising(pass, 'air/rise_stand_now', this.rp.now[this.cur], this.grid.cells);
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
        if (this.rise) this.rising(pass, 'air/rise_side', this.rp.parts[j].side[q], grid.cells * (part.count + (j ? 0 : 1)));
        this.run(pass, 'air/carry', g.parts[j].carry[q], grid.cells * part.count);
        if (this.wet && !this.joined) {
          this.water(pass, 'air/vapor_side', this.wp.parts[j].side[q], grid.cells * part.count);
          this.water(pass, 'air/vapor_carry', this.wp.parts[j].carry[q], grid.cells * part.count);
        }
        if (this.drops && !this.joinedDrops) {
          this.falling(pass, 'air/drops_side', this.dp.parts[j].side[q], grid.cells * part.count);
          this.falling(pass, 'air/drops_carry', this.dp.parts[j].carry[q], grid.cells * part.count);
        }
        if (this.rise && !this.joinedRise) this.rising(pass, 'air/rise_carry', this.rp.parts[j].carry, grid.cells * part.count);
      });
      if (this.rise) {
        this.run(pass, 'air/columns_now', g.columns[1 - q], grid.cells);
        this.rising(pass, 'air/rise_solve', this.rp.solve[1 - q], grid.cells);
      }
      this.run(pass, 'air/columns_half', g.half, grid.cells);
      if (this.rise) this.rising(pass, 'air/rise_stand_half', this.rp.half, grid.cells);
      this.run(pass, 'air/force', g.force[q], N);
      // The hand-over, where it is due: into the old state's buffers, and back.
      this.run(pass, 'air/due', g.due, 1);
      const turn = (name: PassName | WaterName | RisingName | DropsName, group: GPUBindGroup, at: number) => {
        pass.setPipeline(({ ...this.p, ...this.wp?.p, ...this.rp?.p, ...this.dp?.p } as Record<string, Pipe>)[name]);
        pass.setBindGroup(0, group);
        pass.dispatchWorkgroupsIndirect(this.b.args, at);
      };
      turn('air/shift', g.shift[1 - q], 0);
      if (this.rise) turn('air/rise_remap', this.rp.remap[1 - q], 0);
      turn('air/remap', g.remap[1 - q], 12);
      if (this.wet) turn('air/vapor_remap', this.wp.remap[1 - q], 12);
      if (this.drops) turn('air/drops_remap', this.dp.remap[1 - q], 12);
      turn('air/copy', g.copy[q], 12);
      if (this.wet) turn('air/vapor_copy', this.wp.copy[q], 12);
      if (this.drops) turn('air/drops_copy', this.dp.copy[q], 12);
      if (this.driven) this.run(pass, 'air/drive', g.drive[1 - q], grid.cells);
      this.cur = 1 - q;
      if (this.wet) {
        // The sideways mixing leaves the new state where the old one was.
        if (air.moist!.sideways > 0) {
          this.water(pass, 'air/mix_rate', this.wp.rate[1 - q], N);
          this.water(pass, 'air/mix', this.wp.mix[1 - q], N);
          if (this.drops) this.falling(pass, 'air/drops_mix', this.dp.mix[1 - q], N);
          this.cur = q;
        }
        if (this.drops) this.falling(pass, 'air/drops', this.dp.column[this.cur], grid.cells);
        this.water(pass, 'air/moist', this.wp.column[this.cur], grid.cells);
      }
    }
    if (count > 0 && !this.unseen) this.encodeMap(pass);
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

  /** Air that may speed up and down: at the top of each layer from the top, its speed up and zeta (src/reference/rise.ts), two numbers a cell. */
  async readRise(): Promise<{ w: Float32Array; zeta: Float32Array } | null> {
    if (!this.rise) return null;
    const r = await this.readBuffer(this.rise.R);
    return { w: r.filter((_, i) => i % 4 === 0), zeta: r.filter((_, i) => i % 4 === 1) };
  }

  /** Moist air: the share of vapor, layer by layer from the top, the rain on each cell, mm a day, and the shares of cloud and falling drops, two numbers a cell, where it has them. */
  async readWater(): Promise<{ q: Float32Array; rain: Float32Array; drops?: Float32Array } | null> {
    if (!this.wet) return null;
    const [q, ps, drops] = await Promise.all([this.readBuffer(this.wet.V[this.cur]), this.readBuffer(this.b.ps), this.drops ? this.readBuffer(this.drops.D[this.cur]) : undefined]);
    return { q, rain: ps.slice(this.grid.cells), drops };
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
    const [lon, lat] = this.texelAt(f).map((x, i) => (2 - i) * Math.PI * ((x + 0.5) / this.displayDims[i] - 0.5));
    const c = globeCellAt(grid.n, zoomed(this.globeZoom, [Math.cos(lat) * Math.cos(lon), Math.cos(lat) * Math.sin(lon), Math.sin(lat)]), this.globeZoom);
    const K = air.layers;
    const a = new Float32Array(await readBack(this.device, 24 * K, (enc, out) => {
      for (let k = 0; k < K; k++) {
        enc.copyBufferToBuffer(this.U[this.cur], 16 * (grid.cells * k + c), out, 16 * k, 16);
        enc.copyBufferToBuffer(this.H[this.cur], 4 * (grid.cells * k + c), out, 16 * K + 4 * k, 4);
        if (this.wet) enc.copyBufferToBuffer(this.wet.V[this.cur], 4 * (grid.cells * k + c), out, 20 * K + 4 * k, 4);
      }
    }));
    return airColumn(air, grid.center.subarray(3 * c, 3 * c + 3), a.subarray(0, 4 * K), a.subarray(4 * K, 5 * K), this.wet ? a.subarray(5 * K) : undefined);
  }

  protected diagnosticsFrom(a: Float32Array): Diagnostics {
    const { s, m, all } = this.tally(a, DIAG_REC);
    const none: [number, number] = [0, 0];
    const ground: [number, number] = [1 - m[0], 1 + m[1]];
    const temperature: [number, number] = [-m[4], m[5]];
    return {
      ...all,
      globe: { angularMomentum: s[3], enstrophy: s[4], maxWind: m[2], vorticity: [-m[6], m[7]], potentialVorticity: none, air: { ground, temperature } },
      machRms: Math.sqrt(s[5] / Math.max(s[0], 1e-30)),
      // In FIELDS' order: the ground's pressure, temperature, dye (none), pressure (none), wind speed.
      ranges: [ground, temperature, none, none, [0, m[2]]],
    };
  }

  async probe(f: [number, number, number]): Promise<CellProbe | null> {
    const [{ at, u: [u1, u2, u3], lon, lat }, column] = await Promise.all([this.probeTexel(f), this.readColumn(f)]);
    return { pos: [lon, lat, 0], index: [at[0], at[1]], dx: this.dx, u1: [...u1], u2: [...u2], globe: { lon, lat, vorticity: u3[0], potentialVorticity: u3[1], divergence: u3[2], air: { temperature: u2[0], level: u2[1], by: this.level.by, ...(this.wet ? { vapor: u2[2], rain: u3[3] - 2 } : {}), column: column ?? undefined } } };
  }

  status(): string {
    return `${this.air.layers} layers of hexagons on a globe`;
  }

  protected own(): GPUBuffer[] {
    return [...this.U, ...this.H, ...Object.values(this.b), ...(this.rise ? Object.values(this.rise) : []), ...(this.drops ? [...this.drops.D, this.drops.side] : []), ...(this.wet ? [...this.wet.V, this.wet.side, this.wet.around, this.wet.uniform] : []), ...this.parts.map((p) => p.uniform)];
  }

  destroy() {
    super.destroy();
    this.airVolume?.destroy();
    this.sky?.destroy();
  }

  /** (The tools add fluid to one layer: none here yet.) */
  encodeBrush() {}
}

/** A column's layers from its cell's state: mass and momentum, four a layer from the top, heat, and moist air's vapor. */
export function airColumn(air: AirSpec, r: ArrayLike<number>, u: ArrayLike<number>, h: ArrayLike<number>, q?: ArrayLike<number>): AirColumn {
  const K = air.layers;
  const [x, y, z] = [r[0], r[1], r[2]];
  const rc = Math.max(Math.hypot(x, y), 1e-9);
  const out: AirColumn = { lon: (Math.atan2(y, x) * 180) / Math.PI, lat: (Math.asin(Math.max(-1, Math.min(1, z))) * 180) / Math.PI, pressure: [], height: [], temperature: [], east: [], north: [], ...(q ? { vapor: Array.from({ length: K }, (_, k) => 1000 * q[k]) } : {}) };
  let p = 0;
  const pi: [number, number, number][] = [];
  for (let k = 0; k < K; k++) {
    const d = u[4 * k];
    const m = meanExner(p, p + d, air.kappa);
    pi.push([p ** air.kappa, m, (p + d) ** air.kappa]);
    out.pressure.push(1000 * (p + 0.5 * d));
    out.temperature.push((h[k] * m) / air.cp / (1 + 0.608 * (q?.[k] ?? 0)));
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
