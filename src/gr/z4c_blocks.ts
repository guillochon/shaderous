// An evolving metric on refined blocks, in vacuum (plans/evolving-metric.md stage 3): the
// equations and the Runge-Kutta step of gr/z4c.ts on the leaves of a tree of 16^3-cell blocks
// (gr/z4c_mesh.ts), every block stepped with the finest one's timestep. Before each rate the
// leaves' cells are written out with two ghost layers (gr/z4c_blocks.wgsl says where a ghost
// comes from), so the generated arithmetic of a cell is the uniform grid's unchanged.
//
// Memory: four sets of six textures of 16^3 texels a block (a fifth with per-block timesteps),
// 384 bytes a cell (480). The textures with ghost layers, and the ghost columns', hold a few
// layers of the atlas's slots at a time (`window`), not every block: a rate is formed window by
// window, each one's ghost cells filled and then read.
import type { PassProfile } from './profile';
import { bindGroup, bindGroupUsed, computePipeline, readTexture, tex3d, writeTexture } from '../gpu/device';
import { MAX, MIN, Reducer, SUM } from '../gpu/reduce';
import { assemble, matterSlot, METRIC_BINS_CONTROL, METRIC_MATTER_BINDING, metricSource, metricSpan } from '../gpu/shaders';
import { AL, BX, CHI, DEFAULTS, KH, NF, TH, type Data, type Edge, type Params } from '../reference/z4c';
import type { MetricNorms } from './z4c';
import { fieldsAbout, type MetricAbout } from './about';
import { fold } from './z4c_holes';
import { BLOCK, fieldsOnLeaves, sameMesh, type BlockLayout, type MetricMesh } from './z4c_mesh';

const TEX = 6;
/**
 * A face of the box. 'halfturn' (a low face of x or y): the space past it is the box turned by
 * half a turn about the line parallel to z through the middle of that face, so two equal holes
 * in orbit about that line are one hole in half the space (gr/z4c_blocks.wgsl mb_src).
 */
export type BlockEdge = Edge | 'halfturn';
const EDGE: Record<BlockEdge, number> = { periodic: 0, mirror: 1, outgoing: 2, halfturn: 3 };
/** Bytes of the mesh's parameters (gr/z4c_blocks.wgsl Z4cBlocks). */
const UNIFORM = 112;
/** Blocks whose ghost cells are held at a time, about (whole layers of the atlas). */
const WINDOW_BLOCKS = 128;

export interface BlocksConfig {
  /** The root level's cell. */
  dx0: number;
  /** The coordinates of the box's low corner. */
  origin: [number, number, number];
  /** The faces x-, x+, y-, y+, z-, z+. */
  edges: [BlockEdge, BlockEdge, BlockEdge, BlockEdge, BlockEdge, BlockEdge];
  params?: Partial<Params>;
  /** The most blocks the textures hold. */
  capacity: number;
  /** Layers of the atlas's slots whose ghost cells are held at a time (about 128 blocks' worth unless given). */
  window?: number;
  /** The cells along a block's side: a multiple of 4, at least 8. 16 unless given (a convergence study changes it and keeps the tree). */
  block?: number;
  /** With gas (plans/evolving-metric.md stage 5): the rates and the constraints take what it weighs from `matter`. */
  matter?: boolean;
  /** Ghost cells under a coarser leaf formed the direct way, from 6^3 coarse cells each (gr/z4c_blocks_pro.wgsl says how otherwise): to compare with, and the default with gas. */
  directGhosts?: boolean;
}

/** The gas's mesh as a metric beside it reads it (amr/amr_sim.ts meshTables). */
export interface GasMesh {
  blockTable: GPUBuffer;
  leafIndex: GPUTexture;
  slotsPerSide: number;
  roots: number;
  levels: number;
}

type TexSet = GPUTexture[];

/** One mesh's tables on the GPU. */
interface Tables {
  leaf: GPUBuffer;
  nodes: GPUBuffer;
  /** The parameters, with the ghosted textures starting at layer 0. */
  uniform: GPUBuffer;
  /** The same for each window of the atlas's layers: window k starts at layer k * window. */
  windows: GPUBuffer[];
}

/** The ghost columns' sheets (gr/z4c_blocks_pro.wgsl): 12 a leaf, each block / 2 + 12 columns a side. */
const PRO_D = 12;

export class MetricBlocks {
  readonly params: Params;
  t = 0;
  steps = 0;
  static readonly bytesPerCell = 4 * TEX * 16;
  /**
   * The GPU memory of a metric of `capacity` blocks, in bytes: the state's sets (a fifth with
   * per-block timesteps) and the window's textures.
   */
  static bytes(capacity: number, bins: boolean, block = BLOCK, window?: number): number {
    const A = Math.ceil(Math.cbrt(capacity));
    const Lz = Math.ceil(capacity / A ** 2);
    const win = Math.min(Lz, window ?? Math.max(1, Math.round(WINDOW_BLOCKS / A ** 2)));
    return TEX * 16 * A * A * ((bins ? 5 : 4) * Lz * block ** 3 + win * ((block + 4) ** 3 + PRO_D * (block / 2 + 12) ** 2));
  }
  /** The cells along a block's side, and with its ghost layers. */
  readonly block: number;
  private readonly pad: number;
  mesh!: MetricMesh;

  private sets: TexSet[] = [];
  private ghosted!: TexSet;
  private tables: Tables[] = [];
  private now = 0; // which of the two tables holds the mesh
  private moveUniform!: GPUBuffer;
  private sumUniform!: GPUBuffer;
  private sums: GPUBuffer[] = [];
  private fill!: GPUComputePipeline;
  /** Ghost cells under a coarser leaf in two steps (gr/z4c_blocks_pro.wgsl): the first step's sums, and the two passes. */
  private scratch!: TexSet;
  private prolong!: GPUComputePipeline;
  private finish!: GPUComputePipeline;
  private move!: GPUComputePipeline;
  private rhs!: GPUComputePipeline;
  private combine!: GPUComputePipeline;
  private reducer!: Reducer;
  private prober!: GPUComputePipeline;
  private weylPass!: GPUComputePipeline;
  private groups = new Map<string, GPUBindGroup>();
  private dt = NaN;
  private rMin = 0;
  private order = [0, 1, 2, 3];
  /** While set, step() and stepBins() record each dispatch as a timed pass of its own (gr/profile.ts). */
  profile: PassProfile | null = null;
  /** The name of the next dispatch for the profile, and the texels it covers. */
  private tag(label: string, span: [number, number, number]) {
    this.profile?.tag(label, 64 * span[0] * span[1] * span[2]);
  }
  /** With `cfg.matter`: (rho, S_i), (S_xx, S_xy, S_xz, S_yy), (S_yz, S_zz) of every leaf's cells, laid out as the state. */
  matter: GPUTexture[] = [];
  /** Called before each rate is formed, and before the constraints are, with the set it is formed from: fills `matter`. */
  onRate?: (pass: GPUComputePassEncoder, set: number) => void;
  /** Slots along x and y of the atlas, and layers of slots along z. */
  private readonly atlas: number;
  private readonly layers: number;
  /** Layers of slots the ghosted textures and the ghost columns' hold. */
  readonly window: number;

  private constructor(private readonly device: GPUDevice, readonly cfg: BlocksConfig) {
    this.params = { ...DEFAULTS, ...cfg.params, order: 4, upwind: 0, koOrder: 4 };
    this.atlas = Math.ceil(Math.cbrt(cfg.capacity));
    this.layers = Math.ceil(cfg.capacity / this.atlas ** 2);
    this.window = Math.min(this.layers, Math.max(1, cfg.window ?? Math.round(WINDOW_BLOCKS / this.atlas ** 2)));
    const turn = cfg.edges.map((e, q) => (e === 'halfturn' ? q : -1)).filter((q) => q >= 0);
    if (turn.length > 1 || (turn.length === 1 && turn[0] !== 0 && turn[0] !== 2)) throw new Error("MetricBlocks: one face is a half turn at most, the low face of x or of y");
    if (turn.length === 1 && cfg.edges[turn[0] === 0 ? 2 : 0] === 'periodic') throw new Error('MetricBlocks: with a half turn the other axis of its plane is not periodic');
    if (turn.length === 1 && cfg.matter) throw new Error('MetricBlocks: a half turn is for vacuum');
    this.block = cfg.block ?? BLOCK;
    if (this.block % 4 !== 0 || this.block < 8) throw new Error('A block of the metric has a multiple of 4 cells a side, at least 8.');
    this.pad = this.block + 4;
  }

  static async create(device: GPUDevice, cfg: BlocksConfig, mesh: MetricMesh): Promise<MetricBlocks> {
    // With gas the ghost cells are formed the direct way: in two steps the moving star of
    // nr-star-moving went non-finite at t = 70 (it runs to 200 the direct way; the star at rest
    // and every vacuum test pass either way). Not understood (plans/evolving-metric.md).
    cfg = { ...cfg, directGhosts: cfg.directGhosts ?? !!cfg.matter };
    if (device.limits.maxStorageTexturesPerShaderStage < TEX) throw new Error(`An evolving metric writes ${TEX} textures in a pass; this GPU allows ${device.limits.maxStorageTexturesPerShaderStage}.`);
    const m = new MetricBlocks(device, cfg);
    const { atlas: A, layers: Lz, block: BLOCK, pad: PAD, window: WIN } = m;
    const capacity = A * A * Lz;
    const slots = { metric_block: `const BS = ${BLOCK};
const PADW = ${PAD};
`, metric_matter: matterSlot(!!cfg.matter) };
    m.slots = slots;
    for (let s = 0; s < 4; s++) m.sets.push(Array.from({ length: TEX }, (_, q) => tex3d(device, A * BLOCK, 'rgba32float', `metric blocks set ${s} texture ${q}`, Lz * BLOCK, A * BLOCK)));
    m.ghosted = Array.from({ length: TEX }, (_, q) => tex3d(device, A * PAD, 'rgba32float', `metric blocks with ghosts, texture ${q}`, WIN * PAD, A * PAD));
    m.scratch = Array.from({ length: TEX }, (_, q) => tex3d(device, A * (BLOCK / 2 + 12), 'rgba32float', `metric blocks ghost columns, texture ${q}`, WIN * PRO_D, A * (BLOCK / 2 + 12)));
    if (cfg.matter) m.matter = [0, 1, 2].map((q) => tex3d(device, A * BLOCK, 'rgba32float', `metric blocks matter ${q}`, Lz * BLOCK, A * BLOCK));
    const matterViews = m.matterViews();
    const buffer = (label: string, size: number, usage: number) => device.createBuffer({ label, size, usage: usage | GPUBufferUsage.COPY_DST });
    for (let q = 0; q < 2; q++) {
      m.tables.push({
        leaf: buffer(`metric leaves ${q}`, 16 * capacity, GPUBufferUsage.STORAGE),
        // Root blocks, and eight entries for each split block: fewer split blocks than leaves.
        nodes: buffer(`metric tree ${q}`, 4 * (mesh.root[0] * mesh.root[1] * mesh.root[2] + 8 * capacity), GPUBufferUsage.STORAGE),
        uniform: buffer(`metric blocks parameters ${q}`, UNIFORM, GPUBufferUsage.UNIFORM),
        windows: Array.from({ length: Math.ceil(Lz / WIN) }, (_, k) => buffer(`metric blocks parameters ${q}, window ${k}`, UNIFORM, GPUBufferUsage.UNIFORM)),
      });
    }
    m.moveUniform = buffer('metric blocks parameters (re-mesh)', UNIFORM, GPUBufferUsage.UNIFORM);
    m.sumUniform = buffer('metric blocks parameters (sums)', 96, GPUBufferUsage.UNIFORM);
    for (let q = 0; q < 6; q++) m.sums.push(buffer(`metric blocks sum ${q}`, 16, GPUBufferUsage.UNIFORM));
    device.queue.writeBuffer(m.sums[5], 0, new Float32Array([0]));
    device.queue.writeBuffer(m.sums[5], 4, new Uint32Array([1]));
    {
      // The sums run over the whole atlas as one grid (gr/z4c_combine.wgsl, the uniform grid's).
      const b = new ArrayBuffer(96);
      new Int32Array(b).set([A * BLOCK, A * BLOCK, Lz * BLOCK], 0);
      new Float32Array(b)[17] = m.params.z4;
      device.queue.writeBuffer(m.sumUniform, 0, b);
    }
    m.writeMesh(mesh, 0);
    const fill = computePipeline(device, assemble('gr/z4c_blocks_fill.wgsl', slots), 'metric blocks ghosts', { GHOSTS: 2, TWO_STEP: cfg.directGhosts ? 0 : 1 });
    const move = computePipeline(device, assemble('gr/z4c_blocks_fill.wgsl', slots), 'metric blocks re-mesh', { GHOSTS: 0, TWO_STEP: 0 });
    const prolong = computePipeline(device, assemble('gr/z4c_blocks_prolong.wgsl', slots), 'metric blocks ghost columns');
    const finish = computePipeline(device, assemble('gr/z4c_blocks_finish.wgsl', slots), 'metric blocks ghosts from columns');
    const rhs = computePipeline(device, assemble('gr/z4c_blocks_rhs.wgsl', slots), 'metric blocks rate');
    const combine = computePipeline(device, assemble('gr/z4c_combine.wgsl'), 'metric sum');
    const views = Object.fromEntries(m.ghosted.map((t, q) => [1 + q, t.createView()]));
    // (The norms are summed a window at a time: variant table * windows + window.)
    const reducer = Reducer.create(
      device, [A * BLOCK, A * BLOCK, WIN * BLOCK], [SUM, SUM, SUM, SUM, SUM, SUM, SUM, SUM, SUM, MIN, MAX], 'gr/z4c_blocks_norms.wgsl', slots,
      m.tables.flatMap((t) => t.windows.map((u) => ({ 0: u, ...views, 7: t.leaf, ...matterViews }))), 'metric blocks norms',
    );
    const prober = computePipeline(device, assemble('gr/z4c_blocks_probe.wgsl', slots), 'metric blocks probe');
    const weyl = computePipeline(device, assemble('gr/z4c_blocks_weyl.wgsl', slots), 'metric blocks Weyl tensor');
    [m.fill, m.move, m.rhs, m.combine, m.reducer, m.prober, m.weylPass, m.prolong, m.finish] = await Promise.all([fill, move, rhs, combine, reducer, prober, weyl, prolong, finish]);
    return m;
  }

  private slots!: Record<string, string>;
  private matterViews(): Record<number, GPUTextureView> {
    return Object.fromEntries(this.matter.map((t, q) => [METRIC_MATTER_BINDING + q, t.createView()]));
  }

  private uniformData(mesh: MetricMesh, destCount: number, layer0 = 0): ArrayBuffer {
    const { cfg, params: p } = this;
    const b = new ArrayBuffer(UNIFORM);
    const i = new Int32Array(b);
    const f = new Float32Array(b);
    i.set(mesh.root, 0);
    i[3] = mesh.leaves.length;
    i.set([EDGE[cfg.edges[0]], EDGE[cfg.edges[2]], EDGE[cfg.edges[4]]], 4);
    i[7] = this.atlas;
    i.set([EDGE[cfg.edges[1]], EDGE[cfg.edges[3]], EDGE[cfg.edges[5]]], 8);
    i[11] = destCount;
    f.set(cfg.origin, 12);
    f[15] = cfg.dx0;
    f.set([p.sigma, p.kappa1, p.kappa2, p.eta, p.z4, p.slicing, p.shift, this.rMin], 16);
    i[24] = layer0;
    return b;
  }

  /** Writes a mesh's tables into one of the two sets of buffers and makes it the mesh. */
  private writeMesh(mesh: MetricMesh, into: number) {
    if (mesh.leaves.length > this.atlas ** 2 * this.layers) throw new Error(`The metric's mesh has ${mesh.leaves.length} blocks; its textures hold ${this.atlas ** 2 * this.layers}.`);
    const t = this.tables[into];
    const leaf = new Int32Array(4 * mesh.leaves.length);
    mesh.leaves.forEach((l, s) => leaf.set([l.level, l.x, l.y, l.z], 4 * s));
    this.device.queue.writeBuffer(t.leaf, 0, leaf);
    this.device.queue.writeBuffer(t.nodes, 0, mesh.nodes as Int32Array<ArrayBuffer>);
    this.mesh = mesh;
    this.now = into;
    this.writeUniforms(into);
    this.writeGas();
  }

  private writeUniforms(into = this.now) {
    const t = this.tables[into];
    this.device.queue.writeBuffer(t.uniform, 0, this.uniformData(this.mesh, this.mesh.leaves.length));
    t.windows.forEach((u, k) => this.device.queue.writeBuffer(u, 0, this.uniformData(this.mesh, this.mesh.leaves.length, k * this.window)));
  }

  /** The windows over the atlas's layers that hold leaves: each one's number, and how many layers of it do. */
  private windowsUsed(): { k: number; layers: number }[] {
    const used = Math.ceil(this.mesh.leaves.length / this.atlas ** 2);
    const out: { k: number; layers: number }[] = [];
    for (let k = 0; k * this.window < used; k++) out.push({ k, layers: Math.min(this.window, used - k * this.window) });
    return out;
  }

  /** Workgroups over `layers` layers of slots, for texels of `width` a block (`depth` along z). */
  private span(width: number, layers: number, depth = width): [number, number, number] {
    return [Math.ceil((this.atlas * width) / 4), Math.ceil((this.atlas * width) / 4), Math.ceil((layers * depth) / 4)];
  }

  /** The cell size of the finest level in the mesh. */
  get dxFinest(): number {
    return this.cfg.dx0 / 2 ** this.mesh.leaves.reduce((m, l) => Math.max(m, l.level), 0);
  }

  get cells(): number {
    return this.mesh.leaves.length * this.block ** 3;
  }

  private writeSums(dt: number) {
    if (dt === this.dt) return;
    this.dt = dt;
    const h = Math.fround(dt);
    const rows: [number, number][] = [[Math.fround(0.5 * h), 1], [h, 1], [Math.fround(h / 6), 1], [2, 0], [1, 0]];
    rows.forEach(([s, enforce], q) => {
      this.device.queue.writeBuffer(this.sums[q], 0, new Float32Array([s]));
      this.device.queue.writeBuffer(this.sums[q], 4, new Uint32Array([enforce]));
    });
  }

  private views(set: TexSet, first: number): Record<number, GPUTextureView> {
    return Object.fromEntries(set.map((t, q) => [first + q, t.createView()]));
  }

  /** Bind groups made so far (they are kept by what they bind). */
  get bindGroups(): number {
    return this.groups.size;
  }

  private group(key: string, make: () => GPUBindGroup): GPUBindGroup {
    let g = this.groups.get(key);
    if (!g) this.groups.set(key, (g = make()));
    return g;
  }

  /** Workgroups over the slots in use, for texels of `width` a block. */
  private dispatch(width: number, count = this.mesh.leaves.length): [number, number, number] {
    const used = Math.ceil(count / this.atlas ** 2);
    return [Math.ceil((this.atlas * width) / 4), Math.ceil((this.atlas * width) / 4), Math.ceil((used * width) / 4)];
  }

  /** The cells of set `a` in window `w` of the atlas with their ghost layers, into the ghosted textures. */
  private ghosts(pass: GPUComputePassEncoder, a: number, w: { k: number; layers: number }) {
    const t = this.tables[this.now];
    const u = t.windows[w.k];
    // (Ghost cells under a coarser leaf: the columns first, and the cells from them last.)
    const columns = this.span(this.block / 2 + 12, w.layers, PRO_D);
    const cells = this.span(this.pad, w.layers);
    const two = !this.cfg.directGhosts;
    if (two) {
      this.tag('ghosts: columns', columns);
      pass.setPipeline(this.prolong);
      pass.setBindGroup(0, this.group(`gp${this.now}${a},${w.k}`, () => bindGroupUsed(this.device, this.prolong, { 0: u, ...this.views(this.sets[a], 1), 7: t.leaf, 8: t.nodes, ...this.views(this.scratch, 13) }, 'metric blocks ghost columns')));
      pass.dispatchWorkgroups(...columns);
    }
    this.tag('ghosts', cells);
    pass.setPipeline(this.fill);
    pass.setBindGroup(0, this.group(`g${this.now}${a},${w.k}`, () => bindGroupUsed(this.device, this.fill, { 0: u, ...this.views(this.sets[a], 1), 7: t.leaf, 8: t.nodes, 9: t.leaf, ...this.views(this.ghosted, 13), 26: this.scratch[0].createView() }, 'metric blocks ghosts')));
    pass.dispatchWorkgroups(...cells);
    if (!two) return;
    this.tag('ghosts: from columns', cells);
    pass.setPipeline(this.finish);
    pass.setBindGroup(0, this.group(`gf${this.now},${w.k}`, () => bindGroupUsed(this.device, this.finish, { 0: u, 7: t.leaf, 8: t.nodes, ...this.views(this.ghosted, 13), ...this.views(this.scratch, 26) }, 'metric blocks ghosts from columns')));
    pass.dispatchWorkgroups(...cells);
  }

  /** out = rate(a): a window of the atlas at a time, its ghost cells filled and then read. */
  private rate(pass: GPUComputePassEncoder, a: number, out: number) {
    this.profile?.tag('matter', 0);
    this.onRate?.(pass, a);
    const t = this.tables[this.now];
    for (const w of this.windowsUsed()) {
      this.ghosts(pass, a, w);
      const cells = this.span(this.block, w.layers);
      this.tag('rate', cells);
      pass.setPipeline(this.rhs);
      pass.setBindGroup(0, this.group(`r${this.now}${out},${w.k}`, () => bindGroupUsed(this.device, this.rhs, { 0: t.windows[w.k], ...this.views(this.ghosted, 1), 7: t.leaf, ...this.views(this.sets[out], 13), ...this.matterViews() }, 'metric blocks rate')));
      pass.dispatchWorkgroups(...cells);
    }
  }

  /** out = a + s b (the coefficient and whether to enforce the algebraic constraints from sums[sum]). */
  private sum(pass: GPUComputePassEncoder, a: number, b: number, sum: number, out: number) {
    this.tag('sums', this.dispatch(this.block));
    pass.setPipeline(this.combine);
    pass.setBindGroup(0, this.group(`s${a}${b}${sum}${out}`, () => bindGroup(this.device, this.combine, { 0: this.sumUniform, ...this.views(this.sets[a], 1), ...this.views(this.sets[b], 7), ...this.views(this.sets[out], 13), 19: this.sums[sum] }, 'metric blocks sum')));
    pass.dispatchWorkgroups(...this.dispatch(this.block));
  }

  /** What sampling fields onto the leaves needs (gr/z4c_mesh.ts fieldsOnLeaves), plain: it crosses to a worker. */
  get layout(): BlockLayout {
    return { leaves: this.mesh.leaves.map((l) => ({ ...l })), block: this.block, atlas: this.atlas, layers: this.layers, dx0: this.cfg.dx0, origin: [...this.cfg.origin] };
  }

  /** Sets every cell of every leaf from `data` (rounded to float32) and enforces the algebraic constraints. */
  set(data: Data): void {
    this.setTextures(fieldsOnLeaves(this.layout, NF, data));
  }

  /** Sets every leaf from fields as read() gave them on some mesh with these leaves: leaf l from block blockOf(l) of `fields`. */
  load(fields: Float32Array, blockOf: (l: MetricMesh['leaves'][number]) => number): void {
    const { atlas: A, layers: Lz, block: B } = this;
    const nx = A * B;
    const B3 = B ** 3;
    const tex = Array.from({ length: TEX }, () => new Float32Array(4 * nx * nx * Lz * B));
    this.mesh.leaves.forEach((l, slot) => {
      const b = blockOf(l);
      const sx = slot % A, sy = Math.floor(slot / A) % A, sz = Math.floor(slot / (A * A));
      for (let f = 0; f < NF; f++) {
        const src = fields.subarray((b * NF + f) * B3, (b * NF + f + 1) * B3);
        const t = tex[f >> 2];
        for (let k = 0; k < B; k++) for (let j = 0; j < B; j++) {
          const row = 4 * (sx * B + nx * (sy * B + j + nx * (sz * B + k))) + (f & 3);
          const o = B * (j + B * k);
          for (let i = 0; i < B; i++) t[row + 4 * i] = src[o + i];
        }
      }
    });
    this.setTextures(tex);
  }

  /** As set(), from fields already sampled on this mesh's leaves (fieldsOnLeaves of `layout`, in a worker say). */
  setTextures(tex: Float32Array[]): void {
    const { atlas: A, layers: Lz } = this;
    const nx = A * this.block;
    if (tex.length !== TEX || tex[0].length !== 4 * nx * nx * Lz * this.block) throw new Error('MetricBlocks.setTextures: not the textures of this mesh');
    const P = this.order[1];
    tex.forEach((d, q) => writeTexture(this.device, this.sets[P][q], nx, 4, d, Lz * this.block, nx));
    this.wasSet();
  }

  /**
   * As setTextures(), handing the GPU a few layers of slots at a time and letting the page
   * breathe between: the textures of 1,480 blocks are 730 MB, and one call with them all held
   * the page for a second.
   */
  async setTexturesInParts(tex: Float32Array[]): Promise<void> {
    const { atlas: A, layers: Lz } = this;
    const nx = A * this.block;
    if (tex.length !== TEX || tex[0].length !== 4 * nx * nx * Lz * this.block) throw new Error('MetricBlocks.setTextures: not the textures of this mesh');
    const P = this.order[1];
    // (Only the layers that hold leaves; about 16 MB a part.)
    const used = Math.ceil(this.mesh.leaves.length / A ** 2) * this.block;
    const slab = Math.max(1, Math.floor((16 << 20) / (16 * nx * nx)));
    for (let q = 0; q < TEX; q++) {
      for (let z = 0; z < used; z += slab) {
        const nz = Math.min(slab, used - z);
        this.device.queue.writeTexture({ texture: this.sets[P][q], origin: [0, 0, z] }, tex[q].subarray(4 * nx * nx * z, 4 * nx * nx * (z + nz)) as Float32Array<ArrayBuffer>, { bytesPerRow: 16 * nx, rowsPerImage: nx }, [nx, nx, nz]);
        await new Promise((r) => setTimeout(r));
      }
    }
    this.wasSet();
  }

  /** After the state's textures were written to set P: the algebraic constraints enforced, into the state's set. */
  private wasSet(): void {
    const [U, P] = this.order;
    const enc = this.device.createCommandEncoder();
    const pass = enc.beginComputePass();
    this.sum(pass, P, P, 5, U);
    pass.end();
    this.device.queue.submit([enc.finish()]);
    this.t = 0;
    this.steps = 0;
    if (this.bins) this.bins.fresh = false;
  }

  /** `count` steps of dt, in one submission. */
  step(dt: number, count = 1): void {
    this.writeSums(dt);
    const HALF = 0, FULL = 1, SIXTH = 2, TWO = 3, ONE = 4;
    const enc = this.device.createCommandEncoder();
    const pass = this.profile ? this.profile.begin(enc) : enc.beginComputePass();
    for (let q = 0; q < count; q++) {
      const [U, P, Q, R] = this.order;
      this.rate(pass, U, P);
      this.sum(pass, U, P, HALF, Q);
      this.rate(pass, Q, R);
      this.sum(pass, P, R, TWO, Q);
      this.sum(pass, U, R, HALF, P);
      this.rate(pass, P, R);
      this.sum(pass, Q, R, TWO, P);
      this.sum(pass, U, R, FULL, Q);
      this.rate(pass, Q, R);
      this.sum(pass, P, R, ONE, Q);
      this.sum(pass, U, Q, SIXTH, P);
      this.order = [P, U, Q, R];
    }
    pass.end();
    this.profile?.resolve();
    this.device.queue.submit([enc.finish()]);
    this.profile?.submitted();
    this.t += dt * count;
    this.steps += count;
    if (this.bins) this.bins.fresh = false;
  }

  /**
   * Carries the state to another mesh: each cell of each new leaf copied, averaged or
   * interpolated from the old leaf over it (which may differ from it by one level at most).
   */
  remesh(mesh: MetricMesh): void {
    if (sameMesh(mesh, this.mesh)) return;
    const old = this.tables[this.now];
    const oldMesh = this.mesh;
    const [U, P, Q, R] = this.order;
    this.writeMesh(mesh, 1 - this.now);
    this.device.queue.writeBuffer(this.moveUniform, 0, this.uniformData(oldMesh, mesh.leaves.length));
    const enc = this.device.createCommandEncoder();
    const pass = enc.beginComputePass();
    pass.setPipeline(this.move);
    pass.setBindGroup(0, this.group(`m${this.now}${U}${P}`, () => bindGroupUsed(this.device, this.move, { 0: this.moveUniform, ...this.views(this.sets[U], 1), 7: old.leaf, 8: old.nodes, 9: this.tables[this.now].leaf, ...this.views(this.sets[P], 13), 26: this.scratch[0].createView() }, 'metric blocks re-mesh')));
    pass.dispatchWorkgroups(...this.dispatch(this.block, mesh.leaves.length));
    const b = this.bins;
    if (b?.fresh) {
      // Per-block timesteps: the last rate and the curvature in time go to the new mesh as the
      // state does (they are fields like it), so the step after a re-mesh reads other bins as
      // any step does. Each is moved into a free set, then copied back to its own.
      const tables = this.tables[this.now];
      const moved = (from: TexSet, to: TexSet, key: string) => {
        pass.setPipeline(this.move);
        pass.setBindGroup(0, this.group(`m${this.now}${key}`, () => bindGroupUsed(this.device, this.move, { 0: this.moveUniform, ...this.views(from, 1), 7: old.leaf, 8: old.nodes, 9: tables.leaf, ...this.views(to, 13), 26: this.scratch[0].createView() }, 'metric blocks re-mesh')));
        pass.dispatchWorkgroups(...this.dispatch(this.block, mesh.leaves.length));
      };
      const ctl = this.control(0xffffffff, 0, 0, 1, 0);
      const layers = Math.ceil(mesh.leaves.length / this.atlas ** 2);
      const copied = (from: TexSet, to: TexSet, key: string) => {
        pass.setPipeline(b.combine);
        pass.setBindGroup(0, this.group(`bx${this.now}${key}`, () => bindGroupUsed(this.device, b.combine, { 0: tables.uniform, ...this.views(from, 1), 7: tables.leaf, ...this.views(to, 13), 19: ctl, ...this.views(from, 20) }, 'metric blocks sum (bins)')));
        pass.dispatchWorkgroups(Math.ceil((this.atlas * this.block) / 4), Math.ceil((this.atlas * this.block) / 4), Math.ceil((layers * this.block) / 4));
      };
      moved(this.sets[2], b.W, 'c');
      moved(this.sets[3], this.sets[U], `r${U}`);
      copied(b.W, this.sets[2], 'c');
      copied(this.sets[U], this.sets[3], `r${U}`);
      b.home = b.home.map(() => P);
    }
    pass.end();
    this.device.queue.submit([enc.finish()]);
    this.order = [P, U, Q, R];
  }

  // Per-block timesteps: a leaf steps at its level's pace. The levels are put in bins, bin b
  // stepping by 2^b of the finest step (the coarsest levels share the last bin, whose step is
  // the longest allowed: the shift's damping, eta, bounds it). The finest two levels share the
  // first bin: half a cell a step holds at a hole, where the lapse is small and the gauge's
  // waves slow, but not where the lapse is near 1 (the gauge's speed sqrt(2 alpha) times
  // dt / dx = 1/2 is at the limit of this scheme for the shortest wave along a diagonal). A level
  // six cells from a moving hole, stepped by half its cell, grew what a re-mesh left at the
  // scale of the grid by 3.5% a step; by a quarter of its cell it does not. A bin is stepped, then the bin
  // below it twice, and so down. A leaf's ghost cells under a leaf of another bin are read from
  // that leaf's state brought to the stage's time: the quadratic in time through its last two
  // states with its last rate, u(t + tau) = u + tau u' + tau^2 c, turned into what a
  // Runge-Kutta stage of the stepping leaf would itself hold there (Mongwane 2015):
  //   u,  u + (h/2) u',  u + (h/2) u' + (h^2/4) u'',  u + h u' + (h^2/2) u''.
  // (The fourth lacks a term in h^3, which makes the leaves beside another bin third order
  // in time.) A leaf of a slower bin has already stepped past that time, and the quadratic is
  // read inside its last step. One of a faster bin has not reached it, and is read ahead of its
  // last state, by up to two of its steps.
  //
  // After a step of a leaf its four slots hold: the new state and scratch (sets 0 and 1, one
  // way round or the other), the curvature c of the step (set 2: the last rate less the mean
  // rate of the step, over the step) and the last rate (set 3). Set W holds other bins' states
  // brought to the stage being formed. A re-mesh carries sets 2 and 3 to the new mesh with the
  // state; without that, every step after a re-mesh read the other bins by u' alone, and a
  // hole with momentum crossing a coarse block's face (all levels re-meshed at once) grew a
  // disturbance there.
  private bins?: {
    fill: GPUComputePipeline;
    prolong: GPUComputePipeline;
    finish: GPUComputePipeline;
    rhs: GPUComputePipeline;
    combine: GPUComputePipeline;
    W: TexSet;
    controls: Map<string, GPUBuffer>;
    ids: Map<GPUBuffer, number>;
    dtMax: number;
    together: number;
    /** The history (sets 2 and 3) is that of the state: false after the state is set or stepped on one timestep. */
    fresh: boolean;
    /** Which of sets 0 and 1 holds each bin's state, and each bin's time in finest steps. */
    home: number[];
    time: number[];
  };
  /** Leaf-steps taken with per-block timesteps (a leaf stepped once counts one). */
  binSteps = 0;

  /**
   * Compiles the passes of per-block timesteps and makes the fifth set of textures. `dtMax`:
   * the longest step any leaf takes. `together`: how many of the finest levels step at the
   * finest's pace (2: every level but the finest then steps by a quarter of its cell when the
   * finest steps by half of its own; 1: every level by the same fraction of its cell).
   */
  async enableBins(dtMax: number, together = 2): Promise<void> {
    if (this.cfg.matter) throw new Error('MetricBlocks: per-block timesteps are for vacuum');
    const { atlas: A, layers: Lz, block: B } = this;
    const slots = { ...this.slots, metric_source: metricSource(true), metric_span: metricSpan(true), metric_bins_control: METRIC_BINS_CONTROL };
    const [fill, rhs, combine, prolong, finish] = await Promise.all([
      computePipeline(this.device, assemble('gr/z4c_blocks_fill_bins.wgsl', slots), 'metric blocks ghosts (bins)', { TWO_STEP: this.cfg.directGhosts ? 0 : 1 }),
      computePipeline(this.device, assemble('gr/z4c_blocks_rhs_bins.wgsl', slots), 'metric blocks rate (bins)'),
      computePipeline(this.device, assemble('gr/z4c_blocks_combine.wgsl', slots), 'metric blocks sum (bins)'),
      computePipeline(this.device, assemble('gr/z4c_blocks_prolong.wgsl', slots), 'metric blocks ghost columns (bins)'),
      computePipeline(this.device, assemble('gr/z4c_blocks_finish.wgsl', slots), 'metric blocks ghosts from columns (bins)'),
    ]);
    const W = Array.from({ length: TEX }, (_, q) => tex3d(this.device, A * B, 'rgba32float', `metric blocks at a stage's time, texture ${q}`, Lz * B, A * B));
    this.bins = { fill, prolong, finish, rhs, combine, W, controls: new Map(), ids: new Map(), dtMax, together, fresh: false, home: [], time: [] };
  }

  /** The bins of the mesh for a finest step dt: each bin's levels (a bit each), its slots' atlas layers, and its leaves. */
  private binLayout(dt: number): { mask: number; layer0: number; layers: number; leaves: number }[] {
    const leaves = this.mesh.leaves;
    const fine = leaves.reduce((m, l) => Math.max(m, l.level), 0);
    const coarse = leaves.reduce((m, l) => Math.min(m, l.level), fine);
    const shared = this.bins!.together - 1;
    const last = Math.max(0, Math.min(fine - coarse - shared, Math.floor(Math.log2(this.bins!.dtMax / dt) + 1e-9)));
    const per = this.atlas ** 2;
    const out = Array.from({ length: last + 1 }, () => ({ mask: 0, first: Infinity, end: 0, leaves: 0 }));
    leaves.forEach((l, s) => {
      const b = out[Math.min(Math.max(0, fine - l.level - shared), last)];
      b.mask |= 1 << l.level;
      b.first = Math.min(b.first, s);
      b.end = Math.max(b.end, s + 1);
      b.leaves++;
    });
    return out.map((b) => ({ mask: b.mask, layer0: Math.floor(b.first / per), layers: Math.ceil(b.end / per) - Math.floor(b.first / per), leaves: b.leaves }));
  }

  /** The longest step a leaf takes with per-block timesteps, for a finest step dt: what stepBins advances by. */
  binsDt(dt: number): number {
    return dt * 2 ** (this.binLayout(dt).length - 1);
  }

  private control(mask: number, layer0: number, enforce: number, ca: number, cb: number): GPUBuffer {
    const b = this.bins!;
    const key = `${mask},${layer0},${enforce},${ca},${cb}`;
    let buf = b.controls.get(key);
    if (!buf) {
      buf = this.device.createBuffer({ label: 'metric blocks bins control', size: 32, usage: GPUBufferUsage.UNIFORM, mappedAtCreation: true });
      const a = buf.getMappedRange();
      new Uint32Array(a, 0, 4).set([mask >>> 0, layer0, enforce, 0]);
      new Float32Array(a, 16, 4).set([ca, cb, 0, 0]);
      buf.unmap();
      b.controls.set(key, buf);
    }
    return buf;
  }

  /**
   * `count` steps of the slowest bin, each binsDt(dt) long, with dt the finest leaves' step.
   * One submission a step.
   */
  stepBins(dt: number, count = 1): void {
    const b = this.bins;
    if (!b) throw new Error('MetricBlocks: enableBins first');
    const layout = this.binLayout(dt);
    const nb = layout.length;
    const t = this.tables[this.now];
    const id = (buf: GPUBuffer) => {
      if (!b.ids.has(buf)) b.ids.set(buf, b.ids.size);
      return b.ids.get(buf)!;
    };
    const S = [...this.sets, b.W];
    const W = 4;
    const all = layout.reduce((m, l) => m | l.mask, 0);
    const span = (width: number, bin: { layers: number }): [number, number, number] => [Math.ceil((this.atlas * width) / 4), Math.ceil((this.atlas * width) / 4), Math.ceil((bin.layers * width) / 4)];
    let pass!: GPUComputePassEncoder;
    // For the profile: the bin being stepped and what a sum is for.
    let who = 'all bins', what = 'sums';
    // out = ca a + cb b over the leaves of `bin` (or of all bins).
    const sum = (bin: number, a: number, bb: number, out: number, ca: number, cb: number, enforce = 0) => {
      const L = bin < 0 ? { mask: all, layer0: 0, layers: Math.ceil(this.mesh.leaves.length / this.atlas ** 2) } : layout[bin];
      const ctl = this.control(L.mask, L.layer0, enforce, Math.fround(ca), Math.fround(cb));
      this.tag(`${who}: ${what}`, span(this.block, L));
      pass.setPipeline(b.combine);
      pass.setBindGroup(0, this.group(`bc${this.now},${a},${bb},${out},${id(ctl)}`, () => bindGroupUsed(this.device, b.combine, { 0: t.uniform, ...this.views(S[a], 1), 7: t.leaf, ...this.views(S[out], 13), 19: ctl, ...this.views(S[bb], 20) }, 'metric blocks sum (bins)')));
      pass.dispatchWorkgroups(...span(this.block, L));
    };
    // out = rate(x) over the leaves of `bin`, their ghost cells under other bins' leaves from W:
    // a window of the atlas's layers at a time (the ghosted textures start at the control's layer).
    const rate = (bin: number, x: number, out: number, w = W) => {
      const whole = bin < 0 ? { mask: all, layer0: 0, layers: Math.ceil(this.mesh.leaves.length / this.atlas ** 2) } : layout[bin];
      const two = !this.cfg.directGhosts;
      for (let l0 = whole.layer0; l0 < whole.layer0 + whole.layers; l0 += this.window) {
        const L = { layers: Math.min(this.window, whole.layer0 + whole.layers - l0) };
        const ctl = this.control(whole.mask, l0, 0, 0, 0);
        const columns = this.span(this.block / 2 + 12, L.layers, PRO_D);
        if (two) {
          this.tag(`${who}: ghosts: columns`, columns);
          pass.setPipeline(b.prolong);
          pass.setBindGroup(0, this.group(`bp${this.now},${x},${w},${id(ctl)}`, () => bindGroupUsed(this.device, b.prolong, { 0: t.uniform, ...this.views(S[x], 1), 7: t.leaf, 8: t.nodes, ...this.views(this.scratch, 13), 19: ctl, ...this.views(S[w], 20) }, 'metric blocks ghost columns (bins)')));
          pass.dispatchWorkgroups(...columns);
        }
        this.tag(`${who}: ghosts`, span(this.pad, L));
        pass.setPipeline(b.fill);
        pass.setBindGroup(0, this.group(`bf${this.now},${x},${w},${id(ctl)}`, () => bindGroupUsed(this.device, b.fill, { 0: t.uniform, ...this.views(S[x], 1), 7: t.leaf, 8: t.nodes, ...this.views(this.ghosted, 13), 19: ctl, ...this.views(S[w], 20), 26: this.scratch[0].createView() }, 'metric blocks ghosts (bins)')));
        pass.dispatchWorkgroups(...span(this.pad, L));
        if (two) {
          this.tag(`${who}: ghosts: from columns`, span(this.pad, L));
          pass.setPipeline(b.finish);
          pass.setBindGroup(0, this.group(`bg${this.now},${id(ctl)}`, () => bindGroupUsed(this.device, b.finish, { 0: t.uniform, 7: t.leaf, 8: t.nodes, ...this.views(this.ghosted, 13), 19: ctl, ...this.views(this.scratch, 26) }, 'metric blocks ghosts from columns (bins)')));
          pass.dispatchWorkgroups(...span(this.pad, L));
        }
        this.tag(`${who}: rate`, span(this.block, L));
        pass.setPipeline(b.rhs);
        pass.setBindGroup(0, this.group(`br${this.now},${out},${id(ctl)}`, () => bindGroupUsed(this.device, b.rhs, { 0: t.uniform, ...this.views(this.ghosted, 1), 7: t.leaf, ...this.views(S[out], 13), 19: ctl }, 'metric blocks rate (bins)')));
        pass.dispatchWorkgroups(...span(this.block, L));
      }
    };
    // The state of bin n, as a stage of a step of h from time `at` (in finest steps) would hold it, into W.
    const bring = (n: number, at: number, h: number, stage: number) => {
      const tau = (at - b.time[n]) * dt;
      const alpha = tau + [0, h / 2, h / 2, h][stage];
      const beta = tau * tau + [0, h * tau, h * tau + (h * h) / 2, 2 * h * tau + h * h][stage];
      const home = b.home[n];
      if (alpha === 0 && beta === 0) {
        sum(n, home, home, W, 1, 0);
        return;
      }
      // u + alpha u' + beta c, with u' the last rate (set 3) and c the curvature (set 2).
      sum(n, 3, 2, 1 - home, alpha, beta);
      sum(n, home, 1 - home, W, 1, 1, 1);
    };
    const stepBin = (q: number) => {
      const h = dt * 2 ** q;
      const a = b.home[q], o = 1 - a, Q = 2, R = 3;
      const others = [q - 1, q + 1].filter((n) => n >= 0 && n < nb);
      who = `bin ${q}`;
      const stage = (s: number) => {
        what = 'neighbors brought to the stage';
        others.forEach((n) => bring(n, b.time[q], h, s));
        what = 'sums';
      };
      stage(0);
      rate(q, a, o);
      sum(q, a, o, Q, 1, h / 2, 1);
      stage(1);
      rate(q, Q, R);
      sum(q, o, R, Q, 1, 2);
      sum(q, a, R, o, 1, h / 2, 1);
      stage(2);
      rate(q, o, R);
      sum(q, Q, R, o, 1, 2);
      sum(q, a, R, Q, 1, h, 1);
      stage(3);
      rate(q, Q, R);
      sum(q, o, R, Q, 1, 1);
      sum(q, a, Q, o, 1, h / 6, 1);
      // The curvature of the step, c = (u' - sum / 6) / h, in place of the sum (by way of the old state's set).
      what = 'history kept';
      sum(q, R, Q, a, 1 / h, -1 / (6 * h));
      sum(q, a, a, Q, 1, 0);
      what = 'sums';
      b.home[q] = o;
      b.time[q] += 2 ** q;
      this.binSteps += layout[q].leaves;
    };
    const advance = (q: number) => {
      stepBin(q);
      if (q > 0) {
        advance(q - 1);
        advance(q - 1);
      }
    };
    for (let c = 0; c < count; c++) {
      const enc = this.device.createCommandEncoder();
      pass = this.profile ? this.profile.begin(enc) : enc.beginComputePass();
      who = 'all bins';
      if (!b.fresh || b.home.length !== nb) {
        // No history: the rate of the state as it is, and no curvature.
        const home = this.order[0];
        rate(-1, home, 3, home);
        sum(-1, 3, 3, 2, 0, 0);
        b.home = layout.map(() => home);
        b.time = layout.map(() => 0);
        b.fresh = true;
      }
      advance(nb - 1);
      // Every bin's state into the same set, for all that reads the state.
      const home = b.home[nb - 1];
      who = 'all bins';
      what = 'states gathered';
      for (let q = 0; q < nb; q++) {
        if (b.home[q] === home) continue;
        sum(q, b.home[q], b.home[q], home, 1, 0);
        b.home[q] = home;
      }
      what = 'sums';
      pass.end();
      this.profile?.resolve();
      this.device.queue.submit([enc.finish()]);
      this.profile?.submitted();
      this.order = [home, 1 - home, 2, 3];
      this.t += dt * 2 ** (nb - 1);
      this.steps += 2 ** (nb - 1);
    }
  }

  // Gas on the gas's own blocks (gr/coupled.ts GasAndMetricBlocks).
  private gas?: GasMesh;
  private gasUniform?: GPUBuffer;
  private stress?: GPUComputePipeline;
  private exporter?: GPUComputePipeline;
  private gasIds = new WeakMap<GPUTexture, number>();
  private gasCount = 0;

  /** The gas whose weight `encodeStress` reads and whose atlas `exportTo` fills: its blocks are of 16 cells on this box's root blocks. */
  async prepareGas(gas: GasMesh, gamma: number): Promise<void> {
    if (!this.cfg.matter) throw new Error('MetricBlocks: gas needs the metric to have matter (BlocksConfig.matter)');
    if (this.block !== BLOCK) throw new Error('MetricBlocks: with gas the blocks are of 16 cells');
    if (this.mesh.root.some((r) => r !== gas.roots)) throw new Error(`MetricBlocks: the gas has ${gas.roots} root blocks a side, the metric ${this.mesh.root.join(' x ')}`);
    this.gas = gas;
    this.gasUniform = this.device.createBuffer({ label: 'metric blocks: the gas mesh', size: 16, usage: GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST });
    this.writeGas();
    [this.stress, this.exporter] = await Promise.all([
      computePipeline(this.device, assemble('gr/z4c_blocks_stress.wgsl', this.slots), 'metric blocks stress', { GAMMA: gamma }),
      computePipeline(this.device, assemble('gr/z4c_blocks_export.wgsl', this.slots), 'metric blocks export'),
    ]);
  }
  private writeGas() {
    if (!this.gas || !this.gasUniform) return;
    const deep = this.mesh.leaves.reduce((m, l) => Math.max(m, l.level), 0);
    this.device.queue.writeBuffer(this.gasUniform, 0, new Int32Array([this.gas.slotsPerSide, this.gas.roots, this.gas.levels, deep]));
  }
  private gasId(t: GPUTexture): number {
    let id = this.gasIds.get(t);
    if (id === undefined) this.gasIds.set(t, (id = this.gasCount++));
    return id;
  }

  /** Fill `matter` from the gas's state (its atlas: u1, u2) and the fields of `set` (gr/z4c_blocks_stress.wgsl). */
  encodeStress(pass: GPUComputePassEncoder, set: number, u1: GPUTexture, u2: GPUTexture): void {
    if (!this.stress || !this.gas) throw new Error('MetricBlocks: prepareGas first');
    const t = this.tables[this.now];
    const gas = this.gas;
    pass.setPipeline(this.stress);
    pass.setBindGroup(0, this.group(`t${this.now}${set}g${this.gasId(u1)}`, () => bindGroupUsed(this.device, this.stress!, {
      0: t.uniform, ...this.views(this.sets[set], 1), 7: t.leaf, 9: this.gasUniform!, 10: u1.createView(), 11: u2.createView(), 12: gas.blockTable, 19: gas.leafIndex.createView(), ...this.views(this.matter, 13),
    }, 'metric blocks stress')));
    pass.dispatchWorkgroups(...this.dispatch(this.block));
  }

  /**
   * The metric as the gas reads it, and how fast it changes, at every texel of the gas's atlas
   * (gr/z4c_blocks_export.wgsl): `out` is the stored metric's three textures and its rate's
   * three (gr/stored.ts), of `side` texels along x and y.
   */
  exportTo(out: readonly GPUTexture[]): void {
    if (!this.exporter || !this.gas) throw new Error('MetricBlocks: prepareGas first');
    const [U, , , R] = this.order;
    const t = this.tables[this.now];
    const gas = this.gas;
    const enc = this.device.createCommandEncoder();
    const pass = enc.beginComputePass();
    this.rate(pass, U, R);
    const b = Object.fromEntries([0, 1, 4, 5].map((q, k) => [9 + k, this.sets[R][q].createView()]));
    pass.setPipeline(this.exporter);
    pass.setBindGroup(0, this.group(`x${this.now}${U}${R}o${this.gasId(out[0])}`, () => bindGroupUsed(this.device, this.exporter!, {
      0: t.uniform, ...this.views(this.sets[U], 1), 7: t.leaf, 8: t.nodes, ...b, ...Object.fromEntries(out.map((o, q) => [13 + q, o.createView()])), 19: this.gasUniform!, 20: gas.blockTable,
    }, 'metric blocks export')));
    const w = Math.ceil((gas.slotsPerSide * 20) / 4);
    pass.dispatchWorkgroups(w, w, Math.ceil(out[0].depthOrArrayLayers / 4));
    pass.end();
    this.device.queue.submit([enc.finish()]);
  }

  /** Every leaf's cells with their ghost layers, as the rates read them: the six textures as if they held every layer of slots, one after another (to compare two ways of filling them). */
  async readGhosted(): Promise<Float32Array[]> {
    const nx = this.atlas * this.pad;
    const layer = 4 * nx * nx * this.pad;
    const out = Array.from({ length: TEX }, () => new Float32Array(layer * this.layers));
    for (const w of this.windowsUsed()) {
      const enc = this.device.createCommandEncoder();
      const pass = enc.beginComputePass();
      this.ghosts(pass, this.order[0], w);
      pass.end();
      this.device.queue.submit([enc.finish()]);
      const part = await Promise.all(this.ghosted.map((t) => readTexture(this.device, t, nx, 4, this.window * this.pad, nx)));
      part.forEach((d, q) => out[q].set(d.subarray(0, layer * w.layers), layer * w.k * this.window));
    }
    return out;
  }

  /** The fields of every leaf's cells: for the leaf in slot s, field f, cell (i, j, k), at ((s * NF + f) * 16^3 + i + 16 (j + 16 k)). */
  async read(): Promise<Float32Array> {
    const { atlas: A, layers: Lz } = this;
    const nx = A * this.block;
    const B3 = this.block ** 3;
    const out = new Float32Array(this.mesh.leaves.length * NF * B3);
    const tex = await Promise.all(this.sets[this.order[0]].map((t) => readTexture(this.device, t, nx, 4, Lz * this.block, nx)));
    this.mesh.leaves.forEach((_, slot) => {
      const sx = slot % A, sy = Math.floor(slot / A) % A, sz = Math.floor(slot / (A * A));
      for (let k = 0; k < this.block; k++) for (let j = 0; j < this.block; j++) for (let i = 0; i < this.block; i++) {
        const c = sx * this.block + i + nx * (sy * this.block + j + nx * (sz * this.block + k));
        const o = i + this.block * (j + this.block * k);
        for (let f = 0; f < NF; f++) out[(slot * NF + f) * B3 + o] = tex[f >> 2][4 * c + (f & 3)];
      }
    });
    return out;
  }

  /** The constraints' norms (volume-weighted) beyond rMin from the origin, and the state's extremes. */
  async norms(rMin = 0): Promise<MetricNorms> {
    if (rMin !== this.rMin) {
      this.rMin = rMin;
      this.writeUniforms();
    }
    const d = this.device;
    const wins = this.windowsUsed();
    const enc = d.createCommandEncoder();
    const buf = d.createBuffer({ size: 64 * wins.length, usage: GPUBufferUsage.COPY_DST | GPUBufferUsage.MAP_READ });
    wins.forEach((w, q) => {
      const pass = enc.beginComputePass();
      if (q === 0) this.onRate?.(pass, this.order[0]);
      this.ghosts(pass, this.order[0], w);
      this.reducer.encode(pass, this.now * this.tables[0].windows.length + w.k);
      pass.end();
      enc.copyBufferToBuffer(this.reducer.result, 0, buf, 64 * q, 44);
    });
    d.queue.submit([enc.finish()]);
    await buf.mapAsync(GPUMapMode.READ);
    const all = new Float32Array(buf.getMappedRange());
    // (Sums, then the least lapse and the largest field: each window's put together.)
    const r = new Array<number>(11).fill(0);
    r[9] = Infinity;
    r[10] = -Infinity;
    wins.forEach((_, q) => {
      for (let f = 0; f < 9; f++) r[f] += all[16 * q + f];
      r[9] = Math.min(r[9], all[16 * q + 9]);
      r[10] = Math.max(r[10], all[16 * q + 10]);
      if (!Number.isFinite(all[16 * q + 9]) || !Number.isFinite(all[16 * q + 10])) r[10] = NaN;
    });
    buf.unmap();
    buf.destroy();
    const n = r[8] > 0 ? r[8] : 1;
    return {
      ham: Math.sqrt(r[0] / n),
      mom: Math.sqrt((r[1] + r[2] + r[3]) / n),
      z: Math.sqrt((r[4] + r[5] + r[6]) / n),
      theta: Math.sqrt(r[7] / n),
      alphaMin: 1 + r[9],
      largest: r[10],
      finite: r.every(Number.isFinite),
    };
  }

  /** The box's corners and its faces (gr/z4c_holes.ts Sampled). */
  get extent(): { lo: [number, number, number]; hi: [number, number, number]; edges: readonly string[] } {
    const { origin, edges, dx0 } = this.cfg;
    const side = (a: number) => origin[a] + this.mesh.root[a] * this.block * dx0;
    return { lo: [origin[0], origin[1], origin[2]], hi: [side(0), side(1), side(2)], edges };
  }

  /**
   * The fields at points, by cubic interpolation within the finest leaf over each: NF numbers a
   * point. `textures`, if given, are probed in place of the state (six of the state's size, on
   * the leaves' cells): 24 numbers a point.
   */
  async probe(points: readonly (readonly [number, number, number])[], textures?: GPUTexture[]): Promise<Float32Array> {
    const d = this.device;
    const n = points.length;
    const deep = this.mesh.leaves.reduce((m, l) => Math.max(m, l.level), 0);
    const pts = new Float32Array(4 * n);
    points.forEach((p, i) => pts.set([p[0], p[1], p[2], deep], 4 * i));
    const inBuf = d.createBuffer({ size: 16 * n, usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST });
    const outBuf = d.createBuffer({ size: 96 * n, usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_SRC });
    const back = d.createBuffer({ size: 96 * n, usage: GPUBufferUsage.COPY_DST | GPUBufferUsage.MAP_READ });
    d.queue.writeBuffer(inBuf, 0, pts);
    const t = this.tables[this.now];
    const group = bindGroupUsed(d, this.prober, { 0: t.uniform, ...this.views(textures ?? this.sets[this.order[0]], 1), 7: t.leaf, 8: t.nodes, 9: inBuf, 10: outBuf }, 'metric blocks probe');
    const enc = d.createCommandEncoder();
    const pass = enc.beginComputePass();
    pass.setPipeline(this.prober);
    pass.setBindGroup(0, group);
    pass.dispatchWorkgroups(Math.ceil(n / 64));
    pass.end();
    enc.copyBufferToBuffer(outBuf, 0, back, 0, 96 * n);
    d.queue.submit([enc.finish()]);
    await back.mapAsync(GPUMapMode.READ);
    const raw = new Float32Array(back.getMappedRange().slice(0));
    back.unmap();
    for (const b of [inBuf, outBuf, back]) b.destroy();
    if (textures) return raw;
    const out = new Float32Array(NF * n);
    for (let i = 0; i < n; i++) out.set(raw.subarray(24 * i, 24 * i + NF), NF * i);
    return out;
  }

  /**
   * The fields on the cells about a point, for the query readout's equations (gr/about.ts): the
   * cells of the finest leaf over the point (its image, past a mirror or the half turn), those
   * beyond the leaf interpolated as `probe` does. Null outside the box.
   */
  async about(p: readonly [number, number, number]): Promise<MetricAbout | null> {
    const q = fold(this, [p]).inside[0];
    const { origin, dx0 } = this.cfg;
    const leaf = this.mesh.leaves.find((l) => {
      const w = (this.block * dx0) / 2 ** l.level;
      return [l.x, l.y, l.z].every((b, a) => q[a] >= origin[a] + b * w && q[a] < origin[a] + (b + 1) * w);
    });
    if (!leaf) return null;
    const dx = dx0 / 2 ** leaf.level;
    const at = q.map((v, a) => origin[a] + (Math.floor((v - origin[a]) / dx) + 0.5) * dx) as [number, number, number];
    return { u: await fieldsAbout(this, at, dx), dx, at, params: this.params };
  }

  /**
   * The Weyl tensor at points: 12 numbers a point, the electric part (xx, xy, xz, yy, yz, zz)
   * then the magnetic. Formed on every leaf's cells (into textures the step uses as scratch),
   * then interpolated as `probe` does.
   */
  async weyl(points: readonly (readonly [number, number, number])[]): Promise<Float32Array> {
    const [U] = this.order;
    // (The scratch: the set that holds a stage's last rate, or with per-block timesteps, whose
    // leaves keep that rate between steps, the set other leaves' states are brought into.)
    const scratch = this.bins ? this.bins.W : this.sets[this.order[3]];
    const R = this.bins ? 'W' : this.order[3];
    const t = this.tables[this.now];
    const enc = this.device.createCommandEncoder();
    const pass = enc.beginComputePass();
    for (const w of this.windowsUsed()) {
      this.ghosts(pass, U, w);
      pass.setPipeline(this.weylPass);
      pass.setBindGroup(0, this.group(`w${this.now}${R},${w.k}`, () => bindGroupUsed(this.device, this.weylPass, { 0: t.windows[w.k], ...this.views(this.ghosted, 1), 7: t.leaf, ...this.views(scratch.slice(0, 3), 13) }, 'metric blocks Weyl tensor')));
      pass.dispatchWorkgroups(...this.span(this.block, w.layers));
    }
    pass.end();
    this.device.queue.submit([enc.finish()]);
    const raw = await this.probe(points, scratch);
    const out = new Float32Array(12 * points.length);
    for (let i = 0; i < points.length; i++) out.set(raw.subarray(24 * i, 24 * i + 12), 12 * i);
    return out;
  }

  private shower?: { show: GPUComputePipeline; conf: GPUComputePipeline; uniform: GPUBuffer };

  /** Compiles what `show` runs. */
  async prepareShow(): Promise<void> {
    if (this.shower) return;
    const slots = this.slots;
    const at = { F_CHI: CHI, F_KH: KH, F_TH: TH, F_AL: AL, F_BX: BX };
    const [show, conf] = await Promise.all([
      computePipeline(this.device, assemble('gr/z4c_blocks_show.wgsl', slots), 'metric blocks shown', at),
      computePipeline(this.device, assemble('gr/z4c_blocks_conf.wgsl', slots), 'metric blocks constraints'),
    ]);
    this.shower = { show, conf, uniform: this.device.createBuffer({ label: 'metric blocks shown: the box', size: 48, usage: GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST }) };
  }

  /**
   * The fields on a uniform box, to look at (gr/z4c_blocks_show.wgsl): into two rgba32float
   * textures of n cells, the first cell's center at `lo` and cells of `cell`. `derived`: the
   * Weyl tensor and the constraints are formed first, on every leaf (about what a rate costs);
   * without it psi4 and the constraint are written as zero.
   */
  show(out: readonly [GPUTexture, GPUTexture], lo: readonly [number, number, number], cell: number, n: readonly [number, number, number], derived: boolean): void {
    const sh = this.shower;
    if (!sh) throw new Error('MetricBlocks: prepareShow first');
    const [U] = this.order;
    const scratch = this.bins ? this.bins.W : this.sets[this.order[3]];
    const R = this.bins ? 'W' : this.order[3];
    const t = this.tables[this.now];
    const b = new ArrayBuffer(48);
    new Float32Array(b, 0, 4).set([lo[0], lo[1], lo[2], cell]);
    new Int32Array(b, 16, 5).set([n[0], n[1], n[2], this.mesh.leaves.reduce((m, l) => Math.max(m, l.level), 0), derived ? 1 : 0]);
    this.device.queue.writeBuffer(sh.uniform, 0, b);
    const enc = this.device.createCommandEncoder();
    const pass = enc.beginComputePass();
    if (derived) {
      for (const w of this.windowsUsed()) {
        this.ghosts(pass, U, w);
        pass.setPipeline(this.weylPass);
        pass.setBindGroup(0, this.group(`w${this.now}${R},${w.k}`, () => bindGroupUsed(this.device, this.weylPass, { 0: t.windows[w.k], ...this.views(this.ghosted, 1), 7: t.leaf, ...this.views(scratch.slice(0, 3), 13) }, 'metric blocks Weyl tensor')));
        pass.dispatchWorkgroups(...this.span(this.block, w.layers));
        pass.setPipeline(sh.conf);
        pass.setBindGroup(0, this.group(`c${this.now}${R},${w.k}`, () => bindGroupUsed(this.device, sh.conf, { 0: t.windows[w.k], ...this.views(this.ghosted, 1), 7: t.leaf, 13: scratch[3].createView() }, 'metric blocks constraints')));
        pass.dispatchWorkgroups(...this.span(this.block, w.layers));
      }
    }
    pass.setPipeline(sh.show);
    pass.setBindGroup(0, bindGroupUsed(this.device, sh.show, {
      0: t.uniform, ...this.views(this.sets[U], 1), 7: t.leaf, 8: t.nodes, 13: out[0].createView(), 14: out[1].createView(), 19: sh.uniform,
      ...Object.fromEntries(scratch.slice(0, 4).map((x, q) => [20 + q, x.createView()])),
    }, 'metric blocks shown'));
    pass.dispatchWorkgroups(Math.ceil(n[0] / 4), Math.ceil(n[1] / 4), Math.ceil(n[2] / 4));
    pass.end();
    this.device.queue.submit([enc.finish()]);
  }

  private lenser?: { pipe: GPUComputePipeline; uniform: GPUBuffer };
  private lenserWait?: Promise<void>;

  /**
   * The metric as a lensed view's rays need it (gr/z4c_blocks_lens.wgsl; render/lens_box.ts),
   * at the centers of the n cells of a uniform box, the first at `lo` and cells of `cell`, into
   * three rgba32float textures. False, and nothing written, while its pass compiles (the
   * first call starts that).
   */
  lens(out: readonly [GPUTexture, GPUTexture, GPUTexture], lo: readonly [number, number, number], cell: number, n: readonly [number, number, number]): boolean {
    const ls = this.lenser;
    if (!ls) {
      this.lenserWait ??= computePipeline(this.device, assemble('gr/z4c_blocks_lens.wgsl', this.slots), 'metric blocks for a lensed view')
        .then((pipe) => {
          this.lenser = { pipe, uniform: this.device.createBuffer({ label: 'metric blocks for a lensed view: the box', size: 32, usage: GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST }) };
        })
        .catch((e) => console.warn('lensed view:', e));
      return false;
    }
    const [U] = this.order;
    const t = this.tables[this.now];
    const b = new ArrayBuffer(32);
    new Float32Array(b, 0, 4).set([lo[0], lo[1], lo[2], cell]);
    new Int32Array(b, 16, 4).set([n[0], n[1], n[2], this.mesh.leaves.reduce((m, l) => Math.max(m, l.level), 0)]);
    this.device.queue.writeBuffer(ls.uniform, 0, b);
    const enc = this.device.createCommandEncoder();
    const pass = enc.beginComputePass();
    pass.setPipeline(ls.pipe);
    pass.setBindGroup(0, bindGroupUsed(this.device, ls.pipe, {
      0: t.uniform, ...this.views(this.sets[U], 1), 7: t.leaf, 8: t.nodes, 13: out[0].createView(), 14: out[1].createView(), 15: out[2].createView(), 19: ls.uniform,
    }, 'metric blocks for a lensed view'));
    pass.dispatchWorkgroups(Math.ceil(n[0] / 4), Math.ceil(n[1] / 4), Math.ceil(n[2] / 4));
    pass.end();
    this.device.queue.submit([enc.finish()]);
    return true;
  }

  /** The most blocks the textures hold. */
  get capacity(): number {
    return this.atlas ** 2 * this.layers;
  }

  async flush(): Promise<void> {
    await this.device.queue.onSubmittedWorkDone();
  }

  destroy(): void {
    for (const s of [...this.sets, this.ghosted, this.scratch, this.matter, this.bins?.W ?? []]) for (const t of s) t.destroy();
    for (const c of this.bins?.controls.values() ?? []) c.destroy();
    this.gasUniform?.destroy();
    for (const t of this.tables) for (const b of [t.leaf, t.nodes, t.uniform, ...t.windows]) b.destroy();
    for (const b of [this.moveUniform, this.sumUniform, ...this.sums]) b.destroy();
    this.shower?.uniform.destroy();
    this.lenser?.uniform.destroy();
  }
}
