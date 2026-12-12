// An evolving metric on refined blocks, in vacuum (plans/evolving-metric.md stage 3): the
// equations and the Runge-Kutta step of gr/z4c.ts on the leaves of a tree of 16^3-cell blocks
// (gr/z4c_mesh.ts), every block stepped with the finest one's timestep. Before each rate the
// leaves' cells are written out with two ghost layers (gr/z4c_blocks.wgsl says where a ghost
// comes from), so the generated arithmetic of a cell is the uniform grid's unchanged.
//
// Memory: four sets of six textures of 16^3 texels a block and one of 20^3, 571 bytes a cell.
import { bindGroup, bindGroupUsed, computePipeline, readTexture, tex3d, writeTexture } from '../gpu/device';
import { MAX, MIN, Reducer, SUM } from '../gpu/reduce';
import { assemble } from '../gpu/shaders';
import { DEFAULTS, NF, type Data, type Edge, type Params } from '../reference/z4c';
import type { MetricNorms } from './z4c';
import { BLOCK, sameMesh, type MetricMesh } from './z4c_mesh';

const TEX = 6;
const EDGE: Record<Edge, number> = { periodic: 0, mirror: 1, outgoing: 2 };

export interface BlocksConfig {
  /** The root level's cell. */
  dx0: number;
  /** The coordinates of the box's low corner. */
  origin: [number, number, number];
  /** The faces x-, x+, y-, y+, z-, z+. */
  edges: [Edge, Edge, Edge, Edge, Edge, Edge];
  params?: Partial<Params>;
  /** The most blocks the textures hold. */
  capacity: number;
  /** The cells along a block's side: a multiple of 4, at least 8. 16 unless given (a convergence study changes it and keeps the tree). */
  block?: number;
}

type TexSet = GPUTexture[];

/** One mesh's tables on the GPU. */
interface Tables {
  leaf: GPUBuffer;
  nodes: GPUBuffer;
  uniform: GPUBuffer;
}

export class MetricBlocks {
  readonly params: Params;
  t = 0;
  steps = 0;
  static readonly bytesPerCell = (4 * BLOCK ** 3 + (BLOCK + 4) ** 3) * TEX * 16 / BLOCK ** 3;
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
  /** Slots along x and y of the atlas, and layers of slots along z. */
  private readonly atlas: number;
  private readonly layers: number;

  private constructor(private readonly device: GPUDevice, readonly cfg: BlocksConfig) {
    this.params = { ...DEFAULTS, ...cfg.params, order: 4, upwind: 0, koOrder: 4 };
    this.atlas = Math.ceil(Math.cbrt(cfg.capacity));
    this.layers = Math.ceil(cfg.capacity / this.atlas ** 2);
    this.block = cfg.block ?? BLOCK;
    if (this.block % 4 !== 0 || this.block < 8) throw new Error('A block of the metric has a multiple of 4 cells a side, at least 8.');
    this.pad = this.block + 4;
  }

  static async create(device: GPUDevice, cfg: BlocksConfig, mesh: MetricMesh): Promise<MetricBlocks> {
    if (device.limits.maxStorageTexturesPerShaderStage < TEX) throw new Error(`An evolving metric writes ${TEX} textures in a pass; this GPU allows ${device.limits.maxStorageTexturesPerShaderStage}.`);
    const m = new MetricBlocks(device, cfg);
    const { atlas: A, layers: Lz, block: BLOCK, pad: PAD } = m;
    const capacity = A * A * Lz;
    const slots = { metric_block: `const BS = ${BLOCK};
const PADW = ${PAD};
` };
    for (let s = 0; s < 4; s++) m.sets.push(Array.from({ length: TEX }, (_, q) => tex3d(device, A * BLOCK, 'rgba32float', `metric blocks set ${s} texture ${q}`, Lz * BLOCK, A * BLOCK)));
    m.ghosted = Array.from({ length: TEX }, (_, q) => tex3d(device, A * PAD, 'rgba32float', `metric blocks with ghosts, texture ${q}`, Lz * PAD, A * PAD));
    const buffer = (label: string, size: number, usage: number) => device.createBuffer({ label, size, usage: usage | GPUBufferUsage.COPY_DST });
    for (let q = 0; q < 2; q++) {
      m.tables.push({
        leaf: buffer(`metric leaves ${q}`, 16 * capacity, GPUBufferUsage.STORAGE),
        // Root blocks, and eight entries for each split block: fewer split blocks than leaves.
        nodes: buffer(`metric tree ${q}`, 4 * (mesh.root[0] * mesh.root[1] * mesh.root[2] + 8 * capacity), GPUBufferUsage.STORAGE),
        uniform: buffer(`metric blocks parameters ${q}`, 96, GPUBufferUsage.UNIFORM),
      });
    }
    m.moveUniform = buffer('metric blocks parameters (re-mesh)', 96, GPUBufferUsage.UNIFORM);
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
    const fill = computePipeline(device, assemble('gr/z4c_blocks_fill.wgsl', slots), 'metric blocks ghosts', { GHOSTS: 2 });
    const move = computePipeline(device, assemble('gr/z4c_blocks_fill.wgsl', slots), 'metric blocks re-mesh', { GHOSTS: 0 });
    const rhs = computePipeline(device, assemble('gr/z4c_blocks_rhs.wgsl', slots), 'metric blocks rate');
    const combine = computePipeline(device, assemble('gr/z4c_combine.wgsl'), 'metric sum');
    const views = Object.fromEntries(m.ghosted.map((t, q) => [1 + q, t.createView()]));
    const reducer = Reducer.create(
      device, [A * BLOCK, A * BLOCK, Lz * BLOCK], [SUM, SUM, SUM, SUM, SUM, SUM, SUM, SUM, SUM, MIN, MAX], 'gr/z4c_blocks_norms.wgsl', slots,
      m.tables.map((t) => ({ 0: t.uniform, ...views, 7: t.leaf })), 'metric blocks norms',
    );
    const prober = computePipeline(device, assemble('gr/z4c_blocks_probe.wgsl', slots), 'metric blocks probe');
    const weyl = computePipeline(device, assemble('gr/z4c_blocks_weyl.wgsl', slots), 'metric blocks Weyl tensor');
    [m.fill, m.move, m.rhs, m.combine, m.reducer, m.prober, m.weylPass] = await Promise.all([fill, move, rhs, combine, reducer, prober, weyl]);
    return m;
  }

  private uniformData(mesh: MetricMesh, destCount: number): ArrayBuffer {
    const { cfg, params: p } = this;
    const b = new ArrayBuffer(96);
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
    this.device.queue.writeBuffer(t.uniform, 0, this.uniformData(mesh, mesh.leaves.length));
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

  /** The cells of set `a` with their ghost layers, into the ghosted textures. */
  private ghosts(pass: GPUComputePassEncoder, a: number) {
    const t = this.tables[this.now];
    pass.setPipeline(this.fill);
    pass.setBindGroup(0, this.group(`g${this.now}${a}`, () => bindGroupUsed(this.device, this.fill, { 0: t.uniform, ...this.views(this.sets[a], 1), 7: t.leaf, 8: t.nodes, 9: t.leaf, ...this.views(this.ghosted, 13) }, 'metric blocks ghosts')));
    pass.dispatchWorkgroups(...this.dispatch(this.pad));
  }

  /** out = rate(a). */
  private rate(pass: GPUComputePassEncoder, a: number, out: number) {
    this.ghosts(pass, a);
    const t = this.tables[this.now];
    pass.setPipeline(this.rhs);
    pass.setBindGroup(0, this.group(`r${this.now}${out}`, () => bindGroupUsed(this.device, this.rhs, { 0: t.uniform, ...this.views(this.ghosted, 1), 7: t.leaf, ...this.views(this.sets[out], 13) }, 'metric blocks rate')));
    pass.dispatchWorkgroups(...this.dispatch(this.block));
  }

  /** out = a + s b (the coefficient and whether to enforce the algebraic constraints from sums[sum]). */
  private sum(pass: GPUComputePassEncoder, a: number, b: number, sum: number, out: number) {
    pass.setPipeline(this.combine);
    pass.setBindGroup(0, this.group(`s${a}${b}${sum}${out}`, () => bindGroup(this.device, this.combine, { 0: this.sumUniform, ...this.views(this.sets[a], 1), ...this.views(this.sets[b], 7), ...this.views(this.sets[out], 13), 19: this.sums[sum] }, 'metric blocks sum')));
    pass.dispatchWorkgroups(...this.dispatch(this.block));
  }

  /** Sets every cell of every leaf from `data` (rounded to float32) and enforces the algebraic constraints. */
  set(data: Data): void {
    const { atlas: A, layers: Lz } = this;
    const { dx0, origin } = this.cfg;
    const nx = A * this.block;
    const tex = Array.from({ length: TEX }, () => new Float32Array(4 * nx * nx * Lz * this.block));
    const out = new Float64Array(NF);
    this.mesh.leaves.forEach((leaf, slot) => {
      const dx = dx0 / 2 ** leaf.level;
      const sx = slot % A, sy = Math.floor(slot / A) % A, sz = Math.floor(slot / (A * A));
      for (let k = 0; k < this.block; k++) for (let j = 0; j < this.block; j++) for (let i = 0; i < this.block; i++) {
        out.fill(0);
        data(origin[0] + (leaf.x * this.block + i + 0.5) * dx, origin[1] + (leaf.y * this.block + j + 0.5) * dx, origin[2] + (leaf.z * this.block + k + 0.5) * dx, out);
        const c = sx * this.block + i + nx * (sy * this.block + j + nx * (sz * this.block + k));
        for (let f = 0; f < NF; f++) tex[f >> 2][4 * c + (f & 3)] = out[f];
      }
    });
    const [U, P] = this.order;
    tex.forEach((d, q) => writeTexture(this.device, this.sets[P][q], nx, 4, d, Lz * this.block, nx));
    const enc = this.device.createCommandEncoder();
    const pass = enc.beginComputePass();
    this.sum(pass, P, P, 5, U);
    pass.end();
    this.device.queue.submit([enc.finish()]);
    this.t = 0;
    this.steps = 0;
  }

  /** `count` steps of dt, in one submission. */
  step(dt: number, count = 1): void {
    this.writeSums(dt);
    const HALF = 0, FULL = 1, SIXTH = 2, TWO = 3, ONE = 4;
    const enc = this.device.createCommandEncoder();
    const pass = enc.beginComputePass();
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
    this.device.queue.submit([enc.finish()]);
    this.t += dt * count;
    this.steps += count;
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
    pass.setBindGroup(0, this.group(`m${this.now}${U}${P}`, () => bindGroupUsed(this.device, this.move, { 0: this.moveUniform, ...this.views(this.sets[U], 1), 7: old.leaf, 8: old.nodes, 9: this.tables[this.now].leaf, ...this.views(this.sets[P], 13) }, 'metric blocks re-mesh')));
    pass.dispatchWorkgroups(...this.dispatch(this.block, mesh.leaves.length));
    pass.end();
    this.device.queue.submit([enc.finish()]);
    this.order = [P, U, Q, R];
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
      this.device.queue.writeBuffer(this.tables[this.now].uniform, 0, this.uniformData(this.mesh, this.mesh.leaves.length));
    }
    const d = this.device;
    const enc = d.createCommandEncoder();
    const pass = enc.beginComputePass();
    this.ghosts(pass, this.order[0]);
    this.reducer.encode(pass, this.now);
    pass.end();
    const buf = d.createBuffer({ size: 64, usage: GPUBufferUsage.COPY_DST | GPUBufferUsage.MAP_READ });
    enc.copyBufferToBuffer(this.reducer.result, 0, buf, 0, 44);
    d.queue.submit([enc.finish()]);
    await buf.mapAsync(GPUMapMode.READ);
    const r = Array.from(new Float32Array(buf.getMappedRange(), 0, 11));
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
   * The Weyl tensor at points: 12 numbers a point, the electric part (xx, xy, xz, yy, yz, zz)
   * then the magnetic. Formed on every leaf's cells (into textures the step uses as scratch),
   * then interpolated as `probe` does.
   */
  async weyl(points: readonly (readonly [number, number, number])[]): Promise<Float32Array> {
    const [U, , , R] = this.order;
    const t = this.tables[this.now];
    const enc = this.device.createCommandEncoder();
    const pass = enc.beginComputePass();
    this.ghosts(pass, U);
    pass.setPipeline(this.weylPass);
    pass.setBindGroup(0, this.group(`w${this.now}${R}`, () => bindGroupUsed(this.device, this.weylPass, { 0: t.uniform, ...this.views(this.ghosted, 1), 7: t.leaf, ...this.views(this.sets[R].slice(0, 3), 13) }, 'metric blocks Weyl tensor')));
    pass.dispatchWorkgroups(...this.dispatch(this.block));
    pass.end();
    this.device.queue.submit([enc.finish()]);
    const raw = await this.probe(points, this.sets[R]);
    const out = new Float32Array(12 * points.length);
    for (let i = 0; i < points.length; i++) out.set(raw.subarray(24 * i, 24 * i + 12), 12 * i);
    return out;
  }

  async flush(): Promise<void> {
    await this.device.queue.onSubmittedWorkDone();
  }

  destroy(): void {
    for (const s of [...this.sets, this.ghosted]) for (const t of s) t.destroy();
    for (const t of this.tables) for (const b of [t.leaf, t.nodes, t.uniform]) b.destroy();
    for (const b of [this.moveUniform, this.sumUniform, ...this.sums]) b.destroy();
  }
}
