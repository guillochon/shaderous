// An evolving metric on the GPU, in vacuum, on a uniform grid (plans/evolving-metric.md
// stage 2): the Z4c equations of src/reference/z4c.ts with the stencils stage 1 chose (fourth
// order, centered advection, fourth-derivative dissipation: two cells' reach), stepped by the
// classical Runge-Kutta method. The shaders' arithmetic is generated from the reference's
// kernel (tests/unit/trace_wgsl.ts), so a run here follows the float32 reference to rounding.
//
// Four sets of six rgba32float textures (384 bytes a cell): the state U and three that take
// turns as a stage's state, its rate and the sum of rates. A storage texture of this format
// can only be written, never read and written in one pass, which is what sets the count.
// With `matter` (stage 5; gr/coupled.ts), three more textures hold what gas weighs in the
// equations, which a caller fills before each rate through `onRate`.
import { bindGroup, bindGroupUsed, computePipeline, readTexture, tex3d, writeTexture } from '../gpu/device';
import { MAX, MIN, Reducer, SUM } from '../gpu/reduce';
import { METRIC_MATTER_BINDING, assemble, matterSlot } from '../gpu/shaders';
import { DEFAULTS, NF, type Data, type Edge, type Params } from '../reference/z4c';
import { ABOUT_CELLS, ABOUT_REACH, ABOUT_SIDE, fieldSign, type MetricAbout } from './about';

const TEX = 6;
const EDGE: Record<Edge, number> = { periodic: 0, mirror: 1, outgoing: 2 };

export interface MetricConfig {
  /** Cells along x, y, z. */
  n: [number, number, number];
  dx: number;
  /** The coordinates of the box's low corner. */
  origin: [number, number, number];
  /** The faces x-, x+, y-, y+, z-, z+. */
  edges: [Edge, Edge, Edge, Edge, Edge, Edge];
  /** As the reference's; order, upwind and koOrder are fixed at 4, 0 and 4 in the shaders. */
  params?: Partial<Params>;
  /** Gas weighs in the equations: its energy, momentum and stress are read from `MetricGpu.matter`. */
  matter?: boolean;
}

export interface MetricNorms {
  /** Root mean squares beyond rMin: the Hamiltonian and momentum constraints, Gamma~ against the metric's, Theta. */
  ham: number;
  mom: number;
  z: number;
  theta: number;
  /** The least lapse, and the greatest size of any stored field, over the whole grid. */
  alphaMin: number;
  largest: number;
  finite: boolean;
}

type TexSet = GPUTexture[];

/** What the norms' channels are: nine sums, a least and a greatest. */
const NORMS = [SUM, SUM, SUM, SUM, SUM, SUM, SUM, SUM, SUM, MIN, MAX];

export class MetricGpu {
  readonly params: Params;
  t = 0;
  steps = 0;
  /** GPU bytes held per cell. */
  static readonly bytesPerCell = 4 * TEX * 16;

  private sets: TexSet[] = [];
  /** With `cfg.matter`: (rho_ADM, S_i), (S_xx, S_xy, S_xz, S_yy), (S_yz, S_zz) of every cell (gr/z4c_stress.wgsl). */
  matter: GPUTexture[] = [];
  /** Called before each rate is taken, with the set whose rate it is: fills `matter` for that state. */
  onRate?: (pass: GPUComputePassEncoder, set: number) => void;
  private exporter?: GPUComputePipeline;
  private uniform!: GPUBuffer;
  private sums: GPUBuffer[] = [];
  private rhs!: GPUComputePipeline;
  private combine!: GPUComputePipeline;
  private reducer!: Reducer;
  private groups = new Map<string, GPUBindGroup>();
  private dt = NaN;
  private rMin = NaN;
  private readonly dispatch: [number, number, number];

  private constructor(private readonly device: GPUDevice, readonly cfg: MetricConfig) {
    this.params = { ...DEFAULTS, ...cfg.params, order: 4, upwind: 0, koOrder: 4 };
    this.dispatch = [Math.ceil(cfg.n[0] / 4), Math.ceil(cfg.n[1] / 4), Math.ceil(cfg.n[2] / 4)];
  }

  /** Ask for the rate and the norms, the slowest to compile (12 s and more on a cold shader cache), before the metric is made. */
  static prefetch(device: GPUDevice, matter: boolean) {
    MetricGpu.rate(device, matter).catch(() => {});
    Reducer.prefetch(device, NORMS, 'gr/z4c_norms.wgsl', { metric_matter: matterSlot(matter) }, `metric norms${matter ? ' with gas' : ''}`);
  }

  private static rate(device: GPUDevice, matter: boolean) {
    return computePipeline(device, assemble('gr/z4c_rhs.wgsl', { metric_matter: matterSlot(matter) }), `metric rate${matter ? ' with gas' : ''}`);
  }

  static async create(device: GPUDevice, cfg: MetricConfig): Promise<MetricGpu> {
    if (device.limits.maxStorageTexturesPerShaderStage < TEX) throw new Error(`An evolving metric writes ${TEX} textures in a pass; this GPU allows ${device.limits.maxStorageTexturesPerShaderStage}.`);
    for (const p of ['order', 'upwind', 'koOrder'] as const) {
      const want = { order: 4, upwind: 0, koOrder: 4 }[p];
      if (cfg.params?.[p] !== undefined && cfg.params[p] !== want) throw new Error(`MetricGpu: ${p} is ${want} in the shaders`);
    }
    const m = new MetricGpu(device, cfg);
    const [nx, ny, nz] = cfg.n;
    for (let s = 0; s < 4; s++) m.sets.push(Array.from({ length: TEX }, (_, q) => tex3d(device, nx, 'rgba32float', `metric set ${s} texture ${q}`, nz, ny)));
    m.uniform = device.createBuffer({ label: 'metric parameters', size: 96, usage: GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST });
    for (let q = 0; q < 6; q++) m.sums.push(device.createBuffer({ label: `metric sum ${q}`, size: 16, usage: GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST }));
    m.writeParams(0);
    const slots = { metric_matter: matterSlot(!!cfg.matter) };
    if (cfg.matter) m.matter = [0, 1, 2].map((q) => tex3d(device, nx, 'rgba32float', `metric matter ${q}`, nz, ny));
    const rhs = MetricGpu.rate(device, !!cfg.matter);
    const combine = computePipeline(device, assemble('gr/z4c_combine.wgsl'), 'metric sum');
    const views = (s: TexSet) => Object.fromEntries(s.map((t, q) => [1 + q, t.createView()]));
    const reducer = Reducer.create(
      device, [nx, ny, nz], NORMS, 'gr/z4c_norms.wgsl', slots,
      m.sets.map((s) => ({ 0: m.uniform, ...views(s), ...m.matterViews() })), `metric norms${cfg.matter ? ' with gas' : ''}`,
    );
    [m.rhs, m.combine, m.reducer] = await Promise.all([rhs, combine, reducer]);
    // The sum whose coefficient is 0 serves `set` (enforce what was uploaded).
    device.queue.writeBuffer(m.sums[5], 0, new Float32Array([0]));
    device.queue.writeBuffer(m.sums[5], 4, new Uint32Array([1]));
    return m;
  }

  private writeParams(rMin: number) {
    if (rMin === this.rMin) return;
    this.rMin = rMin;
    const { cfg, params: p } = this;
    const b = new ArrayBuffer(96);
    const i = new Int32Array(b);
    const f = new Float32Array(b);
    i.set(cfg.n, 0);
    f[3] = cfg.dx;
    i.set([EDGE[cfg.edges[0]], EDGE[cfg.edges[2]], EDGE[cfg.edges[4]]], 4);
    f[7] = p.sigma;
    i.set([EDGE[cfg.edges[1]], EDGE[cfg.edges[3]], EDGE[cfg.edges[5]]], 8);
    f[11] = p.kappa1;
    f.set(cfg.origin, 12);
    f[15] = p.kappa2;
    f.set([p.eta, p.z4, p.slicing, p.shift, rMin], 16);
    this.device.queue.writeBuffer(this.uniform, 0, b);
  }

  /** The coefficients of a step's sums: (dt/2, enforced), (dt, enforced), (dt/6, enforced), 2, 1; rounded as the reference rounds them. */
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

  private views(set: number, first: number): Record<number, GPUTextureView> {
    return Object.fromEntries(this.sets[set].map((t, q) => [first + q, t.createView()]));
  }

  private matterViews(): Record<number, GPUTextureView> {
    return Object.fromEntries(this.matter.map((t, q) => [METRIC_MATTER_BINDING + q, t.createView()]));
  }

  /** The textures of a set (0 to 3), and which set holds the state. */
  textures(set: number): readonly GPUTexture[] {
    return this.sets[set];
  }
  get current(): number {
    return this.order[0];
  }

  /** out = rate(a). */
  private rate(pass: GPUComputePassEncoder, a: number, out: number) {
    this.onRate?.(pass, a);
    const key = `r${a}${out}`;
    let g = this.groups.get(key);
    if (!g) this.groups.set(key, (g = bindGroup(this.device, this.rhs, { 0: this.uniform, ...this.views(a, 1), ...this.views(out, 13), ...this.matterViews() }, `metric rate ${key}`)));
    pass.setPipeline(this.rhs);
    pass.setBindGroup(0, g);
    pass.dispatchWorkgroups(...this.dispatch);
  }

  /** out = a + s b, with the coefficient and whether to enforce the algebraic constraints from sums[sum]. */
  private sum(pass: GPUComputePassEncoder, a: number, b: number, sum: number, out: number) {
    const key = `s${a}${b}${sum}${out}`;
    let g = this.groups.get(key);
    if (!g) this.groups.set(key, (g = bindGroup(this.device, this.combine, { 0: this.uniform, ...this.views(a, 1), ...this.views(b, 7), ...this.views(out, 13), 19: this.sums[sum] }, `metric sum ${key}`)));
    pass.setPipeline(this.combine);
    pass.setBindGroup(0, g);
    pass.dispatchWorkgroups(...this.dispatch);
  }

  /** Sets every cell from fields as read() gives them (a saved state's), as they are. */
  load(fields: Float32Array): void {
    const [nx, ny, nz] = this.cfg.n;
    const cells = nx * ny * nz;
    if (fields.length !== NF * cells) throw new Error(`MetricGpu: ${fields.length} numbers for ${NF} fields of ${cells} cells`);
    const [U] = this.order;
    for (let q = 0; q < TEX; q++) {
      const d = new Float32Array(4 * cells);
      for (let f = 4 * q; f < Math.min(NF, 4 * q + 4); f++) for (let c = 0; c < cells; c++) d[4 * c + (f & 3)] = fields[f * cells + c];
      writeTexture(this.device, this.sets[U][q], nx, 4, d, nz, ny);
    }
    this.t = 0;
    this.steps = 0;
  }

  /** Which of the four sets holds the state; the other three in the order a step uses them. */
  private order = [0, 1, 2, 3];

  /** Sets every cell from `data` (rounded to float32) and enforces the algebraic constraints. */
  set(data: Data): void {
    const [nx, ny, nz] = this.cfg.n;
    const { dx, origin } = this.cfg;
    const cells = nx * ny * nz;
    const tex = Array.from({ length: TEX }, () => new Float32Array(4 * cells));
    const out = new Float64Array(NF);
    for (let k = 0; k < nz; k++) {
      for (let j = 0; j < ny; j++) {
        for (let i = 0; i < nx; i++) {
          out.fill(0);
          data(origin[0] + (i + 0.5) * dx, origin[1] + (j + 0.5) * dx, origin[2] + (k + 0.5) * dx, out);
          const c = i + nx * (j + ny * k);
          for (let f = 0; f < NF; f++) tex[f >> 2][4 * c + (f & 3)] = out[f];
        }
      }
    }
    const [U, P] = this.order;
    tex.forEach((d, q) => writeTexture(this.device, this.sets[P][q], nx, 4, d, nz, ny));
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
    this.writeParams(this.rMin);
    const HALF = 0, FULL = 1, SIXTH = 2, TWO = 3, ONE = 4;
    const enc = this.device.createCommandEncoder();
    const pass = enc.beginComputePass();
    for (let q = 0; q < count; q++) {
      const [U, P, Q, R] = this.order;
      this.rate(pass, U, P); //             k1
      this.sum(pass, U, P, HALF, Q); //     y2 = U + dt/2 k1
      this.rate(pass, Q, R); //             k2
      this.sum(pass, P, R, TWO, Q); //      k1 + 2 k2
      this.sum(pass, U, R, HALF, P); //     y3 = U + dt/2 k2
      this.rate(pass, P, R); //             k3
      this.sum(pass, Q, R, TWO, P); //      k1 + 2 k2 + 2 k3
      this.sum(pass, U, R, FULL, Q); //     y4 = U + dt k3
      this.rate(pass, Q, R); //             k4
      this.sum(pass, P, R, ONE, Q); //      k1 + 2 k2 + 2 k3 + k4
      this.sum(pass, U, Q, SIXTH, P); //    U + dt/6 (...)
      this.order = [P, U, Q, R];
    }
    pass.end();
    this.device.queue.submit([enc.finish()]);
    this.t += dt * count;
    this.steps += count;
  }

  /**
   * The metric as the gas reads it, and how fast it changes (gr/z4c_export.wgsl), into six
   * textures: the stored metric's three and its rate's three (gr/stored.ts).
   */
  async prepareGas(gamma: number): Promise<void> {
    this.exporter ??= await computePipeline(this.device, assemble('gr/z4c_export.wgsl'), 'metric export');
    this.stress ??= await computePipeline(this.device, assemble('gr/z4c_stress.wgsl'), 'metric stress', { GAMMA: gamma });
  }
  private stress?: GPUComputePipeline;
  private gasIds = new WeakMap<GPUTexture, number>();
  private gasCount = 0;
  /** Fill `matter` from the gas's state (u1, u2: hydro/sr.wgsl on a stored metric) and the fields of `set`. */
  encodeStress(pass: GPUComputePassEncoder, set: number, u1: GPUTexture, u2: GPUTexture): void {
    if (!this.stress) throw new Error('MetricGpu: prepareGas first');
    let id = this.gasIds.get(u1);
    if (id === undefined) this.gasIds.set(u1, (id = this.gasCount++));
    const key = `t${set}g${id}`;
    let g = this.groups.get(key);
    if (!g) {
      const v = this.views(set, 1);
      this.groups.set(key, (g = bindGroupUsed(this.device, this.stress, { 0: this.uniform, ...v, 7: u1.createView(), 8: u2.createView(), ...Object.fromEntries(this.matter.map((t, q) => [13 + q, t.createView()])) }, `metric stress ${key}`)));
    }
    pass.setPipeline(this.stress);
    pass.setBindGroup(0, g);
    pass.dispatchWorkgroups(...this.dispatch);
  }
  exportTo(out: readonly GPUTexture[]): void {
    if (!this.exporter) throw new Error('MetricGpu: prepareGas first');
    this.writeParams(this.rMin);
    const [U, , , R] = this.order;
    const enc = this.device.createCommandEncoder();
    const pass = enc.beginComputePass();
    this.rate(pass, U, R);
    const key = `x${U}${R}`;
    let g = this.groups.get(key);
    if (!g || this.exported !== out) {
      const b = this.views(R, 7);
      g = bindGroupUsed(this.device, this.exporter, { 0: this.uniform, ...this.views(U, 1), ...b, ...Object.fromEntries(out.map((t, q) => [13 + q, t.createView()])) }, `metric export ${key}`);
      if (this.exported !== out) for (const k of [...this.groups.keys()]) if (k.startsWith('x')) this.groups.delete(k);
      this.exported = out;
      this.groups.set(key, g);
    }
    pass.setPipeline(this.exporter);
    pass.setBindGroup(0, g);
    pass.dispatchWorkgroups(...this.dispatch);
    pass.end();
    this.device.queue.submit([enc.finish()]);
  }
  private exported?: readonly GPUTexture[];

  /** The fields of every cell, field by field (as the reference's arrays without their ghost layers). */
  async read(): Promise<Float32Array> {
    const [nx, ny, nz] = this.cfg.n;
    const cells = nx * ny * nz;
    const out = new Float32Array(NF * cells);
    const tex = await Promise.all(this.sets[this.order[0]].map((t) => readTexture(this.device, t, nx, 4, nz, ny)));
    for (let f = 0; f < NF; f++) {
      const d = tex[f >> 2];
      for (let c = 0; c < cells; c++) out[f * cells + c] = d[4 * c + (f & 3)];
    }
    return out;
  }

  /**
   * The fields on the cells about cell `c`, for the query readout's equations (gr/about.ts):
   * read from the state's textures, a cell past a mirror its image with each component's sign
   * there, one past another face the last cell inside (the rate there is the face's own rule).
   */
  async about(c: readonly [number, number, number]): Promise<MetricAbout> {
    const { n, dx, origin, edges } = this.cfg;
    const R = ABOUT_REACH;
    const lo = c.map((v, a) => Math.max(0, Math.min(n[a] - 1, v - R)));
    const hi = c.map((v, a) => Math.max(0, Math.min(n[a] - 1, v + R)));
    const w = lo.map((v, a) => hi[a] - v + 1);
    const perImage = 256 * w[1];
    const size = perImage * w[2];
    const d = this.device;
    const buf = d.createBuffer({ size: 6 * size, usage: GPUBufferUsage.COPY_DST | GPUBufferUsage.MAP_READ });
    const enc = d.createCommandEncoder();
    this.sets[this.order[0]].forEach((t, q) => enc.copyTextureToBuffer({ texture: t, origin: lo as [number, number, number] }, { buffer: buf, offset: q * size, bytesPerRow: 256, rowsPerImage: w[1] }, w as [number, number, number]));
    d.queue.submit([enc.finish()]);
    await buf.mapAsync(GPUMapMode.READ);
    const raw = new Float32Array(buf.getMappedRange().slice(0));
    buf.unmap();
    buf.destroy();
    const u = new Float32Array(NF * ABOUT_CELLS);
    const at = [0, 0, 0];
    const sign: [number, number, number] = [1, 1, 1];
    for (let p = 0; p < ABOUT_CELLS; p++) {
      const o = [p % ABOUT_SIDE, Math.floor(p / ABOUT_SIDE) % ABOUT_SIDE, Math.floor(p / (ABOUT_SIDE * ABOUT_SIDE))];
      for (let a = 0; a < 3; a++) {
        let i = c[a] + o[a] - R;
        sign[a] = 1;
        if (i < 0 && edges[2 * a] === 'mirror') [i, sign[a]] = [-1 - i, -1];
        else if (i >= n[a] && edges[2 * a + 1] === 'mirror') [i, sign[a]] = [2 * n[a] - 1 - i, -1];
        else if (edges[2 * a] === 'periodic') i = ((i % n[a]) + n[a]) % n[a];
        at[a] = Math.max(lo[a], Math.min(hi[a], i)) - lo[a];
      }
      for (let f = 0; f < NF; f++) u[f * ABOUT_CELLS + p] = fieldSign(f, sign) * raw[(f >> 2) * (size / 4) + (perImage / 4) * at[2] + 64 * at[1] + 4 * at[0] + (f & 3)];
    }
    return { u, dx, at: [origin[0] + (c[0] + 0.5) * dx, origin[1] + (c[1] + 0.5) * dx, origin[2] + (c[2] + 0.5) * dx], params: this.params };
  }

  /**
   * The fields as they stand, to sample at points on the CPU (gr/z4c_holes.ts Sampled): the
   * cubic through the four cell centers about a point along each axis, the box's last cells
   * standing in beyond its edges.
   */
  async snapshot(): Promise<{ probe(points: readonly (readonly [number, number, number])[]): Promise<Float32Array>; extent: { lo: [number, number, number]; hi: [number, number, number]; edges: readonly string[] } }> {
    const u = await this.read();
    const { n, dx, origin, edges } = this.cfg;
    const cells = n[0] * n[1] * n[2];
    const w = (x: number) => [(-x * (x - 1) * (x - 2)) / 6, ((x + 1) * (x - 1) * (x - 2)) / 2, (-(x + 1) * x * (x - 2)) / 2, ((x + 1) * x * (x - 1)) / 6];
    const clamp = (i: number, m: number) => Math.min(Math.max(i, 0), m - 1);
    return {
      extent: { lo: [origin[0], origin[1], origin[2]], hi: [origin[0] + n[0] * dx, origin[1] + n[1] * dx, origin[2] + n[2] * dx], edges },
      probe: async (points) => {
        const out = new Float32Array(NF * points.length);
        points.forEach((p, q) => {
          const f = [0, 1, 2].map((a) => (p[a] - origin[a]) / dx - 0.5);
          const i0 = f.map(Math.floor);
          const ws = f.map((v, a) => w(v - i0[a]));
          for (let c = 0; c < 4; c++) for (let b = 0; b < 4; b++) for (let a = 0; a < 4; a++) {
            const wt = ws[0][a] * ws[1][b] * ws[2][c];
            const at = clamp(i0[0] - 1 + a, n[0]) + n[0] * (clamp(i0[1] - 1 + b, n[1]) + n[1] * clamp(i0[2] - 1 + c, n[2]));
            for (let k = 0; k < NF; k++) out[NF * q + k] += wt * u[k * cells + at];
          }
        });
        return out;
      },
    };
  }

  /** The constraints' norms beyond rMin from the origin, and the state's extremes. */
  async norms(rMin = 0): Promise<MetricNorms> {
    this.writeParams(rMin);
    const d = this.device;
    const enc = d.createCommandEncoder();
    const pass = enc.beginComputePass();
    this.onRate?.(pass, this.order[0]);
    this.reducer.encode(pass, this.order[0]);
    pass.end();
    const buf = d.createBuffer({ size: 64, usage: GPUBufferUsage.COPY_DST | GPUBufferUsage.MAP_READ });
    enc.copyBufferToBuffer(this.reducer.result, 0, buf, 0, 44);
    d.queue.submit([enc.finish()]);
    await buf.mapAsync(GPUMapMode.READ);
    const r = Array.from(new Float32Array(buf.getMappedRange(), 0, 11));
    buf.unmap();
    buf.destroy();
    const n = Math.max(1, r[8]);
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

  /** Waits until the GPU has done what was submitted (for timing). */
  async flush(): Promise<void> {
    await this.device.queue.onSubmittedWorkDone();
  }

  destroy(): void {
    for (const s of this.sets) for (const t of s) t.destroy();
    for (const t of this.matter) t.destroy();
    this.uniform.destroy();
    for (const b of this.sums) b.destroy();
  }
}
