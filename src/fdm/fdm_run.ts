// Fuzzy dark matter: a wavefunction evolved under the Schrodinger-Poisson equations on a
// periodic uniform grid, with the spectral kick-drift-kick scheme of jaxion
// (github.com/JaxionProject/jaxion; float64 mirror in reference/fdm.ts):
//
//   kick   psi *= exp(-i (m / hbar) V dt / 2)
//   drift  psi_k *= exp(-i dt k^2 / (2 m / hbar))          (Fourier space)
//   V      laplacian(V) = 4 pi G (|psi|^2 - mean)          (Fourier space)
//   kick   psi *= exp(-i (m / hbar) V dt / 2)
//
// The FFTs run one axis at a time on whole lines held in workgroup memory (fdm/fft.wgsl), so a
// 3D transform is three passes over the grid; the multiplications in Fourier space ride on the
// last axis's pass, and the kicks and the Poisson source on the passes before and after. A step
// is ten passes. Within a batch of steps, the closing half kick of one step and the opening
// half kick of the next are one kick. The batch's last kick also scales psi back to the norm it
// started with, which the evolution keeps exactly and float32 does not (fdm/point.wgsl).
//
// The run belongs to a uniform grid (Sim, with SimConfig.problem.quantum), as an evolving
// metric does (gr/metric_run.ts): the grid's gas is not stepped. After each batch,
// fdm/derive.wgsl writes the wavefunction as a fluid where the grid keeps its gas (U1, U2), its
// gravity field and its potential, so the view, the diagnostics and the query tool read it as
// they read gas.
import { assemble } from '../gpu/shaders';
import { bindGroup, computePipeline } from '../gpu/device';
import { Reducer, SUM } from '../gpu/reduce';
import { beginPass } from '../gpu/timing';
import type { Problem } from '../problems/types';
import { fdmTimestep } from './units';

/** Size of the Fdm uniform block (fdm/common.wgsl). */
const FDM_BYTES = 48;

/** Values the FFT pass holds per workgroup (fdm/fft.wgsl): the largest grid it can transform. */
export const FFT_TOTAL = 512;

/** The FFT's twiddle factors exp(-2 pi i m / n), m < n / 2, as interleaved float32 pairs. */
function twiddleTable(n: number): Float32Array<ArrayBuffer> {
  const tw = new Float32Array(n);
  for (let m = 0; m < n / 2; m++) tw.set([Math.cos((-2 * Math.PI * m) / n), Math.sin((-2 * Math.PI * m) / n)], 2 * m);
  return tw;
}

/** What the run is drawn into: the grid's state (each parity's U1, U2), gravity field and potential. */
export interface FdmTargets {
  state: [GPUTexture, GPUTexture][];
  gfield: GPUTexture;
  phi: GPUTexture;
}

/** What the run reads of its grid's configuration. */
export interface FdmSettings {
  problem: Problem;
  params: Record<string, number>;
  /** the safety factor of jaxion's step */
  cfl: number;
  /** G, or 0 with gravity off */
  G: number;
}

/** Why a grid cannot carry a wavefunction, or null if it can. */
export function fdmGridIssue(n: number, ndim: number, amrLevels: number, limits?: GPUSupportedLimits): string | null {
  if (ndim !== 3 || amrLevels > 0) return 'runs on a uniform 3D grid';
  if ((n & (n - 1)) !== 0 || n < 16 || n > FFT_TOTAL) return `needs a power of two from 16 to ${FFT_TOTAL} cells per side, not ${n}`;
  const bytes = 8 * n ** 3;
  if (limits && (bytes > limits.maxStorageBufferBindingSize || bytes > limits.maxBufferSize)) {
    return `a ${n}³ wavefunction (${(bytes / 2 ** 20).toFixed(0)} MB) is more than this GPU binds in one buffer: pick a lower resolution`;
  }
  return null;
}

export class FdmRun {
  /** GPU bytes per cell: the wavefunction and the auxiliary field, one complex float32 each. */
  static readonly cellBytes = 16;

  readonly device: GPUDevice;
  readonly n: number;
  readonly dx: number;
  private readonly box: number;
  private settings: FdmSettings;

  /** m / hbar */
  private m = 0;
  /** time and steps taken */
  t = 0;
  steps = 0;
  /** the step, and the time it was cut to reach (a whole number of steps from where it was set) */
  dt = 0;
  private aim = Infinity;
  rhoMean = 0;

  /** Fdm blocks: kicks of half a step and of a whole one (otherwise the same). */
  private fdmHalf: GPUBuffer;
  private fdmFull: GPUBuffer;
  private psi: GPUBuffer;
  private aux: GPUBuffer;
  /** the FFT's twiddle factors (fdm/fft.wgsl) */
  private twiddles: GPUBuffer;

  /** The five passes of a drift (the first kicks), and of a Poisson solve. */
  private drift: GPUComputePipeline[] = [];
  private poisson: GPUComputePipeline[] = [];
  private gDrift: GPUBindGroup[] = [];
  private gPoisson: GPUBindGroup[] = [];
  /** the drift's first pass with a half kick (the first step of a batch) */
  private gDriftHalf!: GPUBindGroup;
  private pKick!: GPUComputePipeline;
  private pSource!: GPUComputePipeline;
  private gKick!: GPUBindGroup;
  private gSource!: GPUBindGroup;
  private pDerive!: GPUComputePipeline;
  /** the derive pass into each parity of the grid's state */
  private gDerive: GPUBindGroup[] = [];
  /** the norm, sum of |psi|^2 (fdm/norm.wgsl), and its value at the start */
  private redNorm!: Reducer;
  private norm0: GPUBuffer;

  private constructor(device: GPUDevice, n: number, box: number, settings: FdmSettings) {
    this.device = device;
    this.n = n;
    this.box = box;
    this.dx = box / n;
    this.settings = settings;
    const d = device;
    const bytes = 8 * n ** 3;
    const storage = GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_SRC | GPUBufferUsage.COPY_DST;
    this.fdmHalf = d.createBuffer({ size: FDM_BYTES, usage: GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST });
    this.fdmFull = d.createBuffer({ size: FDM_BYTES, usage: GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST });
    this.psi = d.createBuffer({ label: 'psi', size: bytes, usage: storage });
    this.aux = d.createBuffer({ label: 'Poisson source and potential', size: bytes, usage: storage });
    this.norm0 = d.createBuffer({ label: 'starting norm', size: 4, usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST });
    const tw = twiddleTable(n);
    this.twiddles = d.createBuffer({ label: 'twiddles', size: tw.byteLength, usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST });
    d.queue.writeBuffer(this.twiddles, 0, tw);
  }

  static async create(device: GPUDevice, n: number, box: number, settings: FdmSettings, targets: FdmTargets): Promise<FdmRun> {
    if (!settings.problem.quantum) throw new Error(`${settings.problem.label} has no wavefunction to evolve`);
    device.pushErrorScope('out-of-memory');
    const run = new FdmRun(device, n, box, settings);
    const oom = await device.popErrorScope();
    if (oom) {
      run.destroy();
      throw new Error(`out of GPU memory for a ${n}³ wavefunction: ${oom.message}`);
    }
    const d = device;
    const code = assemble('fdm/fft.wgsl');
    const pass = (label: string, c: Record<string, number>) => computePipeline(d, code, label, c);
    // psi: forward x (kicked first), forward y, z (forward, drift, inverse), inverse y, inverse x
    // (then the Poisson source); the auxiliary field: the same, with -1 / k^2 for the drift.
    const five = (field: number, label: string) =>
      Promise.all([
        pass(`${label} x`, { AXIS: 0, FIELD: field, OP: 0, KICK: field === 0 ? 1 : 0 }),
        pass(`${label} y`, { AXIS: 1, FIELD: field, OP: 0 }),
        pass(`${label} z`, { AXIS: 2, FIELD: field, OP: 2 }),
        pass(`${label} inverse y`, { AXIS: 1, FIELD: field, OP: 1 }),
        pass(`${label} inverse x`, { AXIS: 0, FIELD: field, OP: 1, SOURCE: field === 0 ? 1 : 0 }),
      ]);
    const point = assemble('fdm/point.wgsl');
    [run.drift, run.poisson, run.pKick, run.pSource, run.pDerive, run.redNorm] = await Promise.all([
      five(0, 'drift'),
      five(1, 'Poisson'),
      computePipeline(d, point, 'kick', { MODE: 0 }),
      computePipeline(d, point, 'Poisson source', { MODE: 1 }),
      computePipeline(d, assemble('fdm/derive.wgsl'), 'wavefunction as a fluid'),
      Reducer.create(d, [n, n, n], [SUM], 'fdm/norm.wgsl', {}, [{ 0: run.fdmFull, 1: run.psi }], 'norm'),
    ]);
    const io = (p: GPUComputePipeline, fdm: GPUBuffer) => bindGroup(d, p, { 0: fdm, 1: run.psi, 2: run.aux, 3: run.redNorm.result, 4: run.norm0 });
    const fft = (p: GPUComputePipeline, fdm: GPUBuffer) => bindGroup(d, p, { 0: fdm, 1: run.psi, 2: run.aux, 3: run.twiddles });
    run.gDrift = run.drift.map((p) => fft(p, run.fdmFull));
    run.gDriftHalf = fft(run.drift[0], run.fdmHalf);
    run.gPoisson = run.poisson.map((p) => fft(p, run.fdmFull));
    run.gKick = io(run.pKick, run.fdmHalf);
    run.gSource = io(run.pSource, run.fdmFull);
    const v = (x: GPUTexture) => x.createView();
    run.gDerive = targets.state.map(([u1, u2]) =>
      bindGroup(d, run.pDerive, { 0: run.fdmFull, 1: run.psi, 2: run.aux, 3: v(u1), 4: v(u2), 5: v(targets.gfield), 6: v(targets.phi) }),
    );
    return run;
  }

  /** The grid's configuration changed (the CFL number, G): take it up from the next step. */
  configure(settings: FdmSettings) {
    this.settings = settings;
    this.aim = NaN;
  }

  /**
   * The step for running toward `stop`: jaxion's (with the CFL number as its safety factor),
   * shortened so that a whole number of steps lands on `stop` when it is finite.
   */
  private stepFor(stop: number): number {
    const s = this.settings;
    const m = s.problem.quantum!.mPerHbar(s.params);
    const nominal = fdmTimestep(s.cfl, m, this.dx);
    const rest = stop - this.t;
    return Number.isFinite(stop) && rest > 1e-9 * Math.abs(stop) ? rest / Math.ceil(rest / nominal - 1e-6) : nominal;
  }

  private retime(stop: number) {
    this.m = this.settings.problem.quantum!.mPerHbar(this.settings.params);
    this.dt = this.stepFor(stop);
    this.aim = stop;
    this.device.queue.writeBuffer(this.fdmHalf, 0, this.packFdm(0.5 * this.dt));
    this.device.queue.writeBuffer(this.fdmFull, 0, this.packFdm(this.dt));
  }

  /** The step the next advance toward `stop` will take, without changing the GPU buffers. */
  nextDt(stop = Infinity): number {
    return !Number.isNaN(this.aim) && stop === this.aim && this.dt > 0 ? this.dt : this.stepFor(stop);
  }

  /** The Fdm block, with a kick of `kick`. Layout must match fdm/common.wgsl. */
  private packFdm(kick: number): ArrayBuffer {
    const buf = new ArrayBuffer(FDM_BYTES);
    new Uint32Array(buf).set([this.n, Math.log2(this.n), 0, 0]);
    new Float32Array(buf).set([(2 * Math.PI) / this.box, this.m, this.dt, kick, 4 * Math.PI * this.settings.G, this.rhoMean, this.dx, 0], 4);
    return buf;
  }

  /** Whether the run has reached `stop` (to within a part in 1e9). */
  reached(stop: number): boolean {
    return this.t >= stop - 1e-9 * Math.max(1, Math.abs(stop));
  }

  /**
   * Whether the run is held: at `stop` (a hard stop, landed on), or at the step boundary nearest
   * to `frame` (a movie's frame time, where no step is shortened: hydro/clock.wgsl).
   */
  held(stop: number, frame = Infinity): boolean {
    return this.reached(stop) || (Number.isFinite(frame) && frame - this.t < 0.5 * this.nextDt(stop));
  }

  /** Solve for the potential of the current wavefunction (with the current G) and draw it into parity `cur`. */
  refreshPotential(cur: number) {
    this.m = this.settings.problem.quantum!.mPerHbar(this.settings.params);
    this.device.queue.writeBuffer(this.fdmHalf, 0, this.packFdm(0.5 * this.dt));
    this.device.queue.writeBuffer(this.fdmFull, 0, this.packFdm(this.dt));
    const enc = this.device.createCommandEncoder();
    const pass = beginPass(enc);
    this.points(pass, this.pSource, this.gSource);
    this.poisson.forEach((p, i) => this.lines(pass, p, this.gPoisson[i]));
    this.encodeDerive(pass, cur);
    pass.end();
    this.device.queue.submit([enc.finish()]);
  }

  /** Load the preset's (or a saved) wavefunction, solve for its potential and draw it into parity `cur`. */
  reset(cur: number, saved?: { psi: Float32Array; time: number; steps: number }) {
    const s = this.settings;
    const n = this.n;
    let psi: Float32Array<ArrayBuffer>;
    let mass = 0;
    if (saved) {
      psi = new Float32Array(saved.psi.length);
      psi.set(saved.psi);
      for (let o = 0; o < psi.length; o += 2) mass += psi[o] * psi[o] + psi[o + 1] * psi[o + 1];
    } else {
      const fn = s.problem.quantum!.psi(n, s.params);
      const half = this.box / 2;
      psi = new Float32Array(2 * n ** 3);
      for (let k = 0, o = 0; k < n; k++) {
        const z = (k + 0.5) * this.dx - half;
        for (let j = 0; j < n; j++) {
          const y = (j + 0.5) * this.dx - half;
          for (let i = 0; i < n; i++, o += 2) {
            const [re, im] = fn((i + 0.5) * this.dx - half, y, z);
            psi[o] = re;
            psi[o + 1] = im;
            mass += re * re + im * im;
          }
        }
      }
    }
    this.device.queue.writeBuffer(this.psi, 0, psi);
    // The evolution is unitary: the mean density stays what it starts as.
    this.rhoMean = mass / n ** 3;
    this.t = saved?.time ?? 0;
    this.steps = saved?.steps ?? 0;
    this.retime(Infinity);
    // The norm to keep, measured as it will be measured each batch; then the potential.
    const enc = this.device.createCommandEncoder();
    const pass = beginPass(enc);
    this.redNorm.encode(pass);
    pass.end();
    enc.copyBufferToBuffer(this.redNorm.result, 0, this.norm0, 0, 4);
    const second = beginPass(enc);
    this.points(second, this.pSource, this.gSource);
    this.poisson.forEach((p, i) => this.lines(second, p, this.gPoisson[i]));
    this.encodeDerive(second, cur);
    second.end();
    this.device.queue.submit([enc.finish()]);
  }

  private lines(pass: GPUComputePassEncoder, p: GPUComputePipeline, g: GPUBindGroup) {
    // n^3 / 512 workgroups, at most 32768 below 512^3; a 512^3 grid takes a second row.
    const groups = this.n ** 3 / FFT_TOTAL;
    pass.setPipeline(p);
    pass.setBindGroup(0, g);
    pass.dispatchWorkgroups(Math.min(groups, 32768), Math.ceil(groups / 32768));
  }

  private points(pass: GPUComputePassEncoder, p: GPUComputePipeline, g: GPUBindGroup) {
    pass.setPipeline(p);
    pass.setBindGroup(0, g);
    pass.dispatchWorkgroups(this.n ** 2 / 256, this.n);
  }

  private encodeDerive(pass: GPUComputePassEncoder, cur: number) {
    pass.setPipeline(this.pDerive);
    pass.setBindGroup(0, this.gDerive[cur]);
    pass.dispatchWorkgroups(this.n / 8, this.n / 8, this.n / 4);
  }

  /**
   * Encode up to `count` steps toward `stop` (none past it, nor past the step boundary nearest
   * a soft `frame` stop), then draw the wavefunction into parity `cur` of the grid. Returns the
   * steps taken.
   */
  encodeSteps(enc: GPUCommandEncoder, count: number, stop: number, cur: number, frame = Infinity): number {
    if (this.reached(stop)) return 0;
    if (stop !== this.aim) this.retime(stop);
    if (Number.isFinite(frame) && frame - this.t < 0.5 * this.dt) return 0;
    const toStop = Number.isFinite(stop) ? Math.max(1, Math.round((stop - this.t) / this.dt)) : Infinity;
    const toFrame = Number.isFinite(frame) ? Math.max(1, Math.ceil((frame - this.t) / this.dt - 0.5 + 1e-6)) : Infinity;
    const k = Math.min(count, toStop, toFrame);
    if (!(k > 0)) return 0;
    const pass = beginPass(enc);
    for (let i = 0; i < k; i++) {
      // The drift, kicked first by half a step at the start of the batch and by a whole one
      // after (the closing half kick of the step before, with the opening one of this step).
      this.drift.forEach((p, a) => this.lines(pass, p, a === 0 && i === 0 ? this.gDriftHalf : this.gDrift[a]));
      this.poisson.forEach((p, a) => this.lines(pass, p, this.gPoisson[a]));
    }
    // The closing half kick, which also puts the norm back.
    this.redNorm.encode(pass);
    this.points(pass, this.pKick, this.gKick);
    this.encodeDerive(pass, cur);
    pass.end();
    this.t += k * this.dt;
    this.steps += k;
    // (Exactly on the stop, not a rounding short of it.)
    if (Number.isFinite(stop) && Math.abs(this.t - stop) < 1e-6 * this.dt) this.t = stop;
    return k;
  }

  /** The wavefunction as (re, im) pairs, x fastest (validation). */
  async readPsi(): Promise<Float32Array> {
    const d = this.device;
    const buf = d.createBuffer({ size: this.psi.size, usage: GPUBufferUsage.COPY_DST | GPUBufferUsage.MAP_READ });
    const enc = d.createCommandEncoder();
    enc.copyBufferToBuffer(this.psi, 0, buf, 0, this.psi.size);
    d.queue.submit([enc.finish()]);
    await buf.mapAsync(GPUMapMode.READ);
    const out = new Float32Array(buf.getMappedRange().slice(0));
    buf.unmap();
    buf.destroy();
    return out;
  }

  /** The potential of the wavefunction as it stands, x fastest (validation). */
  async readPotential(): Promise<Float32Array> {
    const d = this.device;
    const buf = d.createBuffer({ size: this.aux.size, usage: GPUBufferUsage.COPY_DST | GPUBufferUsage.MAP_READ });
    const enc = d.createCommandEncoder();
    enc.copyBufferToBuffer(this.aux, 0, buf, 0, this.aux.size);
    d.queue.submit([enc.finish()]);
    await buf.mapAsync(GPUMapMode.READ);
    const pairs = new Float32Array(buf.getMappedRange().slice(0));
    buf.unmap();
    buf.destroy();
    // (Its real part: fdm/common.wgsl.)
    return pairs.filter((_, i) => i % 2 === 0);
  }

  status(): string {
    return `fuzzy dark matter, m/ħ = ${this.m.toPrecision(3)}`;
  }

  destroy() {
    for (const b of [this.psi, this.aux, this.twiddles, this.norm0, this.fdmHalf, this.fdmFull]) b.destroy();
  }
}
