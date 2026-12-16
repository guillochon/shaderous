// Light particles (plans/hybrid-particles.md part 1): the GPU buffers, the passes that move
// them, and their readback. The grids own when the passes run (src/sim.ts, amr/amr_sim.ts); this
// file owns what the passes are.
//
// Storage is a structure of arrays (particles/common.wgsl): positions with mass, velocities with
// id, accelerations with flags, 48 bytes a particle, `capacity` slots fixed for the run and
// `count` of them in use. The passes are dispatched indirectly from the HEAD buffer's first three
// words, so the GPU can add particles (particles made from the gas) without the CPU knowing how
// many there are.
import { bindGroupUsed as bindGroup, computePipeline, type Bindable } from '../gpu/device';
import { assemble } from '../gpu/shaders';
import type { Slots } from '../gpu/preprocess';

/** Particles a run can hold unless its problem asks for more. */
export const DEFAULT_PARTICLE_CAPACITY = 65536;
/** Flags (particles/common.wgsl). */
export const PF_DEAD = 1;
export const PF_FIXED = 2;
export const PF_SINK = 4;
export const PF_TOOL = 8;
export const PF_GONE = 16;
/** a star made from the gas by the Schmidt law (Problem.stars): it takes no gas */
export const PF_STAR = 32;
/** A tool's tracer that moves with the gas, at its velocity (particles/kick.wgsl). */
export const PF_WITH_GAS = 64;
/** HEAD words (particles/common.wgsl). */
const PH_COUNT = 3;
const PH_NEXT_ID = 7;
const PH_WORDS = 16;
/** Workgroups of the reduction's first stage, and its channels (particles/reduce.wgsl). */
const RED_GROUPS = 256;
const PART_SUMS = 16;
/** Words of each sink's sums (particles/sinks_common.wgsl SACC_WORDS). */
const SACC_WORDS = 28;
/** Words of each sink's copy for the second kick (particles/sinks_common.wgsl INFO_WORDS). */
const INFO_WORDS = 8;
/** The candidates' words (particles/sinks_common.wgsl CAND_MAX x CAND_WORDS). */
const CAND_WORDS_ALL = 64 * 12 + 8192 * 12;
const OUT_WORDS = PART_SUMS + 8;
const PU_BYTES = 80;
/** The deposit's fixed point: a density of the reference is this many units (particles/deposit_uniform.wgsl). */
const DEP_UNITS = 2 ** 31;

/** Particles as the CPU gives or reads them: positions relative to the box center. */
export interface ParticleData {
  /** xyz, three per particle */
  pos: Float32Array;
  /** xyz, three per particle (zero if absent) */
  vel?: Float32Array;
  /** one per particle, or the same for all (0: tracers, which pull on nothing) */
  mass: Float32Array | number;
  /** PF_* bits, one per particle */
  flags?: Uint32Array;
}

/** The heaviest particle's mass (0 for none, or tracers alone). */
export function particleMassMax(d: ParticleData | null): number {
  if (!d) return 0;
  if (typeof d.mass === 'number') return d.pos.length > 0 ? d.mass : 0;
  let m = 0;
  for (const x of d.mass) m = Math.max(m, x);
  return m;
}

/** Their total mass. */
export function particleMassSum(d: ParticleData | null): number {
  if (!d) return 0;
  if (typeof d.mass === 'number') return (d.mass * d.pos.length) / 3;
  let m = 0;
  for (const x of d.mass) m += x;
  return m;
}

/** Totals of the particles (Diagnostics.particles). */
export interface ParticleTotals {
  /** live particles, and slots in use (dead ones among them) */
  count: number;
  slots: number;
  capacity: number;
  mass: number;
  momentum: [number, number, number];
  eKin: number;
  /** half the live particles' potential energy in self-gravity's field, sum of m phi / 2 */
  eGrav: number;
  /** particles that have left the box, and their mass */
  lost: number;
  lostMass: number;
  /** sinks (made from the gas, which they keep taking), and their mass */
  sinks: number;
  sinkMass: number;
  /** the sinks' sum of masses squared (its rate of change is 2 sum M Mdot), and the largest sink's mass */
  sinkMass2: number;
  sinkMax: number;
}

/** Sinks made from the gas (particles/sinks_on.wgsl): what a grid gives them. */
export interface SinkHost {
  /** the density above which gas makes a sink or is taken by one */
  threshold: number;
  /** how far from a sink it takes gas */
  radius: number;
  /** most sinks (at most 4096) */
  max: number;
  /** cells (uniform) or leaf cells (BS^3 a slot), one claim word each */
  cells: number;
  /** the block grid's (the leaf index finds a point's cell) */
  blocks: boolean;
  /** whether new sinks are made (else only those there are accrete) */
  make: boolean;
  /** f_acc / R_*: the accretion energy per unit G M dm a sink releases as heat (0: none; particles/sinks_on.wgsl) */
  light?: number;
  /** stars by the Schmidt law and their supernovae (Problem.stars; particles/sinks_on.wgsl sk_star) */
  stars?: { density: number; tMax: number; efficiency: number; mass: number; snEnergy: number; snHeat: number; snDelay?: [number, number]; snReturn?: number };
}

/** What a grid hands the particles: its shared buffers and where to read self-gravity's field. */
export interface ParticleHost {
  device: GPUDevice;
  params: GPUBuffer;
  clock: GPUBuffer;
  /** the point masses (gravity/bh.wgsl) */
  bh: GPUBuffer;
  ndim: 2 | 3;
  /** the domain's corners, relative to the box center */
  lo: readonly number[];
  hi: readonly number[];
  /** the finest cell size */
  dxFinest: number;
  /** self-gravity's field is to be read (the gather) */
  selfGravity: boolean;
  /** the <pgather> and <ppotential> slots, and the bindings they declare */
  slots: Slots;
  fieldBindings: () => Record<number, Bindable>;
  /** The gas's (rho, rho v) of each state parity, for the kick's tracers that move with the gas (binding 89 of the <pgather> slot). */
  gasBindings: (parity: number) => Record<number, Bindable>;
  /** The uniform grid's cells: the particles' mass is deposited into a sum per cell for the Poisson source. */
  depositCells?: number;
  /** Or the block grid's slots: a sum per leaf cell, BS^3 a slot (particles/deposit_blocks.wgsl). */
  depositSlots?: number;
  /** Sinks made from the gas, if the run has them. */
  sinks?: SinkHost;
  /** G, for the sinks' bound test */
  G?: number;
}

export class ParticleSet {
  readonly capacity: number;
  readonly pos: GPUBuffer;
  readonly vel: GPUBuffer;
  readonly acc: GPUBuffer;
  /** count, the clock's rates, the lost count and the next id (particles/common.wgsl) */
  readonly head: GPUBuffer;
  /**
   * The passes' indirect dispatch: workgroups for the slots in use. Its own buffer: a dispatch may
   * not read its arguments from a buffer it also binds for writing.
   */
  readonly args: GPUBuffer;
  private pu: GPUBuffer;
  private parts: GPUBuffer;
  private out: GPUBuffer;
  private staging: GPUBuffer;
  private stagingBusy = false;
  private pDrift!: GPUComputePipeline;
  private pKick!: GPUComputePipeline;
  private pEval!: GPUComputePipeline;
  private pPartial!: GPUComputePipeline;
  private pTotal!: GPUComputePipeline;
  private pHeavy!: GPUComputePipeline;
  private gHeavy!: GPUBindGroup;
  /** The particles' pull on each point mass (particles/heavy.wgsl), for the masses' kick. */
  readonly lp: GPUBuffer;
  /** Sinks (particles/sinks_common.wgsl): the sink list, their sums and the claim words in one buffer, and their uniform. */
  readonly sinkBuf?: GPUBuffer;
  private sp?: GPUBuffer;
  private pFill?: GPUComputePipeline;
  private pClaim?: GPUComputePipeline;
  private pFinalize?: GPUComputePipeline;
  private pStars?: GPUComputePipeline;
  private gStars?: GPUBindGroup;
  private pSn?: GPUComputePipeline;
  private gSn?: GPUBindGroup;
  /** One particle appended on the GPU (particles/append.wgsl): a tool's tracer. */
  private pAppend?: GPUComputePipeline;
  private gAppend?: GPUBindGroup;
  private appendIn?: GPUBuffer;
  private appendOut?: GPUBuffer;
  private pArgs?: GPUComputePipeline;
  private gArgs?: GPUBindGroup;
  private pSinkFlag?: GPUComputePipeline;
  private gFill?: GPUBindGroup;
  private gClaim?: GPUBindGroup;
  private gFinalize?: GPUBindGroup;
  private gSinkFlag?: GPUBindGroup;
  private sinkFlags?: GPUBuffer;
  private pClear?: GPUComputePipeline;
  private pDeposit?: GPUComputePipeline;
  private gClear?: GPUBindGroup;
  private gDeposit?: GPUBindGroup;
  /** The uniform grid's deposit: two words a cell (particles/deposit_uniform.wgsl). */
  readonly dep?: GPUBuffer;
  /** The density the deposit's fixed point is scaled to (setDepositScale). */
  private rhoRef = 1;
  private gDrift!: GPUBindGroup;
  private gKick: GPUBindGroup[] = [];
  private gEval: GPUBindGroup[] = [];
  private gPartial!: GPUBindGroup;
  private gTotal!: GPUBindGroup;
  /** Slots the CPU last wrote; the GPU may have added more since (count()). */
  private written = 0;
  private nextId = 0;

  constructor(
    private host: ParticleHost,
    capacity: number,
  ) {
    capacity = Math.max(256, Math.ceil(capacity / 256) * 256);
    const d = host.device;
    this.capacity = capacity;
    const store = GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST | GPUBufferUsage.COPY_SRC;
    this.pos = d.createBuffer({ label: 'particle positions', size: 16 * capacity, usage: store });
    this.vel = d.createBuffer({ label: 'particle velocities', size: 16 * capacity, usage: store });
    this.acc = d.createBuffer({ label: 'particle accelerations', size: 16 * capacity, usage: store });
    this.head = d.createBuffer({ label: 'particle head', size: 4 * PH_WORDS, usage: store });
    this.args = d.createBuffer({ label: 'particle dispatch', size: 16, usage: store | GPUBufferUsage.INDIRECT });
    this.pu = d.createBuffer({ label: 'particle params', size: PU_BYTES, usage: GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST });
    this.parts = d.createBuffer({ label: 'particle partial sums', size: 4 * RED_GROUPS * PART_SUMS, usage: GPUBufferUsage.STORAGE });
    this.out = d.createBuffer({ label: 'particle sums', size: 4 * OUT_WORDS, usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_SRC });
    this.staging = d.createBuffer({ label: 'particle readback', size: 4 * OUT_WORDS, usage: GPUBufferUsage.COPY_DST | GPUBufferUsage.MAP_READ });
    this.lp = d.createBuffer({ label: 'particles on the point masses', size: 16 * 32, usage: GPUBufferUsage.STORAGE });
    if (host.sinks) {
      const k = host.sinks;
      this.sinkBuf = d.createBuffer({ label: 'sinks, their sums and the claims', size: 4 * (k.max * (1 + SACC_WORDS + INFO_WORDS) + CAND_WORDS_ALL + Math.max(1, k.cells) * (this.snDelayed ? 3 : 1)), usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_SRC | GPUBufferUsage.COPY_DST });
      this.sp = d.createBuffer({ label: 'sink params', size: 96, usage: GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST });
      this.writeSinkParams();
    }
    const depCells = host.depositCells ?? (host.depositSlots ? host.depositSlots * 4096 : 0);
    if (depCells) this.dep = d.createBuffer({ label: 'particle deposit', size: 8 * depCells, usage: GPUBufferUsage.STORAGE });
    this.writeParams();
  }

  /** A set made and built: its buffers, then its pipelines and bind groups (which read the grid's field). */
  static async create(host: ParticleHost, capacity: number): Promise<ParticleSet> {
    const set = new ParticleSet(host, capacity);
    await set.build();
    return set;
  }

  /**
   * The sinks' uniform. Fixed point: the mass above the threshold in one finest cell is 2^31 units,
   * and a momentum of that mass at a hundred times the sound speed the threshold is the Jeans
   * density of (at four cells) is 2^31 units of momentum.
   */
  private writeSinkParams() {
    const k = this.host.sinks!;
    const h = this.host.dxFinest;
    const G = this.host.G ?? 1;
    const mRef = k.threshold * h ** this.host.ndim;
    const cs = Math.sqrt((16 * G * h * h * k.threshold) / Math.PI);
    const b = new ArrayBuffer(96);
    const f = new Float32Array(b);
    const u = new Uint32Array(b);
    f.set([k.threshold, k.radius, G, h], 0);
    f.set([2 ** 31 / mRef, 2 ** 31 / (mRef * Math.max(100 * cs, 1e-30)), k.make ? 1 : 0, this.host.ndim], 4);
    u.set([Math.min(k.max, 4096), this.capacity, 0, this.snDelayed ? k.cells : 0], 8);
    f.set([k.light ?? 0], 10);
    const st = k.stars;
    if (st) {
      f.set([st.density, st.tMax, st.efficiency, st.mass], 12);
      f.set([st.snEnergy, st.snHeat, ...(this.snDelayed ? st.snDelay! : [0, 0])], 16);
      f.set([this.snDelayed ? (st.snReturn ?? 0) : 0, 0, 0, 0], 20);
    }
    this.host.device.queue.writeBuffer(this.sp!, 0, b);
  }

  /** The second kick's slots and bindings for the sinks (particles/sinks_on.wgsl), if the run has them. */
  sinkPass(): { slots: Record<string, string>; bindings: Record<number, Bindable> } | undefined {
    if (!this.host.sinks) return undefined;
    const blocks = this.host.sinks.blocks;
    return {
      slots: { psink: 'particles/sinks_on.wgsl', psinkgrid: blocks ? 'particles/sinkgrid_blocks.wgsl' : 'particles/sinkgrid_uniform.wgsl' },
      bindings: {
        73: this.head,
        82: this.sinkBuf!, 85: this.sp!,
      },
    };
  }

  /** Stars whose supernovae are delayed (particles/sink_claim.wgsl sn): a window that ends after their birth. */
  private get snDelayed(): boolean {
    const d = this.host.sinks?.stars?.snDelay;
    return !!d && d[1] > 0 && d[1] > d[0];
  }

  /**
   * Each cell within a sink's radius claimed for the nearest sink, and the energy the stars'
   * delayed supernovae release this step put in their cells (before the second kick).
   */
  encodeClaim(pass: GPUComputePassEncoder) {
    if (!this.pClaim) return;
    pass.setPipeline(this.pClaim);
    pass.setBindGroup(0, this.gClaim!);
    pass.dispatchWorkgroups(Math.min(this.host.sinks!.max, 4096));
    if (this.pSn) {
      pass.setPipeline(this.pSn);
      pass.setBindGroup(0, this.gSn!);
      pass.dispatchWorkgroupsIndirect(this.args, 0);
    }
  }

  /** The sinks given what they took, and the dispatch for the slots now in use (after the second kick). */
  encodeFinalize(pass: GPUComputePassEncoder) {
    if (!this.pFinalize) return;
    pass.setPipeline(this.pFinalize);
    pass.setBindGroup(0, this.gFinalize!);
    pass.dispatchWorkgroups(Math.ceil(Math.min(this.host.sinks!.max, 4096) / 64));
    if (this.host.sinks!.stars) {
      // The stars the kick recorded (at most 8192 a step: particles/sinks_common.wgsl STAR_MAX).
      pass.setPipeline(this.pStars!);
      pass.setBindGroup(0, this.gStars!);
      pass.dispatchWorkgroups(8192 / 64);
    }
    pass.setPipeline(this.pArgs!);
    pass.setBindGroup(0, this.gArgs!);
    pass.dispatchWorkgroups(1);
  }

  /** On the block grid: the leaves near each sink flagged for the finest level (after the flag pass). */
  encodeSinkFlags(pass: GPUComputePassEncoder, flags: GPUBuffer) {
    if (!this.pSinkFlag) return;
    if (this.sinkFlags !== flags) {
      this.sinkFlags = flags;
      this.gSinkFlag = bindGroup(this.host.device, this.pSinkFlag, { 0: this.host.params, 70: this.pos, 72: this.acc, 73: this.head, 74: this.pu, 82: this.sinkBuf!, 85: this.sp!, 87: flags, ...this.host.fieldBindings() });
    }
    pass.setPipeline(this.pSinkFlag);
    pass.setBindGroup(0, this.gSinkFlag!);
    pass.dispatchWorkgroups(Math.ceil(Math.min(this.host.sinks!.max, 4096) / 64));
  }

  /** The particles' pull on the point masses, for gravity/bh_kick.wgsl: the <plight> slot and its binding. */
  lightPull(): { slots: Record<string, string>; bindings: Record<number, Bindable> } {
    return { slots: { plight: 'particles/light_pull_on.wgsl' }, bindings: { 81: this.lp } };
  }

  /** The particles' pull on the point masses where both are now (before the masses' kick). */
  encodeHeavy(pass: GPUComputePassEncoder) {
    pass.setPipeline(this.pHeavy);
    pass.setBindGroup(0, this.gHeavy);
    pass.dispatchWorkgroups(32);
  }

  /** The particles' mass for the Poisson source and the boundary's multipoles: the <prho> slot and its bindings. */
  densitySource(): { slots: Record<string, string>; bindings: Record<number, Bindable> } | undefined {
    if (!this.dep) return undefined;
    if (this.host.depositSlots) return { slots: { prhob: 'particles/rho_blocks.wgsl' }, bindings: { 74: this.pu, 80: this.dep } };
    return { slots: { prho: 'particles/rho_uniform.wgsl' }, bindings: { 74: this.pu, 80: this.dep } };
  }

  /**
   * The density the deposit's fixed point is scaled to: one cell resolves 2^-31 of it and holds 2^32
   * times it. The heaviest particle's whole mass in one finest cell is the natural choice.
   */
  setDepositScale(rhoRef: number) {
    this.rhoRef = rhoRef > 0 && Number.isFinite(rhoRef) ? rhoRef : 1;
    this.writeParams();
  }

  /** The particles' uniform: the domain, dimensions, capacity and whether to read the field. */
  writeParams() {
    const h = this.host;
    const b = new ArrayBuffer(PU_BYTES);
    const f = new Float32Array(b);
    const u = new Uint32Array(b);
    f.set([h.lo[0], h.lo[1], h.lo[2] ?? 0, 0], 0);
    f.set([h.hi[0], h.hi[1], h.hi[2] ?? 0, 0], 4);
    u.set([h.ndim, this.capacity, h.selfGravity ? 1 : 0, 0], 8);
    f.set([h.dxFinest, 0, 0, 0], 12);
    f.set([DEP_UNITS / this.rhoRef, this.rhoRef / DEP_UNITS, this.rhoRef, 0], 16);
    h.device.queue.writeBuffer(this.pu, 0, b);
  }

  /** Self-gravity turned on or off (a change to the run's gravity). */
  setSelfGravity(on: boolean) {
    this.host.selfGravity = on;
    this.writeParams();
  }

  async build() {
    const d = this.host.device;
    const slots = this.host.slots;
    const [drift, kick, evalP, partial, total, heavy] = await Promise.all([
      computePipeline(d, assemble('particles/drift.wgsl'), 'particle drift'),
      computePipeline(d, assemble('particles/kick.wgsl', slots), 'particle kick'),
      computePipeline(d, assemble('particles/kick.wgsl', slots), 'particle accelerations', { LIVE: 0 }),
      computePipeline(d, assemble('particles/reduce.wgsl', slots), 'particle sums', undefined, 'partial'),
      computePipeline(d, assemble('particles/reduce.wgsl', slots), 'particle totals', undefined, 'total'),
      computePipeline(d, assemble('particles/heavy.wgsl'), 'particles on the point masses'),
    ]);
    this.pAppend = await computePipeline(d, assemble('particles/append.wgsl'), 'a tool’s particle appended');
    this.appendIn ??= d.createBuffer({ label: 'particle to append', size: 48, usage: GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST });
    this.appendOut ??= d.createBuffer({ label: 'appended slot', size: 16, usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_SRC });
    this.pHeavy = heavy;
    this.pDrift = drift;
    this.pKick = kick;
    this.pEval = evalP;
    this.pPartial = partial;
    this.pTotal = total;
    if (this.host.sinks) {
      const grid = { psinkgrid: this.host.sinks.blocks ? 'particles/sinkgrid_blocks.wgsl' : 'particles/sinkgrid_uniform.wgsl' };
      const claim = assemble('particles/sink_claim.wgsl', grid);
      [this.pFill, this.pClaim, this.pFinalize, this.pArgs, this.pStars, this.pSinkFlag] = await Promise.all([
        computePipeline(d, claim, 'sink claims cleared', undefined, 'fill'),
        computePipeline(d, claim, 'sink claims'),
        computePipeline(d, assemble('particles/sink_finalize.wgsl'), 'sinks given what they took'),
        computePipeline(d, assemble('particles/sink_finalize.wgsl'), 'particle dispatch after sinks', undefined, 'args'),
        computePipeline(d, assemble('particles/sink_finalize.wgsl'), 'stars made', undefined, 'stars'),
        this.host.sinks.blocks ? computePipeline(d, assemble('particles/sink_flag.wgsl'), 'sinks refined') : Promise.resolve(undefined),
      ]);
      if (this.snDelayed) this.pSn = await computePipeline(d, claim, 'delayed supernovae', undefined, 'sn');
    }
    if (this.dep) {
      const code = assemble(this.host.depositSlots ? 'particles/deposit_blocks.wgsl' : 'particles/deposit_uniform.wgsl');
      [this.pClear, this.pDeposit] = await Promise.all([
        computePipeline(d, code, 'particle deposit clear', undefined, 'clear'),
        computePipeline(d, code, 'particle deposit', undefined, 'deposit'),
      ]);
    }
    this.bind();
  }

  /** The bind groups, again after the grid's field textures change (a regrid, a rebuild). */
  bind() {
    const d = this.host.device;
    const h = this.host;
    const base = { 0: h.params, 1: h.clock, 70: this.pos, 71: this.vel, 72: this.acc, 73: this.head, 74: this.pu };
    const field = h.fieldBindings();
    this.gDrift = bindGroup(d, this.pDrift, base);
    if (this.pAppend) this.gAppend = bindGroup(d, this.pAppend, { ...base, 86: this.args, 87: this.appendIn!, 88: this.appendOut! });
    this.gKick = [0, 1].map((p) => bindGroup(d, this.pKick, { ...base, 20: h.bh, ...field, ...h.gasBindings(p) }));
    this.gEval = [0, 1].map((p) => bindGroup(d, this.pEval, { ...base, 20: h.bh, ...field, ...h.gasBindings(p) }));
    const red = { 0: h.params, 70: this.pos, 71: this.vel, 72: this.acc, 73: this.head, 74: this.pu, 76: this.parts, 77: this.out, ...field };
    this.gHeavy = bindGroup(d, this.pHeavy, { 0: h.params, 20: h.bh, 70: this.pos, 72: this.acc, 73: this.head, 74: this.pu, 81: this.lp });
    this.gPartial = bindGroup(d, this.pPartial, red);
    this.gTotal = bindGroup(d, this.pTotal, red);
    if (this.host.sinks) {
      const sinks = { 82: this.sinkBuf!, 85: this.sp! };
      this.gFill = bindGroup(d, this.pFill!, sinks);
      this.gClaim = bindGroup(d, this.pClaim!, { ...base, ...sinks, ...field });
      this.gFinalize = bindGroup(d, this.pFinalize!, { ...base, ...sinks });
      this.gArgs = bindGroup(d, this.pArgs!, { ...base, ...sinks, 86: this.args });
      this.gStars = bindGroup(d, this.pStars!, { ...base, ...sinks });
      if (this.pSn) this.gSn = bindGroup(d, this.pSn, { ...base, ...sinks, ...field });
      this.sinkFlags = undefined;
    }
    if (this.dep) {
      this.gClear = bindGroup(d, this.pClear!, { 0: h.params, 80: this.dep });
      this.gDeposit = bindGroup(d, this.pDeposit!, { ...base, 80: this.dep, ...field });
    }
  }

  /** The particles' mass into the deposit, as it is now (before the solve that follows the drift). */
  encodeDeposit(pass: GPUComputePassEncoder) {
    if (!this.dep) return;
    const groups = Math.ceil(this.dep.size / 4 / 256);
    pass.setPipeline(this.pClear!);
    pass.setBindGroup(0, this.gClear!);
    pass.dispatchWorkgroups(Math.min(groups, 65535), Math.ceil(groups / 65535));
    pass.setPipeline(this.pDeposit!);
    pass.setBindGroup(0, this.gDeposit!);
    pass.dispatchWorkgroupsIndirect(this.args, 0);
  }

  /** Opening half kick and drift (after the clock pass has set the step's dt). */
  encodeDrift(pass: GPUComputePassEncoder) {
    pass.setPipeline(this.pDrift);
    pass.setBindGroup(0, this.gDrift);
    pass.dispatchWorkgroupsIndirect(this.args, 0);
  }

  /**
   * Accelerations from the field just written, and the closing half kick (`live`), or the
   * accelerations alone; the gas as it is in state `parity` (for the tracers that move with it).
   */
  encodeKick(pass: GPUComputePassEncoder, live: boolean, parity: number) {
    pass.setPipeline(live ? this.pKick : this.pEval);
    pass.setBindGroup(0, (live ? this.gKick : this.gEval)[parity]);
    pass.dispatchWorkgroupsIndirect(this.args, 0);
  }

  /** The sums the totals come from (count, mass, ..., then the force of self-gravity on the particles at 9-11). */
  get sums(): GPUBuffer {
    return this.out;
  }

  /** The totals into the sums buffer (readTotals reads it). */
  encodeReduce(pass: GPUComputePassEncoder) {
    pass.setPipeline(this.pPartial);
    pass.setBindGroup(0, this.gPartial);
    pass.dispatchWorkgroups(RED_GROUPS);
    pass.setPipeline(this.pTotal);
    pass.setBindGroup(0, this.gTotal);
    pass.dispatchWorkgroups(1);
  }

  /** Replace every particle with `data` (none: an empty set). Ids start from 0. */
  set(data: ParticleData | null) {
    this.written = 0;
    this.nextId = 0;
    this.writeHead(0);
    if (data) this.add(data);
    this.base = this.written;
    this.slotsSeen = this.written;
    this.baseMass = !data ? 0 : typeof data.mass === 'number' ? data.mass * this.written : data.mass.reduce((a, m) => a + m, 0);
    if (this.host.sinks) this.resetSinks(data);
  }

  /**
   * No claims and no sums; the sink list from the particles flagged PF_SINK (a restart's), and
   * the head's count of them. Needs the pipelines built (it clears the claims on the GPU).
   */
  private resetSinks(data: ParticleData | null) {
    const d = this.host.device;
    const max = this.host.sinks!.max;
    const head = new Uint32Array(max * (1 + SACC_WORDS + INFO_WORDS) + CAND_WORDS_ALL);
    let k = 0;
    if (data?.flags) data.flags.forEach((f, i) => { if (f & PF_SINK && k < max) head[k++] = i; });
    const list = head.subarray(0, k);
    d.queue.writeBuffer(this.sinkBuf!, 0, head);
    d.queue.writeBuffer(this.head, 4 * 8, new Uint32Array([list.length]));
    if (this.pFill) {
      const enc = d.createCommandEncoder();
      const pass = enc.beginComputePass();
      const groups = Math.ceil((this.host.sinks!.cells * (this.snDelayed ? 3 : 1)) / 256);
      pass.setPipeline(this.pFill);
      pass.setBindGroup(0, this.gFill!);
      pass.dispatchWorkgroups(Math.min(groups, 65535), Math.ceil(groups / 65535));
      pass.end();
      d.queue.submit([enc.finish()]);
    }
  }

  /** Add particles after those the CPU last wrote; returns the first new slot, or -1 if they do not fit. */
  add(data: ParticleData): number {
    const n = data.pos.length / 3;
    if (this.written + n > this.capacity) return -1;
    const pos = new Float32Array(4 * n);
    const vel = new Float32Array(4 * n);
    const acc = new Float32Array(4 * n);
    const velBits = new Uint32Array(vel.buffer);
    const accBits = new Uint32Array(acc.buffer);
    for (let i = 0; i < n; i++) {
      pos[4 * i] = data.pos[3 * i];
      pos[4 * i + 1] = data.pos[3 * i + 1];
      pos[4 * i + 2] = data.pos[3 * i + 2];
      pos[4 * i + 3] = typeof data.mass === 'number' ? data.mass : data.mass[i];
      if (data.vel) {
        vel[4 * i] = data.vel[3 * i];
        vel[4 * i + 1] = data.vel[3 * i + 1];
        vel[4 * i + 2] = data.vel[3 * i + 2];
      }
      velBits[4 * i + 3] = this.nextId + i;
      accBits[4 * i + 3] = data.flags ? data.flags[i] : 0;
    }
    if (this.host.ndim === 2) {
      for (let i = 0; i < n; i++) {
        pos[4 * i + 2] = 0;
        vel[4 * i + 2] = 0;
      }
    }
    const q = this.host.device.queue;
    const first = this.written;
    q.writeBuffer(this.pos, 16 * first, pos);
    q.writeBuffer(this.vel, 16 * first, vel);
    q.writeBuffer(this.acc, 16 * first, acc);
    this.written += n;
    this.nextId += n;
    this.writeHead(this.written);
    return first;
  }

  /** The head's count and dispatch size for `count` slots, the rates and lost count cleared. */
  private writeHead(count: number) {
    const h = new Uint32Array(PH_WORDS);
    h[PH_COUNT] = count;
    h[PH_NEXT_ID] = this.nextId;
    this.host.device.queue.writeBuffer(this.head, 0, h);
    this.host.device.queue.writeBuffer(this.args, 0, new Uint32Array([Math.ceil(count / 256), 1, 1, 0]));
  }

  /**
   * The setup's own particles, the first slots (set()): those made on the GPU since (sinks, stars),
   * and the tools' tracers, come after them. The drawing samples the first and draws the rest
   * whole (src/render/renderer.ts drawParticles).
   */
  base = 0;
  /** The slots in use when the totals were last read (a lower bound on the count now). */
  slotsSeen = 0;
  /** The setup's own particles' mass (0: tracers), for the starlight's scale (render/particles.wgsl). */
  baseMass = 0;

  /** No particle has been placed and none can be made: the readouts may skip the set. */
  get empty(): boolean {
    return this.written === 0 && !this.host.sinks;
  }

  /**
   * A tool's tracer (the query tool's pin): a massless particle at `pos` (relative to the box
   * center), held there until let go. Its slot, or -1 if the set is full. Appended on the GPU
   * (particles/append.wgsl), into the slot after the last in use as the GPU counts them: sinks are
   * made there, so the count here may be behind it.
   */
  async addTool(pos: readonly number[]): Promise<number> {
    const d = this.host.device;
    if (!this.gAppend) return -1;
    const f = new Float32Array(12);
    const u = new Uint32Array(f.buffer);
    f.set([pos[0], pos[1], this.host.ndim === 2 ? 0 : (pos[2] ?? 0), 0], 0);
    u[8] = PF_FIXED | PF_TOOL;
    d.queue.writeBuffer(this.appendIn!, 0, f);
    const read = d.createBuffer({ size: 16, usage: GPUBufferUsage.COPY_DST | GPUBufferUsage.MAP_READ });
    try {
      const enc = d.createCommandEncoder();
      const pass = enc.beginComputePass();
      pass.setPipeline(this.pAppend!);
      pass.setBindGroup(0, this.gAppend);
      pass.dispatchWorkgroups(1);
      pass.end();
      enc.copyBufferToBuffer(this.appendOut!, 0, read, 0, 16);
      d.queue.submit([enc.finish()]);
      await read.mapAsync(GPUMapMode.READ);
      const slot = new Uint32Array(read.getMappedRange().slice(0))[0];
      if (slot === 0xffffffff) return -1;
      this.written = Math.max(this.written, slot + 1);
      return slot;
    } catch {
      return -1;
    } finally {
      read.destroy();
    }
  }

  /** A tool's tracer held where it is or let go: as gravity takes it, or (`withGas`) at the gas's velocity. */
  setToolFixed(slot: number, fixed: boolean, withGas = false) {
    this.setFlags(slot, PF_TOOL | (fixed ? PF_FIXED : 0) | (withGas && !fixed ? PF_WITH_GAS : 0));
  }

  /** A tool's tracer taken out of the run (its slot is not used again). */
  removeTool(slot: number) {
    this.setFlags(slot, PF_TOOL | PF_DEAD | PF_GONE);
  }

  /** One particle as it is now: position, velocity, mass and flags (a tool's tracer, for its readout). */
  async readSlot(slot: number): Promise<{ pos: number[]; vel: number[]; mass: number; flags: number } | null> {
    const d = this.host.device;
    const buf = d.createBuffer({ size: 48, usage: GPUBufferUsage.COPY_DST | GPUBufferUsage.MAP_READ });
    try {
      const enc = d.createCommandEncoder();
      enc.copyBufferToBuffer(this.pos, 16 * slot, buf, 0, 16);
      enc.copyBufferToBuffer(this.vel, 16 * slot, buf, 16, 16);
      enc.copyBufferToBuffer(this.acc, 16 * slot, buf, 32, 16);
      d.queue.submit([enc.finish()]);
      await buf.mapAsync(GPUMapMode.READ);
      const f = new Float32Array(buf.getMappedRange().slice(0));
      const u = new Uint32Array(f.buffer);
      return { pos: [f[0], f[1], f[2]], vel: [f[4], f[5], f[6]], mass: f[3], flags: u[11] };
    } catch {
      return null;
    } finally {
      buf.destroy();
    }
  }

  /** Change one particle's flags (held in place or let go). */
  setFlags(slot: number, flags: number) {
    this.host.device.queue.writeBuffer(this.acc, 16 * slot + 12, new Uint32Array([flags]));
  }

  /** The totals, read back; null if a readback is already in flight. */
  async readTotals(encodeFirst?: (pass: GPUComputePassEncoder) => void): Promise<ParticleTotals | null> {
    if (this.stagingBusy) return null;
    this.stagingBusy = true;
    try {
      const d = this.host.device;
      const enc = d.createCommandEncoder();
      const pass = enc.beginComputePass();
      encodeFirst?.(pass);
      this.encodeReduce(pass);
      pass.end();
      enc.copyBufferToBuffer(this.out, 0, this.staging, 0, 4 * OUT_WORDS);
      d.queue.submit([enc.finish()]);
      await this.staging.mapAsync(GPUMapMode.READ);
      const a = new Float32Array(this.staging.getMappedRange().slice(0));
      this.staging.unmap();
      const u = new Uint32Array(a.buffer);
      const slots = u[PART_SUMS + PH_COUNT];
      this.slotsSeen = Math.max(this.written, slots);
      return {
        count: Math.round(a[0]),
        slots,
        capacity: this.capacity,
        mass: a[1],
        momentum: [a[2], a[3], a[4]],
        eKin: a[5],
        lost: Math.round(a[6]),
        lostMass: a[7],
        eGrav: a[8],
        sinks: Math.round(a[12]),
        sinkMass: a[13],
        sinkMass2: a[14],
        sinkMax: a[15],
      };
    } finally {
      this.stagingBusy = false;
    }
  }

  /** Every slot in use, read back (tests, files, the tools): positions, velocities, masses, flags, ids. */
  async read(): Promise<{ pos: Float32Array; vel: Float32Array; mass: Float32Array; flags: Uint32Array; ids: Uint32Array; acc: Float32Array }> {
    const d = this.host.device;
    const headBuf = d.createBuffer({ size: 4 * PH_WORDS, usage: GPUBufferUsage.COPY_DST | GPUBufferUsage.MAP_READ });
    let enc = d.createCommandEncoder();
    enc.copyBufferToBuffer(this.head, 0, headBuf, 0, 4 * PH_WORDS);
    d.queue.submit([enc.finish()]);
    await headBuf.mapAsync(GPUMapMode.READ);
    const n = new Uint32Array(headBuf.getMappedRange().slice(0))[PH_COUNT];
    headBuf.destroy();
    const bytes = Math.max(16, 16 * n);
    const bufs = [this.pos, this.vel, this.acc].map(() => d.createBuffer({ size: bytes, usage: GPUBufferUsage.COPY_DST | GPUBufferUsage.MAP_READ }));
    enc = d.createCommandEncoder();
    if (n > 0) [this.pos, this.vel, this.acc].forEach((b, i) => enc.copyBufferToBuffer(b, 0, bufs[i], 0, 16 * n));
    d.queue.submit([enc.finish()]);
    const raw = await Promise.all(
      bufs.map(async (b) => {
        await b.mapAsync(GPUMapMode.READ);
        const a = new Float32Array(b.getMappedRange().slice(0));
        b.destroy();
        return a;
      }),
    );
    const [p, v, a] = raw;
    const out = { pos: new Float32Array(3 * n), vel: new Float32Array(3 * n), acc: new Float32Array(3 * n), mass: new Float32Array(n), flags: new Uint32Array(n), ids: new Uint32Array(n) };
    const vb = new Uint32Array(v.buffer);
    const ab = new Uint32Array(a.buffer);
    for (let i = 0; i < n; i++) {
      for (let k = 0; k < 3; k++) {
        out.pos[3 * i + k] = p[4 * i + k];
        out.vel[3 * i + k] = v[4 * i + k];
        out.acc[3 * i + k] = a[4 * i + k];
      }
      out.mass[i] = p[4 * i + 3];
      out.ids[i] = vb[4 * i + 3];
      out.flags[i] = ab[4 * i + 3];
    }
    return out;
  }

  destroy() {
    for (const b of [this.pos, this.vel, this.acc, this.head, this.args, this.pu, this.parts, this.out, this.staging]) b.destroy();
    this.dep?.destroy();
    this.lp.destroy();
    for (const b of [this.sinkBuf, this.sp]) b?.destroy();
  }
}
