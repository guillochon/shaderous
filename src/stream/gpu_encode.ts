// The live stream's frames made on the GPU (plans/live-stream.md, section 2.1): the run's state
// merged to the frame's blocks (stream/pack.wgsl, which each grid's display shader includes)
// and encoded into records there (stream/quant.wgsl), so only the records come back, read while
// stepping goes on. Without the simulation classes: AmrSim and Sim call encodeStreamPack with
// their own pipeline and textures, and stream/gpu_pack.ts plans the blocks and assembles the frame.
import { bindGroupUsed, computePipeline } from '../gpu/device';
import { displayStep, type ShowRanges } from './codec';
import { assemble } from '../gpu/shaders';
import { beginPass } from '../gpu/timing';
import { HEAD, PRED, QUANT, RAW, blockKey } from './wire.js';

/**
 * A frame as the GPU packs it: the blocks, each at its level with the finest cell under it
 * `depth` levels down, the variables' codes (stream/pack.wgsl), and what encodes the values
 * once packed (GpuQuantizer.encode), returning how to read its result once submitted.
 */
export interface StreamPackPlan {
  levels: Int32Array;
  locations: Int32Array;
  depth: Int32Array;
  codes: number[];
  finish: (enc: GPUCommandEncoder, values: GPUBuffer, cells: number) => () => Promise<unknown>;
}
/** Plans a frame from the leaves the GPU holds when it is packed. */
export type StreamPackPlanner = (mesh: { levels: Int32Array; locations: Int32Array }) => StreamPackPlan;
/** A pack read back: its plan, what its `finish` read, and the clock where it was taken. */
export interface StreamPacked {
  plan: StreamPackPlan;
  result: unknown;
  time: number;
  steps: number;
}

/** The variables a run packs on the GPU, by stream/pack.wgsl's codes. */
export function streamVars(mhd: boolean, species: readonly string[] = []): Record<string, number> {
  const out: Record<string, number> = { rho: 0, press: 1, vel1: 2, vel2: 3, vel3: 4, r0: 5 };
  if (mhd) Object.assign(out, { Bcc1: 6, Bcc2: 7, Bcc3: 8 });
  species.forEach((s, i) => (out[s] = 16 + i));
  return out;
}

/** The pack pipeline of a run's display shader (amr/field.wgsl or render/field.wgsl, assembled). */
export const packPipeline = (device: GPUDevice, code: string) => computePipeline(device, code, 'stream pack', {}, 'pack');

/**
 * Encode the pack of `plan` and what follows it: `res` binds the state (the display shader's
 * resources), `species` its groups' layout. Returns the buffers to free once read, and how to
 * read the result. Throws if the frame has more blocks than one pack takes.
 */
export function encodeStreamPack(
  device: GPUDevice,
  enc: GPUCommandEncoder,
  pipe: GPUComputePipeline,
  res: Record<number, GPUBuffer | GPUTextureView>,
  plan: StreamPackPlan,
  ndim: number,
  species: { stride: number; groups: number },
): { scratch: GPUBuffer[]; read: () => Promise<unknown> } {
  const n = plan.levels.length;
  const nv = plan.codes.length;
  const BS = 16;
  // (One dispatch: blocks of 16 across x, at most 65535 workgroups of 8.)
  if (n * 2 > 65535) throw new Error(`a frame of ${n} blocks is more than one pack takes (32767)`);
  const cells = BS * (ndim > 1 ? BS : 1) * (ndim > 2 ? BS : 1);
  const head = 4 + nv;
  const inp = new Uint32Array(head + 5 * n);
  inp.set([n, nv, species.stride, species.groups]);
  inp.set(plan.codes, 4);
  for (let t = 0; t < n; t++) inp.set([plan.levels[t], plan.locations[3 * t], plan.locations[3 * t + 1], plan.locations[3 * t + 2], plan.depth[t]], head + 5 * t);
  const inBuf = device.createBuffer({ label: 'stream pack: blocks', size: Math.ceil(inp.byteLength / 16) * 16, usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST });
  device.queue.writeBuffer(inBuf, 0, inp);
  const outBuf = device.createBuffer({ label: 'stream pack: values', size: Math.max(16, n * nv * cells * 4), usage: GPUBufferUsage.STORAGE });
  if (n) {
    const g = bindGroupUsed(device, pipe, { ...res, 63: inBuf, 64: outBuf }, 'stream pack');
    const pass = beginPass(enc);
    pass.setPipeline(pipe);
    pass.setBindGroup(0, g);
    pass.dispatchWorkgroups(n * 2, ndim > 1 ? BS / 8 : 1, ndim > 2 ? BS / 4 : 1);
    pass.end();
  }
  const read = plan.finish(enc, outBuf, cells);
  return { scratch: [inBuf, outBuf], read };
}

/** Variables sent as log2 of the value when positive everywhere in a frame (as codec.ts). */
const LOG_VARS = new Set(['rho', 'press']);
const NONE = 0xffffffff;

export interface QuantFrame {
  levels: Int32Array;
  locations: Int32Array;
  vars: string[];
  bits: number;
  /** the blocks' rows (cells across x) to send integers predicted along (PRED records), or 0 */
  predict?: number;
  /** the colour ranges viewers show the variables in (codec.ts ShowRanges) */
  ranges?: ShowRanges;
}
export interface QuantResult {
  /** per block, per variable, the record (stream/wire.ts) */
  records: Uint8Array[];
  /** per variable, whether it went out in log2 */
  log: boolean[];
  counts: { same: number; uniform: number; quant: number; raw: number };
}

/**
 * Encodes frames on the GPU as stream/codec.ts FrameEncoder does on the CPU, the same records
 * for the same values but for float rounding: what the viewers hold of each block (in the
 * transform) stays on the GPU from frame to frame, matched by block and variable. Each frame
 * builds on the one encoded before it, read back or not, so several may go in one submission
 * (stream/tap.ts); they must be read back in the order encoded.
 */
export class GpuQuantizer {
  private pipes?: Record<'qrange' | 'qframe' | 'qcode' | 'qlogs' | 'qpred', GPUComputePipeline>;
  /** what the viewers hold, per record of the last frame encoded (null: nothing) */
  private held: GPUBuffer | null = null;
  /** "block key|variable" to its record in `held` */
  private heldAt = new Map<string, number>();
  /** the last frame's transforms (stream/quant.wgsl FRAME), and each variable's place in them */
  private frameWas: GPUBuffer | null = null;
  private varWas = new Map<string, number>();
  private dummy?: GPUBuffer;

  constructor(private device: GPUDevice) {}

  /** Forget what was sent: the next frame is all explicit. */
  reset() {
    this.held = null;
    this.heldAt = new Map();
    this.frameWas = null;
    this.varWas = new Map();
  }

  async ready() {
    if (this.pipes) return;
    const code = assemble('stream/quant.wgsl');
    const d = this.device;
    const [qrange, qframe, qcode, qlogs, qpred] = await Promise.all((['qrange', 'qframe', 'qcode', 'qlogs', 'qpred'] as const).map((e) => computePipeline(d, code, `stream ${e}`, {}, e)));
    this.pipes = { qrange, qframe, qcode, qlogs, qpred };
  }

  /** Encode the records of `values` (per block, per variable, `cells` each); read them once submitted. */
  encode(enc: GPUCommandEncoder, values: GPUBuffer, cells: number, f: QuantFrame): () => Promise<QuantResult> {
    const p = this.pipes;
    if (!p) throw new Error('GpuQuantizer.ready() first');
    const d = this.device;
    const n = f.levels.length;
    const nv = f.vars.length;
    const raw = !(f.bits >= 1 && f.bits <= 16);
    const planes = raw ? 4 : f.bits <= 8 ? 1 : 2;
    const slot = 3 + (planes * cells) / 4;
    const keys = Array.from({ length: n }, (_, i) => blockKey(f.levels[i], f.locations[3 * i], f.locations[3 * i + 1], f.locations[3 * i + 2]));
    const qin = new Uint32Array(8 + 2 * nv + n * nv + 2 * nv);
    // (qpred holds a block's integers in workgroup memory: 4096 at most.)
    const row = !raw && f.predict && f.predict <= 255 && cells <= 4096 && cells % f.predict === 0 ? f.predict : 0;
    qin.set([n, nv, cells, raw ? 0 : f.bits, slot, row]);
    f.vars.forEach((v, k) => {
      qin[8 + k] = LOG_VARS.has(v) ? 1 : 0;
      qin[8 + nv + k] = this.varWas.get(v) ?? NONE;
    });
    for (let t = 0; t < n; t++) f.vars.forEach((v, k) => (qin[8 + 2 * nv + t * nv + k] = this.heldAt.get(`${keys[t]}|${v}`) ?? NONE));
    // The error the viewers' colours allow, sent in log2 and as it is (qframe picks): -1, as
    // precisely as each block allows; 3e38, no viewer shows it.
    const qf = new Float32Array(qin.buffer);
    const at = 8 + 2 * nv + n * nv;
    f.vars.forEach((v, k) => [true, false].forEach((log, j) => {
      const e = raw ? -1 : displayStep(f.ranges, v, log, 2 ** f.bits);
      qf[at + 2 * k + j] = e === Infinity ? 3e38 : e;
    }));
    const S = GPUBufferUsage.STORAGE;
    const buf = (label: string, size: number, usage: number) => d.createBuffer({ label: `stream quant: ${label}`, size: Math.max(16, Math.ceil(size / 4) * 4), usage });
    const qinBuf = buf('header', qin.byteLength, S | GPUBufferUsage.COPY_DST);
    d.queue.writeBuffer(qinBuf, 0, qin);
    const heldNew = buf('held', n * nv * cells * 4, S | GPUBufferUsage.COPY_SRC);
    const blk = buf('blocks', n * nv * 12, S);
    const frame = buf('frame', nv * 16, S);
    const outBytes = (n * nv * slot + nv) * 4;
    const out = buf('records', outBytes, S | GPUBufferUsage.COPY_SRC);
    const read = buf('read back', outBytes, GPUBufferUsage.COPY_DST | GPUBufferUsage.MAP_READ);
    this.dummy ??= d.createBuffer({ label: 'stream quant: nothing held', size: 16, usage: S });
    const prevHeld = this.held;
    const prevFrame = this.frameWas;
    const res = { 0: qinBuf, 1: values, 2: prevHeld ?? this.dummy, 3: heldNew, 4: blk, 5: frame, 6: out, 7: prevFrame ?? this.dummy };
    const pass = beginPass(enc);
    const run = (pipe: GPUComputePipeline, x: number, y = 1) => {
      if (!x || !y) return;
      pass.setPipeline(pipe);
      pass.setBindGroup(0, bindGroupUsed(d, pipe, res, 'stream quant'));
      pass.dispatchWorkgroups(x, y);
    };
    run(p.qrange, n, nv);
    run(p.qframe, nv);
    run(p.qcode, n, nv);
    if (row) run(p.qpred, n, nv);
    run(p.qlogs, 1);
    pass.end();
    enc.copyBufferToBuffer(out, 0, read, 0, outBytes);
    const scratch = [qinBuf, blk, out];
    // What the viewers hold after this frame, for the next one encoded.
    this.held = heldNew;
    this.heldAt = new Map();
    for (let t = 0; t < n; t++) f.vars.forEach((v, k) => this.heldAt.set(`${keys[t]}|${v}`, t * nv + k));
    this.frameWas = frame;
    this.varWas = new Map(f.vars.map((v, k) => [v, k]));
    return async () => {
      try {
        await read.mapAsync(GPUMapMode.READ);
        const bytes = new Uint8Array(read.getMappedRange().slice(0));
        read.unmap();
        const words = new Uint32Array(bytes.buffer);
        const log = f.vars.map((_, k) => words[n * nv * slot + k] !== 0);
        const counts = { same: 0, uniform: 0, quant: 0, raw: 0 };
        const records: Uint8Array[] = new Array(n * nv);
        const missing: number[] = [];
        for (let r = 0; r < n * nv; r++) {
          const o = r * slot * 4;
          const kind = bytes[o];
          const size = kind === QUANT || kind === PRED ? HEAD + bytes[o + 1] * cells : kind === RAW ? (raw ? HEAD + 4 * cells : -1) : HEAD;
          if (kind === 0) counts.same++;
          else if (kind === 1) counts.uniform++;
          else if (kind === QUANT || kind === PRED) counts.quant++;
          else counts.raw++;
          if (size < 0) missing.push(r);
          else records[r] = bytes.subarray(o, o + size);
        }
        // A value not finite in a quantized frame: the block goes out in float32, its values
        // (in the transform) read from what the viewers now hold.
        if (missing.length) {
          const back = d.createBuffer({ label: 'stream quant: raw blocks', size: missing.length * cells * 4, usage: GPUBufferUsage.COPY_DST | GPUBufferUsage.MAP_READ });
          const e2 = d.createCommandEncoder();
          missing.forEach((r, j) => e2.copyBufferToBuffer(heldNew, r * cells * 4, back, j * cells * 4, cells * 4));
          d.queue.submit([e2.finish()]);
          await back.mapAsync(GPUMapMode.READ);
          const vals = new Uint8Array(back.getMappedRange().slice(0));
          back.destroy();
          missing.forEach((r, j) => {
            const rec = new Uint8Array(HEAD + 4 * cells);
            rec.set(bytes.subarray(r * slot * 4, r * slot * 4 + HEAD));
            for (let c = 0; c < cells; c++) for (let q = 0; q < 4; q++) rec[HEAD + q * cells + c] = vals[4 * (j * cells + c) + q];
            records[r] = rec;
          });
        }
        return { records, log, counts };
      } catch (e) {
        // (The frames encoded after this one build on it: the caller drops them.)
        this.reset();
        throw e;
      } finally {
        read.destroy();
        scratch.forEach((b) => b.destroy());
        // What this frame built on is read: freed, unless still what the next one builds on.
        if (prevHeld && prevHeld !== this.held) prevHeld.destroy();
        if (prevFrame && prevFrame !== this.frameWas) prevFrame.destroy();
      }
    };
  }
}

/**
 * A pack encoded with the run's clock copied into `clock` (CLOCK_BYTES, mappable), once
 * submitted: its result and the time and step of the state it was taken from (as sim.ts
 * readRestart: the start of the step last taken plus its dt). Frees what the pack used.
 */
export async function readStreamPack(e: { clock: GPUBuffer; scratch: GPUBuffer[]; read: () => Promise<unknown>; plan: StreamPackPlan }): Promise<StreamPacked> {
  try {
    const [, result] = await Promise.all([e.clock.mapAsync(GPUMapMode.READ), e.read()]);
    const f = new Float32Array(e.clock.getMappedRange().slice(0));
    e.clock.unmap();
    return { plan: e.plan, result, time: f[1] + f[0], steps: f[3] + (f[0] > 0 ? 1 : 0) };
  } finally {
    e.clock.destroy();
    e.scratch.forEach((b) => b.destroy());
  }
}
