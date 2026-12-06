// The live stream's packs as a run encodes them (stream/gpu_encode.ts): a frame asked for once
// (streamPack), and frames tapped from a batch of steps as it is encoded, every few steps,
// without ending it (StreamTap). Read back in the order encoded, so each frame builds on the one
// before it (GpuQuantizer keeps what the viewers hold from encode to encode).
import { readStreamPack, type StreamPackPlan, type StreamPackPlanner, type StreamPacked } from './gpu_encode';

/** Frames taken from the steps as they are encoded. */
export interface StreamTap {
  /** steps (each substep of a cycle counts) between frames */
  every(): number;
  /** whether there is room for another frame now (those before it on their way) */
  ready(): boolean;
  /** the next frame: its plan, and what takes it once read back */
  pack(): PackWant;
}

/** A pack to make: its plan, and what takes it once read back (or fails). */
export interface PackWant {
  plan: StreamPackPlanner;
  done: (r: StreamPacked) => void;
  fail: (e: Error) => void;
}

/** A pack in an encoder: what reads it back once submitted (readStreamPack). */
export interface EncodedPack {
  clock: GPUBuffer;
  scratch: GPUBuffer[];
  read: () => Promise<unknown>;
  plan: StreamPackPlan;
}

interface Waiting extends EncodedPack {
  done: (r: StreamPacked) => void;
  fail: (e: Error) => void;
}

const asError = (e: unknown) => (e instanceof Error ? e : new Error(String(e)));

/** A run's packs: encoded with its steps by `encodeOne` (its state and clock), read back in order. */
export class PackQueue {
  tap: StreamTap | null = null;
  /** steps every block has taken since the tap's last frame */
  private since = 0;
  private encoded: Waiting[] = [];
  private tail: Promise<void> = Promise.resolve();

  constructor(private encodeOne: (enc: GPUCommandEncoder, plan: StreamPackPlanner) => EncodedPack) {}

  /** Encode a pack of the state as it stands in `enc`. */
  encode(enc: GPUCommandEncoder, w: PackWant) {
    try {
      this.encoded.push({ ...this.encodeOne(enc, w.plan), done: w.done, fail: w.fail });
    } catch (e) {
      w.fail(asError(e));
    }
  }

  /**
   * After `units` steps that every block has taken (a step, or a cycle's end): the tap's frame,
   * if one is due and has room. Not where `ok` is false (steps that may be taken back).
   */
  stepped(enc: GPUCommandEncoder, units: number, ok = true) {
    const t = this.tap;
    if (!t) return;
    this.since += units;
    if (!ok || this.since < t.every() || !t.ready()) return;
    this.since = 0;
    this.encode(enc, t.pack());
  }

  /** The submission holding what was encoded has gone: read its packs back, after those before. */
  submitted() {
    for (const e of this.encoded.splice(0)) {
      this.tail = this.tail
        .then(() => readStreamPack(e))
        .then(
          (r) => e.done(r),
          (x) => e.fail(asError(x)),
        )
        .catch(() => {});
    }
  }
}
