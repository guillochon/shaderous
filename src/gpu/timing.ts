// GPU time per pipeline, from timestamp queries, while the user asks for it.
//
// WebGPU only timestamps whole passes, and the simulation records many dispatches in each
// pass. While timing is on, beginPass() hands out a stand-in for a compute pass that ends the
// real pass and opens a new, timestamped one whenever the pipeline changes, so each run of
// dispatches of one pipeline is timed on its own. Splitting costs a little (the GPU cannot
// overlap work across passes), but only while timing is on: off, beginPass() is the plain
// beginComputePass(). Results come back asynchronously, a frame or two late; a frame whose
// readback buffer is still busy goes untimed rather than waiting.

const QUERIES_PER_SET = 4096; // the WebGPU maximum for one query set
const MAX_SETS = 16; // up to 32768 timed sections a frame
const STAGING = 3; // readbacks in flight at once

export interface TimingRow {
  label: string;
  /** Milliseconds of GPU time per step. */
  msPerStep: number;
  /** Share of the timed GPU time. */
  share: number;
  /** Passes of this pipeline per step. */
  passesPerStep: number;
}

export interface TimingReport {
  rows: TimingRow[];
  /** Timed GPU milliseconds per step, all pipelines together. */
  msPerStep: number;
  steps: number;
  frames: number;
  /** Frames left untimed because every readback buffer was busy. */
  skipped: number;
}

interface Frame {
  labels: string[];
  steps: number;
}

class GpuTimer {
  enabled = false;
  private sets: GPUQuerySet[] = [];
  private resolve: GPUBuffer | null = null;
  private free: GPUBuffer[] = [];
  private frame: Frame | null = null;
  private used = 0; // queries written in the open frame
  private pending: { buf: GPUBuffer; frame: Frame; bytes: number } | null = null;
  // Totals since the last report.
  private ns = new Map<string, number>();
  private passes = new Map<string, number>();
  private steps = 0;
  private frames = 0;
  private skipped = 0;

  constructor(private device: GPUDevice) {}

  /** Start timing the passes of a frame. Returns false (and times nothing) if no readback buffer is free. */
  open(): boolean {
    if (!this.enabled) return false;
    if (!this.resolve) {
      this.resolve = this.device.createBuffer({
        label: 'timing resolve',
        size: QUERIES_PER_SET * MAX_SETS * 8,
        usage: GPUBufferUsage.QUERY_RESOLVE | GPUBufferUsage.COPY_SRC,
      });
      for (let i = 0; i < STAGING; i++) {
        this.free.push(this.device.createBuffer({ label: 'timing readback', size: this.resolve.size, usage: GPUBufferUsage.COPY_DST | GPUBufferUsage.MAP_READ }));
      }
    }
    if (!this.free.length) {
      this.skipped++;
      return false;
    }
    this.frame = { labels: [], steps: 0 };
    this.used = 0;
    return true;
  }

  /** Timestamp writes for a new section of the open frame, or undefined when out of queries. */
  section(label: string): GPUComputePassTimestampWrites | undefined {
    const f = this.frame;
    if (!f) return undefined;
    const set = Math.floor(this.used / QUERIES_PER_SET);
    if (set >= MAX_SETS) return undefined;
    while (this.sets.length <= set) {
      this.sets.push(this.device.createQuerySet({ label: `timing ${this.sets.length}`, type: 'timestamp', count: QUERIES_PER_SET }));
    }
    const at = this.used % QUERIES_PER_SET;
    this.used += 2;
    f.labels.push(label);
    return { querySet: this.sets[set], beginningOfPassWriteIndex: at, endOfPassWriteIndex: at + 1 };
  }

  get timing(): boolean {
    return this.frame !== null;
  }

  /** End the frame: resolve its queries into a readback buffer. Call before submitting `enc`. */
  close(enc: GPUCommandEncoder, steps: number) {
    const f = this.frame;
    this.frame = null;
    if (!f) return;
    f.steps = steps;
    if (!this.used) return;
    const buf = this.free.pop()!;
    for (let s = 0; s * QUERIES_PER_SET < this.used; s++) {
      const n = Math.min(QUERIES_PER_SET, this.used - s * QUERIES_PER_SET);
      enc.resolveQuerySet(this.sets[s], 0, n, this.resolve!, s * QUERIES_PER_SET * 8);
    }
    enc.copyBufferToBuffer(this.resolve!, 0, buf, 0, this.used * 8);
    this.pending = { buf, frame: f, bytes: this.used * 8 };
  }

  /** Call after submitting the encoder close() wrote to: reads the times back when they land. */
  submitted() {
    const p = this.pending;
    this.pending = null;
    if (!p) return;
    p.buf
      .mapAsync(GPUMapMode.READ, 0, p.bytes)
      .then(() => {
        const t = new BigInt64Array(p.buf.getMappedRange(0, p.bytes));
        if (this.enabled) this.add(p.frame, t);
        p.buf.unmap();
      })
      .catch(() => {})
      .finally(() => this.free.push(p.buf));
  }

  private add(f: Frame, t: BigInt64Array) {
    f.labels.forEach((label, i) => {
      // Timestamps may be quantized (Chrome rounds to 100 µs unless its developer features are on).
      const d = Math.max(0, Number(t[2 * i + 1] - t[2 * i]));
      this.ns.set(label, (this.ns.get(label) ?? 0) + d);
      this.passes.set(label, (this.passes.get(label) ?? 0) + 1);
    });
    this.steps += f.steps;
    this.frames++;
  }

  /** What was timed since the last call, slowest pipeline first; then start over. */
  report(): TimingReport {
    const total = [...this.ns.values()].reduce((a, b) => a + b, 0);
    const steps = Math.max(this.steps, 1);
    const rows = [...this.ns.entries()]
      .map(([label, ns]) => ({ label, msPerStep: ns / 1e6 / steps, share: total ? ns / total : 0, passesPerStep: this.passes.get(label)! / steps }))
      .sort((a, b) => b.msPerStep - a.msPerStep);
    const out = { rows, msPerStep: total / 1e6 / steps, steps: this.steps, frames: this.frames, skipped: this.skipped };
    this.ns.clear();
    this.passes.clear();
    this.steps = this.frames = this.skipped = 0;
    return out;
  }

  /** Drop what has been gathered (a new run, or timing switched off). */
  clear() {
    this.report();
  }
}

/**
 * Stand-in for a compute pass while timing: the four calls the simulation makes, with a new
 * timestamped pass at each change of pipeline. Bind groups carry over to the new pass, as
 * they would across setPipeline() in a single pass.
 */
class TimedPass {
  private pass: GPUComputePassEncoder | null = null;
  private label: string | null = null;
  private bound = new Map<number, [GPUBindGroup | null, Iterable<number> | undefined]>();

  constructor(private enc: GPUCommandEncoder, private timer: GpuTimer) {}

  private open(label: string) {
    this.pass = this.enc.beginComputePass({ label, timestampWrites: this.timer.section(label) });
    this.label = label;
    for (const [i, [g, offsets]] of this.bound) this.bind(this.pass, i, g, offsets);
  }

  // Chrome rejects an explicit undefined for the offsets: pass them only when there are some.
  private bind(pass: GPUComputePassEncoder, i: number, g: GPUBindGroup | null, offsets?: Iterable<number>) {
    if (offsets) pass.setBindGroup(i, g, offsets);
    else pass.setBindGroup(i, g);
  }

  setPipeline(p: GPUComputePipeline) {
    const label = p.label || '(unlabelled)';
    if (this.pass && this.label !== label) {
      this.pass.end();
      this.pass = null;
    }
    if (!this.pass) this.open(label);
    this.pass!.setPipeline(p);
  }

  setBindGroup(i: number, g: GPUBindGroup | null, offsets?: Iterable<number>) {
    this.bound.set(i, [g, offsets ? [...offsets] : undefined]);
    if (this.pass) this.bind(this.pass, i, g, offsets);
  }

  dispatchWorkgroups(x: number, y?: number, z?: number) {
    this.pass!.dispatchWorkgroups(x, y ?? 1, z ?? 1);
  }

  dispatchWorkgroupsIndirect(buf: GPUBuffer, offset: number) {
    this.pass!.dispatchWorkgroupsIndirect(buf, offset);
  }

  end() {
    this.pass?.end();
    this.pass = null;
  }
}

let timer: GpuTimer | null = null;

/**
 * The GPU time of a batch of steps alone, for the stepping loop's batch size (ui/app.ts pump):
 * a timestamp before the batch's work and one after, in an empty pass each, read back when they
 * land. Timed from the page instead, by when the browser reports the work done, a batch's time
 * also held the frames drawn between batches and the GPU's idle time waiting on the report:
 * one slow frame (the first after the window came back, a zoom) made steps look 30 times
 * slower, the batch fell to one step, and with so little queued the GPU then idled between
 * reports, which kept the estimate there (100 steps/s for 1000, until a pause emptied the queue).
 * A few slots, reused; a batch submitted while all are out is not timed.
 *
 * Not on Metal (Apple's GPUs, and every GPU on a Mac): Chrome's lost the device within seconds,
 * "Metal command buffer failed: Insufficient Memory", for every run the page played, a 2D one of
 * 10 MB too; a page of nothing but small batches with these two stamps around each does the same.
 * Stamped on the batch's own pass instead the device lived, but 85% of the readings had the end
 * no later than the start. And anywhere, a clock whose readings mostly do not come back sensibly
 * is given up (`failed`), and the batches are timed from the page again.
 */
const CLOCK_SLOTS = 8;
/** Readings before the clock is judged, and the share of them that must be sensible. */
const CLOCK_TRIAL = 32;
const CLOCK_GOOD = 0.75;
class BatchClock {
  /** Its readings mostly did not come back sensibly: not to be used. */
  failed = false;
  private reads = 0;
  private good = 0;
  private set: GPUQuerySet;
  private resolve: GPUBuffer;
  private staging: GPUBuffer[] = [];
  private free: number[] = [];
  constructor(
    private device: GPUDevice,
    private what = 'step batches are timed from the page',
  ) {
    this.set = device.createQuerySet({ label: 'batch clock', type: 'timestamp', count: 2 * CLOCK_SLOTS });
    // (resolveQuerySet's destination offset is a multiple of 256.)
    this.resolve = device.createBuffer({ label: 'batch clock resolve', size: 256 * CLOCK_SLOTS, usage: GPUBufferUsage.QUERY_RESOLVE | GPUBufferUsage.COPY_SRC });
    for (let i = 0; i < CLOCK_SLOTS; i++) {
      this.staging.push(device.createBuffer({ label: 'batch clock readback', size: 16, usage: GPUBufferUsage.COPY_DST | GPUBufferUsage.MAP_READ }));
      this.free.push(i);
    }
  }
  /** Stamp the start of a batch: its slot, or -1 when none is free. */
  begin(enc: GPUCommandEncoder): number {
    const slot = this.free.pop();
    if (slot === undefined) return -1;
    enc.beginComputePass({ label: 'batch start', timestampWrites: { querySet: this.set, beginningOfPassWriteIndex: 2 * slot } }).end();
    return slot;
  }
  /** Stamp the end of the batch begun in `slot`, and copy both out. */
  end(enc: GPUCommandEncoder, slot: number) {
    enc.beginComputePass({ label: 'batch end', timestampWrites: { querySet: this.set, endOfPassWriteIndex: 2 * slot + 1 } }).end();
    enc.resolveQuerySet(this.set, 2 * slot, 2, this.resolve, 256 * slot);
    enc.copyBufferToBuffer(this.resolve, 256 * slot, this.staging[slot], 0, 16);
  }
  /** After the encoder is submitted: the batch's GPU milliseconds, or null if they did not come back sensibly. */
  read(slot: number): Promise<number | null> {
    const buf = this.staging[slot];
    return buf
      .mapAsync(GPUMapMode.READ)
      .then(() => {
        const t = new BigInt64Array(buf.getMappedRange());
        const ms = Number(t[1] - t[0]) / 1e6;
        buf.unmap();
        return ms > 0 && ms < 60000 ? ms : null;
      })
      .catch(() => null)
      .then((ms) => {
        if (this.reads < CLOCK_TRIAL) {
          this.reads++;
          if (ms !== null) this.good++;
          if (this.reads === CLOCK_TRIAL && this.good < CLOCK_GOOD * CLOCK_TRIAL) {
            this.failed = true;
            console.warn(`the batch clock gave ${this.good} sensible readings of ${CLOCK_TRIAL}: ${this.what}`);
          }
        }
        return ms;
      })
      .finally(() => this.free.push(slot));
  }
}
let clock: BatchClock | null = null;

const FRAME_SLOTS = 128; // frames in flight at once, stamped
const FRAME_TRIAL = 32;

/**
 * When the GPU finished each frame drawn, to count the frames the display can have shown. The
 * page draws a frame every refresh, but one queued behind a long batch of steps waits on the
 * GPU, and the frames that waited finish together when it ends: the screen shows the last of
 * them only. A frame counts as shown if it finished at least half a refresh after the last
 * that counted.
 */
class FrameClock {
  failed = false;
  /** Frames counted as shown so far. */
  shown = 0;
  private last = -Infinity; // GPU milliseconds of the last frame counted
  private reads = 0;
  private good = 0;
  private set: GPUQuerySet;
  private resolve: GPUBuffer;
  private staging: GPUBuffer[] = [];
  private free: number[] = [];
  constructor(device: GPUDevice) {
    this.set = device.createQuerySet({ label: 'frame clock', type: 'timestamp', count: FRAME_SLOTS });
    this.resolve = device.createBuffer({ label: 'frame clock resolve', size: 256 * FRAME_SLOTS, usage: GPUBufferUsage.QUERY_RESOLVE | GPUBufferUsage.COPY_SRC });
    for (let i = 0; i < FRAME_SLOTS; i++) {
      this.staging.push(device.createBuffer({ label: 'frame clock readback', size: 8, usage: GPUBufferUsage.COPY_DST | GPUBufferUsage.MAP_READ }));
      this.free.push(i);
    }
  }
  /** Stamp the end of a frame's GPU work: its slot, or -1 when none is free. */
  stamp(enc: GPUCommandEncoder): number {
    const slot = this.free.pop();
    if (slot === undefined) return -1;
    enc.beginComputePass({ label: 'frame end', timestampWrites: { querySet: this.set, endOfPassWriteIndex: slot } }).end();
    enc.resolveQuerySet(this.set, slot, 1, this.resolve, 256 * slot);
    enc.copyBufferToBuffer(this.resolve, 256 * slot, this.staging[slot], 0, 8);
    return slot;
  }
  /** After the encoder is submitted: count the frame if it finished `gapMs` after the last counted. */
  read(slot: number, gapMs: number) {
    const buf = this.staging[slot];
    buf
      .mapAsync(GPUMapMode.READ)
      .then(() => {
        const ms = Number(new BigInt64Array(buf.getMappedRange())[0]) / 1e6;
        buf.unmap();
        return ms > 0 ? ms : null;
      })
      .catch(() => null)
      .then((ms) => {
        if (this.reads < FRAME_TRIAL) {
          this.reads++;
          if (ms !== null) this.good++;
          if (this.reads === FRAME_TRIAL && this.good < CLOCK_GOOD * FRAME_TRIAL) {
            this.failed = true;
            console.warn(`the frame clock gave ${this.good} sensible readings of ${FRAME_TRIAL}: frames are counted as drawn`);
          }
        }
        if (ms !== null && ms - this.last >= gapMs) {
          this.shown++;
          this.last = ms;
        }
      })
      .finally(() => this.free.push(slot));
  }
}
let frames: FrameClock | null = null;

/** Set up timing for a device that has the timestamp-query feature (see initGpu). */
export function initTiming(device: GPUDevice) {
  timer = device.features.has('timestamp-query') ? new GpuTimer(device) : null;
  clock = device.features.has('timestamp-query') && !onMetal() ? new BatchClock(device) : null;
  frames = device.features.has('timestamp-query') && !onMetal() ? new FrameClock(device) : null;
  draws = device.features.has('timestamp-query') && !onMetal() ? new BatchClock(device, 'drawing is held to 30 frames a second alone') : null;
}

let draws: BatchClock | null = null;
/** The GPU time of drawing a frame (the page's budget for a costly view), as batchClock's hooks. */
export const drawClock = {
  available: () => draws !== null && !draws.failed,
  begin: (enc: GPUCommandEncoder) => (draws && !draws.failed ? draws.begin(enc) : -1),
  end: (enc: GPUCommandEncoder, slot: number) => draws?.end(enc, slot),
  read: (slot: number) => draws?.read(slot) ?? Promise.resolve(null),
};

/**
 * The frame clock's hooks: stamp a frame drawn before it is submitted, read it once submitted
 * (with half the refresh interval), and `shown`, the frames counted so far; null where there is
 * no frame clock, so frames are counted as drawn.
 */
export const frameClock = {
  stamp: (enc: GPUCommandEncoder) => (frames && !frames.failed ? frames.stamp(enc) : -1),
  read: (slot: number, gapMs: number) => frames?.read(slot, gapMs),
  shown: () => (frames && !frames.failed ? frames.shown : null),
};

/** Whether WebGPU runs on Metal here: on a Mac, iPhone or iPad, whatever the browser. */
export function onMetal(): boolean {
  if (typeof navigator === 'undefined') return false;
  return /Macintosh|Mac OS X|iPhone|iPad|iPod/.test(navigator.userAgent);
}

/** The batch clock's hooks: begin before encoding a batch's steps, end after, read once submitted. */
export const batchClock = {
  available: () => clock !== null && !clock.failed,
  begin: (enc: GPUCommandEncoder) => (clock && !clock.failed ? clock.begin(enc) : -1),
  end: (enc: GPUCommandEncoder, slot: number) => clock?.end(enc, slot),
  read: (slot: number) => clock?.read(slot) ?? Promise.resolve(null),
};

export function timingAvailable(): boolean {
  return timer !== null;
}

export function setTiming(on: boolean) {
  if (!timer) return;
  timer.enabled = on;
  timer.clear();
}

/** A compute pass: timed per pipeline inside a frame the timer opened, plain otherwise. */
export function beginPass(enc: GPUCommandEncoder): GPUComputePassEncoder {
  if (!timer?.timing) return enc.beginComputePass();
  return new TimedPass(enc, timer) as unknown as GPUComputePassEncoder;
}

/** Frame hooks for the main loop: open before encoding, close before submit, then submitted(). */
export const frameTiming = {
  open: () => timer?.open() ?? false,
  close: (enc: GPUCommandEncoder, steps: number) => timer?.close(enc, steps),
  submitted: () => timer?.submitted(),
  report: (): TimingReport | null => (timer?.enabled ? timer.report() : null),
  clear: () => timer?.clear(),
};
