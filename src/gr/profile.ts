// GPU time of the evolving metric's passes, one dispatch at a time.
//
// WebGPU timestamps whole passes, and a step of the metric is many dispatches in one pass.
// While a PassProfile is attached (MetricBlocks.profile), a step is recorded through a
// stand-in for its compute pass that ends the pass and opens a new, timestamped one at each
// setPipeline(), under the name and the count of texels the caller gave with tag() just
// before. Splitting costs something (the GPU cannot overlap work across passes), so the
// times are for comparing passes with each other; the run's own speed is measured without it.
// Chrome rounds timestamps to 100 microseconds unless its WebGPU developer features are on
// (--enable-webgpu-developer-features); a sum over many passes is unbiased either way.

const PER_SET = 4096; // the most queries in one set

export interface ProfileRow {
  label: string;
  /** GPU milliseconds in all. */
  ms: number;
  share: number;
  passes: number;
  /** Texels dispatched over, in all (masked ones included). */
  texels: number;
  /** Nanoseconds a texel dispatched. */
  nsPerTexel: number;
}

export class PassProfile {
  private sets: GPUQuerySet[] = [];
  private labels: string[] = [];
  private next: [string, number] = ['(untagged)', 0];
  private ns = new Map<string, number>();
  private count = new Map<string, number>();
  private texels = new Map<string, number>();
  private pending: Promise<void>[] = [];
  private pass: GPUComputePassEncoder | null = null;
  private bound = new Map<number, GPUBindGroup | null>();
  private enc: GPUCommandEncoder | null = null;
  private buffers: { resolve: GPUBuffer; read: GPUBuffer } | null = null;

  constructor(private device: GPUDevice) {
    if (!device.features.has('timestamp-query')) throw new Error('PassProfile: this device has no timestamp queries');
  }

  /** The name and the texels of the dispatches from the next setPipeline() on. */
  tag(label: string, texels: number) {
    this.next = [label, texels];
  }

  /** A stand-in for a compute pass of `enc`. */
  begin(enc: GPUCommandEncoder): GPUComputePassEncoder {
    this.enc = enc;
    this.labels = [];
    this.bound.clear();
    const self = this;
    const standIn = {
      setPipeline(p: GPUComputePipeline) {
        self.pass?.end();
        const at = self.labels.length;
        const set = Math.floor((2 * at) / PER_SET);
        while (self.sets.length <= set) self.sets.push(self.device.createQuerySet({ label: `metric profile ${self.sets.length}`, type: 'timestamp', count: PER_SET }));
        const [label, texels] = self.next;
        self.labels.push(label);
        self.texels.set(label, (self.texels.get(label) ?? 0) + texels);
        self.pass = enc.beginComputePass({ label, timestampWrites: { querySet: self.sets[set], beginningOfPassWriteIndex: (2 * at) % PER_SET, endOfPassWriteIndex: (2 * at + 1) % PER_SET } });
        for (const [i, g] of self.bound) self.pass.setBindGroup(i, g);
        self.pass.setPipeline(p);
      },
      setBindGroup(i: number, g: GPUBindGroup | null) {
        self.bound.set(i, g);
        self.pass?.setBindGroup(i, g);
      },
      dispatchWorkgroups(x: number, y = 1, z = 1) {
        self.pass!.dispatchWorkgroups(x, y, z);
      },
      end() {
        self.pass?.end();
        self.pass = null;
      },
    };
    return standIn as unknown as GPUComputePassEncoder;
  }

  /** After the stand-in's end(), before the encoder is finished: the queries into a buffer to read. */
  resolve() {
    const n = 2 * this.labels.length;
    if (!n || !this.enc) return;
    const size = 8 * Math.ceil(n / PER_SET) * PER_SET;
    const resolve = this.device.createBuffer({ label: 'metric profile resolve', size, usage: GPUBufferUsage.QUERY_RESOLVE | GPUBufferUsage.COPY_SRC });
    const read = this.device.createBuffer({ label: 'metric profile readback', size, usage: GPUBufferUsage.COPY_DST | GPUBufferUsage.MAP_READ });
    for (let s = 0; s * PER_SET < n; s++) this.enc.resolveQuerySet(this.sets[s], 0, Math.min(PER_SET, n - s * PER_SET), resolve, 8 * s * PER_SET);
    this.enc.copyBufferToBuffer(resolve, 0, read, 0, size);
    this.buffers = { resolve, read };
    this.enc = null;
  }

  /** After the encoder is submitted. */
  submitted() {
    const b = this.buffers;
    this.buffers = null;
    if (!b) return;
    const labels = this.labels;
    this.pending.push(
      b.read.mapAsync(GPUMapMode.READ).then(() => {
        const t = new BigInt64Array(b.read.getMappedRange());
        labels.forEach((label, i) => {
          this.ns.set(label, (this.ns.get(label) ?? 0) + Math.max(0, Number(t[2 * i + 1] - t[2 * i])));
          this.count.set(label, (this.count.get(label) ?? 0) + 1);
        });
        b.read.unmap();
        b.read.destroy();
        b.resolve.destroy();
      }),
    );
  }

  /** What was timed since the last report, the longest first; then starts over. */
  async report(): Promise<{ rows: ProfileRow[]; ms: number }> {
    await Promise.all(this.pending);
    this.pending = [];
    const total = [...this.ns.values()].reduce((a, b) => a + b, 0);
    const rows = [...this.ns.entries()]
      .map(([label, ns]) => {
        const texels = this.texels.get(label) ?? 0;
        return { label, ms: ns / 1e6, share: total ? ns / total : 0, passes: this.count.get(label)!, texels, nsPerTexel: texels ? ns / texels : 0 };
      })
      .sort((a, b) => b.ms - a.ms);
    this.ns.clear();
    this.count.clear();
    this.texels.clear();
    return { rows, ms: total / 1e6 };
  }

  destroy() {
    for (const s of this.sets) s.destroy();
    this.sets = [];
  }
}
