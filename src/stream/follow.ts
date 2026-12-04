// The viewer's side of the live stream (plans/live-stream.md, section 2.5): follow a run through
// a relay (tools/stream/relay.mjs). The page shows it as it shows a checkpoint opened with one
// field held (SimConfig.viewBaked): a mesh of the frame's blocks, the field shown baked on the
// GPU from the frame's variables (AmrSim.bake). Each frame the relay announces is fetched with
// what is held sent as SAME, and only blocks that changed are baked again. The field menu asks
// the job for the variables the new field needs; the relay sums up what every viewer asks.
import type { Snapshot } from '../io/snapshot';
import { bakeVariables, viewBakedBlockBytes, type ViewBatch } from '../io/view';
import { AmrSim } from '../amr/amr_sim';
import { clockState, type SimConfig, type Simulation } from '../sim';
import type { ViewState } from '../render/renderer';
import type { FrameJson } from './wire.js';
import { FrameDecoder, meshKey, type FrameBlocks } from './codec';
import type { StreamHeader } from './job';

export interface FollowHooks {
  device(): GPUDevice;
  sim(): Simulation | undefined;
  cfg(): SimConfig;
  view: ViewState;
  /** start the page's run from a snapshot (a view: Snapshot.view baked), then show it as `keep` says, when given) */
  importSnapshot(snap: Snapshot, keep: ViewState | null): Promise<unknown>;
  /** whether a view that holds one field can show this field */
  bakeable(field: number): boolean;
  /** draw again: the field held changed */
  invalidate(): void;
  /** the loading message (empty: none) */
  stage(text: string): void;
}

export interface FollowOptions {
  bits?: number;
  everyMs?: number;
  level?: number;
}

/** What the relay announces of each frame (relay.mjs frameEvent). */
interface FrameEvent {
  seq: number;
  time: number;
  steps: number;
  level: number;
  vars: string[];
  mesh: string;
  headerSeq: number;
}

/** How often to tell the relay this viewer is still here (it forgets one after 30 s). */
const RENEW_MS = 10_000;
/** Blocks baked at a time. */
const BAKE_BATCH = 1024;

const shortHash = (s: string) => {
  let h = 2166136261;
  for (let i = 0; i < s.length; i++) h = Math.imul(h ^ s.charCodeAt(i), 16777619);
  return (h >>> 0).toString(36);
};

export class Follower {
  readonly run: string;
  private base: string;
  private key: string;
  private id = Math.random().toString(36).slice(2, 10);
  private header: (StreamHeader & { headerSeq: number }) | null = null;
  private events: EventSource | null = null;
  private dec = new FrameDecoder();
  /** the mesh the page's run was built with (meshKey), and the header it was built from */
  private built = '';
  private builtHeader = 0;
  /** the field (and species) baked now */
  private baked = { field: -1, species: null as string | null };
  private latest: FrameEvent | null = null;
  private busy = false;
  private stopped = false;
  private timers: ReturnType<typeof setInterval>[] = [];
  private level: number;
  private wanted = '';
  /** frames shown, and the last one's number, time and what it took */
  status = { frames: 0, builds: 0, seq: 0, time: 0, steps: 0, level: 0, fileLevel: 0, blocks: 0, changed: 0, bytes: 0, error: '' };
  private firstShown: Promise<void>;
  private resolveFirst!: () => void;
  private rejectFirst!: (e: Error) => void;

  constructor(
    url: string,
    private hooks: FollowHooks,
    private opts: FollowOptions = {},
  ) {
    const u = new URL(url);
    const m = /^(.*\/runs\/([\w.-]+))\/?$/.exec(u.origin + u.pathname);
    if (!m) throw new Error(`follow takes http(s)://host:port/runs/NAME, not "${url}"`);
    this.base = m[1];
    this.run = m[2];
    this.key = u.searchParams.get('key') ?? '';
    this.level = opts.level ?? 0;
    this.firstShown = new Promise((ok, fail) => {
      this.resolveFirst = ok;
      this.rejectFirst = fail;
    });
  }

  private q(extra: Record<string, string | number> = {}) {
    const p = new URLSearchParams(Object.entries(extra).map(([k, v]) => [k, String(v)]));
    if (this.key) p.set('key', this.key);
    const s = p.toString();
    return s ? `?${s}` : '';
  }

  /** Start following; resolves once the first frame is shown. */
  async start(): Promise<void> {
    this.hooks.stage(`Waiting for ${this.run} on the relay`);
    // A run not started yet (or a relay not up yet): wait for it.
    for (;;) {
      try {
        await this.loadHeader();
        break;
      } catch (e) {
        if (this.stopped) throw e;
        this.status.error = e instanceof Error ? e.message : String(e);
        await new Promise((ok) => setTimeout(ok, 3000));
      }
    }
    this.events = new EventSource(`${this.base}/events${this.q()}`);
    this.events.addEventListener('frame', (e) => {
      this.latest = JSON.parse((e as MessageEvent).data);
      void this.pump();
    });
    this.events.addEventListener('header', (e) => {
      const { headerSeq } = JSON.parse((e as MessageEvent).data);
      if (headerSeq !== this.header?.headerSeq) void this.loadHeader().catch((err) => this.fail(err));
    });
    this.timers.push(setInterval(() => void this.ask(true), RENEW_MS));
    // The field menu: a field whose variables are held is baked at once, another asked for.
    this.timers.push(setInterval(() => void this.watchField(), 250));
    await this.ask(true);
    return this.firstShown;
  }

  stop() {
    this.stopped = true;
    this.events?.close();
    for (const t of this.timers) clearInterval(t);
    this.timers = [];
    this.hooks.stage('');
  }

  private fail(e: unknown) {
    const err = e instanceof Error ? e : new Error(String(e));
    this.status.error = err.message;
    console.warn(`follow ${this.run}: ${err.message}`);
    this.rejectFirst(err);
  }

  private async loadHeader() {
    const res = await fetch(`${this.base}/header${this.q()}`);
    if (!res.ok) throw new Error(`the relay has no run "${this.run}" yet (${res.status}): start the job with --stream`);
    this.header = await res.json();
  }

  /** The species shown, by name, when the field is a mass fraction. */
  private species(): string | null {
    const v = this.hooks.view;
    return v.field === 19 ? (this.hooks.cfg().problem.species?.[v.species] ?? null) : null;
  }

  /** Tell the relay what this viewer wants (when it changed, or `renew`). */
  private async ask(renew = false) {
    if (this.stopped) return;
    const field = this.hooks.bakeable(this.hooks.view.field) ? this.hooks.view.field : 0;
    const want = { vars: bakeVariables(field, this.species()), level: this.level, bits: this.opts.bits ?? 12, everyMs: this.opts.everyMs ?? 5000 };
    const text = JSON.stringify(want);
    if (!renew && text === this.wanted) return;
    this.wanted = text;
    try {
      await fetch(`${this.base}/viewers/${this.id}${this.q()}`, { method: 'POST', headers: { 'content-type': 'application/json' }, body: text });
    } catch (e) {
      this.status.error = `the relay cannot be reached: ${e instanceof Error ? e.message : e}`;
    }
  }

  private async watchField() {
    if (this.stopped || this.busy || !this.dec.seq) return;
    const field = this.hooks.bakeable(this.hooks.view.field) ? this.hooks.view.field : 0;
    const species = this.species();
    if (field === this.baked.field && species === this.baked.species) return;
    await this.ask();
    // The variables the field needs are held: bake it now from what is held.
    if (bakeVariables(field, species).every((v) => this.dec.vars.includes(v))) {
      this.busy = true;
      try {
        await this.bake(this.dec.all(), field, species);
      } catch (e) {
        this.fail(e);
      } finally {
        this.busy = false;
      }
    }
  }

  /** Fetch and show the newest frame announced, one at a time. */
  private async pump() {
    if (this.busy || this.stopped || !this.latest) return;
    const ev = this.latest;
    if (ev.seq === this.status.seq) return;
    this.busy = true;
    try {
      if (ev.headerSeq !== this.header?.headerSeq) await this.loadHeader();
      const field = this.hooks.bakeable(this.hooks.view.field) ? this.hooks.view.field : 0;
      const species = this.species();
      const vars = bakeVariables(field, species);
      // What is held carries over when the mesh is the one held and the header the same.
      const since = this.dec.seq && ev.mesh === shortHash(this.dec.mesh) && ev.headerSeq === this.builtHeader ? this.dec.seq : 0;
      if (!since) this.dec.reset();
      const res = await fetch(`${this.base}/frame${this.q({ vars: vars.join(','), since })}`);
      if (!res.ok) throw new Error(`the relay's frame: ${res.status} ${await res.text()}`);
      const bytes = new Uint8Array(await res.arrayBuffer());
      const { json, changed } = this.dec.decode(bytes);
      await this.show(json, changed, field, species);
      Object.assign(this.status, { frames: this.status.frames + 1, seq: json.seq, time: json.time, steps: json.steps, level: json.level, fileLevel: json.fileLevel, blocks: json.levels.length, changed: changed.levels.length, bytes: bytes.length, error: '' });
      this.choose(json);
      this.resolveFirst();
    } catch (e) {
      this.fail(e);
    } finally {
      this.busy = false;
    }
    // A newer frame came while this one was being shown.
    if (this.latest && this.latest.seq !== this.status.seq) void this.pump();
  }

  /** The finest level this device holds, from the frame's counts of blocks at each level. */
  private choose(json: FrameJson) {
    const h = this.header!;
    const most = AmrSim.viewCapacity(this.hooks.device(), h.ndim, viewBakedBlockBytes(h.ndim), 0);
    let level = 0;
    json.caps.forEach((c, l) => {
      if (c.nodes <= most) level = l;
    });
    if (this.opts.level !== undefined) level = Math.min(level, this.opts.level);
    if (level !== this.level) {
      this.level = level;
      void this.ask();
    }
  }

  private async show(json: FrameJson, changed: FrameBlocks, field: number, species: string | null) {
    const h = this.header!;
    const mk = meshKey(json);
    if (mk !== this.built || h.headerSeq !== this.builtHeader) {
      this.hooks.stage(`Building ${this.run}'s mesh: ${json.levels.length} blocks to level ${json.level} of ${json.fileLevel}`);
      const { headerSeq: _s, ...head } = h;
      const snap: Snapshot = {
        ...head,
        time: json.time,
        steps: json.steps,
        levels: Int32Array.from(json.levels),
        locations: Int32Array.from(json.locations),
        data: {},
        view: { level: json.level, nodes: json.caps[json.level].nodes, fileLevel: json.fileLevel, baked: true },
      };
      // (Building takes the job's view settings from its setup: after the first, keep the viewer's.)
      const shown = this.built ? { ...this.hooks.view } : null;
      await this.hooks.importSnapshot(snap, shown);
      this.status.builds++;
      this.built = mk;
      this.builtHeader = h.headerSeq;
      this.baked = { field: -1, species: null };
      this.hooks.stage('');
      // A new mesh holds nothing: bake every block.
      await this.bake(this.dec.all(), field, species);
    } else if (field !== this.baked.field || species !== this.baked.species) await this.bake(this.dec.all(), field, species);
    else await this.bake(changed, field, species);
    const sim = this.hooks.sim();
    if (sim) this.hooks.device().queue.writeBuffer(sim.clockBuffer, 0, clockState(this.hooks.cfg(), json.time, json.steps));
    this.hooks.invalidate();
  }

  private async bake(blocks: FrameBlocks, field: number, species: string | null) {
    const sim = this.hooks.sim() as (Simulation & { bake?: (b: ViewBatch, field: number, species: string | null) => Promise<void> }) | undefined;
    if (!sim?.bake) throw new Error('the page is not showing a followed run');
    const n = blocks.levels.length;
    const cells = n ? blocks.data.rho.length / n : 0;
    for (let b0 = 0; b0 < n; b0 += BAKE_BATCH) {
      const b1 = Math.min(n, b0 + BAKE_BATCH);
      const data: Record<string, Float32Array> = {};
      for (const [v, a] of Object.entries(blocks.data)) data[v] = a.subarray(b0 * cells, b1 * cells);
      await sim.bake({ levels: blocks.levels.subarray(b0, b1), locations: blocks.locations.subarray(3 * b0, 3 * b1), data }, field, species);
    }
    this.baked = { field, species };
    this.hooks.invalidate();
  }
}
