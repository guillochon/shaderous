// The viewer's side of the live stream (plans/live-stream.md, section 2.5): follow a run through
// a relay (tools/stream/relay.mjs). The page shows it as it shows a checkpoint opened with one
// field held (SimConfig.viewBaked): a mesh of the frame's blocks, the field shown baked on the
// GPU from the frame's variables (AmrSim.bake). Each frame the relay announces is fetched with
// what is held sent as SAME, and only blocks that changed are baked again. The field menu asks
// the job for the variables the new field needs; the relay sums up what every viewer asks.
import type { Snapshot } from '../io/snapshot';
import { bakeVariables, fieldVariables, viewBakedBlockBytes, type ViewBatch } from '../io/view';
import { AmrSim } from '../amr/amr_sim';
import { clockState, type SimConfig, type Simulation } from '../sim';
import type { ViewState } from '../render/renderer';
import type { FrameJson } from './wire.js';
import { FrameDecoder, meshKey, type FrameBlocks } from './codec';
import type { StreamHeader } from './job';
import type { Region } from './regions.js';
import { DEFAULT_EVERY_MS } from './cadence';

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
  /** the view area in device pixels, and where the box is in it (AppHooks.viewBounds: left, top, right, bottom as fractions; null when it cannot be told) */
  viewSize(): [number, number];
  viewBounds(): [number, number, number, number] | null;
  /** the slice or projection view (or a 2D run), rather than the volume */
  flat(): boolean;
  /** the colour range the view shows its field in, [lo, hi, log] (log 1: a log scale); null when not known for this field */
  shownRange?(): [number, number, number] | null;
}

/** The fields that show one variable as it is (render/field_value.wgsl): their colour range is that variable's. */
const SHOWN_AS_IS: Record<number, string> = { 0: 'rho', 3: 'press', 5: 'vel1', 6: 'vel2', 7: 'vel3' };

/**
 * A colour range widened to a grid of a quarter of its width or less (in the scale shown), so
 * that what a viewer asks changes only when its range does by that much, not with every frame
 * the range follows (the job then sends its variable to a range at most 1.5 times as wide).
 */
function snapRange([lo, hi, log]: [number, number, number]): [number, number, number] | null {
  const f = log ? Math.log2 : (x: number) => x;
  const a = f(lo);
  const b = f(hi);
  const w = b - a;
  if (!(w > 0) || !Number.isFinite(w)) return null;
  const g = 2 ** Math.floor(Math.log2(w / 4));
  const [a2, b2] = [Math.floor(a / g) * g, Math.ceil(b / g) * g];
  return log ? [2 ** a2, 2 ** b2, 1] : [a2, b2, 0];
}

export interface FollowOptions {
  bits?: number;
  /** how often to ask for a frame, in ms (default 200, 5 a second; the relay's floor is 33, 30 a second) */
  everyMs?: number;
  level?: number;
  /** ask for finer blocks where the view is (stage 1); default true */
  regions?: boolean;
}

/**
 * The part of the box a flat view shows (slice, projection, a 2D run) and the level whose cells
 * are about a pixel there: a region for the job to send finer (stream/regions.ts). Null when
 * the whole box at the base level already resolves the screen, or the view cannot be told.
 * Pure, for tests: `bounds` as AppHooks.viewBounds gives them.
 */
export function viewRegion(
  v: Pick<ViewState, 'sliceAxis' | 'slicePos' | 'mode'>,
  ndim: number,
  rootCells: number,
  size: [number, number],
  bounds: [number, number, number, number] | null,
  flat: boolean,
  fileLevel: number,
): Region | null {
  if (!bounds) return null;
  const [x0, y0, x1, y1] = bounds;
  const px = Math.max((x1 - x0) * size[0], (y1 - y0) * size[1]);
  if (!(px > 0)) return null;
  // Cells across the box at a level: rootCells 2^level; the finest with cells of a pixel or more.
  const level = Math.max(0, Math.min(fileLevel, Math.floor(Math.log2(px / rootCells) + 1e-9)));
  if (!flat) return { lo: [0, 0, 0], hi: [1, 1, 1], level };
  // The screen's axes: as render/slice.wgsl has them (normal z: x, y; normal y: x, z; normal x: y, z).
  const axis = ndim < 3 ? 2 : v.sliceAxis;
  const [ua, va] = axis === 2 ? [0, 1] : axis === 1 ? [0, 2] : [1, 2];
  const clamp = (t: number) => Math.max(0, Math.min(1, t));
  const lo = [0, 0, 0];
  const hi = [1, 1, 1];
  lo[ua] = clamp(-x0 / (x1 - x0));
  hi[ua] = clamp((1 - x0) / (x1 - x0));
  // (Screen y runs down; the box's v up.)
  lo[va] = clamp(1 - (1 - y0) / (y1 - y0));
  hi[va] = clamp(1 + y0 / (y1 - y0));
  if (ndim === 3 && v.mode === 'slice') {
    lo[axis] = clamp(v.slicePos - 1e-6);
    hi[axis] = clamp(v.slicePos + 1e-6);
  }
  if (!(hi[ua] > lo[ua] && hi[va] > lo[va])) return null;
  return { lo, hi, level };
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
/** How long the relay's WebSocket may take to open before the page follows without it. */
const SOCKET_OPEN_MS = 5000;

/** Frames the socket brings ahead of the one shown, at most. */
const AHEAD = 2;
/** The page is hidden (another tab in front, the window minimized): its timers are held back. */
const pageHidden = () => typeof document !== 'undefined' && document.hidden;
/** The longest a frame waits for its turn (frames that come seldom are shown as they come). */
const MAX_PACE_MS = 1000;
/** Frames and bytes per second are over the arrivals of the last this many ms (Follower.link). */
const RATE_WINDOW_MS = 3000;

/** A 'next' asked on the socket. */
interface Asked {
  since: number;
  vars: string[];
  field: number;
  species: string | null;
}

/** A frame's number and variables, from its JSON alone (stream/wire.js). */
function frameHead(bytes: Uint8Array): { seq: number; vars: string[] } {
  const dv = new DataView(bytes.buffer, bytes.byteOffset, bytes.byteLength);
  if (bytes.length < 8) throw new Error('not a stream frame');
  const n = dv.getUint32(4, true);
  return JSON.parse(new TextDecoder().decode(bytes.subarray(8, 8 + n)));
}

/** A gzipped message, unpacked. */
async function gunzip(data: ArrayBuffer): Promise<Uint8Array> {
  const stream = new Blob([data]).stream().pipeThrough(new DecompressionStream('gzip'));
  return new Uint8Array(await new Response(stream).arrayBuffer());
}

export class Follower {
  readonly run: string;
  private base: string;
  private key: string;
  private id = Math.random().toString(36).slice(2, 10);
  // (caps: the blocks at each level of the relay's last frame, when it had one.)
  private header: (StreamHeader & { headerSeq: number; caps?: FrameJson['caps'] }) | null = null;
  private events: EventSource | null = null;
  /**
   * The relay's WebSocket (relay.mjs GET socket), when it opened: the page asks for the next
   * frame on it and the frame comes back the moment the relay has it (no notice, then a fetch).
   * Without it (an older relay, a proxy that will not upgrade), server-sent events and fetches.
   */
  private ws: WebSocket | null = null;
  /** a 'next' sent on the socket and not yet answered, and what it asked for */
  private asked: Asked | null = null;
  /**
   * Frames the socket brought, waiting to be shown, oldest first (at most AHEAD): the next is
   * asked for as each arrives, so the relay sends it while this one is shown, and they are shown
   * evenly spaced, at the pace they come (pace).
   */
  private inbox: { bytes: Uint8Array; a: Asked }[] = [];
  /** the newest frame the socket brought: what the next 'next' builds on */
  private got: { seq: number; vars: string[]; headerSeq: number } | null = null;
  /** frames' arrival: when the last came, and the mean time between them (ms) */
  private pace = { at: 0, gap: 0, shown: 0 };
  /** the relay announced a header this page has not loaded */
  private headerStale = false;
  private dec = new FrameDecoder();
  /** the mesh the page's run was built with (meshKey), and the header it was built from */
  private built = '';
  private builtHeader = 0;
  /** the field (and species) baked now */
  private baked = { field: -1, species: null as string | null };
  private latest: FrameEvent | null = null;
  private busy = false;
  private stopped = false;
  /** waiting for the next frame shown (nextShown): told true when it is, false when following stops */
  private shownWaiters: ((shown: boolean) => void)[] = [];
  /**
   * Waited for after each frame is shown, before the next (setHold): a movie of the run takes
   * its frame there, so none is shown and gone before it is drawn.
   */
  private hold: (() => Promise<void>) | null = null;
  /** paused (pause()): nothing asked of the relay until resume() */
  private pausedNow = false;
  private timers: ReturnType<typeof setInterval>[] = [];
  /** the timer that renews this viewer's wants with the relay (cleared while paused) */
  private renew: ReturnType<typeof setInterval> | null = null;
  /** frames that arrived lately: when (performance.now()) and their bytes on the wire */
  private arrivals: { at: number; bytes: number }[] = [];
  /** when the last frame arrived (performance.now(); 0: none yet) */
  private lastAt = 0;
  private level: number;
  private wanted = '';
  /** what the view wanted at the last tick (asked for when it holds still) */
  private moving = '';
  private lastJson: FrameJson | null = null;
  /** frames shown, and the last one's number, time and what it took */
  status = {
    frames: 0, builds: 0, remeshes: 0, seq: 0, time: 0, steps: 0, level: 0, fileLevel: 0, blocks: 0, changed: 0, bytes: 0, error: '',
    /** variables the field shown reads that the last frame did not have (it was held, not shown) */
    waiting: [] as string[],
    /** the run's end, once its job says so (relay.mjs `end`): where it stopped, and why */
    ended: null as { time: number; steps: number; stopped: string } | null,
    /** what holds the run up, as its job says (relay.mjs `busy`: outputs being written, say), and since when (performance.now()) */
    busy: null as { what: string; since: number } | null,
  };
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
        // (The run is there now: what the waiting said is no longer so.)
        this.status.error = '';
        break;
      } catch (e) {
        // A key the relay refuses is not a run that has not started: say so at once.
        if (this.stopped || (e as { refused?: boolean }).refused) throw e;
        this.status.error = e instanceof Error ? e.message : String(e);
        await new Promise((ok) => setTimeout(ok, 3000));
      }
    }
    // The level this device holds, from the relay's last frame, before the first frame is asked
    // (else it comes at the base level, and the right one a frame later: 10 s, say).
    if (this.header?.caps) this.chooseLevel(this.header.caps);
    // The field menu: a field whose variables are held is baked at once, another asked for.
    this.timers.push(setInterval(() => void this.watchField(), 100));
    await this.connect();
    return this.firstShown;
  }

  /** Open the link to the relay (its socket, else events and fetches), say what this viewer wants, and ask for a frame. */
  private async connect() {
    // (The relay says on connecting what holds the run up, if anything.)
    this.status.busy = null;
    if (!(await this.openSocket())) this.openEvents();
    if (this.stopped || this.pausedNow) return this.disconnect();
    this.renew = setInterval(() => void this.ask(true), RENEW_MS);
    await this.ask(true);
    this.next();
  }

  /** Close the link to the relay: no more requests (the relay forgets this viewer). */
  private disconnect() {
    this.events?.close();
    this.events = null;
    const ws = this.ws;
    this.ws = null;
    ws?.close();
    if (this.renew) clearInterval(this.renew);
    this.renew = null;
    // What was asked and not yet shown is dropped; what is held stays (and is built on after).
    this.asked = null;
    this.inbox = [];
    this.got = null;
    this.latest = null;
    this.wanted = '';
  }

  /**
   * What the view waits for: the first frame, or the field the menu shows (the frames so far
   * lack a variable it reads, or it is being baked); null when what is drawn is what is asked.
   */
  waiting(): 'first' | 'field' | null {
    if (!this.status.frames) return 'first';
    const field = this.hooks.bakeable(this.hooks.view.field) ? this.hooks.view.field : 0;
    return field !== this.baked.field || this.species() !== this.baked.species ? 'field' : null;
  }

  /** Whether following is paused (pause()). */
  get paused() {
    return this.pausedNow;
  }

  /** Stop asking the relay for anything: the view stays on the last frame shown, its field still changeable. */
  pause() {
    if (this.pausedNow || this.stopped) return;
    this.pausedNow = true;
    this.disconnect();
    this.arrivals = [];
  }

  /** Follow again after pause(): the header again (the run may have started afresh), then frames. */
  async resume() {
    if (!this.pausedNow || this.stopped) return;
    this.pausedNow = false;
    try {
      await this.loadHeader();
      this.status.error = '';
    } catch (e) {
      this.status.error = e instanceof Error ? e.message : String(e);
    }
    if (this.pausedNow || this.stopped) return;
    await this.connect();
  }

  /**
   * The link to the relay, for the status bar: how long since a frame arrived (ms; null before
   * the first), frames and bytes per second over the last few seconds, and how frames come
   * (the relay's socket, or events and fetches).
   */
  link(): { sinceMs: number | null; framesPerSec: number; bytesPerSec: number; transport: 'socket' | 'events' } {
    const now = performance.now();
    this.arrivals = this.arrivals.filter((a) => now - a.at <= RATE_WINDOW_MS);
    const a = this.arrivals;
    // Over the window, or since the first arrival in it when following began less long ago.
    const span = a.length ? Math.max(1000, Math.min(RATE_WINDOW_MS, now - a[0].at)) : RATE_WINDOW_MS;
    return {
      sinceMs: this.lastAt ? now - this.lastAt : null,
      framesPerSec: (a.length * 1000) / span,
      bytesPerSec: (a.reduce((s, x) => s + x.bytes, 0) * 1000) / span,
      transport: this.ws ? 'socket' : 'events',
    };
  }

  /** A frame arrived with `bytes` on the wire: for link(). */
  private arrived(bytes: number) {
    this.lastAt = performance.now();
    this.arrivals.push({ at: this.lastAt, bytes });
  }

  /** Whether the page follows over the relay's WebSocket (else events and fetches). */
  get socket() {
    return this.ws !== null;
  }

  /** Open the relay's WebSocket; false when it does not open (the page then uses events). */
  private openSocket(): Promise<boolean> {
    if (typeof WebSocket === 'undefined' || typeof DecompressionStream === 'undefined') return Promise.resolve(false);
    return new Promise((done) => {
      let opened = false;
      const ws = new WebSocket(`${this.base.replace(/^http/, 'ws')}/socket${this.q()}`);
      ws.binaryType = 'arraybuffer';
      const timer = setTimeout(() => {
        if (opened) return;
        ws.close();
        done(false);
      }, SOCKET_OPEN_MS);
      ws.onopen = () => {
        opened = true;
        clearTimeout(timer);
        this.ws = ws;
        done(true);
      };
      ws.onmessage = (e) => {
        if (typeof e.data === 'string') this.onSocketText(e.data);
        else void this.onSocketFrame(e.data as ArrayBuffer);
      };
      ws.onclose = () => {
        clearTimeout(timer);
        if (!opened) return done(false);
        if (this.ws !== ws) return;
        // Lost while following: on with events and fetches.
        this.ws = null;
        this.asked = null;
        if (this.stopped || this.pausedNow) return;
        console.warn(`follow ${this.run}: the relay's socket closed; following with events`);
        this.status.busy = null;
        this.openEvents();
        void this.ask(true);
      };
    });
  }

  private onSocketText(text: string) {
    const msg = JSON.parse(text);
    if (msg.t === 'end') this.status.ended = { time: msg.time, steps: msg.steps, stopped: msg.stopped };
    else if (msg.t === 'busy') this.onBusy(msg);
    else if (msg.t === 'header') {
      this.status.ended = null;
      if (msg.headerSeq !== this.header?.headerSeq) this.headerStale = true;
    }
  }

  /** Ask the relay, on the socket, for the first frame newer than the newest it brought. */
  private next() {
    if (!this.ws || this.asked || this.stopped || this.ws.readyState !== WebSocket.OPEN || this.inbox.length >= AHEAD) return;
    const field = this.hooks.bakeable(this.hooks.view.field) ? this.hooks.view.field : 0;
    const species = this.species();
    const vars = this.needs(field, species);
    // As pump: what is held carries over when the header is the one built and every variable is
    // held; held, that is, once the frames brought are shown (they are, in order).
    const held = this.got ?? { seq: this.dec.seq, vars: this.dec.vars, headerSeq: this.builtHeader };
    const since = held.seq && !this.headerStale && this.header?.headerSeq === held.headerSeq && vars.every((v) => held.vars.includes(v)) ? held.seq : 0;
    this.asked = { since, vars, field, species };
    this.ws.send(JSON.stringify({ t: 'next', vars, since, after: Math.max(this.got?.seq ?? 0, this.status.seq) }));
  }

  /** A frame the socket brought, for the 'next' asked: the next asked for at once, this one shown in turn. */
  private async onSocketFrame(data: ArrayBuffer) {
    const a = this.asked;
    if (!a || this.stopped) return;
    this.arrived(data.byteLength);
    let bytes: Uint8Array;
    try {
      bytes = await gunzip(data);
      const head = frameHead(bytes);
      // (A frame from before a header this page has not loaded builds on nothing after it.)
      this.got = { seq: head.seq, vars: head.vars, headerSeq: this.headerStale ? -1 : (this.header?.headerSeq ?? 0) };
    } catch (e) {
      this.asked = null;
      this.fail(e);
      return;
    }
    const now = performance.now();
    if (this.pace.at) this.pace.gap = this.pace.gap ? 0.8 * this.pace.gap + 0.2 * (now - this.pace.at) : now - this.pace.at;
    this.pace.at = now;
    this.inbox.push({ bytes, a });
    this.asked = null;
    this.next();
    void this.showInbox();
  }

  /** Show the frames the socket brought, one at a time, evenly spaced at the pace they come. */
  private async showInbox() {
    if (this.busy) return;
    this.busy = true;
    try {
      while (this.inbox.length && !this.stopped) {
        // Not before its turn: a frame's gap after the last shown, unless frames are piling up.
        // Never longer than the gap asked for: arrivals follow this page's own asks, so a gap
        // measured long (a mesh being built) would otherwise hold every frame after it back.
        // Not while the page is hidden: the browser holds its timers back there (a second at
        // least, a minute after a while), so frames piled up and were shown in a burst when the
        // page came back. Shown as they come instead, no one seeing them evenly spaced.
        const gap = Math.min(this.pace.gap, this.opts.everyMs ?? DEFAULT_EVERY_MS);
        const wait = this.pace.shown + 0.9 * gap - performance.now();
        if (this.inbox.length < AHEAD && wait > 0 && !pageHidden()) await new Promise((ok) => setTimeout(ok, Math.min(wait, MAX_PACE_MS)));
        if (this.stopped) break;
        const { bytes, a } = this.inbox.shift()!;
        this.next();
        try {
          if (this.headerStale) {
            this.headerStale = false;
            await this.loadHeader();
          }
          if (!a.since) this.dec.reset();
          await this.take(bytes, a.vars, a.field, a.species);
        } catch (e) {
          // What follows built on it: dropped, and the next asked for whole.
          this.inbox = [];
          this.got = null;
          this.dec.reset();
          this.fail(e);
        }
        this.pace.shown = performance.now();
      }
    } finally {
      this.busy = false;
    }
    this.next();
  }

  /** Follow with server-sent events and a fetch for each frame (no socket). */
  private openEvents() {
    this.events = new EventSource(`${this.base}/events${this.q()}`);
    this.events.addEventListener('frame', (e) => {
      this.latest = JSON.parse((e as MessageEvent).data);
      void this.pump();
    });
    // The run ended (its last frame came before this): a next job of a chain sends a header again.
    this.events.addEventListener('end', (e) => {
      const { time, steps, stopped } = JSON.parse((e as MessageEvent).data);
      this.status.ended = { time, steps, stopped };
    });
    this.events.addEventListener('busy', (e) => this.onBusy(JSON.parse((e as MessageEvent).data)));
    this.events.addEventListener('header', (e) => {
      this.status.ended = null;
      const { headerSeq } = JSON.parse((e as MessageEvent).data);
      if (headerSeq !== this.header?.headerSeq) void this.loadHeader().catch((err) => this.fail(err));
    });
  }

  /** What holds the run up (relay.mjs `busy`: { what, ms so far }; what null: nothing). */
  private onBusy(msg: { what: string | null; ms: number }) {
    this.status.busy = msg.what ? { what: String(msg.what), since: performance.now() - (Number(msg.ms) || 0) } : null;
  }

  /** Ask for a frame this often (ms) from now on. */
  setEvery(ms: number) {
    this.opts.everyMs = ms;
    void this.ask();
  }

  /** Resolves once the next frame is shown (true), or following stops first (false): a movie of the run takes a frame each time. */
  nextShown(): Promise<boolean> {
    if (this.stopped) return Promise.resolve(false);
    return new Promise((ok) => this.shownWaiters.push(ok));
  }

  /** Wait for `fn` after each frame shown, before the next is (null: no longer). */
  setHold(fn: (() => Promise<void>) | null) {
    this.hold = fn;
  }

  private tellShown(shown: boolean) {
    const w = this.shownWaiters;
    this.shownWaiters = [];
    for (const ok of w) ok(shown);
  }

  stop() {
    this.stopped = true;
    this.tellShown(false);
    this.disconnect();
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
    if (res.status === 401 || res.status === 403) {
      throw Object.assign(new Error(`the relay refused ${this.key ? 'this key' : 'to show the run without a key'} (${res.status}): add ?key=… with its viewing token`), { refused: true });
    }
    if (!res.ok) throw new Error(`the relay has no run "${this.run}" yet (${res.status}): start the job with --stream`);
    this.header = await res.json();
  }

  /** The species shown, by name, when the field is a mass fraction. */
  private species(): string | null {
    const v = this.hooks.view;
    return v.field === 19 ? (this.hooks.cfg().problem.species?.[v.species] ?? null) : null;
  }

  /** The region this view wants finer than the base level, if any: rounded out to 1/64 of the box so small pans ask nothing new, its level held to what the device can hold beside the base. */
  private region(): Region | null {
    const h = this.header;
    const json = this.lastJson;
    if (!h || !json || this.opts.regions === false) return null;
    const v = this.hooks.view;
    const flat = this.hooks.flat();
    const axis = h.ndim < 3 ? 2 : v.sliceAxis;
    const screen = flat ? (axis === 2 ? [0, 1] : axis === 1 ? [0, 2] : [1, 2]) : [0, 1, 2];
    const rootCells = Math.max(...screen.map((a) => h.rootSize[a]));
    const r = viewRegion(v, h.ndim, rootCells, this.hooks.viewSize(), this.hooks.viewBounds(), flat, json.fileLevel);
    if (!r) return null;
    const lo = r.lo.map((t) => Math.floor(t * 64) / 64);
    const hi = r.hi.map((t) => Math.ceil(t * 64) / 64);
    // Blocks of the run's mesh at a level, in the share of the box the region covers (a slab
    // one block thick for a slice): what the region would add to the viewer's atlas.
    const act = [0, 1, 2].filter((a) => h.blockSize[a] > 1);
    const budget = this.capacity() / 2;
    let level = r.level;
    for (; level > this.level; level--) {
      const share = act.reduce((p, a) => p * Math.min(1, hi[a] - lo[a] + 2 / ((h.rootSize[a] / h.blockSize[a]) << level)), 1);
      if (json.caps[level].nodes * share <= budget) break;
    }
    return level > this.level ? { lo, hi, level } : null;
  }

  /**
   * The variables field `field` needs (io/view.ts fieldVariables): the run's settings say
   * whether it is relativistic once its mesh is built; before, all a field could need.
   */
  private needs(field: number, species: string | null) {
    return this.built ? fieldVariables(field, species, this.hooks.cfg().relativity === 'special') : bakeVariables(field, species);
  }

  /**
   * The precision the job is to send each variable at (codec.ts ShowRanges): the colour range of
   * a field that shows one variable as it is; a variable the field computes from, as precisely
   * as its blocks allow (null); one the field does not read (density beside the pressure, say),
   * the frame's own error allowed (left out).
   */
  private ranges(field: number, vars: string[]): Record<string, [number, number, number] | null> {
    const asIs = this.built && this.hooks.cfg().relativity !== 'special' ? SHOWN_AS_IS[field] : undefined;
    const shown = asIs ? this.hooks.shownRange?.() ?? null : null;
    const out: Record<string, [number, number, number] | null> = {};
    for (const v of vars) {
      if (v === asIs) out[v] = shown ? snapRange(shown) : null;
      else if (!asIs) out[v] = null;
    }
    return out;
  }

  private want() {
    const field = this.hooks.bakeable(this.hooks.view.field) ? this.hooks.view.field : 0;
    const region = this.region();
    const vars = this.needs(field, this.species());
    return {
      vars,
      level: this.level,
      bits: this.opts.bits ?? 12,
      everyMs: this.opts.everyMs ?? DEFAULT_EVERY_MS,
      // (This page undoes predicted records: the job may send them once every viewer says so.)
      pred: true,
      ranges: this.ranges(field, vars),
      ...(region ? { regions: [region] } : {}),
    };
  }

  /** Tell the relay what this viewer wants (when it changed, or `renew`). */
  private async ask(renew = false) {
    if (this.stopped || this.pausedNow) return;
    const text = JSON.stringify(this.want());
    if (!renew && text === this.wanted) return;
    this.wanted = text;
    if (this.ws?.readyState === WebSocket.OPEN) {
      this.ws.send(JSON.stringify({ t: 'want', viewer: this.id, ...JSON.parse(text) }));
      return;
    }
    try {
      await fetch(`${this.base}/viewers/${this.id}${this.q()}`, { method: 'POST', headers: { 'content-type': 'application/json' }, body: text });
    } catch (e) {
      this.status.error = `the relay cannot be reached: ${e instanceof Error ? e.message : e}`;
    }
  }

  private async watchField() {
    if (this.stopped || !this.dec.seq) return;
    const field = this.hooks.bakeable(this.hooks.view.field) ? this.hooks.view.field : 0;
    const species = this.species();
    if (field === this.baked.field && species === this.baked.species) {
      // The view moved, or its colour range changed: asked once it has held still for two
      // ticks, even while a frame is being shown.
      const text = JSON.stringify(this.want());
      if (text !== this.wanted && text === this.moving) await this.ask();
      this.moving = text;
      return;
    }
    // Another field: its variables asked for at once, even while a frame is being shown.
    await this.ask();
    if (this.busy) return;
    // The variables the field needs are held: bake it now from what is held.
    if (this.needs(field, species).every((v) => this.dec.vars.includes(v))) {
      this.busy = true;
      try {
        await this.bake(this.dec.all(), field, species);
      } catch (e) {
        this.fail(e);
      } finally {
        this.busy = false;
      }
      // (Frames the socket brought meanwhile.)
      if (this.inbox.length) void this.showInbox();
    }
  }

  /** Fetch and show the newest frame announced, one at a time. */
  private async pump() {
    if (this.busy || this.stopped || this.pausedNow || !this.latest) return;
    const ev = this.latest;
    if (ev.seq === this.status.seq) return;
    this.busy = true;
    try {
      if (ev.headerSeq !== this.header?.headerSeq) await this.loadHeader();
      const field = this.hooks.bakeable(this.hooks.view.field) ? this.hooks.view.field : 0;
      const species = this.species();
      const vars = this.needs(field, species);
      // What is held carries over, block by block, when the header is the same and every
      // variable asked for is held (the relay sends SAME only for blocks the frame `since` had).
      const since = this.dec.seq && ev.headerSeq === this.builtHeader && vars.every((v) => this.dec.vars.includes(v)) ? this.dec.seq : 0;
      if (!since) this.dec.reset();
      const res = await fetch(`${this.base}/frame${this.q({ vars: vars.join(','), since, viewer: this.id })}`);
      if (!res.ok) throw new Error(`the relay's frame: ${res.status} ${await res.text()}`);
      const body = new Uint8Array(await res.arrayBuffer());
      // (The bytes on the wire are gzipped, the browser unpacking them: about what came.)
      this.arrived(Number(res.headers.get('content-length')) || body.length);
      await this.take(body, vars, field, species);
    } catch (e) {
      this.fail(e);
    } finally {
      this.busy = false;
    }
    // A newer frame came while this one was being shown.
    if (this.latest && this.latest.seq !== this.status.seq) void this.pump();
  }

  /** Decode a frame (the relay's bytes, unzipped) and show it, unless it lacks a variable `vars` needs. */
  private async take(bytes: Uint8Array, vars: string[], field: number, species: string | null) {
    const { json, changed } = this.dec.decode(bytes);
    // A frame made before the job heard this viewer's new field lacks a variable the field
    // reads: it is held, not shown (baked, the variable would read as 0), until one that has it.
    const missing = vars.filter((v) => !json.vars.includes(v));
    this.status.waiting = missing;
    if (missing.length) this.status.seq = json.seq;
    else {
      await this.show(json, changed, field, species);
      Object.assign(this.status, { frames: this.status.frames + 1, seq: json.seq, time: json.time, steps: json.steps, level: json.level, fileLevel: json.fileLevel, blocks: json.levels.length, changed: changed.levels.length, bytes: bytes.length, error: '' });
      this.choose(json);
      this.resolveFirst();
    }
  }

  /** Tree blocks this device's atlas holds. */
  private capacity() {
    const h = this.header!;
    return AmrSim.viewCapacity(this.hooks.device(), h.ndim, viewBakedBlockBytes(h.ndim), 0);
  }

  /** The finest level this device holds everywhere, from the frame's counts of blocks at each level (half the atlas when regions take the rest). */
  private choose(json: FrameJson) {
    this.lastJson = json;
    if (this.chooseLevel(json.caps)) void this.ask();
  }

  /** Set the level from counts of blocks at each level (choose); true when it changed. */
  private chooseLevel(caps: FrameJson['caps']) {
    const most = this.capacity() / (this.opts.regions === false ? 1 : 2);
    let level = 0;
    caps.forEach((c, l) => {
      if (c.nodes <= most) level = l;
    });
    if (this.opts.level !== undefined) level = Math.min(level, this.opts.level);
    if (level === this.level) return false;
    this.level = level;
    return true;
  }

  private async show(json: FrameJson, changed: FrameBlocks, field: number, species: string | null) {
    const h = this.header!;
    const mk = meshKey(json);
    // Another mesh of the same run: split and merge blocks in place, and bake those that are new
    // (a block in both meshes keeps its field; the decoder lists the new ones as changed).
    const sim = this.hooks.sim();
    const inPlace =
      mk !== this.built &&
      h.headerSeq === this.builtHeader &&
      this.baked.field >= 0 &&
      sim instanceof AmrSim &&
      sim.setViewMesh(Int32Array.from(json.levels), Int32Array.from(json.locations));
    if (inPlace) {
      this.built = mk;
      this.status.remeshes++;
      const same = field === this.baked.field && species === this.baked.species;
      await this.bake(same ? changed : this.dec.all(), field, species);
    } else if (mk !== this.built || h.headerSeq !== this.builtHeader) {
      this.hooks.stage(`Building ${this.run}'s mesh: ${json.levels.length} blocks to level ${json.level} of ${json.fileLevel}`);
      const { headerSeq: _s, ...head } = h;
      const snap: Snapshot = {
        ...head,
        time: json.time,
        steps: json.steps,
        levels: Int32Array.from(json.levels),
        locations: Int32Array.from(json.locations),
        data: {},
        // (The run's every level, so later meshes finer where viewers look fit in place; an
        // atlas with room for more blocks than this mesh has, within what the device holds.)
        view: { level: json.fileLevel, nodes: Math.min(this.capacity(), Math.ceil(1.5 * (json.nodes ?? json.caps[json.level].nodes)) + 64), fileLevel: json.fileLevel, baked: true },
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
    if (sim) this.hooks.device().queue.writeBuffer(sim.clockBuffer, 0, clockState(this.hooks.cfg(), json.time, json.steps));
    this.hooks.invalidate();
    this.tellShown(true);
    // (Its errors are the movie's, which ends with them: not this run's.)
    if (this.hold) await this.hold().catch(() => {});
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
