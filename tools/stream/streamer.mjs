// The runner's side of the live stream (plans/live-stream.md, section 2.3): one run's link to a
// relay (tools/stream/relay.mjs). It sends the run's header, asks the relay what the viewers
// want, has the page pack a frame of that (window.shaderous.streamFrame, which posts the frame
// back to this process: session.mjs call.onStreamFrame), and passes each frame on, deflated.
// Nothing here may stop or slow the run: a relay that cannot be reached is tried again later,
// and frames are skipped meanwhile.
import { deflateSync } from 'node:zlib';

/** How often to ask the relay whether anyone is watching, when no one is. */
const IDLE_POLL_MS = 3000;
/** Waits after a failure, doubling up to the last. */
const BACKOFF_MS = [2000, 5000, 15000, 60000];
/** What the viewers want is asked again at most this often while frames go out faster. */
const INTEREST_MS = 1000;
/** Frames on their way to the relay at most (in order, one connection): the next waits for room. */
const MAX_QUEUED = 2;
/** A line of the log per frame at most this often; the frames between are counted in it. */
const LOG_MS = 1000;

export class Streamer {
  /**
   * @param {{ url: string, token: string, call: Function, log: (m: string) => void }} opts
   *   url: the run's address on the relay, http(s)://host:port/runs/<name>
   */
  constructor({ url, token, call, log }) {
    if (!/^https?:\/\/[^/]+\/runs\/[\w.-]+$/.test(url)) throw new Error(`--stream takes http(s)://host[:port]/runs/<name>, not "${url}"`);
    this.url = url;
    this.headers = { authorization: `Bearer ${token}` };
    this.call = call;
    this.log = log;
    this.due = 0;
    this.failures = 0;
    this.headerSent = false;
    this.frames = 0;
    this.bytes = 0;
    this.gpu = false;
    this.ticking = false;
    // Frames go to the relay one after another, without the page waiting for each to arrive.
    this.queue = Promise.resolve();
    this.queued = 0;
    this.queueError = null;
    this.want = null;
    this.wantAt = 0;
    this.lastLog = 0;
    this.unlogged = 0;
    call.onStreamFrame((buf) => this.forward(buf));
  }

  /** Milliseconds until the next frame (or check for viewers) is due. */
  msUntilDue() {
    return Math.max(0, this.due - Date.now());
  }

  async fetch(path, init = {}) {
    const go = () => fetch(`${this.url}/${path}`, { ...init, headers: { ...this.headers, ...(init.headers ?? {}) }, signal: AbortSignal.timeout(60_000) });
    let res;
    try {
      res = await go();
    } catch {
      // A kept-alive connection the other side closed as this went out: once more, on a new one.
      res = await go();
    }
    if (!res.ok) throw Object.assign(new Error(`${path}: ${res.status} ${(await res.text()).slice(0, 200)}`), { status: res.status });
    return res;
  }

  /**
   * The page's frame, on to the relay: queued behind the ones before it, so they arrive in
   * order, and the page goes on at once. A frame that fails stops the rest (each builds on the
   * one before): the next tick starts afresh with a header.
   */
  forward(buf) {
    const body = deflateSync(buf, { level: 3 });
    this.queued++;
    this.queue = this.queue.then(async () => {
      try {
        if (this.queueError) return;
        await this.fetch('frame', { method: 'POST', body, headers: { 'content-type': 'application/octet-stream', 'content-encoding': 'deflate' } });
        this.frames++;
        this.bytes += body.length;
      } catch (e) {
        this.queueError = e;
      } finally {
        this.queued--;
      }
    });
    return body.length;
  }

  /** Every frame queued sent (or given up on). */
  async drain() {
    await this.queue;
  }

  /**
   * The run ended (or stopped): a last frame of where it stands, at once, if anyone is
   * watching, then the relay told it ended, and why. The next run starts with a header again.
   * Never throws.
   */
  async finish({ time, steps, stopped }) {
    while (this.ticking) await new Promise((ok) => setTimeout(ok, 50));
    const frames = this.frames;
    this.due = 0;
    this.wantAt = 0;
    await this.tick();
    await this.drain();
    try {
      await this.fetch('end', { method: 'POST', body: JSON.stringify({ time, steps, stopped }), headers: { 'content-type': 'application/json' } });
      this.log(`  stream: run ended (${stopped}), ${this.frames > frames ? 'its last frame sent' : 'no last frame (no one watching, or the relay out of reach)'}`);
    } catch (e) {
      this.log(`  stream: the relay was not told the run ended: ${e.message.split('\n')[0]}`);
    }
    this.headerSent = false;
    this.due = 0;
  }

  /** Send a frame if one is due and anyone is watching; never throws. */
  async tick() {
    if (Date.now() < this.due || this.ticking) return;
    this.ticking = true;
    try {
      // A frame that did not arrive: the ones after it are useless to the relay; start afresh.
      if (this.queueError) {
        await this.drain();
        const e = this.queueError;
        this.queueError = null;
        this.headerSent = false;
        throw e;
      }
      // The relay still taking frames sent before: this one waits (a slow link sets the pace).
      if (this.queued >= MAX_QUEUED) {
        this.due = Date.now() + 5;
        return;
      }
      if (!this.headerSent) {
        await this.drain();
        const header = await this.call('streamHeader');
        await this.fetch('header', { method: 'PUT', body: JSON.stringify(header), headers: { 'content-type': 'application/json' } });
        await this.call('streamReset');
        this.headerSent = true;
        this.log(`  stream: header sent to ${this.url}`);
      }
      // What the viewers want: asked each frame at a frame a second or slower, else once a second.
      if (!this.want || Date.now() - this.wantAt >= Math.min(INTEREST_MS, this.want.everyMs || INTEREST_MS) || !this.want.viewers) {
        this.want = await (await this.fetch('interest')).json();
        this.wantAt = Date.now();
      }
      const want = this.want;
      if (!want.viewers) {
        this.due = Date.now() + IDLE_POLL_MS;
        return;
      }
      const t0 = Date.now();
      const r = await this.call('streamFrame', { vars: want.vars, level: want.level, bits: want.bits, regions: want.regions ?? [] });
      // Nothing new (the run had not stepped since the last frame): asked again shortly.
      if (r.skipped) {
        this.gpu = !!r.gpu;
        this.due = Date.now() + Math.min(want.everyMs, 10);
        return;
      }
      this.due = t0 + want.everyMs;
      // Packed on the GPU: the runner asks for frames while the run goes on (cli.mjs runStreaming).
      this.gpu = !!r.gpu;
      if (this.failures) this.log(`  stream: going again`);
      this.failures = 0;
      if (Date.now() - this.lastLog >= LOG_MS) {
        const more = this.unlogged ? ` (and ${this.unlogged} more since the last line)` : '';
        this.log(`  stream: frame ${r.seq}, t = ${r.time.toPrecision(5)}, ${r.blocks} blocks to level ${r.level}: ${(r.bytes / 1e3).toFixed(0)} kB packed (${r.same} same, ${r.uniform} uniform, ${r.quant} quantized) in ${r.ms} ms${r.gpu ? ' on the GPU' : ''}${more}`);
        this.lastLog = Date.now();
        this.unlogged = 0;
      } else this.unlogged++;
    } catch (e) {
      // The relay restarted (no header), or lost a block the job thinks it holds: start afresh.
      if (e.status === 409 || e.status === 400) this.headerSent = false;
      this.want = null;
      const wait = BACKOFF_MS[Math.min(this.failures, BACKOFF_MS.length - 1)];
      if (this.failures < 3 || this.failures % 10 === 0) this.log(`  stream: ${e.message.split('\n')[0]}; trying again in ${wait / 1000} s`);
      this.failures++;
      this.due = Date.now() + wait;
    } finally {
      this.ticking = false;
    }
  }
}
