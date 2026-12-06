// The runner's side of the live stream (plans/live-stream.md, section 2.3): one run's link to a
// relay (tools/stream/relay.mjs). It sends the run's header, asks the relay what the viewers
// want, has the page pack frames of that (window.shaderous.streamFrame, one at a time; or
// streamTap, frames taken from inside the batches of steps on the GPU as the run goes on), which
// the page posts back to this process (session.mjs call.onStreamFrame), and passes each frame
// on, compressed (zstd where the relay takes it, else deflate).
// Nothing here may stop or slow the run: a relay that cannot be reached is tried again later,
// and frames are skipped meanwhile.
import zlib, { constants, deflateSync } from 'node:zlib';

// zstd came in Node 22.15: off the module, so older Node still loads this (and deflates).
const { zstdCompressSync } = zlib;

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
    // Frames tapped from the steps (streamTap) going: the request they were asked for, as JSON.
    this.tapping = null;
    // While the header goes again, frames the page posts are of the stream before it: dropped.
    this.paused = false;
    // How frames are compressed: what the relay said it takes, in its reply to the header.
    this.encoding = 'deflate';
    // Waking the loop that ticks (sleep()) when the viewers' wants changed (wake()); and that
    // they did, until the next tick asks the relay again (a tick under way when it came would
    // otherwise put the next a second off).
    this.waker = null;
    this.stale = false;
    call.onStreamFrame((buf) => this.forward(buf));
  }

  /**
   * Wait `ms`, or less if the viewers' wants change meanwhile (a frame's reply says so): the
   * loop that ticks sleeps here, so a viewer's new field reaches the job within a frame, not
   * at the next check a second on.
   */
  sleep(ms) {
    return new Promise((ok) => {
      const t = setTimeout(done, ms);
      function done() {
        clearTimeout(t);
        ok();
      }
      this.waker = done;
    });
  }

  /** The viewers' wants changed: ask the relay again at once. */
  wake() {
    this.stale = true;
    const w = this.waker;
    this.waker = null;
    w?.();
  }

  /** Milliseconds until the next frame (or check for viewers) is due. */
  msUntilDue() {
    return this.stale ? 0 : Math.max(0, this.due - Date.now());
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
   * order. Resolves once there is room for the next (the page waits that long, and packs no more
   * meanwhile). A frame that fails stops the rest (each builds on the one before): the next tick
   * starts afresh with a header, and the page is told (it starts afresh too).
   */
  async forward(buf) {
    if (this.paused) return 0;
    if (this.queueError) throw this.queueError;
    // zstd at its fastest level: a 2 MB frame in about 4 ms and half deflate's size (deflate 3, ~29 ms).
    const zstd = this.encoding === 'zstd';
    const body = zstd ? zstdCompressSync(buf, { params: { [constants.ZSTD_c_compressionLevel]: 1 } }) : deflateSync(buf, { level: 3 });
    this.queued++;
    this.queue = this.queue.then(async () => {
      try {
        if (this.queueError) return;
        const res = await this.fetch('frame', { method: 'POST', body, headers: { 'content-type': 'application/octet-stream', 'content-encoding': zstd ? 'zstd' : 'deflate' } });
        // (An older relay says no `wants`: the job asks once a second, as before.)
        const { wants } = await res.json().catch(() => ({}));
        if (wants && this.want && wants !== this.want.wants) this.wake();
        this.frames++;
        this.bytes += body.length;
      } catch (e) {
        this.queueError = e;
      } finally {
        this.queued--;
      }
    });
    while (this.queued >= MAX_QUEUED && !this.queueError) await this.queue.then(() => {}, () => {});
    if (this.queueError) throw this.queueError;
    return body.length;
  }

  /** Frames tapped from the steps stopped, if going; what went out since last asked. */
  async untap() {
    if (!this.tapping) return null;
    this.tapping = null;
    return this.call('streamTap', null);
  }

  /** Every frame queued sent (or given up on). */
  async drain() {
    await this.queue;
  }

  /**
   * Tell the viewers what holds the run up at its time `t` ("writing a checkpoint at t = 68", say),
   * or that it is over (null), before and after work that stops the steps and with them the
   * frames. The frames queued go first (a few seconds at most), so the relay hears it after
   * them. Quick, and never throws: a relay out of reach is no reason to hold the run up longer.
   */
  async busy(what, t) {
    if (!this.headerSent) return;
    await Promise.race([this.drain(), new Promise((ok) => setTimeout(ok, 5000))]);
    try {
      const res = await fetch(`${this.url}/status`, {
        method: 'POST',
        body: JSON.stringify({ busy: what, ...(Number.isFinite(t) ? { t } : {}) }),
        headers: { ...this.headers, 'content-type': 'application/json' },
        signal: AbortSignal.timeout(3000),
      });
      await res.arrayBuffer();
    } catch {}
  }

  /**
   * The run ended (or stopped): a last frame of where it stands, at once, if anyone is
   * watching, then the relay told it ended, and why. The next run starts with a header again.
   * Never throws.
   */
  async finish({ time, steps, stopped }) {
    while (this.ticking) await new Promise((ok) => setTimeout(ok, 50));
    await this.untap().catch(() => {});
    this.final = true;
    const frames = this.frames;
    this.due = 0;
    this.wantAt = 0;
    await this.tick();
    this.final = false;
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
    if ((Date.now() < this.due && !this.stale) || this.ticking) return;
    this.ticking = true;
    try {
      // A frame that did not arrive: the ones after it are useless to the relay; start afresh.
      if (this.queueError) {
        await this.untap().catch(() => {});
        await this.drain();
        const e = this.queueError;
        this.queueError = null;
        this.headerSent = false;
        throw e;
      }
      // The relay still taking frames sent before: this one waits (a slow link sets the pace).
      // (Frames tapped from the steps wait in forward(): a tick then only asks what the viewers
      // want, which must not wait behind them, or a viewer's new field waits a second.)
      if (this.queued >= MAX_QUEUED && !(this.gpu && this.tapping && this.headerSent && !this.final)) {
        this.due = Date.now() + 5;
        return;
      }
      if (!this.headerSent) {
        this.paused = true;
        try {
          await this.untap();
          await this.drain();
          const header = await this.call('streamHeader');
          const res = await (await this.fetch('header', { method: 'PUT', body: JSON.stringify(header), headers: { 'content-type': 'application/json' } })).json().catch(() => ({}));
          // An older relay names no encodings: it inflates deflate only.
          this.encoding = zstdCompressSync && Array.isArray(res.encodings) && res.encodings.includes('zstd') ? 'zstd' : 'deflate';
          await this.call('streamReset');
        } finally {
          this.paused = false;
        }
        this.headerSent = true;
        this.log(`  stream: header sent to ${this.url} (frames ${this.encoding === 'zstd' ? 'zstd' : 'deflated'})`);
      }
      // What the viewers want: asked each frame at a frame a second or slower, else once a second.
      if (this.stale || !this.want || Date.now() - this.wantAt >= Math.min(INTEREST_MS, this.want.everyMs || INTEREST_MS) || !this.want.viewers) {
        this.stale = false;
        this.want = await (await this.fetch('interest')).json();
        this.wantAt = Date.now();
      }
      const want = this.want;
      if (!want.viewers) {
        this.report(await this.untap());
        this.due = Date.now() + IDLE_POLL_MS;
        return;
      }
      const request = { vars: want.vars, level: want.level, bits: want.bits, regions: want.regions ?? [], predict: want.pred === true, ...(want.ranges ? { ranges: want.ranges } : {}) };
      // Packed on the GPU, the run going on: frames tapped from its steps, the request asked
      // again each time the viewers are (a frame here and there at a run's end: finish).
      if (this.gpu && !this.final) {
        const key = JSON.stringify([request, want.everyMs]);
        const r = await this.call('streamTap', { request, everyMs: want.everyMs });
        this.tapping = key;
        this.report(r);
        this.due = Date.now() + INTEREST_MS;
        return;
      }
      const t0 = Date.now();
      const r = await this.call('streamFrame', request);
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
      this.fail(e);
    } finally {
      this.ticking = false;
    }
  }

  /** What the frames tapped from the steps did since last asked (streamTap's answer), logged. */
  report(r) {
    if (!r) return;
    if (r.error) throw new Error(r.error);
    if (!r.frames) return;
    if (this.failures) this.log(`  stream: going again`);
    this.failures = 0;
    const l = r.last;
    this.log(`  stream: ${r.frames} frames tapped from the steps (${(r.bytes / 1e3).toFixed(0)} kB packed${r.dropped ? `, ${r.dropped} with nothing new` : ''}); the last ${l.seq}, t = ${l.time.toPrecision(5)}, ${l.blocks} blocks to level ${l.level} (${l.same} same, ${l.uniform} uniform, ${l.quant} quantized)`);
  }

  /** A tick that failed: started afresh after a wait. */
  fail(e) {
    {
      // The relay restarted (no header), or lost a block the job thinks it holds: start afresh.
      if (e.status === 409 || e.status === 400) this.headerSent = false;
      this.want = null;
      const wait = BACKOFF_MS[Math.min(this.failures, BACKOFF_MS.length - 1)];
      if (this.failures < 3 || this.failures % 10 === 0) this.log(`  stream: ${e.message.split('\n')[0]}; trying again in ${wait / 1000} s`);
      this.failures++;
      this.due = Date.now() + wait;
    }
  }
}
