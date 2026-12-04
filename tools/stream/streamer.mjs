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

  /** The page's frame, on to the relay. */
  async forward(buf) {
    const body = deflateSync(buf, { level: 3 });
    await this.fetch('frame', { method: 'POST', body, headers: { 'content-type': 'application/octet-stream', 'content-encoding': 'deflate' } });
    this.frames++;
    this.bytes += body.length;
    return body.length;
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
    await this.tick();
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
      if (!this.headerSent) {
        const header = await this.call('streamHeader');
        await this.fetch('header', { method: 'PUT', body: JSON.stringify(header), headers: { 'content-type': 'application/json' } });
        await this.call('streamReset');
        this.headerSent = true;
        this.log(`  stream: header sent to ${this.url}`);
      }
      const want = await (await this.fetch('interest')).json();
      if (!want.viewers) {
        this.due = Date.now() + IDLE_POLL_MS;
        return;
      }
      const t0 = Date.now();
      const r = await this.call('streamFrame', { vars: want.vars, level: want.level, bits: want.bits, regions: want.regions ?? [] });
      this.due = t0 + want.everyMs;
      // Packed on the GPU: the runner asks for frames while the run goes on (cli.mjs runStreaming).
      this.gpu = !!r.gpu;
      if (this.failures) this.log(`  stream: going again`);
      this.failures = 0;
      this.log(`  stream: frame ${r.seq}, t = ${r.time.toPrecision(5)}, ${r.blocks} blocks to level ${r.level}: ${(r.bytes / 1e3).toFixed(0)} kB packed (${r.same} same, ${r.uniform} uniform, ${r.quant} quantized) in ${r.ms} ms${r.gpu ? ' on the GPU' : ''}`);
    } catch (e) {
      // The relay restarted (no header), or lost a block the job thinks it holds: start afresh.
      if (e.status === 409 || e.status === 400) this.headerSent = false;
      const wait = BACKOFF_MS[Math.min(this.failures, BACKOFF_MS.length - 1)];
      if (this.failures < 3 || this.failures % 10 === 0) this.log(`  stream: ${e.message.split('\n')[0]}; trying again in ${wait / 1000} s`);
      this.failures++;
      this.due = Date.now() + wait;
    } finally {
      this.ticking = false;
    }
  }
}
