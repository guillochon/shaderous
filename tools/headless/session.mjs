// A headless simulator: the page served (by Vite from a checkout, from the built page in dist/
// when installed from npm, or from a URL given), opened in Chrome with WebGPU, and its scripting
// API (window.shaderous, docs/api.md) callable from Node. Shared by the command-line runner
// (cli.mjs) and the MCP server (mcp.mjs).
import { closeSync, createReadStream, existsSync, fstatSync, openSync, readSync, statSync, writeSync } from 'node:fs';
import { randomBytes } from 'node:crypto';
import { readFile } from 'node:fs/promises';
import { createServer as createHttpServer } from 'node:http';
import os from 'node:os';
import path from 'node:path';
import { fileURLToPath } from 'node:url';
import { writeAthdfInWorker } from './athdf_writer.mjs';
import { closeBrowser } from './close.mjs';
import { acceptSocket } from '../stream/ws.mjs';

export const REPO = path.resolve(path.dirname(fileURLToPath(import.meta.url)), '../..');
// SHADEROUS_DIST: another built page (a frozen build, kept while the source changes under a long batch).
const DIST = path.resolve(process.env.SHADEROUS_DIST ?? path.join(REPO, 'dist'));

/**
 * What serves the page when no URL is given: 'vite' (the source, in a checkout) or 'dist' (the
 * built page; the npm package ships dist/ and no source). SHADEROUS_SERVE=dist or vite chooses.
 */
function serveMode() {
  const env = process.env.SHADEROUS_SERVE;
  if (env === 'dist' || env === 'vite') return env;
  return existsSync(path.join(REPO, 'src')) ? 'vite' : 'dist';
}

const MIME = {
  '.html': 'text/html; charset=utf-8', '.js': 'text/javascript', '.mjs': 'text/javascript',
  '.css': 'text/css', '.json': 'application/json', '.wasm': 'application/wasm',
  '.svg': 'image/svg+xml', '.png': 'image/png', '.ico': 'image/x-icon', '.txt': 'text/plain',
};

/** The built page (dist/) on a free local port; resolves to { url, close }. */
/**
 * Files this process lets the page fetch (viewAthdf), by a token in their URL: served from where
 * they are, streamed, never read whole. Only files named here are served.
 */
const servedFiles = new Map();
const SERVED_PREFIX = '/__shaderous-file/';
/**
 * Where the page's live-stream frames go (plans/live-stream.md: the page sends each packed frame
 * to the server that serves it, as binary, rather than through page.evaluate): set by
 * call.onStreamFrame. Each is answered once taken, so the page sends one at a time. On a
 * WebSocket (STREAM_SOCKET; Chrome's fetch uploads a 2 MB frame at a quarter of the speed), or
 * posted (STREAM_PATH) where the socket does not open.
 */
let streamSink = null;
const STREAM_PATH = '/__shaderous-stream/frame';
const STREAM_SOCKET = '/__shaderous-stream/socket';
/**
 * The largest piece of a frame the socket takes. A frame comes in pieces (STREAM_PIECE_BYTES in
 * src/ui/api.ts), never whole: Chrome's DevTools protocol hands Playwright every message the page
 * sends on a WebSocket, as base64 in one string, and a frame of 400 MB or more (a 4096^3 run with
 * a viewer's region to level 7) made one longer than Node's strings can be: the runner died
 * (ERR_STRING_TOO_LONG in Playwright's pipe).
 */
const STREAM_MAX_PIECE = 64 << 20;
/** The largest frame, its pieces together. */
const STREAM_MAX_BYTES = 2 * 1024 ** 3;
/**
 * A server's upgrade to the frames' socket: a frame's pieces (binary messages) and then "end",
 * each frame to the sink in turn and answered "ok" or "error: why".
 */
function serveStreamSocket(req, socket) {
  if (new URL(req.url, 'http://x').pathname !== STREAM_SOCKET) return false;
  const conn = acceptSocket(req, socket, { maxMessage: STREAM_MAX_PIECE });
  if (!conn) return true;
  let turn = Promise.resolve();
  let pieces = [];
  let size = 0;
  conn.onBinary = (buf) => {
    pieces.push(buf);
    size += buf.length;
  };
  conn.onText = (text) => {
    if (text !== 'end') return;
    const parts = pieces;
    const bytes = size;
    pieces = [];
    size = 0;
    turn = turn.then(async () => {
      try {
        if (!streamSink) throw new Error('this runner is not streaming');
        if (bytes > STREAM_MAX_BYTES) throw new Error(`a frame of ${(bytes / 1048576).toFixed(0)} MB, more than ${STREAM_MAX_BYTES / 1048576} MB`);
        await streamSink(parts.length === 1 ? parts[0] : Buffer.concat(parts, bytes));
        conn.text('ok');
      } catch (e) {
        conn.text(`error: ${e?.message ?? e}`);
      }
    });
  };
  return true;
}
function serveStream(req, res) {
  const parts = [];
  req.on('data', (c) => parts.push(c));
  req.on('end', async () => {
    try {
      if (!streamSink) throw new Error('this runner is not streaming');
      await streamSink(Buffer.concat(parts));
      res.writeHead(204).end();
    } catch (e) {
      res.writeHead(500, { 'content-type': 'text/plain' }).end(String(e?.message ?? e));
    }
  });
  return true;
}

function serveRegistered(req, res) {
  const p = decodeURIComponent(new URL(req.url, 'http://x').pathname);
  if (p === STREAM_PATH && req.method === 'POST') return serveStream(req, res);
  if (!p.startsWith(SERVED_PREFIX)) return false;
  const file = servedFiles.get(p.slice(SERVED_PREFIX.length).split('/')[0]);
  if (!file) return res.writeHead(404).end(), true;
  // Ranges: the page's reader asks for the parts of the file HDF5 needs (Emscripten's lazy file).
  const size = statSync(file).size;
  const r = /^bytes=(\d+)-(\d*)$/.exec(req.headers.range ?? '');
  const [start, end] = r ? [Number(r[1]), r[2] ? Math.min(Number(r[2]), size - 1) : size - 1] : [0, size - 1];
  res.writeHead(r ? 206 : 200, {
    'content-type': 'application/octet-stream',
    'accept-ranges': 'bytes',
    'content-length': end - start + 1,
    ...(r ? { 'content-range': `bytes ${start}-${end}/${size}` } : {}),
  });
  if (req.method === 'HEAD') return res.end(), true;
  createReadStream(file, { start, end }).pipe(res);
  return true;
}

async function serveDist() {
  if (!existsSync(path.join(DIST, 'index.html'))) throw new Error(`no built page in ${DIST}: run \`npm run build\`, or pass --url`);
  const server = createHttpServer(async (req, res) => {
    if (serveRegistered(req, res)) return;
    const rel = decodeURIComponent(new URL(req.url, 'http://x').pathname).replace(/^\/+/, '') || 'index.html';
    const file = path.resolve(DIST, rel);
    if (!file.startsWith(DIST + path.sep)) return res.writeHead(403).end();
    try {
      const body = await readFile(file);
      res.writeHead(200, { 'content-type': MIME[path.extname(file)] ?? 'application/octet-stream' }).end(body);
    } catch {
      res.writeHead(404).end();
    }
  });
  server.on('upgrade', (req, socket) => serveStreamSocket(req, socket) || socket.destroy());
  await new Promise((ok, fail) => server.once('error', fail).listen(0, '127.0.0.1', ok));
  return { url: `http://127.0.0.1:${server.address().port}/`, close: () => new Promise((ok) => server.close(() => ok())) };
}

/** Run this process, and the browser it starts (which inherits it on Windows), at low priority. */
export function lowerPriority() {
  try {
    os.setPriority(os.constants.priority.PRIORITY_BELOW_NORMAL);
  } catch {
    // Not permitted here: carry on at normal priority.
  }
}

/** A setup as a query string: a link, a query string, or an object of query keys. */
export function setupQuery(setup) {
  if (!setup) return '';
  if (typeof setup === 'string') return setup.replace(/^[^?]*\?/, '').replace(/^\?/, '');
  return new URLSearchParams(Object.entries(setup).map(([k, v]) => [k, typeof v === 'boolean' ? (v ? '1' : '0') : String(v)])).toString();
}

/** The message of an error thrown inside the page, without Playwright's wrapping. */
function pageMessage(e) {
  const m = String(e?.message ?? e);
  const inner = m.match(/page\.evaluate: (?:Error: )?([\s\S]*?)(?:\n\s+at |\n\nCall log|$)/);
  return (inner ? inner[1] : m).trim();
}

/**
 * Open a simulator page.
 * - url: where the page is served (default: a free local port, serving this checkout with Vite,
 *   or the built page in dist/ when there is no source, as in the npm package)
 * - setup: the run to open on (query string, link or object); default the page's own
 * - headed: show the browser window (when headless Chrome finds no GPU adapter)
 * - width, height: the window, which sets a screenshot's default size
 * - interactive: open the page as a person sees it (it draws and plays by itself) rather
 *   than in headless mode, for screenshots of the whole interface
 * - gpuMemory: the GPU memory the simulation may take, in GB (the panel's "GPU memory" setting):
 *   it sets how many blocks the adaptive mesh can hold. Set before the page loads, so its first
 *   run is built with it (each session starts from a fresh browser profile, with the guessed
 *   default, 2.5 GB on a desktop).
 * - scale: device pixels per CSS pixel (default 1): 2 for a sharper screenshot of the page
 * - log: where progress messages go (default stderr)
 * - stopOnGpuError: a WebGPU error no scope caught, or a lost device, fails the call in flight
 *   and every call after it, instead of leaving a run to wait on work that will never finish
 *   (the command-line runner sets it; the MCP server only logs them)
 */
export async function openSession(opts = {}) {
  const log = opts.log ?? ((m) => process.stderr.write(m + '\n'));
  let server = null;
  let base = opts.url;
  if (!base && serveMode() === 'dist') {
    server = await serveDist();
    base = server.url;
  } else if (!base) {
    const { createServer } = await import('vite');
    server = await createServer({
      root: REPO,
      configFile: path.join(REPO, 'vite.config.ts'),
      // No reload when a source file changes: a run keeps the code it started with.
      server: { port: 0, strictPort: false, host: '127.0.0.1', hmr: false, watch: null },
      logLevel: 'error',
      clearScreen: false,
      // Ahead of Vite's own handlers, whose page fallback would answer the files' URLs.
      plugins: [
        {
          name: 'shaderous-served-files',
          configureServer: (s) => {
            s.middlewares.use((req, res, next) => serveRegistered(req, res) || next());
            s.httpServer?.on('upgrade', (req, socket) => void serveStreamSocket(req, socket));
          },
        },
      ],
    });
    await server.listen();
    base = server.resolvedUrls.local[0];
  }
  const { chromium } = await import('playwright-core');
  const args = ['--enable-unsafe-webgpu', '--enable-gpu', '--ignore-gpu-blocklist'];
  if (process.platform === 'win32') args.push('--use-angle=d3d11');
  // Linux (a GPU server or pod): WebGPU through Vulkan, with no window surface. Without
  // --disable-vulkan-surface the GPU process crashes headless, and Chrome falls back to
  // SwiftShader. The container needs the NVIDIA Vulkan driver (NVIDIA_DRIVER_CAPABILITIES=all).
  if (process.platform === 'linux') args.push('--use-angle=vulkan', '--enable-features=Vulkan', '--disable-vulkan-surface');
  // SHADEROUS_NO_GPU_COMPOSITING=1: Chrome's own drawing off the GPU, for data-center GPUs with
  // little graphics hardware. On an H200 its compositor's first Vulkan submit lost the device,
  // which took WebGPU down with it. Runs, diagnostics and slices work so; a WebGPU canvas then
  // cannot be read, so screenshots and movie frames are drawn off it and read back from the GPU
  // (shaderousReadBack, src/ui/api.ts).
  // SHADEROUS_CHROME_ARGS: more of Chrome's switches, space-separated, such as
  // "--enable-logging=stderr --v=1" for the GPU process's own log (shown with DEBUG=pw:browser).
  if (process.env.SHADEROUS_CHROME_ARGS) args.push(...process.env.SHADEROUS_CHROME_ARGS.split(/\s+/).filter(Boolean));
  if (process.env.SHADEROUS_NO_GPU_COMPOSITING) args.push('--disable-gpu-compositing', '--disable-gpu-rasterization', '--disable-accelerated-2d-canvas');
  // PW_CHANNEL=shell: Playwright's own Chromium headless shell (the Playwright Docker images
  // have it, not Chrome); on a Linux pod it is the one that finds the GPU.
  const channel = process.env.PW_CHANNEL ?? 'chrome';
  let browser;
  try {
    browser = await chromium.launch({ channel: channel === 'shell' ? undefined : channel, headless: !opts.headed, args });
  } catch (e) {
    await server?.close();
    throw new Error(`could not start Chrome (${pageMessage(e)}). Install Chrome, or set PW_CHANNEL=msedge for Edge.`);
  }
  const page = await browser.newPage({ viewport: { width: opts.width ?? 1280, height: opts.height ?? 800 }, deviceScaleFactor: opts.scale ?? 1 });
  const pageErrors = [];
  page.on('pageerror', (e) => pageErrors.push(e.message));
  // The page's errors and warnings, WebGPU's among them (a validation error, a lost device), go
  // to the log as they come: a run that stops making progress says why, if the page knows.
  // (A pass that fails fails every step: after the first few, only that there are more.)
  let pageLogged = 0;
  const PAGE_LOG_MAX = 20;
  page.on('console', (m) => {
    if (m.type() !== 'error' && m.type() !== 'warning') return;
    if (++pageLogged <= PAGE_LOG_MAX) log(`  [page ${m.type()} ${new Date().toISOString().slice(11, 19)}] ${m.text()}`);
    else if (pageLogged === PAGE_LOG_MAX + 1) log('  [page] more errors and warnings: not shown');
  });
  // The page's own GPU errors (src/gpu/device.ts: an uncaptured error or a lost device) come out
  // through its 'shaderous-gpu-error' event.
  let gpuError = null;
  let failure = null;
  // The calls waiting on the page, each with its reject: a GPU error fails them all. (Not a race
  // against one promise that never settles: each race left a handler on it that held the
  // call's result, so every result the page returned was kept, and a run that wrote .athdf
  // files of hundreds of MB filled Node's heap, 1.6 GB a file.)
  const waiting = new Set();
  await page.exposeFunction('__shaderousGpuError', (detail) => {
    if (gpuError) return;
    gpuError = String(detail).split('\n')[0].slice(0, 500);
    if (opts.stopOnGpuError) {
      log(`  stopping: ${gpuError}`);
      failure = new Error(`the page's GPU work failed, so the run cannot go on: ${gpuError}`);
      for (const reject of waiting) reject(failure);
      waiting.clear();
    }
  });
  await page.addInitScript(() => addEventListener('shaderous-gpu-error', (e) => globalThis.__shaderousGpuError?.(String(e.detail))));
  if (process.env.SHADEROUS_NO_GPU_COMPOSITING) await page.addInitScript(() => (globalThis.shaderousReadBack = true));
  if (opts.gpuMemory !== undefined) {
    const gb = Number(opts.gpuMemory);
    if (!(gb >= 0.25)) throw new Error(`GPU memory must be a number of GB, at least 0.25 (got "${opts.gpuMemory}")`);
    // The page's own budget key (src/gpu/memory.ts, USER_KEY), read when it starts.
    await page.addInitScript((bytes) => localStorage.setItem('shaderous.gpuBudget', String(bytes)), Math.round(gb * 1024 ** 3));
  }

  const u = new URL(base);
  const q = new URLSearchParams(setupQuery(opts.setup));
  if (!opts.interactive) q.set('headless', '1');
  u.search = q.toString();
  log(`shaderous: opening ${u.origin}${u.pathname}`);
  await page.goto(u.toString(), { timeout: 300_000 });
  // A Vite of its own, with no HTTP server, for loading the page's modules here when the page
  // is not served by one (--url, or the built page): see call.loadModule below.
  let moduleServer = null;
  const close = async () => {
    // Not browser.close() alone: on macOS Chrome's crash handler can hold it for good (close.mjs).
    await closeBrowser(browser);
    await server?.close().catch(() => {});
    await (await moduleServer)?.close().catch(() => {});
  };
  try {
    await page.waitForFunction(() => window.shaderous, undefined, { timeout: 60_000 });
    await page.evaluate(() => window.shaderous.ready);
  } catch (e) {
    await close();
    throw new Error(`the simulator did not start: ${pageMessage(e)}${pageErrors.length ? `\n${pageErrors.join('\n')}` : ''}`);
  }

  /** Call window.shaderous[name](...args) in the page; errors come back as plain Errors. */
  const call = async (name, ...callArgs) => {
    try {
      if (failure) throw failure;
      const r = page.evaluate(([n, a]) => window.shaderous[n](...a), [name, callArgs]);
      if (!opts.stopOnGpuError) return await r;
      r.catch(() => {}); // (left behind when a GPU error fails the call first)
      let reject;
      const stop = new Promise((_, rej) => waiting.add((reject = rej)));
      try {
        return await Promise.race([r, stop]);
      } finally {
        waiting.delete(reject);
      }
    } catch (e) {
      throw new Error(pageMessage(e));
    }
  };
  // Served from the source by Vite: the page's own modules can run here too. saveAthdf and
  // uploadAthdf then write and read .athdf files here, where their size is not bounded by the
  // page's memory (a Chromium page holds some 8 GB of arrays in all).
  if (server?.ssrLoadModule) call.loadModule = (id) => server.ssrLoadModule(id);
  // Not served by Vite (--url, or the built page on a pod): the modules are loaded by a Vite
  // started here without an HTTP server, if the source is here. Without this, a page-side
  // .athdf file of a large 3D run is built in the page's WebAssembly memory (at most 4 GB) and
  // never comes out: a 256^3 white dwarf collision with 3 levels hung writing its file at t = 6.
  else if (existsSync(path.join(REPO, 'src/io/athdf.ts')) && existsSync(path.join(REPO, 'vite.config.ts'))) {
    call.loadModule = async (id) => {
      moduleServer ??= import('vite').then(({ createServer }) => createServer({
        root: REPO,
        configFile: path.join(REPO, 'vite.config.ts'),
        // No HMR or its websocket: only modules are loaded, and the port may be another's.
        server: { middlewareMode: true, hmr: false, ws: false, watch: null },
        appType: 'custom',
        logLevel: 'error',
        clearScreen: false,
      }));
      return (await moduleServer).ssrLoadModule(id);
    };
  }
  // The held snapshot's arrays (snapshotOut), end to end, filled from files the browser saves
  // (snapshotDownload): a part of at most SNAPSHOT_PART bytes at a time, so the browser holds one
  // part's copy at most. Many times faster than base64 through page.evaluate. Resolves to the
  // bytes; rejects if a part does not come (a page of an older build).
  call.downloadSnapshot = async (arrays) => {
    const views = arrays.map((a) => new Uint8Array(a.buffer, a.byteOffset, a.byteLength));
    const total = views.reduce((s, v) => s + v.length, 0);
    for (let offset = 0; offset < total; ) {
      const length = Math.min(SNAPSHOT_PART, total - offset);
      // The download the call starts (a listener of our own, let go whether or not one comes).
      // Given up on after DOWNLOAD_WAIT_MS: a download that never begins must not hold the run.
      let take;
      let timer;
      const came = new Promise((ok, no) => {
        take = ok;
        timer = setTimeout(() => no(new Error(`no download of the part at byte ${offset} began in ${DOWNLOAD_WAIT_MS / 1000} s`)), DOWNLOAD_WAIT_MS);
      });
      page.on('download', take);
      let download;
      let part;
      try {
        part = await call('snapshotDownload', offset, length, `snapshot-${offset}.bin`);
        download = await came;
      } finally {
        clearTimeout(timer);
        page.off('download', take);
      }
      const file = await download.path();
      if (!file) throw new Error(`the snapshot's part at byte ${offset} was not saved: ${await download.failure()}`);
      const fd = openSync(file, 'r');
      try {
        if (fstatSync(fd).size !== part.end - offset) throw new Error(`the snapshot's part at byte ${offset} came with ${fstatSync(fd).size} bytes, not ${part.end - offset}`);
        // Read straight into the arrays it covers.
        let at = 0;
        for (const v of views) {
          const lo = Math.max(offset, at);
          const hi = Math.min(part.end, at + v.length);
          for (let o = lo; o < hi; ) {
            const n = readSync(fd, v, o - at, hi - o, o - offset);
            if (n <= 0) throw new Error(`the snapshot's part at byte ${offset}: short read`);
            o += n;
          }
          at += v.length;
        }
      } finally {
        closeSync(fd);
        await download.delete().catch(() => {});
      }
      offset = part.end;
    }
    return total;
  };
  // The page's live-stream frames come here (call('streamFrame')): `fn(buffer)` takes each.
  call.onStreamFrame = (fn) => {
    if (!server) throw new Error('streaming needs the page served by this runner (no --url)');
    streamSink = fn;
  };
  // The page can fetch a file of this computer's from the server that serves it (viewAthdf).
  if (server) {
    call.serveFile = (file) => {
      const token = randomBytes(12).toString('hex');
      servedFiles.set(token, file);
      return `${SERVED_PREFIX}${token}/${encodeURIComponent(path.basename(file))}`;
    };
  }
  return { page, call, close, url: u.toString() };
}

/**
 * The values of a slice fetched with encoding 'base64' (an EncodedArray, src/io/arrays.ts), as
 * a Float32Array of its own (copied out of the Buffer, so aligned).
 */
export function sliceArray(result) {
  const a = result.array;
  if (a?.dtype !== 'float32' || a.order !== 'C' || a.endian !== 'little') throw new Error('not a float32 array in C order, little-endian');
  const bytes = Buffer.from(a.base64, 'base64');
  const n = a.shape.reduce((x, y) => x * y, 1);
  if (bytes.length !== 4 * n) throw new Error(`array of shape [${a.shape}] came with ${bytes.length} bytes, not ${4 * n}`);
  const out = new Float32Array(n);
  new Uint8Array(out.buffer).set(bytes);
  return out;
}

/**
 * A slice brought out of the page as float32 bytes, many times faster than as a list of
 * numbers: its fields as slice() returns them but `values`, and the values as a Float32Array.
 * The values are those of slice()'s default JSON result, bit for bit.
 */
export async function fetchSlice(call, opts) {
  const r = await call('slice', { ...opts, encoding: 'base64' });
  const { array, ...head } = r;
  return { head, values: sliceArray(r) };
}

/**
 * The run's .athdf file written to `file`, read out of the page in pieces (athdf({ chunked })),
 * so that a file of gigabytes is never one string. `name` is the file's name in the page (the
 * problem and time); `pick(name)` may choose the path from it. Returns { file, name, time, bytes }.
 */
export async function saveAthdf(call, pick) {
  return (await startAthdf(call, pick)).written;
}

/** The write in flight (startAthdf): one at a time, so one checkpoint's arrays are held at most. */
let inFlight = null;

/** Resolves when no .athdf file is being written (startAthdf), whether the last write failed or not. */
export async function athdfWritten() {
  while (inFlight) await inFlight.catch(() => {});
}

/**
 * saveAthdf in two parts: the state is taken out of the page now, and the file written while
 * the caller carries on (stepping the run). Resolves, once the state is out, to { file, name,
 * time, written }, `written` a promise of what saveAthdf returns (it rejects if the write
 * fails). A write still in flight from before is waited for first, whether it failed or not:
 * its own `written` says how it went. With no source here to write from (call.loadModule) the
 * page writes the file, and it is written before this resolves.
 */
export async function startAthdf(call, pick) {
  if (!call.loadModule) {
    const r = await saveAthdfInPage(call, pick);
    return { file: r.file, name: r.name, time: r.time, written: Promise.resolve(r) };
  }
  await athdfWritten();
  const { file, name, snap } = await snapshotHere(call, pick);
  const time = snap.time;
  // gzip level 1, as the page writes its files.
  const written = writeAthdfInWorker(file, snap, 1).then((bytes) => ({ file, name, time, bytes }));
  const mine = (inFlight = written.finally(() => {
    if (inFlight === mine) inFlight = null;
  }));
  mine.catch(() => {});
  return { file, name, time, written };
}

/** saveAthdf with the page writing the file, brought here in pieces. */
async function saveAthdfInPage(call, pick) {
  const f = await call('athdf', { chunked: true });
  const file = typeof pick === 'function' ? pick(f.name) : pick;
  const CHUNK = 64 * 1024 * 1024;
  const fd = openSync(file, 'w');
  try {
    for (let offset = 0; offset < f.bytes; ) {
      const c = await call('athdfChunk', offset, CHUNK);
      const b = Buffer.from(c.base64, 'base64');
      writeSync(fd, b);
      offset = c.end;
    }
  } finally {
    closeSync(fd);
  }
  return { file, name: f.name, time: f.time, bytes: f.bytes };
}

/**
 * Start the page's run from the .athdf file at `file`, sent in pieces (athdfPut, then
 * loadAthdf()), so that a file of gigabytes is never one string. Returns what loadAthdf returns.
 * `opts.switchBurn`: the file is of a run that watched for burning; it carries on with all the
 * network's species (burn/watch.ts).
 */
export async function uploadAthdf(call, file, opts = {}) {
  if (call.loadModule) return uploadAthdfHere(call, file, opts);
  await putAthdf(call, file);
  return call('loadAthdf', undefined, opts);
}

/** The file at `file` put together in the page in pieces (athdfPut), for loadAthdf or viewAthdf. */
async function putAthdf(call, file) {
  const CHUNK = 48 * 1024 * 1024;
  const total = statSync(file).size;
  const fd = openSync(file, 'r');
  try {
    const buf = Buffer.alloc(Math.min(CHUNK, total));
    for (let offset = 0; offset < total; ) {
      const n = readSync(fd, buf, 0, Math.min(CHUNK, total - offset), offset);
      if (n <= 0) throw new Error(`${file}: short read at byte ${offset}`);
      await call('athdfPut', offset, buf.subarray(0, n).toString('base64'), total);
      offset += n;
    }
  } finally {
    closeSync(fd);
  }
}

/** The .athdf reader and writer (src/io/athdf.ts) and the build of HDF5 whose files are this computer's. */
async function athdfHere(call) {
  const [io, { default: h5 }] = await Promise.all([call.loadModule('/src/io/athdf.ts'), import('h5wasm/node')]);
  await h5.ready;
  return { ...io, h5 };
}

const SNAPSHOT_CHUNK = 64 * 1024 * 1024;
/** The most of a snapshot one download (snapshotDownload) carries: the browser holds a copy of it meanwhile. */
const SNAPSHOT_PART = 256 * 1024 * 1024;
/** How long a snapshot part's download may take to begin. */
const DOWNLOAD_WAIT_MS = 60_000;

/** Put a snapshot's array in its place: "levels", "locations", "faces", "eint" or "data.<variable>". */
function placeArray(snap, key, a) {
  if (key === 'levels' || key === 'locations' || key === 'faces' || key === 'eint' || key === 'quantum') snap[key] = a;
  else if (key.startsWith('globe.')) snap.globe[key.slice(6)] = a;
  else if (key.startsWith('data.')) snap.data[key.slice(5)] = a;
  else throw new Error(`a snapshot has no array "${key}"`);
}

/** A snapshot's arrays by key, as placeArray puts them. */
function arraysOf(snap) {
  const out = [['levels', snap.levels], ['locations', snap.locations]];
  for (const [k, a] of Object.entries(snap.data)) if (a) out.push([`data.${k}`, a]);
  if (snap.faces) out.push(['faces', snap.faces]);
  if (snap.quantum) out.push(['quantum', snap.quantum]);
  if (snap.globe) out.push(['globe.cells', snap.globe.cells]);
  return out;
}

/** The page's snapshot brought here in pieces (snapshotOut, snapshotChunk), and where it goes. */
async function snapshotHere(call, pick) {
  // The pressure of an equation of state solved for the temperature is worked out by the
  // writer's thread (fillPressure), not on the page's, which drives the run.
  const out = await call('snapshotOut', { deferPressure: true });
  const file = typeof pick === 'function' ? pick(out.name) : pick;
  const snap = { ...out.header, data: {} };
  const arrays = out.arrays.map(({ type, length }) => (type === 'int32' ? new Int32Array(length) : new Float32Array(length)));
  try {
    // As files the browser saves (snapshotDownload); where that fails (a page of an older
    // build), base64 through page.evaluate, 64 MB at a time.
    let sent = false;
    if (call.downloadSnapshot) {
      try {
        await call.downloadSnapshot(arrays);
        sent = true;
      } catch (e) {
        // Said once, and not tried again this run: on a GPU node of a cluster a failed download
        // left the browser's blob storage broken. (The chunks below fill the arrays from the start.)
        console.error(`  checkpoint: the browser's downloads failed (${e?.message ?? e}); base64 from now on`);
        call.downloadSnapshot = null;
      }
    }
    if (!sent) {
      for (const [i, { key }] of out.arrays.entries()) {
        const bytes = new Uint8Array(arrays[i].buffer);
        for (let offset = 0; offset < bytes.length; ) {
          const c = await call('snapshotChunk', key, offset, SNAPSHOT_CHUNK);
          bytes.set(Buffer.from(c.base64, 'base64'), offset);
          offset = c.end;
        }
      }
    }
    out.arrays.forEach(({ key }, i) => placeArray(snap, key, arrays[i]));
  } finally {
    await call('snapshotDone');
  }
  return { file, name: out.name, snap };
}

/** uploadAthdf with the file read here: the page is handed the snapshot's arrays in pieces. */
async function uploadAthdfHere(call, file, opts = {}) {
  const { readAthdfFile, h5 } = await athdfHere(call);
  await sendSnapshot(call, await readAthdfFile(path.resolve(file), h5));
  return call('loadSnapshot', opts);
}

/**
 * Open the .athdf file at `file` for viewing only (docs/architecture.md, "Viewing a checkpoint too large to run", the page's viewAthdf):
 * the page fetches it from the server that serves it (streamed from where it is), reads it in
 * parts, and shows it with its state or holding one field, its finest levels merged until it
 * fits its GPU memory budget; it does not step. `opts.oneField` picks the mode instead of the
 * page. Returns the page's state and `view`: the level kept, the file's finest, leaf blocks after
 * and before, and whether one field is held. A page this process does not serve is sent the
 * file in pieces.
 */
export async function viewAthdf(call, file, opts = {}) {
  if (call.serveFile) return call('viewAthdf', call.serveFile(path.resolve(file)), opts);
  await putAthdf(call, file);
  return call('viewAthdf', undefined, opts);
}

/** Hand the page a snapshot's arrays in pieces (snapshotIn, snapshotPut), for loadSnapshot. */
async function sendSnapshot(call, snap) {
  const arrays = arraysOf(snap);
  const { levels: _l, locations: _p, data: _d, faces: _f, quantum: _q, globe, ...rest } = snap;
  const header = { ...rest, ...(globe ? { globe: { info: globe.info } } : {}) };
  await call('snapshotIn', header, arrays.map(([key, a]) => ({ key, type: a instanceof Int32Array ? 'int32' : 'float32', length: a.length })));
  for (const [key, a] of arrays) {
    const bytes = Buffer.from(a.buffer, a.byteOffset, a.byteLength);
    for (let offset = 0; offset < bytes.length; offset += SNAPSHOT_CHUNK) {
      await call('snapshotPut', key, offset, bytes.subarray(offset, Math.min(bytes.length, offset + SNAPSHOT_CHUNK)).toString('base64'));
    }
  }
}

/** A PNG data URL as bytes. */
export const pngBytes = (dataUrl) => Buffer.from(dataUrl.slice(dataUrl.indexOf(',') + 1), 'base64');

const MSUN_KG = 1.98847e30;
const DAY_S = 86400;
const YEAR_S = 3.15576e7;
/**
 * The headline numbers of a debris() report: where the mass is, the surviving core, and the
 * peak of the return rate, in code units and, where the problem has units, in days and solar
 * masses per year.
 */
export function debrisSummary(r) {
  const k = r.dmdt.rate.reduce((b, x, i, a) => (x > a[b] ? i : b), 0);
  const peak = r.dmdt.rate.length ? { t: r.dmdt.t[k], rate: r.dmdt.rate[k] } : null;
  const first = r.dmdt.rate.findIndex((x) => x > 0);
  const out = {
    t: r.t, tPeri: r.tPeri, de: r.de, gm: r.gm, totals: r.totals, core: r.core,
    below: r.below, above: r.above,
    firstReturn: first >= 0 ? r.dmdt.t[first] : null,
    peak,
  };
  if (r.units && peak) {
    const days = (t) => ((t - r.tPeri) * r.units.time) / DAY_S;
    out.physical = {
      firstReturnDaysAfterPericenter: first >= 0 ? days(r.dmdt.t[first]) : null,
      peakDaysAfterPericenter: days(peak.t),
      peakMsunPerYear: (peak.rate * r.units.mass * YEAR_S) / (r.units.time * MSUN_KG),
    };
  }
  return out;
}

/**
 * Give the page the mesh files a setup document's `mesh` shapes name (plans/wind-tunnel.md 3.3),
 * read from `dir` (the setup document's folder): each by the name the setup gives it, and a
 * .gltf's separate buffers by their own. URLs are left to the page, which fetches them.
 */
export async function sendMeshFiles(call, spec, dir) {
  const { readFileSync } = await import('node:fs');
  const names = new Set();
  for (const p of spec?.parts ?? []) {
    const f = p?.shape?.type === 'mesh' ? p.shape.file : undefined;
    if (typeof f === 'string' && f && !/^(https?:|data:|blob:|builtin:)/.test(f)) names.add(f);
  }
  for (const name of names) {
    const file = path.resolve(dir, name);
    if (!existsSync(file)) throw new Error(`the setup's mesh file "${name}" is not in ${dir}`);
    const bytes = readFileSync(file);
    await call('meshFile', name, bytes.toString('base64'));
    if (name.toLowerCase().endsWith('.gltf')) {
      for (const b of JSON.parse(bytes.toString('utf8')).buffers ?? []) {
        if (!b.uri || b.uri.startsWith('data:')) continue;
        const f = path.resolve(path.dirname(file), b.uri);
        if (existsSync(f)) await call('meshFile', b.uri, readFileSync(f).toString('base64'));
      }
    }
  }
  return [...names];
}
