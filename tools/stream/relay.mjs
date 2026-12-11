#!/usr/bin/env node
// The live stream's relay (plans/live-stream.md, section 2.4): one process on a public server
// between running jobs (the runner's --stream, tools/headless/cli.mjs) and the pages that follow
// them. It keeps each run's header and the newest value of every block's variables, tells
// viewers when a frame arrives (server-sent events), serves each viewer a frame of the variables
// it asked for, with what it already holds sent as SAME, and sums up what the viewers want for
// the job: the variables, the finest level all of them can hold, the bits, the cadence.
//
//   node tools/stream/relay.mjs [--port 8722] [--host 127.0.0.1]
//
// SHADEROUS_RELAY_JOB_TOKEN: what a job must send (Authorization: Bearer ...); made up and
// printed when unset. SHADEROUS_RELAY_VIEW_TOKEN: what a viewer must send (?key= or Bearer);
// with none, anyone who can reach the relay can watch. SHADEROUS_RELAY_FRAME_MB: the most a
// frame may take unpacked (default 100): the job is asked for no finer a level than fits, and a
// frame past half as much again is refused. The relay holds up to some seven times a frame (the
// frame packed and unpacked, the store, a viewer's reply, and the frames before not yet collected:
// 590 MB for frames of 80 MB to one viewer); a frame of five variables to level 7 of a 4096^3 run
// took it past its 1 GB, and it was killed.
//
// Routes, all under /runs/<run>:
//   PUT  header          (job) the run's header, JSON: starts the run's frames afresh
//   POST frame           (job) a frame (stream/wire.js), deflated
//   POST end             (job) the run ended, its last frame sent: JSON { time, steps, stopped }
//   POST status          (job) what holds the run up, JSON { busy: "writing a checkpoint at t = 68", t },
//                        or { busy: null } once over (a header ends it too, and a frame of a
//                        time past t: one sent before, arriving late, does not)
//   GET  interest        (job) what the viewers want: { viewers, vars, level, bits, everyMs, regions, pred, ranges, wants };
//                        409 before a header (after the relay restarted: the job sends it again)
//                        (level: the finest all the viewers can hold, made coarser until the frame
//                        fits SHADEROUS_RELAY_FRAME_MB; capped: the level they asked, when it was)
//                        (ranges: per variable, the colour ranges viewers show it in, [lo, hi, log]
//                        each, or null where one shows a field computed from it, or a viewer
//                        sent none: src/stream/codec.ts ShowRanges)
//                        (wants: a hash of the rest, which each frame's reply carries too, so the
//                        job asks again as soon as it changes)
//   GET  header          (viewer) the header, and the blocks at each level of the last frame
//                        (caps), so a viewer asks its first frame at the level it can hold
//   GET  events          (viewer) server-sent events: "header", "frame" (seq, time, mesh, ...), "end"
//                        and "busy" ({ what, ms }: what holds the run up, for ms so far; what null: over)
//   POST viewers/<id>    (viewer) what it wants, JSON { vars, level, bits, everyMs, regions?, pred?, ranges? }; renewed while it watches
//                        (ranges: per variable, [lo, hi, log] or null)
//   GET  frame?vars=..&since=N&viewer=<id>  (viewer) the newest frame of its own mesh (its own
//                        regions), gzipped; SAME where nothing changed since frame N, the last served it
//   GET  socket          (viewer) a WebSocket, in place of events, viewers/<id> and frame: the
//                        viewer sends JSON { t: 'want', viewer, ...as viewers/<id> } and
//                        { t: 'next', vars, since, after }; the relay sends JSON { t: 'header' |
//                        'end' | 'busy', ... } and, for each 'next', the first frame newer than `after`
//                        as a binary message (gzipped, as frame), the moment there is one
//
// A reply is built once for each frame and what makes it (the variables, the viewer's mesh,
// what the viewer holds), and the same bytes go to every viewer that asks for the same.
import { createServer } from 'node:http';
import { randomBytes } from 'node:crypto';
import os from 'node:os';
import { parseArgs } from 'node:util';
import zlib, { inflateSync } from 'node:zlib';
import { blockKey, frameHead } from '../../src/stream/wire.js';
import { gzipParts, RecordStore } from './store.mjs';
import { cappedMesh, regionCaps } from '../../src/stream/regions.js';
import { acceptSocket } from './ws.mjs';

// zstd came in Node 22.15: off the module (a named import would not load on older Node).
const { zstdDecompressSync } = zlib;
/** How the job may compress its frames (the header's reply says): zstd where this Node has it. */
const ENCODINGS = zstdDecompressSync ? ['zstd', 'deflate'] : ['deflate'];

const { values: o } = parseArgs({ options: { port: { type: 'string' }, host: { type: 'string' }, quiet: { type: 'boolean' } } });
try {
  os.setPriority(os.constants.priority.PRIORITY_BELOW_NORMAL);
} catch {}
const log = (m) => o.quiet || process.stderr.write(`[relay ${new Date().toISOString().slice(11, 19)}] ${m}\n`);
const JOB_TOKEN = process.env.SHADEROUS_RELAY_JOB_TOKEN || randomBytes(16).toString('hex');
const VIEW_TOKEN = process.env.SHADEROUS_RELAY_VIEW_TOKEN || '';
if (!process.env.SHADEROUS_RELAY_JOB_TOKEN) log(`job token (set SHADEROUS_RELAY_JOB_TOKEN to choose one): ${JOB_TOKEN}`);
/** A viewer that has not said what it wants for this long has gone. */
const VIEWER_TTL_MS = 30_000;
/** The fastest a viewer may ask for frames (30 a second), whatever it asks. */
const MIN_EVERY_MS = 33;
/** Regions a viewer may ask for, and the job is asked for in all. */
const MAX_VIEWER_REGIONS = 4;
const MAX_REGIONS = 16;
/** Colour ranges kept per variable (of every viewer's). */
const MAX_RANGES = 16;
/** The most a frame may take unpacked (SHADEROUS_RELAY_FRAME_MB); one past half as much again is refused. */
const FRAME_BUDGET = Math.max(1, Number(process.env.SHADEROUS_RELAY_FRAME_MB) || 100) * 1e6;
const FRAME_REFUSED = 1.5 * FRAME_BUDGET;
const MAX_BODY = FRAME_REFUSED;
/** A level refused (a frame at it too large) is not asked for again for this long. */
const REFUSED_MS = 10 * 60_000;

/** Each run by name: its header, newest frame, the newest records by block and variable, its viewers and listeners. */
const runs = new Map();
function runOf(name) {
  let r = runs.get(name);
  if (!r) {
    r = {
      // busy: what holds the run up, as its job said (POST status), and since when (Date.now())
      header: null, headerSeq: 0, ended: null, busy: null, json: null, store: new RecordStore(), meshSince: 0, varSince: new Map(), mesh: '', viewers: new Map(), listeners: new Set(), lastFrameAt: 0, bytesIn: 0,
      // this frame's replies (by what makes them) and viewers' meshes (by their regions); WebSockets
      replies: new Map(), meshes: new Map(), sockets: new Set(),
      // replies built and served again, frames taken but not logged
      built: 0, shared: 0, unlogged: 0, lastLog: 0,
      // What sizes the frames the job is asked for (frameLevel): the blocks at each level of the
      // last frame and the bytes of a record, kept across headers (a job starting afresh); and a
      // level a frame at which was refused, until when.
      sizing: null, refused: null,
    };
    runs.set(name, r);
  }
  return r;
}

/** The busy event: what holds the run up and for how long so far (ms), or what null. */
const busyEvent = (r) => (r.busy ? { what: r.busy.what, ms: Date.now() - r.busy.since } : { what: null, ms: 0 });

/** What holds the run up at its time t, as its job says (null: nothing); viewers told when it changes. */
function setBusy(r, name, what, t = -Infinity) {
  if ((r.busy?.what ?? null) === what) return;
  if (what) log(`${name}: busy: ${what}`);
  else if (r.busy) log(`${name}: busy no more (${((Date.now() - r.busy.since) / 1000).toFixed(0)} s)`);
  r.busy = what ? { what, t, since: Date.now() } : null;
  send(r, 'busy', busyEvent(r));
}

const meshKey = (j) => `${j.levels.join(',')};${j.locations.join(',')}`;
const keyAt = (j, i) => blockKey(j.levels[i], j.locations[3 * i], j.locations[3 * i + 1], j.locations[3 * i + 2]);
const shortHash = (s) => {
  let h = 2166136261;
  for (let i = 0; i < s.length; i++) h = Math.imul(h ^ s.charCodeAt(i), 16777619);
  return (h >>> 0).toString(36);
};

/** Take a job's frame into the run: the newest record of every block and variable, and when it last changed. */
function takeFrame(r, bytes) {
  const json = r.store.take(bytes);
  const mk = meshKey(json);
  if (mk !== r.mesh) {
    r.mesh = mk;
    r.meshSince = json.seq;
  }
  for (const v of json.vars) if (!r.varSince.has(v)) r.varSince.set(v, json.seq);
  for (const v of [...r.varSince.keys()]) if (!json.vars.includes(v)) r.varSince.delete(v);
  r.json = json;
  // A record's bytes, from this frame's new ones (one of mostly SAME tells little); falling slowly.
  const n = r.store.lastNew;
  const per = n.records >= 64 ? n.bytes / n.records : 0;
  r.sizing = { caps: json.caps ?? r.sizing?.caps ?? null, perRecord: Math.max(per, 0.9 * (r.sizing?.perRecord ?? 0)) };
  r.lastFrameAt = Date.now();
  r.replies.clear();
  r.meshes.clear();
}

/**
 * The mesh a viewer is sent: the job's leaves merged to the frame's level, and finer only in
 * the viewer's own regions (stream/regions.js), its blocks picked from the job's leaves and the
 * blocks over them it sent (`inner`). Every viewer the job's leaves when none.
 */
function meshFor(r, viewer) {
  const j = r.json;
  const L = j.levels.length - (j.inner ?? 0);
  const leaves = { levels: j.levels.slice(0, L), locations: j.locations.slice(0, 3 * L) };
  const own = (viewer?.regions ?? []).filter((g) => g.level > j.level);
  if (!j.inner || !r.header) return { ...leaves, nodes: j.nodes, regions: j.regions };
  const caps = regionCaps({ ...leaves, rootSize: r.header.rootSize, blockSize: r.header.blockSize }, j.level, own);
  const m = cappedMesh(leaves, caps);
  // (Every block must be one the job sent; one that is not, the job's leaves whole.)
  for (let i = 0; i < m.levels.length; i++) if (!r.store.has(keyAt(m, i), 'rho')) return { ...leaves, nodes: j.nodes, regions: j.regions };
  return { ...m, regions: own };
}

/** A viewer's mesh for this frame (meshFor), the same for every viewer with the same regions: with its hash and block keys. */
function viewMesh(r, viewer) {
  const k = JSON.stringify((viewer?.regions ?? []).filter((g) => g.level > r.json.level));
  let vm = r.meshes.get(k);
  if (!vm) {
    const m = meshFor(r, viewer);
    const keys = new Set();
    for (let i = 0; i < m.levels.length; i++) keys.add(keyAt(m, i));
    vm = { m, hash: shortHash(meshKey(m)), keys };
    r.meshes.set(k, vm);
  }
  return vm;
}

/**
 * The newest frame for a viewer, gzipped: the variables it asks for, of its own mesh
 * (meshFor), SAME where nothing changed since its frame `since`, when that is the frame the
 * relay last served it (so the blocks it holds are known: those of the mesh served then). Built
 * once for each frame and what makes it, then the same bytes for every viewer that asks so.
 */
function frameBody(r, vars, since, viewerId) {
  const j = r.json;
  const viewer = viewerId ? r.viewers.get(viewerId) : null;
  const want = vars.length ? j.vars.filter((v) => vars.includes(v) || v === 'rho') : j.vars;
  const vm = viewMesh(r, viewer);
  const served = viewer?.served && viewer.served.seq === since ? viewer.served : null;
  const key = `${want.join()}|${served ? `${since}:${served.hash}` : 0}|${vm.hash}`;
  let body = r.replies.get(key);
  if (body) r.shared++;
  else {
    body = gzipParts(buildFrame(r, want, since, served?.keys ?? null, vm.m));
    r.replies.set(key, body);
    r.built++;
  }
  if (viewer) viewer.served = { seq: j.seq, keys: vm.keys, hash: vm.hash };
  return body;
}

/** The frame of `want` over mesh `m`, in its parts (head, then records): SAME for a block `held` has, of a variable unchanged since `since`. */
function buildFrame(r, want, since, held, m) {
  const j = r.json;
  const sameOk = (v) => !!held && since > 0 && since >= (r.varSince.get(v) ?? Infinity) && since <= j.seq;
  const SAME_HEAD = new Uint8Array(12);
  const records = [];
  for (let i = 0; i < m.levels.length; i++) {
    const k = keyAt(m, i);
    for (const v of want) {
      const e = r.store.get(k, v);
      records.push(sameOk(v) && held.has(k) && e.changed <= since ? SAME_HEAD : e.bytes);
    }
  }
  const log = want.map((v) => j.log[j.vars.indexOf(v)]);
  const { inner: _i, ...rest } = j;
  records.unshift(frameHead({ ...rest, levels: m.levels, locations: m.locations, nodes: m.nodes, regions: m.regions, vars: want, log, since: want.every(sameOk) ? since : 0 }));
  return records;
}

/** A viewer's regions (stream/regions.ts), checked: boxes in fractions of the domain, each with a level; a few at most. */
function takeRegions(list) {
  if (!Array.isArray(list)) return [];
  const unit = (a) => Array.isArray(a) && a.length === 3 && a.every((t) => Number.isFinite(t) && t >= 0 && t <= 1);
  return list
    .filter((g) => g && unit(g.lo) && unit(g.hi) && g.lo.every((t, i) => t <= g.hi[i]) && Number.isInteger(g.level) && g.level >= 0 && g.level <= 20)
    .slice(0, MAX_VIEWER_REGIONS)
    .map((g) => ({ lo: g.lo, hi: g.hi, level: g.level }));
}

/** What the viewers want, summed up for the job. */
/** What the viewers want, and a hash of it (`wants`). */
function interest(r) {
  const i = interestOf(r);
  return { ...i, wants: shortHash(JSON.stringify(i)) };
}

function interestOf(r) {
  const now = Date.now();
  // (One on a WebSocket stays while the socket is open.)
  for (const [id, v] of r.viewers) if (!v.socket?.open && now - v.seen > VIEWER_TTL_MS) r.viewers.delete(id);
  const vs = [...r.viewers.values()];
  if (!vs.length) return { viewers: 0, vars: [], level: 0, bits: 0, everyMs: 0, regions: [], pred: false, ranges: {} };
  const asked = Math.min(...vs.map((v) => v.level));
  const vars = [...new Set(vs.flatMap((v) => v.vars))];
  const level = frameLevel(r, asked, vars, Math.max(...vs.map((v) => v.bits)));
  // (The level the job was last told: a frame refused was at it.)
  r.asked = level;
  // Every viewer's regions finer than the level all are sent at, the same box once (finest
  // level), the finest first when there are too many.
  const boxes = new Map();
  for (const g of vs.flatMap((v) => v.regions ?? [])) {
    if (g.level <= level) continue;
    const k = `${g.lo}|${g.hi}`;
    if (!boxes.has(k) || boxes.get(k).level < g.level) boxes.set(k, g);
  }
  const regions = [...boxes.values()].sort((a, b) => b.level - a.level).slice(0, MAX_REGIONS);
  return {
    viewers: vs.length,
    vars,
    level,
    ...(level < asked ? { capped: asked } : {}),
    bits: Math.max(...vs.map((v) => v.bits)),
    everyMs: Math.max(MIN_EVERY_MS, Math.min(...vs.map((v) => v.everyMs))),
    regions,
    // Integers predicted (PRED records) only when every viewer can undo them.
    pred: vs.every((v) => v.pred),
    ranges: rangesOf(vs),
  };
}

/**
 * The finest level up to `asked` whose frame of `vars` (and the density, always sent) fits
 * FRAME_BUDGET, by the last frame's blocks at each level and bytes of a record (or, before one
 * says, a block's cells at `bits` each); and coarser than a level a frame at which was refused
 * lately. The coarsest before any frame has said how many blocks each level has.
 */
function frameLevel(r, asked, vars, bits) {
  const s = r.sizing;
  if (!s?.caps || !r.header) return 0;
  let level = Math.min(asked, s.caps.length - 1);
  if (r.refused && Date.now() < r.refused.until) level = Math.min(level, r.refused.level - 1);
  const cells = (r.header.blockSize ?? [16, 16, 16]).reduce((a, b) => a * b, 1);
  const per = s.perRecord > 0 ? s.perRecord : (cells * bits) / 8;
  const nv = new Set([...vars, 'rho']).size;
  while (level > 0 && s.caps[level].nodes * nv * per > FRAME_BUDGET) level--;
  return Math.max(0, level);
}

/**
 * The colour ranges the viewers show each variable in: every viewer's, or null where one shows a
 * field computed from it, or sent none (a page from before ranges: its variables as precisely as
 * ever).
 */
function rangesOf(vs) {
  const out = {};
  for (const v of vs) {
    const own = v.ranges ?? Object.fromEntries(v.vars.map((k) => [k, null]));
    for (const [k, r] of Object.entries(own)) {
      if (r === null) out[k] = null;
      else if (out[k] !== null && (out[k] ??= []).length < MAX_RANGES) out[k].push(r);
    }
  }
  return out;
}

/** A viewer's ranges ({ var: [lo, hi, log] | null }), checked; null when it sent none. */
function takeRanges(ranges) {
  if (!ranges || typeof ranges !== 'object' || Array.isArray(ranges)) return null;
  const out = {};
  for (const [k, r] of Object.entries(ranges).slice(0, 16)) {
    if (!/^[\w.-]{1,32}$/.test(k)) continue;
    const ok = Array.isArray(r) && r.length === 3 && r.every(Number.isFinite) && r[1] > r[0];
    out[k] = ok ? [r[0], r[1], r[2] ? 1 : 0] : null;
  }
  return out;
}

function send(r, event, data) {
  const msg = `event: ${event}\ndata: ${JSON.stringify(data)}\n\n`;
  for (const res of r.listeners) res.write(msg);
  // Sockets ask for frames themselves ('next'): told of headers and the end.
  if (event !== 'frame') for (const s of r.sockets) s.conn.text(JSON.stringify({ t: event, ...data }));
}

/** A viewer's wants (POST viewers/<id>, or 'want' on its socket), checked and kept; logged when they change. */
function takeWants(r, name, viewerId, w, socket = null) {
  const vars = Array.isArray(w.vars) ? w.vars.filter((v) => typeof v === 'string' && /^[\w.-]{1,32}$/.test(v)).slice(0, 16) : [];
  const level = Number.isInteger(w.level) ? Math.max(0, Math.min(20, w.level)) : 0;
  const bits = Number.isInteger(w.bits) ? Math.max(1, Math.min(32, w.bits)) : 12;
  const everyMs = Number.isFinite(w.everyMs) ? Math.max(MIN_EVERY_MS, w.everyMs) : 1000;
  const regions = takeRegions(w.regions);
  const was = r.viewers.get(viewerId);
  r.viewers.set(viewerId, { vars, level, bits, everyMs, regions, pred: w.pred === true, ranges: takeRanges(w.ranges), seen: Date.now(), served: was?.served ?? null, socket: socket ?? was?.socket ?? null });
  if (!was || was.vars.join() !== vars.join() || was.everyMs !== everyMs) log(`${name}: viewer ${viewerId}${socket ? ' (socket)' : ''} (${vars.join(', ')}; level ${level}, ${bits} bits, every ${everyMs / 1000} s)`);
  if (JSON.stringify(was?.regions ?? []) !== JSON.stringify(regions))
    log(`${name}: viewer ${viewerId} regions ${regions.map((g) => `[${g.lo.join(',')}]-[${g.hi.join(',')}] to ${g.level}`).join('; ') || 'none'}`);
}

/** Answer each socket's 'next' that the newest frame answers. */
function serveSockets(r) {
  if (!r.json) return;
  for (const s of r.sockets) {
    const p = s.pending;
    if (!p || r.json.seq <= p.after || !s.conn.open) continue;
    s.pending = null;
    s.conn.binary(frameBody(r, p.vars, p.since, s.viewer));
  }
}

const frameEvent = (r) => ({ seq: r.json.seq, time: r.json.time, steps: r.json.steps, level: r.json.level, fileLevel: r.json.fileLevel, vars: r.json.vars, blocks: r.json.levels.length, mesh: shortHash(r.mesh), meshSince: r.meshSince, headerSeq: r.headerSeq });

function readBody(req) {
  return new Promise((ok, fail) => {
    const parts = [];
    let size = 0;
    req.on('data', (c) => {
      size += c.length;
      if (size > MAX_BODY) {
        fail(Object.assign(new Error('too large'), { status: 413 }));
        req.destroy();
      } else parts.push(c);
    });
    req.on('end', () => ok(Buffer.concat(parts)));
    req.on('error', fail);
  });
}

const CORS = { 'access-control-allow-origin': '*', 'access-control-allow-headers': 'authorization, content-type, content-encoding', 'access-control-allow-methods': 'GET, POST, PUT, OPTIONS' };

function bearer(req, url) {
  const h = req.headers.authorization ?? '';
  return h.startsWith('Bearer ') ? h.slice(7) : url.searchParams.get('key') ?? '';
}

const server = createServer(async (req, res) => {
  const url = new URL(req.url, 'http://relay');
  const reply = (status, body, headers = {}) => {
    const json = typeof body === 'string' || Buffer.isBuffer(body) || body instanceof Uint8Array ? body : JSON.stringify(body);
    res.writeHead(status, { ...CORS, ...(typeof body === 'object' && !(body instanceof Uint8Array) ? { 'content-type': 'application/json' } : {}), ...headers }).end(json);
  };
  if (req.method === 'OPTIONS') return reply(204, '');
  const m = /^\/runs\/([\w.-]{1,64})\/(header|frame|interest|end|status|events|viewers\/([\w-]{1,64}))$/.exec(url.pathname);
  if (!m) return reply(404, { error: 'no such route' });
  const [, name, what, viewerId] = m;
  const job = (req.method === 'PUT' && what === 'header') || (req.method === 'POST' && (what === 'frame' || what === 'end' || what === 'status')) || what === 'interest';
  const token = bearer(req, url);
  if (job ? token !== JOB_TOKEN : VIEW_TOKEN && token !== VIEW_TOKEN) return reply(401, { error: 'wrong or missing token' });
  const r = runOf(name);
  try {
    if (job && what === 'header') {
      r.header = JSON.parse((await readBody(req)).toString('utf8'));
      r.headerSeq++;
      r.ended = null;
      setBusy(r, name, null);
      r.json = null;
      r.store.clear();
      r.mesh = '';
      r.varSince.clear();
      r.replies.clear();
      r.meshes.clear();
      log(`${name}: header ${r.headerSeq} (${r.header.ndim}D, root ${r.header.rootSize?.join(' x ')})`);
      send(r, 'header', { headerSeq: r.headerSeq });
      return reply(200, { headerSeq: r.headerSeq, encodings: ENCODINGS });
    }
    if (job && what === 'frame') {
      if (!r.header) return reply(409, { error: 'no header: PUT the header first' });
      // A frame past FRAME_REFUSED, packed or unpacked, is refused before it is all in memory:
      // the job starts afresh (a header, then what the viewers want, a level coarser now).
      const refuse = () => {
        const at = Math.max(1, r.asked ?? 1);
        r.refused = { level: at, until: Date.now() + REFUSED_MS };
        log(`${name}: frame refused: past ${FRAME_REFUSED / 1e6} MB unpacked at level ${at}; the job is asked for level ${at - 1} at most for ${REFUSED_MS / 60_000} min`);
        return reply(413, { error: `a frame past ${FRAME_REFUSED / 1e6} MB unpacked: the relay asks for a coarser level` });
      };
      const body = await readBody(req).catch((e) => {
        if (e.status === 413) return null;
        throw e;
      });
      if (!body) return refuse();
      const coding = req.headers['content-encoding'] ?? 'identity';
      if (!ENCODINGS.includes(coding) && coding !== 'identity') return reply(415, { error: `frames come ${ENCODINGS.join(' or ')}, not ${coding}` });
      let bytes;
      try {
        bytes = coding === 'zstd' ? zstdDecompressSync(body, { maxOutputLength: FRAME_REFUSED }) : coding === 'deflate' ? inflateSync(body, { maxOutputLength: FRAME_REFUSED }) : body;
      } catch (e) {
        if (e instanceof RangeError || e.code === 'ERR_BUFFER_TOO_LARGE') return refuse();
        throw e;
      }
      takeFrame(r, new Uint8Array(bytes.buffer, bytes.byteOffset, bytes.byteLength));
      r.bytesIn += body.length;
      // A line a second at most (frames may come 30 a second), with the replies since.
      if (Date.now() - r.lastLog >= 1000) {
        const more = r.unlogged ? `; ${r.unlogged} more since the last line` : '';
        log(`${name}: frame ${r.json.seq}, t = ${r.json.time.toPrecision(5)}, ${r.json.levels.length} blocks to level ${r.json.level}, ${(body.length / 1e3).toFixed(0)} kB in${more}; replies built ${r.built}, shared ${r.shared}`);
        r.lastLog = Date.now();
        r.unlogged = 0;
      } else r.unlogged++;
      send(r, 'frame', frameEvent(r));
      serveSockets(r);
      // (A frame from after: the run is going again, whether or not its job said so.)
      if (r.busy && r.json.time > r.busy.t) setBusy(r, name, null);
      return reply(200, { seq: r.json.seq, wants: interest(r).wants });
    }
    // The run ended, its last frame sent: viewers are told where and why it stopped.
    if (job && what === 'end') {
      const e = JSON.parse((await readBody(req)).toString('utf8'));
      r.ended = { time: Number(e.time) || 0, steps: Number(e.steps) || 0, stopped: String(e.stopped ?? '').slice(0, 64) };
      log(`${name}: ended at t = ${r.ended.time.toPrecision(5)}, step ${r.ended.steps} (${r.ended.stopped})`);
      setBusy(r, name, null);
      send(r, 'end', r.ended);
      return reply(200, r.ended);
    }
    // What holds the run up (outputs being written, say), or null once over: viewers say so.
    if (job && what === 'status') {
      const s = JSON.parse((await readBody(req)).toString('utf8'));
      setBusy(r, name, typeof s.busy === 'string' && s.busy ? s.busy.slice(0, 120) : null, Number.isFinite(s.t) ? s.t : -Infinity);
      return reply(200, busyEvent(r));
    }
    // With no header (the relay restarted), 409: the job sends its header again. A viewer can
    // not follow a run without one, so it would never show interest that brings a frame's 409.
    if (what === 'interest') return r.header ? reply(200, interest(r)) : reply(409, { error: 'no header: PUT the header first' });
    if (what === 'header') return r.header ? reply(200, { ...r.header, headerSeq: r.headerSeq, ...(r.json?.caps ? { caps: r.json.caps } : {}) }) : reply(404, { error: 'the run has not started' });
    if (what === 'events') {
      res.writeHead(200, { ...CORS, 'content-type': 'text/event-stream', 'cache-control': 'no-cache', connection: 'keep-alive' });
      res.write(': shaderous relay\n\n');
      r.listeners.add(res);
      if (r.header) res.write(`event: header\ndata: ${JSON.stringify({ headerSeq: r.headerSeq })}\n\n`);
      if (r.json) res.write(`event: frame\ndata: ${JSON.stringify(frameEvent(r))}\n\n`);
      if (r.ended) res.write(`event: end\ndata: ${JSON.stringify(r.ended)}\n\n`);
      if (r.busy) res.write(`event: busy\ndata: ${JSON.stringify(busyEvent(r))}\n\n`);
      const ping = setInterval(() => res.write(': ping\n\n'), 20_000);
      req.on('close', () => {
        clearInterval(ping);
        r.listeners.delete(res);
      });
      return;
    }
    if (viewerId && req.method === 'POST') {
      takeWants(r, name, viewerId, JSON.parse((await readBody(req)).toString('utf8')));
      return reply(200, interest(r));
    }
    if (what === 'frame' && req.method === 'GET') {
      if (!r.json) return reply(404, { error: 'no frame yet' });
      const vars = (url.searchParams.get('vars') ?? '').split(',').filter(Boolean);
      const since = Number(url.searchParams.get('since') ?? 0) || 0;
      const viewer = url.searchParams.get('viewer') ?? '';
      const body = frameBody(r, vars, since, /^[\w-]{1,64}$/.test(viewer) ? viewer : '');
      return reply(200, body, { 'content-type': 'application/octet-stream', 'content-encoding': 'gzip', 'x-frame-seq': String(r.json.seq), 'access-control-expose-headers': 'x-frame-seq' });
    }
    return reply(405, { error: 'not allowed' });
  } catch (e) {
    log(`${name}: ${req.method} ${what}: ${e.message}`);
    return reply(e.status ?? 400, { error: e.message });
  }
});

// A viewer's WebSocket (GET socket): its wants and its requests for frames, answered as frames come.
server.on('upgrade', (req, socket) => {
  const url = new URL(req.url, 'http://relay');
  const m = /^\/runs\/([\w.-]{1,64})\/socket$/.exec(url.pathname);
  if (!m) return socket.end('HTTP/1.1 404 Not Found\r\n\r\n');
  if (VIEW_TOKEN && bearer(req, url) !== VIEW_TOKEN) return socket.end('HTTP/1.1 401 Unauthorized\r\n\r\n');
  const conn = acceptSocket(req, socket);
  if (!conn) return;
  const name = m[1];
  const r = runOf(name);
  const s = { conn, viewer: '', pending: null };
  r.sockets.add(s);
  if (r.header) conn.text(JSON.stringify({ t: 'header', headerSeq: r.headerSeq }));
  if (r.ended) conn.text(JSON.stringify({ t: 'end', ...r.ended }));
  if (r.busy) conn.text(JSON.stringify({ t: 'busy', ...busyEvent(r) }));
  conn.onText = (text) => {
    try {
      const msg = JSON.parse(text);
      if (msg.t === 'want' && /^[\w-]{1,64}$/.test(msg.viewer ?? '')) {
        s.viewer = msg.viewer;
        takeWants(r, name, s.viewer, msg, conn);
      } else if (msg.t === 'next') {
        const vars = Array.isArray(msg.vars) ? msg.vars.filter((v) => typeof v === 'string' && /^[\w.-]{1,32}$/.test(v)).slice(0, 16) : [];
        s.pending = { vars, since: Number(msg.since) || 0, after: Number(msg.after) || 0 };
        serveSockets(r);
      }
    } catch (e) {
      log(`${name}: socket: ${e.message}`);
    }
  };
  conn.onClose = () => {
    r.sockets.delete(s);
    const v = r.viewers.get(s.viewer);
    if (v?.socket === conn) {
      r.viewers.delete(s.viewer);
      log(`${name}: viewer ${s.viewer} left (socket closed)`);
    }
  };
});

// Jobs post a frame every few seconds on one kept-alive connection: Node's default of 5 s closed
// it just as the next frame came, which failed that frame ("fetch failed").
server.keepAliveTimeout = 120_000;
server.headersTimeout = 125_000;
const port = Number(o.port ?? 8722);
// (Port 0: one the system picks, said here.)
server.listen(port, o.host ?? '127.0.0.1', () => log(`listening on http://${o.host ?? '127.0.0.1'}:${server.address().port}`));
