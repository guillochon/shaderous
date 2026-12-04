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
// with none, anyone who can reach the relay can watch.
//
// Routes, all under /runs/<run>:
//   PUT  header          (job) the run's header, JSON: starts the run's frames afresh
//   POST frame           (job) a frame (stream/wire.js), deflated
//   POST end             (job) the run ended, its last frame sent: JSON { time, steps, stopped }
//   GET  interest        (job) what the viewers want: { viewers, vars, level, bits, everyMs, regions }
//   GET  header          (viewer) the header
//   GET  events          (viewer) server-sent events: "header", "frame" (seq, time, mesh, ...) and "end"
//   POST viewers/<id>    (viewer) what it wants, JSON { vars, level, bits, everyMs, regions? }; renewed while it watches
//   GET  frame?vars=..&since=N&viewer=<id>  (viewer) the newest frame of its own mesh (its own
//                        regions), gzipped; SAME where nothing changed since frame N, the last served it
import { createServer } from 'node:http';
import { randomBytes } from 'node:crypto';
import os from 'node:os';
import { parseArgs } from 'node:util';
import { gzipSync, inflateSync } from 'node:zlib';
import { blockKey, joinFrame, SAME, splitFrame } from '../../src/stream/wire.js';
import { cappedMesh, regionCaps } from '../../src/stream/regions.js';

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
/** The shortest cadence a job is asked for, whatever a viewer asks. */
/** The fastest a viewer may ask for frames: 30 a second. */
const MIN_EVERY_MS = 33;
/** Regions a viewer may ask for, and the job is asked for in all. */
const MAX_VIEWER_REGIONS = 4;
const MAX_REGIONS = 16;
const MAX_BODY = 2 ** 30;

/** Each run by name: its header, newest frame, the newest records by block and variable, its viewers and listeners. */
const runs = new Map();
function runOf(name) {
  let r = runs.get(name);
  if (!r) {
    r = { header: null, headerSeq: 0, ended: null, json: null, store: new Map(), meshSince: 0, varSince: new Map(), mesh: '', viewers: new Map(), listeners: new Set(), lastFrameAt: 0, bytesIn: 0 };
    runs.set(name, r);
  }
  return r;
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
  const { json, records } = splitFrame(bytes);
  const mk = meshKey(json);
  if (mk !== r.mesh) {
    r.mesh = mk;
    r.meshSince = json.seq;
  }
  for (const v of json.vars) if (!r.varSince.has(v)) r.varSince.set(v, json.seq);
  for (const v of [...r.varSince.keys()]) if (!json.vars.includes(v)) r.varSince.delete(v);
  const live = new Set();
  const V = json.vars.length;
  for (let i = 0; i < json.levels.length; i++) {
    const k = keyAt(json, i);
    for (let j = 0; j < V; j++) {
      const sk = `${k}|${json.vars[j]}`;
      live.add(sk);
      const rec = records[i * V + j];
      if (rec.kind === SAME) {
        if (!r.store.has(sk)) throw new Error(`frame ${json.seq}: block ${sk} is SAME, but the relay holds none (the job must start afresh)`);
        continue;
      }
      r.store.set(sk, { bytes: rec.bytes.slice(), changed: json.seq });
    }
  }
  for (const sk of [...r.store.keys()]) if (!live.has(sk)) r.store.delete(sk);
  r.json = json;
  r.lastFrameAt = Date.now();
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
  for (let i = 0; i < m.levels.length; i++) if (!r.store.has(`${keyAt(m, i)}|rho`)) return { ...leaves, nodes: j.nodes, regions: j.regions };
  return { ...m, regions: own };
}

/**
 * The newest frame for a viewer: the variables it asks for, of its own mesh (meshFor), SAME
 * where nothing changed since its frame `since`, when that is the frame the relay last served
 * it (so the blocks it holds are known).
 */
function frameFor(r, vars, since, viewerId) {
  const j = r.json;
  const viewer = viewerId ? r.viewers.get(viewerId) : null;
  const want = vars.length ? j.vars.filter((v) => vars.includes(v) || v === 'rho') : j.vars;
  const m = meshFor(r, viewer);
  const held = viewer?.served && viewer.served.seq === since ? viewer.served.keys : null;
  const sameOk = (v) => !!held && since > 0 && since >= (r.varSince.get(v) ?? Infinity) && since <= j.seq;
  const SAME_HEAD = new Uint8Array(12);
  const records = [];
  const keys = new Set();
  for (let i = 0; i < m.levels.length; i++) {
    const k = keyAt(m, i);
    keys.add(k);
    for (const v of want) {
      const e = r.store.get(`${k}|${v}`);
      records.push(sameOk(v) && held.has(k) && e.changed <= since ? SAME_HEAD : e.bytes);
    }
  }
  if (viewer) viewer.served = { seq: j.seq, keys };
  const log = want.map((v) => j.log[j.vars.indexOf(v)]);
  const { inner: _i, ...rest } = j;
  return joinFrame({ ...rest, levels: m.levels, locations: m.locations, nodes: m.nodes, regions: m.regions, vars: want, log, since: want.every(sameOk) ? since : 0 }, records);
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
function interest(r) {
  const now = Date.now();
  for (const [id, v] of r.viewers) if (now - v.seen > VIEWER_TTL_MS) r.viewers.delete(id);
  const vs = [...r.viewers.values()];
  if (!vs.length) return { viewers: 0, vars: [], level: 0, bits: 0, everyMs: 0, regions: [] };
  const level = Math.min(...vs.map((v) => v.level));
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
    vars: [...new Set(vs.flatMap((v) => v.vars))],
    level,
    bits: Math.max(...vs.map((v) => v.bits)),
    everyMs: Math.max(MIN_EVERY_MS, Math.min(...vs.map((v) => v.everyMs))),
    regions,
  };
}

function send(r, event, data) {
  const msg = `event: ${event}\ndata: ${JSON.stringify(data)}\n\n`;
  for (const res of r.listeners) res.write(msg);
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
  const m = /^\/runs\/([\w.-]{1,64})\/(header|frame|interest|end|events|viewers\/([\w-]{1,64}))$/.exec(url.pathname);
  if (!m) return reply(404, { error: 'no such route' });
  const [, name, what, viewerId] = m;
  const job = (req.method === 'PUT' && what === 'header') || (req.method === 'POST' && (what === 'frame' || what === 'end')) || what === 'interest';
  const token = bearer(req, url);
  if (job ? token !== JOB_TOKEN : VIEW_TOKEN && token !== VIEW_TOKEN) return reply(401, { error: 'wrong or missing token' });
  const r = runOf(name);
  try {
    if (job && what === 'header') {
      r.header = JSON.parse((await readBody(req)).toString('utf8'));
      r.headerSeq++;
      r.ended = null;
      r.json = null;
      r.store.clear();
      r.mesh = '';
      r.varSince.clear();
      log(`${name}: header ${r.headerSeq} (${r.header.ndim}D, root ${r.header.rootSize?.join(' x ')})`);
      send(r, 'header', { headerSeq: r.headerSeq });
      return reply(200, { headerSeq: r.headerSeq });
    }
    if (job && what === 'frame') {
      if (!r.header) return reply(409, { error: 'no header: PUT the header first' });
      const body = await readBody(req);
      const bytes = req.headers['content-encoding'] === 'deflate' ? inflateSync(body) : body;
      takeFrame(r, new Uint8Array(bytes.buffer, bytes.byteOffset, bytes.byteLength));
      r.bytesIn += body.length;
      log(`${name}: frame ${r.json.seq}, t = ${r.json.time.toPrecision(5)}, ${r.json.levels.length} blocks to level ${r.json.level}, ${(body.length / 1e3).toFixed(0)} kB in`);
      send(r, 'frame', frameEvent(r));
      return reply(200, { seq: r.json.seq });
    }
    // The run ended, its last frame sent: viewers are told where and why it stopped.
    if (job && what === 'end') {
      const e = JSON.parse((await readBody(req)).toString('utf8'));
      r.ended = { time: Number(e.time) || 0, steps: Number(e.steps) || 0, stopped: String(e.stopped ?? '').slice(0, 64) };
      log(`${name}: ended at t = ${r.ended.time.toPrecision(5)}, step ${r.ended.steps} (${r.ended.stopped})`);
      send(r, 'end', r.ended);
      return reply(200, r.ended);
    }
    if (what === 'interest') return reply(200, interest(r));
    if (what === 'header') return r.header ? reply(200, { ...r.header, headerSeq: r.headerSeq }) : reply(404, { error: 'the run has not started' });
    if (what === 'events') {
      res.writeHead(200, { ...CORS, 'content-type': 'text/event-stream', 'cache-control': 'no-cache', connection: 'keep-alive' });
      res.write(': shaderous relay\n\n');
      r.listeners.add(res);
      if (r.header) res.write(`event: header\ndata: ${JSON.stringify({ headerSeq: r.headerSeq })}\n\n`);
      if (r.json) res.write(`event: frame\ndata: ${JSON.stringify(frameEvent(r))}\n\n`);
      if (r.ended) res.write(`event: end\ndata: ${JSON.stringify(r.ended)}\n\n`);
      const ping = setInterval(() => res.write(': ping\n\n'), 20_000);
      req.on('close', () => {
        clearInterval(ping);
        r.listeners.delete(res);
      });
      return;
    }
    if (viewerId && req.method === 'POST') {
      const w = JSON.parse((await readBody(req)).toString('utf8'));
      const vars = Array.isArray(w.vars) ? w.vars.filter((v) => typeof v === 'string' && /^[\w.-]{1,32}$/.test(v)).slice(0, 16) : [];
      const level = Number.isInteger(w.level) ? Math.max(0, Math.min(20, w.level)) : 0;
      const bits = Number.isInteger(w.bits) ? Math.max(1, Math.min(32, w.bits)) : 12;
      const everyMs = Number.isFinite(w.everyMs) ? Math.max(MIN_EVERY_MS, w.everyMs) : 5000;
      const regions = takeRegions(w.regions);
      const was = r.viewers.get(viewerId);
      r.viewers.set(viewerId, { vars, level, bits, everyMs, regions, seen: Date.now(), served: was?.served ?? null });
      if (!was || was.vars.join() !== vars.join()) log(`${name}: viewer ${viewerId} (${vars.join(', ')}; level ${level}, ${bits} bits, every ${everyMs / 1000} s)`);
      if (JSON.stringify(was?.regions ?? []) !== JSON.stringify(regions))
        log(`${name}: viewer ${viewerId} regions ${regions.map((g) => `[${g.lo.join(',')}]-[${g.hi.join(',')}] to ${g.level}`).join('; ') || 'none'}`);
      return reply(200, interest(r));
    }
    if (what === 'frame' && req.method === 'GET') {
      if (!r.json) return reply(404, { error: 'no frame yet' });
      const vars = (url.searchParams.get('vars') ?? '').split(',').filter(Boolean);
      const since = Number(url.searchParams.get('since') ?? 0) || 0;
      const viewer = url.searchParams.get('viewer') ?? '';
      const body = gzipSync(frameFor(r, vars, since, /^[\w-]{1,64}$/.test(viewer) ? viewer : ''), { level: 1 });
      return reply(200, body, { 'content-type': 'application/octet-stream', 'content-encoding': 'gzip', 'x-frame-seq': String(r.json.seq), 'access-control-expose-headers': 'x-frame-seq' });
    }
    return reply(405, { error: 'not allowed' });
  } catch (e) {
    log(`${name}: ${req.method} ${what}: ${e.message}`);
    return reply(e.status ?? 400, { error: e.message });
  }
});

// Jobs post a frame every few seconds on one kept-alive connection: Node's default of 5 s closed
// it just as the next frame came, which failed that frame ("fetch failed").
server.keepAliveTimeout = 120_000;
server.headersTimeout = 125_000;
const port = Number(o.port ?? 8722);
server.listen(port, o.host ?? '127.0.0.1', () => log(`listening on http://${o.host ?? '127.0.0.1'}:${port}`));
