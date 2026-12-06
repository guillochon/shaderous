#!/usr/bin/env node
// The simulator from the command line: runs in headless Chrome, writing diagnostics, images,
// slices and .athdf files to a folder. See docs/headless.md.
//
//   node tools/headless/cli.mjs run "problem=sedov&dim=2&n=512" --every 0.01 --png --out runs/sedov
//   node tools/headless/cli.mjs sweep --problem sedov --dim 2 --vary gamma=1.1,1.4,1.667 --until 0.05
//   node tools/headless/cli.mjs run "problem=kelvin-helmholtz&dim=2&n=256" --until 2 --mp4
//   node tools/headless/cli.mjs describe [problem]
import { existsSync, mkdirSync, readFileSync, writeFileSync, appendFileSync } from 'node:fs';
import path from 'node:path';
import { parseArgs } from 'node:util';
import { helpText, OPTIONS } from './flags.mjs';
import { athdfWritten, debrisSummary, fetchSlice, lowerPriority, openSession, pngBytes, sendMeshFiles, setupQuery, sliceArray, startAthdf, uploadAthdf } from './session.mjs';
import { npyBytes } from './npy.mjs';
import { Streamer } from '../stream/streamer.mjs';

const HELP = `Usage: shaderous <command> [setup] [options]   (in a checkout: npm run headless -- <command> ...)

Commands
  run       Run one setup, writing outputs to a folder
  sweep     Run a setup once per combination of --vary values
  describe  Print the problems, fields and choices as JSON (or one problem's details)
${helpText()}
`;

const { values: o, positionals } = parseArgs({ allowPositionals: true, options: OPTIONS });

const [command, setupArg] = positionals;
const log = (m) => o.quiet || process.stderr.write(m + '\n');
/** A mistake in the command line, before anything has started. */
const usage = (m) => {
  process.stderr.write(`error: ${m}\n`);
  process.exit(1);
};
/** A mistake found once the browser is up: thrown, so the browser is closed on the way out. */
const fail = (m) => {
  throw new Error(m);
};
const num = (v, name) => {
  if (v === undefined) return undefined;
  const x = Number(v);
  if (!Number.isFinite(x)) fail(`--${name} needs a number, not "${v}"`);
  return x;
};
const pair = (s, flag) => {
  const i = s.indexOf('=');
  if (i < 1) fail(`--${flag} takes KEY=VALUE, not "${s}"`);
  return [s.slice(0, i), s.slice(i + 1)];
};

if (o.help || !command) {
  process.stdout.write(HELP);
  process.exit(command || o.help ? 0 : 1);
}
if (!['run', 'sweep', 'describe'].includes(command)) usage(`unknown command "${command}"\n\n${HELP}`);
if (o['low-priority']) lowerPriority();
if (o['switch-burn'] && !o.from) usage('--switch-burn goes with --from: it carries on from the checkpoint of a run that watched for burning');
if (o.from && (setupArg || o.setup || o.problem || o.dim || o.n || o.amr || o.set?.length || o.vary?.length || command === 'sweep')) {
  usage('--from carries on a run as its file has it: give no setup, --setup, --problem, --dim, --n, --amr, --set or --vary with it, and use run, not sweep');
}
const sliceFormat = o['slice-format'] ?? 'json';
if (!['json', 'npy'].includes(sliceFormat)) usage(`--slice-format is json or npy, not "${sliceFormat}"`);
const profileFormat = o['profile-format'] ?? 'json';
if (!['json', 'npy', 'csv'].includes(profileFormat)) usage(`--profile-format is json, npy or csv, not "${profileFormat}"`);

/** The --profile lines: { name, from, to, fields }, read before anything starts. */
const profileSpecs = (o.profile ?? []).map((s) => {
  const parts = s.split(':');
  const bad = (why) => usage(`--profile takes NAME:x0,y0[,z0]:x1,y1[,z1][:FIELD,..] (${why}), not "${s}"`);
  if (parts.length < 3 || parts.length > 4) bad('three or four parts between colons');
  const [name, a, b, fields = ''] = parts;
  if (!/^[\w-]+$/.test(name)) bad('a name of letters, digits, - and _');
  const point = (t) => {
    const v = t.split(',').map((x) => (x.trim() === '' ? NaN : Number(x)));
    if (v.length < 2 || v.length > 3 || !v.every(Number.isFinite)) bad('ends of two or three numbers');
    return v;
  };
  const [from, to] = [point(a), point(b)];
  if (from.length !== to.length) bad('both ends with as many numbers');
  return { name, from, to, fields: fields.split(',').map((f) => f.trim()).filter(Boolean) };
});
if (new Set(profileSpecs.map((p) => p.name)).size !== profileSpecs.length) usage('each --profile needs a name of its own');
const profileN = o['profile-n'] === undefined ? undefined : Number(o['profile-n']);
if (profileN !== undefined && !(Number.isInteger(profileN) && profileN >= 2 && profileN <= 16384)) usage('--profile-n takes a whole number, 2 to 16384');
if (!profileSpecs.length && (o['profile-n'] !== undefined || o['profile-format'] !== undefined)) usage('--profile-n and --profile-format go with --profile');
/** A field's name as part of a file name. */
const fieldSlug = (f) => String(f).toLowerCase().replace(/[^\w-]+/g, '_').replace(/^_|_$/g, '');

/** The setup document of --setup, read once: the page checks it. */
let setupDocument;
if (o.setup) {
  try {
    setupDocument = JSON.parse(readFileSync(o.setup, 'utf8'));
  } catch (e) {
    usage(`--setup ${o.setup}: ${e.message}`);
  }
}

/** The setup from the positional argument and the flags. */
function baseSetup() {
  const q = new URLSearchParams(setupQuery(command === 'describe' ? '' : setupArg));
  for (const k of ['problem', 'dim', 'n', 'amr']) if (o[k] !== undefined) q.set(k, o[k]);
  for (const s of o.set ?? []) q.set(...pair(s, 'set'));
  return q;
}

/** View settings from KEY=VALUE strings: numbers and booleans parsed, a field given by name or by index. */
function viewSettings(fields, list = o.view ?? [], flag = 'view') {
  const v = {};
  for (const s of list) {
    const [k, raw] = pair(s, flag);
    if (k === 'field' && !/^\d+$/.test(raw)) {
      const f = fields.find((x) => x.name.toLowerCase() === raw.toLowerCase());
      if (!f) fail(`no field "${raw}": use one of ${fields.map((x) => x.name).join(', ')}`);
      v.field = f.index;
    } else v[k] = raw === 'true' ? true : raw === 'false' ? false : Number.isFinite(Number(raw)) && raw !== '' ? Number(raw) : raw;
  }
  return v;
}

/**
 * A shot's view: the base view with the shot's settings on top. The view API applies autoRange
 * after lo and hi, so a shot that sets either holds that range rather than the base view's
 * automatic one.
 */
function shotView(base, own) {
  const fixed = own.lo !== undefined || own.hi !== undefined;
  return { ...base, ...own, ...(fixed ? { autoRange: false } : {}) };
}

/** The --shot views: [{ name, view }], each view's settings parsed as --view's. */
function shotViews(fields) {
  return (o.shot ?? []).map((s) => {
    const i = s.indexOf(':');
    const name = i < 0 ? s : s.slice(0, i);
    if (!/^[\w-]+$/.test(name)) fail(`--shot takes NAME:KEY=VALUE,.. with a name of letters, digits, - and _, not "${s}"`);
    const list = i < 0 ? [] : s.slice(i + 1).split(',').filter(Boolean);
    return { name, view: viewSettings(fields, list, 'shot') };
  });
}

/** Every combination of the --vary values, as lists of [key, value]. */
function combinations() {
  let out = [[]];
  for (const s of o.vary ?? []) {
    const [k, list] = pair(s, 'vary');
    const vals = list.split(',').filter(Boolean);
    if (!vals.length) fail(`--vary ${k} has no values`);
    out = out.flatMap((c) => vals.map((v) => [...c, [k, v]]));
  }
  return out;
}

const stamp = () => new Date().toISOString().replace(/[:.]/g, '-').slice(0, 19);
const tag = (t) => String(+t.toPrecision(6));

/** The live stream (--stream), once the page is up. */
let streamer = null;

/**
 * A run call with the live stream's frames between its pieces: cut at each frame that falls
 * due (the page packs frames between steps, never during them), and put back together, so it
 * returns as one call with the same arguments would have.
 */
async function runStreaming(call, args) {
  const t0 = Date.now();
  let taken = 0;
  let r = null;
  for (;;) {
    await streamer.tick();
    const due = streamer.msUntilDue();
    const left = args.timeoutMs === undefined ? undefined : args.timeoutMs - (Date.now() - t0);
    if (r && left !== undefined && left <= 0) return { ...r, taken, stopped: 'timeout' };
    // Frames packed on the GPU (the first frame says so): the rest of the run uncut, frames
    // asked for beside it (a viewer's new field then reaches the run within a frame, not at the
    // end of a piece cut a second long).
    if (streamer.gpu) {
      const rest = { ...args, timeoutMs: left };
      if (args.steps !== undefined) rest.steps = args.steps - taken;
      const q = await runBeside(call, rest);
      return { ...q, taken: taken + q.taken };
    }
    // Cut for the stream: its own time-out, not the caller's.
    const cut = left === undefined || due < left;
    const a = { ...args, timeoutMs: cut ? Math.max(1, due) : left };
    if (args.steps !== undefined) a.steps = args.steps - taken;
    r = await call('run', a);
    taken += r.taken;
    if (!(cut && r.stopped === 'timeout')) return { ...r, taken };
    if (args.steps !== undefined && taken >= args.steps) return { ...r, taken, stopped: 'steps' };
  }
}

/** A run call with the live stream ticking beside it (frames packed on the GPU, tapped from its steps). */
async function runBeside(call, args) {
  let going = true;
  const beside = (async () => {
    while (going) {
      await streamer.tick();
      await streamer.sleep(Math.max(5, Math.min(500, streamer.msUntilDue())));
    }
  })();
  try {
    return await call('run', args);
  } finally {
    going = false;
    // (The loop beside out of its sleep at once.)
    const w = streamer.waker;
    streamer.waker = null;
    w?.();
    await beside;
  }
}

/** One run of a setup, outputs into `dir`. Returns its summary. */
async function runOne(session, q, dir) {
  const { call } = session;
  const run = (args) => (streamer ? runStreaming(call, args) : call('run', args));
  const tw = Date.now();
  const wallMs = o.wall === undefined ? undefined : num(o.wall, 'wall') * 1000;
  if (wallMs !== undefined && !(wallMs > 0)) fail('--wall must be positive');
  // A setup document's mesh files, from its folder (session.mjs sendMeshFiles).
  if (setupDocument && !o.from) await sendMeshFiles(call, setupDocument, path.dirname(path.resolve(o.setup)));
  const st = o.from ? await uploadAthdf(call, o.from, o['switch-burn'] ? { switchBurn: true } : {}) : await call('load', q.toString(), ...(setupDocument ? [setupDocument] : []));
  for (const w of st.warnings ?? []) log(`  ${o.from}: ${w}`);
  mkdirSync(dir, { recursive: true });
  const until = num(o.until, 'until') ?? (o.steps === undefined ? st.tEnd : undefined);
  const steps = num(o.steps, 'steps');
  const every = num(o.every, 'every');
  if (until == null && steps === undefined && wallMs === undefined) fail(`${st.problem} has no end time: give --until, --steps or --wall`);
  if (every !== undefined && !(every > 0)) fail('--every must be positive');
  if (every !== undefined && until == null) fail('--every needs --until (or a problem with an end time)');
  const timeoutMs = o.timeout === undefined ? undefined : num(o.timeout, 'timeout') * 1000;
  const everyWallMs = o['every-wall'] === undefined ? undefined : num(o['every-wall'], 'every-wall') * 1000;
  if (everyWallMs !== undefined && !(everyWallMs > 0)) fail('--every-wall must be positive');
  if (everyWallMs !== undefined && every !== undefined) fail('give --every or --every-wall, not both');
  const athdfEvery = o['athdf-every'] === undefined ? (o.athdf ? 1 : undefined) : num(o['athdf-every'], 'athdf-every');
  if (athdfEvery !== undefined && !(Number.isInteger(athdfEvery) && athdfEvery >= 0)) fail('--athdf-every takes a whole number, 0 or more');
  if (o.mp4 && (every !== undefined || everyWallMs !== undefined || steps !== undefined)) fail('--mp4 records the whole run: give --until, not --every, --every-wall or --steps');
  if (!o.mp4 && (o['frame-every'] || o['frame-dt'] || o.fps || o.bitrate || o['no-overlays'])) fail('--frame-every, --frame-dt, --fps, --bitrate and --no-overlays go with --mp4');
  if (o['frame-every'] !== undefined && o['frame-dt'] !== undefined) fail('give --frame-every or --frame-dt, not both');
  if (o.native && !o.png) fail('--native goes with --png');
  if (o.native && (o.width !== undefined || o.height !== undefined) && !o.mp4) fail('--native sets the screenshot size: give it without --width or --height');

  const d0 = await call('describe');
  const view = viewSettings(d0.fields);
  if (Object.keys(view).length) await call('view', view);
  const shots = shotViews(d0.fields);
  // Each shot starts from the view as --view left it (its colormap too), so that one shot's
  // settings do not carry into the next. Not the range (lo, hi), which would hold it fixed,
  // unless --view set it. A shot that sets lo or hi itself holds its own range (shotView).
  let baseView;
  if (shots.length) {
    const { colormap, lo, hi, ...rest } = await call('view', {});
    baseView = { ...rest, ...(colormap ? { colormap } : {}), ...view, autoRange: view.lo === undefined && view.hi === undefined };
  }
  const manifest = {
    program: 'shaderous',
    build: await session.page.evaluate(() => window.shaderous.build),
    adapter: st.adapter,
    setup: st.query,
    view,
    problem: st.problem,
    started: new Date().toISOString(),
    command: process.argv.slice(2),
    outputs: [],
  };
  const writeManifest = () => writeFileSync(path.join(dir, 'manifest.json'), JSON.stringify(manifest, null, 2) + '\n');
  writeManifest();
  // A run's diagnostics start empty, as its manifest does: a second run into the same folder
  // used to append to the first one's, and a plot of the file drew both.
  writeFileSync(path.join(dir, 'diag.jsonl'), '');

  const t0 = Date.now();
  let k = 0;
  // The checkpoint being written (startAthdf): a worker thread writes it while the run steps on.
  // It is waited for before the next is taken out of the page, at the last output, and before
  // the runner exits; a failed write is told at once and fails the run at its next output.
  let writing = null;
  let writeError = null;
  const writeDone = async () => {
    await writing;
    writing = null;
    if (writeError) throw writeError;
  };
  /** Diagnostics and the requested files, at the run's current time. */
  const output = async (last = false) => {
    if (writeError) throw writeError;
    const d = await call('diagnostics');
    const name = `${String(k).padStart(4, '0')}-t${tag(d.t)}`;
    // Not at a resumed run's first output: that state is the file it was loaded from.
    const checkpoint = athdfEvery !== undefined && (last || (athdfEvery > 0 && k % athdfEvery === 0 && !(o.from && k === 0)));
    // The steps stop while outputs are written (a checkpoint of a large run: minutes), and the
    // live stream's frames with them: its viewers are told why.
    await streamer?.busy(`writing ${checkpoint ? 'a checkpoint' : 'outputs'} at t = ${tag(d.t)}`, d.t);
    const files = [];
    const { mesh } = await call('state');
    appendFileSync(path.join(dir, 'diag.jsonl'), JSON.stringify({ output: k, wall: (Date.now() - t0) / 1000, ...(mesh ? { mesh } : {}), ...d }) + '\n');
    if (mesh) log(`  mesh: ${mesh}`);
    const shotOpts = o.native
      ? { native: true, overlays: { colorbar: true, triad: true, status: true } }
      : { width: num(o.width, 'width') ?? 1024, height: num(o.height, 'height') ?? num(o.width, 'width') ?? 1024, ...(o.overlays ? { overlays: { colorbar: true, triad: true, status: true } } : {}) };
    if (o.png) {
      const png = await call('screenshot', shotOpts);
      writeFileSync(path.join(dir, `${name}.png`), pngBytes(png));
      files.push(`${name}.png`);
    }
    for (const s of shots) {
      await call('view', shotView(baseView, s.view));
      const png = await call('screenshot', shotOpts);
      writeFileSync(path.join(dir, `${name}-${s.name}.png`), pngBytes(png));
      files.push(`${name}-${s.name}.png`);
    }
    // Fetched as float32 bytes either way (the values are those of the JSON result, bit for
    // bit), which is many times faster than a list of numbers through page.evaluate.
    const slices = [];
    for (const variable of o.slice ?? []) {
      const { head, values } = await fetchSlice(call, { variable, axis: num(o['slice-axis'], 'slice-axis'), pos: num(o['slice-pos'], 'slice-pos'), res: num(o['slice-res'], 'slice-res') });
      const file = `${name}-${variable}.${sliceFormat}`;
      if (sliceFormat === 'npy') {
        writeFileSync(path.join(dir, file), npyBytes(values, [head.res, head.res]));
        slices.push({ file, ...head });
      } else writeFileSync(path.join(dir, file), JSON.stringify({ ...head, values: Array.from(values) }) + '\n');
      files.push(file);
    }
    // Profiles along lines, as float32 bytes out of the page as slices are.
    const profiles = [];
    for (const pr of profileSpecs) {
      for (const field of pr.fields.length ? pr.fields : [undefined]) {
        const r = await call('profile', { from: pr.from, to: pr.to, ...(field !== undefined ? { field: /^\d+$/.test(field) ? Number(field) : field } : {}), ...(profileN !== undefined ? { n: profileN } : {}), encoding: 'base64' });
        const { arrays, ...head } = r;
        const [s, values, level] = ['s', 'values', 'level'].map((k) => sliceArray({ array: arrays[k] }));
        const file = `${name}-profile-${pr.name}${pr.fields.length > 1 ? `-${fieldSlug(field)}` : ''}.${profileFormat}`;
        const out = path.join(dir, file);
        if (profileFormat === 'npy') writeFileSync(out, npyBytes(values, [values.length]));
        else if (profileFormat === 'csv') writeFileSync(out, 's,value,level\n' + Array.from(values, (v, i) => `${s[i]},${v},${level[i]}`).join('\n') + '\n');
        else writeFileSync(out, JSON.stringify({ profile: pr.name, ...head, s: Array.from(s), values: Array.from(values), level: Array.from(level) }) + '\n');
        if (profileFormat !== 'json') profiles.push({ file, profile: pr.name, ...head });
        files.push(file);
      }
    }
    if (o.debris) {
      const r = await call('debris');
      writeFileSync(path.join(dir, `${name}-debris.json`), JSON.stringify(r) + '\n');
      files.push(`${name}-debris.json`);
      const s = debrisSummary(r);
      const p = s.physical;
      log(`    debris: escaped ${s.totals.escaped.toPrecision(4)}  in box ${s.totals.inBox.toPrecision(4)}  core ${s.totals.core.toPrecision(5)}  bound ${s.totals.bound.toPrecision(4)}` +
        (p ? `  dM/dt peak ${p.peakMsunPerYear.toPrecision(3)} Msun/yr at ${p.peakDaysAfterPericenter.toPrecision(3)} d after pericenter` : ''));
    }
    if (checkpoint) {
      await writeDone();
      const ts = Date.now();
      const w = await startAthdf(call, path.join(dir, `${name}.athdf`));
      files.push(`${name}.athdf`);
      const tOut = Date.now();
      writing = w.written.then(
        (f) => log(`    ${name}.athdf: ${(f.bytes / 1e6).toFixed(1)} MB, out of the page in ${((tOut - ts) / 1000).toFixed(1)} s, written in ${((Date.now() - tOut) / 1000).toFixed(1)} s`),
        (e) => {
          writeError = e;
          log(`    ${name}.athdf was not written: ${e.message}`);
        },
      );
      if (last) await writeDone();
    }
    manifest.outputs.push({ output: k, t: d.t, steps: d.steps, files, ...(slices.length ? { slices } : {}), ...(profiles.length ? { profiles } : {}) });
    writeManifest();
    log(`  t = ${tag(d.t)}  steps ${d.steps}  mass ${d.mass.toPrecision(7)}  eTot ${d.eTot.toPrecision(7)}  (${((Date.now() - t0) / 1000).toFixed(1)} s)`);
    await streamer?.busy(null);
    k++;
  };

  let stopped = 'steps';
  let r = { t: 0, steps: 0 };
  /** Why the run should stop now, apart from its own stops: the --wall budget spent, or a STOP file. */
  const halt = () => (wallMs !== undefined && Date.now() - tw >= wallMs ? 'wall' : existsSync(path.join(dir, 'STOP')) ? 'stop-file' : null);
  /** A run call's time limit: the least of --timeout, what is left of --wall, and `more`. */
  const limit = (more) => {
    const all = [timeoutMs, wallMs === undefined ? undefined : Math.max(1, wallMs - (Date.now() - tw)), more].filter((x) => x !== undefined);
    return all.length ? Math.min(...all) : undefined;
  };
  // run() needs a time or a number of steps: a run held only by the wall clock gets no end of steps.
  const bound = until != null ? { until } : steps === undefined ? { steps: Number.MAX_SAFE_INTEGER } : {};
  // A time limit on a run call covers the stars settling too, and fails it if they are not done:
  // runs timed by the wall clock let them settle first (under --timeout alone).
  if (wallMs !== undefined || everyWallMs !== undefined) await call('run', { steps: 0, timeoutMs });
  await output();
  if (o.mp4) {
    const frameDt = num(o['frame-dt'], 'frame-dt');
    const noOverlays = !!o['no-overlays'];
    const m = await call('record', {
      ...(o['frame-every'] !== undefined ? { every: num(o['frame-every'], 'frame-every') } : frameDt !== undefined ? { dt: frameDt } : {}),
      until,
      timeoutMs: limit(),
      fps: num(o.fps, 'fps'),
      bitrate: o.bitrate === undefined ? undefined : num(o.bitrate, 'bitrate') * 1e6,
      width: num(o.width, 'width') ?? 1920,
      height: num(o.height, 'height') ?? (o.width !== undefined ? undefined : 1080),
      overlays: { colorbar: !noOverlays, triad: !noOverlays, status: !noOverlays },
      download: false,
      base64: true,
    });
    writeFileSync(path.join(dir, 'movie.mp4'), Buffer.from(m.base64, 'base64'));
    const { base64, ...movie } = m;
    manifest.movie = { file: 'movie.mp4', ...movie };
    log(`  movie.mp4: ${m.frames} frames, ${m.seconds.toFixed(1)} s at ${m.width} x ${m.height}, ${(m.bytes / 1e6).toFixed(1)} MB`);
    const st1 = await call('state');
    r = { t: st1.t, steps: st1.steps };
    stopped = halt() ?? m.stopped;
    await output(true);
  } else if (every !== undefined) {
    // Output times are multiples of `every`, so runs line up whatever their timesteps; a run
    // resumed --from a file carries on from the first multiple after its start.
    const tStart = (await call('state')).t;
    for (let j = Math.floor(tStart / every + 1e-9) + 1; ; j++) {
      const target = Math.min(j * every, until);
      r = await run({ until: target, ...(steps !== undefined ? { steps: steps - r.steps } : {}), timeoutMs: limit() });
      const h = halt();
      stopped = h ?? r.stopped;
      const last = !!h || r.stopped !== 'time' || target >= until;
      await output(last);
      if (last) break;
    }
  } else if (everyWallMs !== undefined) {
    // Outputs by the clock on the wall: each run call is held to the time until the next.
    for (;;) {
      r = await run({ ...bound, ...(steps !== undefined ? { steps: steps - r.steps } : {}), timeoutMs: limit(everyWallMs) });
      const h = halt();
      // A 'timeout' is the output interval ending, unless --timeout itself was what ran out.
      const timedOut = r.stopped === 'timeout' && timeoutMs !== undefined && timeoutMs <= everyWallMs;
      stopped = h ?? r.stopped;
      const last = !!h || r.stopped !== 'timeout' || timedOut;
      await output(last);
      if (last) break;
    }
  } else {
    r = await run({ ...bound, ...(steps !== undefined ? { steps } : {}), timeoutMs: limit() });
    stopped = halt() ?? r.stopped;
    await output(true);
  }
  // The live stream's last frame: where the run stopped, and the relay told it ended.
  if (streamer) await streamer.finish({ time: r.t, steps: r.steps, stopped });
  manifest.finished = new Date().toISOString();
  manifest.stopped = stopped;
  manifest.seconds = (Date.now() - t0) / 1000;
  const errors = await call('errors');
  if (errors.length) manifest.errors = errors;
  writeManifest();
  if (errors.length) log(`  the page reported ${errors.length} error(s): see manifest.json`);
  return { dir, setup: st.query, t: r.t, steps: r.steps, stopped, seconds: manifest.seconds, errors: errors.length };
}

// A WebGPU error stops the run at once, rather than leaving it waiting on work that will not finish.
const session = await openSession({ url: o.url, headed: o.headed, gpuMemory: o['gpu-memory'], log, stopOnGpuError: true });
let code = 0;
try {
  if (o.stream) {
    if (command !== 'run') fail('--stream goes with run');
    if (o.mp4) fail('--stream and --mp4 do not go together (a movie is one long call)');
    streamer = new Streamer({ url: o.stream, token: process.env.SHADEROUS_STREAM_TOKEN ?? '', call: session.call, log });
  }
  if (command === 'describe') {
    const d = await session.call('describe');
    const id = setupArg;
    if (id) {
      const p = d.problems.find((x) => x.id === id);
      if (!p) fail(`no problem "${id}"`);
      process.stdout.write(JSON.stringify(p, null, 2) + '\n');
    } else process.stdout.write(JSON.stringify(d, null, 2) + '\n');
  } else {
    const base = baseSetup();
    const problem = base.get('problem') ?? (await session.call('state')).problem;
    const out = o.out ?? path.join('runs', `${problem}-${stamp()}`);
    const combos = command === 'sweep' ? combinations() : [[]];
    if (command === 'sweep' && !o.vary?.length) fail('sweep needs at least one --vary KEY=V1,V2');
    for (const combo of combos) {
      const q = new URLSearchParams(base);
      for (const [key, v] of combo) q.set(key, v);
      const dir = combo.length ? path.join(out, combo.map(([key, v]) => `${key}=${v}`).join(',')) : out;
      log(`${q.toString()}  ->  ${dir}`);
      const s = await runOne(session, q, dir);
      if (s.errors) code = 2;
      if (command === 'sweep') appendFileSync(path.join(out, 'sweep.jsonl'), JSON.stringify({ ...Object.fromEntries(combo), ...s }) + '\n');
    }
    log(`done: ${out}`);
  }
} catch (e) {
  process.stderr.write(`error: ${e.message}\n`);
  code = 1;
} finally {
  // A checkpoint still being written (a run that failed while it was) is finished first.
  await athdfWritten();
  await session.close();
}
process.exit(code);
