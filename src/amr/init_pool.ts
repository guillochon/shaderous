/**
 * Workers for the CPU half of an adaptive run's initial state (AmrSim.reset): the refinement
 * indicators of the starting mesh and the leaves' states, spread over the CPU's cores. A large
 * 3D start (the 512^3 MRI disk) samples its setup some hundred million times, which takes about
 * a minute on one thread.
 *
 * The workers run amr/init_cpu.ts, as the page does without them, so the results are
 * bit-identical either way. Functions do not cross to a worker: it gets the setup document the
 * run's problem was compiled from (setup/compile.ts) and compiles it again. A problem that is
 * not its document compiled (one carried in a snapshot, or altered by hand), or a configuration
 * that cannot be cloned, is built on the page instead. So is everything when the pool fails in
 * any way.
 */
import { compiledFrom } from '../setup/compile';
import { meshFilesFor } from '../geometry/store';
import type { SetupSpec } from '../setup/spec';
import type { SimConfig } from '../sim';
import type { BlockAt, LeafState } from './init_cpu';
import { starsKept } from '../gr/star_pair_solve';
import { aneosPairKept, type AneosTable } from '../eos/aneos';
import { aneosKeyOf } from '../eos/eos';
import type { StarsSolution } from '../reference/star_pair';

export type InitRequest =
  | {
      kind: 'setup'; key: string; job: number; setup: SetupSpec; box: number; cfg: Omit<SimConfig, 'problem'>; n: number; dx0: number; levels: number; meshes: Record<string, Uint8Array>;
      /** The run's metric holds functions (a star's, setup/parts/tov.ts): the worker takes the metric its own compiling of the setup gives. */
      metricFromSetup?: boolean;
      /** Several stars' solved data (gr/star_pair_solve.ts), so that no worker solves them again. */
      stars?: { key: string; solution: StarsSolution }[];
      /** The table of a pair of ANEOS materials, seconds of work (eos/aneos.ts), likewise. */
      aneos?: AneosTable;
    }
  | { kind: 'indicators'; key: string; job: number; blocks: (BlockAt & { sub: number })[] }
  | { kind: 'leaves'; key: string; job: number; blocks: (BlockAt & { index: number })[] };

export type InitReply =
  | { kind: 'ready'; key: string; job: number }
  | { kind: 'indicators'; key: string; job: number; values: Float64Array }
  | { kind: 'leaf'; key: string; job: number; index: number; state: LeafState }
  | { kind: 'done'; key: string; job: number }
  | { kind: 'error'; key: string; job: number; message: string };

/** Most workers: beyond this the page's own uploads and the memory of each worker's copy of the code outweigh more cores. */
const MAX_WORKERS = 12;
/** Blocks per message: small enough to balance blocks of very different cost, large enough that messages are few. */
const INDICATOR_CHUNK = 8;
const LEAF_CHUNK = 16;
/** A worker that has not loaded and answered within this long is taken as broken. */
const READY_MS = 30_000;
/**
 * Workers that send nothing for this long while chunks are out are taken as stuck: the pool is
 * dropped and the start built on the page. A chunk takes well under a second; without this a
 * worker that never answered held a load at "Setting up the initial conditions" for good (random
 * test seed 20342, twice in a 500-run batch, a magnetized radiating cloud on 256^3).
 */
const STALL_MS = 60_000;

let pool: Worker[] | null | undefined;
let runs = 0;
/**
 * Pools dropped after a failure. A pool that failed is made anew at the next start, up to this
 * many times a page: a worker's module that did not load once (a dev server answering a dozen
 * workers' first imports at once) had every later start of the page built on it, at minutes
 * each for a large one (random test seeds 60049 and 60072).
 */
let failures = 0;
const MAX_FAILURES = 3;

/** The workers, made on first use; null where there are none to be had or too few cores to gain. */
function workers(): Worker[] | null {
  if (pool === null && failures > 0 && failures < MAX_FAILURES) pool = undefined;
  if (pool !== undefined) return pool;
  pool = null;
  try {
    // A switch for checking the workers against the page: localStorage shaderous.initWorkers = '0'.
    if (globalThis.localStorage?.getItem('shaderous.initWorkers') === '0') return null;
    const cores = typeof navigator !== 'undefined' ? navigator.hardwareConcurrency ?? 1 : 1;
    const count = Math.min(MAX_WORKERS, cores - 1);
    if (typeof Worker === 'undefined' || count < 2) return null;
    pool = Array.from({ length: count }, () => new Worker(new URL('./init_worker.ts', import.meta.url), { type: 'module' }));
  } catch (e) {
    console.warn('initial state: no workers, building on the page', e);
    pool = null;
  }
  return pool;
}

/** Drop the pool after a failure, so the next run builds on the page. */
function disable(why: string) {
  failures++;
  console.warn(`initial state: workers failed (${why}); building on the page${failures < MAX_FAILURES ? ', and a new pool tried next time' : ''}`);
  for (const w of pool ?? []) w.terminate();
  pool = null;
}

/** What a worker's error event says: a plain Event (no message) is a script that did not load. */
const workerError = (e: Event) => new Error((e as ErrorEvent).message || 'a worker’s script did not load, or the worker was stopped');

/** The configuration without what cannot cross to a worker, or null if a worker could not rebuild it. */
function shareable(cfg: SimConfig): { plain: Omit<SimConfig, 'problem'>; setup: SetupSpec; metricFromSetup: boolean } | null {
  try {
    const setup = cfg.problem.setup;
    if (cfg.restart || !setup) return null;
    // The problem must be its document compiled, but for the side of the box (a parameter may set it).
    const base = compiledFrom(setup).problem as unknown as Record<string, unknown>;
    const mine = cfg.problem as unknown as Record<string, unknown>;
    const keys = new Set([...Object.keys(base), ...Object.keys(mine)]);
    for (const k of keys) if (k !== 'box' && base[k] !== mine[k]) return null;
    const plain = Object.fromEntries(Object.entries(cfg).filter(([k, v]) => k !== 'problem' && typeof v !== 'function'));
    // A metric that holds functions (a star's): shared if it is the one the setup compiles to,
    // which a worker then makes for itself.
    let metricFromSetup = false;
    if (typeof cfg.metric?.stored === 'function') {
      const made = compiledFrom(setup).overrides.metric;
      if (!made || made.stored !== cfg.metric.stored || made.together?.data !== cfg.metric.together?.data || JSON.stringify(made) !== JSON.stringify(cfg.metric)) return null;
      delete plain.metric;
      metricFromSetup = true;
    }
    structuredClone(plain);
    structuredClone(setup);
    return { plain: plain as Omit<SimConfig, 'problem'>, setup, metricFromSetup };
  } catch {
    return null;
  }
}

/** One reset's use of the pool: every worker holds the run's setup. */
export class InitRun {
  private job = 0;
  private constructor(
    private readonly ws: Worker[],
    private readonly key: string,
  ) {}

  /** Set the workers up for this run, or null to build on the page. */
  static async start(cfg: SimConfig, n: number, dx0: number, levels: number): Promise<InitRun | null> {
    // (A pool whose workers did not come up is made anew once, here: workers() then gives a fresh one.)
    for (let tries = 0; ; tries++) {
      const ws = workers();
      const share = ws && shareable(cfg);
      if (!ws || !share) return null;
      const key = `run${++runs}`;
      const run = new InitRun(ws, key);
      try {
        await run.all((w, job) => {
          // (The mesh files the setup refers to: a worker compiles the setup itself. Each builds its own distance field.)
          w.postMessage({
            kind: 'setup', key, job, setup: share.setup, box: cfg.problem.box, cfg: share.plain, n, dx0, levels, meshes: meshFilesFor(share.setup),
            metricFromSetup: share.metricFromSetup, stars: cfg.metric?.together?.prepare ? starsKept() : undefined,
            aneos: cfg.eos === 'aneos' ? aneosPairKept(aneosKeyOf(cfg.eosParams)) : undefined,
          } satisfies InitRequest);
          return (m) => m.kind === 'ready';
        }, READY_MS);
        return run;
      } catch (e) {
        disable(String(e));
        if (tries >= 1) return null;
      }
    }
  }

  /** Each worker sends one message and waits for the reply `done` accepts. */
  private all(send: (w: Worker, job: number) => (m: InitReply) => boolean, timeoutMs: number): Promise<void> {
    return new Promise((resolve, reject) => {
      let left = this.ws.length;
      const timer = setTimeout(() => finish(new Error('workers did not answer')), timeoutMs);
      const off: (() => void)[] = [];
      const finish = (err?: Error) => {
        clearTimeout(timer);
        for (const f of off) f();
        if (err) reject(err);
        else resolve();
      };
      for (const w of this.ws) {
        const job = ++this.job;
        const accept = send(w, job);
        const onMsg = (e: MessageEvent<InitReply>) => {
          const m = e.data;
          if (m.key !== this.key || m.job !== job) return;
          if (m.kind === 'error') return finish(new Error(m.message));
          if (accept(m) && --left === 0) finish();
        };
        const onErr = (e: Event) => finish(workerError(e));
        w.addEventListener('message', onMsg);
        w.addEventListener('error', onErr);
        off.push(() => {
          w.removeEventListener('message', onMsg);
          w.removeEventListener('error', onErr);
        });
      }
    });
  }

  /**
   * Chunks of `items` handed to whichever worker is free, `handle` called with each reply, until
   * every chunk's `done` reply has come.
   */
  private queue<T>(items: T[], size: number, request: (job: number, chunk: T[]) => InitRequest, handle: (m: InitReply, chunk: T[]) => boolean): Promise<void> {
    return new Promise((resolve, reject) => {
      let next = 0;
      let open = 0;
      let failed = false;
      const off: (() => void)[] = [];
      let watchdog: ReturnType<typeof setTimeout> | undefined;
      const finish = (err?: Error) => {
        clearTimeout(watchdog);
        for (const f of off) f();
        if (err) reject(err);
        else resolve();
      };
      // Started again by every reply: silence past STALL_MS with chunks out ends the queue.
      const watch = () => {
        clearTimeout(watchdog);
        watchdog = setTimeout(() => {
          if (failed || open === 0) return;
          failed = true;
          finish(new Error(`workers sent nothing for ${STALL_MS / 1000} s`));
        }, STALL_MS);
      };
      const jobs = new Map<number, T[]>();
      const feed = (w: Worker) => {
        if (next >= items.length) {
          if (open === 0 && !failed) finish();
          return;
        }
        const chunk = items.slice(next, next + size);
        next += size;
        const job = ++this.job;
        jobs.set(job, chunk);
        open++;
        w.postMessage(request(job, chunk));
      };
      for (const w of this.ws) {
        const onMsg = (e: MessageEvent<InitReply>) => {
          const m = e.data;
          if (failed || m.key !== this.key || !jobs.has(m.job)) return;
          watch();
          if (m.kind === 'error') {
            failed = true;
            return finish(new Error(m.message));
          }
          if (handle(m, jobs.get(m.job)!)) {
            jobs.delete(m.job);
            open--;
            feed(w);
          }
        };
        const onErr = (e: Event) => {
          failed = true;
          finish(workerError(e));
        };
        // A reply that could not be read on this side: its chunk would never be answered.
        const onBadMsg = () => {
          failed = true;
          finish(new Error('a worker’s reply could not be read'));
        };
        w.addEventListener('message', onMsg);
        w.addEventListener('error', onErr);
        w.addEventListener('messageerror', onBadMsg);
        off.push(() => {
          w.removeEventListener('message', onMsg);
          w.removeEventListener('error', onErr);
          w.removeEventListener('messageerror', onBadMsg);
        });
      }
      if (items.length === 0) return finish();
      for (const w of this.ws) feed(w);
      watch();
    });
  }

  /** The indicator of each block, in order. */
  async indicators(blocks: (BlockAt & { sub: number })[]): Promise<Float64Array> {
    const out = new Float64Array(blocks.length);
    const items = blocks.map((b, i) => ({ level: b.level, c: [...b.c], sub: b.sub, i }));
    try {
      await this.queue(
        items,
        INDICATOR_CHUNK,
        (job, chunk) => ({ kind: 'indicators', key: this.key, job, blocks: chunk }),
        (m, chunk) => {
          if (m.kind !== 'indicators') return false;
          chunk.forEach((b, k) => (out[b.i] = m.values[k]));
          return true;
        },
      );
    } catch (e) {
      disable(String(e));
      throw e;
    }
    return out;
  }

  /** Each leaf's state, handed to `onLeaf` with its index as it arrives (in no particular order). */
  async leaves(blocks: BlockAt[], onLeaf: (index: number, s: LeafState) => void): Promise<void> {
    const items = blocks.map((b, index) => ({ level: b.level, c: [...b.c], index }));
    try {
      await this.queue(
        items,
        LEAF_CHUNK,
        (job, chunk) => ({ kind: 'leaves', key: this.key, job, blocks: chunk }),
        (m) => {
          if (m.kind === 'leaf') {
            onLeaf(m.index, m.state);
            return false;
          }
          return m.kind === 'done';
        },
      );
    } catch (e) {
      disable(String(e));
      throw e;
    }
  }
}
