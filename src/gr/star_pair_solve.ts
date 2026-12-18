/**
 * Several relativistic stars' initial data (reference/star_pair.ts: ten seconds for two),
 * kept by what was asked so that a setup compiled again finds them, and solved in a worker
 * when a run waits for them first (`prepareStars`, which AmrSim.create awaits). Asked for
 * without that (a test under Node, a setup looked at before it is run), or where there are
 * no workers, they are solved where they are asked for.
 */
import { solveStars, starsData, type StarSpec, type StarsOptions, type StarsSolution } from '../reference/star_pair';
import type { StarsReply, StarsRequest } from './star_pair_worker';

export type StarsData = ReturnType<typeof starsData> & { solution: StarsSolution };

const OPTIONS: StarsOptions = { h: 1, tol: 1e-6 };
const keyOf = (stars: readonly StarSpec[]) => JSON.stringify(stars.map((s) => [s.rhoC, s.K, s.gamma, s.pressure ?? 1, s.v, s.at]));
const solved = new Map<string, StarsData>();
const pending = new Map<string, Promise<void>>();
const keep = (key: string, solution: StarsSolution): StarsData => {
  // (Each is some tens of MB: the last two.)
  if (solved.size >= 2) solved.delete(solved.keys().next().value!);
  const d = { ...starsData(solution), solution };
  solved.set(key, d);
  return d;
};

/** What is kept, as plain numbers: for the workers that lay down a run's gas (amr/init_pool.ts), which would each solve again. */
export const starsKept = (): { key: string; solution: StarsSolution }[] => [...solved].map(([key, d]) => ({ key, solution: d.solution }));
/** Keeps a solve made elsewhere (a worker, of the page's). */
export function adoptStars(key: string, solution: StarsSolution): void {
  if (!solved.has(key)) keep(key, solution);
}

/** The stars' data, solved here and now unless already kept. */
export function starsSolved(stars: readonly StarSpec[]): StarsData {
  const key = keyOf(stars);
  return solved.get(key) ?? keep(key, solveStars(stars, OPTIONS));
}

/** Solves in a worker, unless already kept: afterwards starsSolved() answers at once. */
export function prepareStars(stars: readonly StarSpec[]): Promise<void> {
  const key = keyOf(stars);
  if (solved.has(key)) return Promise.resolve();
  const running = pending.get(key);
  if (running) return running;
  if (typeof Worker === 'undefined') {
    starsSolved(stars);
    return Promise.resolve();
  }
  const p = new Promise<void>((resolve) => {
    const here = (why: string) => {
      console.warn(`stars' data: ${why}; solving on the page`);
      starsSolved(stars);
      resolve();
    };
    let worker: Worker;
    try {
      worker = new Worker(new URL('./star_pair_worker.ts', import.meta.url), { type: 'module' });
    } catch (e) {
      here(`no worker (${e instanceof Error ? e.message : String(e)})`);
      return;
    }
    worker.onmessage = (e: MessageEvent<StarsReply>) => {
      worker.terminate();
      if ('error' in e.data) return here(`the worker failed (${e.data.error})`);
      keep(key, e.data.solution);
      resolve();
    };
    worker.onerror = (e) => {
      worker.terminate();
      here(`the worker failed (${e.message || 'it stopped'})`);
    };
    const request: StarsRequest = { stars: stars.map((s) => ({ ...s })), options: OPTIONS };
    worker.postMessage(request);
  }).finally(() => pending.delete(key));
  pending.set(key, p);
  return p;
}
