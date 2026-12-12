/**
 * Black holes with momentum and spin, without holding the page: the solve for the conformal
 * factor (reference/bowen_york.ts, a minute for two holes) runs in a worker, and only its
 * numbers come back; the slice's fields are functions made from them here. With a mesh's
 * layout the worker also samples the fields on its blocks (8 s for the 1,480 of the orbit),
 * and MetricBlocks.setTextures takes them. Where there are no
 * workers (a test under Node), or one fails, the solve runs where it is called.
 */
import { punctureData, solvePunctures, type Puncture, type PunctureData, type PunctureOptions } from '../reference/bowen_york';
import { NF } from '../reference/z4c';
import type { PunctureReply, PunctureRequest } from './puncture_worker';
import { fieldsOnLeaves, type BlockLayout } from './z4c_mesh';

/** The data, and with a layout given their fields on its blocks (for MetricBlocks.setTextures). */
export type PuncturesSolved = PunctureData & { textures?: Float32Array[] };

export function solvePuncturesOffThread(holes: readonly Puncture[], options: PunctureOptions = {}, layout?: BlockLayout): Promise<PuncturesSolved> {
  const here = (): PuncturesSolved => {
    const d = punctureData(solvePunctures(holes, options));
    return layout ? { ...d, textures: fieldsOnLeaves(layout, NF, d.data) } : d;
  };
  if (typeof Worker === 'undefined') return Promise.resolve(here());
  return new Promise((resolve) => {
    let worker: Worker;
    try {
      worker = new Worker(new URL('./puncture_worker.ts', import.meta.url), { type: 'module' });
    } catch (e) {
      console.warn('puncture data: no worker, solving on the page', e);
      resolve(here());
      return;
    }
    const fail = (why: string) => {
      console.warn(`puncture data: the worker failed (${why}); solving on the page`);
      worker.terminate();
      resolve(here());
    };
    worker.onmessage = (e: MessageEvent<PunctureReply>) => {
      if ('error' in e.data) return fail(e.data.error);
      worker.terminate();
      resolve({ ...punctureData(e.data.solution), textures: e.data.textures });
    };
    worker.onerror = (e) => fail(e.message || 'it stopped');
    const request: PunctureRequest = { holes: holes.map((p) => ({ ...p })), options, layout };
    worker.postMessage(request);
  });
}
