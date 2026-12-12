/**
 * The worker of gr/puncture_solve.ts: the conformal factor of black holes with momentum and
 * spin (reference/bowen_york.ts), solved off the page's thread, and the slice's fields on a
 * mesh's blocks if asked. One request, one answer.
 */
import { punctureData, solvePunctures, type Puncture, type PunctureOptions, type PunctureSolution } from '../reference/bowen_york';
import { NF } from '../reference/z4c';
import { fieldsOnLeaves, type BlockLayout } from './z4c_mesh';

export interface PunctureRequest {
  holes: Puncture[];
  options: PunctureOptions;
  /** Blocks to sample the slice's fields on (MetricBlocks.layout): their textures come back too. */
  layout?: BlockLayout;
}
export type PunctureReply = { solution: PunctureSolution; textures?: Float32Array[] } | { error: string };

self.onmessage = (e: MessageEvent<PunctureRequest>) => {
  const post = (m: PunctureReply, transfer: Transferable[] = []) => (self as unknown as Worker).postMessage(m, transfer);
  try {
    const solution = solvePunctures(e.data.holes, e.data.options);
    const textures = e.data.layout ? fieldsOnLeaves(e.data.layout, NF, punctureData(solution).data) : undefined;
    post({ solution, textures }, [solution.u.buffer, solution.x.buffer, solution.y.buffer, solution.z.buffer, ...(textures ?? []).map((t) => t.buffer)]);
  } catch (err) {
    post({ error: err instanceof Error ? err.message : String(err) });
  }
};
