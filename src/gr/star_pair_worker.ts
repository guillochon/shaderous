/**
 * The worker of gr/star_pair_solve.ts: several relativistic stars' initial data
 * (reference/star_pair.ts), solved off the page's thread. One request, one answer.
 */
import { solveStars, type StarSpec, type StarsOptions, type StarsSolution } from '../reference/star_pair';

export interface StarsRequest {
  stars: StarSpec[];
  options: StarsOptions;
}
export type StarsReply = { solution: StarsSolution } | { error: string };

self.onmessage = (e: MessageEvent<StarsRequest>) => {
  const post = (m: StarsReply, transfer: Transferable[] = []) => (self as unknown as Worker).postMessage(m, transfer);
  try {
    const solution = solveStars(e.data.stars, e.data.options);
    post({ solution }, [solution.x.buffer, solution.y.buffer, solution.z.buffer, ...solution.fields.map((f) => f.buffer)]);
  } catch (err) {
    post({ error: err instanceof Error ? err.message : String(err) });
  }
};
