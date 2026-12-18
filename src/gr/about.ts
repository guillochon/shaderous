// An evolving metric's fields on the cells about a point, for the query readout's equations
// (ui/terms_z4c.ts): the 5^3 cells the fourth-order differences and the dissipation of one
// cell's rate reach, read through the box's mirrors and its half turn with each component's
// sign there.
import { AXX, BX, GX, HXX, NF, type Params } from '../reference/z4c';
import { fold, type Sampled, type V3 } from './z4c_holes';

/** Cells either side of the middle one, and across. */
export const ABOUT_REACH = 2;
export const ABOUT_SIDE = 2 * ABOUT_REACH + 1;
export const ABOUT_CELLS = ABOUT_SIDE ** 3;

export interface MetricAbout {
  /** The 22 fields (reference/z4c_kernel.ts: departures from flat space) field by field, each on the 5^3 cells, x fastest. */
  u: Float32Array;
  /** The cells' size, and the middle one's center in the metric's coordinates. */
  dx: number;
  at: V3;
  params: Params;
}

const PAIRS: readonly (readonly [number, number])[] = [[0, 0], [0, 1], [0, 2], [1, 1], [1, 2], [2, 2]];

/** The sign a field takes where a vector's components take `s` (a mirror image, a half turn). */
export function fieldSign(f: number, s: Readonly<V3>): number {
  if (f >= HXX && f < HXX + 6) return s[PAIRS[f - HXX][0]] * s[PAIRS[f - HXX][1]];
  if (f >= AXX && f < AXX + 6) return s[PAIRS[f - AXX][0]] * s[PAIRS[f - AXX][1]];
  if (f >= GX && f < GX + 3) return s[f - GX];
  if (f >= BX && f < BX + 3) return s[f - BX];
  return 1;
}

/** The fields on the 5^3 cells of size dx about `at` (MetricAbout.u). */
export async function fieldsAbout(m: Sampled, at: Readonly<V3>, dx: number): Promise<Float32Array> {
  const points: V3[] = [];
  const R = ABOUT_REACH;
  for (let k = -R; k <= R; k++) for (let j = -R; j <= R; j++) for (let i = -R; i <= R; i++) points.push([at[0] + i * dx, at[1] + j * dx, at[2] + k * dx]);
  const { inside, sign } = fold(m, points);
  const raw = await m.probe(inside);
  const u = new Float32Array(NF * ABOUT_CELLS);
  for (let p = 0; p < ABOUT_CELLS; p++) for (let f = 0; f < NF; f++) u[f * ABOUT_CELLS + p] = fieldSign(f, sign[p]) * raw[NF * p + f];
  return u;
}
