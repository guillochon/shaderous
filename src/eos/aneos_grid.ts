// Where the rows of the ANEOS tables lie along log10 rho (tools/eos/aneos_table.py, grid_segments):
// uniform in a place u, with x = log10 rho = h(u) in pieces, fine over the densities at which the
// solids and liquids reach zero pressure and 0.025 dex elsewhere, and smooth (C1) between, so that
// a node's slope per row is one number on both sides. an_grid in eos/aneos_consts.wgsl is the
// shader's inverse of h.
import { ANEOS_META as M } from './aneos_meta';

const SEGS = M.segs;

/** log10 rho at row place u (any value), and dx/du there. */
export function aneosXOfU(u: number): { x: number; s: number } {
  let k = 0;
  while (k + 1 < SEGS.length && u >= SEGS[k + 1][0]) k++;
  const [u0, x0, s0, lnr] = SEGS[k];
  const t = u - u0;
  if (lnr === 0) return { x: x0 + s0 * t, s: s0 };
  return { x: x0 + (s0 * Math.expm1(lnr * t)) / lnr, s: s0 * Math.exp(lnr * t) };
}

/** The row place u of x = log10 rho (any value), and dx/du there. */
export function aneosUOfX(x: number): { u: number; s: number } {
  let k = 0;
  while (k + 1 < SEGS.length && x >= SEGS[k + 1][1]) k++;
  const [u0, x0, s0, lnr] = SEGS[k];
  const d = x - x0;
  if (lnr === 0) return { u: u0 + d / s0, s: s0 };
  const q = 1 + (lnr * d) / s0;
  return { u: u0 + Math.log(q) / lnr, s: s0 * q };
}
