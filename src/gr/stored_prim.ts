// The gas's primitives from its state on a stored metric (gr/stored.ts storedCons, undone). Apart
// from stored.ts so that what writes files off the page's thread (io/snapshot.ts) takes no GPU code.
import type { V3 } from '../reference/gr_metric';
import { recover as srRecover, type RecoverOptions } from '../reference/sr';
import type { StoredMetric } from './stored';

/**
 * storedCons() undone, with no magnetic field: the gas's proper density and pressure and its
 * velocity to the normal observers, from the state the shaders keep. The normal observers'
 * state is D / sqrt(gamma), S_i / sqrt(gamma) and tau = (E / sqrt(gamma) + D_n + beta^i S_i) / alpha - D_n.
 */
export function storedPrim(c: { D: number; S: V3; E: number }, m: StoredMetric, gamma: number, o: RecoverOptions = {}): { rho: number; v: V3; p: number } {
  const [a, b, cc, d, e, f] = m.gamma;
  const A = 1 + a, Dd = 1 + d, F = 1 + f;
  const det = A * (Dd * F - e * e) - b * (b * F - e * cc) + cc * (b * e - Dd * cc);
  const rg = Math.sqrt(det);
  const alpha = 1 + m.alpha1;
  const Dn = c.D / rg;
  const S: V3 = [c.S[0] / rg, c.S[1] / rg, c.S[2] / rg];
  const tau = (c.E / rg + Dn + m.beta[0] * S[0] + m.beta[1] * S[1] + m.beta[2] * S[2]) / alpha - Dn;
  // gamma^ij S_j
  const up: V3 = [
    ((Dd * F - e * e) * S[0] + (cc * e - b * F) * S[1] + (b * e - cc * Dd) * S[2]) / det,
    ((cc * e - b * F) * S[0] + (A * F - cc * cc) * S[1] + (b * cc - A * e) * S[2]) / det,
    ((b * e - cc * Dd) * S[0] + (b * cc - A * e) * S[1] + (A * Dd - b * b) * S[2]) / det,
  ];
  const sn = Math.sqrt(Math.max(S[0] * up[0] + S[1] * up[1] + S[2] * up[2], 0));
  const r = srRecover({ D: Dn, S: [sn, 0, 0], tau }, gamma, o);
  const z = r.u[0];
  const k = sn > 0 ? z / (sn * Math.sqrt(1 + z * z)) : 0;
  return { rho: r.rho, v: [up[0] * k, up[1] * k, up[2] * k], p: r.p };
}
