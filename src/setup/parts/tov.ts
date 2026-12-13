// A relativistic star in equilibrium (the part `tov`; reference/tov.ts), for a run whose metric
// evolves with the gas (physics.metric.evolve; gr/coupled.ts): the gas of the star and the thin
// air about it, the metric the gas starts on, and the metric's own data. G = c = 1; the star is
// at the origin, in isotropic coordinates.
import type { Prim } from '../../problems/types';
import { conformallyFlat, type MetricField } from '../../gr/stored';
import { AL, CHI, type Data } from '../../reference/z4c';
import { tov, type TovStar } from '../../reference/tov';
import type { TovPart } from '../spec';

export const TOV_DEFAULTS = { rhoC: 1.28e-3, K: 100, pressure: 1 };
/** The air about the star, as a fraction of its central density. */
const AIR = 1e-8;

export interface TovSetup {
  star: TovStar;
  /** The air's density, and the floors the run takes unless the setup gives its own. */
  air: number;
  rhoFloor: number;
  pFloor: number;
  prim(x: number, y: number, z: number, under: Prim): Prim;
  field: MetricField;
  data: Data;
}

const made = new Map<string, TovStar>();

export function tovSetup(part: TovPart, gamma: number): TovSetup {
  const rhoC = part.rhoC ?? TOV_DEFAULTS.rhoC;
  const K = part.K ?? TOV_DEFAULTS.K;
  const pf = part.pressure ?? TOV_DEFAULTS.pressure;
  if (!(rhoC > 0) || !(K > 0) || !(pf > 0)) throw new Error('a relativistic star needs a central density, a constant K and a pressure above zero');
  if (!(gamma > 1) || gamma > 2) throw new Error('a relativistic star needs the ideal gas with gamma above 1 and at most 2');
  const key = `${rhoC}/${K}/${gamma}`;
  let star = made.get(key);
  if (!star) {
    if (made.size > 8) made.clear();
    made.set(key, (star = tov(rhoC, K, gamma)));
  }
  const s = star;
  const air = AIR * rhoC;
  return {
    star: s,
    air,
    rhoFloor: 1e-3 * air,
    pFloor: 1e-6 * K * air ** gamma,
    prim: (x, y, z, under) => {
      const rho = Math.max(s.at(Math.hypot(x, y, z)).rho, air);
      const w: Prim = { rho, vx: 0, vy: 0, vz: 0, p: pf * K * rho ** gamma, s: under.s };
      if (under.X) w.X = under.X;
      return w;
    },
    field: (x, y, z) => {
      const q = s.at(Math.hypot(x, y, z));
      return conformallyFlat(q.alpha, q.psi);
    },
    data: (x, y, z, out) => {
      const q = s.at(Math.hypot(x, y, z));
      out[CHI] = q.psi ** -4 - 1;
      out[AL] = q.alpha - 1;
    },
  };
}
