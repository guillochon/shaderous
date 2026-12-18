// A relativistic star in equilibrium (the part `tov`; reference/tov.ts), for a run whose metric
// evolves with the gas (physics.metric.evolve; gr/coupled.ts): the gas of the star and the thin
// air about it, the metric the gas starts on, and the metric's own data. G = c = 1; the star is
// at the origin, in isotropic coordinates.
import type { Prim } from '../../problems/types';
import { conformallyFlat, type MetricField } from '../../gr/stored';
import { AL, CHI, type Data } from '../../reference/z4c';
import { boostedStar, boostedStars, tov, type TovStar } from '../../reference/tov';
import { conformal } from '../../reference/z4c';
import { prepareStars, starsSolved } from '../../gr/star_pair_solve';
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
  /** The metric the gas starts on and the metric's own data, both from the star's center. */
  field: MetricField;
  data: Data;
  pos: [number, number, number];
  velocity: [number, number, number];
  /** The star's radius (isotropic). */
  radius: number;
  /** Each star's gas, painted over what is under it (one star: `prim`). */
  prims: ((x: number, y: number, z: number, under: Prim) => Prim)[];
  /** Several stars: none is where it started plus its velocity times the time for long, so the run finds the place of a hole itself. */
  track: boolean;
  /** Several stars: their data are solved for (gr/star_pair_solve.ts), in a worker if a run waits on this first. */
  prepare?: () => Promise<void>;
}

const starOf = (part: TovPart, gamma: number): { star: TovStar; rhoC: number; K: number; pf: number; v: [number, number, number]; pos: [number, number, number] } => {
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
  const v: [number, number, number] = [part.vx ?? 0, part.vy ?? 0, part.vz ?? 0];
  if (!(Math.hypot(...v) < 0.9)) throw new Error('a relativistic star moves slower than 0.9 of light');
  return { star, rhoC, K, pf, v, pos: [part.pos?.[0] ?? 0, part.pos?.[1] ?? 0, part.pos?.[2] ?? 0] };
};

/**
 * Several stars, or one moving off the x axis: positions are the box's own (`pos` is the
 * origin). One star is the boosted star (reference/tov.ts boostedStars). Several are solved
 * for, so that the constraints hold with both there (reference/star_pair.ts), when first
 * asked about. The air is the densest star's; each star's gas is painted where it is denser
 * than what is under it.
 */
function starsSetup(parts: TovPart[], gamma: number): TovSetup {
  const list = parts.map((p) => starOf(p, gamma));
  const specs = list.map((s) => ({ rhoC: s.rhoC, K: s.K, gamma, pressure: s.pf, v: s.v, at: s.pos }));
  const boosted = list.length === 1 ? boostedStars(list.map((s) => ({ star: s.star, v: s.v, at: s.pos }))) : null;
  const sup = boosted ?? {
    gas: (k: number, x: number, y: number, z: number) => starsSolved(specs).gas(k, x, y, z),
    field: (x: number, y: number, z: number) => starsSolved(specs).field(x, y, z),
  };
  const rhoC = Math.max(...list.map((s) => s.rhoC));
  const K = list[0].K;
  const air = AIR * rhoC;
  const prims = list.map((s, k) => (x: number, y: number, z: number, under: Prim): Prim => {
    const q = sup.gas(k, x, y, z);
    const mine = q.rho > air && (k === 0 || q.rho > under.rho);
    if (!mine && k > 0) return under;
    const rho = Math.max(q.rho, air);
    const w: Prim = { rho, vx: mine ? q.v[0] : 0, vy: mine ? q.v[1] : 0, vz: mine ? q.v[2] : 0, p: s.pf * s.K * rho ** gamma, s: under.s };
    if (under.X) w.X = under.X;
    return w;
  });
  return {
    star: list[0].star, air, rhoFloor: 1e-3 * air, pFloor: 1e-6 * K * air ** gamma, pos: [0, 0, 0],
    velocity: list.length === 1 ? list[0].v : [0, 0, 0], radius: Math.max(...list.map((s) => s.star.radiusIso)),
    prim: prims[0], prims, track: list.length > 1,
    field: (x, y, z) => sup.field(x, y, z),
    data: boosted ? conformal((x) => boosted.slice(x), (x) => boosted.gam(x)) : (x, y, z, out) => starsSolved(specs).data(x, y, z, out),
    prepare: boosted ? undefined : () => prepareStars(specs),
  };
}

export function tovSetup(parts: TovPart | TovPart[], gamma: number): TovSetup {
  const all = Array.isArray(parts) ? parts : [parts];
  if (all.length > 1 || (all[0].vy ?? 0) !== 0 || (all[0].vz ?? 0) !== 0) {
    if (all.length === 1) {
      // (One star: from its own center, as the others below.)
      const t = starsSetup([{ ...all[0], pos: [0, 0, 0] }], gamma);
      const pos = starOf(all[0], gamma).pos;
      const prim = (x: number, y: number, z: number, under: Prim) => t.prim(x - pos[0], y - pos[1], z - pos[2], under);
      return { ...t, pos, prim, prims: [prim] };
    }
    return starsSetup(all, gamma);
  }
  const t = oneStar(all[0], gamma);
  return { ...t, prims: [t.prim], track: false };
}

const made = new Map<string, TovStar>();

function oneStar(part: TovPart, gamma: number): Omit<TovSetup, 'prims' | 'track'> {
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
  const pos: [number, number, number] = [part.pos?.[0] ?? 0, part.pos?.[1] ?? 0, part.pos?.[2] ?? 0];
  const vx = part.vx ?? 0;
  if (!(Math.abs(vx) < 0.9)) throw new Error('a relativistic star moves slower than 0.9 of light');
  if (vx !== 0) {
    // (Moving: reference/tov.ts boostedStar, the star and its metric boosted along x.)
    const moving = boostedStar(s, vx);
    return {
      star: s, air, rhoFloor: 1e-3 * air, pFloor: 1e-6 * K * air ** gamma, pos, velocity: [vx, 0, 0], radius: s.radiusIso,
      prim: (x, y, z, under) => {
        const q = moving.gas(x - pos[0], y - pos[1], z - pos[2]);
        const rho = Math.max(q.rho, air);
        const w: Prim = { rho, vx: q.rho > air ? q.vx : 0, vy: 0, vz: 0, p: pf * K * rho ** gamma, s: under.s };
        if (under.X) w.X = under.X;
        return w;
      },
      field: (x, y, z) => moving.field(x, y, z),
      data: conformal((x) => moving.slice(x)),
    };
  }
  return {
    pos,
    velocity: [0, 0, 0],
    radius: s.radiusIso,
    star: s,
    air,
    rhoFloor: 1e-3 * air,
    pFloor: 1e-6 * K * air ** gamma,
    prim: (x, y, z, under) => {
      const rho = Math.max(s.at(Math.hypot(x - pos[0], y - pos[1], z - pos[2])).rho, air);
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
