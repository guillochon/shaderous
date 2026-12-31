// A setup document compiled to the solver's existing input: a Problem and the overrides of a
// SimConfig. Deterministic and free of the DOM, so the page, a worker and Node get the same run
// from the same document.
//
// The compiled initial state paints in layers: a whole-box flow or the background, then disks,
// then stars (also left to settling), then regions, obstacles and inflows in the order of the
// parts, and last the flows that only change what is there.
import { hyperOfSetup } from '../hyper/init';
import { airFlow, airLayers, forecastOf, globeFlow, globeUnitSystem, globeZoomOf, moistAir, cloudyAir, risingAir, spaceOf } from '../sphere/flows';
import { galaxyStatic } from './parts/galaxy';
import { buildLiveGalaxy, joinParticles, liveCount } from './parts/live_galaxy';
import type { ParticleData } from '../particles/particles';
import { ASTRO } from '../units/constants';
import { buildClusters } from './parts/cluster';
import type { MovingBody } from '../hydro/moving';
import { MAX_BODIES } from '../problems/types';
import { expandTunnel, tunnelDamping, tunnelForceRef, tunnelOf, tunnelPainter, tunnelParams } from './parts/tunnel';
import { mirrorAxes } from '../domain';
import { TOV_DEFAULTS, tovSetup } from './parts/tov';
import { cosmoG, timeAtRedshift, type Cosmology } from '../cosmo';
import { NET_SPECIES } from '../burn/network';
import type { AnyBurnSpec } from '../burn/burn';
import { defaultEosParams, makeEos, physicalEosParams, type Eos } from '../eos/eos';
import { materialEosParams } from '../species/mixture';
import type { Settling } from '../problems/settle';
import type { Zone } from '../amr/zones';
import { zonesFrom } from './zones';
import { OUTFLOW, PERIODIC, type Bc3, type MhdSpec, type PointMass, type Prim, type Problem, type ProblemParam } from '../problems/types';
import type { SimConfig } from '../sim';

/**
 * SimConfig.timeBins: per-block timesteps on wherever the run can take them (not with implicit
 * pressure, in comoving coordinates, with self-gravity or obstacles, or without levels),
 * cycles of up to 16 substeps (AmrSim
 * timeBins), with the polls of their saving pausing them while they save too little. What a setup
 * document asks for when it says nothing, a preset from its document included (configFor).
 */
export const TIME_BINS_AUTO = -1;
import { COMPOSITIONS, composition, meanMolecularWeight, type Composition } from '../units/composition';
import { codeG, kelvinPerCodeT, toCode, type UnitSystem } from '../units/units';
import { buildBodies, partIds, partQuantity, starPotential, type Bodies } from './parts/bodies';
import { buildDisk, checkDiskFormulas, sumDisks, type BuiltDisk } from './parts/disk';
import { flowValues, type FaceFn, type FlowContext, type FlowDef, type FlowInitContext, type InitFn, type PotentialFn } from './parts/flow';
import { bodySurfaces, obstacleDistances } from './parts/surfaces';
import { bodyCenter, obstaclePainter, reachOf, regionPainter, shadowOf, type PaintContext } from './parts/region';
import { cloneSetup, featuredId, featuredOf, featuredPaths, getPath, setPath, type CompositionSpec, type ClusterPart, type DiskPart, type Featured, type FlowPart, type ObstaclePart, type PuncturePart, type TovPart, type SetupSpec } from './spec';
import { unitSystem, unitsFollowParts } from './units';

export interface Compiled {
  spec: SetupSpec;
  problem: Problem;
  /** Settings of the run that are not the Problem's: the solver's and the mesh's. */
  overrides: Partial<SimConfig>;
}

/**
 * Paths whose options are parameters of the setup's parts: the run holds their values in
 * SimConfig.params, by the featured option's id. Every other path is a setting SimConfig has a
 * field for.
 */
const PARAM_ROOTS = ['parts.', 'background.', 'domain.box', 'domain.globe.', 'domain.units.', 'physics.burn.'];
export const isParamPath = (path: string): boolean => PARAM_ROOTS.some((r) => path === r || path.startsWith(r));

/** The featured options that are parameters, in order. */
export function paramFeatures(spec: SetupSpec): Featured[] {
  return (spec.featured ?? []).map(featuredOf).filter((f) => featuredPaths(f).every(isParamPath));
}

/** The setup with these parameter values written into it (the setup itself if there are none). */
export function withParams(spec: SetupSpec, params: Record<string, number> | undefined): SetupSpec {
  const feats = paramFeatures(spec);
  if (!params || !feats.some((f) => params[featuredId(f)] !== undefined)) return spec;
  const out = cloneSetup(spec);
  for (const f of feats) {
    const v = params[featuredId(f)];
    if (v === undefined) continue;
    for (const path of featuredPaths(f)) setPath(out, path, typeof getPath(spec, path) === 'boolean' ? v > 0.5 : v);
  }
  return out;
}

const namedComposition = (c: CompositionSpec | undefined): Composition | undefined => {
  if (c === undefined) return undefined;
  if (typeof c === 'string') {
    const hit = (COMPOSITIONS as Record<string, Composition>)[c];
    if (!hit) throw new Error(`unknown composition: ${c}`);
    return hit;
  }
  return composition(c.name, c.X, c.ionization ?? 'full');
};

const speciesOf = (spec: SetupSpec): readonly string[] | undefined => {
  const s = spec.physics?.species;
  return s === 'aprox13' ? NET_SPECIES : s;
};

const boxOf = (spec: SetupSpec): number => spec.domain?.box ?? 1;

/** A setup's expanding background (physics.cosmology), with its defaults: Einstein-de Sitter from z = 99. */
export function cosmologyOfSetup(spec: SetupSpec): Cosmology | null {
  const c = spec.physics?.cosmology;
  if (!c) return null;
  const k: Cosmology = { omegaM: c.omegaM ?? 1, omegaL: c.omegaL ?? 0, aStart: 1 / (1 + (c.zStart ?? 99)) };
  if (c.boxMpc !== undefined) Object.assign(k, { boxMpc: c.boxMpc, h: c.h ?? 0.7 });
  return k;
}

/** The setup's units and G. Units that follow a part's quantity need the bodies, which need G. */
export function setupScales(spec: SetupSpec): { units?: UnitSystem; G: number } {
  return scales(spec);
}
function scales(spec: SetupSpec): { units?: UnitSystem; G: number } {
  const u = spec.domain?.units;
  const g = spec.physics?.G;
  // Comoving coordinates: G is what makes the mean comoving density 1 that of omegaM.
  const k = cosmologyOfSetup(spec);
  if (k) return { G: cosmoG(k) };
  // A globe's units are its planet's.
  if (spec.domain?.globe) return { units: globeUnitSystem(spec.domain.globe), G: typeof g === 'number' ? g : 1 };
  if (!u) return { G: typeof g === 'number' ? g : 1 };
  if (g === 'units') {
    const units = unitSystem(u, () => {
      throw new Error('units that follow a part need G given as a number');
    });
    return { units, G: codeG(units) };
  }
  const G = g ?? 1;
  let bodies: Bodies | null = null;
  const units = unitSystem(u, (name) => partQuantity((bodies ??= buildBodies(spec, { G, dx: 0, ndim: 3, box: boxOf(spec) })), G, name));
  return { units, G };
}

/** The equation of state a setup opens with, for what is asked without one (the masses, the field). */
function specEos(spec: SetupSpec, units: UnitSystem | undefined): Eos {
  const ph = spec.physics ?? {};
  return makeEos(ph.eos ?? 'ideal', { ...defaultEosParams(), ...physicalEosParams(units, namedComposition(ph.composition)), ...ph.eosParams, ...materialEosParams(speciesOf(spec)) });
}

/** A star that is built from the equation of state: a white dwarf, a planet. */
const hasWhiteDwarf = (spec: SetupSpec) => (spec.parts ?? []).some((p) => p.kind === 'star' && (p.type === 'white-dwarf' || p.type === 'planet'));
/** A star that is settled before the run (problems/settle.ts): any star, a planet included. */
const settles = (p: { kind: string }) => p.kind === 'star';

/** Mass fractions in the run's species order from fractions by name. */
function fractionsOf(species: readonly string[] | undefined) {
  return (X: Record<string, number>): number[] => (species ?? []).map((s) => X[s] ?? 0);
}

interface FlowUse {
  part: FlowPart;
  def: FlowDef;
  values: Record<string, number | boolean>;
}
const flowsOf = (spec: SetupSpec): FlowUse[] => (spec.parts ?? []).flatMap((p) => (p.kind === 'flow' ? [{ part: p, ...flowValues(p) }] : []));

/** The disks of a setup, built: each about the bodies it names. */
function disksOf(spec: SetupSpec, bodies: Bodies, G: number, n: number, ndim: 1 | 2 | 3): BuiltDisk[] {
  const box = boxOf(spec);
  const dx = n > 0 ? box / n : 0;
  return (spec.parts ?? []).flatMap((p) => {
    if (p.kind !== 'disk') return [];
    const d = p as DiskPart;
    const ms = d.about.map((id) => bodies.massIds.indexOf(id)).filter((i) => i >= 0).map((i) => bodies.masses[i]);
    const stars = d.about.flatMap((id) => bodies.stars.filter((s) => s.id === id));
    if (ms.length + stars.length === 0) throw new Error('a disk needs a point mass or a star to orbit');
    const gm = ms.reduce((s, m) => s + m.gm, 0) + stars.reduce((s, st) => s + G * st.M, 0);
    // The disk is centered on the center of mass of what it orbits, and moves with it. A center
    // that is the box's to rounding (a binary about the origin) is the box's exactly.
    const bodies_ = [...ms.map((m) => ({ gm: m.gm, pos: m.pos, vel: m.vel })), ...stars.map((st) => ({ gm: G * st.M, pos: st.center, vel: st.vel }))];
    const mean = (key: 'pos' | 'vel', tiny: number) => [0, 1, 2].map((a) => {
      const c = bodies_.reduce((s, q) => s + q.gm * (q[key][a] ?? 0), 0) / gm;
      return Math.abs(c) <= tiny ? 0 : c;
    });
    const center = mean('pos', 1e-12 * box);
    const drift = mean('vel', 1e-12 * Math.sqrt(gm / box));
    const sep = d.about.length === 2 ? bodies.separations.get(`${d.about[0]}+${d.about[1]}`) ?? bodies.separations.get(`${d.about[1]}+${d.about[0]}`) : undefined;
    const soft = ms[0]?.soft ?? 2 * dx;
    return [buildDisk(d, { box, n: Math.max(n, 1), ndim, gm, soft: Math.max(soft, 2 * dx), flat: sep !== undefined ? 0.5 * sep : undefined, center, vel: drift })];
  });
}

/** A frame that follows two point masses alone counts no gas: denser than any. */
const NO_GAS = 3e38;

/** Points a side a planet's surface cells are sampled at, for the share of them inside it. */
const PLANET_EDGE_SUB = 4;

/** How far from its center, in radii, a star's settling may reach where other gas is about (as a star the star tool places). */
const OWN_REACH = 1.3;

/** The ambient gas around stars: where a star ends, the gas outside, and its pressure. */
function ambient(spec: SetupSpec, bodies: Bodies) {
  const bg = spec.background ?? {};
  const ref = bg.relativeTo ? bodies.stars.find((s) => s.id === bg.relativeTo) : undefined;
  if (bg.relativeTo && !ref) throw new Error(`background: no star "${bg.relativeTo}"`);
  const rho = ref ? (bg.rho ?? 1e-6) * ref.rhoc : (bg.rho ?? 1e-6);
  // Without a cut, a polytrope ends where its pressure over the ambient density equals the
  // center's p / rho: the ambient gas, which carries the pressure at the cut, is then as hot as
  // the center and no hotter.
  const first = bodies.stars[0];
  const own = first?.part.type === 'polytrope' ? first.rhoc * Math.pow(rho / first.rhoc, 1 / (1 + 1 / (first.part.n ?? 1.5))) : 1e-4;
  const cut = bg.cut === undefined ? own : ref ? bg.cut * ref.rhoc : bg.cut;
  return { cut, rho };
}

/** The initial state of a setup on a grid of n cells a side. */
function initOf(spec: SetupSpec, n: number, eos: Eos, ndim: 1 | 2 | 3, levels = 0): InitFn {
  const { units, G } = scales(spec);
  const box = boxOf(spec);
  const species = speciesOf(spec);
  const fractions = fractionsOf(species);
  const bodies = buildBodies(spec, { G, dx: box / n, ndim, box, eos });
  const fctx: FlowInitContext = { spec, box, ndim, G, units, species, n, eos, bodies };
  const flows = flowsOf(spec);
  const whole = flows.filter((f) => f.def.wholeBox && f.def.init);
  if (whole.length > 1) throw new Error('only one flow can fill the whole box');
  const bg = spec.background ?? {};
  const bgX = bg.X ? fractions(bg.X) : species ? species.map((_, i) => (i === 0 ? 1 : 0)) : undefined;
  const stars = bodies.stars;
  const amb = stars.length ? ambient(spec, bodies) : null;

  let at: InitFn;
  if (whole.length) at = whole[0].def.init!(fctx, whole[0].values);
  else {
    const v = bg.v ?? [0, 0, 0];
    const w: Prim = { rho: amb ? amb.rho : (bg.rho ?? 1), vx: v[0], vy: v[1], vz: v[2], p: bg.p ?? (amb ? stars[0].pressure(amb.cut) : 1), s: bg.s ?? 0 };
    if (bgX) w.X = bgX;
    at = () => w;
  }

  const disks = disksOf(spec, bodies, G, n, ndim);
  const base = at;
  if (disks.length) {
    const one = disks.length === 1 ? disks[0] : null;
    at = one ? (x, y, z) => one.state(x, y, z) : (x, y, z) => sumDisks(disks.map((d) => d.state(x, y, z)));
    // A disk brings its own ambient gas. Where the setup names one too (a background density, or
    // the gas around its stars), that shows wherever the disk is thinner than it: a disk with a
    // profile of its own may end altogether.
    if (amb || bg.rho !== undefined) {
      const [disk, under] = [at, base];
      const least = amb ? amb.rho : bg.rho!;
      at = (x, y, z) => {
        const w = disk(x, y, z);
        return w.rho > least ? w : under(x, y, z);
      };
    }
    if (bgX) {
      const inner = at;
      at = (x, y, z) => ({ ...inner(x, y, z), X: bgX });
    }
  }

  if (amb) {
    const under = at;
    const placed = stars.map((st) => ({ st, X: st.part.X ? fractions(st.part.X) : bgX }));
    // A planet's surface is a jump of many decades in density. Cells it crosses (on the finest
    // level) take the share of their volume inside it, from PLANET_EDGE_SUB^3 points, rather than
    // being all planet or all vapor: its surface on the grid is then round to within a part of
    // a cell, not a staircase of whole cells. Such a cell is the planet's surface material at
    // the surface's temperature, at the density the shares give (the law the vapor over it
    // follows too), so its pressure comes from (rho, T) and needs no solving for.
    const dxf = box / (n * 2 ** levels);
    const sub = ndim < 3 ? 1 : PLANET_EDGE_SUB;
    const o = (q: number) => ((q + 0.5) / PLANET_EDGE_SUB - 0.5) * dxf;
    const planetEdge = (st: (typeof stars)[number], x: number, y: number, z: number, r: number): { rho: number; xb: number } | null => {
      if (Math.abs(r - st.R) > dxf) return null;
      const [cx, cy, cz] = st.center;
      let inside = 0;
      let mass = 0;
      let xb = -1;
      for (let c = 0; c < sub; c++)
        for (let b = 0; b < PLANET_EDGE_SUB; b++)
          for (let a = 0; a < PLANET_EDGE_SUB; a++) {
            const rr = Math.hypot(x + o(a) - cx, y + o(b) - cy, ndim < 3 ? 0 : z + o(c) - cz);
            if (rr >= st.R) continue;
            const g = st.planet!.at(rr);
            inside++;
            mass += g.rho;
            xb = g.xb;
          }
      const count = sub * PLANET_EDGE_SUB * PLANET_EDGE_SUB;
      if (inside === 0 || inside === count) return null;
      return { rho: (mass + (count - inside) * amb.rho) / count, xb };
    };
    at = (x, y, z) => {
      for (const { st, X } of placed) {
        if (st.planet) {
          // A planet: its own pressure at that radius, and the material of the layer there.
          const r = Math.hypot(x - st.center[0], y - st.center[1], z - st.center[2]);
          const edge = planetEdge(st, x, y, z, r);
          if (edge) {
            const [vx, vy, vz] = st.vel;
            const w: Prim = { rho: edge.rho, vx, vy, vz, p: st.pressure(edge.rho), s: st.scalar };
            if (species && species.length >= 2) w.X = species.map((_, i) => (i === edge.xb ? 1 : 0));
            else if (X) w.X = X;
            return w;
          }
          const g = st.planet.at(r);
          if (!(g.rho > amb.cut)) continue;
          const [vx, vy, vz] = st.vel;
          const w: Prim = { rho: g.rho, vx, vy, vz, p: g.p, s: st.scalar };
          if (species && species.length >= 2) w.X = species.map((_, i) => (i === g.xb ? 1 : 0));
          else if (X) w.X = X;
          return w;
        }
        const rho = st.rho(Math.hypot(x - st.center[0], y - st.center[1], z - st.center[2]));
        if (rho > amb.cut) {
          // Cold: the star's own pressure at that density.
          const [vx, vy, vz] = st.vel;
          const w: Prim = { rho, vx, vy, vz, p: st.pressure(rho), s: st.scalar };
          if (X) w.X = X;
          return w;
        }
        // A polytrope thins into the ambient gas: its outermost layer, below the cut, is ambient
        // gas at the star's density, carrying the pressure at the cut.
        if (st.part.type === 'polytrope' && rho > amb.rho) {
          const [vx, vy, vz] = st.vel;
          const w: Prim = { rho, vx, vy, vz, p: st.pressure(amb.cut), s: 0 };
          if (X) w.X = X;
          return w;
        }
      }
      return under(x, y, z);
    };
  }

  const pctx: PaintContext = { box, n, ndim, eos, fractions, levels };
  let body = 0;
  const tovParts = (spec.parts ?? []).filter((p): p is TovPart => p.kind === 'tov');
  for (const p of spec.parts ?? []) {
    const paint =
      p.kind === 'region' ? regionPainter(p, pctx)
      : p.kind === 'obstacle' || p.kind === 'inflow' ? obstaclePainter(p, pctx, p.kind === 'obstacle' ? body++ : 0)
      : p.kind === 'tunnel' ? tunnelPainter(p, pctx)
      : p.kind === 'tov' ? ((paintStar) => (w: Prim, x: number, y: number, z: number) => paintStar(x, y, z, w))(tovSetup(tovParts, eos.params.gamma).prims[tovParts.indexOf(p)])
      : null;
    if (!paint) continue;
    const under = at;
    at = (x, y, z) => paint(under(x, y, z), x, y, z);
  }
  for (const f of flows) if (f.def.decorate) at = f.def.decorate(fctx, f.values, at);
  return at;
}

/**
 * A setup's refinement zones (mesh.zones) as shapes in the box: L1 and the stars where the
 * setup places them (in the frame that follows a binary they stay there).
 */
export function zonesOfSetup(spec: SetupSpec): Zone[] {
  if (!spec.mesh?.zones?.length) return [];
  const { G, units } = scales(spec);
  return zonesFrom(spec, buildBodies(spec, { G, dx: 0, ndim: 3, box: boxOf(spec), eos: hasWhiteDwarf(spec) ? specEos(spec, units) : undefined }));
}

function settlingOfSetup(spec: SetupSpec, eos: Eos): Settling {
  const { G } = scales(spec);
  const bodies = buildBodies(spec, { G, dx: 0, ndim: 3, box: boxOf(spec), eos });
  const amb = ambient(spec, bodies);
  const dwarfs = bodies.stars.some((s) => s.part.type === 'white-dwarf');
  // (A flow that only changes what the stars painted, a hot spot, brings no gas of its own.)
  const others = (spec.parts ?? []).some((p) => p.kind === 'disk' || p.kind === 'region' || (p.kind === 'flow' && flowValues(p).def.wholeBox));
  // A circular binary: its stars are balanced in the Roche potential, each within its Roche lobe,
  // and every point mass's pull (cores too) is in that potential (problems/settle.ts).
  const bin = bodies.binary;
  const reachOf = (s: (typeof bodies.stars)[number]): number | undefined => {
    const own = s.reach !== undefined ? s.reach : others ? OWN_REACH * s.R : undefined;
    const l1 = bin?.l1.get(s.id);
    return l1 === undefined ? own : Math.min(own ?? Infinity, l1);
  };
  return {
    stars: bodies.stars.map((s) => {
      const reach = reachOf(s);
      return {
        barotrope: s.barotrope, center: s.center, vel: s.vel, R: s.R, ...(reach !== undefined ? { reach } : {}), scalar: s.scalar,
        ...(s.spin ? { spin: s.spin } : {}),
        ...(bin?.l1.has(s.id) ? { lobe: true } : {}),
        ...(bin ? { stiff: (G * s.M) / s.R ** 3, gm: G * s.M } : {}),
        ...(s.core && !bin ? { core: { gm: G * s.core.mass, soft: s.core.soft } } : {}),
      };
    }),
    // The orbit is found as the stars settle (problems/settle.ts OrbitFinder): in the frame
    // turning with it, or in an inertial frame when only stars move on it (a point mass's
    // velocity is not the settling's to change).
    ...(bin ? { binary: { omega: bin.omega, masses: bodies.masses.filter((m) => !m.massless).map((m) => ({ gm: m.gm, at: [...m.pos], soft: m.soft ?? 0 })), lobe: bin.lobe, ...(bin.corotating || !bodies.masses.length ? { orbit: true } : {}) } } : {}),
    rhoCut: amb.cut,
    rhoAmb: amb.rho,
    pAmb: spec.background?.p ?? bodies.stars[0].barotrope.pressure(amb.cut),
    G,
    // A 0.6 M_sun dwarf settled to 1e-3 (12 rounds) stays as still as one settled to 1e-5 (26):
    // its central density swings by about 1% either way, from what the settling cannot reach.
    ...(dwarfs ? { tol: 1e-3, relax: 1.6 } : {}),
    // Gas that is not the stars' (a disk, a region, a flow) is not theirs to settle: a cell a
    // star does not take keeps the gas it has, and a star reaches no farther than just past
    // its own radius.
    ...(others ? { keep: true } : {}),
  };
}

/**
 * Stars by the Schmidt law (Problem.stars) in code units, and the particles they need: the
 * supernovae's energy and heating jump from physical units where the setup leaves them out
 * (1e51 erg per 100 solar masses; 10^7.5 K at the composition's mean molecular weight).
 */
function starsOf(spec: SetupSpec): { stars?: Problem['stars']; particleCapacity?: number } {
  const s = spec.physics?.stars;
  // (On only where asked: settings alone, such as a density, made stars, taking mass from the
  // gas of a closed box, random test seed 32172; as sinks did, seed 20000s.)
  if (!s || s.on !== true) return {};
  const { units } = scales(spec);
  const comp = namedComposition(spec.physics?.composition);
  const snEnergy = s.snEnergy ?? (units ? toCode(units, 'specificEnergy', 1e44 / (100 * ASTRO.Msun)) : 0);
  const snHeat = s.snHeat ?? (units ? 10 ** 7.5 / kelvinPerCodeT(units, meanMolecularWeight(comp ?? COMPOSITIONS.solarNeutral)) : 0);
  // The supernovae's window after a star's birth: 3 to 40 Myr with physical units (the core-collapse
  // supernovae of a stellar population: Leitherer et al. 1999), at birth without.
  const myr = (v: number) => (units ? toCode(units, 'time', v * 3.15576e13) : 0);
  const snDelay: [number, number] = [s.snStart ?? myr(3), s.snEnd ?? myr(40)];
  return {
    // (With a window, a tenth of the stars' mass goes back with their supernovae and winds: a
    // population's return over 40 Myr, Leitherer et al. 1999.)
    stars: { density: s.density, tMax: s.temperature, efficiency: s.efficiency ?? 0.01, mass: s.mass, snEnergy, snHeat, ...(snDelay[1] > snDelay[0] ? { snDelay, snReturn: s.snReturn ?? (units ? 0.1 : 0) } : {}) },
    particleCapacity: s.capacity ?? 1 << 20,
  };
}

/** The sinks' accretion luminosity (Problem.sinks): f_acc and the stars' radius in code units, 2.5 solar radii by default with units. */
function sinkLight(spec: SetupSpec): { luminosity?: number; starRadius?: number } {
  const s = spec.physics?.sinks;
  if (!s || !(s.luminosity! > 0)) return {};
  const { units } = scales(spec);
  const r = s.starRadius ?? (units ? toCode(units, 'length', 2.5 * ASTRO.Rsun) : undefined);
  return r !== undefined && r > 0 ? { luminosity: s.luminosity, starRadius: r } : {};
}

/** The initial magnetic field's sources: potentials (stars, disk loops, flows) and face values (uniform fields, flows). */
function fieldOf(spec: SetupSpec, ndim: 1 | 2 | 3): { potential: PotentialFn | null; face: FaceFn | null } {
  const { units, G } = scales(spec);
  const box = boxOf(spec);
  const needsEos = hasWhiteDwarf(spec);
  const bodies = buildBodies(spec, { G, dx: 0, ndim, box, eos: needsEos ? specEos(spec, units) : undefined });
  const fctx: FlowContext = { spec, box, ndim, G, units, species: speciesOf(spec) };
  const pots: PotentialFn[] = [];
  const faces: FaceFn[] = [];
  for (const st of bodies.stars) {
    const A = starPotential(st, bodies.binary, G);
    if (A) pots.push(A);
  }
  // The finest grid the document names: a thin disk's loops follow its gas, whose height is
  // floored at two of its cells.
  const nGrid = (spec.domain?.n ?? 0) * 2 ** (spec.domain?.amr ?? 0);
  for (const d of disksOf(spec, bodies, G, nGrid, ndim)) {
    const loop = d.loop;
    if (loop)
      pots.push((x, y, z) => {
        const R = Math.hypot(x, y);
        if (R < 1e-9) return [0, 0, 0];
        const a = loop(R, z);
        return [(-a * y) / R, (a * x) / R, 0];
      });
  }
  for (const f of flowsOf(spec)) {
    if (f.def.potential) pots.push(f.def.potential(fctx, f.values));
    if (f.def.face) faces.push(f.def.face(fctx, f.values));
  }
  for (const p of spec.parts ?? []) {
    if (p.kind !== 'field') continue;
    const b = p.b ?? [0, 0, 0];
    const up = ndim - 1;
    const strength = p.up;
    faces.push(strength !== undefined ? (axis) => (axis === up ? strength : 0) : (axis) => b[axis]);
  }
  const sum = <T extends unknown[]>(fs: ((...a: T) => number)[]) => (fs.length === 1 ? fs[0] : (...a: T) => fs.reduce((s, f) => s + f(...a), 0));
  return {
    potential: pots.length === 0 ? null : pots.length === 1 ? pots[0] : (x, y, z) => pots.reduce<[number, number, number]>((s, A) => { const a = A(x, y, z); return [s[0] + a[0], s[1] + a[1], s[2] + a[2]]; }, [0, 0, 0]),
    face: faces.length === 0 ? null : sum(faces),
  };
}

/** Which kinds of field source a setup has, without building anything. */
function fieldKinds(spec: SetupSpec): { potential: boolean; face: boolean } {
  let potential = false;
  let face = false;
  for (const p of spec.parts ?? []) {
    if (p.kind === 'star' && p.field) potential = true;
    if (p.kind === 'disk' && p.loops) potential = true;
    if (p.kind === 'field') face = true;
    if (p.kind === 'flow') {
      const { def } = flowValues(p);
      if (def.potential) potential = true;
      if (def.face) face = true;
    }
  }
  return { potential, face };
}

/** A featured parameter as the side bar shows it. */
function problemParam(spec: SetupSpec, f: Featured): ProblemParam {
  const path = featuredPaths(f)[0];
  const raw = getPath(spec, path);
  const value = typeof raw === 'boolean' ? (raw ? 1 : 0) : typeof raw === 'number' ? raw : 0;
  const id = featuredId(f);
  const leaf = path.split('.').pop()!;
  const p: ProblemParam = { id, label: f.label ?? id, value, min: f.min ?? -Infinity, max: f.max ?? Infinity };
  if (f.tip !== undefined) p.title = f.tip;
  if (f.step !== undefined) p.step = f.step;
  if (f.factor !== undefined) p.factor = f.factor;
  // A point mass's softening and sink are taken up by the run where the masses are now.
  if (/^parts\.\d+\.(soft|sink|sinkRate|onOrbit|withGas)$/.test(path) && (getPath(spec, path.replace(/\.\w+$/, '.kind')) === 'mass')) p.live = true;
  // A value of the units only sets the physical scale.
  if (path.startsWith('domain.units.') && leaf === 'value') p.scale = true;
  if (f.unit) {
    const times = f.unit.times;
    p.unit = { label: f.unit.label, factor: (v) => v[times] };
  }
  if (f.unitChoices) p.unitChoices = f.unitChoices;
  if (f.control) p.kind = f.control;
  if (f.place) p.place = f.place;
  if (f.dims) p.dims = f.dims;
  return p;
}

/**
 * What a D-dimensional box's initial state is built from: the background density and pressure,
 * the sound speed there (of a barotropic gas, sqrt(gamma K rho^(gamma - 1)); of an ideal one,
 * sqrt(gamma p / rho)), the box.
 */
function hyperContext(spec: SetupSpec): { rho0: number; p0: number; cs: number; box: number; v0: readonly number[]; g: readonly number[] } {
  const rho0 = spec.background?.rho ?? 1;
  const p0 = spec.background?.p ?? 1;
  const e = spec.physics?.eosParams ?? {};
  const v0 = spec.background?.v ?? [0, 0, 0];
  // The uniform field (physics.gext, and G down with gravity 'constant'): down is -z past two
  // dimensions, -y in two (sim.ts uniformField).
  const D = spec.domain?.hyper?.dims ?? 3;
  const down = Math.min(D, 3) - 1;
  const gx = spec.physics?.gext;
  const g = Array.isArray(gx) ? [...gx] : [0, 0, 0];
  if (gx && !Array.isArray(gx)) g[down] -= gx.down;
  if (spec.physics?.gravity === 'constant') g[down] -= typeof spec.physics.G === 'number' ? spec.physics.G : 1;
  const base = { rho0, p0, box: boxOf(spec), v0, g };
  if ((spec.physics?.eos ?? 'ideal') === 'ideal') {
    const gamma = e.gamma ?? 5 / 3;
    return { ...base, cs: Math.sqrt((gamma * p0) / rho0) };
  }
  const gamma = e.gamma ?? 1;
  const K = e.K ?? 1;
  return { ...base, cs: Math.sqrt(gamma * K * rho0 ** (gamma - 1)) };
}

/** Compile a setup. The document must be whole: `extends` resolved (setup/codec.ts). */
export function compileSetup(input: SetupSpec): Compiled {
  // A wind tunnel sets the box's faces, the gas and the background (parts/tunnel.ts).
  const spec = expandTunnel(input);
  const d = spec.domain ?? {};
  const ph = spec.physics ?? {};
  const mesh = spec.mesh ?? {};
  const run = spec.run ?? {};
  const parts = spec.parts ?? [];
  const ids = partIds(parts);
  if (new Set(ids).size !== ids.length) throw new Error('two parts have the same id');
  // A formula that does not parse is found here, not at the first cell.
  parts.forEach((p, i) => {
    if (p.kind !== 'disk') return;
    try {
      checkDiskFormulas(p);
    } catch (e) {
      throw new Error(`${ids[i]}: ${(e as Error).message}`);
    }
  });
  const feats = paramFeatures(spec);
  const base = scales(spec);

  // The setup with a run's parameter values, kept for the last few sets asked for: init, the
  // masses and the field all ask with the same ones.
  const memo = new Map<string, SetupSpec>();
  const at = (params: Record<string, number> | undefined): SetupSpec => {
    if (!feats.length || !params) return spec;
    const key = feats.map((f) => params[featuredId(f)]).join('/');
    let s = memo.get(key);
    if (!s) {
      if (memo.size > 8) memo.clear();
      memo.set(key, (s = withParams(spec, params)));
    }
    return s;
  };

  const all = (b: number): Bc3 => [b, b, b];
  const flows = flowsOf(spec);
  const kinds = fieldKinds(spec);
  // (A star's core is a point mass too: parts/bodies.ts.)
  const hasMasses = parts.some((p) => p.kind === 'mass' || (p.kind === 'star' && p.core));
  const hasStars = parts.some(settles);
  const debris = parts.some((p) => p.kind === 'orbit' && p.debris);
  const corotating = parts.some((p) => p.kind === 'orbit' && p.type === 'binary' && p.corotating && !p.ecc);
  const unitsFollow = !!d.units && (unitsFollowParts(d.units) || feats.some((f) => featuredPaths(f).some((p) => p.startsWith('domain.units.'))));
  const boxFeature = feats.find((f) => featuredPaths(f).includes('domain.box'));
  const burnFlow = flows.find((f) => f.def.burn);
  const quantumFlow = flows.find((f) => f.def.quantum);
  const heatFlow = flows.find((f) => f.def.heat);
  const flowCtx = (s: SetupSpec, ndim: 1 | 2 | 3): FlowContext => ({ spec: s, box: boxOf(s), ndim, ...scales(s), species: speciesOf(s) });

  // The damping zone is the first disk's that has one, as the setup opens.
  let damping: Problem['damping'];
  if (parts.some((p) => p.kind === 'disk' && p.damp)) {
    const bodies = buildBodies(spec, { G: base.G, dx: 0, ndim: 3, box: boxOf(spec) });
    damping = disksOf(spec, bodies, base.G, 0, 3).find((k) => k.damping)?.damping ?? undefined;
  }
  // A tunnel's sponge (it excludes a disk's damping zone).
  const tunnel = tunnelOf(spec);
  if (tunnel) damping = tunnelDamping(tunnel, boxOf(spec), d.ndim === 3 ? 3 : 2) ?? damping;
  // A flow's own (its exact solution on the open faces); the shader decides where by position.
  for (const f of flows) if (f.def.damping) damping = f.def.damping(flowCtx(spec, d.ndim ?? 3), f.values as never) ?? damping;

  // The field is built once for each parameters and dimensions, not on every call: the adaptive
  // mesh asks for it once per block (mhd/amr_mhd.ts blockFaces), and building it (the stars, a
  // cloud's random field summed on its lattice: 0.3 s) for each of hundreds of blocks held loads
  // at their initial conditions for minutes (random test seeds 20342 and 20381).
  let fieldKey: string | undefined;
  let field: ReturnType<typeof fieldOf> | undefined;
  const fieldFor = (params: Record<string, number>, ndim: 1 | 2 | 3) => {
    const key = `${ndim} ${JSON.stringify(params)}`;
    if (key !== fieldKey) [fieldKey, field] = [key, fieldOf(at(params), ndim)];
    return field!;
  };
  const mhd: MhdSpec | undefined =
    kinds.potential || kinds.face
      ? {
          ...(kinds.potential ? { potential: (params: Record<string, number>, ndim: 1 | 2 | 3) => fieldFor(params, ndim).potential! } : {}),
          ...(kinds.face ? { face: (params: Record<string, number>, ndim: 1 | 2 | 3) => fieldFor(params, ndim).face! } : {}),
        }
      : undefined;

  const grid = d.ndim !== undefined || d.n !== undefined || d.amr !== undefined ? { ...(d.ndim !== undefined ? { ndim: d.ndim } : {}), ...(d.n !== undefined ? { n: d.n } : {}), ...(d.amr !== undefined ? { amr: d.amr } : {}) } : undefined;
  const gext = ph.gext;
  const burn = ph.burn;
  const fl = ph.fluff;
  const sd = ph.startDamping;

  const cosmology = cosmologyOfSetup(spec);
  const obstacles = parts.filter((p): p is ObstaclePart => p.kind === 'obstacle');
  const optional: Partial<Problem> = {
    bodies: obstacles.length ? obstacles.map((p, i) => ({ id: p.id ?? `obstacle ${i + 1}`, center: bodyCenter(p.shape) })) : undefined,
    moving: movingOf(obstacles),
    surfaces: obstacles.length
      ? (n: number, ndim: 1 | 2 | 3, lo: readonly number[], params?: Record<string, number>) => {
          const s = at(params);
          const obs = (s.parts ?? []).filter((p): p is ObstaclePart => p.kind === 'obstacle');
          return bodySurfaces(obs, { box: boxOf(s), n, ndim, lo, tEnd: s.run?.tEnd ?? Infinity });
        }
      : undefined,
    obstacleDistances: obstacles.length
      ? (n: number, ndim: 1 | 2 | 3, params?: Record<string, number>) => {
          const s = at(params);
          return obstacleDistances((s.parts ?? []).filter((p): p is ObstaclePart => p.kind === 'obstacle'), { box: boxOf(s), n, ndim });
        }
      : undefined,
    // A tunnel's force coefficients: over the stream's dynamic pressure and the first obstacle's
    // shadow, with the featured values in force (a wind's speed, a rotor's).
    forceRef: tunnel
      ? (ndim: 1 | 2 | 3, n: number, params?: Record<string, number>) => {
          const s = at(params);
          const t = tunnelOf(s) ?? tunnel;
          const obs = (s.parts ?? []).filter((p): p is ObstaclePart => p.kind === 'obstacle');
          const a = tunnelParams(t, ndim).a;
          const ctx = { box: boxOf(s), n, ndim };
          return tunnelForceRef(t, ndim, obs.length ? shadowOf(obs[0].shape, a, ctx) : undefined, obs.length ? reachOf(obs[0].shape, a, ctx) : undefined);
        }
      : undefined,
    units: base.units === undefined ? undefined : unitsFollow ? (params: Record<string, number>) => scales(at(params)).units! : base.units,
    composition: namedComposition(ph.composition),
    species: speciesOf(spec),
    speciesGamma: ph.speciesGamma,
    boxParam: boxFeature ? featuredId(boxFeature) : undefined,
    checkpointDt: run.checkpointDt,
    tDyn: run.tDyn,
    rhoFloor: ph.floors?.rho,
    pFloor: ph.floors?.p,
    jeansFloor: ph.jeansFloor,
    jeansCells: ph.jeansCells,
    galaxy: galaxyStatic(spec, base.G),
    ...starsOf(spec),
    // (Room for the live stars as well as the stars the gas makes.)
    ...(liveCount(spec) > 0 ? { particleCapacity: liveCount(spec) + (starsOf(spec).particleCapacity ?? 0) } : {}),
    // On only with `on`, as the option table has it (default off) and the check reads it: a
    // `sinks` of settings alone made sinks the check had not asked self-gravity for (random test
    // seed 20153).
    sinks: ph.sinks?.on === true ? { density: ph.sinks.density, radiusCells: ph.sinks.radius, max: ph.sinks.max, ...sinkLight(spec) } : undefined,
    supports2d: d.supports2d,
    supports1d: d.supports1d,
    symmetry: d.symmetric ? { axes: mirrorAxes(d.symmetric), mhd: d.symmetricField ?? false } : undefined,
    geometry: d.geometry === 'cylindrical' || d.geometry === 'spherical' ? d.geometry : undefined,
    // A box of any number of dimensions (src/hyper/sim_n.ts), at the background's density and the
    // barotropic sound speed there.
    hyper: d.hyper ? hyperOfSetup(d.hyper, hyperContext(spec)) : undefined,
    sphere: d.geometry === 'spherical' ? { rMin: d.rMin ?? 0.01, log: d.logR ?? false, thetaCut: ((d.thetaCut ?? 10) * Math.PI) / 180 } : undefined,
    bc2d: d.bc2d,
    wallVelocity: d.wallVelocity ? { ...d.wallVelocity } : undefined,
    fluff: fl ? { rho: fl.rho ?? 0, u: fl.u ?? 0, v: fl.v ?? 0, ...(fl.va !== undefined ? { va: fl.va } : {}) } : undefined,
    startDamping: sd ? { rate: sd.rate ?? 0, time: sd.time ?? 0 } : undefined,
    params: feats.length ? feats.map((f) => problemParam(spec, f)) : undefined,
    masses: hasMasses
      ? (params, G, dx, ndim): PointMass[] => {
          const s = at(params);
          return buildBodies(s, { G, dx, ndim, box: boxOf(s), eos: hasWhiteDwarf(s) ? specEos(s, scales(s).units) : undefined }).masses;
        }
      : undefined,
    // Light particles (setup/parts/cluster.ts), and a galaxy's live stars (setup/parts/live_galaxy.ts).
    particles: parts.some((p) => p.kind === 'cluster') || liveCount(spec) > 0
      ? (params, ctx) => {
          const s = at(params);
          const clusters = (s.parts ?? []).filter((p): p is ClusterPart => p.kind === 'cluster');
          const sets = [clusters.length ? buildClusters(clusters, { G: ctx.G, ndim: ctx.ndim }) : null, buildLiveGalaxy(s, ctx.G, ctx.ndim)].filter((d): d is ParticleData => !!d && d.pos.length > 0);
          return sets.length === 1 ? sets[0] : joinParticles(sets);
        }
      : undefined,
    grid,
    debris: debris
      ? (params, G) => {
          const s = at(params);
          return buildBodies(s, { G, dx: 0, ndim: 3, box: boxOf(s), eos: hasWhiteDwarf(s) ? specEos(s, scales(s).units) : undefined }).debris!;
        }
      : undefined,
    refineMasses: mesh.refineMasses,
    frame: ph.frame === 'gas' || ph.frame === 'masses' ? ph.frame : undefined,
    cosmology: cosmology ?? undefined,
    shear: ph.shear ? { omega: ph.shear.omega ?? 1, q: ph.shear.q ?? 1.5, stratified: ph.shear.stratified ?? false } : undefined,
    rotation: corotating
      ? (params) => {
          // The frame turning with a binary (OrbitPart.corotating): at its angular velocity about z.
          const s = at(params);
          const bodies = buildBodies(s, { G: scales(s).G, dx: 0, ndim: 3, box: boxOf(s), eos: hasWhiteDwarf(s) ? specEos(s, scales(s).units) : undefined });
          const b = bodies.binary;
          // (A parameter may turn the frame off: the run is then inertial.)
          const w = b?.corotating ? b.omega : 0;
          // It follows the axis of the mass's quadrupole: the stars' gas (denser than where they
          // end, so that a stream, a disk or an outflow does not turn it) and the point masses.
          // Released after a merger, it comes to rest instead once that mass stops looking like a binary.
          const track = b?.corotating && b.track ? { rhoMin: bodies.stars.length ? ambient(s, bodies).cut : NO_GAS, ...(b.release ? { release: true } : {}) } : undefined;
          return { omega: [0, 0, w], centrifugal: true, ...(track ? { track } : {}) };
        }
      : ph.rotation?.omega && ph.rotation.omega.some((w) => w !== 0)
        ? () => ({ omega: [...ph.rotation!.omega!] as [number, number, number], centrifugal: ph.rotation!.centrifugal ?? true })
        : undefined,
    refineRho: mesh.refineRho,
    refineDense: mesh.refineDense,
    refineZones: mesh.zones?.length ? (params) => zonesOfSetup(at(params)) : undefined,
    cooling: ph.cooling,
    coolParams: ph.coolParams,
    radiation: ph.radiation,
    opacity: ph.opacity,
    opacityParams: ph.opacityParams,
    radC: ph.radC,
    radChat: ph.radChat,
    burn: burnFlow
      ? (params) => burnFlow.def.burn!(flowCtx(at(params), 3), flowValues(at(params).parts!.find((p) => p.kind === 'flow' && p.name === burnFlow.part.name) as FlowPart).values)
      : burn
        ? (params): AnyBurnSpec => {
            const b = at(params).physics!.burn!;
            return 'network' in b ? { network: b.network, inShocks: !!b.inShocks, limiter: b.limiter ?? 0, ...(b.switchAt !== undefined ? { switchAt: b.switchAt } : {}), ...(b.batched !== undefined ? { batched: b.batched } : {}), ...(b.tables !== undefined ? { tables: b.tables } : {}) } : { fuel: b.fuel, ash: b.ash, q: b.q, ea: b.ea, k: b.k, inShocks: b.inShocks ?? true };
          }
        : undefined,
    // Fuzzy dark matter: the flow's wavefunction, with the run's parameter values (fdm/fdm_run.ts).
    quantum: quantumFlow
      ? (() => {
          const of = (params: Record<string, number>) =>
            quantumFlow.def.quantum!(flowCtx(at(params), 3), flowValues(at(params).parts!.find((p) => p.kind === 'flow' && p.name === quantumFlow.part.name) as FlowPart).values as never);
          return { mPerHbar: (params: Record<string, number>) => of(params).mPerHbar, psi: (_n: number, params: Record<string, number>) => of(params).psi };
        })()
      : undefined,
    damping,
    viscosity: ph.viscosity,
    conductivity: ph.conductivity,
    resistivity: ph.resistivity,
    driving: ph.driving ? { ...ph.driving } : undefined,
    gext: gext === undefined ? undefined : Array.isArray(gext) ? () => [...gext] as [number, number, number] : (ndim) => [0, 1, 2].map((a) => (a === ndim - 1 ? -gext.down : 0)) as [number, number, number],
    settle: hasStars ? (params, eos) => settlingOfSetup(at(params), eos) : undefined,
    heat: heatFlow
      ? (params, eos) => {
          const s = at(params);
          const sc = scales(s);
          const bodies = buildBodies(s, { G: sc.G, dx: 0, ndim: 3, box: boxOf(s), eos });
          const f = flowsOf(s).find((k) => k.def.heat)!;
          return f.def.heat!({ spec: s, box: boxOf(s), ndim: 3, ...sc, species: speciesOf(s), n: 0, eos, bodies }, f.values);
        }
      : undefined,
    startPaused: run.startPaused,
    toolScale: ph.toolScale,
    view: spec.view,
    mhd,
    disk: parts.some((p) => p.kind === 'disk' && p.stresses) ? true : undefined,
  };

  const problem: Problem = {
    id: spec.id ?? 'custom',
    label: spec.name ?? 'Custom setup',
    blurb: spec.blurb ?? '',
    about: spec.about,
    eos: ph.eos ?? 'ideal',
    eosParams: { ...ph.eosParams },
    // (A box of more dimensions than three is periodic: src/hyper/shape.ts.)
    bcLo: d.bc?.lo ?? all(d.hyper ? PERIODIC : OUTFLOW),
    bcHi: d.bc?.hi ?? all(d.hyper ? PERIODIC : OUTFLOW),
    gravity: ph.gravity ?? 'off',
    G: base.G,
    // (A spherical run's box is its radial extent: from the inner radius to the box side.)
    box: d.geometry === 'spherical' ? boxOf(spec) - (d.rMin ?? 0.01) : boxOf(spec),
    tEnd: cosmology && ph.cosmology?.zEnd !== undefined ? timeAtRedshift(cosmology, ph.cosmology.zEnd) : (run.tEnd ?? Infinity),
    init: (n, eos, ndim, params, levels) => {
      const f = initOf(at(params), n, eos, ndim, levels);
      if (d.geometry !== 'spherical') return f;
      // A 3D spherical run's cells are at (r, theta, phi) (docs/numerics.md): the setup's
      // Cartesian (x, y, z), its velocities turned to (v_r, v_theta, v_phi).
      if (ndim === 3)
        return (r, th, ph) => {
          const st = Math.sin(th);
          const ct = Math.cos(th);
          const sp = Math.sin(ph);
          const cp = Math.cos(ph);
          const w = f(r * st * cp, r * st * sp, r * ct);
          const vr = (w.vx * cp + w.vy * sp) * st + w.vz * ct;
          const vt = (w.vx * cp + w.vy * sp) * ct - w.vz * st;
          return { ...w, vx: vr, vy: vt, vz: w.vy * cp - w.vx * sp };
        };
      // A spherical run's cells are at (r, theta): the setup's (R, z) and velocities in (v_R, v_z, v_phi).
      return (r, th) => {
        const sn = Math.sin(th);
        const cs = Math.cos(th);
        const w = f(r * sn, r * cs, 0);
        return { ...w, vx: w.vx * sn + w.vy * cs, vy: w.vx * cs - w.vy * sn };
      };
    },
    setup: input,
  };
  // Only what the setup gives: an absent key is the Problem's own default (sim.ts configFor).
  if (d.globe) {
    // A globe's gas is its layer of fluid, whatever the document says: p = g h^2 / 2. The page's box
    // is the map, 2 pi radii around.
    const { units, dye, ground } = globeFlow(d.globe);
    const flow = (params: Record<string, number>) => globeFlow(at(params).domain!.globe!);
    problem.globe = { space: spaceOf(d.globe), radius: units.radius, omega: units.omega, g: units.g, init: (params) => flow(params).init, ground: ground && ((params) => flow(params).ground!), forcing: (params) => flow(params).forcing, dye: dye && ((params) => flow(params).dye!), zoom: (params) => globeZoomOf(at(params).domain!.globe!) };
    // Air in many layers has its own state and solver (src/sphere/air_run.ts).
    if (airLayers(d.globe)) problem.globe = { ...problem.globe, forcing: undefined, dye: undefined, ground: undefined, layers: airLayers(d.globe), moist: moistAir(d.globe), vertical: risingAir(d.globe), clouds: cloudyAir(d.globe), air: (params) => airFlow(at(params).domain!.globe!) };
    if (d.globe.flow === 'forecast') problem.globe.forecast = (params) => forecastOf(at(params).domain!.globe!);
    problem.eos = 'barotropic';
    problem.eosParams = { gamma: 2, K: units.g / 2 };
    problem.bcLo = problem.bcHi = all(PERIODIC);
    problem.box = 2 * Math.PI * units.radius;
    optional.supports2d = true;
  }
  for (const [k, v] of Object.entries(optional)) if (v !== undefined) (problem as unknown as Record<string, unknown>)[k] = v;

  const overrides: Partial<SimConfig> = {};
  // Per-block timesteps, where the document says nothing: automatic (on wherever available).
  overrides.timeBins = TIME_BINS_AUTO;
  const over =<K extends keyof SimConfig>(k: K, v: SimConfig[K] | undefined) => {
    if (v !== undefined) overrides[k] = v;
  };
  over('riemann', ph.riemann);
  over('limiter', ph.limiter);
  over('cfl', ph.cfl);
  over('pressure', ph.pressure);
  over('reference', ph.reference);
  over('relativity', ph.relativity);
  // (General relativity's hole: the document's spin is a / M; 0 for either held radius means its default.)
  if (ph.relativity === 'general') over('metric', { mass: ph.metric?.mass ?? 1, spin: (ph.metric?.spin ?? 0) * (ph.metric?.mass ?? 1), pos: ph.metric?.pos, excise: ph.metric?.excise || undefined, outer: ph.metric?.outer || undefined });
  // An evolving metric with a star (parts/tov.ts): the gas on the metric the star starts with,
  // which is evolved beside it on the same grid (gr/coupled.ts), a quarter of a cell a step.
  const stars = parts.filter((p): p is TovPart => p.kind === 'tov');
  const star = stars[0];
  if (ph.metric?.evolve && star) {
    const gamma = ph.eosParams?.gamma ?? defaultEosParams().gamma;
    const t = tovSetup(stars, gamma);
    over('relativity', 'general');
    const blocks = (spec.domain?.amr ?? 0) > 0;
    const K = star.K ?? TOV_DEFAULTS.K;
    // (On refined blocks: the air about the star held at rest, as in the test nr-star-blocks.)
    over('metric', {
      mass: 0, pos: t.pos, stored: t.field, evolving: true, lapseFloor: 0.1, together: { data: t.data, gamma, courant: 0.25, velocity: t.velocity, keep: t.radius, track: t.track || undefined, prepare: t.prepare },
      ...(blocks ? { air: { rho: t.air, p: K * t.air ** gamma, under: 100 * t.air } } : {}),
    });
    const pr = problem as unknown as Record<string, unknown>;
    pr.rhoFloor ??= t.rhoFloor;
    pr.pFloor ??= t.pFloor;
    if (blocks) {
      // Only the dense gas asks for refinement, and all of it is at the finest: the star, wherever it is.
      const dense = 1e-3 * Math.min(...stars.map((q) => q.rhoC ?? TOV_DEFAULTS.rhoC));
      pr.refineRho ??= dense;
      pr.refineDense ??= dense;
      over('refineHi', 2);
      over('refineLo', 1);
    }
  } else if (ph.metric?.evolve) {
    // Black holes in vacuum (gr/metric_run.ts). The gas of the box drawn is not stepped.
    const holes = parts.filter((p): p is PuncturePart => p.kind === 'puncture').map((p) => ({ m: p.mass ?? 1, at: p.pos ?? [0, 0, 0], p: p.momentum ?? [0, 0, 0], s: p.spin ?? [0, 0, 0] }));
    over('spacetime', { holes, extent: ph.metric.extent ?? 192, levels: ph.metric.levels ?? 7, zone: ph.metric.zone ?? 48, half: ph.metric.half ?? 'auto' });
  }
  over('isentropicRecon', ph.isentropicRecon);
  over('cutCells', ph.cutCells);
  // ('auto' leaves it to the equation of state: primStored in sim.ts.)
  over('storedPrims', ph.storedPrims === 'on' ? true : ph.storedPrims === 'off' ? false : undefined);
  over('pressureCycles', ph.pressureCycles);
  over('pressureTol', ph.pressureTol);
  over('acousticCfl', ph.acousticCfl);
  over('vcycles', ph.vcycles);
  over('gravEnergyFlux', ph.gravEnergyFlux);
  over('levelsInOrder', ph.levelsInOrder);
  over('refineHi', mesh.refineHi);
  over('refineLo', mesh.refineLo);
  over('refineRad', mesh.refineRad);
  over('timeBins', mesh.timeBins);
  // (A star with its metric: every block on the one step the metric takes.)
  if (ph.metric?.evolve && star) overrides.timeBins = 0;
  over('jeansRefine', mesh.jeansRefine);
  over('radLocalC', ph.radLocalC);
  over('radSolver', ph.radSolver);
  over('radSweeps', ph.radSweeps);
  over('symmetry', d.mirror ? mirrorAxes(d.mirror) : undefined);
  return { spec: input, problem, overrides };
}

const compiledOnce = new WeakMap<SetupSpec, Compiled>();
/** A setup compiled, once per document: the same object each time it is asked for. */
export function compiledFrom(spec: SetupSpec): Compiled {
  let c = compiledOnce.get(spec);
  if (!c) compiledOnce.set(spec, (c = compileSetup(spec)));
  return c;
}

/**
 * The obstacles that move (plans/wind-tunnel.md 6.1): those with a motion, or below one that has
 * one, each with its body's mark and its parent's place in the list. Undefined if none moves.
 */
function movingOf(obstacles: ObstaclePart[]): MovingBody[] | undefined {
  const byId = new Map(obstacles.map((p, i) => [p.id ?? `obstacle ${i + 1}`, i]));
  const parentOf = (i: number) => (obstacles[i].parent !== undefined ? (byId.get(obstacles[i].parent!) ?? -1) : -1);
  const moves = (i: number): boolean => {
    for (let k = i, guard = 0; k >= 0 && guard <= obstacles.length; k = parentOf(k), guard++) if (obstacles[k].motion) return true;
    return false;
  };
  const list = obstacles.map((_, i) => i).filter(moves);
  if (!list.length) return undefined;
  // A parent that does not move is no part of the chain.
  const place = (i: number): number => {
    for (let k = parentOf(i), guard = 0; k >= 0 && guard <= obstacles.length; k = parentOf(k), guard++) if (list.includes(k)) return list.indexOf(k);
    return -1;
  };
  return list.map((i) => ({ mark: 1 + Math.min(i, MAX_BODIES - 1), shape: obstacles[i].shape, motion: obstacles[i].motion, parent: place(i) }));
}
