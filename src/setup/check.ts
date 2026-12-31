// What is wrong with a setup, as the dialog's issues list shows it: the rules of the option table
// (options.ts ruleIssues) and the checks on values a list of options cannot express, each a plain
// sentence with the path of the part or option it is about. Free of the DOM, and it never throws:
// a document that cannot even be built is itself an issue.
import { zoneOf } from './zones';
import { tunnelParams } from './parts/tunnel';
import { shadowOf } from './parts/region';
import { extensionOf } from '../geometry';
import { hasMeshFile, placeMesh, type MeshShape } from '../geometry/store';
import { defaultEosParams, makeEos, physicalEosParams, type Eos } from '../eos/eos';
import type { PointMass } from '../problems/types';
import { COMPOSITIONS, composition, type Composition } from '../units/composition';
import { codeG, type UnitSystem } from '../units/units';
import { compileSetup, setupScales } from './compile';
import { FACTS, OPTIONS, PART_OPTIONS, ruleIssues, worksOnGlobe, type Issue, type Option } from './options';
import { buildBodies, partIds, type Bodies, type BuiltStar } from './parts/bodies';
import { FLOWS, flowValues } from './parts/flow';
import { NET_SPECIES } from '../burn/network';
import { eggleton } from '../problems/roche';
import { ANEOS_MATERIALS } from '../eos/aneos';
import { speciesMaterials, speciesNuclides } from '../species/mixture';
import type { DiskPart, OrbitPart, Part, SetupSpec } from './spec';
import { getPath } from './spec';
import { GLOBE_RES } from '../sphere/shape';
import { AIR_CONTRAST, airLayers, flowStart, reliefOf } from '../sphere/flows';
import { cycleOf } from '../sphere/gfs';
import { HIGHEST } from '../sphere/terrain';
import { unitSystem } from './units';
import { configFor, metricOf } from '../sim';
import { metricAt } from '../reference/gr_metric';
import { domainHi, domainLo } from '../domain';
import { sphSetup } from '../spherical';

export interface CheckEnv {
  /** GPU memory the document's grid needs and what the page may take, in bytes (SetupHost.memory) */
  memory?: { need: number; budget: number } | null;
  /** What the simulators would refuse in it as the page loads it (sim.ts refusal): an error, since it would not load */
  refusal?: string | null;
  /**
   * Whether to build the initial state of a setup with a flow to see if all its gas is under the
   * density floor (the random tests' generator). Building it takes up to seconds for some setups
   * (a galaxy's, a mesh's), too long for the page's check on every edit.
   */
  sampleFloor?: boolean;
}

/** A setup's bodies as far as they can be built from the document alone. */
export interface BuiltSetup {
  G: number;
  box: number;
  ndim: 1 | 2 | 3;
  /** cell size of the document's grid; 0 where it names no resolution */
  dx: number;
  /** the id each part goes by */
  ids: string[];
  /** stars and point masses, placed by the orbits that could be followed; null if none could be built */
  bodies: Bodies | null;
  /** parts left out of `bodies`, by their place: orbits that name what is not there, stars that need more than the document gives */
  skipped: number[];
  /** why the last attempt failed, where parts were left out for it */
  error?: string;
}

const partsOf = (spec: SetupSpec): Part[] => spec.parts ?? [];
const message = (e: unknown): string => (e instanceof Error ? e.message : String(e));

/** G as the compiler has it, without the units that follow a part (those need the bodies first). */
function gravConst(spec: SetupSpec, units: UnitSystem | undefined): number {
  const g = spec.physics?.G;
  if (typeof g === 'number') return g;
  if (g === 'units' && units) return codeG(units);
  return 1;
}

/** The setup's units where they stand on their own (not on a part's mass or radius). */
function plainUnits(spec: SetupSpec): UnitSystem | undefined {
  const u = spec.domain?.units;
  if (!u) return undefined;
  try {
    return unitSystem(u, () => {
      throw new Error('follows a part');
    });
  } catch {
    return undefined;
  }
}

/** The equation of state the setup opens with, for a white dwarf's structure; undefined if it cannot be made. */
function eosOf(spec: SetupSpec, units: UnitSystem | undefined): Eos | undefined {
  try {
    const ph = spec.physics ?? {};
    const c = ph.composition;
    let comp: Composition | undefined;
    if (typeof c === 'string') comp = (COMPOSITIONS as Record<string, Composition>)[c];
    else if (c) comp = composition(c.name, c.X, c.ionization ?? 'full');
    return makeEos(ph.eos ?? 'ideal', { ...defaultEosParams(), ...physicalEosParams(units, comp), ...ph.eosParams });
  } catch {
    return undefined;
  }
}

/** What an orbit's two bodies may be, by its type. */
const ORBIT_KINDS: Record<OrbitPart['type'], [Part['kind'][], Part['kind'][]]> = {
  binary: [['mass', 'star'], ['mass', 'star']],
  flyby: [['star'], ['mass']],
  collision: [['star'], ['star']],
};
const KIND_NAMES: Partial<Record<Part['kind'], string>> = { mass: 'a point mass', star: 'a star' };

/** What is wrong with an orbit's two names (empty: nothing). */
function orbitFaults(o: OrbitPart, parts: Part[], ids: string[]): string[] {
  const out: string[] = [];
  const want = ORBIT_KINDS[o.type] ?? ORBIT_KINDS.binary;
  const of = Array.isArray(o.of) ? o.of : [];
  for (let k = 0; k < 2; k++) {
    const id = of[k];
    const which = k === 0 ? 'first' : 'second';
    if (!id) {
      out.push(`its ${which} body is not chosen`);
      continue;
    }
    const at = ids.indexOf(id);
    if (at < 0) out.push(`it names "${id}", which is not there`);
    else if (!want[k].includes(parts[at].kind)) out.push(`its ${which} body must be ${want[k].map((w) => KIND_NAMES[w]).join(' or ')} for this kind of orbit, and "${id}" is ${KIND_NAMES[parts[at].kind] ?? `a ${parts[at].kind}`}`);
  }
  if (of[0] && of[0] === of[1]) out.push('it names the same body twice');
  if (o.type === 'binary' && o.fill !== undefined && of[0] && parts[ids.indexOf(of[0])]?.kind !== 'star') out.push('its fill is of its first body, which must be a star');
  return out;
}

/** What is wrong with a binary's other fields: a frame that cannot turn with it, a tilt its stars cannot take. */
function binaryIssues(spec: SetupSpec, parts: Part[], ids: string[], label: (i: number) => string, out: Issue[]) {
  const binaries = parts.flatMap((p, i) => (p.kind === 'orbit' && p.type === 'binary' ? [{ o: p, i }] : []));
  const withStar = (o: OrbitPart) => (o.of ?? []).some((id) => parts[ids.indexOf(id)]?.kind === 'star');
  const framed = binaries.filter(({ o }) => !o.ecc && (o.corotating || withStar(o)));
  if (framed.length > 1) out.push({ level: 'error', path: `parts.${framed[1].i}`, text: `${label(framed[1].i)}: only one circular binary may hold stars or turn the frame, and ${label(framed[0].i)} already does` });
  for (const { o, i } of binaries) {
    if (o.corotating && o.ecc) out.push({ level: 'error', path: `parts.${i}.corotating`, text: `${label(i)}: only a circular orbit has a frame that turns with it (its eccentricity is ${fmt(o.ecc)})` });
    if (o.corotating && spec.physics?.rotation?.omega?.some((w) => w !== 0)) out.push({ level: 'error', path: `parts.${i}.corotating`, text: `${label(i)}: it turns the frame with the orbit, and the setup has a rotating frame of its own. Clear one` });
    if (o.corotating && parts.some((p) => p.kind === 'disk')) out.push({ level: 'error', path: `parts.${i}.corotating`, text: `${label(i)}: a disk is set up moving in an inertial frame, not in one turning with the binary` });
    if (o.track && !o.corotating) out.push({ level: 'warning', path: `parts.${i}.track`, text: `${label(i)}: it follows the orbit only in the corotating frame, which it does not turn` });
    if (o.release && !o.track) out.push({ level: 'warning', path: `parts.${i}.release`, text: `${label(i)}: only a frame that follows the orbit is released after a merger, and it does not follow it` });
    if (withStar(o) && (o.incl ?? 0) !== 0) out.push({ level: 'error', path: `parts.${i}.incl`, text: `${label(i)}: a binary with a star orbits in the x-y plane (its inclination must be 0)` });
    if (o.q !== undefined && (o.of ?? []).every((id) => parts[ids.indexOf(id)]?.kind === 'star')) out.push({ level: 'warning', path: `parts.${i}.q`, text: `${label(i)}: the mass ratio of two stars is their masses’: q is not used` });
  }
}

/** How full a binary's stars are of their Roche lobes (Eggleton 1983): above 1 one pours gas onto its companion from the start. */
/** Refinement zones (mesh.zones): one that cannot be placed, and zones on a grid that does not refine. */
function zoneIssues(spec: SetupSpec, built: BuiltSetup, out: Issue[]) {
  const zones = spec.mesh?.zones ?? [];
  if (!zones.length) return;
  if (!((spec.domain?.amr ?? 0) > 0)) out.push({ level: 'warning', path: 'mesh.zones', text: 'Refinement zones do nothing on a uniform grid: they need an adaptive mesh' });
  if (!built.bodies) return;
  zones.forEach((z, i) => {
    const why = zoneOf(z, built.bodies!);
    if (typeof why === 'string') out.push({ level: 'error', path: `mesh.zones.${i}`, text: `Refinement zone ${i + 1}${z.name ? ` (${z.name})` : ''}: ${why}` });
  });
}

function rocheIssues(parts: Part[], ids: string[], built: BuiltSetup, label: (i: number) => string, out: Issue[]) {
  const b = built.bodies;
  if (!b?.binary) return;
  parts.forEach((p, i) => {
    if (p.kind !== 'orbit' || p.type !== 'binary' || p.ecc) return;
    const [A, B] = p.of;
    const mass = (id: string) => b.stars.find((s) => s.id === id)?.M ?? (b.masses[b.massIds.indexOf(id)]?.gm ?? 0) / built.G;
    const sep = b.binary!.separation;
    for (const [id, other] of [[A, B], [B, A]]) {
      const st = b.stars.find((s) => s.id === id);
      if (!st || !(mass(other) > 0)) continue;
      const fill = st.R / (eggleton(st.M / mass(other)) * sep);
      if (fill > 1.001 && p.fill === undefined)
        out.push({ level: 'warning', path: `parts.${i}.separation`, text: `${label(i)}: star "${id}" is ${fmt(fill)} times the size of its Roche lobe: it overflows onto "${other}" from the start` });
      else if (fill > 1.001 && id !== A) out.push({ level: 'warning', path: `parts.${i}.fill`, text: `${label(i)}: star "${id}" overfills its Roche lobe too, ${fmt(fill)} times its size` });
    }
  });
}

/**
 * The stars and point masses of a document, built as far as they can be. An orbit that names
 * what is not there is left out, and so is a star that cannot be built from the document alone
 * (a white dwarf without its equation of state): the rest is still placed, for the checks and
 * for the dialog's preview.
 */
export function buildSetupBodies(spec: SetupSpec): BuiltSetup {
  const parts = partsOf(spec);
  const ids = partIds(parts);
  const box = spec.domain?.box ?? 1;
  const ndim: 1 | 2 | 3 = spec.domain?.ndim ?? 3;
  const n = spec.domain?.n ?? 0;
  const dx = n > 0 ? box / n : 0;
  const units = plainUnits(spec);
  const G = gravConst(spec, units);
  const out: BuiltSetup = { G, box, ndim, dx, ids, bodies: null, skipped: [] };
  const eos = parts.some((p) => p.kind === 'star' && p.type === 'white-dwarf') ? eosOf(spec, units) : undefined;

  const dropped = new Set<number>();
  parts.forEach((p, i) => {
    if (p.kind === 'orbit' && orbitFaults(p, parts, ids).length) dropped.add(i);
  });
  // Every part keeps the id it has in the whole document, whatever is left out before it.
  const attempt = (): Bodies => {
    const kept = parts.flatMap((p, i) => (dropped.has(i) ? [] : [{ ...p, id: ids[i] } as Part]));
    return buildBodies({ ...spec, parts: kept }, { G, dx, ndim, box, eos });
  };
  // Leaving a star out takes the orbits that place it out too.
  const drop = (which: (p: Part) => boolean) => {
    parts.forEach((p, i) => {
      if (which(p)) dropped.add(i);
    });
    parts.forEach((p, i) => {
      if (p.kind === 'orbit' && (p.of ?? []).some((id) => dropped.has(ids.indexOf(id)))) dropped.add(i);
    });
  };
  const steps: (() => void)[] = [
    () => undefined,
    () => drop((p) => p.kind === 'star' && p.type === 'white-dwarf'),
    () => drop((p) => p.kind === 'star'),
    () => drop((p) => p.kind === 'orbit'),
  ];
  for (const step of steps) {
    step();
    try {
      out.bodies = attempt();
      break;
    } catch (e) {
      out.error ??= message(e);
    }
  }
  out.skipped = [...dropped].sort((a, b) => a - b);
  return out;
}

/** A disk's mass, by integrating its surface density over radius (per unit length in 2D). */
export function diskMass(d: DiskPart, gm: number, ndim: 1 | 2 | 3, box: number): number {
  const { rIn, rOut, sigma0, cs } = d;
  if (!(rIn > 0) || !(rOut > 0) || !(sigma0 > 0)) return 0;
  const slope = d.slope ?? -1.5;
  const surface = (r: number): number => {
    if (d.profile === 'thin') return sigma0 * Math.exp(-((rIn / r) ** 4)) * Math.exp(-((r / rOut) ** 8));
    // Balanced: the midplane density times sqrt(2 pi) scale heights, H = cs / Omega.
    const mid = sigma0 * r ** slope * Math.exp(-((rIn / r) ** 8) - (r / rOut) ** 8);
    const h = ndim === 3 && gm > 0 ? (cs * r ** 1.5) / Math.sqrt(gm) : 1;
    return mid * (ndim === 3 ? Math.sqrt(2 * Math.PI) * h : 1);
  };
  // Even steps in ln r from well inside the cavity to past the outer taper (or the box's corner).
  const lo = Math.log(Math.min(rIn, rOut) / 4);
  const hi = Math.log(Math.min(2 * Math.max(rIn, rOut), Math.max(box, Math.min(rIn, rOut))));
  if (!(hi > lo)) return 0;
  const steps = 400;
  const h = (hi - lo) / steps;
  let sum = 0;
  for (let i = 0; i <= steps; i++) {
    const r = Math.exp(lo + i * h);
    const f = 2 * Math.PI * r * surface(r) * r;
    sum += (i === 0 || i === steps ? 0.5 : 1) * f;
  }
  const m = sum * h;
  return Number.isFinite(m) ? m : 0;
}

const fmt = (v: number): string => String(+v.toPrecision(3));
const gb = (bytes: number): string => (bytes >= 2 ** 30 ? `${(bytes / 2 ** 30).toFixed(1)} GB` : `${Math.max(1, Math.round(bytes / 2 ** 20))} MB`);

interface Body {
  index: number;
  id: string;
  star?: BuiltStar;
  mass?: PointMass;
  pos: number[];
  /** how far it reaches: a star's radius; nothing for a point */
  radius: number;
  /** placed by a flyby, which starts wherever the parabola says */
  flyby: boolean;
}

function bodiesOf(spec: SetupSpec, built: BuiltSetup): Body[] {
  const parts = partsOf(spec);
  const b = built.bodies;
  if (!b) return [];
  const flyby = new Set(parts.flatMap((p) => (p.kind === 'orbit' && p.type === 'flyby' ? p.of ?? [] : [])));
  const out: Body[] = [];
  for (const s of b.stars) out.push({ index: built.ids.indexOf(s.id), id: s.id, star: s, pos: s.center, radius: s.R, flyby: flyby.has(s.id) });
  // (A star's core, "<star>.core", is its star's part.)
  const partOf = (id: string) => built.ids.indexOf(id.endsWith('.core') && !built.ids.includes(id) ? id.slice(0, -5) : id);
  b.masses.forEach((m, k) => out.push({ index: partOf(b.massIds[k]), id: b.massIds[k], mass: m, pos: m.pos, radius: 0, flyby: flyby.has(b.massIds[k]) }));
  return out;
}

function checkBodies(spec: SetupSpec, built: BuiltSetup, out: Issue[]): void {
  const bodies = bodiesOf(spec, built);
  const half = built.box / 2;
  const axes = [0, 1, 2].slice(0, built.ndim);
  const name = (b: Body) => `${b.star ? 'Star' : 'Point mass'} "${b.id}"`;
  for (const b of bodies) {
    const beyond = Math.max(...axes.map((a) => Math.abs(b.pos[a]) + b.radius - half));
    if (!(beyond > 1e-9 * built.box)) continue;
    const path = `parts.${b.index}`;
    if (b.star) out.push({ level: 'error', path, text: `${name(b)} leaves the box: it reaches ${fmt(beyond)} past a face` });
    // A flyby starts where its parabola says, often outside the box: the mass still pulls from there.
    else if (!b.flyby) out.push({ level: 'warning', path, text: `${name(b)} starts outside the box` });
  }
  for (let i = 0; i < bodies.length; i++)
    for (let j = i + 1; j < bodies.length; j++) {
      const [a, b] = [bodies[i], bodies[j]];
      const d = Math.hypot(...axes.map((k) => a.pos[k] - b.pos[k]));
      const path = `parts.${b.index}`;
      if (a.star && b.star) {
        if (d < a.radius + b.radius) out.push({ level: 'error', path, text: `Stars "${a.id}" and "${b.id}" overlap: their centers are ${fmt(d)} apart and their radii add to ${fmt(a.radius + b.radius)}` });
      } else if (a.star || b.star) {
        const [star, mass] = a.star ? [a, b] : [b, a];
        if (d < star.radius && !mass.mass?.massless && mass.id !== `${star.id}.core`) out.push({ level: 'warning', path: `parts.${mass.index}`, text: `Point mass "${mass.id}" starts inside star "${star.id}"` });
      } else {
        if (a.mass?.massless || b.mass?.massless) continue;
        const reach = Math.max(a.mass?.soft ?? 2 * built.dx, b.mass?.soft ?? 2 * built.dx);
        if (d <= reach) out.push({ level: d === 0 ? 'error' : 'warning', path, text: d === 0 ? `Point masses "${a.id}" and "${b.id}" start at the same place: move one, or add an orbit that places them` : `Point masses "${a.id}" and "${b.id}" overlap: they start ${fmt(d)} apart, within their softening of ${fmt(reach)}` });
      }
    }
}

/**
 * Everything wrong with a setup: errors stop Apply, warnings do not. `env.memory` is what the
 * page says the grid needs and may take.
 */
/** What a planet's own document may say of its layer: the solver fixes them (compile.ts). */
const GLOBE_FIXED = new Set(['domain.ndim', 'domain.supports1d', 'domain.supports2d', 'domain.bc', 'physics.eos', 'physics.eosParams.gamma']);
/** Whether an option is set to something other than its default or off. */
const idleValue = (o: Option, v: unknown) => v !== undefined && v !== null && v !== false && v !== 0 && v !== 'off' && v !== 'none' && String(v) !== String(o.default);

export function checkSetup(spec: SetupSpec, env: CheckEnv = {}): Issue[] {
  const out: Issue[] = [];
  const guard = (what: () => void) => {
    try {
      what();
    } catch (e) {
      out.push({ level: 'error', text: `This setup could not be checked: ${message(e)}` });
    }
  };
  guard(() => out.push(...ruleIssues(spec)));
  if (env.refusal) out.push({ level: 'error', text: env.refusal });
  // A planet's layer of fluid has its own gas, gravity and grid (options.ts worksOnGlobe): what else
  // a document sets is refused by its solver (above) or does nothing.
  guard(() => {
    if (!spec.domain?.globe) return;
    if (partsOf(spec).length) out.push({ level: 'error', path: 'parts', text: 'A layer of fluid on a planet takes no objects' });
    const idle = OPTIONS.filter((o) => !worksOnGlobe(o.path) && !GLOBE_FIXED.has(o.path) && idleValue(o, getPath(spec, o.path))).map((o) => o.label);
    // Around the equator there are 5 n cells: eddies of fewer than six a wave stir the grid, not the air.
    const { stir = 0, eddies = 42 } = spec.domain.globe;
    const n = spec.domain.n ?? 128;
    const most = Math.floor((5 * n) / 6);
    if (stir > 0 && !airLayers(spec.domain.globe) && eddies > most) {
      const enough = GLOBE_RES.find((m) => (5 * m) / 6 >= eddies);
      out.push({ level: 'warning', path: 'domain.globe.eddies', text: `Eddies of ${eddies} waves around the planet are too small for this grid, which holds at most ${most}: they stir single cells${enough ? `. A grid of ${(10 * enough * enough + 2).toLocaleString('en-US')} cells holds them` : ''}` });
    }
    // Air in many layers: warm at the equator, and no colder at the poles than the balance was checked for (src/sphere/flows.ts airFlow).
    if (spec.domain.globe.flow === 'forecast' && spec.domain.globe.cycle)
      try {
        cycleOf(spec.domain.globe.cycle);
      } catch (e) {
        out.push({ level: 'error', path: 'domain.globe.cycle', text: (e as Error).message });
      }
    if (spec.domain.globe.flow === 'storms' || spec.domain.globe.flow === 'climate') {
      const { warm = flowStart(spec.domain.globe).warm!, cold = flowStart(spec.domain.globe).cold! } = spec.domain.globe;
      if (cold > warm) out.push({ level: 'warning', path: 'domain.globe.cold', text: `The poles are warmer than the equator (${cold} K over ${warm} K): they are taken as warm as it, which leaves no jets` });
      else if (warm - cold > AIR_CONTRAST) out.push({ level: 'warning', path: 'domain.globe.cold', text: `The poles are held at ${warm - AIR_CONTRAST} K, ${AIR_CONTRAST} K below the equator` });
    }
    {
      const s = { ...flowStart(spec.domain.globe), ...spec.domain.globe };
      const relief = reliefOf(s);
      if (relief > 0 && relief < (s.relief ?? 1) * 0.999) out.push({ level: 'warning', path: 'domain.globe.relief', text: `The layer is too thin for mountains ${Math.round((s.relief ?? 1) * HIGHEST[s.terrain!])} m high: they are held at ${Math.round(relief * HIGHEST[s.terrain!])} m` });
    }
    if (idle.length) out.push({ level: 'warning', text: `These settings do nothing on a planet: ${idle.join(', ')}` });
  });
  // A shearing box's equilibrium is the background flow v_y = -q Omega x: gas started at rest
  // is flung about by the tidal and Coriolis forces (densities 0.4 to 6 in a box of uniform gas).
  guard(() => {
    if (!spec.physics?.shear) return;
    const flows = partsOf(spec).filter((p) => p.kind === 'flow').map((p) => (p as { name: string }).name);
    if (!flows.some((n) => n === 'shearing-wave' || n === 'shearing-noise'))
      out.push({ level: 'warning', path: 'physics.shear', text: 'Shearing box: the initial state should hold the background flow v_y = -q Omega x (the shearing-noise or shearing-wave flow), or the gas starts far from equilibrium' });
  });
  // A sink empties its neighborhood to the density floor, where a field's Alfven speed sets the
  // step: without a cap on it (Hydro: tenuous-gas caps, va) the run crawls (a disk with B = 1e-3
  // around a sink advanced 50 times slower than without the field).
  guard(() => {
    const sink = partsOf(spec).some((p) => p.kind === 'mass' && ((p as { sink?: number }).sink ?? 0) > 0);
    if (sink && FACTS['magnetic'].of(spec) && !((spec.physics?.fluff?.va ?? 0) > 0))
      out.push({ level: 'warning', path: 'physics.fluff.va', text: 'A magnetic field around a sink: the gas the sink empties sets the timestep by its Alfven speed. Set an Alfven speed cap (Hydro, tenuous-gas caps), as the magnetized disk does' });
  });

  // Species that set the equation of state (nuclides, or a planet's two materials) are a mixture
  // of ideal gases, each weighed by 1 / (gamma - 1): a gamma of 1 is no gas of that kind (it wrote
  // Infinity into the shaders; random test seed 10062, the isothermal binary with aprox13).
  guard(() => {
    const sp = spec.physics?.species;
    const names = sp === 'aprox13' ? ['he4'] : sp;
    if (!speciesNuclides(names) && !speciesMaterials(Array.isArray(sp) ? sp : undefined)) return;
    const gamma = spec.physics?.eosParams?.gamma ?? 5 / 3;
    const own = spec.physics?.speciesGamma ?? {};
    const flat = Object.entries(own).filter(([, g]) => !(g > 1)).map(([n]) => n);
    if (!(gamma > 1) && (sp === 'aprox13' || (Array.isArray(sp) && sp.some((n) => own[n] === undefined))))
      out.push({ level: 'error', path: 'physics.eosParams.gamma', text: `gamma is ${fmt(gamma)}: the species set the equation of state, a mixture of ideal gases, and each needs a gamma above 1` });
    if (flat.length) out.push({ level: 'error', path: 'physics.speciesGamma', text: `Gamma by species: ${flat.join(', ')} need a gamma above 1` });
  });

  // A gas with an energy has its pressure as (gamma - 1) of it: gamma 1, which only the
  // barotropic gas takes (as an isothermal gas), is no pressure at all, and NaN with radiation or
  // degenerate electrons beside it (random test seeds 10624, the isothermal collapse with the
  // degenerate equation of state, and 10872, driven turbulence with an ideal gas: nothing held the
  // stirred gas, which ran to Mach 1e5).
  guard(() => {
    const eos = spec.physics?.eos;
    const gamma = spec.physics?.eosParams?.gamma ?? 5 / 3;
    if ((eos === undefined || eos === 'ideal' || eos === 'gas_radiation' || eos === 'degenerate' || eos === 'ionizing') && !(gamma > 1))
      out.push({ level: 'error', path: 'physics.eosParams.gamma', text: `gamma is ${fmt(gamma)}: this equation of state needs a gamma above 1 (only the barotropic gas takes 1, as an isothermal gas)` });
  });

  // The constants the equation of state takes from the units, in code units, must fit the GPU's
  // 32-bit numbers: a mass unit of a kilogram over a solar radius made the degenerate pressure
  // scale 2e67, which is Infinity there, and the run NaN before its first step (random test
  // seed 10759).
  guard(() => {
    const eos = spec.physics?.eos ?? 'ideal';
    const used: Record<string, string[]> = { gas_radiation: ['arad'], degenerate: ['degRho', 'degP', 'arad'], ionizing: ['ionT', 'ionRho', 'arad'], helmholtz: ['helmRho', 'helmE', 'helmT'], hhe: ['helmRho', 'helmE', 'helmT'] };
    const keys = used[eos];
    const units = plainUnits(spec);
    if (!keys || !units) return;
    const c = spec.physics?.composition;
    const comp = typeof c === 'string' ? (COMPOSITIONS as Record<string, Composition>)[c] : c ? composition(c.name, c.X, c.ionization ?? 'full') : undefined;
    const p = { ...physicalEosParams(units, comp), ...spec.physics?.eosParams } as Record<string, number>;
    // (Too small is as bad for the scales the tables are read through, which go to zero; the
    // radiation constant may: the radiation is then negligible. Seeds 10828 and 10830: a mass
    // unit of 0.01 g put the hydrogen and helium table's density scale at 3e-42.)
    for (const k of keys) {
      const v = Math.abs(p[k]);
      if (v > 1e37 || (k !== 'arad' && v > 0 && v < 1e-37))
        out.push({ level: 'error', path: 'domain.units', text: `The units put the equation of state’s ${k} at ${fmt(p[k])} code units, past what the GPU’s 32-bit numbers hold: choose units nearer the gas’s own scales` });
    }
    // White dwarf matter's table spans 1 to 1e11 g/cm^3 (rho Ye), and a run's densities span
    // some 1e-6 to 1e2 code units: a density unit far outside it puts every cell past the table,
    // where single precision fails too (a T^4 / rho overflows in thin gas). Random test seeds
    // 20071 and 20160 (km and solar masses: 2e18 g/cm^3) and 20101 (Earth radii and grams:
    // 4e-27 g/cm^3) ran to NaN.
    // (A unit of 2e12 g/cm^3, under the 1e13 this once allowed, still put a density of 1 past the
    // table's top, and a temperature of 1 at 2.8e11 K past its 1e11 K: NaN within 40 steps, random
    // test seed 32455, 100 km and a solar mass.)
    if (eos === 'helmholtz' && p.helmRho > 0 && (p.helmRho > 1e11 || p.helmRho < 1e-10))
      out.push({ level: 'error', path: 'domain.units', text: `The units make a density of 1 code unit ${fmt(p.helmRho)} g/cm³, far outside what white dwarf matter covers (its table spans 1 to 1e11 g/cm³): choose units nearer the star’s own scales, a solar or white dwarf radius and a solar mass` });
    else if (eos === 'helmholtz' && p.helmT > 1e11)
      out.push({ level: 'error', path: 'domain.units', text: `The units make a temperature of 1 code unit ${fmt(p.helmT)} K, past the top of white dwarf matter's table (1e11 K): choose units nearer the star’s own scales, a solar or white dwarf radius and a solar mass` });
  });

  // The same for ANEOS, whose tables span 1e-8 to 1e2 g/cm^3 (random test seed 20427: Earth
  // radii and grams, 4e-27 g/cm^3 a unit of density, ran to NaN; in Earth masses it runs).
  guard(() => {
    const units = plainUnits(spec);
    if ((spec.physics?.eos ?? 'ideal') !== 'aneos' || !units) return;
    const rho = physicalEosParams(units).helmRho ?? 0;
    if (rho > 0 && (rho > 1e6 || rho < 1e-14))
      out.push({ level: 'error', path: 'domain.units', text: `The units make a density of 1 code unit ${fmt(rho)} g/cm³, far outside what ANEOS covers (its tables span 1e-8 to 100 g/cm³): choose units nearer the planet’s own scales, an Earth radius and an Earth mass` });
  });

  // A uniform field is free of divergence in Cartesian space, but on the rings of an (R, z) run
  // one along R has div B = B_R / R, and in (r, theta) one along r or theta has 2 B_r / r or
  // cot(theta) B_theta / r: the run starts with that divergence and keeps it (random test seed
  // 20114: 0.6 at step 0, a uniform field along R). Along z, or the azimuth, is fine.
  guard(() => {
    const g = spec.domain?.geometry;
    if (g !== 'cylindrical' && g !== 'spherical') return;
    partsOf(spec).forEach((p, i) => {
      if (p.kind !== 'field') return;
      const b = p.b ?? [0, 0, 0];
      const up = p.up !== undefined && p.up !== 0;
      if (g === 'cylindrical' && !up && b[0] !== 0)
        out.push({ level: 'error', path: `parts.${i}.b`, text: 'A uniform field along R is not free of divergence on the rings of an axisymmetric run (div B = B_R / R): give it along z (y) or the azimuth' });
      if (g === 'spherical' && (up || b[0] !== 0 || b[1] !== 0))
        out.push({ level: 'error', path: `parts.${i}.b`, text: 'A uniform field along r or theta is not free of divergence in a spherical run: only one along the azimuth (the third component) is' });
    });
  });

  // A star is held together by its own gravity: with G = 0 its structure is NaN (random test
  // seeds 10028 and 10056, a star added to presets without gravity).
  guard(() => {
    const G = spec.physics?.G;
    if (typeof G === 'number' && !(G > 0) && partsOf(spec).some((p) => p.kind === 'star'))
      out.push({ level: 'error', path: 'physics.G', text: `G is ${fmt(G)}: a star needs gravity to hold it together` });
  });

  // The weakly compressible liquid stays within a few percent of its reference density: a region
  // far from it is liquid compressed or stretched beyond the model, whose pressure c0^2 (rho - rho0)
  // then tore the run apart (random test seed 10006: a blob at 0.16 in the wind tunnel).
  guard(() => {
    const tunnel = partsOf(spec).find((p) => p.kind === 'tunnel');
    const liquid = tunnel && tunnel.kind === 'tunnel' ? (tunnel.mach ?? 0.1) < 0.3 : spec.physics?.eos === 'liquid';
    if (!liquid) return;
    const rho0 = tunnel && tunnel.kind === 'tunnel' ? (tunnel.rho ?? 1) : (spec.physics?.eosParams?.liqRho ?? 1);
    partsOf(spec).forEach((p, i) => {
      if (p.kind === 'region' && p.rho !== undefined && Math.abs(p.rho / rho0 - 1) > 0.1)
        out.push({ level: 'error', path: `parts.${i}.rho`, text: `Gas region "${partIds(partsOf(spec))[i]}": its density of ${fmt(p.rho)} is ${fmt(p.rho / rho0)} times the liquid’s reference density: the liquid is weakly compressible, and must start within 10% of it` });
    });
  });

  // Fuel to ash burning: both are species the gas carries, and a flow with its own burning wins.
  guard(() => {
    const burn = spec.physics?.burn;
    if (!burn || 'network' in burn) return;
    const species = spec.physics?.species;
    const carried = Array.isArray(species) ? species : [];
    for (const [what, name] of [['fuel', burn.fuel], ['ash', burn.ash]] as const)
      if (!carried.includes(name)) out.push({ level: 'error', path: `physics.burn.${what}`, text: `Burning: its ${what}, "${name}", is not a species the gas carries. Add it to Species` });
    if (burn.fuel === burn.ash) out.push({ level: 'error', path: 'physics.burn.ash', text: 'Burning: its fuel and its ash are the same species' });
    const flow = partsOf(spec).find((p) => p.kind === 'flow' && FLOWS[p.name]?.burn);
    if (flow) out.push({ level: 'warning', path: 'physics.burn', text: `Burning: the flow "${(flow as { name: string }).name}" brings its own, which is used instead` });
  });

  guard(() => {
    const parts = partsOf(spec);
    const ids = partIds(parts);
    const label = (i: number) => `${PART_OPTIONS[parts[i].kind]?.label ?? parts[i].kind} "${ids[i]}"`;

    // What the parts name.
    parts.forEach((p, i) => {
      if (p.kind === 'orbit') for (const f of orbitFaults(p, parts, ids)) out.push({ level: 'error', path: `parts.${i}.of`, text: `${label(i)}: ${f}` });
      if (p.kind === 'disk') {
        const about = Array.isArray(p.about) ? p.about : [];
        const found = about.filter((id) => ids.includes(id));
        for (const id of about) {
          const at = ids.indexOf(id);
          if (at < 0) out.push({ level: 'error', path: `parts.${i}.about`, text: `${label(i)}: it names "${id}", which is not there` });
          else if (parts[at].kind !== 'mass' && parts[at].kind !== 'star') out.push({ level: 'error', path: `parts.${i}.about`, text: `${label(i)}: it cannot orbit "${id}", which is a ${parts[at].kind}` });
        }
        if (!found.length) out.push({ level: 'error', path: `parts.${i}.about`, text: `${label(i)}: it orbits nothing. Choose the point masses it goes around` });
        if (p.rOut <= p.rIn) out.push({ level: 'warning', path: `parts.${i}.rOut`, text: `${label(i)}: its outer radius is not beyond its inner radius` });
      }
    });
    if (spec.background?.relativeTo !== undefined && !parts.some((p, i) => p.kind === 'star' && ids[i] === spec.background!.relativeTo))
      out.push({ level: 'error', path: 'background.rho', text: `The ambient gas is given relative to star "${spec.background.relativeTo}", which is not there` });

    // More than one flow that fills the box: the second would paint over the first.
    const whole = parts.flatMap((p, i) => (p.kind === 'flow' && FLOWS[p.name]?.wholeBox ? [i] : []));
    if (whole.length > 1 && !out.some((o) => /only one flow/i.test(o.text)))
      out.push({ level: 'error', path: `parts.${whole[1]}`, text: `${whole.length} flows each fill the whole box (${whole.map((i) => `"${ids[i]}"`).join(', ')}): only one can` });
    // A shape is read as its kind says: a box by its corners, a half-space by its normal.
    parts.forEach((p, i) => {
      if (p.kind !== 'region' && p.kind !== 'obstacle' && p.kind !== 'inflow') return;
      const s = p.shape as Partial<Record<'type' | 'min' | 'max' | 'normal', unknown>> | undefined;
      const path = `parts.${i}.shape.type`;
      if (!s || typeof s !== 'object') out.push({ level: 'error', path, text: `${label(i)}: it has no shape` });
      else if (s.type === 'box' && !(Array.isArray(s.min) && Array.isArray(s.max))) out.push({ level: 'error', path, text: `${label(i)}: a box needs its lower and upper corners` });
      else if (s.type === 'half' && !(Array.isArray(s.normal) && Math.hypot(...(s.normal as number[])) > 0)) out.push({ level: 'error', path, text: `${label(i)}: a half-space needs a normal that is not zero` });
      else if (s.type === 'mesh') out.push(...meshIssues(p.shape as MeshShape, i, label(i), spec));
    });
    // A wind tunnel: its blockage (the first obstacle's shadow over the tunnel's cross-section).
    parts.forEach((p, i) => {
      if (p.kind !== 'tunnel') return;
      const ndim = spec.domain?.ndim === 3 ? 3 : 2;
      const k = tunnelParams(p, ndim);
      if (p.floor && p.floor !== 'none' && k.up === k.a) out.push({ level: 'warning', path: `parts.${i}.floor`, text: `${label(i)}: the stream runs along the box’s up axis, so it has no floor: the floor setting does nothing` });
      const first = parts.find((q) => q.kind === 'obstacle');
      if (!first || first.kind !== 'obstacle') return;
      const box = typeof spec.domain?.box === 'number' ? spec.domain.box : 1;
      try {
        if (first.shape.type === 'mesh' && !hasMeshFile(first.shape.file)) return;
        const area = shadowOf(first.shape, k.a, { box, n: Math.min(spec.domain?.n ?? 256, 256), ndim });
        const blockage = area / (ndim === 3 ? box * box : box);
        if (blockage > 0.05) out.push({ level: 'warning', path: `parts.${i}`, text: `${label(i)}: the first obstacle blocks ${(100 * blockage).toFixed(1)}% of the tunnel’s cross-section: above 5% the walls change its drag. A larger box, or a smaller body` });
      } catch {
        // (The shape's own issues are reported with it.)
      }
    });
    parts.forEach((p, i) => {
      if (p.kind === 'flow' && !FLOWS[p.name]) out.push({ level: 'error', path: `parts.${i}.name`, text: `${label(i)}: this build has no flow named "${p.name}"` });
      // What the flow itself finds wrong (FlowDef.issues), in the document's own units, as its init is given them.
      if (p.kind === 'flow' && FLOWS[p.name]?.issues) {
        // (Units that follow a part's quantity resolved as the compiler does, from the bodies:
        // left out, a flow's own check passed white dwarf matter at 7e18 code units in units of
        // 1e5 solar masses per point mass, random test seed 32110.)
        let units = spec.physics?.cosmology ? undefined : plainUnits(spec);
        if (!units && spec.domain?.units && !spec.physics?.cosmology) {
          try {
            units = setupScales(spec).units;
          } catch {
            // (Units the bodies cannot give are reported elsewhere.)
          }
        }
        const sp = spec.physics?.species;
        const why = FLOWS[p.name].issues!({ spec, box: spec.domain?.box ?? 1, ndim: spec.domain?.ndim ?? 3, G: gravConst(spec, units), units, species: sp === 'aprox13' ? NET_SPECIES : sp }, flowValues(p).values as never);
        if (why) out.push({ level: 'error', path: `parts.${i}`, text: `${label(i)}: ${why}` });
      }
    });

    const built = buildSetupBodies(spec);
    const gamma = spec.physics?.eosParams?.gamma ?? 5 / 3;
    parts.forEach((p, i) => {
      if (p.kind === 'mass' && p.soft !== undefined && built.dx > 0 && p.soft < 2 * built.dx)
        out.push({ level: 'warning', path: `parts.${i}.soft`, text: `${label(i)}: its softening of ${fmt(p.soft)} is under two cells of the grid (${fmt(2 * built.dx)}), and is raised to that` });
      if (p.kind === 'star' && p.type === 'polytrope' && p.core) {
        const soft = p.core.soft ?? (p.radius ?? 1) / 20;
        if (p.rhoc !== undefined) out.push({ level: 'error', path: `parts.${i}.core`, text: `${label(i)}: a star with a core is given by its mass and radius, not its central density` });
        else if (!(p.core.mass > 0 && p.core.mass < (p.mass ?? 1))) out.push({ level: 'error', path: `parts.${i}.core.mass`, text: `${label(i)}: its core’s mass of ${fmt(p.core.mass)} must be above zero and below the star’s ${fmt(p.mass ?? 1)}` });
        if (built.dx > 0 && soft < 2 * built.dx)
          out.push({ level: 'warning', path: `parts.${i}.core.soft`, text: `${label(i)}: its core’s softening of ${fmt(soft)} is under two cells of the grid (${fmt(2 * built.dx)}): the envelope’s inner part, shaped by it, is not resolved` });
      }
      // A planet's layers are the run's materials: its two species, or the one material chosen (bodies.ts buildPlanetStar).
      if (p.kind === 'star' && p.type === 'planet') {
        const sp = spec.physics?.species;
        const run: string[] = speciesMaterials(Array.isArray(sp) ? sp : undefined) ?? [ANEOS_MATERIALS[spec.physics?.eosParams?.aneosA ?? 0]];
        for (const [what, m] of [['material', p.material ?? run[0]], ['coreMaterial', p.coreMaterial]] as const)
          if (m && !run.includes(m)) out.push({ level: 'error', path: `parts.${i}.${what}`, text: `${label(i)}: its ${what === 'material' ? 'material' : 'core’s material'}, ${m}, is not among the run’s materials (${run.join(', ')}). A planet with a core needs the two as the run’s species, the mantle’s first` });
      }
      if (p.kind === 'star' && p.type === 'polytrope') {
        const n = p.n ?? 1.5;
        if (n > 0 && gamma < 1 + 1 / n - 1e-9)
          out.push({ level: 'warning', path: `parts.${i}.n`, text: `${label(i)}: a polytrope of index ${fmt(n)} is unstable to convection in gas of gamma ${fmt(gamma)}, which is below 1 + 1/n = ${fmt(1 + 1 / n)}` });
      }
      if (p.kind === 'star' && built.skipped.includes(i) && !out.some((o) => o.level === 'error' && o.path?.startsWith(`parts.${i}`)))
        out.push({ level: 'warning', path: `parts.${i}`, text: `${label(i)} could not be built from the document alone${built.error ? ` (${built.error})` : ''}: its place and size are not checked` });
    });

    checkBodies(spec, built, out);
    binaryIssues(spec, parts, ids, label, out);
    rocheIssues(parts, ids, built, label, out);
    zoneIssues(spec, built, out);

    // A disk heavier than a tenth of what it orbits pulls on itself more than the setup accounts for.
    if (built.bodies) {
      const b = built.bodies;
      parts.forEach((p, i) => {
        if (p.kind !== 'disk') return;
        const about = Array.isArray(p.about) ? p.about : [];
        const gm =
          about.reduce((s, id) => s + (b.masses[b.massIds.indexOf(id)]?.gm ?? 0), 0) +
          about.reduce((s, id) => s + built.G * (b.stars.find((st) => st.id === id)?.M ?? 0), 0);
        if (!(gm > 0)) return;
        const m = built.G * diskMass(p, gm, built.ndim, built.box);
        if (m > 0.1 * gm) out.push({ level: 'warning', path: `parts.${i}.sigma0`, text: `${label(i)}: its mass is ${fmt(m / gm)} of what it orbits. Above a tenth its own gravity matters, and the disk is set up without it` });
      });
    }
  });

  const mem = env.memory;
  if (mem && mem.need > mem.budget) out.push({ level: 'error', path: 'domain.n', text: `The grid needs ${gb(mem.need)} of GPU memory and ${gb(mem.budget)} is available: lower the resolution or add refinement` });

  try {
    const { problem } = compileSetup(spec);
    // The initial state, sampled at the cells of a coarse grid, where something below needs it. (A
    // state that cannot be built here, such as a tabulated equation of state's before its table
    // is loaded, is not sampled: the run reports it.)
    const sr = spec.physics?.relativity === 'special';
    // (On a hole's metric the speed is the observers' of the slicing, with the metric's own norm:
    // a region's velocity drawn for a Newtonian run beside a torus moved at 1.037 there, which the
    // page threw on as it built the state, random test seed 60220.)
    const gr = spec.physics?.relativity === 'general';
    const floor = !!env.sampleFloor && (spec.parts ?? []).some((p) => p.kind === 'flow');
    let st: ReturnType<typeof sampleState> | null = null;
    if (sr || gr || floor) {
      try {
        st = sampleState(problem, (spec.domain?.ndim ?? 3) as 1 | 2 | 3);
      } catch {
        st = null;
      }
    }
    // Special relativity: no gas at or above the speed of light, which the simulators refuse only
    // once they build the state (random test seeds 30102 to 30167: velocities drawn for a
    // Newtonian run, up to 97 c).
    if ((sr || gr) && st?.fastest && st.fastest.speed >= 1) {
      const v = st.fastest;
      out.push({ level: 'error', path: 'physics.relativity', text: `${gr ? 'General' : 'Special'} relativity: the gas at (${v.at.map((x) => +x.toPrecision(3)).join(', ')}) moves at ${+v.speed.toPrecision(4)}${gr ? ' to the observers of the slicing' : ''}, not below the speed of light (1 in code units)` });
    }
    // Relativistic gas under a field past the magnetization the solver keeps (B^2 / rho at most 100,
    // docs/numerics.md section 31, by adding gas): a Brio-Wu tube with B_x = 72 made of its unit
    // density some 5000 and its mass grow 270 times, or the values non-finite about a hole (random
    // test seed 61046).
    if ((sr || gr) && st?.sigma && st.sigma.value > 100) {
      const v = st.sigma;
      out.push({ level: 'error', path: 'physics.relativity', text: `${gr ? 'General' : 'Special'} relativity: the field is too strong for its gas: B²/ρ is ${+v.value.toPrecision(3)} at (${v.at.map((x) => +x.toPrecision(3)).join(', ')}), past the 100 the solver holds it to by adding gas. Weaken the field or make the gas denser` });
    }
    // A flow whose gas all starts at or below the density floor: its units do not suit it, the
    // floor is then the gas, and adds mass wherever the gas moves (random test seed 32147: a first
    // core of 1e-11 g/cm3 in units of 1 g/cm3, under the floor of 1e-10, its mass doubled by the
    // floor in a closed box). (An empty box starts at its floor on purpose: it has no flow.)
    if (floor && st && st.densest > 0 && st.densest <= st.rhoFloor * 1.0001)
      out.push({ level: 'error', path: 'physics.floors.rho', text: `All the gas starts at or below the density floor (${st.rhoFloor}): its densest is ${+st.densest.toPrecision(3)} in code units. Lower the floor, or choose units in which the gas's density is nearer 1` });
  } catch (e) {
    const text = message(e);
    if (!out.some((o) => o.text.includes(text))) out.push({ level: 'error', text: `This setup cannot be built: ${text}` });
  }
  return out;
}

/**
 * A setup's initial state at the cells of a coarse grid (16 a side): its fastest gas and where it
 * is (code position), its densest gas, and the run's density floor.
 */
function sampleState(problem: ReturnType<typeof compileSetup>['problem'], ndim: 1 | 2 | 3): { fastest: { speed: number; at: number[] } | null; densest: number; rhoFloor: number; sigma: { value: number; at: number[] } | null } {
  const n = 16;
  const cfg = configFor(problem, n, { ndim });
  const at = sphSetup(cfg, problem.init(n, makeEos(cfg.eos, cfg.eosParams), ndim, cfg.params));
  const lo = domainLo(cfg);
  const dx = cfg.problem.box / n;
  const c = (i: number, a: number) => lo[a] + (i + 0.5) * dx;
  let fastest: { speed: number; at: number[] } | null = null;
  let densest = 0;
  // About a hole (general relativity): the speed in the metric's norm, as amr/init_cpu.ts and the
  // uniform grid's start take it (gamma_ij = delta_ij + 2 H l_i l_j). A stored metric is not sampled.
  const hole = cfg.relativity === 'general' ? metricOf(cfg) : null;
  const cyl = cfg.problem.geometry === 'cylindrical';
  const hi = domainHi(cfg);
  // The field, for its magnetization B^2 / rho (relativity only): a face function at the point, or
  // the curl of a potential by central differences.
  let sigma: { value: number; at: number[] } | null = null;
  const mhd = cfg.relativity !== 'off' ? problem.mhd : undefined;
  const face = mhd?.face?.(cfg.params, ndim);
  const pot = !face ? mhd?.potential?.(cfg.params, ndim) : undefined;
  const fieldAt = (x: number[]): number[] | null => {
    if (face) return [0, 1, 2].map((a) => face(a, x[0], x[1], x[2]));
    if (!pot) return null;
    const h = 0.25 * dx;
    const d = (a: number, comp: number) => {
      const p = [...x];
      const m = [...x];
      p[a] += h;
      m[a] -= h;
      return a < ndim ? (pot(p[0], p[1], p[2])[comp] - pot(m[0], m[1], m[2])[comp]) / (2 * h) : 0;
    };
    return [d(1, 2) - d(2, 1), d(2, 0) - d(0, 2), d(0, 1) - d(1, 0)];
  };
  const visit = (x: number[], weighs: boolean) => {
    const w = at(x[0], x[1], x[2]);
    const B = weighs ? fieldAt(x) : null;
    if (B && w.rho > 0) {
      const v = (B[0] * B[0] + B[1] * B[1] + B[2] * B[2]) / w.rho;
      if (Number.isFinite(v) && (!sigma || v > sigma.value)) sigma = { value: v, at: x };
    }
    let speed = Math.hypot(w.vx, w.vy, w.vz);
    if (hole && !hole.stored) {
      const d: [number, number, number] = [x[0] - hole.pos[0], x[1] - hole.pos[1], x[2] - hole.pos[2]];
      const gm = metricAt({ mass: hole.mass, spin: hole.spin }, cyl ? [d[0], 0, d[1]] : d);
      // (Inside the excised sphere the simulators hold such gas at rest: sim.ts.)
      if (gm.r < hole.excise) speed = 0;
      else {
        const l = cyl ? [gm.l[0], gm.l[2], gm.l[1]] : gm.l;
        const vl = l[0] * w.vx + l[1] * w.vy + l[2] * w.vz;
        speed = Math.sqrt(speed * speed + 2 * gm.H * vl * vl);
      }
    }
    if (!fastest || speed > fastest.speed) fastest = { speed, at: x };
    if (weighs && w.rho > densest) densest = w.rho;
  };
  for (let k = 0; k < (ndim === 3 ? n : 1); k++)
    for (let j = 0; j < (ndim === 1 ? 1 : n); j++)
      for (let i = 0; i < n; i++) visit([c(i, 0), ndim === 1 ? 0 : c(j, 1), ndim === 3 ? c(k, 2) : 0], true);
  // About a hole the metric's norm grows fastest: there more finely, over 4 M (or twice the
  // excised radius) about it, inside the box.
  if (hole && !hole.stored && ndim > 1) {
    const m = 32;
    const half = Math.max(4 * hole.mass, 2 * hole.excise);
    const along = (a: number, t: number) => Math.min(hi[a], Math.max(lo[a], hole.pos[a] - half + ((t + 0.5) * 2 * half) / m));
    for (let k = 0; k < (ndim === 3 ? m : 1); k++)
      for (let j = 0; j < m; j++)
        for (let i = 0; i < m; i++) visit([along(0, i), along(1, j), ndim === 3 ? along(2, k) : 0], false);
  }
  return { fastest, densest, rhoFloor: cfg.rhoFloor, sigma };
}

/**
 * A mesh shape (geometry/store.ts): a file that is named and loaded, a size for STL (which has
 * no units), and, once it is loaded, its thinnest part against the finest cell (plans/wind-tunnel.md
 * section 1: a wall thinner than two cells is not a wall).
 */
function meshIssues(sh: MeshShape, i: number, label: string, spec: SetupSpec): Issue[] {
  const path = `parts.${i}.shape`;
  if (typeof sh.file !== 'string' || !sh.file) return [{ level: 'error', path: `${path}.file`, text: `${label}: a mesh shape needs its file` }];
  const out: Issue[] = [];
  if (extensionOf(sh.file) === 'stl' && !(sh.scale! > 0) && !(sh.fit! > 0)) out.push({ level: 'error', path: `${path}.fit`, text: `${label}: an STL file has no units: give it a fit (its longest side as a fraction of the box) or a scale` });
  if (!hasMeshFile(sh.file)) {
    out.push({ level: 'warning', path: `${path}.file`, text: `${label}: the file "${sh.file}" is not loaded yet: the run needs it beside the setup document, or dropped on the Setup dialog` });
    return out;
  }
  const d = spec.domain ?? {};
  const box = typeof d.box === 'number' ? d.box : 1;
  const n = typeof d.n === 'number' ? d.n : 256;
  const ndim = d.ndim === 3 ? 3 : 2;
  try {
    const m = placeMesh(sh, { box, ndim, dx: box / n });
    if (ndim === 3 && m.report.thinnest < 2) out.push({ level: 'warning', path, text: `${label}: its thinnest part is ${m.report.thinnest.toFixed(1)} finest cells across: a wall thinner than two cells is not a wall` });
    if (m.report.stray > 0.1) out.push({ level: 'warning', path, text: `${label}: the mesh is open or broken (its winding number strays ${m.report.stray.toFixed(2)} from 0 or 1 away from its surface): what is inside is a guess near the holes` });
    if (m.min.some((x, a) => (ndim === 2 && a === 2 ? false : x < -box / 2)) || m.max.some((x, a) => (ndim === 2 && a === 2 ? false : x > box / 2))) out.push({ level: 'warning', path, text: `${label}: it reaches past the box` });
  } catch (e) {
    out.push({ level: 'error', path: `${path}.file`, text: `${label}: ${(e as Error).message}` });
  }
  return out;
}
