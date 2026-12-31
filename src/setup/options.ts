// The option table: every setting of a setup, listed once. The dialog's forms, the conflict
// checks, the defaults, the codec's ranges, the link keys and the scripting interface's list of
// controls are all read from it.
//
// Which options cannot be combined is data too: each option (or one choice of a select, or a
// kind of part) may name what it `requires` and what it `excludes`, as rules over the setup's
// facts (FACTS below). The dialog greys out an option whose rules do not hold and makes its
// tooltip from the rule that disables it.
import { specDims } from '../hyper/shape';
import { BOUNDARIES } from '../problems/boundaries';
import { COOLING_LABELS } from '../cooling/cooling';
import { OPACITY_LABELS } from '../opacity/opacity';
import { MAX_RAD_SWEEPS, RADIATION_LABELS } from '../radiation/radiation';
import { EOS_LABELS, eosHasEnergy } from '../eos/eos';
import { FUNCTIONS } from './expr';
import { FLOWS } from './parts/flow';
import { FIELDS, GRAVITY_MODES, LIMITER_KINDS, RIEMANN_KINDS } from '../problems/types';
import { MAX_AIR_HEIGHT, MAX_CONTOURS, MAX_DIST, MAX_TILT, MIN_DIST, VIEW_MODES } from '../render/view_options';
import { airLayers, DRIVEN_FLOWS, flowStart, globeZoomOf, HILLY_FLOWS, MAX_ZOOM, moistAir, spaceOf } from '../sphere/flows';
import { COLORMAPS } from '../render/transfer';
import { COMPOSITIONS } from '../units/composition';
import { ANEOS_CODE_CREDIT, ANEOS_CREDITS, ANEOS_LABELS, ANEOS_MATERIALS } from '../eos/aneos';
import { speciesNuclides } from '../species/mixture';
import { MAX_AMR_LEVELS } from '../amr/tree';
import { AXES, MESH_ANCHORS, REFINE_MODES, TUNNEL_FLOORS, TUNNEL_SIDES } from './spec';
import { CLUSTER_PROFILES, CLUSTER_VELOCITIES, DISK_HEIGHTS, DISK_PROFILES, FRAMES, getPath, MESH_UPS, ORBIT_TYPES, SHAPE_TYPES, STAR_FIELD_TAPERS, STAR_FIELD_TYPES, STAR_TYPES, type Part, type PartKind, type SetupSpec } from './spec';
import { DEFAULT_UNITS, DENSITY_UNITS, LENGTH_UNITS, MASS_UNITS, VELOCITY_UNITS } from './units';


export type Value = string | number | boolean;

/** A condition on a fact of the setup: it has this value (one of these), or simply holds. */
export interface Rule {
  fact: string;
  is?: Value | Value[];
  /** why, where the bare names would not explain it */
  reason?: string;
}

export type Apply = 'live' | 'shaders' | 'restart';
export type Page = 'domain' | 'gas' | 'gravity' | 'boundaries' | 'mesh' | 'solver' | 'parts' | 'run';

export interface Choice {
  value: Value;
  label: string;
  tip?: string;
  requires?: Rule[];
  excludes?: Rule[];
}

export type Control =
  | { type: 'number'; min?: number; max?: number; step?: number; factor?: number; integer?: boolean; /** empty means none (an end time) */ nullable?: boolean; /** a length, mass, ... shown in physical units beside the code value */ quantity?: 'length' | 'velocity' | 'mass' | 'density' | 'time' }
  | { type: 'select'; choices: Choice[] }
  | { type: 'check' }
  | { type: 'text'; long?: boolean }
  | { type: 'vec3' }
  /** the six faces of the box */
  | { type: 'faces' }
  /** one or several other parts, by id, of these kinds */
  | { type: 'ref'; kinds: PartKind[]; count: 1 | 2 | 'any' }
  /** a number for each species, by name: mass fractions, unless `range` says otherwise */
  | { type: 'fractions'; range?: { min: number; max?: number; step?: number }; /** what each number is ('mass fraction') */ of?: string }
  /** names, comma separated */
  | { type: 'names' }
  /** fields of their own, present or not as a whole; `forms` where the object comes in more than one shape */
  | { type: 'group'; optional: boolean; fields: Option[]; forms?: GroupForms };

/**
 * The shapes a group's object may take, told apart by which of its keys it has: units by a
 * length and a mass, or by a length, a density and a velocity. The dialog offers them as a
 * menu at the head of the group and shows only the fields of the shape it has.
 */
export interface GroupForms {
  label: string;
  tip: string;
  choices: GroupForm[];
}

export interface GroupForm {
  value: string;
  label: string;
  tip?: string;
  /** keys of the object only this shape has (the first field of each path) */
  keys: string[];
  /** values written, over the fields' defaults, when the object takes this shape */
  set?: Record<string, unknown>;
  requires?: Rule[];
  excludes?: Rule[];
}

/** The shape a group's object has: the first whose keys it holds, else the first. */
export function formOf(forms: GroupForms, value: unknown): GroupForm {
  const obj = value !== null && typeof value === 'object' ? (value as Record<string, unknown>) : {};
  return forms.choices.find((c) => c.keys.some((k) => obj[k] !== undefined)) ?? forms.choices[0];
}

/** Whether a field of a group (its path within the group) belongs to a shape other than this one. */
export function otherForm(forms: GroupForms, form: GroupForm, fieldPath: string): boolean {
  const key = fieldPath.split('.')[0];
  return !form.keys.includes(key) && forms.choices.some((c) => c.keys.includes(key));
}

export interface Option {
  /** where it sits in the document ('physics.gravity'); for a part's field, relative to the part ('soft', 'damp.rate') */
  path: string;
  label: string;
  tip: string;
  page: Page;
  control: Control;
  /** what changing it costs a running simulation */
  apply: Apply;
  /** its value when the document does not give one (absent: none) */
  default?: Value | number[] | null;
  requires?: Rule[];
  excludes?: Rule[];
  /** its key in a link ('gamma', 'bc', ...) */
  linkKey?: string;
  /** the SimConfig field it sets ('eosParams.gamma'), for an option the run holds directly */
  cfg?: string;
  /** shown only while this other field of the same part (or option of the document) has one of these values */
  show?: { path: string; is: Value[] };
  /** hidden while this fact (FACTS) holds: an option the setup has no use for then */
  hide?: string;
}

export interface PartOption {
  kind: PartKind;
  label: string;
  tip: string;
  requires?: Rule[];
  excludes?: Rule[];
  /** most of them a setup may hold (absent: any number) */
  max?: number;
  fields: Option[];
  /** a new part of this kind */
  make(): Part;
}

// ---- facts ----

const parts = (s: SetupSpec) => s.parts ?? [];
const count = (s: SetupSpec, f: (p: Part) => boolean) => parts(s).filter(f).length;
// A 2D run has no z faces, a 1D run no y or z faces: what its document says of them does not count.
export const faces = (s: SetupSpec): number[] => {
  const k = s.domain?.ndim ?? 3;
  return [...(s.domain?.bc?.lo ?? [1, 1, 1]).slice(0, k), ...(s.domain?.bc?.hi ?? [1, 1, 1]).slice(0, k)];
};
const flowDef = (p: Part) => (p.kind === 'flow' ? FLOWS[p.name] : undefined);
/** The gas the run has: a wind tunnel's own (the liquid below Mach 0.3, else an ideal gas: parts/tunnel.ts), or the document's. */
const eosKind = (s: SetupSpec): string => {
  const t = parts(s).find((p) => p.kind === 'tunnel');
  if (t && t.kind === 'tunnel') return (t.mach ?? 0.1) < 0.3 ? 'liquid' : 'ideal';
  return s.physics?.eos ?? 'ideal';
};

// The uniform field of a setup, by axis: its own (gext) and the Constant field's, down (x in 1D, y in 2D, z in 3D).
const uniformG = (s: SetupSpec): number[] => {
  const ndim = s.domain?.ndim ?? 3;
  const ge = s.physics?.gext;
  const g = Array.isArray(ge) ? [...ge] : [0, 0, 0];
  if (ge && !Array.isArray(ge)) g[ndim - 1] -= ge.down;
  if (s.physics?.gravity === 'constant') g[ndim - 1] -= typeof s.physics.G === 'number' ? s.physics.G : 1;
  return g.slice(0, ndim);
};

/** What rules are about: each a named property of a setup, with how to say it. */
export const FACTS: Record<string, { label: string; of: (s: SetupSpec) => Value; say?: (v: Value) => string }> = {
  // (A box past three dimensions counts as its own: rules that want 3D do not take it.)
  'domain.ndim': { label: 'Dimensions', of: (s) => specDims(s), say: (v) => `${v}D` },
  'domain.hyper': { label: 'A box of more than three dimensions', of: (s) => specDims(s) > 3 },
  'domain.globe': { label: 'A layer of fluid on a planet', of: (s) => !!s.domain?.globe },
  'globe.air': { label: 'Air in many layers', of: (s) => airLayers(s.domain?.globe) > 0 },
  'globe.oneLayer': { label: 'One layer of fluid on a planet', of: (s) => !!s.domain?.globe && !airLayers(s.domain.globe) },
  'globe.smooth': { label: 'Weather whose ground cannot have mountains', of: (s) => !!s.domain?.globe && !HILLY_FLOWS.includes(s.domain.globe.flow ?? 'jet') },
  'globe.space': { label: 'A planet with the Earth’s land or with water in its air', of: (s) => !!s.domain?.globe && !!spaceOf(s.domain.globe) },
  'globe.bare': { label: 'A planet with neither the Earth’s land nor water in its air', of: (s) => !!s.domain?.globe && !spaceOf(s.domain.globe) },
  'globe.flat': { label: 'A planet without mountains', of: (s) => !!s.domain?.globe && (!HILLY_FLOWS.includes(s.domain.globe.flow ?? 'jet') || (s.domain.globe.terrain ?? flowStart(s.domain.globe).terrain ?? 'flat') === 'flat') },
  'globe.even': { label: 'A planet whose grid is even', of: (s) => !!s.domain?.globe && !globeZoomOf(s.domain.globe) },
  'globe.dry': { label: 'A planet without water in its air', of: (s) => !!s.domain?.globe && !moistAir(s.domain.globe) },
  'globe.noSea': { label: 'A planet without water in its air, or with the sea of the day’s weather', of: (s) => !!s.domain?.globe && (!moistAir(s.domain.globe) || s.domain.globe.flow === 'forecast') },
  'globe.unheated': { label: 'A planet that nothing heats', of: (s) => !!s.domain?.globe && (airLayers(s.domain.globe) ? !DRIVEN_FLOWS.includes(s.domain.globe.flow) : (s.domain.globe.heat ?? 'none') === 'none') },
  'globe.undriven': { label: 'Air in many layers that nothing drives', of: (s) => airLayers(s.domain?.globe) > 0 && !DRIVEN_FLOWS.includes(s.domain!.globe!.flow) },
  'globe.unstirred': { label: 'A planet without eddies', of: (s) => !!s.domain?.globe && (airLayers(s.domain.globe) > 0 || !((s.domain.globe.stir ?? 0) > 0)) },
  'domain.supports2d': { label: 'A setup that makes sense in 2D', of: (s) => s.domain?.supports2d ?? false },
  'domain.supports1d': { label: 'A setup that makes sense in 1D', of: (s) => s.domain?.supports1d ?? false },
  // What a 1D run does not take yet, or ever (sim.ts oneDimUnsupported, docs/numerics.md section 30).
  'oneD.blocked': {
    label: 'A rotating or accelerating frame, a shearing box, an orbit, a disk or a wind tunnel',
    of: (s) => {
      const ph = s.physics ?? {};
      const om = ph.rotation?.omega ?? [0, 0, 0];
      return om.some((v) => v !== 0) || (ph.frame ?? 'inertial') !== 'inertial' || !!ph.shear ||
        parts(s).some((p) => ['tunnel', 'orbit', 'disk'].includes(p.kind));
    },
  },
  // What a 1D run takes on the uniform grid alone, so far (sim.ts oneDimUnsupported): with an
  // adaptive mesh, or past 2048 cells (which run on blocks: sim.ts onBlocks).
  'oneD.blocksOnly': {
    label: 'A magnetic field (past 1024 cells), implicit pressure or the liquid (past 2048) on an adaptive mesh',
    of: (s) => {
      const ph = s.physics ?? {};
      const n = s.domain?.n ?? 0;
      const amr = (s.domain?.amr ?? 0) > 0;
      // (A uniform field's faces take one texel more than the grid: sim.ts UNIFORM_FIELD_MAX.)
      if (FACTS.magnetic.of(s) === true && (amr || n > 1024)) return true;
      return ((ph.pressure ?? 'explicit') === 'implicit' || eosKind(s) === 'liquid') && (amr || n > 2048);
    },
  },
  // A 1D run takes a star or point mass only at a spherical run's center (sim.ts oneDimUnsupported).
  'parts.starLine': { label: 'A star or a point mass', of: (s) => (count(s, (p) => p.kind === 'star') > 0 || (count(s, (p) => p.kind === 'mass') > 0 && s.domain?.geometry !== 'spherical')) },
  // Space in three dimensions: a 3D grid, or a 2D one in (R, z), whose cells are rings.
  'domain.space3': { label: '3D, or an axisymmetric (R, z) or spherical (r, theta) run', of: (s) => (s.domain?.ndim ?? 3) === 3 || ['cylindrical', 'spherical'].includes(s.domain?.geometry ?? 'cartesian') },
  // Where self-gravity is solved: in 3D, in 1D (a prefix sum, docs/numerics.md section 30), or in an
  // axisymmetric or spherical 2D run.
  'gravity.grid': { label: '3D or 1D, or an axisymmetric (R, z) or spherical (r, theta) run', of: (s) => (s.domain?.ndim ?? 3) !== 2 || ['cylindrical', 'spherical'].includes(s.domain?.geometry ?? 'cartesian') },
  'gravity.selfFlat': { label: 'Self-gravity', of: (s) => ['periodic', 'isolated'].includes(s.physics?.gravity ?? 'off') && !['cylindrical', 'spherical'].includes(s.domain?.geometry ?? 'cartesian') },
  'parts.starFlat': { label: 'A star', of: (s) => count(s, (p) => p.kind === 'star') > 0 && s.domain?.geometry !== 'cylindrical' },
  'domain.geometry': { label: 'Geometry', of: (s) => s.domain?.geometry ?? 'cartesian', say: (v) => (v === 'cylindrical' ? 'axisymmetric (R, z)' : String(v)) },
  'symmetric.x': { label: 'A setup symmetric under the x mirror', of: (s) => !!s.domain?.symmetric?.includes('x') },
  'symmetric.y': { label: 'A setup symmetric under the y mirror', of: (s) => !!s.domain?.symmetric?.includes('y') },
  'symmetric.z': { label: 'A setup symmetric under the z mirror', of: (s) => !!s.domain?.symmetric?.includes('z') },
  'symmetric.field': { label: 'A magnetic field symmetric under the mirrors, or none', of: (s) => !!s.domain?.symmetricField || !FACTS.magnetic.of(s) },
  'mesh.adaptive': { label: 'An adaptive mesh', of: (s) => (s.domain?.amr ?? 0) > 0 },
  'physics.reference': { label: 'Reference state', of: (s) => s.physics?.reference ?? 'off' },
  'physics.eos': { label: 'Equation of state', of: (s) => eosKind(s), say: (v) => EOS_LABELS[v as keyof typeof EOS_LABELS] ?? String(v) },
  'physics.relativity': { label: 'Relativity', of: (s) => s.physics?.relativity ?? 'off' },
  'eos.energy': { label: 'An equation of state with an energy', of: (s) => eosHasEnergy(eosKind(s) as never) },
  'eos.helmholtz': { label: 'The Helmholtz equation of state (white dwarf matter)', of: (s) => eosKind(s) === 'helmholtz' },
  'domain.curvilinear': { label: 'An axisymmetric (R, z) or spherical (r, theta) run', of: (s) => ['cylindrical', 'spherical'].includes(s.domain?.geometry ?? 'cartesian') },
  'eos.degenerate': { label: 'The degenerate or tabulated (Helmholtz) equation of state', of: (s) => ['degenerate', 'helmholtz'].includes(eosKind(s)) },
  'physics.gravity': { label: 'Gravity', of: (s) => s.physics?.gravity ?? 'off', say: (v) => ({ off: 'Off', constant: 'Constant', periodic: 'Self, periodic', isolated: 'Self, isolated' })[String(v)] ?? String(v) },
  'gravity.self': { label: 'Self-gravity', of: (s) => ['periodic', 'isolated'].includes(s.physics?.gravity ?? 'off') },
  'bc.periodic': { label: 'A periodic face', of: (s) => faces(s).some((b) => b === 0) },
  'bc.allPeriodic': { label: 'Every face periodic', of: (s) => faces(s).every((b) => b === 0) },
  // (Comoving coordinates take their units from the box's size in Mpc/h, and drop the document's: compile.ts scales.)
  'units': { label: 'Physical units', of: (s) => (s.physics?.cosmology ? !!s.physics.cosmology.boxMpc : !!s.domain?.units) },
  // What a flow is given as its units (compile.ts scales): the document's, which comoving coordinates set aside.
  'units.own': { label: 'Physical units of its own (not comoving coordinates)', of: (s) => !!s.domain?.units && !s.physics?.cosmology },
  // Physical units of any kind: the equations of state's physical scales then come from constants.
  'units.any': { label: 'Physical units', of: (s) => !!s.domain?.units },
  'species.nuclides': { label: 'Species that are all nuclides (they set the equation of state)', of: (s) => { const sp = s.physics?.species; return speciesNuclides(sp === 'aprox13' ? ['he4'] : sp) !== null; } },
  'species.fuelAsh': { label: 'The species fuel and ash', of: (s) => Array.isArray(s.physics?.species) && ['fuel', 'ash'].every((n) => (s.physics!.species as string[]).includes(n)) },
  'species.aprox13': { label: 'The 13 species of the burning network', of: (s) => s.physics?.species === 'aprox13' },
  // (Or only its first three: the run then watches for burning and stops for the switch to all thirteen, burn/watch.ts.)
  'species.network': { label: 'The 13 species of the burning network, or he4, c12 and o16 alone', of: (s) => s.physics?.species === 'aprox13' || (Array.isArray(s.physics?.species) && s.physics.species.join() === 'he4,c12,o16') },
  'burn.network': { label: 'Network burning', of: (s) => !!s.physics?.burn && 'network' in s.physics.burn },
  'radiation': { label: 'Radiation transport', of: (s) => (s.physics?.radiation ?? 'off') !== 'off' },
  'magnetic': { label: 'A magnetic field', of: (s) => parts(s).some((p) => p.kind === 'field' || (p.kind === 'star' && !!p.field) || (p.kind === 'disk' && !!p.loops) || !!flowDef(p)?.potential || !!flowDef(p)?.face) },
  'magnetic.cylindrical': { label: 'A magnetic field in an axisymmetric (R, z) run', of: (s) => s.domain?.geometry === 'cylindrical' && FACTS.magnetic.of(s) },
  'parts.mass': { label: 'A point mass', of: (s) => count(s, (p) => p.kind === 'mass' || (p.kind === 'star' && !!p.core)) > 0 },
  'parts.star': { label: 'A star', of: (s) => count(s, (p) => p.kind === 'star') > 0 },
  'parts.star.polytrope': { label: 'A polytropic star', of: (s) => count(s, (p) => p.kind === 'star' && p.type === 'polytrope') > 0 },
  'parts.star.white-dwarf': { label: 'A white dwarf', of: (s) => count(s, (p) => p.kind === 'star' && p.type === 'white-dwarf') > 0 },
  'parts.star.planet': { label: 'A planet', of: (s) => count(s, (p) => p.kind === 'star' && p.type === 'planet') > 0 },
  'eos.aneos': { label: 'The ANEOS equation of state (rock, iron and water)', of: (s) => eosKind(s) === 'aneos' },
  'parts.disk': { label: 'A disk', of: (s) => count(s, (p) => p.kind === 'disk') > 0 },
  'metric.evolve': { label: 'An evolving metric', of: (s) => !!s.physics?.metric?.evolve },
  'parts.puncture': { label: 'A black hole (puncture) or a relativistic star', of: (s) => count(s, (p) => p.kind === 'puncture' || p.kind === 'tov') > 0 },
  // What a run with an evolving metric does not take. Black holes in vacuum: the gas is not there
  // (the box drawn only shows the metric). A star: its gas and nothing else, one star, no holes beside it.
  'metric.blocked': {
    label: 'Gas physics, gravity, a magnetic field, radiation, species, an adaptive mesh or parts other than black holes or relativistic stars (two stars need the adaptive mesh)',
    of: (s) => {
      const ph = s.physics ?? {};
      return (ph.gravity ?? 'off') !== 'off' || !!ph.burn || !!ph.radiation || !!ph.cooling || !!ph.driving?.accel || !!ph.shear || !!ph.cosmology || !!ph.cutCells ||
        (!!ph.species && (ph.species === 'aprox13' || (Array.isArray(ph.species) && ph.species.length > 0))) ||
        // (An adaptive mesh: a star's gas takes one, in a whole box; the holes' metric has its own.)
        ((s.domain?.amr ?? 0) > 0 && (count(s, (p) => p.kind === 'tov') === 0 || !!s.domain?.symmetric || !!s.domain?.mirror || !!s.mesh?.timeBins)) ||
        parts(s).some((p) => p.kind !== 'puncture' && p.kind !== 'tov') ||
        (count(s, (p) => p.kind === 'tov') > 1 && !((s.domain?.amr ?? 0) > 0)) || (count(s, (p) => p.kind === 'tov') > 0 && count(s, (p) => p.kind === 'puncture') > 0);
    },
  },
  'parts.galaxy': { label: 'A galaxy\u2019s potential', of: (s) => count(s, (p) => p.kind === 'galaxy') > 0 },
  'parts.body': { label: 'A point mass or a star', of: (s) => count(s, (p) => p.kind === 'mass' || p.kind === 'star') > 0 },
  'parts.moving': { label: 'An obstacle that moves', of: (s) => parts(s).some((p) => p.kind === 'obstacle' && !!p.motion) },
  'species.any': { label: 'Species', of: (s) => !!s.physics?.species && (s.physics.species === 'aprox13' || (Array.isArray(s.physics.species) && s.physics.species.length > 0)) },
  'parts.damping': { label: 'A damping zone', of: (s) => count(s, (p) => (p.kind === 'disk' && !!p.damp) || (p.kind === 'tunnel' && (p.sponge ?? 0.1) > 0)) > 0 },
  // (A wind tunnel's liquid is solved with implicit pressure: parts/tunnel.ts.)
  'pressure.implicit': { label: 'Implicit pressure', of: (s) => (s.physics?.pressure ?? 'explicit') === 'implicit' || (eosKind(s) === 'liquid' && parts(s).some((p) => p.kind === 'tunnel')) },
  'physics.shear': { label: 'A shearing box', of: (s) => !!s.physics?.shear },
  'physics.cosmology': { label: 'Comoving coordinates', of: (s) => !!s.physics?.cosmology },
  'parts.flow.whole': { label: 'A flow that fills the box', of: (s) => count(s, (p) => !!flowDef(p)?.wholeBox) > 0 },
  'gravity.uniform': { label: 'A uniform field', of: (s) => uniformG(s).some((v) => v !== 0) },
  // A reference column (SimConfig.reference): a field along one axis, with walls or open faces across it.
  'gravity.column': {
    label: 'A uniform field along one axis of the grid, with walls or open faces across it',
    of: (s) => {
      const g = uniformG(s);
      const a = g.findIndex((v) => v !== 0);
      // (A 2D run takes its 2D faces where the document gives them.)
      const bc = (g.length === 2 ? s.domain?.bc2d : undefined) ?? s.domain?.bc ?? { lo: [1, 1, 1], hi: [1, 1, 1] };
      return g.filter((v) => v !== 0).length === 1 && bc.lo[a] !== 0 && bc.hi[a] !== 0;
    },
  },
  // What special-relativistic gas does not take yet (sim.ts relativityUnsupported).
  // A field with relativity runs as ideal MHD alone, Cartesian or in (R, z), so far (sim.ts relativityUnsupported).
  'relativity.field': {
    label: 'A magnetic field with curved coordinates other than (R, z), mirror symmetry, resistivity or species',
    of: (s) => FACTS.magnetic.of(s) === true && (!['cartesian', 'cylindrical'].includes(s.domain?.geometry ?? 'cartesian') || (s.domain?.symmetric?.length ?? 0) > 0 ||
      (s.physics?.resistivity ?? 0) > 0 || FACTS['species.any'].of(s) === true),
  },
  // The grids a black hole's metric does not run on yet (sim.ts relativityUnsupported).
  'relativity.grid': {
    label: 'A grid other than 3D Cartesian or axisymmetric (R, z)',
    of: (s) => {
      const nd = FACTS['domain.ndim'].of(s);
      const g = FACTS['domain.geometry'].of(s);
      return !((nd === 3 && g === 'cartesian') || (nd === 2 && g === 'cylindrical'));
    },
  },
  'relativity.blocked': {
    label: 'Burning, viscosity, conduction, driving, a rotating or accelerating frame, start-up damping, moving obstacles, partly filled cells, particles or debris tallies',
    of: (s) => {
      const ph = s.physics ?? {};
      const om = ph.rotation?.omega ?? [0, 0, 0];
      return !!ph.burn || (ph.viscosity ?? 0) > 0 || (ph.conductivity ?? 0) > 0 || (ph.driving?.accel ?? 0) > 0 ||
        om.some((v) => v !== 0) || (ph.frame ?? 'inertial') !== 'inertial' || (ph.startDamping?.rate ?? 0) > 0 || !!ph.cutCells;
    },
  },
  // What a gas stored as its deviation from a reference does not take yet (sim.ts refUnsupported).
  'reference.blocked': {
    label: 'Cooling, burning, viscosity, conduction, driving, a rotating or accelerating frame, tenuous-gas limits, start-up damping, obstacles, inflows, an orbit or a wind tunnel',
    of: (s) => {
      const ph = s.physics ?? {};
      const om = ph.rotation?.omega ?? [0, 0, 0];
      return (ph.cooling ?? 'off') !== 'off' || !!ph.burn || (ph.viscosity ?? 0) > 0 || (ph.conductivity ?? 0) > 0 || (ph.driving?.accel ?? 0) > 0 ||
        om.some((v) => v !== 0) || (ph.frame ?? 'inertial') !== 'inertial' || (ph.fluff?.rho ?? 0) > 0 || (ph.startDamping?.rate ?? 0) > 0 ||
        parts(s).some((p) => ['obstacle', 'inflow', 'tunnel', 'orbit'].includes(p.kind));
    },
  },
  'flow.quantum': { label: 'A fuzzy dark matter wavefunction', of: (s) => parts(s).some((p) => !!flowDef(p)?.quantum) },
  // What a fuzzy dark matter wavefunction (fdm/fdm_run.ts) does not take: there is no gas, only the wavefunction on a periodic uniform 3D cube.
  'quantum.blocked': {
    label: 'Gas physics, other parts, physical units, mirror symmetry, curved coordinates or an adaptive mesh',
    of: (s) => {
      const ph = s.physics ?? {};
      const om = ph.rotation?.omega ?? [0, 0, 0];
      return (s.domain?.geometry ?? 'cartesian') !== 'cartesian' ||
        (s.domain?.mirror !== undefined && s.domain.mirror !== 'none') ||
        !!s.domain?.units ||
        (s.domain?.amr ?? 0) > 0 ||
        (ph.eos ?? 'ideal') !== 'ideal' ||
        (ph.relativity ?? 'off') !== 'off' ||
        (ph.pressure ?? 'explicit') !== 'explicit' ||
        (ph.reference ?? 'off') !== 'off' ||
        !!ph.burn || (ph.radiation ?? 'off') !== 'off' || (ph.cooling ?? 'off') !== 'off' ||
        (ph.viscosity ?? 0) > 0 || (ph.conductivity ?? 0) > 0 || (ph.resistivity ?? 0) > 0 ||
        (ph.driving?.accel ?? 0) > 0 || !!ph.shear || !!ph.cosmology || !!ph.cutCells ||
        !!ph.sinks || !!ph.stars || !!ph.metric?.evolve ||
        om.some((v) => v !== 0) || (ph.frame ?? 'inertial') !== 'inertial' ||
        uniformG(s).some((v) => v !== 0) || (ph.startDamping?.rate ?? 0) > 0 ||
        FACTS['species.any'].of(s) === true ||
        parts(s).some((p) => !flowDef(p)?.quantum);
    },
  },
};

/** A setup's facts, all of them. */
export function factsOf(spec: SetupSpec): Record<string, Value> {
  return Object.fromEntries(Object.entries(FACTS).map(([k, f]) => [k, f.of(spec)]));
}

const holds = (r: Rule, facts: Record<string, Value>): boolean => {
  const v = facts[r.fact];
  return r.is === undefined ? v === true : Array.isArray(r.is) ? r.is.includes(v) : v === r.is;
};

const sayRule = (r: Rule, negate: boolean): string => {
  if (r.reason) return r.reason;
  const f = FACTS[r.fact];
  const want = r.is === undefined ? '' : `: ${(Array.isArray(r.is) ? r.is : [r.is]).map((v) => f?.say?.(v) ?? String(v)).join(' or ')}`;
  return `${negate ? 'Not available with' : 'Needs'} ${f?.label ?? r.fact}${want}`;
};

/** Why an option, choice or kind of part with these rules is not available in a setup with these facts (empty: it is). */
export function unavailable(o: { requires?: Rule[]; excludes?: Rule[] }, facts: Record<string, Value>): string[] {
  const out: string[] = [];
  for (const r of o.requires ?? []) if (!holds(r, facts)) out.push(sayRule(r, false));
  for (const r of o.excludes ?? []) if (holds(r, facts)) out.push(sayRule(r, true));
  return out;
}

const unavailableIn = unavailable;

// ---- a planet's own settings ----

/**
 * The settings of a layer of fluid on a planet (domain.globe). Its solver (src/sphere/) has its
 * own grid, gas and gravity, and takes no objects: nothing else of the table does
 * anything there. The dialog, its search, the check and the random generator all go by this list.
 */
const GLOBE_SETTINGS = /^(name|blurb|domain\.n|domain\.globe|domain\.globe\..+|physics\.cfl|run\.(tEnd|tDyn|startPaused)|view\.(mode|field|log|colormap|invert|lo|hi|pitch|yaw|relief|fromSpace|tilt|dist|contours|nContours|opacity|surfaceOpacity|fog|level|atHeight|airVolume|airHeight))$/;
/** Whether an option (by its whole path in the document) does anything on a planet. */
export const worksOnGlobe = (path: string): boolean => GLOBE_SETTINGS.test(path);
/** Whether the dialog leaves an option out of a setup with these facts: the setup has no use for it. */
export const hiddenOption = (o: Pick<Option, 'hide'>, path: string, facts: Record<string, Value>): boolean =>
  (facts['domain.globe'] ? !worksOnGlobe(path) : path.startsWith('domain.globe.')) || (!!o.hide && !!facts[o.hide]);

// ---- the table ----

const num = (min?: number, max?: number, extra: Partial<Extract<Control, { type: 'number' }>> = {}): Control => ({ type: 'number', ...(min !== undefined ? { min } : {}), ...(max !== undefined ? { max } : {}), ...extra });
const check: Control = { type: 'check' };
const pick = (...choices: (Choice | [Value, string, string?])[]): Control => ({ type: 'select', choices: choices.map((c) => (Array.isArray(c) ? { value: c[0], label: c[1], ...(c[2] ? { tip: c[2] } : {}) } : c)) });
/**
 * A select over a list of names kept elsewhere (the solver's Riemann solvers, the kinds of
 * star): a label, and any rules, for each name of the list and for no other. A name here that
 * the list lacks does not compile; one the list has and this lacks stops the page as it loads.
 */
function pickOf<T extends string>(kinds: readonly T[], ...choices: ((Choice & { value: T }) | [T, string, string?])[]): Control {
  const named = choices.map((c) => (Array.isArray(c) ? c[0] : c.value));
  const missing = kinds.filter((k) => !named.includes(k));
  if (missing.length || named.length !== kinds.length) throw new Error(`a menu of the option table does not match its list: ${missing.join(', ') || named.join(', ')}`);
  return pick(...choices);
}

const ENERGY: Rule[] = [{ fact: 'eos.energy' }];
const SELF: Rule[] = [{ fact: 'gravity.self' }];
const ADAPTIVE: Rule[] = [{ fact: 'mesh.adaptive' }];
const IN_3D: Rule[] = [{ fact: 'domain.ndim', is: 3 }];
/**
 * The Dimensions menu's choices past three: a box of a barotropic or ideal gas on the
 * D-dimensional solver (src/hyper/, domain.hyper), with walls or open faces, obstacles of its
 * own (domain.hyper.obstacles) and a uniform field, so far (src/hyper/shape.ts hyperUnsupported).
 */
const HYPER_ONLY = 'A box of more than three dimensions holds a gas, its own obstacles and a uniform field, so far';
const HYPER_DIMS: Choice[] = [6, 5, 4].map((D) => ({
  value: D,
  label: `${D}D`,
  requires: [
    { fact: 'physics.eos', is: ['barotropic', 'ideal'], reason: 'With the barotropic gas (isothermal or polytropic) or the ideal gas, so far' },
    { fact: 'physics.gravity', is: ['off', 'constant'], reason: HYPER_ONLY },
    { fact: 'physics.relativity', is: 'off', reason: HYPER_ONLY },
    { fact: 'domain.geometry', is: 'cartesian', reason: 'In Cartesian coordinates' },
  ],
  excludes: (['magnetic', 'radiation', 'species.any', 'parts.mass', 'parts.star', 'parts.disk', 'parts.body', 'parts.moving', 'parts.galaxy', 'parts.damping', 'physics.shear', 'physics.cosmology', 'flow.quantum'] as const).map((fact) => ({ fact, reason: HYPER_ONLY })),
}));
/** 3D, or 2D in (R, z): bodies of revolution about the axis. */
const IN_SPACE: Rule[] = [{ fact: 'domain.space3' }];
/** The mirror sets a domain may name (src/domain.ts mirrorAxes). */
const MIRRORS = ['none', 'x', 'y', 'z', 'xy', 'xz', 'yz', 'xyz'];
const NOT_PERIODIC: Rule[] = [{ fact: 'bc.periodic', reason: 'Not available with a periodic face: its gravity is not periodic' }];

export const BC_CHOICES: Choice[] = BOUNDARIES.map((b) => ({
  value: b.code,
  label: b.label,
  tip: b.tip,
  ...(b.periodic ? { excludes: [{ fact: 'physics.gravity', is: 'isolated' }, { fact: 'parts.body', reason: 'Not available with a point mass, a star or a disk: their gravity is not periodic' }] } : {}),
}));

export const OPTIONS: Option[] = [
  // ---- run: what the setup is called, and its clock ----
  { path: 'name', label: 'Name', tip: 'What the setup is called in the preset list and in its file', page: 'run', control: { type: 'text' }, apply: 'live' },
  { path: 'blurb', label: 'Description', tip: 'A sentence or two shown under the preset menu', page: 'run', control: { type: 'text', long: true }, apply: 'live' },
  { path: 'run.tEnd', label: 'End time', tip: 'The run pauses when it reaches this time. Empty runs on without end', page: 'run', control: num(0, undefined, { nullable: true, factor: 1.25, quantity: 'time' }), apply: 'live', default: null, linkKey: 'tend', cfg: 'tEnd' },
  { path: 'run.checkpointDt', label: 'Checkpoint every', tip: 'Time between checkpoints, when the page is asked to save them: the value the Time panel starts with', page: 'run', control: num(0, undefined, { factor: 2, quantity: 'time' }), apply: 'live' },
  { path: 'run.tDyn', label: 'Dynamical time', tip: 'The time over which the flow visibly changes (a star’s sqrt(R³ / G M), a binary’s period): a movie takes a frame every 600th of it by default', page: 'run', control: num(0, undefined, { factor: 2, quantity: 'time' }), apply: 'live' },
  { path: 'run.startPaused', label: 'Start paused', tip: 'The run waits, paused, for Run', page: 'run', control: check, apply: 'live', default: false },
  { path: 'physics.toolScale', label: 'Scale of the editing tools', tip: 'Least density and speed the editing tools (paint, push) measure their amounts against. They take the densest and fastest gas of the run, which leaves them nothing to go by in a box that holds next to nothing', page: 'run', apply: 'restart',
    control: { type: 'group', optional: true, fields: [
      { path: 'rho', label: 'Density', tip: 'The tools’ density scale is at least this', page: 'run', control: num(0, undefined, { factor: 2, quantity: 'density' }), apply: 'restart', default: 1 },
      { path: 'v', label: 'Speed', tip: 'The tools’ speed scale is at least this', page: 'run', control: num(0, undefined, { factor: 2, quantity: 'velocity' }), apply: 'restart', default: 1 },
    ] } },
  { path: 'view.mode', label: 'Opening view', tip: 'How the gas is drawn when the setup opens in 3D. On a planet, Volume is the globe and Slice its flat map', page: 'run', control: pickOf(VIEW_MODES, ['volume', 'Volume'], ['slice', 'Slice'], ['projection', 'Projection']), apply: 'live', default: 'volume' },
  { path: 'view.field', label: 'Opening field', tip: 'The quantity shown when the setup opens (the View panel’s Field, by its number)', page: 'run', control: num(0, FIELDS.length - 1, { integer: true, step: 1 }), apply: 'live', default: 0 },
  { path: 'view.log', label: 'Logarithmic colors', tip: 'The color scale the setup opens with', page: 'run', control: check, apply: 'live', default: true },
  { path: 'view.axis', label: 'Slice normal', tip: 'The axis the opening slice is perpendicular to (0 x, 1 y, 2 z)', page: 'run', control: pick([2, 'z'], [1, 'y'], [0, 'x']), apply: 'live', default: 2 },
  { path: 'view.colormap', label: 'Color ramp', tip: 'The color ramp the setup opens with', page: 'run', control: pick(...Object.keys(COLORMAPS).map((c): [string, string] => [c, c])), apply: 'live', default: 'inferno' },
  { path: 'view.invert', label: 'Invert the ramp', tip: 'The color ramp runs from its top to its bottom', page: 'run', control: check, apply: 'live', default: false },
  { path: 'view.lo', label: 'Color range from', tip: 'The lower end of a color range the setup opens with and holds, instead of one fitted to the data as the run goes (with the upper end; in code units, for the opening field)', page: 'run', control: num(), apply: 'live' },
  { path: 'view.hi', label: 'Color range to', tip: 'The upper end of that color range: held only when it is above the lower end', page: 'run', control: num(), apply: 'live' },
  { path: 'view.pitch', label: 'Camera elevation', tip: 'Elevation of the volume view’s camera when the setup opens, in radians', page: 'run', control: num(-1.5, 1.5, { step: 0.05 }), apply: 'live', default: 0.45 },
  { path: 'view.yaw', label: 'Camera direction', tip: 'Where the volume view’s camera stands around the vertical axis when the setup opens, in radians from x toward y. Over a planet it is the longitude in the middle of the view: -1.2 is 69° west', page: 'run', control: num(-3.2, 3.2, { step: 0.05 }), apply: 'live', default: 0.7 },
  { path: 'view.dist', label: 'Camera distance', tip: 'Distance of the volume view’s camera from the point it orbits when the setup opens, in box lengths', page: 'run', control: num(MIN_DIST, MAX_DIST, { step: 0.1 }), apply: 'live', default: 2.6 },
  { path: 'view.minRho', label: 'Least density drawn', tip: 'The volume view’s cut when the setup opens: density below this fraction of the way up the log range is not drawn', page: 'run', control: num(0, 1, { step: 0.05 }), apply: 'live', default: 0 },
  { path: 'view.opacity', label: 'Fog opacity', tip: 'Opacity of the volume view’s fog when the setup opens', page: 'run', control: num(1, 300, { step: 5 }), apply: 'live', default: 100 },
  { path: 'view.fog', label: 'Fog', tip: 'The volume view draws the gas as fog when the setup opens (off leaves the isosurfaces alone)', page: 'run', control: check, apply: 'live', default: true },
  { path: 'view.contours', label: 'Contours', tip: 'Contour lines, isosurfaces in the volume view, when the setup opens', page: 'run', control: check, apply: 'live', default: false },
  { path: 'view.nContours', label: 'How many contours', tip: 'The number of contours (isosurfaces in the volume view) when the setup opens', page: 'run', control: num(1, MAX_CONTOURS, { integer: true, step: 1 }), apply: 'live', default: 8 },
  { path: 'view.level', hide: 'globe.oneLayer', label: 'Level shown', tip: 'Air in many layers on a planet: the pressure the view is cut at when the setup opens, in hPa (or its height in km, below)', page: 'run', control: num(0, 1100, { step: 10 }), apply: 'live', default: 850, requires: [{ fact: 'globe.air', reason: 'For a planet’s air in many layers' }] },
  { path: 'view.atHeight', hide: 'globe.oneLayer', label: 'Level by height', tip: 'The level above is a height above sea level in km, and not a pressure', page: 'run', control: check, apply: 'live', default: false, requires: [{ fact: 'globe.air', reason: 'For a planet’s air in many layers' }] },
  { path: 'view.relief', hide: 'globe.flat', label: 'Relief', tip: 'The planet opens with its mountains shaded and its coasts drawn over the colors', page: 'run', control: check, apply: 'live', default: false, requires: [{ fact: 'domain.globe', reason: 'For a planet' }] },
  { path: 'view.fromSpace', hide: 'globe.bare', label: 'From space', tip: 'The globe opens as it looks from space: land and sea in their own colors, clouds where the air is damp, and the rain over them', page: 'run', control: check, apply: 'live', default: false, requires: [{ fact: 'globe.space', reason: 'For a planet with the Earth’s land, or with water in its air' }] },
  { path: 'view.tilt', label: 'Camera tilt', tip: 'How far a globe’s camera leans toward the horizon when the setup opens, in radians, over the place in the middle of the view. 0 looks straight down', page: 'run', control: num(0, MAX_TILT, { step: 0.05 }), apply: 'live', default: 0, requires: [{ fact: 'domain.globe', reason: 'For a planet' }] },
  { path: 'view.airVolume', hide: 'globe.oneLayer', label: 'Air in depth', tip: 'The globe opens with the whole depth of the air over it, as fog or (with contours) as surfaces of equal value, and not cut at one level', page: 'run', control: check, apply: 'live', default: false, requires: [{ fact: 'globe.air', reason: 'For a planet’s air in many layers' }] },
  { path: 'view.airHeight', hide: 'globe.oneLayer', label: 'Height exaggeration', tip: 'How many times taller than it is the air in depth is drawn', page: 'run', control: num(1, MAX_AIR_HEIGHT, { step: 1 }), apply: 'live', default: 40, requires: [{ fact: 'globe.air', reason: 'For a planet’s air in many layers' }] },
  { path: 'view.surfaceOpacity', label: 'Isosurface opacity', tip: 'How opaque the volume view’s isosurfaces are when the setup opens', page: 'run', control: num(0.01, 1, { step: 0.05 }), apply: 'live', default: 0.5 },

  // ---- domain and grid ----
  { path: 'domain.ndim', label: 'Dimensions', tip: 'One to six dimensions. A 2D run is one layer of cells in x and y; a 1D run one row along x (or r, or R), drawn repeated across the axis it does not resolve. Past three, a box of a barotropic or ideal gas whose axes past z are w, v and u; the page shows the 3D cut through it at a place along each. A document writes those as domain.hyper.dims, with domain.ndim 3, and the faces along w, v and u (periodic unless domain.hyper.bc says otherwise) and the obstacles in it (balls, cylinders, boxes and tori in its own coordinates) in domain.hyper too (plans/four-dimensional.md)', page: 'domain', control: pick(...HYPER_DIMS, { value: 3, label: '3D', excludes: [{ fact: 'domain.geometry', is: ['cylindrical'] }] }, { value: 2, label: '2D', requires: [{ fact: 'domain.supports2d', reason: 'This setup is three-dimensional (its file says it does not make sense in 2D)' }], excludes: [{ fact: 'gravity.selfFlat', reason: 'Not available with self-gravity (but an axisymmetric (R, z) or spherical run has it)' }, { fact: 'parts.starFlat', reason: 'Not available with a star (but an axisymmetric (R, z) run takes one on its axis)' }] }, { value: 1, label: '1D', requires: [{ fact: 'domain.supports1d', reason: 'This setup is not one-dimensional (its file does not say it makes sense in 1D)' }], excludes: [{ fact: 'oneD.blocked', reason: 'Not available in 1D (docs/numerics.md section 30)' }, { fact: 'oneD.blocksOnly', reason: 'In 1D a magnetic field (up to 1024 cells), implicit pressure and the liquid (up to 2048) are on the uniform grid only, so far' }, { fact: 'parts.starLine', reason: 'Not available with a star, or with a point mass anywhere but a spherical run’s center' }] }), apply: 'restart', linkKey: 'dim' },
  { path: 'domain.n', label: 'Resolution', tip: 'Cells across the box; on an adaptive mesh, at its finest level (up to 16384 in 2D, 262144 in 1D)', page: 'domain', control: num(16, 262144, { integer: true, factor: 2 }), apply: 'restart', linkKey: 'n' },
  { path: 'domain.hyper.precision', label: 'Precision', tip: 'A box of more than three dimensions: how its state is stored. Half precision (f16, about three significant digits) halves the memory, so a box of twice the cells fits: 128^4 in 8.6 GB rather than 17. Every step is still computed in single precision, and its result rounded up or down at random, weighted by nearness, so that the rounding does not drift: at 64^4 the stirred 4D box’s Mach number and density spread agree with single precision within 0.2%. Needs a GPU with shader-f16 (most desktop GPUs)', page: 'domain', control: pick(['f32', 'Single (f32)', 'Four bytes a value'], ['f16', 'Half (f16)', 'Two bytes a value: half the memory']), apply: 'restart', default: 'f32', show: { path: 'domain.ndim', is: [4, 5, 6] } },
  { path: 'domain.globe.flow', label: 'Weather', tip: 'A layer of fluid over a whole planet: the wind it starts with. A jet of westerly wind at northern middle latitudes, which a small hill in the layer sets meandering (Galewsky, Scott and Polvani 2004); a steady wind around the planet’s axis (test 2 of Williamson and coauthors 1992); that wind over a mountain (their test 5); a layer at rest, for the heating and the eddies below to stir; jets that blow east and west by turns, with a great spot and small storms between two of them; air in many layers, warm at the equator and cold at the poles, whose jets break up into storms (Ullrich and coauthors 2014); the same air with heating and drag, which keep it going into a climate (Held and Suarez 1994); a weak round storm over a warm sea in air full of vapor, which grows into a hurricane (Reed and Jablonowski 2012); such a storm in the Atlantic, with winds that carry it toward North America; a hot Jupiter’s air in many layers, at rest until the star that stands over one side heats it (Menou and Rauscher 2009); or Jupiter’s air in many layers, with a great spot that is strongest high up and fades above and below; or the Earth’s real weather, as NOAA’s forecast system finds it every six hours, fetched when the run loads', page: 'domain', control: pick(['jet', 'Jet stream'], ['zonal', 'Steady wind'], ['mountain', 'Wind over a mountain'], ['rest', 'At rest'], ['spot', 'Great spot'], ['storms', 'Storm track (many layers)'], ['cyclone', 'A hurricane over a warm sea'], ['atlantic', 'A hurricane in the Atlantic'], ['climate', 'Heated Earth (many layers)'], ['hotair', 'Hot Jupiter (many layers)'], ['deepspot', 'Great spot (many layers)'], ['forecast', 'The Earth’s weather now']), apply: 'restart', default: 'jet', requires: [{ fact: 'domain.globe', reason: 'For a layer of fluid on a planet' }] },
  { path: 'domain.globe.peak', label: 'Jet speed (m/s)', tip: 'The jets’ top speed, or that of the wind that meets a mountain. A jet stream faster than the layer can hold in balance starts slower', page: 'domain', control: num(0, 200, { step: 5 }), apply: 'restart', default: 80, show: { path: 'domain.globe.flow', is: ['jet', 'mountain', 'spot', 'deepspot'] }, requires: [{ fact: 'domain.globe', reason: 'For a layer of fluid on a planet' }] },
  { path: 'domain.globe.bump', label: 'Hill (m)', tip: 'The height of the hill in the depth of the layer that sets the jet’s instability off; 0 leaves the jet alone', page: 'domain', control: num(0, 1000, { step: 20 }), apply: 'restart', default: 120, show: { path: 'domain.globe.flow', is: ['jet'] }, requires: [{ fact: 'domain.globe', reason: 'For a layer of fluid on a planet' }] },
  { path: 'domain.globe.spot', label: 'Spot’s wind (m/s)', tip: 'The strongest wind around the great spot. A storm stronger than the layer can hold in balance starts weaker', page: 'domain', control: num(0, 300, { step: 10 }), apply: 'restart', default: 100, show: { path: 'domain.globe.flow', is: ['spot', 'deepspot'] }, requires: [{ fact: 'domain.globe', reason: 'For a layer of fluid on a planet' }] },
  { path: 'domain.globe.layers', label: 'Layers of air', tip: 'How many layers the air is cut into from the ground to the top, thinnest at both ends. Layers rise, sink, thin and thicken as the air moves. Each adds as many cells again', page: 'domain', control: num(5, 60, { integer: true, step: 1 }), apply: 'restart', default: 30, show: { path: 'domain.globe.flow', is: ['storms', 'climate', 'cyclone', 'atlantic', 'forecast', 'hotair', 'deepspot'] }, requires: [{ fact: 'domain.globe', reason: 'For a layer of fluid on a planet' }] },
  { path: 'domain.globe.push', label: 'Push (m/s)', tip: 'A gust of wind on the northern jet, a tenth of the planet’s radius wide, that sets the storms off; 0 leaves the jets in balance. The heated Earth has one in each half', page: 'domain', control: num(0, 20, { step: 0.5 }), apply: 'restart', default: 1, show: { path: 'domain.globe.flow', is: ['storms', 'climate'] }, requires: [{ fact: 'domain.globe', reason: 'For a layer of fluid on a planet' }] },
  { path: 'domain.globe.warm', label: 'Equator (K)', tip: 'The temperature of the air near the ground at the equator. The contrast with the poles drives the jets: a larger one makes them faster and the storms stronger', page: 'domain', control: num(220, 340, { step: 5 }), apply: 'restart', default: 310, show: { path: 'domain.globe.flow', is: ['storms', 'climate'] }, requires: [{ fact: 'domain.globe', reason: 'For a layer of fluid on a planet' }] },
  { path: 'domain.globe.cold', label: 'Poles (K)', tip: 'The temperature of the air near the ground at the poles, at most 120 K below the equator’s', page: 'domain', control: num(180, 340, { step: 5 }), apply: 'restart', default: 240, show: { path: 'domain.globe.flow', is: ['storms', 'climate'] }, requires: [{ fact: 'domain.globe', reason: 'For a layer of fluid on a planet' }] },
  { path: 'domain.globe.moist', label: 'Water in the air', tip: 'The air holds water vapor. It rains where there is too much for its temperature, and the heat that this frees makes storms stronger. The sea gives back vapor and heat, and land gives none. Without it the air is dry', page: 'domain', control: check, apply: 'restart', default: false, show: { path: 'domain.globe.flow', is: ['storms', 'climate'] }, requires: [{ fact: 'domain.globe', reason: 'For a layer of fluid on a planet' }] },
  { path: 'domain.globe.vertical', label: 'Vertical acceleration', tip: 'The air can speed up and down, as it does in thunderstorms, over steep mountains and wherever the cells are smaller than about 10 km. Off: the pressure at every height is the weight of the air above it, as in models of the whole globe. That hardly differs in larger cells, and each step takes some 60% of the time', page: 'domain', control: check, apply: 'restart', default: false, show: { path: 'domain.globe.flow', is: ['storms', 'climate', 'cyclone', 'atlantic', 'forecast', 'hotair', 'deepspot'] }, requires: [{ fact: 'domain.globe', reason: 'For a layer of fluid on a planet' }] },
  { path: 'domain.globe.clouds', hide: 'globe.dry', label: 'Clouds and falling rain', tip: 'Water that condenses makes clouds, which go with the wind. Cloud turns to rain, or to snow where it is cold, which falls through the air at its own speed and evaporates where the air is dry. Off: all that condenses reaches the ground at once, and there are no clouds', page: 'domain', control: check, apply: 'restart', default: false, show: { path: 'domain.globe.flow', is: ['storms', 'climate', 'cyclone', 'atlantic', 'forecast'] }, requires: [{ fact: 'domain.globe', reason: 'For a layer of fluid on a planet' }] },
  { path: 'domain.globe.cooling', hide: 'globe.dry', label: 'Cooling to space (K a day)', tip: 'How fast the air cools by the heat it radiates to space, less the sunlight it takes in: the same at every place and hour under some 12 km. For the whole Earth it is about 1.1 K a day. Without it the air of a run grows warmer as rain heats it, and showers die out', page: 'domain', control: num(0, 5, { step: 0.1 }), apply: 'restart', default: 0, show: { path: 'domain.globe.flow', is: ['storms', 'cyclone', 'atlantic', 'forecast'] }, requires: [{ fact: 'domain.globe', reason: 'For a layer of fluid on a planet' }] },
  { path: 'domain.globe.sea', hide: 'globe.noSea', label: 'Sea (K)', tip: 'The temperature of the sea, which does not change: 302 K is 29 °C. A lone hurricane’s sea is as warm everywhere; that in the Atlantic falls from this at the equator to 292 K; that under a storm track or a heated Earth is this warm at the equator and 271 K at the poles', page: 'domain', control: num(275, 308, { step: 1 }), apply: 'restart', default: 300, requires: [{ fact: 'domain.globe', reason: 'For a layer of fluid on a planet' }] },
  { path: 'domain.globe.depth', label: 'First storm (hPa)', tip: 'How far the pressure at the center of the weak storm at the start lies below the air around it. Its winds are in balance with it: 20 m/s for 11 hPa', page: 'domain', control: num(0, 40, { step: 1 }), apply: 'restart', default: 11.15, show: { path: 'domain.globe.flow', is: ['cyclone', 'atlantic'] }, requires: [{ fact: 'domain.globe', reason: 'For a layer of fluid on a planet' }] },
  { path: 'domain.globe.stormLat', label: 'Storm’s latitude', tip: 'Where the weak storm starts, in degrees north. The winds around it stay as they are: a storm that starts elsewhere takes another path', page: 'domain', control: num(5, 40, { step: 0.5 }), apply: 'restart', default: 20.5, show: { path: 'domain.globe.flow', is: ['atlantic'] }, requires: [{ fact: 'domain.globe', reason: 'For a layer of fluid on a planet' }] },
  { path: 'domain.globe.stormLon', label: 'Storm’s longitude', tip: 'Where the weak storm starts, in degrees east: less than 0 is west of Greenwich', page: 'domain', control: num(-180, 180, { step: 0.5 }), apply: 'restart', default: -56.5, show: { path: 'domain.globe.flow', is: ['atlantic'] }, requires: [{ fact: 'domain.globe', reason: 'For a layer of fluid on a planet' }] },
  { path: 'domain.globe.back', label: 'Start earlier (hours)', tip: 'How many hours before NOAA’s newest analysis of the weather the run starts, in steps of six: 0 for a forecast. Started a day or two back, a run can be compared with what the weather did. (A setup file can also name the time, as in domain.globe.cycle "2026-12-31T12", in UTC)', page: 'domain', control: num(0, 240, { step: 6 }), apply: 'restart', default: 0, show: { path: 'domain.globe.flow', is: ['forecast'] }, requires: [{ fact: 'domain.globe', reason: 'For a layer of fluid on a planet' }] },
  { path: 'domain.globe.coarse', label: 'Coarser starting weather', tip: 'Start from NOAA’s analysis at points every half a degree (55 km), not every quarter (28 km). The page then fetches some 20 MB, not 65: for a slow connection or a phone', page: 'domain', control: check, apply: 'restart', default: false, show: { path: 'domain.globe.flow', is: ['forecast'] }, requires: [{ fact: 'domain.globe', reason: 'For a layer of fluid on a planet' }] },
  { path: 'domain.globe.regional', label: 'Start with observed rain', tip: 'Around the place, start from NOAA’s 3 km analysis of the United States, which takes in what the weather radars see: the air starts with its clouds and rain bands in it. For places in the contiguous United States and just around it; elsewhere it changes nothing. The page fetches some 75 MB more', page: 'domain', control: check, apply: 'restart', default: false, show: { path: 'domain.globe.flow', is: ['forecast'] }, requires: [{ fact: 'domain.globe', reason: 'For a layer of fluid on a planet' }] },
  { path: 'domain.globe.dayside', label: 'Day side (K)', tip: 'How much warmer than the planet’s mean the star would make the air near the bottom right under it, if the wind carried no heat away. The far side is pulled as far below the mean. The contrast fades with height', page: 'domain', control: num(0, 600, { step: 25 }), apply: 'restart', default: 300, show: { path: 'domain.globe.flow', is: ['hotair'] }, requires: [{ fact: 'domain.globe', reason: 'For a layer of fluid on a planet' }] },
  { path: 'domain.globe.deep', label: 'Deep wind (m/s)', tip: 'An extra wind to the east under the spot, strongest at the bottom of the air. It makes up for the change of the planet’s spin with latitude, which would otherwise break the spot up into waves within days. A wind that would leave the air top-heavy starts weaker', page: 'domain', control: num(0, 300, { step: 10 }), apply: 'restart', default: 200, show: { path: 'domain.globe.flow', is: ['deepspot'] }, requires: [{ fact: 'domain.globe', reason: 'For a layer of fluid on a planet' }] },
  { path: 'domain.globe.zoom', label: 'Zoomed-in grid', tip: 'How many times smaller the cells are at one place on the planet than on an even grid of as many cells. They grow smoothly away from it, to as many times larger on the far side. The step is set by the smallest cells: twice the zoom takes twice the steps. 1 keeps the cells even', page: 'domain', control: num(1, MAX_ZOOM, { step: 0.5 }), apply: 'restart', default: 1, requires: [{ fact: 'domain.globe', reason: 'For a layer of fluid on a planet' }] },
  { path: 'domain.globe.zoomLat', hide: 'globe.even', label: 'Zoomed latitude', tip: 'The place that the small cells crowd around, in degrees north', page: 'domain', control: num(-90, 90, { step: 0.01 }), apply: 'restart', default: 0, requires: [{ fact: 'domain.globe', reason: 'For a layer of fluid on a planet' }] },
  { path: 'domain.globe.zoomLon', hide: 'globe.even', label: 'Zoomed longitude', tip: 'The place that the small cells crowd around, in degrees east: less than 0 is west of Greenwich', page: 'domain', control: num(-180, 180, { step: 0.01 }), apply: 'restart', default: 0, requires: [{ fact: 'domain.globe', reason: 'For a layer of fluid on a planet' }] },
  { path: 'domain.globe.radius', label: 'Radius (km)', tip: 'The planet’s radius: 6371 km for the Earth, 71,492 for Jupiter', page: 'domain', control: num(1000, 200000, { step: 1000 }), apply: 'restart', default: 6371.22, requires: [{ fact: 'domain.globe', reason: 'For a layer of fluid on a planet' }] },
  { path: 'domain.globe.day', label: 'Turns once in (hours)', tip: 'The time the planet takes to turn once, against the stars. A planet that turns faster has narrower jets and smaller storms', page: 'domain', control: num(2, 5000, { step: 1 }), apply: 'restart', default: 23.934, requires: [{ fact: 'domain.globe', reason: 'For a layer of fluid on a planet' }] },
  { path: 'domain.globe.wave', hide: 'globe.air', label: 'Wave speed (m/s)', tip: 'The speed of long waves in the layer: the root of gravity times the mean depth. Over twice the spin it is the deformation radius, the size that storms settle to', page: 'domain', control: num(50, 5000, { step: 50 }), apply: 'restart', default: 313.16, requires: [{ fact: 'domain.globe', reason: 'For a layer of fluid on a planet' }] },
  { path: 'domain.globe.heat', hide: 'globe.air', label: 'Heating', tip: 'The depth of the layer that heating and cooling pull it toward. A thicker layer stands for warmer air. Even: the mean depth everywhere. Locked: a planet that keeps one face to its star, thick under the star and thin on the night side. Turning: the star goes around the sky once a turn. Equator: thick at the equator and thin at the poles', page: 'domain', control: pick(['none', 'Off'], ['even', 'Even'], ['locked', 'Locked to star'], ['sun', 'Turning under star'], ['equator', 'Warm equator']), apply: 'restart', default: 'none', requires: [{ fact: 'domain.globe', reason: 'For a layer of fluid on a planet' }] },
  { path: 'domain.globe.contrast', hide: 'globe.air', label: 'Heating contrast', tip: 'How far the depth that heating asks for rises above the mean where it is warmest, in mean depths (a warm equator: from pole to equator). Above 1, a planet locked to its star would lose all of the layer on its night side but for the wind that feeds it: it is held near a hundredth of the mean depth', page: 'domain', control: num(0, 1.5, { step: 0.05 }), apply: 'restart', default: 0.2, show: { path: 'domain.globe.heat', is: ['locked', 'sun', 'equator'] }, requires: [{ fact: 'domain.globe', reason: 'For a layer of fluid on a planet' }] },
  { path: 'domain.globe.tRad', hide: 'globe.unheated', label: 'Heating time (days)', tip: 'The days (of 24 hours) the depth of the layer, or the temperature of air in many layers, takes to follow the heating. The heated Earth’s air near the ground at the equator follows ten times sooner', page: 'domain', control: num(0.01, 10000, { step: 0.1 }), apply: 'restart', default: 1, requires: [{ fact: 'domain.globe', reason: 'For a layer of fluid on a planet' }] },
  { path: 'domain.globe.tDrag', hide: 'globe.undriven', label: 'Drag time (days)', tip: 'The days that drag takes to stop a wind; 0 for no drag. In air of many layers it acts near the ground, and fades out by a height of some 3 km on the heated Earth and at the top on the hot Jupiter', page: 'domain', control: num(0, 100000, { step: 1 }), apply: 'restart', default: 0, requires: [{ fact: 'domain.globe', reason: 'For a layer of fluid on a planet' }] },
  { path: 'domain.globe.terrain', hide: 'globe.smooth', label: 'Ground', tip: 'Level; a lone round mountain 2000 m high at 30° north and 90° west (test 5 of Williamson and coauthors 1992); or the Earth’s land, at the mean height of every square of a degree (ETOPO1, from NOAA). Mountains turn the wind aside and set off waves in it', page: 'domain', control: pick(['flat', 'Level'], ['mountain', 'A mountain'], ['earth', 'The Earth’s land']), apply: 'restart', default: 'flat', requires: [{ fact: 'domain.globe', reason: 'For a layer of fluid on a planet' }] },
  { path: 'domain.globe.relief', hide: 'globe.flat', label: 'Relief', tip: 'How many times its own height the ground has. One layer of fluid must cover its mountains: they are held to 0.6 of its mean depth', page: 'domain', control: num(0, 2, { step: 0.1 }), apply: 'restart', default: 1, requires: [{ fact: 'domain.globe', reason: 'For a layer of fluid on a planet' }] },
  { path: 'domain.globe.stir', hide: 'globe.air', label: 'Eddies (m/s in a day)', tip: 'Random eddies that stir the layer everywhere, as storms rising from below do: the rms wind they would raise from rest in a day', page: 'domain', control: num(0, 100, { step: 1 }), apply: 'restart', default: 0, requires: [{ fact: 'domain.globe', reason: 'For a layer of fluid on a planet' }] },
  { path: 'domain.globe.eddies', hide: 'globe.unstirred', label: 'Eddies around', tip: 'How many waves of those eddies go around the planet', page: 'domain', control: num(4, 85, { integer: true, step: 1 }), apply: 'restart', default: 42, requires: [{ fact: 'domain.globe', reason: 'For a layer of fluid on a planet' }] },
  { path: 'domain.amr', hide: 'domain.hyper', label: 'Refinement', tip: 'Adaptive mesh: levels of refinement below the coarsest grid. 0 puts every cell at the full resolution', page: 'domain', control: num(0, MAX_AMR_LEVELS, { integer: true, step: 1 }), apply: 'restart', linkKey: 'amr',
    excludes: [{ fact: 'physics.reference', is: ['uniform', 'column'], reason: 'Not with a reference state, which is on the uniform grid only, so far: turn Reference state off (Solver page) to refine' }, { fact: 'flow.quantum', reason: 'The spectral solver needs a uniform grid' }] },
  { path: 'domain.box', label: 'Box size', tip: 'Side of the box, in code units: the domain is a cube of this side centered on the origin', page: 'domain', control: num(1e-12, 1e30, { factor: 2, quantity: 'length' }), apply: 'restart', default: 1 },
  { path: 'domain.geometry', hide: 'domain.hyper', label: 'Geometry', tip: 'Cartesian, or a 2D body of revolution about the y axis, in (R, z): x is then R from the axis (the lower x face) to the box side, and cells are rings; or in (r, theta): x is then r from the inner radius to the box side, y theta from pole to pole. In 3D, spherical is (r, theta, phi) over the half of space x > 0, with cones about the poles left out (Polar cut)', page: 'domain', apply: 'restart', default: 'cartesian',
    control: pick({ value: 'cartesian', label: 'Cartesian' }, { value: 'cylindrical', label: 'Axisymmetric (R, z)', requires: [{ fact: 'domain.ndim', is: [1, 2], reason: 'An axisymmetric run is two-dimensional, or one-dimensional in R' }] }, { value: 'spherical', label: 'Spherical (r, theta[, phi])' }) },
  { path: 'domain.rMin', hide: 'domain.hyper', label: 'Inner radius', tip: 'A spherical (r, theta) run: the radius of its inner face (above zero); the box side is then its outer radius', page: 'domain', control: num(1e-12, 1e30, { factor: 2, quantity: 'length' }), apply: 'restart', default: 0.01 },
  { path: 'domain.thetaCut', hide: 'domain.hyper', label: 'Polar cut (degrees)', tip: 'A 3D spherical run (r, theta, phi): the half-angle of the cones about the poles (the z axis) left out of the grid, their surfaces reflecting walls. The grid covers the half of space x > 0 (phi from -90 to 90 degrees, the plane x = 0 a plane of symmetry), best resolved about the equator, where a jet along x goes. Wider cuts allow longer steps: the cells next to them are sin(cut) as wide in phi as at the equator', page: 'domain', control: num(1, 28, { step: 1 }), apply: 'restart', default: 10 },
  { path: 'domain.logR', hide: 'domain.hyper', label: 'Logarithmic in r', tip: 'A spherical (r, theta) run: cells spaced evenly in ln r, so that they stay about as long as they are wide, rather than evenly in r', page: 'domain', control: check, apply: 'restart', default: false },
  { path: 'domain.symmetric', hide: 'domain.hyper', label: 'Symmetric under', tip: 'The mirrors (planes through the origin, named by the axis normal to each) the setup is symmetric under: a run may then compute only the part above them', page: 'domain', apply: 'live', default: 'none',
    control: pick(...MIRRORS.map((m): [Value, string] => [m, m === 'none' ? 'No mirror' : m.split('').join(', ')])) },
  { path: 'domain.symmetricField', hide: 'domain.hyper', label: 'Field symmetric too', tip: 'The magnetic field is symmetric under those mirrors as well (a vector potential odd in its normal component and even in the others)', page: 'domain', control: check, apply: 'live', default: false },
  { path: 'domain.mirror', hide: 'domain.hyper', label: 'Mirror symmetry', tip: 'Compute only the part of a symmetric setup above its planes of symmetry, each mirrored axis’s lower face a plane of symmetry; the totals are those of the whole. With every axis mirrored (an octant in 3D, a quadrant in 2D) each runs from 0 to the box side: twice the resolution for the same cells. With only some (a half, or a quadrant in 3D) those run from 0 to half the box with half the cells: the same cube as without mirrors, at half or a quarter of the cost', page: 'domain', apply: 'restart', default: 'none', linkKey: 'sym', cfg: 'symmetry',
    control: pick(...MIRRORS.map((m): Choice => ({
      value: m,
      label: m === 'none' ? 'Whole box' : m === 'xyz' ? 'Octant (x, y, z)' : m === 'xy' ? 'Quadrant (x, y)' : `Mirrored in ${m.split('').join(', ')}`,
      requires: m === 'none' ? [] : [
        ...m.split('').map((a): Rule => ({ fact: `symmetric.${a}`, reason: `The setup is not symmetric under the ${a} mirror` })),
        ...(m.includes('z') ? IN_3D : []),
        { fact: 'symmetric.field', reason: 'The magnetic field is not symmetric under the mirrors' },
      ],
    }))) },
  { path: 'domain.supports1d', hide: 'domain.hyper', label: 'Makes sense in 1D', tip: 'The setup can also run on a 1D grid: along x, or along r or R in a spherical or axisymmetric run', page: 'domain', control: check, apply: 'live', default: false },
  { path: 'domain.supports2d', hide: 'domain.hyper', label: 'Makes sense in 2D', tip: 'The setup can also run on a 2D (x, y) grid. Without it the setup is three-dimensional only', page: 'domain', control: check, apply: 'live', default: false },
  { path: 'domain.units', label: 'Physical units', tip: 'What one code unit is, for a setup that stands for something real: a length and a mass (the time unit then makes G = 1), or a length, a density and a velocity. Without them the setup is scale free and shown in code units', page: 'domain', apply: 'restart',
    control: { type: 'group', optional: true,
      forms: { label: 'Defined by', tip: 'What fixes the unit system besides its length', choices: [
        { value: 'mass', label: 'Length and mass', tip: 'A length and a mass: the time unit is the one that makes G = 1, for gravity', keys: ['mass'] },
        { value: 'flow', label: 'Length, density and velocity', tip: 'A length, a density and a velocity: the time unit is the length over the velocity, for gas with no gravity to set the clock', keys: ['density', 'velocity'] },
      ] },
      fields: [
      { path: 'name', label: 'Name', tip: 'A name for the unit system', page: 'domain', control: { type: 'text' }, apply: 'live', default: 'custom' },
      { path: 'length.value', label: 'Length', tip: 'This many of the unit beside it are one code unit of length', page: 'domain', control: num(1e-300, 1e300, { factor: 2 }), apply: 'restart', default: 1 },
      { path: 'length.unit', label: 'Length unit', tip: 'The unit of the length', page: 'domain', control: pick(...LENGTH_UNITS.map((u): [Value, string] => [u, u])), apply: 'restart', default: DEFAULT_UNITS.length },
      { path: 'mass.value', label: 'Mass', tip: 'This many of the unit beside it are one code unit of mass', page: 'domain', control: num(1e-300, 1e300, { factor: 2 }), apply: 'restart', default: 1 },
      { path: 'mass.unit', label: 'Mass unit', tip: 'The unit of the mass', page: 'domain', control: pick(...MASS_UNITS.map((u): [Value, string] => [u, u])), apply: 'restart', default: DEFAULT_UNITS.mass },
      { path: 'density.value', label: 'Density', tip: 'This many of the unit beside it are one code unit of density', page: 'domain', control: num(1e-300, 1e300, { factor: 2 }), apply: 'restart', default: 1 },
      { path: 'density.unit', label: 'Density unit', tip: 'The unit of the density', page: 'domain', control: pick(...DENSITY_UNITS.map((u): [Value, string] => [u, u])), apply: 'restart', default: DEFAULT_UNITS.density },
      { path: 'velocity.value', label: 'Velocity', tip: 'This many of the unit beside it are one code unit of velocity', page: 'domain', control: num(1e-300, 1e300, { factor: 2 }), apply: 'restart', default: 1 },
      { path: 'velocity.unit', label: 'Velocity unit', tip: 'The unit of the velocity', page: 'domain', control: pick(...VELOCITY_UNITS.map((u): [Value, string] => [u, u])), apply: 'restart', default: DEFAULT_UNITS.velocity },
    ] } },

  // ---- boundaries ----
  { path: 'domain.bc', label: 'Faces of the box', tip: 'What the gas meets at each face of the box. Periodic faces come in pairs', page: 'boundaries', control: { type: 'faces' }, apply: 'live', linkKey: 'bc', cfg: 'bc' },
  { path: 'domain.wallVelocity.xlo', hide: 'domain.hyper', label: 'Wall velocity, lower x face', tip: 'Where the lower x face is a moving wall: its velocity along itself (the part normal to it is ignored)', page: 'boundaries', control: { type: 'vec3' }, apply: 'live', default: [0, 0, 0], cfg: 'wallVelocity.xlo' },
  { path: 'domain.wallVelocity.xhi', hide: 'domain.hyper', label: 'Wall velocity, upper x face', tip: 'Where the upper x face is a moving wall: its velocity along itself (the part normal to it is ignored)', page: 'boundaries', control: { type: 'vec3' }, apply: 'live', default: [0, 0, 0], cfg: 'wallVelocity.xhi' },
  { path: 'domain.wallVelocity.ylo', hide: 'domain.hyper', label: 'Wall velocity, lower y face', tip: 'Where the lower y face is a moving wall: its velocity along itself (the part normal to it is ignored)', page: 'boundaries', control: { type: 'vec3' }, apply: 'live', default: [0, 0, 0], cfg: 'wallVelocity.ylo' },
  { path: 'domain.wallVelocity.yhi', hide: 'domain.hyper', label: 'Wall velocity, upper y face', tip: 'Where the upper y face is a moving wall: its velocity along itself (the part normal to it is ignored)', page: 'boundaries', control: { type: 'vec3' }, apply: 'live', default: [0, 0, 0], cfg: 'wallVelocity.yhi' },
  { path: 'domain.wallVelocity.zlo', hide: 'domain.hyper', label: 'Wall velocity, lower z face', tip: 'Where the lower z face is a moving wall: its velocity along itself (the part normal to it is ignored)', page: 'boundaries', control: { type: 'vec3' }, apply: 'live', default: [0, 0, 0], cfg: 'wallVelocity.zlo' },
  { path: 'domain.wallVelocity.zhi', hide: 'domain.hyper', label: 'Wall velocity, upper z face', tip: 'Where the upper z face is a moving wall: its velocity along itself (the part normal to it is ignored)', page: 'boundaries', control: { type: 'vec3' }, apply: 'live', default: [0, 0, 0], cfg: 'wallVelocity.zhi' },

  // ---- gas ----
  { path: 'physics.eos', label: 'Equation of state', tip: 'How pressure follows from density and internal energy. Changing it carries each cell’s pressure over, and the run continues', page: 'gas', apply: 'shaders', default: 'ideal', linkKey: 'eos', cfg: 'eos',
    control: pick(...(Object.keys(EOS_LABELS) as (keyof typeof EOS_LABELS)[]).map((k): Choice => ({ value: k, label: EOS_LABELS[k], ...(!eosHasEnergy(k) ? { excludes: [{ fact: 'parts.star.polytrope', reason: 'Not available with a polytropic star: it needs an equation of state with an energy' }] } : {}), ...(k === 'aneos' || k === 'helmholtz' ? { requires: [{ fact: 'units', reason: 'Needs physical units: its tables are in grams, centimeters and kelvin' }] } : {}) }))) },
  { path: 'physics.eosParams.aneosA', label: 'Material', tip: `The material of the ANEOS equation of state: rock, iron alloy or water, each from its published tables. A run whose two species are materials (a planet with a core) takes them instead. ${ANEOS_CODE_CREDIT}`, page: 'gas', control: pick(...ANEOS_MATERIALS.map((m, i): [Value, string, string] => [i, ANEOS_LABELS[m], ANEOS_CREDITS[m]])), apply: 'restart', default: 0, linkKey: 'material', cfg: 'eosParams.aneosA', show: { path: 'physics.eos', is: ['aneos'] } },
  { path: 'physics.eosParams.gamma', label: 'gamma', tip: 'Adiabatic index γ: p = (γ - 1) ρ e for an ideal gas, p = K ρ^γ for a barotropic one', page: 'gas', control: num(1, 100, { step: 0.05 }), apply: 'live', default: 5 / 3, linkKey: 'gamma', cfg: 'eosParams.gamma' },
  { path: 'physics.eosParams.K', label: 'K (p = K rho^gamma)', tip: 'Barotropic constant K: p = K ρ^γ. With γ = 1 it is the square of the sound speed', page: 'gas', control: num(0, undefined, { factor: 2 }), apply: 'live', linkKey: 'K', cfg: 'eosParams.K', show: { path: 'physics.eos', is: ['barotropic'] } },
  { path: 'physics.eosParams.liqC', label: 'Sound speed', tip: 'The liquid’s sound speed c₀, a constant: p = c₀² (ρ - ρ₀). It is chosen, not physical: ten times the fastest flow keeps the density within 1% of ρ₀ (a Mach number of 0.1), and the step shrinks in proportion as it grows', page: 'gas', control: num(1e-30, undefined, { factor: 2 }), apply: 'live', default: 10, linkKey: 'lc', cfg: 'eosParams.liqC', show: { path: 'physics.eos', is: ['liquid'] } },
  { path: 'physics.eosParams.liqRho', label: 'Reference density', tip: 'The density ρ₀ at which the liquid’s pressure is zero: p = c₀² (ρ - ρ₀). The liquid should start near it', page: 'gas', control: num(1e-30, undefined, { factor: 2 }), apply: 'live', default: 1, linkKey: 'lrho', cfg: 'eosParams.liqRho', show: { path: 'physics.eos', is: ['liquid'] } },
  { path: 'physics.eosParams.arad', label: 'Radiation constant a', tip: 'Radiation pressure a T⁴ / 3 is added to the gas pressure', page: 'gas', control: num(0, undefined, { factor: 2 }), apply: 'live', linkKey: 'arad', cfg: 'eosParams.arad', show: { path: 'physics.eos', is: ['gas_radiation', 'degenerate', 'ionizing'] } },
  { path: 'physics.eosParams.degRho', label: 'Degeneracy density', tip: 'Density at which the electrons’ Fermi momentum reaches mₑc. For a setup with physical units it is set from the composition (about 2×10⁶ g/cm³ for C/O); in code units', page: 'gas', control: num(1e-30, undefined, { factor: 2 }), apply: 'live', linkKey: 'degrho', cfg: 'eosParams.degRho', excludes: [{ fact: 'units.any', reason: 'Set from physical constants in a setup with physical units' }], show: { path: 'physics.eos', is: ['degenerate'] } },
  { path: 'physics.eosParams.degP', label: 'Degeneracy pressure scale', tip: 'The scale π mₑ⁴ c⁵ / 3h³ of the degenerate electron pressure. Set from physical constants for a setup with physical units; in code units', page: 'gas', control: num(1e-30, undefined, { factor: 2 }), apply: 'live', linkKey: 'degp', cfg: 'eosParams.degP', excludes: [{ fact: 'units.any', reason: 'Set from physical constants in a setup with physical units' }], show: { path: 'physics.eos', is: ['degenerate'] } },
  { path: 'physics.eosParams.helmCoulomb', label: 'Coulomb corrections', tip: 'The ions’ Coulomb energy, as a multiplier: 1 for all of it, 0 for none. It lowers the cold pressure by a percent or two in dense white dwarf matter (more in the envelope) and adds to the heat capacity of cold, strongly coupled ions', page: 'gas', control: num(0, 1, { step: 0.25 }), apply: 'live', default: 1, linkKey: 'coulomb', cfg: 'eosParams.helmCoulomb', show: { path: 'physics.eos', is: ['helmholtz'] } },
  { path: 'physics.eosParams.hheX', label: 'Hydrogen mass fraction', tip: 'The hydrogen mass fraction of the gas the hydrogen and helium equation of state is for, the rest being helium (metals are counted as helium). Unset, it is the composition’s: 0.7381 for solar gas, 1 for hydrogen. Six tables are shipped (0, 0.1, 0.25, 0.5, 0.75 and 1) and the gas between is their interpolation, good to 0.1% in pressure and 0.4% in energy above 0.3; the kelvin scale is still the composition’s', page: 'gas', control: num(0, 1, { step: 0.01 }), apply: 'restart', linkKey: 'hhex', cfg: 'eosParams.hheX', show: { path: 'physics.eos', is: ['hhe'] } },
  { path: 'physics.eosParams.hheRad', label: 'Radiation term', tip: 'The radiation’s pressure a T⁴ / 3 and energy a T⁴ in the equation of state, as a multiplier: 1 for gas in equilibrium with its radiation (a star’s interior), 0 for gas alone (a cloud or thin gas, which its radiation leaves). Radiation transport (M1) can carry it instead: then this is left out', page: 'gas', control: num(0, 1, { step: 1 }), apply: 'live', default: 1, linkKey: 'hherad', cfg: 'eosParams.hheRad', show: { path: 'physics.eos', is: ['hhe'] } },
  { path: 'physics.eosParams.ionT', label: 'Ionization temperature', tip: 'The ionization energy of hydrogen, 13.6 eV, over k, in code temperature. Set from physical constants for a setup with physical units', page: 'gas', control: num(1e-30, undefined, { factor: 2 }), apply: 'live', linkKey: 'iont', cfg: 'eosParams.ionT', excludes: [{ fact: 'units.any', reason: 'Set from physical constants in a setup with physical units' }], show: { path: 'physics.eos', is: ['ionizing'] } },
  { path: 'physics.eosParams.ionRho', label: 'Saha density', tip: 'Density scale of the Saha equation in code density: denser gas needs a higher temperature to ionize. Set from physical constants for a setup with physical units', page: 'gas', control: num(1e-30, undefined, { factor: 2 }), apply: 'live', linkKey: 'ionrho', cfg: 'eosParams.ionRho', excludes: [{ fact: 'units.any', reason: 'Set from physical constants in a setup with physical units' }], show: { path: 'physics.eos', is: ['ionizing'] } },
  { path: 'physics.composition', label: 'Composition', tip: 'What the gas is made of, which sets the kelvin scale and the physical constants of the equation of state: solar (fully ionized), solarNeutral, solarMolecular (hydrogen as H2: a molecular cloud), hydrogen or carbonOxygen. The hydrogen and helium equation of state takes the solar ones and hydrogen (and any other mixture of hydrogen and helium through its own hydrogen mass fraction)', page: 'gas', control: pickOf(Object.keys(COMPOSITIONS) as (keyof typeof COMPOSITIONS)[], ['solar', 'Solar, ionized'], ['solarNeutral', 'Solar, neutral'], ['solarMolecular', 'Solar, molecular'], ['hydrogen', 'Hydrogen'], ['carbonOxygen', 'Carbon and oxygen']), apply: 'restart', default: 'solar' },
  { path: 'physics.species', label: 'Species', tip: 'Species whose mass fractions the gas carries, by name (he4, c12, ...), separated by commas; or aprox13 for the burning network’s thirteen. None by default', page: 'gas', control: { type: 'names' }, apply: 'restart' },
  { path: 'physics.speciesGamma', label: 'Gamma by species', tip: 'Adiabatic index of each species the gas carries, by name, where the species set the equation of state (a mixture of ideal gases): a species not listed takes the gas’s gamma', page: 'gas', control: { type: 'fractions', range: { min: 1, max: 100, step: 0.05 }, of: 'gamma' }, apply: 'restart' },
  { path: 'physics.burn', label: 'Burning', tip: 'Burning of the gas, wherever it is hot and dense enough: nuclear, by the trained network of the 13-isotope alpha chain, or a single fuel to ash reaction at an Arrhenius rate', page: 'gas', apply: 'restart',
    requires: [{ fact: 'eos.energy' }],
    control: { type: 'group', optional: true,
      forms: { label: 'Reaction', tip: 'What burns, and at what rate', choices: [
        { value: 'network', label: 'Network (aprox13)', tip: 'Nuclear burning of the 13-isotope alpha chain, by its trained network', keys: ['network', 'limiter', 'switchAt', 'batched', 'tables'], requires: [{ fact: 'species.network' }, { fact: 'units' }], excludes: [{ fact: 'physics.cosmology', reason: 'Not with comoving coordinates: the gas is in code units there, and the network would read it in the box’s physical ones (random test seed 10601)' }] },
        { value: 'arrhenius', label: 'Fuel to ash (Arrhenius)', tip: 'One reaction, fuel to ash: the fuel fraction f falls as df/dt = -k f exp(-Ea / T), and each unit of mass burned releases q', keys: ['fuel', 'ash', 'q', 'ea', 'k'], set: { inShocks: true }, excludes: [{ fact: 'species.nuclides', reason: 'Not available where every species is a nuclide (he4, c12, ...): those set the equation of state, which one reaction from fuel to ash cannot. Name the fuel and ash species otherwise' }] },
      ] },
      fields: [
      { path: 'network', label: 'Network', tip: 'The burning network', page: 'gas', control: pick(['aprox13', 'aprox13 (13 isotopes)']), apply: 'restart', default: 'aprox13' },
      { path: 'fuel', label: 'Fuel', tip: 'The species that burns: one the gas carries (Species)', page: 'gas', control: { type: 'text' }, apply: 'restart', default: 'fuel' },
      { path: 'ash', label: 'Ash', tip: 'The species it burns to: one the gas carries (Species)', page: 'gas', control: { type: 'text' }, apply: 'restart', default: 'ash' },
      { path: 'q', label: 'Heat release q', tip: 'Energy released per unit mass of fuel burned, in code units', page: 'gas', control: num(0, undefined, { factor: 1.25 }), apply: 'restart', default: 50 },
      { path: 'ea', label: 'Activation temperature Ea', tip: 'The rate goes as exp(-Ea / T), T the code temperature p / ρ', page: 'gas', control: num(0, undefined, { factor: 1.25 }), apply: 'restart', default: 25 },
      { path: 'k', label: 'Rate constant k', tip: 'The rate per unit time of fuel far above its activation temperature: df/dt = -k f exp(-Ea / T)', page: 'gas', control: num(0, undefined, { factor: 2 }), apply: 'restart', default: 1 },
      { path: 'inShocks', label: 'Burn inside shocks', tip: 'Let cells the shock detector flags burn. Off, as in most supernova codes: a captured shock is a few cells of numerical smearing. Fuel to ash burning burns in them unless told not to', page: 'gas', control: check, apply: 'restart', default: false },
      { path: 'limiter', label: 'Burning limiter f', tip: 'No cell takes in burning energy faster than f times its internal energy per sound crossing of the cell (Kushnir et al. 2013). It applies where dx/f is much smaller than every other scale of the problem (Kushnir & Katz 2020), and a detonation must then be lit over a region about dx/f across. 0 switches it off', page: 'gas', control: num(0, 1, { step: 0.05 }), apply: 'restart', default: 0 },
      { path: 'switchAt', label: 'Switch at', tip: 'With the species he4, c12 and o16 alone: nothing burns, and the run stops for the switch to all thirteen (a checkpoint, restarted with them) once the energy the network\u2019s reactions would release in a cell over a step passes this share of the cell\u2019s internal energy', page: 'gas', control: num(0, 10, { factor: 2 }), apply: 'restart', default: 0.1 },
      { path: 'batched', label: 'Batched network', tip: 'Evaluate the network a workgroup of cells at a time, sharing each weight among them (the same burn, faster). Off: one thread per cell, as before 2026-12', page: 'gas', control: check, apply: 'restart', default: true },
      { path: 'tables', label: 'Tabulated paths', tip: 'Burn oxygen and silicon along tabulated paths of the reference network, blended smoothly with the trained network (the hybrid step): the same burn whatever the step. Off: the network alone, as before 2026-12', page: 'gas', control: check, apply: 'restart', default: true },
    ] } },
  { path: 'physics.floors.rho', label: 'Density floor', tip: 'No cell is thinner than this. Around a black hole (general relativity) it is the floor at r = M, and falls outward as r^-3/2', page: 'gas', control: num(0, undefined, { factor: 10, quantity: 'density' }), apply: 'restart', default: 1e-10 },
  { path: 'physics.floors.p', label: 'Pressure floor', tip: 'No cell has less pressure than this. Around a black hole (general relativity) it is the floor at r = M, and falls outward as r^-5/2', page: 'gas', control: num(0, undefined, { factor: 10 }), apply: 'restart', default: 1e-14 },
  { path: 'physics.fluff.rho', label: 'Tenuous below density', tip: 'Gas thinner than this has its heat and speed capped (the next two fields), so a few hot or fast cells of ambient gas cannot set the timestep for the whole grid. Not conservative, but such gas carries next to no mass. 0 is off', page: 'gas', control: num(0, undefined, { factor: 10, quantity: 'density' }), apply: 'live', default: 0, linkKey: 'frho', cfg: 'fluff.rho' },
  { path: 'physics.fluff.u', label: 'Max specific energy', tip: 'Largest internal energy per unit mass tenuous gas may have. 0 is no cap', page: 'gas', control: num(0, undefined, { factor: 2 }), apply: 'live', default: 0, linkKey: 'fu', cfg: 'fluff.u' },
  { path: 'physics.fluff.v', label: 'Max speed', tip: 'Largest speed tenuous gas may have. 0 is no cap', page: 'gas', control: num(0, undefined, { factor: 2, quantity: 'velocity' }), apply: 'live', default: 0, linkKey: 'fv', cfg: 'fluff.v' },
  { path: 'physics.fluff.va', label: 'Max Alfvén speed', tip: 'With a magnetic field: largest Alfvén speed |B| / √ρ anywhere. Where the field is stronger than that for the gas it threads, mass is added at rest until it is not. Not conservative. 0 is no cap', page: 'gas', control: num(0, undefined, { factor: 2, quantity: 'velocity' }), apply: 'live', default: 0, linkKey: 'fva', cfg: 'fluff.va', requires: [{ fact: 'magnetic' }] },
  { path: 'physics.cooling', label: 'Cooling function', tip: 'Optically thin radiative cooling (and heating) of the gas', page: 'gas', apply: 'shaders', default: 'off', linkKey: 'cool', cfg: 'cooling',
    control: pick(...(Object.keys(COOLING_LABELS) as (keyof typeof COOLING_LABELS)[]).map((k): Choice => ({ value: k, label: COOLING_LABELS[k], ...(k === 'off' ? {} : { requires: ENERGY }) }))) },
  { path: 'physics.coolParams.rate', label: 'Coefficient Λ₀', tip: 'Power law: the cooling rate per unit volume is ρ² Λ₀ T^α', page: 'gas', control: num(0, undefined, { factor: 2 }), apply: 'live', default: 1, linkKey: 'crate', cfg: 'coolParams.rate', show: { path: 'physics.cooling', is: ['power'] } },
  { path: 'physics.coolParams.alpha', label: 'Exponent of T', tip: 'Power law: the exponent α of T in the cooling rate (1/2 is bremsstrahlung)', page: 'gas', control: num(-4, 4, { step: 0.25 }), apply: 'live', default: 0.5, linkKey: 'calpha', cfg: 'coolParams.alpha', show: { path: 'physics.cooling', is: ['power'] } },
  { path: 'physics.coolParams.heat', label: 'Heating rate', tip: 'Heating per unit mass (power law), or the heating rate at unit density (interstellar)', page: 'gas', control: num(0, undefined, { factor: 2 }), apply: 'live', default: 0, linkKey: 'cheat', cfg: 'coolParams.heat', show: { path: 'physics.cooling', is: ['power', 'ism', 'galaxy'] } },
  { path: 'physics.coolParams.tUnit', label: 'Kelvin per unit T', tip: 'Interstellar: kelvin per code unit of temperature (code density is atoms per cm³)', page: 'gas', control: num(1e-6, undefined, { factor: 2 }), apply: 'live', default: 1000, linkKey: 'ctunit', cfg: 'coolParams.tUnit', show: { path: 'physics.cooling', is: ['ism', 'galaxy'] } },
  { path: 'physics.coolParams.nH', label: 'Hydrogen per unit density', tip: 'Galaxy: hydrogen atoms per cm\u00b3 per code unit of density (with physical units, from them and the composition)', page: 'gas', control: num(1e-30, undefined, { factor: 2 }), apply: 'live', default: 1, linkKey: 'cnh', cfg: 'coolParams.nH', show: { path: 'physics.cooling', is: ['galaxy'] } },
  { path: 'physics.coolParams.tFloor', label: 'Temperature floor', tip: 'Gas at or below this temperature does not cool', page: 'gas', control: num(0, undefined, { factor: 2 }), apply: 'live', default: 0, linkKey: 'ctfloor', cfg: 'coolParams.tFloor', show: { path: 'physics.cooling', is: ['power', 'ism', 'galaxy'] } },
  { path: 'physics.radiation', label: 'Radiation transport', tip: 'Gray radiation transport with the M1 closure: the radiation’s energy and flux, carried with the gas, streaming and diffusing between cells, and trading heat and momentum with the gas through its opacity (docs/numerics.md section 24). Cartesian coordinates, on the uniform grid or the adaptive mesh (all blocks then take one timestep), with or without a magnetic field', page: 'gas', apply: 'restart', default: 'off', linkKey: 'rad', cfg: 'radiation',
    control: pick(...(Object.keys(RADIATION_LABELS) as (keyof typeof RADIATION_LABELS)[]).map((k): Choice => ({ value: k, label: RADIATION_LABELS[k], ...(k === 'off' ? {} : { requires: ENERGY, excludes: [{ fact: 'domain.curvilinear', reason: 'Cartesian grids only for now' }, { fact: 'eos.helmholtz', reason: 'Not with the Helmholtz equation of state, whose radiation is in its table' }, { fact: 'eos.aneos', reason: 'Not with the ANEOS equation of state yet' }] }) }))) },
  { path: 'physics.opacity', label: 'Opacity', tip: 'How opaque the gas is to the radiation, per unit mass: a constant, electron scattering, Kramers’ free-free absorption with electron scattering, or dust (κ ∝ T², the ice grains of cold molecular gas). With physical units the scattering, Kramers and dust constants come from the units and composition', page: 'gas', apply: 'shaders', default: 'constant', linkKey: 'kap', cfg: 'opacity', show: { path: 'physics.radiation', is: ['m1'] },
    control: pick(...(Object.keys(OPACITY_LABELS) as (keyof typeof OPACITY_LABELS)[]).map((k): Choice => ({ value: k, label: OPACITY_LABELS[k] }))) },
  { path: 'physics.opacityParams.absorption', label: 'Absorption κ_a', tip: 'Absorption opacity per unit mass (the Planck mean), which exchanges heat between gas and radiation. With electron scattering, a small true absorption', page: 'gas', control: num(0, undefined, { factor: 2 }), apply: 'live', default: 1, linkKey: 'kapa', cfg: 'opacityParams.absorption', show: { path: 'physics.opacity', is: ['constant', 'electron'] } },
  { path: 'physics.opacityParams.scattering', label: 'Scattering κ_s', tip: 'Scattering opacity per unit mass: it drags on the radiation’s flux without heating the gas (electron scattering is 0.2 (1 + X) cm²/g)', page: 'gas', control: num(0, undefined, { factor: 2 }), apply: 'live', default: 0, linkKey: 'kaps', cfg: 'opacityParams.scattering', show: { path: 'physics.radiation', is: ['m1'] } },
  { path: 'physics.opacityParams.kramers', label: 'Kramers K₀', tip: 'Kramers: the free-free absorption is K₀ ρ T^-3.5 per unit mass, in code units', page: 'gas', control: num(0, undefined, { factor: 2 }), apply: 'live', default: 0, linkKey: 'kapk', cfg: 'opacityParams.kramers', show: { path: 'physics.opacity', is: ['kramers'] } },
  { path: 'physics.opacityParams.dust', label: 'Dust κ₀', tip: 'Dust: the opacity per unit mass at the reference temperature, κ = κ₀ (T / T₀)² up to 16.7 T₀ and constant above, in code units (with physical units, 0.02 cm²/g at 10 K up to 167 K: Bell & Lin’s ice grains)', page: 'gas', control: num(0, undefined, { factor: 2 }), apply: 'live', default: 1, linkKey: 'kapd', cfg: 'opacityParams.dust', show: { path: 'physics.opacity', is: ['dust'] } },
  { path: 'physics.opacityParams.tFloor', label: 'Kramers least T', tip: 'Kramers: the opacity is taken at no lower temperature than this (it grows without bound as T falls)', page: 'gas', control: num(0, undefined, { factor: 2 }), apply: 'live', default: 0, linkKey: 'kapt', cfg: 'opacityParams.tFloor', show: { path: 'physics.opacity', is: ['kramers'] } },
  { path: 'physics.radC', label: 'Speed of light c', tip: 'The speed of light in code units. With physical units it is theirs; a scale-free setup sets its own', page: 'gas', control: num(0, undefined, { factor: 2, quantity: 'velocity' }), apply: 'live', linkKey: 'clight', cfg: 'radC', show: { path: 'physics.radiation', is: ['m1'] } },
  { path: 'physics.radChat', label: 'Reduced speed of light', tip: 'The speed light crosses transparent gas at in the run (at most c): its step is about dx / chat. Ten times the fastest gas is enough; opaque cells take the true speed whatever this is', page: 'gas', control: num(0, undefined, { factor: 2, quantity: 'velocity' }), apply: 'live', linkKey: 'chat', cfg: 'radChat', show: { path: 'physics.radiation', is: ['m1'] } },
  { path: 'physics.radLocalC', label: 'Speed of light per cell', tip: 'Opaque cells take the true speed of light and only transparent ones the reduced one, so the radiation in a star has its true heat capacity. Off, one reduced speed everywhere', page: 'gas', control: check, apply: 'live', default: true, linkKey: 'clocal', cfg: 'radLocalC', show: { path: 'physics.radiation', is: ['m1'] } },
  { path: 'physics.radSolver', label: 'Radiation flux', tip: 'The flux between cells: HLL with the M1 closure’s wave speeds, or global Lax-Friedrichs (the speed of light: more diffusive, more isotropic around sources)', page: 'gas', apply: 'live', default: 'hll', linkKey: 'radflux', cfg: 'radSolver', show: { path: 'physics.radiation', is: ['m1'] },
    control: pick(['hll', 'HLL'], ['glf', 'Global Lax-Friedrichs']) },
  { path: 'physics.radSweeps', label: 'Radiation sweeps per step', tip: `Radiation sweeps per hydro step (1 to ${MAX_RAD_SWEEPS}). The hydro step is at most this many of the sweep’s own steps, so more sweeps let it be longer`, page: 'gas', control: num(1, MAX_RAD_SWEEPS, { integer: true, step: 1 }), apply: 'live', default: 8, linkKey: 'rsweeps', cfg: 'radSweeps', show: { path: 'physics.radiation', is: ['m1'] } },
  { path: 'physics.viscosity', label: 'Viscosity ν', tip: 'Kinematic viscosity: the stress is ρ ν times the shear. Obstacles hold the gas at their walls. 0 is off', page: 'gas', control: num(0, 1e30, { factor: 1.25 }), apply: 'live', default: 0, linkKey: 'nu', cfg: 'viscosity' },
  { path: 'physics.conductivity', label: 'Conductivity κ', tip: 'Thermal conduction: the heat flux is -κ ρ grad T, so the temperature of an ideal gas diffuses at (γ - 1) κ. 0 is off', page: 'gas', control: num(0, 1e30, { factor: 1.25 }), apply: 'live', default: 0, linkKey: 'kappa', cfg: 'conductivity', requires: ENERGY },
  { path: 'physics.resistivity', label: 'Resistivity η', tip: 'With a magnetic field: magnetic diffusivity, so the field diffuses as η ∇²B (the electric field gains η curl B) and the current it dissipates, η J², heats the gas. 0 is off (ideal MHD, with only the scheme’s own diffusion)', page: 'gas', control: num(0, 1e30, { factor: 1.25 }), apply: 'live', default: 0, linkKey: 'eta', cfg: 'resistivity', requires: [{ fact: 'magnetic' }] },
  { path: 'physics.driving.accel', label: 'Driving acceleration', tip: 'Turbulence driving: the root-mean-square acceleration of a random force that stirs the gas at large scales (a band of wavelengths, correlated over a time τ). The gas reaches speeds of about (accel × box / band)^½ where it balances the dissipation. 0 is off', page: 'gas', control: num(0, 1e30, { factor: 1.5 }), apply: 'restart', default: 0, linkKey: 'drive', cfg: 'driving.accel' },
  { path: 'physics.driving.tau', label: 'Driving correlation time τ', tip: 'How long the random force keeps its pattern (its Ornstein-Uhlenbeck correlation time)', page: 'gas', control: num(1e-6, 1e30, { factor: 1.5 }), apply: 'restart', default: 0.5, linkKey: 'dtau', cfg: 'driving.tau' },
  { path: 'physics.driving.kMin', label: 'Driving band, longest', tip: 'The longest wavelengths driven, as wavelengths per box side', page: 'gas', control: num(1, 16, { step: 0.5 }), apply: 'restart', default: 1, linkKey: 'dkmin', cfg: 'driving.kMin' },
  { path: 'physics.driving.kMax', label: 'Driving band, shortest', tip: 'The shortest wavelengths driven, as wavelengths per box side (at most 64 wavevectors are kept, the longest first; 256 in a box of more than three dimensions)', page: 'gas', control: num(1, 16, { step: 0.5 }), apply: 'restart', default: 2, linkKey: 'dkmax', cfg: 'driving.kMax' },
  { path: 'physics.driving.zeta', label: 'Solenoidal share ζ', tip: 'What the force stirs: 1 swirls only (solenoidal, no compression), 0 compresses only, 0.5 the natural mix', page: 'gas', control: num(0, 1, { step: 0.05 }), apply: 'restart', default: 1, linkKey: 'dzeta', cfg: 'driving.zeta' },
  { path: 'physics.driving.seed', label: 'Driving seed', tip: 'Which random force: each seed gives another, and the same seed the same run', page: 'gas', control: num(0, 1e9, { integer: true, step: 1 }), apply: 'restart', default: 1, linkKey: 'dseed', cfg: 'driving.seed' },

  // ---- gravity ----
  { path: 'physics.gravity', label: 'Gravity', tip: 'Off, a uniform field, or the self-gravity of the gas. Point masses pull either way', page: 'gravity', apply: 'live', default: 'off', linkKey: 'gravity', cfg: 'gravity',
    control: pickOf(GRAVITY_MODES,
      { value: 'off', label: 'Off', tip: 'No gravity (point masses still pull)' },
      { value: 'constant', label: 'Constant', tip: 'A uniform field of strength G pointing down: -x in 1D, -y in 2D, -z in 3D', excludes: [{ fact: 'domain.geometry', is: 'spherical', reason: 'Not available in a spherical (r, theta) run: a uniform field has no place on its shells' }] },
      { value: 'periodic', label: 'Self, periodic', tip: 'Self-gravity of the gas in a periodic box (3D, or 1D Cartesian)', requires: [{ fact: 'domain.ndim', is: [1, 3] }, { fact: 'domain.curvilinear', is: false, reason: 'Not available in an axisymmetric or spherical run: its gravity is isolated' }, { fact: 'bc.allPeriodic' }], excludes: [{ fact: 'parts.star', reason: 'Not available with a star: a star’s gravity is not periodic' }] },
      { value: 'isolated', label: 'Self, isolated', tip: 'Self-gravity of the gas, isolated: the potential falls off outside the box (3D or 1D, or an axisymmetric (R, z) or spherical run)', requires: [{ fact: 'gravity.grid' }], excludes: [{ fact: 'bc.periodic' }] },
    ) },
  { path: 'physics.G', label: 'G', tip: 'Gravitational constant in code units, or the strength of the uniform field. A setup with physical units may leave it to them', page: 'gravity', control: num(0, undefined, { factor: 1.5 }), apply: 'live', default: 1, linkKey: 'G', cfg: 'G' },
  { path: 'physics.gext', label: 'Uniform acceleration', tip: 'A uniform acceleration on the gas, besides the Constant field', page: 'gravity', control: { type: 'vec3' }, apply: 'restart', default: [0, 0, 0], excludes: [{ fact: 'domain.geometry', is: 'spherical', reason: 'Not available in a spherical (r, theta) run: a uniform field has no place on its shells' }] },
  { path: 'physics.vcycles', label: 'V-cycles', tip: 'Multigrid V-cycles per step for self-gravity. More converge the potential further, at more cost. On the adaptive mesh with its levels solved together, this is the most per step', page: 'gravity', control: num(1, 8, { integer: true, step: 1 }), apply: 'live', linkKey: 'vcycles', cfg: 'vcycles', requires: SELF },
  { path: 'physics.levelsInOrder', label: 'Solve levels in order', tip: 'Adaptive mesh: each step solves self-gravity level by level, each level against its coarser level\u2019s finished potential. Off, all levels relax together: fewer GPU passes, but the potential energy jumps in the steps after the mesh changes', page: 'gravity', control: check, apply: 'live', default: true, linkKey: 'ginorder', cfg: 'levelsInOrder', requires: [...ADAPTIVE, ...SELF] },
  { path: 'physics.jeansFloor', label: 'Jeans floor', tip: 'Pressure floor that keeps the Jeans length resolved (Truelove)', page: 'gravity', control: check, apply: 'live', default: false, linkKey: 'jfloor', cfg: 'jeansFloor', requires: SELF },
  { path: 'physics.sinks.on', label: 'Sink particles', tip: 'Where gas at the finest level collapses past the threshold density, at a minimum of the potential and with converging flow, a sink particle is made: it takes the bound gas above that density within its radius from then on, and pulls on the gas and on other sinks through the mesh (plans/hybrid-particles.md 3.7). Changing it starts the run again', page: 'gravity', control: check, apply: 'restart', default: false, requires: [...SELF, ...IN_3D] },
  { path: 'physics.sinks.density', label: 'Sink threshold density', tip: 'The density above which gas makes a sink or is taken by one. Empty: the density at which the Jeans length is four finest cells, for the sound speed of an isothermal gas or else of the gas at the box\u2019s center as the run starts', page: 'gravity', control: num(0, undefined, { factor: 1.5, nullable: true, quantity: 'density' }), apply: 'restart', requires: [...SELF, ...IN_3D], show: { path: 'physics.sinks.on', is: [true] } },
  { path: 'physics.sinks.radius', label: 'Sink radius (cells)', tip: 'How far from a sink it takes gas, in finest cells', page: 'gravity', control: num(1, 8, { step: 0.5 }), apply: 'restart', default: 2.5, requires: [...SELF, ...IN_3D], show: { path: 'physics.sinks.on', is: [true] } },
  { path: 'physics.sinks.luminosity', label: 'Sink luminosity', tip: 'The fraction f_acc of the accretion energy a sink radiates: gas of mass dm that a sink of mass M takes releases f_acc G M dm / R_* as heat where it was taken, and the gas radiates it (the accretion luminosity of the protostar the sink stands for; 0.75 is usual). Needs an equation of state with an energy; 0 is off', page: 'gravity', control: num(0, 1, { step: 0.05 }), apply: 'restart', default: 0, requires: [...SELF, ...IN_3D], show: { path: 'physics.sinks.on', is: [true] } },
  { path: 'physics.sinks.starRadius', label: 'Protostar radius', tip: 'The radius R_* of the protostar a sink stands for, which sets its accretion luminosity f_acc G M Mdot / R_*. Empty: 2.5 solar radii (physical units needed)', page: 'gravity', control: num(0, undefined, { factor: 1.5, nullable: true, quantity: 'length' }), apply: 'restart', requires: [...SELF, ...IN_3D], show: { path: 'physics.sinks.on', is: [true] } },
  { path: 'physics.sinks.max', label: 'Most sinks', tip: 'How many sinks the run can hold (at most 4096)', page: 'gravity', control: num(1, 4096, { integer: true, step: 1 }), apply: 'restart', default: 4096, requires: [...SELF, ...IN_3D], show: { path: 'physics.sinks.on', is: [true] } },
  { path: 'physics.stars.on', label: 'Star formation', tip: 'Stars by the Schmidt law: gas denser than the threshold, no hotter than the temperature below, and converging makes star particles at the mean rate efficiency \u00d7 \u03c1 / t_ff, each taking its mass from the cell; their supernovae heat the cell they form in at once, stochastically (Dalla Vecchia & Schaye 2012). Changing it starts the run again', page: 'gravity', control: check, apply: 'restart', default: false, requires: [...SELF, ...IN_3D, ...ENERGY] },
  { path: 'physics.stars.density', label: 'Star formation density', tip: 'Gas denser than this may make stars', page: 'gravity', control: num(0, undefined, { factor: 1.5, quantity: 'density' }), apply: 'restart', default: 1, requires: [...SELF, ...IN_3D, ...ENERGY], show: { path: 'physics.stars.on', is: [true] } },
  { path: 'physics.stars.temperature', label: 'Star formation temperature', tip: 'Gas hotter than this makes no stars (code temperature, p / \u03c1)', page: 'gravity', control: num(0, undefined, { factor: 1.5 }), apply: 'restart', default: 1, requires: [...SELF, ...IN_3D, ...ENERGY], show: { path: 'physics.stars.on', is: [true] } },
  { path: 'physics.stars.efficiency', label: 'Efficiency per free-fall time', tip: 'The share of the gas made into stars per free-fall time: 0.01 is usual', page: 'gravity', control: num(0, 1, { step: 0.005 }), apply: 'restart', default: 0.01, requires: [...SELF, ...IN_3D, ...ENERGY], show: { path: 'physics.stars.on', is: [true] } },
  { path: 'physics.stars.mass', label: 'Star particle mass', tip: 'The mass of each star particle (at most half the gas of the cell that makes it)', page: 'gravity', control: num(0, undefined, { factor: 2, quantity: 'mass' }), apply: 'restart', default: 1e-3, requires: [...SELF, ...IN_3D, ...ENERGY], show: { path: 'physics.stars.on', is: [true] } },
  { path: 'physics.stars.snEnergy', label: 'Supernova energy per mass', tip: 'The supernovae\u2019s energy per unit mass of stars formed, in code units. Empty: 1e51 erg per 100 solar masses (physical units needed); 0 is none', control: num(0, undefined, { factor: 2, nullable: true }), page: 'gravity', apply: 'restart', requires: [...SELF, ...IN_3D, ...ENERGY], show: { path: 'physics.stars.on', is: [true] } },
  { path: 'physics.stars.snHeat', label: 'Supernova heating jump', tip: 'A cell the supernovae heat is raised by this in temperature (code units), with the probability that gives their energy. Empty: 10^7.5 K', control: num(0, undefined, { factor: 2, nullable: true }), page: 'gravity', apply: 'restart', requires: [...SELF, ...IN_3D, ...ENERGY], show: { path: 'physics.stars.on', is: [true] } },
  { path: 'physics.stars.snStart', label: 'Supernovae begin', tip: 'The time after a star\u2019s birth at which its supernovae begin; they go off at an even rate until the end below. Empty: 3 Myr (physical units needed), else 0', control: num(0, undefined, { factor: 1.5, nullable: true, quantity: 'time' }), page: 'gravity', apply: 'restart', requires: [...SELF, ...IN_3D, ...ENERGY], show: { path: 'physics.stars.on', is: [true] } },
  { path: 'physics.stars.snEnd', label: 'Supernovae end', tip: 'The time after a star\u2019s birth by which all its supernovae have gone off. 0: all at once, at its birth, in the cell it formed in. Empty: 40 Myr (physical units needed), else 0', control: num(0, undefined, { factor: 1.5, nullable: true, quantity: 'time' }), page: 'gravity', apply: 'restart', requires: [...SELF, ...IN_3D, ...ENERGY], show: { path: 'physics.stars.on', is: [true] } },
  { path: 'physics.stars.snReturn', label: 'Mass returned', tip: 'With a supernova window: the share of each star\u2019s mass given back to the gas over it, with the energy (its ejecta and winds). It caps the temperature where the energy lands in near-empty gas at about the ejecta\u2019s own. Empty: 0.1 with physical units, else 0', control: num(0, 0.9, { step: 0.01, nullable: true }), page: 'gravity', apply: 'restart', requires: [...SELF, ...IN_3D, ...ENERGY], show: { path: 'physics.stars.on', is: [true] } },
  { path: 'physics.stars.capacity', label: 'Most star particles', tip: 'How many star particles the run can hold (16 bytes each per buffer, four buffers)', control: num(1024, 16777216, { integer: true, factor: 2 }), page: 'gravity', apply: 'restart', default: 1048576, requires: [...SELF, ...IN_3D, ...ENERGY], show: { path: 'physics.stars.on', is: [true] } },
  { path: 'physics.jeansCells', label: 'Cells per Jeans length', tip: 'The Jeans floor raises the pressure so the Jeans length spans at least this many cells', page: 'gravity', control: num(4, 32, { integer: true, step: 1 }), apply: 'live', default: 4, linkKey: 'jcells', cfg: 'jeansCells', requires: SELF },
  { path: 'physics.gravEnergyFlux', label: 'Conserve energy', tip: 'Flux-form gravitational work: conserves total energy', page: 'gravity', control: check, apply: 'live', default: true, linkKey: 'fluxwork', cfg: 'gravEnergyFlux', requires: SELF },
  { path: 'physics.rotation.omega', label: 'Rotating frame Ω', tip: 'Angular velocity of a frame turning about an axis through the box center: the gas feels the Coriolis force (and the centrifugal force, below). Velocities are those in the turning frame. In 2D only the z part turns the plane. Zero: an inertial frame', page: 'gravity', control: { type: 'vec3' }, apply: 'restart', default: [0, 0, 0] },
  { path: 'physics.rotation.centrifugal', label: 'Centrifugal force', tip: 'With a rotating frame: the centrifugal force as well as the Coriolis force. Off, the Coriolis force alone (an f-plane, as in a shearing box)', page: 'gravity', control: check, apply: 'restart', default: true },
  { path: 'physics.shear', label: 'Shearing box', tip: 'The local model of a disk: a frame turning at Ω about z with the tidal pull of the shear, x radial, y along the orbit. Its x faces are periodic with the shift of the background flow v_y = -q Ω x, which the initial state should hold. Hydrodynamics on a uniform grid, periodic in y (and z unless stratified)', page: 'gravity', apply: 'restart',
    control: { type: 'group', optional: true, fields: [
      { path: 'omega', label: 'Ω', tip: 'Angular velocity of the frame', page: 'gravity', control: num(0, 1e6, { factor: 1.5 }), apply: 'restart', default: 1 },
      { path: 'q', label: 'Shear q', tip: '-d ln Ω / d ln R: 1.5 for a Keplerian disk, 1 for a flat rotation curve', page: 'gravity', control: num(0, 2, { step: 0.1 }), apply: 'restart', default: 1.5 },
      { path: 'stratified', label: 'Stratified', tip: 'The vertical tidal pull, -Ω² z, toward the midplane', page: 'gravity', control: check, apply: 'restart', default: false },
    ] } },
  { path: 'physics.cosmology', label: 'Comoving coordinates', tip: 'An expanding universe: positions comoving, densities comoving (mean 1), velocities peculiar, times in 1/H0 from the starting redshift. G follows from the matter density. A periodic box of gas, with or without self-gravity', page: 'gravity', apply: 'restart',
    control: { type: 'group', optional: true, fields: [
      { path: 'omegaM', label: 'Matter density Ω_m', tip: 'Matter density today, in units of the critical density', page: 'gravity', control: num(0, 10, { step: 0.05 }), apply: 'restart', default: 1 },
      { path: 'omegaL', label: 'Cosmological constant Ω_Λ', tip: 'Its density today, in units of the critical density (the curvature makes up the rest)', page: 'gravity', control: num(0, 10, { step: 0.05 }), apply: 'restart', default: 0 },
      { path: 'zStart', label: 'Starting redshift', tip: 'Redshift at t = 0', page: 'gravity', control: num(0, 1e4, { factor: 2 }), apply: 'restart', default: 99 },
      { path: 'zEnd', label: 'Ending redshift', tip: 'Redshift the run stops at (it sets the end time)', page: 'gravity', control: num(0, 1e4, { factor: 2 }), apply: 'restart', default: 0 },
      { path: 'boxMpc', label: 'Box size (Mpc/h)', tip: 'The box’s comoving side in Mpc/h. With it the run has physical units, and the readouts show proper densities, pressures and lengths at the current scale factor. Left out, the run is scale free', page: 'gravity', control: num(0, 1e5, { factor: 2 }), apply: 'restart' },
      { path: 'h', label: 'Hubble constant h', tip: 'H0 in units of 100 km/s/Mpc, for the physical units a box size gives', page: 'gravity', control: num(0.1, 2, { step: 0.01 }), apply: 'restart', default: 0.7 },
    ] } },
  { path: 'physics.frame', label: 'Frame', tip: 'An inertial frame, or one that accelerates with the gas’s center of mass or the point masses’, so that what the run follows stays in the box', page: 'gravity', apply: 'restart', default: 'inertial',
    control: pickOf(FRAMES, ['inertial', 'Inertial'], { value: 'gas', label: 'Follows the gas', requires: [{ fact: 'parts.mass' }] }, { value: 'masses', label: 'Follows the masses', requires: [{ fact: 'parts.mass' }] }) },

  // ---- mesh ----
  { path: 'mesh.refineHi', label: 'Refine above', tip: 'Adaptive mesh: a block is split where the normalized second derivative of density or pressure exceeds this anywhere in it. The indicator is near 1 at a shock or contact and small where the gas varies smoothly. Lower refines more', page: 'mesh', control: num(0.05, 1, { step: 0.05 }), apply: 'live', default: 0.8, linkKey: 'refhi', cfg: 'refineHi', requires: ADAPTIVE },
  { path: 'mesh.refineLo', label: 'Merge below', tip: 'Adaptive mesh: four sibling blocks are merged where the indicator is below this in all of them. Kept below the refinement threshold', page: 'mesh', control: num(0, 1, { step: 0.05 }), apply: 'live', default: 0.2, linkKey: 'reflo', cfg: 'refineLo', requires: ADAPTIVE },
  { path: 'mesh.refineRho', label: 'Refine above density', tip: 'Adaptive mesh: gas thinner than this does not ask for refinement, so ripples in the ambient gas far from a star leave its blocks coarse. 0 is off', page: 'mesh', control: num(0, undefined, { factor: 10, quantity: 'density' }), apply: 'live', linkKey: 'refrho', cfg: 'refineRho', requires: ADAPTIVE },
  { path: 'mesh.refineRad', label: 'Refine on the radiation above', tip: 'Adaptive mesh with radiation transport: a block is also split where the normalized second derivative of the radiation energy exceeds the refinement threshold, in cells whose radiation energy density is above this, so a radiation front is followed through transparent gas that asks for nothing itself. Smooth or uniform radiation does not ask for it. 0 is off', page: 'mesh', control: num(0, undefined, { factor: 10 }), apply: 'live', default: 0, linkKey: 'refrad', cfg: 'refineRad', requires: [...ADAPTIVE, { fact: 'radiation' }] },
  { path: 'mesh.refineDense', label: 'Always refine above density', tip: 'Adaptive mesh: gas denser than this is always at the finest level, as the smooth interior of a star must be. 0 is off', page: 'mesh', control: num(0, undefined, { factor: 10, quantity: 'density' }), apply: 'restart', default: 0, requires: ADAPTIVE },
  { path: 'mesh.refineMasses', label: 'Refine around point masses', tip: 'Adaptive mesh: keep the gas around every point mass at the finest level, so that softening and sinks can be as small as the finest cells allow', page: 'mesh', control: check, apply: 'restart', default: false, requires: [...ADAPTIVE, { fact: 'parts.mass' }] },
  { path: 'mesh.timeBins', label: 'Local timesteps', tip: 'Adaptive mesh: blocks of slow gas take longer steps than the fastest block, where that saves work. Automatic: up to 16× longer wherever the run can take them, except with self-gravity or obstacles (choose a limit there), and one timestep for all while they save too little', page: 'mesh', apply: 'shaders', default: -1, linkKey: 'tbins', cfg: 'timeBins', requires: ADAPTIVE, excludes: [{ fact: 'pressure.implicit', reason: 'Not with implicit pressure: one solve couples every cell at one time' }, { fact: 'magnetic.cylindrical', reason: 'Not yet with a magnetic field in an axisymmetric run: the extrapolated coarse faces would need its radial weights' }],
    control: pick([-1, 'Automatic'], [0, 'Off'], [1,'Up to 2× longer'], [2, 'Up to 4× longer'], [3, 'Up to 8× longer'], [4, 'Up to 16× longer'], [5, 'Up to 32× longer']) },
  { path: 'mesh.jeansRefine', label: 'Refine the Jeans length', tip: 'With self-gravity, refine where the Jeans length is under this many cells. 0 is off', page: 'mesh', control: num(0, 64, { integer: true, step: 1 }), apply: 'restart', default: 16, requires: [...ADAPTIVE, ...SELF] },

  // ---- solver ----
  { path: 'physics.riemann', label: 'Riemann solver', tip: 'How the flux between neighboring cells is worked out. HLLC resolves contact waves; its low-Mach version cuts dissipation in slow flow; HLL is the most diffusive and the most robust. With a magnetic field the MHD solver is on (any field part turns it on), and the choices become its MHD versions: HLLC and HLLC, low Mach are both HLLD, which resolves the Alfvén and contact waves; HLL is HLLE. With relativity, HLLC (either) is the relativistic HLLC of Mignone & Bodo (around a black hole, solved in the frame of an observer at each face) and HLL is HLLE; with a field as well, HLLC (either) is the relativistic HLLD of Mignone, Ugliano & Bodo, which costs more per step and gives HLLE at the faces where it finds no solution', page: 'solver', control: pickOf(RIEMANN_KINDS, ['hllc', 'HLLC'], ['hllclm', 'HLLC, low Mach'], ['hll', 'HLL']), apply: 'shaders', default: 'hllc', linkKey: 'riemann', cfg: 'riemann' },
  { path: 'physics.limiter', label: 'Limiter', tip: 'How steeply the reconstruction may vary within a cell: Koren is sharpest, Minmod most diffusive and most robust', page: 'solver', control: pickOf(LIMITER_KINDS, ['koren', 'Third order (Koren)'], ['mc', 'Monotonized central'], ['vanleer', 'van Leer'], ['minmod', 'Minmod']), apply: 'shaders', default: 'koren', linkKey: 'limiter', cfg: 'limiter' },
  { path: 'physics.cfl', label: 'CFL number', tip: 'Timestep as a fraction of the time a signal takes to cross a cell. Smaller is more stable and slower', page: 'solver', control: num(0.05, 1, { step: 0.05 }), apply: 'live', default: 0.8, linkKey: 'cfl', cfg: 'cfl' },
  { path: 'physics.startDamping.rate', label: 'Start-up damping rate', tip: 'For a while after the start, every cell’s velocity is damped at this rate (per unit time), so that whatever settled stars are still out of balance with on the grid is taken away while it is small instead of ringing through the run. The rate falls smoothly to zero over the start-up damping time. 0 is off', page: 'solver', control: num(0, undefined, { factor: 2 }), apply: 'live', default: 0, linkKey: 'sdr', cfg: 'startDamping.rate' },
  { path: 'physics.startDamping.time', label: 'Start-up damping time', tip: 'Time from the start over which the start-up damping falls smoothly to zero (as a half cosine). 0 is off', page: 'solver', control: num(0, undefined, { factor: 2, quantity: 'time' }), apply: 'live', default: 0, linkKey: 'sdt', cfg: 'startDamping.time' },
  { path: 'physics.pressure', label: 'Pressure', tip: 'How the pressure acts. Explicit: in the fluxes between cells, with a timestep that follows the sound speed. Implicit: advection is explicit and the pressure is solved for each step, so the timestep follows the flow speed, however fast the sound: for the liquid and the ideal gas, in Cartesian coordinates, on the uniform grid or the adaptive mesh', page: 'solver', control: pick({ value: 'explicit', label: 'Explicit' }, { value: 'implicit', label: 'Implicit (solved each step)' }), apply: 'restart', default: 'explicit', linkKey: 'psplit', cfg: 'pressure' },
  { path: 'physics.reference', label: 'Reference state', tip: 'Store the gas as its difference from a state at rest in hydrostatic balance, built from the initial state. Single precision then holds small differences to their own size: the pressure differences of slow flow under a large background pressure (below about Mach 0.003 the plain state rounds them away), and a steep atmosphere at rest over many decades of density. Uniform: the initial mean, for a run without gravity. Column: the initial mean in each layer across a uniform field. For the ideal gas with explicit pressure, on the uniform grid', page: 'solver',
    control: pick({ value: 'off', label: 'Off' }, { value: 'uniform', label: 'Uniform (no gravity)', excludes: [{ fact: 'gravity.uniform', reason: 'In a uniform field, take the column' }] }, { value: 'column', label: 'Column (uniform field)', requires: [{ fact: 'gravity.column' }] }),
    apply: 'restart', default: 'off', linkKey: 'ref', cfg: 'reference',
    requires: [{ fact: 'physics.eos', is: 'ideal', reason: 'For the ideal gas, so far' }],
    excludes: [
      { fact: 'mesh.adaptive', reason: 'On the uniform grid only, so far' },
      { fact: 'pressure.implicit', reason: 'With explicit pressure only, so far' },
      { fact: 'magnetic', reason: 'Not with a magnetic field, so far' },
      { fact: 'radiation', reason: 'Not with radiation, so far' },
      { fact: 'species.any', reason: 'Not with species, so far' },
      { fact: 'domain.curvilinear', reason: 'In Cartesian coordinates only' },
      { fact: 'gravity.self', reason: 'Not with self-gravity, so far' },
      { fact: 'parts.body', reason: 'Not with stars or point masses, so far' },
      { fact: 'physics.shear', reason: 'Not in a shearing box' },
      { fact: 'physics.cosmology', reason: 'Not with comoving coordinates' },
      { fact: 'symmetric.x', reason: 'Not with mirror symmetry, so far' }, { fact: 'symmetric.y', reason: 'Not with mirror symmetry, so far' }, { fact: 'symmetric.z', reason: 'Not with mirror symmetry, so far' },
      { fact: 'parts.moving', reason: 'Not with moving obstacles' },
      { fact: 'parts.damping', reason: 'Not with damping zones, so far' },
      { fact: 'reference.blocked' },
    ] },
  { path: 'physics.relativity', label: 'Relativity', tip: 'Special relativity: the gas may move at any speed below light, which is 1 in code units (choose the units so). Shocks, rarefactions and the mixing of fast flows follow the relativistic equations, up to a Lorentz factor of 50 (the limit of single precision), on the uniform grid or the adaptive mesh, in Cartesian, axisymmetric (R, z) or spherical coordinates. The run’s diagnostics give the proper (rest-frame) density and pressure and the largest Lorentz factor; the view, `stats`, `slice` and `probe` give the proper density, v = u / W and the proper pressure. For the ideal gas with gamma at most 2, without gravity or burning. With a magnetic field (relativistic MHD): Cartesian or axisymmetric (R, z), on the uniform grid or the adaptive mesh, without resistivity. Species ride on the conserved density D; cooling acts in the gas’s own frame, over its proper time', page: 'solver',
    control: pick({ value: 'off', label: 'Off (Newtonian)' }, { value: 'special', label: 'Special' }, {
      value: 'general', label: 'General (black hole)',
      tip: 'The gas moves in the curved spacetime of a black hole of fixed mass and spin (the Kerr metric in Cartesian Kerr-Schild coordinates, G = c = 1: lengths and times in units of the hole\u2019s mass). The gas falls through the horizon; the cells well inside it are held. The setup\u2019s velocities are those seen by the observers at rest in the slicing, which far from the hole are the ordinary ones. In 3D, or axisymmetric (R, z) with the hole on the axis; on the uniform grid or the adaptive mesh, without species, so far',
      excludes: [{ fact: 'relativity.grid', reason: 'In 3D Cartesian coordinates or axisymmetric (R, z), so far' }, { fact: 'species.any', reason: 'Not with species, so far' }],
    }),
    apply: 'restart', default: 'off', linkKey: 'sr', cfg: 'relativity',
    requires: [{ fact: 'physics.eos', is: 'ideal', reason: 'For the ideal gas, so far' }],
    excludes: [
      { fact: 'pressure.implicit', reason: 'With explicit pressure only' },
      { fact: 'relativity.field', reason: 'With a magnetic field: Cartesian or axisymmetric (R, z), without mirror symmetry, resistivity or species, so far' },
      { fact: 'radiation', reason: 'Not with radiation' },
      { fact: 'gravity.self', reason: 'Not with gravity: Newtonian gravity with relativistic gas is not consistent' },
      { fact: 'gravity.uniform', reason: 'Not with gravity: Newtonian gravity with relativistic gas is not consistent' },
      { fact: 'parts.body', reason: 'Not with stars or point masses (gravity)' },
      { fact: 'parts.galaxy', reason: 'Not with a galaxy\u2019s potential (gravity)' },
      { fact: 'physics.shear', reason: 'Not in a shearing box' },
      { fact: 'physics.cosmology', reason: 'Not with comoving coordinates' },
      { fact: 'parts.moving', reason: 'Not with moving obstacles' },
      { fact: 'parts.damping', reason: 'Not with damping zones' },
      { fact: 'relativity.blocked' },
    ] },
  { path: 'physics.metric.mass', label: 'Black hole mass', tip: 'General relativity: the hole\u2019s mass M, with G = c = 1. Its horizon is at r = M + (M\u00b2 - a\u00b2)^\u00bd, 2 M without spin; times are in units of M too', page: 'gravity', control: num(1e-6, 1e6, { factor: 2 }), apply: 'restart', default: 1,
    requires: [{ fact: 'physics.relativity', is: 'general' }] },
  { path: 'physics.metric.spin', label: 'Black hole spin', tip: 'The hole\u2019s spin a / M, along +z: 0 for a hole that does not turn, toward 1 for the fastest (negative: turning the other way)', page: 'gravity', control: num(-0.998, 0.998, { step: 0.05 }), apply: 'restart', default: 0,
    requires: [{ fact: 'physics.relativity', is: 'general' }] },
  { path: 'physics.metric.pos', label: 'Black hole position', tip: 'Where the hole is, in the run\u2019s coordinates (the box is centered on the origin)', page: 'gravity', control: { type: 'vec3' }, apply: 'restart', default: [0, 0, 0],
    requires: [{ fact: 'physics.relativity', is: 'general' }] },
  { path: 'physics.metric.excise', label: 'Excised radius', tip: 'Cells within this radius of the hole are held at their initial state: nothing inside the horizon can reach the gas outside, and the center cannot be computed. More than a cell, and a few cells inside the horizon. 0: 0.8 of the horizon\u2019s radius', page: 'gravity', control: num(0, 1e6, { factor: 1.25 }), apply: 'restart', default: 0,
    requires: [{ fact: 'physics.relativity', is: 'general' }] },
  { path: 'physics.metric.outer', label: 'Outer held radius', tip: 'Cells beyond this radius are held at their initial state too, which feeds a steady inflow from outside. 0: none (the box faces decide)', page: 'gravity', control: num(0, 1e9, { factor: 1.25 }), apply: 'restart', default: 0,
    requires: [{ fact: 'physics.relativity', is: 'general' }] },
  { path: 'physics.metric.evolve', label: 'Evolving metric (black holes, or a star)', tip: 'The metric itself is evolved (the Z4c equations with moving punctures, G = c = 1). With black holes among the parts: holes in vacuum, which move, merge and ring, the wave read far out; there is no gas, and the box drawn shows the metric\u2019s fields, which live on a mesh of their own that follows the holes. With a relativistic star among the parts: its gas and the metric together on the run\u2019s own grid; the star holds itself up, rings, or collapses to a black hole', page: 'gravity', control: check, apply: 'restart', default: false,
    requires: [{ fact: 'domain.ndim', is: 3, reason: 'In 3D' }, { fact: 'domain.geometry', is: 'cartesian', reason: 'In Cartesian coordinates' }, { fact: 'physics.relativity', is: 'off', reason: 'Relativity is left off: a star\u2019s gas is relativistic by itself, and the holes have no gas' }, { fact: 'physics.eos', is: 'ideal', reason: 'With the ideal gas' }, { fact: 'parts.puncture', reason: 'Needs a black hole (a puncture) or a relativistic star among the parts' }],
    excludes: [{ fact: 'metric.blocked', reason: 'No other gas physics, gravity, field, radiation, species or other parts; one star, or holes, not both; an adaptive mesh only with a star, in a whole box (no mirrors) and with no per-block timesteps' }] },
  { path: 'physics.metric.extent', label: 'Metric box half-width', tip: 'An evolving metric: how far its own box reaches from the holes\u2019 center, in units of M (a multiple of 64). The waves leave through its faces; farther is cleaner and costs few blocks', page: 'gravity', control: num(64, 1024, { step: 64 }), apply: 'restart', default: 192,
    requires: [{ fact: 'metric.evolve', reason: 'For an evolving metric' }] },
  { path: 'physics.metric.levels', label: 'Refinement about the holes', tip: 'An evolving metric: levels of refinement about each hole below the coarsest cells of 4 M: 5 gives cells of M/8 at the holes, 7 of M/32 (a hole of mass 1/2 needs M/32 to keep its orbit)', page: 'gravity', control: num(3, 9, { integer: true, step: 1 }), apply: 'restart', default: 7,
    requires: [{ fact: 'metric.evolve', reason: 'For an evolving metric' }] },
  { path: 'physics.metric.zone', label: 'Wave zone radius', tip: 'An evolving metric: cells are of M/2 at least out to this radius, and the gravitational wave is read on the sphere at 5/6 of it', page: 'gravity', control: num(8, 256, { factor: 1.25 }), apply: 'restart', default: 48,
    requires: [{ fact: 'metric.evolve', reason: 'For an evolving metric' }] },
  { path: 'physics.metric.half', label: 'Half the space', tip: 'An evolving metric: two equal holes, each the other turned half way about the z axis, are the same after half a turn, and only half of space need be evolved (half the memory and the time). Automatic: where the holes have that symmetry', page: 'gravity', control: pick({ value: 'auto', label: 'Automatic' }, { value: 'off', label: 'Off' }), apply: 'restart', default: 'auto',
    requires: [{ fact: 'metric.evolve', reason: 'For an evolving metric' }] },
  { path: 'physics.isentropicRecon', label: 'Density along the adiabat', tip: 'Reconstruct the density from each neighbor brought to the cell’s pressure along the adiabat, as the balanced reconstruction does the pressure along hydrostatic balance. Where the gas is not smooth (across shocks, in reaction zones, in fast infall) its change to the face density is bounded to a quarter of the density step. Then a layer at the adiabat keeps its entropy at the faces of its cells: with the density reconstructed as it is, a layer stable by a part in 100,000 of the adiabatic gradient convected at Mach 0.008 on 128 cells. For the ideal gas', page: 'solver', control: check, apply: 'shaders', default: true, linkKey: 'isen', cfg: 'isentropicRecon',
    requires: [{ fact: 'physics.eos', is: 'ideal', reason: 'For the ideal gas' }] },
  { path: 'physics.storedPrims', label: 'Stored primitives', tip: 'Uniform grid: convert each cell from its conserved state to density, velocity and pressure once a step and keep the result, instead of converting it again at every one of the some twenty loads of the cell in a step. The results are the same. It costs 32 bytes of GPU memory per cell, and saves most where the equation of state solves for its temperature or reads a table (Helmholtz or ANEOS: steps about three times faster on an A100). Automatic: on for every equation of state but the ideal gas, the barotropic gas and the liquid', page: 'solver', control: pick({ value: 'auto', label: 'Automatic' }, { value: 'on', label: 'On' }, { value: 'off', label: 'Off' }), apply: 'restart', default: 'auto', linkKey: 'sprim', excludes: [{ fact: 'mesh.adaptive', reason: 'The adaptive mesh stores its primitives anyway' }, { fact: 'magnetic', reason: 'Not with a magnetic field' }] },
  { path: 'physics.cutCells', label: 'Partly filled cells', tip: 'Obstacles cut the cells their surfaces cross: each cell holds gas in a share of its volume and each face is open in a share of its area, so a body keeps its true shape below a cell (a thin blade, its pitch), where the plain grid makes it a staircase of whole cells. For the liquid with implicit pressure, on the uniform grid, with obstacles at rest', page: 'solver', control: check, apply: 'restart', default: false, linkKey: 'cut', cfg: 'cutCells', show: { path: 'physics.pressure', is: ['implicit'] },
    requires: [{ fact: 'pressure.implicit' }, { fact: 'physics.eos', is: 'liquid', reason: 'For the liquid, so far' }],
    excludes: [
      { fact: 'mesh.adaptive', reason: 'On the uniform grid only, so far' },
      { fact: 'parts.moving', reason: 'Obstacles at rest only, so far' },
      { fact: 'species.any', reason: 'Not with species, so far' },
      { fact: 'magnetic', reason: 'Not with a magnetic field' },
      { fact: 'radiation', reason: 'Not with radiation, so far' },
      { fact: 'domain.curvilinear', reason: 'In Cartesian coordinates only' },
      { fact: 'symmetric.x', reason: 'Not with mirror symmetry, so far' }, { fact: 'symmetric.y', reason: 'Not with mirror symmetry, so far' }, { fact: 'symmetric.z', reason: 'Not with mirror symmetry, so far' },
      { fact: 'physics.shear', reason: 'Not in a shearing box' },
      { fact: 'physics.cosmology', reason: 'Not with comoving coordinates' },
    ] },
  { path: 'physics.pressureCycles', label: 'Pressure V-cycles', tip: 'Implicit pressure: multigrid V-cycles per step (warm-started). More converge the pressure further, at more cost', page: 'solver', control: num(1, 16, { integer: true, step: 1 }), apply: 'restart', default: 3, linkKey: 'pcycles', cfg: 'pressureCycles', show: { path: 'physics.pressure', is: ['implicit'] } },
  { path: 'physics.pressureTol', label: 'Pressure tolerance', tip: 'Implicit pressure: the residual of the pressure equation after a step\u2019s V-cycles, relative to its largest right-hand side, above which the step is counted as unconverged', page: 'solver', control: num(1e-8, 1, { factor: 10 }), apply: 'live', default: 1e-4, linkKey: 'ptol', cfg: 'pressureTol', show: { path: 'physics.pressure', is: ['implicit'] } },
  { path: 'physics.acousticCfl', label: 'Acoustic steps per step', tip: 'Implicit pressure: the most steps of the explicit scheme that one step may span. It is what bounds the step of a liquid at rest; sound that a step spans many times over is damped', page: 'solver', control: num(1, 1e6, { factor: 2 }), apply: 'live', default: 1000, linkKey: 'acfl', cfg: 'acousticCfl', show: { path: 'physics.pressure', is: ['implicit'] } },

  // ---- the background the parts are painted on ----
  { path: 'background.rho', label: 'Ambient density', tip: 'Density of the gas that fills the box where no part puts anything else. With stars, the gas around them', page: 'parts', control: num(1e-300, undefined, { factor: 10, quantity: 'density' }), apply: 'restart', default: 1, excludes: [{ fact: 'parts.flow.whole', reason: 'Not used with a flow that fills the box' }] },
  { path: 'background.p', label: 'Ambient pressure', tip: 'Pressure of that gas. With stars and left empty, the pressure of the stars’ outermost layer', page: 'parts', control: num(0, undefined, { factor: 10 }), apply: 'restart', excludes: [{ fact: 'parts.flow.whole', reason: 'Not used with a flow that fills the box' }] },
  { path: 'background.v', label: 'Ambient velocity', tip: 'Velocity of that gas', page: 'parts', control: { type: 'vec3' }, apply: 'restart', default: [0, 0, 0], excludes: [{ fact: 'parts.flow.whole', reason: 'Not used with a flow that fills the box' }] },
  { path: 'background.s', label: 'Ambient dye', tip: 'Passive scalar of that gas: a dye carried with it', page: 'parts', control: num(0, 1, { step: 0.1 }), apply: 'restart', default: 0, excludes: [{ fact: 'parts.flow.whole', reason: 'Not used with a flow that fills the box' }] },
  { path: 'background.X', label: 'Ambient composition', tip: 'Mass fractions of that gas, by species name', page: 'parts', control: { type: 'fractions' }, apply: 'restart' },
  { path: 'background.cut', label: 'Stars end at density', tip: 'With stars: a cell thinner than this is ambient gas, not star. Left empty, a polytrope ends where the ambient gas would be as hot as its center', page: 'parts', control: num(0, undefined, { factor: 10 }), apply: 'restart', requires: [{ fact: 'parts.star' }] },
];

const POS: Option = { path: 'pos', label: 'Position', tip: 'Where it starts, relative to the box center', page: 'parts', control: { type: 'vec3' }, apply: 'restart', default: [0, 0, 0] };
const VEL: Option = { path: 'vel', label: 'Velocity', tip: 'How it moves at the start', page: 'parts', control: { type: 'vec3' }, apply: 'restart', default: [0, 0, 0] };
const P = <T extends Partial<Option>>(o: T & Pick<Option, 'path' | 'label' | 'tip' | 'control'>): Option => ({ page: 'parts', apply: 'restart', ...o });

const SHAPE: Option[] = [
  P({ path: 'shape.type', label: 'Shape', tip: 'A sphere (a cylinder in 2D), a box, the half of space on one side of a plane, or a mesh file (STL, OBJ, PLY, glTF; its cross-section through its center in 2D)', control: pickOf(SHAPE_TYPES, ['sphere', 'Sphere'], ['box', 'Box'], ['half', 'Half-space'], ['mesh', 'Mesh file']), default: 'sphere' }),
  P({ path: 'shape.center', label: 'Center', tip: 'Center of the sphere, or where the middle of the mesh\u2019s bounding box goes', control: { type: 'vec3' }, default: [0, 0, 0], show: { path: 'shape.type', is: ['sphere', 'mesh'] } }),
  P({ path: 'shape.file', label: 'File', tip: 'The mesh file: its name beside the setup document (the runner, the MCP server), a file dropped on the Setup dialog, or a URL. STL, OBJ, PLY, glTF or GLB. STEP and IGES are not read: export STL or glTF from the CAD program', control: { type: 'text' }, default: '', show: { path: 'shape.type', is: ['mesh'] } }),
  P({ path: 'shape.anchor', label: 'Placed by', tip: 'What the center places: the middle of the mesh\u2019s bounding box, or the file\u2019s own origin (a rotor\u2019s hub, which a rotor\u2019s frame needs on its axis)', control: pickOf(MESH_ANCHORS, ['box', 'The middle of its box'], ['origin', 'The file\u2019s origin']), default: 'box', show: { path: 'shape.type', is: ['mesh'] } }),
  P({ path: 'shape.node', label: 'Part of the file', tip: 'A glTF node or an OBJ group, with the parts below it. Empty: the whole file', control: { type: 'text' }, show: { path: 'shape.type', is: ['mesh'] } }),
  P({ path: 'shape.fit', label: 'Fit', tip: 'The mesh\u2019s longest side, as a fraction of the box. STL has no units: give this or the scale', control: num(0, 1, { step: 0.05 }), show: { path: 'shape.type', is: ['mesh'] } }),
  P({ path: 'shape.scale', label: 'Scale', tip: 'A factor on the file\u2019s lengths, instead of fitting it to the box (glTF\u2019s are meters)', control: num(0, undefined, { factor: 2 }), show: { path: 'shape.type', is: ['mesh'] } }),
  P({ path: 'shape.up', label: 'Up axis', tip: 'Which of the file\u2019s axes is up: y for glTF and most 3D programs, z for most CAD. It becomes the box\u2019s z (y in 2D)', control: pickOf(MESH_UPS, ['x', 'x'], ['y', 'y'], ['z', 'z']), default: 'z', show: { path: 'shape.type', is: ['mesh'] } }),
  P({ path: 'shape.radius', label: 'Radius', tip: 'Radius of the sphere', control: num(0, undefined, { factor: 1.25, quantity: 'length' }), default: 0.1, show: { path: 'shape.type', is: ['sphere'] } }),
  P({ path: 'shape.radiusCells', label: 'Radius in cells', tip: 'Instead of the radius: this many finest cells, whatever the resolution (a point explosion)', control: num(0.5, 64, { step: 0.5 }), show: { path: 'shape.type', is: ['sphere'] } }),
  P({ path: 'shape.min', label: 'Lower corner', tip: 'Corner of the box nearest -x, -y, -z', control: { type: 'vec3' }, default: [-0.1, -0.1, -0.1], show: { path: 'shape.type', is: ['box'] } }),
  P({ path: 'shape.max', label: 'Upper corner', tip: 'Corner of the box nearest +x, +y, +z', control: { type: 'vec3' }, default: [0.1, 0.1, 0.1], show: { path: 'shape.type', is: ['box'] } }),
  P({ path: 'shape.rotate', label: 'Rotation', tip: 'Degrees the box or mesh is turned about its center: about x, then y, then z. In 2D only the turn about z counts for a box', control: { type: 'vec3' }, default: [0, 0, 0], show: { path: 'shape.type', is: ['box', 'mesh'] } }),
  P({ path: 'shape.normal', label: 'Normal', tip: 'The plane’s normal: the shape is the side the normal points away from', control: { type: 'vec3' }, default: [1, 0, 0], show: { path: 'shape.type', is: ['half'] } }),
  P({ path: 'shape.at', label: 'Plane at', tip: 'Distance of the plane from the box center, along its normal', control: num(undefined, undefined, { step: 0.05, quantity: 'length' }), default: 0, show: { path: 'shape.type', is: ['half'] } }),
];

export const PART_OPTIONS: Record<PartKind, PartOption> = {
  cluster: {
    kind: 'cluster', label: 'Particles', tip: 'Light particles: a ball of them that live on the mesh. Without a mass they are tracers that follow the flow’s gravity; with a mass and self-gravity they pull on the gas and on one another, softened at about two cells (plans/hybrid-particles.md)',
    excludes: [
      { fact: 'domain.ndim', is: 1, reason: 'Not in one dimension' },
      { fact: 'domain.curvilinear', reason: 'On a Cartesian grid only' },
      { fact: 'symmetric.x' }, { fact: 'symmetric.y' }, { fact: 'symmetric.z' },
      { fact: 'physics.cosmology' }, { fact: 'physics.shear' },
    ],
    make: () => ({ kind: 'cluster', count: 1000, mass: 0, radius: 0.1 }),
    fields: [
      P({ path: 'count', label: 'Count', tip: 'How many particles', control: num(1, 4194304, { integer: true, factor: 2 }), default: 1000 }),
      P({ path: 'mass', label: 'Total mass', tip: 'Their mass together, shared equally: 0 makes them tracers, which pull on nothing', control: num(0, undefined, { factor: 1.25, quantity: 'mass' }), default: 0 }),
      P({ path: 'profile', label: 'Profile', tip: 'A Plummer sphere (the radius is its scale radius; cut at ten of them) or a ball of uniform density (a disk in 2D)', control: pickOf(CLUSTER_PROFILES, ['plummer', 'Plummer sphere'], ['uniform', 'Uniform ball']), default: 'plummer' }),
      P({ path: 'radius', label: 'Radius', tip: 'The Plummer sphere’s scale radius, or the ball’s radius', control: num(0, undefined, { factor: 1.25, quantity: 'length' }), default: 0.1 }),
      POS, VEL,
      P({ path: 'velocities', label: 'Velocities', tip: 'At rest (relative to the velocity above), or drawn from the Plummer sphere’s own equilibrium in its own gravity (3D)', control: pickOf(CLUSTER_VELOCITIES, ['rest', 'At rest'], ['virial', 'In equilibrium']), default: 'rest' }),
      P({ path: 'seed', label: 'Random seed', tip: 'Which random draw of positions and velocities', control: num(1, 4294967295, { integer: true, step: 1 }), default: 1 }),
    ],
  },
  mass: {
    kind: 'mass', label: 'Point mass', tip: 'A point mass: softened gravity on the gas, with a sink that takes gas in. Point masses pull on one another and feel the gas', max: 32,
    excludes: NOT_PERIODIC,
    make: () => ({ kind: 'mass', gm: 1, soft: 0.05 }),
    fields: [
      P({ path: 'gm', label: 'G M', tip: 'Its mass times G, in code units', control: num(0, undefined, { factor: 2 }), default: 1 }),
      POS, VEL,
      P({ path: 'soft', label: 'Softening', tip: 'Plummer softening length of its gravity: at least two cells, and two cells if left empty. Changes take effect without a restart', control: num(0, undefined, { step: 0.01, quantity: 'length' }), apply: 'live' }),
      P({ path: 'sink', label: 'Sink radius', tip: 'Radius within which it takes gas in: the softening length if left empty, 0 for none. Changes take effect without a restart', control: num(0, undefined, { step: 0.01, quantity: 'length' }), apply: 'live' }),
      P({ path: 'sinkRate', label: 'Sink rate', tip: 'Removal rate at the sink’s center, in units of sqrt(G M / radius³)', control: num(0, undefined, { factor: 2 }), default: 1, apply: 'live' }),
      P({ path: 'onOrbit', label: 'Hold on its orbit', tip: 'The other point masses move it; the gas does not: neither the gas\u2019s pull nor what its sink takes changes its motion, and it does not grow. A binary with both masses held keeps the orbit it was given, as in most studies of circumbinary disks. What the sink takes is still counted. Changes take effect without a restart', control: check, default: false, apply: 'live' }),
      P({ path: 'massless', label: 'Massless', tip: 'A particle without a mass of its own: it pulls on nothing and moves as the gas and the masses pull it', control: check, default: false }),
      P({ path: 'fixed', label: 'Held in place', tip: 'Nothing moves it, whatever pulls on it or it takes in', control: check, default: false }),
      P({ path: 'withGas', label: 'Move with the gas', tip: 'It feels every force a parcel of the gas feels where it is (pressure, magnetic, viscous, gravity, the frame’s), so it is carried as the gas is, keeping any velocity of its own relative to the gas: there is no drag. Not with Held in place or Hold on its orbit. Changes take effect without a restart', control: check, default: false, apply: 'live' }),
    ],
  },
  orbit: {
    kind: 'orbit', label: 'Orbit', tip: 'Not an object: puts two bodies on a Kepler orbit', requires: [{ fact: 'parts.body' }],
    make: () => ({ kind: 'orbit', of: ['', ''], type: 'binary', separation: 1, ecc: 0 }),
    fields: [
      P({ path: 'of', label: 'Bodies', tip: 'The two bodies it places: point masses or stars (binary), a star and a point mass (flyby), or two stars (collision)', control: { type: 'ref', kinds: ['mass', 'star'], count: 2 } }),
      P({ path: 'type', label: 'Kind of orbit', tip: 'Binary: two bodies, point masses or stars, about their center of mass, at pericenter; on a circular orbit its stars turn with it and start in the balance of the Roche potential. Flyby: a point mass on a parabola about a star that stays at the origin (a tidal disruption in the star’s frame). Collision: two stars on a parabola about their center of mass', control: pickOf(ORBIT_TYPES, ['binary', 'Binary'], ['flyby', 'Flyby (star and mass)'], ['collision', 'Collision (two stars)']), default: 'binary' }),
      P({ path: 'q', label: 'Mass ratio', tip: 'Mass of the second body over the first. It sets their masses: in a binary of two point masses the total stays, in a binary with a star or a flyby the star’s', control: num(1e-6, 1e9, { factor: 1.25 }), show: { path: 'type', is: ['binary', 'flyby'] } }),
      P({ path: 'separation', label: 'Separation', tip: 'Semi-major axis of the binary’s orbit', control: num(1e-6, undefined, { factor: 1.25, quantity: 'length' }), default: 1, show: { path: 'type', is: ['binary'] } }),
      P({ path: 'ecc', label: 'Eccentricity', tip: 'Eccentricity of the binary’s orbit', control: num(0, 0.95, { step: 0.05 }), default: 0, show: { path: 'type', is: ['binary'] } }),
      P({ path: 'incl', label: 'Inclination (°)', tip: 'Tilt of the binary’s orbit about the line through pericenter, in degrees (3D): 180 is retrograde', control: num(0, 180, { step: 1 }), default: 0, show: { path: 'type', is: ['binary'] } }),
      P({ path: 'fill', label: 'Roche lobe fill', tip: 'In place of the separation: the first body, a star, is this many times the size of its Roche lobe (Eggleton 1983), which sets how far apart the two are. 1 just fills it; above 1 it pours gas through L1 onto its companion from the start', control: num(0.05, 2, { step: 0.01 }), show: { path: 'type', is: ['binary'] } }),
      P({ path: 'corotating', label: 'Corotating frame', tip: 'A circular binary: the run is in the frame turning with the orbit, so the bodies start at rest and a binary in balance stays still', control: check, default: false, show: { path: 'type', is: ['binary'] } }),
      P({ path: 'track', label: 'Follow the orbit', tip: 'With the corotating frame: the frame turns faster or slower as the orbit changes (mass transfer, drag, gas lost through the faces), keeping the line between the two bodies where it started, and the gas and the point masses feel the Euler force of its changing turn. It follows the axis of the stars’ and point masses’ quadrupole, so any two bodies can be followed', control: check, default: false, show: { path: 'type', is: ['binary'] } }),
      P({ path: 'release', label: 'Release after a merger', tip: 'With the frame following the orbit: once the mass no longer looks like a binary (the axis of its quadrupole fades, as when one star is torn apart over the other), the frame stops following the axis and comes to rest over about an orbit, and the run carries on in an inertial frame, where the energy and momentum it keeps are the true ones', control: check, default: false, show: { path: 'track', is: [true] } }),
      P({ path: 'retrograde', label: 'Retrograde', tip: 'In 2D: the binary orbits clockwise', control: check, default: false, show: { path: 'type', is: ['binary'] } }),
      P({ path: 'beta', label: 'Impact parameter β', tip: 'Tidal radius over pericenter distance: above 1 the mass passes inside the star’s tidal radius', control: num(0.05, 20, { step: 0.1 }), default: 1, show: { path: 'type', is: ['flyby'] } }),
      P({ path: 'start', label: 'Starts at (tidal radii)', tip: 'Separation at the start, in tidal radii (never inside 1.5 pericenters)', control: num(1, 20, { step: 0.5 }), default: 3, show: { path: 'type', is: ['flyby'] } }),
      P({ path: 'debris', label: 'Debris energies', tip: 'Bin the star’s gas by its orbital energy about the mass, for the rate at which bound debris returns', control: check, default: false, show: { path: 'type', is: ['flyby'] } }),
      P({ path: 'impact', label: 'Impact parameter', tip: 'Pericenter distance over the sum of the two radii: 0 is head-on, 1 just grazes', control: num(0, 5, { step: 0.1 }), default: 0, show: { path: 'type', is: ['collision'] } }),
      P({ path: 'starts', label: 'Starts at (sums of radii)', tip: 'Separation at the start, in sums of the two radii (closer if they would not fit in the box)', control: num(1.05, 20, { step: 0.5 }), default: 4, show: { path: 'type', is: ['collision'] } }),
    ],
  },
  star: {
    kind: 'star', label: 'Star', tip: 'A polytrope, a cold white dwarf or a planet of ANEOS materials, settled into the grid’s own hydrostatic balance before the run', max: 4,
    requires: [...IN_SPACE, { fact: 'physics.gravity', is: 'isolated', reason: 'Needs isolated self-gravity: it is what holds a star together' }],
    excludes: NOT_PERIODIC,
    make: () => ({ kind: 'star', type: 'polytrope', n: 1.5, mass: 1, radius: 0.2 }),
    fields: [
      P({ path: 'type', label: 'Kind of star', tip: 'A polytrope of index n, a cold white dwarf held up by degenerate electrons, or a planet of an ANEOS material, with or without a core of another (physical units)', control: pickOf(STAR_TYPES,
        { value: 'polytrope', label: 'Polytrope', requires: [{ fact: 'eos.energy' }], excludes: [{ fact: 'parts.star.white-dwarf', reason: 'Not available with a white dwarf: the two are settled with different gases' }] },
        { value: 'white-dwarf', label: 'White dwarf', requires: [{ fact: 'eos.degenerate' }], excludes: [{ fact: 'parts.star.polytrope', reason: 'Not available with a polytropic star: the two are settled with different gases' }] },
        { value: 'planet', label: 'Planet (rock, iron, ice)', requires: [{ fact: 'eos.aneos' }] }), default: 'polytrope' }),
      P({ path: 'n', label: 'Polytropic index n', tip: 'The star’s structure, p = K ρ^(1 + 1/n): the larger n, the more centrally concentrated. Stable against convection only if the gas’s adiabatic index is at least 1 + 1/n', control: num(0.5, 4.5, { step: 0.5 }), default: 1.5, show: { path: 'type', is: ['polytrope'] } }),
      P({ path: 'mass', label: 'Mass', tip: 'Its mass, in code units (solar masses for a white dwarf in its usual units)', control: num(1e-12, undefined, { factor: 1.25, quantity: 'mass' }), default: 1 }),
      P({ path: 'radius', label: 'Radius', tip: 'A polytrope’s radius, in code units. A white dwarf’s follows from its mass', control: num(1e-12, undefined, { factor: 1.25, quantity: 'length' }), default: 0.2, show: { path: 'type', is: ['polytrope'] } }),
      P({ path: 'material', label: 'Material', tip: `What a planet is made of; with a core, its mantle. A run holds two materials at most, and they are its species: the mantle’s first. ${ANEOS_CODE_CREDIT}`, control: pick(...ANEOS_MATERIALS.map((m): [Value, string, string] => [m, ANEOS_LABELS[m], ANEOS_CREDITS[m]])), default: 'pyrolite', show: { path: 'type', is: ['planet'] } }),
      P({ path: 'coreMaterial', label: 'Core material', tip: 'A planet’s core, if it has one: the inner part of its mass, of this material', control: pick(...ANEOS_MATERIALS.map((m): [Value, string, string] => [m, ANEOS_LABELS[m], ANEOS_CREDITS[m]])), show: { path: 'type', is: ['planet'] } }),
      P({ path: 'coreFraction', label: 'Core mass fraction', tip: 'The core’s share of a planet’s mass (the Earth’s is 0.32)', control: num(0.01, 0.99, { step: 0.05 }), default: 0.3, show: { path: 'type', is: ['planet'] } }),
      P({ path: 'surfaceT', label: 'Surface temperature (K)', tip: 'A planet’s temperature at its surface, in kelvin. Each of its layers lies along its adiabat from there: 2000 K is a body still hot from its accretion, as the published giant-impact calculations start', control: num(50, 20000, { factor: 1.25 }), default: 2000, show: { path: 'type', is: ['planet'] } }),
      P({ path: 'rhoc', label: 'Central density', tip: 'Instead of the mass: a polytrope’s central density', control: num(1e-300, undefined, { factor: 2, quantity: 'density' }), show: { path: 'type', is: ['polytrope'] } }),
      P({ path: 'core', label: 'Point-mass core', tip: 'A giant: part of the star’s mass is a point mass at its center, and the rest a polytropic envelope in balance with its own gravity and the core’s softened pull. The core moves with the star and then as the gas and the other masses pull it. By mass and radius only',
        show: { path: 'type', is: ['polytrope'] },
        control: { type: 'group', optional: true, fields: [
          P({ path: 'mass', label: 'Core mass', tip: 'The core’s share of the star’s mass, in code units: less than the star’s', control: num(1e-12, undefined, { factor: 1.25, quantity: 'mass' }), default: 0.4 }),
          P({ path: 'soft', label: 'Core softening', tip: 'Plummer softening length of the core’s gravity: a twentieth of the star’s radius if left empty. At least two finest cells, and the envelope’s steep inner part should span several', control: num(1e-12, undefined, { factor: 1.25, quantity: 'length' }) }),
        ] } }),
      POS, VEL,
      P({ path: 'dye', label: 'Dye', tip: 'Passive scalar of its gas, which tells the stars apart: spread over (0, 1] by their order if left empty', control: num(0, 1, { step: 0.1 }) }),
      P({ path: 'X', label: 'Composition', tip: 'Mass fractions of its gas, by species name (the ambient gas’s if left empty)', control: { type: 'fractions' } }),
      P({ path: 'field', label: 'Magnetic field inside', tip: 'A field confined to the star: a dipole along z or a tangled Kolmogorov field, with plasma beta at the center; or the same as Guillochon & McCourt (2017) set them, by their β_M',
        control: { type: 'group', optional: true, fields: [
          P({ path: 'type', label: 'Shape', tip: 'Dipole or random, by the plasma beta at the center; or Guillochon & McCourt’s, by β_M', control: pickOf(STAR_FIELD_TYPES, ['dipole', 'Dipole'], ['random', 'Random'], ['gm17-dipole', 'Dipole (G&M 2017)'], ['gm17-random', 'Random (G&M 2017)']), default: 'dipole' }),
          P({ path: 'beta', label: 'Plasma beta', tip: 'Gas pressure over magnetic pressure B² / 2 at the center (or β_M): the larger, the weaker the field', control: num(1, 1e12, { factor: 10 }), default: 1000 }),
          P({ path: 'seed', label: 'Random seed', tip: 'Which random field: each seed gives another', control: num(1, 9999, { integer: true, step: 1 }), default: 1 }),
          P({ path: 'cut', label: 'Field edge', tip: 'Dipole or random: the field is zero where the pressure is below this fraction of the central pressure; 0 takes it to the surface. Left empty, the star’s own: 1% for a white dwarf or a star from a table, the surface for a polytrope', control: num(0, 0.99, { step: 0.01 }) }),
          P({ path: 'taper', label: 'Field profile', tip: 'Dipole or random: how the field falls off toward the surface. With the pressure, the plasma beta climbs steeply in the outer layers (as 1 / p); with its square root, the beta stays about what it is at the center, out to the field’s edge, as in Guillochon & McCourt’s fields', control: pickOf(STAR_FIELD_TAPERS, ['pressure', 'With the pressure'], ['sqrt', 'With √p (even beta)']), default: 'pressure' }),
        ] } }),
    ],
  },
  disk: {
    kind: 'disk', label: 'Disk', tip: 'A gas disk in the x-y plane about one or more bodies', requires: [{ fact: 'parts.body', reason: 'Needs a point mass or a star to orbit' }],
    excludes: NOT_PERIODIC,
    make: () => ({ kind: 'disk', about: [], profile: 'balanced', rIn: 0.3, rOut: 1, sigma0: 1e-3, slope: -1.5, cs: 0.1, floor: 1e-8 }),
    fields: [
      P({ path: 'about', label: 'Orbits', tip: 'The point masses or stars it orbits: about several, their total mass. The disk is centered on their center of mass and moves with it. About a star, keep the inner radius outside 1.3 of the star\u2019s radius: the star is settled within that', control: { type: 'ref', kinds: ['mass', 'star'], count: 'any' } }),
      P({ path: 'profile', label: 'Profile', tip: 'Thin: a surface density with a cavity and a Gaussian vertical profile, on circular orbits (the binary’s disk). Balanced: a midplane density in vertical balance with the softened potential, rotating as its pressure gradient asks (the magnetized disk); 3D only', control: pickOf(DISK_PROFILES, ['thin', 'Thin, with a cavity'], { value: 'balanced', label: 'Balanced', requires: IN_3D }), default: 'balanced' }),
      P({ path: 'rIn', label: 'Inner radius', tip: 'Where the disk is tapered away toward the center (the cavity’s radius)', control: num(1e-6, undefined, { factor: 1.25, quantity: 'length' }), default: 0.3 }),
      P({ path: 'rOut', label: 'Outer radius', tip: 'Where the disk is tapered away outward', control: num(1e-6, undefined, { factor: 1.25, quantity: 'length' }), default: 1 }),
      P({ path: 'sigma0', label: 'Density scale', tip: 'Thin: the surface density. Balanced: the midplane density at r = 1', control: num(1e-300, undefined, { factor: 2 }), default: 1e-3 }),
      P({ path: 'slope', label: 'Density slope', tip: 'Balanced: the midplane density goes as r to this power (-3/2 is a flat surface density)', control: num(-4, 2, { step: 0.25 }), default: -1.5, show: { path: 'profile', is: ['balanced'] } }),
      P({ path: 'radialFn', label: 'Radial profile (formula)', tip: 'A density profile of your own in radius, as a formula of r: the surface density (thin) or the midplane density (balanced). It replaces the density scale\u2019s law, the slope and the tapers. Example: sigma0 * (r / rIn)^-1 * exp(-(r / rOut)^2) * step(r - rIn). Names: r, rIn, rOut, sigma0, cs, H (the scale height cs / \u03a9 at r), pi, e. Functions: ' + Object.keys(FUNCTIONS).join(', ') + '; powers as x^y. Where it is not a positive number there is no disk. A file may give a table of points instead (radial)', control: { type: 'text' } }),
      P({ path: 'verticalFn', label: 'Vertical profile (formula)', tip: 'A density profile of your own in height, as a formula of z, the height above the midplane (the same on both sides), relative to the midplane: it replaces the Gaussian (thin) or the balance with the potential (balanced). Examples: exp(-z^2 / 2), 1 / cosh(z)^2, max(1 - z / 3, 0). Such a disk is in vertical balance only if the profile is, and settles as the run starts. 3D only. A file may give a table of points instead (vertical)', control: { type: 'text' }, requires: IN_3D }),
      P({ path: 'verticalIn', label: 'Heights in', tip: 'The z of the vertical profile: in scale heights cs / \u03a9 of each radius (the profile then flares with the disk), or in code lengths', control: pickOf(DISK_HEIGHTS, ['H', 'Scale heights'], ['length', 'Code lengths']), default: 'H' }),
      P({ path: 'cs', label: 'Sound speed', tip: 'Sound speed of the disk’s gas: its scale height is cs / Ω', control: num(1e-6, undefined, { factor: 1.25, quantity: 'velocity' }), default: 0.1 }),
      P({ path: 'floor', label: 'Gas outside the disk', tip: 'Thin: a fraction of the density scale. Balanced: the density of the ambient gas', control: num(0, undefined, { factor: 10 }), default: 1e-8 }),
      P({ path: 'damp', label: 'Damping zone', tip: 'Beyond a radius the gas is relaxed toward the disk as it started, more strongly toward the box’s edge, so the outer disk is a reservoir and the boundaries see only it',
        excludes: [{ fact: 'parts.damping', reason: 'A run has one damping zone: another disk already has it' }],
        control: { type: 'group', optional: true, fields: [
          P({ path: 'from', label: 'Damping from r', tip: 'Radius from the box center where the damping zone starts', control: num(0, 1e30, { step: 0.25, quantity: 'length' }), default: 1, apply: 'live', linkKey: 'dampr', cfg: 'dampRadius' }),
          P({ path: 'rate', label: 'Damping rate', tip: 'How many times per local orbital period the gas at the box edge is relaxed toward its initial state. 0 is off', control: num(0, 1e30, { step: 0.5 }), default: 3, apply: 'live', linkKey: 'damprate', cfg: 'dampRate' }),
        ] } }),
      P({ path: 'loops', label: 'Field loops', tip: 'Poloidal loops of magnetic field inside the disk, with no net flux: the seed of the magnetorotational instability',
        control: { type: 'group', optional: true, fields: [
          P({ path: 'beta', label: 'Plasma beta at the midplane', tip: 'Gas pressure over magnetic pressure where two loops meet: the larger, the weaker the field', control: num(1, 1e9, { factor: 2 }), default: 50 }),
          P({ path: 'span', label: 'Span of a loop', tip: 'Each loop spans this factor in radius', control: num(1.05, 4, { step: 0.05 }), default: 1.35 }),
          P({ path: 'count', label: 'Loops', tip: 'How many loops, outward from the inner radius', control: num(1, 16, { integer: true, step: 1 }), default: 4 }),
        ] } }),
      P({ path: 'stresses', label: 'Disk diagnostics', tip: 'Report the disk’s stresses and MRI quality factors about the first point mass', control: check, default: false }),
    ],
  },
  region: {
    kind: 'region', label: 'Gas region', tip: 'A shape with a state (density, pressure, velocity, dye, composition) that replaces what is under it. A value left empty keeps what is there',
    make: () => ({ kind: 'region', shape: { type: 'sphere', radius: 0.1 }, rho: 2 }),
    fields: [
      ...SHAPE,
      P({ path: 'rho', label: 'Density', tip: 'Density inside the shape', control: num(1e-300, undefined, { factor: 2, quantity: 'density' }) }),
      P({ path: 'p', label: 'Pressure', tip: 'Pressure inside the shape', control: num(0, undefined, { factor: 2 }) }),
      P({ path: 'energy', label: 'Total energy', tip: 'Instead of a pressure: this much energy in all, spread evenly over the sphere’s cells (a point explosion; per unit length in 2D)', control: num(0, undefined, { factor: 2 }), show: { path: 'shape.type', is: ['sphere'] }, requires: ENERGY }),
      P({ path: 'v', label: 'Velocity', tip: 'Velocity inside the shape', control: { type: 'vec3' } }),
      P({ path: 's', label: 'Dye', tip: 'Passive scalar inside the shape', control: num(0, 1, { step: 0.1 }) }),
      P({ path: 'X', label: 'Composition', tip: 'Mass fractions inside the shape, by species name', control: { type: 'fractions' } }),
      P({ path: 'erad', label: 'Radiation energy', tip: 'With radiation transport: the radiation’s energy density inside the shape. Empty: that in equilibrium with the gas, a T⁴', control: num(0, undefined, { factor: 2 }), requires: [{ fact: 'radiation' }] }),
      P({ path: 'frad', label: 'Radiation flux', tip: 'With radiation transport: the radiation’s flux inside the shape, at most c times its energy (a beam). Empty: the flux of diffusion. With an inflow over the same shape, a lamp that shines for the whole run', control: { type: 'vec3' }, requires: [{ fact: 'radiation' }] }),
      P({ path: 'supersample', label: 'Smooth edge (samples)', tip: 'A sphere’s edge cells take the share of their volume inside it, from this many samples a side. Empty: a sharp edge', control: num(2, 8, { integer: true, step: 1 }), show: { path: 'shape.type', is: ['sphere'] } }),
    ],
  },
  obstacle: {
    kind: 'obstacle', label: 'Obstacle', tip: 'A solid body the gas reflects off',
    // A shearing box's x faces are periodic with a shift along y that grows with time: a solid
    // across them meets its own image shifted, gas against solid (random test seed 20151: a
    // band across the box gained mass, then its timestep collapsed).
    excludes: [{ fact: 'physics.shear', reason: 'Not in a shearing box: its x faces would meet the obstacle shifted along y' }],
    make: () => ({ kind: 'obstacle', shape: { type: 'box', min: [-0.1, -0.1, -0.1], max: [0.1, 0.1, 0.1] } }),
    fields: [
      ...SHAPE,
      P({ path: 'refine', label: 'Refines', tip: 'On an adaptive mesh: Surface refines every block within a band of the obstacle’s surface, decided from its shape (so a part thinner than a coarse cell is whole at the finest level); Swept, everywhere its surface passes as it moves (a rotor’s disk; for a body at rest the same as Surface); Off leaves it to the flow’s own refinement', control: pickOf(REFINE_MODES, ['surface', 'Its surface'], ['swept', 'All it sweeps'], ['off', 'Off']), default: 'surface', requires: ADAPTIVE }),
      P({ path: 'refineBand', label: 'Refined band (cells)', tip: 'How far from the surface the mesh is kept at the obstacle’s level, in finest cells', control: num(0, 64, { step: 1 }), default: 4, requires: ADAPTIVE, show: { path: 'refine', is: ['surface', 'swept'] } }),
      P({ path: 'refineLevel', label: 'Refined to level', tip: 'The level its band is kept at, 0 the coarsest. Empty: the finest', control: num(0, MAX_AMR_LEVELS, { integer: true, step: 1 }), requires: ADAPTIVE, show: { path: 'refine', is: ['surface', 'swept'] } }),
    ],
  },
  tunnel: {
    kind: 'tunnel', label: 'Wind tunnel', max: 1,
    tip: 'A stream through the box from an inlet to an outlet with a sponge, and the box\u2019s faces, its gas and its background set to match: put obstacles in it, and the diagnostics give their drag and lift coefficients. Below Mach 0.3 the gas is the liquid with implicit pressure; above, an ideal gas',
    excludes: [{ fact: 'magnetic', reason: 'Obstacles take no magnetic field' }, { fact: 'domain.curvilinear', reason: 'The tunnel is Cartesian' }],
    make: () => ({ kind: 'tunnel', speed: 1, axis: 'x', sponge: 0.1, mach: 0.1 }),
    fields: [
      P({ path: 'speed', label: 'Speed', tip: 'The stream\u2019s speed', control: num(0, undefined, { factor: 1.25, quantity: 'velocity' }), default: 1 }),
      P({ path: 'axis', label: 'Along', tip: 'The axis the stream flows along, toward +. Yaw and angle of attack turn the body, not the stream', control: pickOf(AXES, ['x', 'x'], ['y', 'y'], ['z', 'z']), default: 'x' }),
      P({ path: 'mach', label: 'Mach number', tip: 'The stream\u2019s speed over the gas\u2019s sound speed. Below 0.3 the gas is the liquid with implicit pressure (incompressible, in effect); above, an ideal gas with the explicit scheme (shocks)', control: num(0.01, 5, { factor: 1.25 }), default: 0.1 }),
      P({ path: 'rho', label: 'Density', tip: 'The gas\u2019s density', control: num(0, undefined, { factor: 2, quantity: 'density' }), default: 1 }),
      P({ path: 'sides', label: 'Sides and roof', tip: 'Slip: walls the gas slides along. Open: faces it may leave by. Periodic: the box repeats sideways', control: pickOf(TUNNEL_SIDES, ['slip', 'Slip walls'], ['open', 'Open'], ['periodic', 'Periodic']), default: 'slip' }),
      P({ path: 'floor', label: 'Floor', tip: 'The lower face along the box\u2019s up axis (z in 3D, y in 2D): as the sides, a slip wall, a no-slip wall, or a wall moving with the stream (a car on a road)', control: pickOf(TUNNEL_FLOORS, ['none', 'As the sides'], ['slip', 'Slip wall'], ['fixed', 'No-slip wall'], ['moving', 'Moving with the stream']), default: 'none' }),
      P({ path: 'sponge', label: 'Sponge', tip: 'The outlet\u2019s damping zone, as a fraction of the box\u2019s length: it pulls the gas back to the stream so that the wake leaves without reflecting. 0 for none', control: num(0, 0.5, { step: 0.05 }), default: 0.1 }),
      P({ path: 'inlet', label: 'Inlet cells', tip: 'Cells held at the stream\u2019s state at the upstream face: finest cells on a uniform grid, the coarsest level\u2019s on blocks', control: num(1, 16, { step: 1, integer: true }), default: 2 }),
      P({ path: 'rotor', label: 'Rotor frame', tip: 'An angular velocity about the stream\u2019s axis through the box\u2019s center: the run is in the frame that turns at it, so that a rotor centered there is at rest (the stream is U - Omega x r, the corners of the box held at it). Torque and thrust then come steady. 0: none. 3D only', control: num(undefined, undefined, { step: 0.5 }), default: 0, requires: [{ fact: 'domain.ndim', is: 3, reason: 'A rotor turns about the stream, out of the plane of a 2D run' }] }),
      P({ path: 'area', label: 'Reference area', tip: 'The area the force coefficients are over (a length in 2D). Empty: the first obstacle\u2019s shadow along the stream', control: num(0, undefined, { factor: 2 }) }),
      P({ path: 'length', label: 'Reference length', tip: 'The length the moment coefficients are over. Empty: the square root of the area (the area itself in 2D)', control: num(0, undefined, { factor: 2, quantity: 'length' }) }),
    ],
  },
  inflow: {
    kind: 'inflow', label: 'Inflow', tip: 'Cells held at their initial state for the whole run: an inlet',
    make: () => ({ kind: 'inflow', shape: { type: 'box', min: [-0.5, -0.5, -0.5], max: [-0.45, 0.5, 0.5] } }),
    fields: [...SHAPE],
  },
  galaxy: {
    kind: 'galaxy', label: 'Galaxy', tip: 'A galaxy\u2019s static potential about the box\u2019s center, in the plane z = 0: a dark halo, a stellar disk and a bulge (plans/hybrid-particles.md G4). Its gas is the galaxy-gas flow', max: 1,
    excludes: [...NOT_PERIODIC, { fact: 'domain.ndim', is: 1, reason: 'A disk galaxy needs two or three dimensions' }, { fact: 'domain.curvilinear', reason: 'On a Cartesian grid only' }],
    make: () => ({ kind: 'galaxy', halo: { v0: 22, rc: 6 }, disk: { mass: 1720, a: 3, b: 0.3 }, bulge: { mass: 430, a: 0.5 } }),
    fields: [
      P({ path: 'halo', label: 'Dark halo', tip: 'Logarithmic: Phi = v0\u00b2 / 2 ln(Rc\u00b2 + R\u00b2 + z\u00b2 / q\u00b2), a rotation curve rising to v0 beyond the core radius',
        control: { type: 'group', optional: true, fields: [
          P({ path: 'v0', label: 'Circular speed', tip: 'The halo\u2019s circular speed far from its core', control: num(0, undefined, { factor: 1.1, quantity: 'velocity' }), default: 22 }),
          P({ path: 'rc', label: 'Core radius', tip: 'Inside it the halo\u2019s rotation curve rises linearly', control: num(1e-6, undefined, { factor: 1.25, quantity: 'length' }), default: 6 }),
          P({ path: 'q', label: 'Flattening', tip: 'The axis ratio of its equipotentials: 1 is round', control: num(0.5, 1.5, { step: 0.05 }), default: 1 }),
        ] } }),
      P({ path: 'disk', label: 'Stellar disk', tip: 'Miyamoto-Nagai: Phi = -G M / sqrt(R\u00b2 + (a + sqrt(z\u00b2 + b\u00b2))\u00b2)',
        control: { type: 'group', optional: true, fields: [
          P({ path: 'mass', label: 'Mass', tip: 'The stellar disk\u2019s mass', control: num(0, undefined, { factor: 1.25, quantity: 'mass' }), default: 1720 }),
          P({ path: 'a', label: 'Scale length', tip: 'Its radial scale', control: num(1e-6, undefined, { factor: 1.25, quantity: 'length' }), default: 3 }),
          P({ path: 'b', label: 'Scale height', tip: 'Its vertical scale', control: num(1e-6, undefined, { factor: 1.25, quantity: 'length' }), default: 0.3 }),
        ] } }),
      P({ path: 'bulge', label: 'Bulge', tip: 'Hernquist: Phi = -G M / (r + a)',
        control: { type: 'group', optional: true, fields: [
          P({ path: 'mass', label: 'Mass', tip: 'The bulge\u2019s mass', control: num(0, undefined, { factor: 1.25, quantity: 'mass' }), default: 430 }),
          P({ path: 'a', label: 'Scale radius', tip: 'Its scale radius', control: num(1e-6, undefined, { factor: 1.25, quantity: 'length' }), default: 0.5 }),
        ] } }),
      P({ path: 'spiral', label: 'Spiral arms', tip: 'A logarithmic spiral potential (Roberts 1969), static in the frame turning at the pattern speed: set the rotating frame’s Ω (z) to the pattern speed. Inside corotation the gas shocks as it enters the arms',
        control: { type: 'group', optional: true, fields: [
          P({ path: 'arms', label: 'Arms', tip: 'How many arms', control: num(1, 8, { integer: true, step: 1 }), default: 2 }),
          P({ path: 'pitch', label: 'Pitch angle', tip: 'The arms’ pitch angle, in degrees: small is tightly wound', control: num(1, 60, { step: 1 }), default: 15 }),
          P({ path: 'strength', label: 'Strength', tip: 'The arms’ radial pull over the circular speed squared at r0 over R: 0.05 is 5%', control: num(0, 1, { step: 0.01 }), default: 0.05 }),
          P({ path: 'r0', label: 'Reference radius', tip: 'Where the circular speed the strength is relative to is taken', control: num(1e-6, undefined, { factor: 1.25, quantity: 'length' }), default: 8 }),
          P({ path: 'rIn', label: 'Inner radius', tip: 'Inside it the arms fade away (as R² / (R² + rIn²))', control: num(0, undefined, { step: 0.25, quantity: 'length' }), default: 1 }),
          P({ path: 'zs', label: 'Scale height', tip: 'In 3D, the arms’ potential falls off with height as 1 / cosh(z / zs); 0 is no falloff', control: num(0, undefined, { step: 0.1, quantity: 'length' }), default: 0.5 }),
          P({ path: 'ramp', label: 'Ramp time', tip: 'The arms grow from nothing to full strength over this time (a smooth step), so that the gas is not shocked by their sudden appearance', control: num(0, undefined, { step: 0.25, quantity: 'time' }), default: 2.9 }),
        ] } }),
      P({ path: 'live', label: 'Live stars', tip: 'In 3D with self-gravity: the stellar disk and bulge as particles that move and pull, drawn from the same densities with velocities that balance them (Hernquist 1993), instead of a static potential. Only the halo stays static',
        control: { type: 'group', optional: true, fields: [
          P({ path: 'count', label: 'Disk particles', tip: 'How many particles make the stellar disk: more is less noise (each takes 48 bytes of GPU memory)', control: num(0, 16777216, { integer: true, factor: 2 }), default: 2000000 }),
          P({ path: 'bulgeCount', label: 'Bulge particles', tip: 'How many particles make the bulge (default: a quarter of the disk’s)', control: num(0, 16777216, { integer: true, factor: 2 }) }),
          P({ path: 'toomre', label: 'Stars’ Toomre Q at 8', tip: 'The stellar disk’s Q = σ_R κ / (3.36 G Σ) at 8 (kpc in the galaxy presets), through its radial velocity dispersion: below about 1.5 it grows arms and may form a bar', control: num(0.3, 10, { step: 0.1 }), default: 1.5 }),
          P({ path: 'rMax', label: 'Outer radius', tip: 'The disk and bulge are drawn out to this radius (default: 0.9 of the box’s half-width)', control: num(1e-6, undefined, { factor: 1.25, quantity: 'length' }) }),
          P({ path: 'zMax', label: 'Height', tip: 'The disk is drawn out to this height above and below the plane (default: 0.2 of the box’s half-width)', control: num(1e-6, undefined, { factor: 1.25, quantity: 'length' }) }),
          P({ path: 'seed', label: 'Random seed', tip: 'Which draw of the particles', control: num(1, 4294967295, { integer: true, step: 1 }), default: 1 }),
        ] } }),
    ],
  },
  puncture: {
    kind: 'puncture', label: 'Black hole', tip: 'A black hole of an evolving metric: a puncture with a mass, a momentum and a spin (Bowen-York data), in units with G = c = 1 and lengths from the holes\u2019 center, the origin. The holes, their momenta lie in the plane z = 0 and the spins along z, so far',
    requires: [{ fact: 'metric.evolve', reason: 'Needs an evolving metric (Gravity: Evolving metric)' }], max: 2,
    make: () => ({ kind: 'puncture', mass: 1, pos: [0, 0, 0] }),
    fields: [
      P({ path: 'mass', label: 'Mass parameter', tip: 'The puncture\u2019s mass parameter. The hole\u2019s own mass is a little more with momentum, spin or another hole near (0.483 gives 0.505 in the orbit preset)', control: num(1e-3, 1e3, { factor: 2 }), default: 1 }),
      P({ path: 'pos', label: 'Position', tip: 'Where the hole starts, from the origin, in the plane z = 0', control: { type: 'vec3' }, default: [0, 0, 0] }),
      P({ path: 'momentum', label: 'Momentum', tip: 'The hole\u2019s linear momentum, in the plane z = 0. Two holes\u2019 momenta are to sum to zero, or the pair drifts off', control: { type: 'vec3' }, default: [0, 0, 0] }),
      P({ path: 'spin', label: 'Spin', tip: 'The hole\u2019s spin angular momentum J, along z (J / M\u00b2 is below 0.93 for these data)', control: { type: 'vec3' }, default: [0, 0, 0] }),
    ],
  },
  tov: {
    kind: 'tov', label: 'Relativistic star', tip: 'A star in equilibrium in general relativity, of the gas p = K \u03c1^\u03b3 (\u03b3 the ideal gas\u2019s, at most 2), at the origin, in units with G = c = 1 (and the solar mass 1 for a neutron star: lengths of 1.48 km, times of 4.9 \u00b5s). Its gas and the metric are evolved together on the run\u2019s grid, which needs some 20 cells across its radius. With the mirrors of the box, an octant is enough. Two stars (with an adaptive mesh) start on data solved for with both there, and may collide',
    requires: [{ fact: 'metric.evolve', reason: 'Needs an evolving metric (Gravity: Evolving metric)' }], max: 2,
    make: () => ({ kind: 'tov', rhoC: 1.28e-3, K: 100, pressure: 1 }),
    fields: [
      P({ path: 'rhoC', label: 'Central density', tip: 'The rest-mass density at the center. With K = 100 and \u03b3 = 2: 1.28e-3 is a star of 1.4 solar masses and radius 9.6 (14 km); the mass is largest, 1.64, near 3.2e-3, and a star denser than that collapses', control: num(1e-6, 1, { factor: 1.25 }), default: 1.28e-3 }),
      P({ path: 'K', label: 'K', tip: 'The constant of p = K \u03c1^\u03b3', control: num(1e-3, 1e6, { factor: 2 }), default: 100 }),
      P({ path: 'pos', label: 'Position', tip: 'Where the star\u2019s center starts', control: { type: 'vec3' }, default: [0, 0, 0] }),
      P({ path: 'vx', label: 'Speed along x', tip: 'The star moving along x at this fraction of the speed of light: the star and its metric boosted. An adaptive mesh follows it', control: num(-0.5, 0.5, { step: 0.05 }), default: 0 }),
      P({ path: 'vy', label: 'Speed along y', tip: 'Its speed along y, as a fraction of light\u2019s', control: num(-0.5, 0.5, { step: 0.05 }), default: 0 }),
      P({ path: 'vz', label: 'Speed along z', tip: 'Its speed along z, as a fraction of light\u2019s', control: num(-0.5, 0.5, { step: 0.05 }), default: 0 }),
      P({ path: 'pressure', label: 'Starting pressure', tip: 'The pressure the run starts with, as a fraction of the balanced one. 1: at rest (the grid alone sets it ringing, faintly). A little less sets the star ringing in its radial mode; for a star past the largest mass, it tips it into collapse', control: num(0.5, 1.5, { step: 0.01 }), default: 1 }),
    ],
  },
  field: {
    kind: 'field', label: 'Uniform magnetic field', tip: 'A uniform field through the whole box, in units where the magnetic pressure is B² / 2',
    make: () => ({ kind: 'field', b: [0, 0, 0.1] }),
    fields: [
      P({ path: 'b', label: 'Field', tip: 'The field’s vector', control: { type: 'vec3' } }),
      P({ path: 'up', label: 'Strength, upward', tip: 'Instead of a vector: a strength along the axis drawn upward (y in 2D, z in 3D)', control: num(undefined, undefined, { factor: 2 }) }),
    ],
  },
  flow: {
    kind: 'flow', label: 'Flow', tip: 'A named, built-in initial condition with its parameters, for what shapes cannot say',
    make: () => ({ kind: 'flow', name: Object.keys(FLOWS)[0] }),
    fields: [],
  },
};

/** A flow part's fields, from the flow's own definition. */
export function flowOptions(name: string): Option[] {
  const def = FLOWS[name];
  if (!def) return [];
  return Object.entries(def.fields).map(([key, f]) =>
    P({ path: key, label: f.label, tip: f.tip ?? f.label, default: f.default, apply: f.apply ?? 'restart',
      control: typeof f.default === 'boolean' ? check : num(f.min, f.max, { ...(f.step !== undefined ? { step: f.step } : {}), ...(f.factor !== undefined ? { factor: f.factor } : {}) }) }));
}

/** The fields of a part: its kind's, and for a flow the named flow's. */
const Z = <T extends Partial<Option>>(o: T & Pick<Option, 'path' | 'label' | 'tip' | 'control'>): Option => ({ page: 'mesh', apply: 'restart', ...o });

/** Where a zone may be: L1 or a star. The dialog offers the setup's own stars (ui/setup/dialog.ts). */
const ZONE_AT = pick(['L1', 'L1', 'The inner Lagrange point of a circular binary with a star']);

const anchorFields = (tip: string): Option[] => [
  Z({ path: 'at', label: 'About', tip: `${tip}: L1 or a star`, control: ZONE_AT, default: 'L1' }),
  Z({ path: 'r', label: 'Radius', tip: 'In code units, or in the star’s radii', control: num(0, undefined, { factor: 1.5 }), default: 1 }),
  Z({ path: 'radii', label: 'In star radii', tip: 'The radius is in the star’s radii (about a star only)', control: check, default: false }),
];

const planeFields: Option[] = (['x', 'y', 'z'] as const).map((a) => Z({ path: a, label: a, tip: `The plane ${a} = this, in the box’s coordinates`, control: num(undefined, undefined, { nullable: true, factor: 1.5 }) }));

/**
 * The fields of a refinement zone (mesh.zones, amr/zones.ts), relative to the zone: a sphere or
 * shell about L1 or a star, or the cone tangent to two such spheres; its tier; and the side of a
 * plane it is kept to.
 */
export const ZONE_FIELDS: Option[] = [
  Z({ path: 'name', label: 'Name', tip: 'What the zone is called (the list shows it)', control: { type: 'text' } }),
  Z({ path: 'shape', label: 'Shape', tip: 'A sphere or a shell about L1 or a star, or the cone tangent to two such spheres, bridging them', control: pick(['sphere', 'Sphere or shell'], ['cone', 'Cone between two spheres']), default: 'sphere' }),
  Z({ path: 'tier', label: 'Tier', tip: 'When blocks run short, the lowest tier gives up its blocks first: tier 1 is kept at the finest level longest. Gas in no zone gives way before any zone', control: num(1, 99, { integer: true, step: 1 }), default: 1 }),
  ...anchorFields('Its center').map((o) => ({ ...o, show: { path: 'shape', is: ['sphere'] } })),
  Z({ path: 'rIn', label: 'Inner radius', tip: 'A shell: empty inside this radius (in the star’s radii with In star radii). Empty: a whole sphere', control: num(0, undefined, { nullable: true, factor: 1.5 }), show: { path: 'shape', is: ['sphere'] } }),
  Z({ path: 'from', label: 'First sphere', tip: 'The sphere the cone starts at', control: { type: 'group', optional: false, fields: anchorFields('The first sphere’s center') }, default: null, show: { path: 'shape', is: ['cone'] } }),
  Z({ path: 'to', label: 'Second sphere', tip: 'The sphere the cone ends at', control: { type: 'group', optional: false, fields: anchorFields('The second sphere’s center') }, default: null, show: { path: 'shape', is: ['cone'] } }),
  Z({ path: 'below', label: 'Only below a plane', tip: 'Keep only the side of a plane below it: y 0 is the half below the line of centers, seen from above', control: { type: 'group', optional: true, fields: planeFields } }),
  Z({ path: 'above', label: 'Only above a plane', tip: 'Keep only the side of a plane above it', control: { type: 'group', optional: true, fields: planeFields } }),
];

export function partFields(part: Part): Option[] {
  if (part.kind !== 'flow') return PART_OPTIONS[part.kind].fields;
  return [
    P({ path: 'name', label: 'Flow', tip: 'Which built-in initial condition', default: part.name,
      control: pick(...Object.values(FLOWS).map((f): Choice => ({ value: f.name, label: f.label, tip: f.tip, ...(f.requires ? { requires: f.requires } : {}), excludes: [
        ...(f.excludes ?? []),
        ...(f.wholeBox ? [{ fact: 'parts.flow.whole', reason: 'Only one flow can fill the whole box' }, ...(f.liquid ? [] : [{ fact: 'physics.eos', is: 'liquid', reason: 'Not for the liquid: its densities stray far from the liquid’s one reference density' }])] : []),
        // A field given on the faces, not by a potential, is divergence-free in Cartesian
        // coordinates only: in (R, z) a radial field has B_R / R besides (random test seed 10747).
        ...(f.face && !f.potential ? [{ fact: 'domain.curvilinear', reason: 'Not in an axisymmetric or spherical run: its field is divergence-free in Cartesian coordinates only' }] : []),
      ] }))) }),
    ...flowOptions(part.name),
  ];
}

/** Options with their groups' fields laid out flat, each path whole ('damp.rate'). */
export function flatten(options: Option[], prefix = ''): Option[] {
  return options.flatMap((o) => {
    const path = prefix + o.path;
    return o.control.type === 'group' ? [{ ...o, path }, ...flatten(o.control.fields, `${path}.`)] : [{ ...o, path }];
  });
}

/** Every general option by its path, groups' fields included. */
export const OPTION_BY_PATH: Record<string, Option> = Object.fromEntries(flatten(OPTIONS).map((o) => [o.path, o]));

/** The option a path of a document leads to: a general one, or a part's field ('parts.2.ecc'). */
export function optionAt(spec: SetupSpec, path: string): Option | undefined {
  const m = /^parts\.(\d+)\.(.+)$/.exec(path);
  if (!m) return OPTION_BY_PATH[path];
  const part = spec.parts?.[+m[1]];
  return part ? flatten(partFields(part)).find((o) => o.path === m[2]) : undefined;
}

/** An option's value in a document, or its default. */
export function valueAt(spec: SetupSpec, path: string): unknown {
  const v = getPath(spec, path);
  return v !== undefined ? v : optionAt(spec, path)?.default;
}

/** What is wrong with a setup that a list of options cannot say: checks on values, each a sentence. */
export interface Issue {
  level: 'error' | 'warning';
  text: string;
  /** the part or option it is about */
  path?: string;
}

/** Every rule a setup breaks: an option set, a choice made or a part present that its rules do not allow. */
export function ruleIssues(spec: SetupSpec): Issue[] {
  const out: Issue[] = [];
  // A setting of the adaptive mesh on a uniform grid is idle, not wrong: the grid may change.
  const unavailable = (o: { requires?: Rule[]; excludes?: Rule[] }, facts: Record<string, Value>) => unavailableIn({ requires: o.requires?.filter((r) => r.fact !== 'mesh.adaptive'), excludes: o.excludes }, facts);
  const add = (what: string, path: string, why: string[]) => why.forEach((w) => out.push({ level: 'error', path, text: `${what}: ${w.charAt(0).toLowerCase()}${w.slice(1)}` }));
  const visit = (options: Option[], base: unknown, prefix: string, name: string, facts: Record<string, Value>) => {
    for (const o of options) {
      const v = getPath(base, o.path);
      if (v === undefined || v === false || v === 0 || v === null) continue;
      add(`${name}${o.label}`, prefix + o.path, unavailable(o, facts));
      if (o.control.type === 'select') {
        const c = o.control.choices.find((k) => k.value === v);
        if (c) add(`${name}${o.label}: ${c.label}`, prefix + o.path, unavailable(c, facts));
      }
      if (o.control.type === 'group') {
        if (o.control.forms) {
          const f = formOf(o.control.forms, v);
          add(`${name}${o.label}: ${f.label}`, prefix + o.path, unavailable(f, facts));
        }
        visit(o.control.fields, v, `${prefix}${o.path}.`, name, facts);
      }
    }
  };
  visit(OPTIONS, spec, '', '', factsOf(spec));
  (spec.parts ?? []).forEach((p, i) => {
    // A part is judged against the setup without it: what it excludes is a second of its kind.
    const facts = factsWithout(spec, i);
    const k = PART_OPTIONS[p.kind];
    add(k.label, `parts.${i}`, unavailable(k, facts));
    visit(partFields(p), p, `parts.${i}.`, `${k.label}: `, facts);
  });
  // The periodic choice of a face is one option six times: judged once.
  const facts = factsOf(spec);
  if (facts['bc.periodic']) add('A periodic face', 'domain.bc', unavailable(BC_CHOICES[0], facts));
  return out;
}

/** The facts of a setup without one of its parts: what that part's own rules are judged against. */
export function factsWithout(spec: SetupSpec, index: number): Record<string, Value> {
  return factsOf({ ...spec, parts: (spec.parts ?? []).filter((_, i) => i !== index) });
}
