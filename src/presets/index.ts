// The presets: one setup document per file in this folder (setup/spec.ts). Each is compiled to
// the Problem the solvers take; the menu, its families and variants come from the files' own
// `group`, `family` and `variant`.
import { compiledFrom, type Compiled } from '../setup/compile';
import { resolveExtends } from '../setup/extends';
import type { SetupSpec } from '../setup/spec';
import type { Problem } from '../problems/types';

const files = import.meta.glob('./*.json', { eager: true, import: 'default' }) as Record<string, SetupSpec>;

/** The files as they are in the repository, by preset id. */
export const PRESET_FILES: Record<string, SetupSpec> = Object.fromEntries(Object.values(files).map((f) => [f.id!, f]));

/**
 * The order of the preset list: groups, problems and variants appear as they first do here. A
 * file not listed goes last, in its own group.
 */
export const PRESET_ORDER: readonly string[] = [
  // Instabilities
  'kelvin-helmholtz', 'kelvin-helmholtz-he-h', 'kelvin-helmholtz-mhd', 'kelvin-helmholtz-4d', 'rayleigh-taylor', 'rayleigh-taylor-4d', 'convection', 'thermal-instability', 'thermal-instability-hhe', 'cloud-crushing', 'cloud-crushing-adiabatic', 'driven-turbulence', 'driven-turbulence-4d', 'driven-turbulence-4d-128',
  // Slow flows
  'taylor-green', 'shear-layers', 'cylinder-wake', 'wind-tunnel', 'wind-turbine', 'lid-driven-cavity', 'lid-driven-cavity-liquid', 'gresho', 'gresho-gas',
  // Shocks and blasts
  'sedov', 'sedov-4d', 'sedov-rad', 'blast-axisymmetric', 'blast-spherical', 'sod-x', 'sod-y', 'sod-z', 'sod-diag', 'sod-diag-4d', 'strong-shock',
  'riemann-einfeldt', 'riemann-stationary-contact', 'riemann-slow-shock', 'riemann-shock-contact-shock', 'riemann-leblanc',
  'blast-atmosphere', 'shu-osher', 'woodward-colella', 'riemann-2d-3', 'riemann-2d-6', 'riemann-2d-12',
  'noh-spherical', 'noh-cylindrical', 'noh-planar', 'noh-cartesian', 'uniform-collapse-spherical', 'uniform-collapse-cylindrical', 'uniform-collapse-planar',
  'coggeshall-1', 'coggeshall-2', 'coggeshall-6',
  'mader', 'ehep',
  'forward-step', 'hypersphere-4d', 'torus-wind-4d', 'wake-4d', 'colliding-branes-4d', 'shock-bubble',
  'detonation-stable', 'detonation-pulsating', 'detonation-cellular', 'detonation-co',
  'aneos-shock-rock', 'aneos-shock-iron', 'aneos-shock-water',
  // Radiation
  'radiating-sphere', 'sedov-rad-transport', 'radiation-shadow', 'radiative-shock', 'radiative-shock-supercritical', 'radiation-star',
  // Weather on a planet
  'local-forecast',
  'jet-stream',
  'mountain-waves',
  'hot-jupiter-weather',
  'hot-jupiter-layers',
  'storm-track',
  'hurricane',
  'hurricane-atlantic',
  'earth-climate',
  'earth-mountains',
  'earth-rain',
  'jupiter-bands',
  'great-red-spot',
  'great-red-spot-layers',
  'planet-weather',
  // Stars and planets: single bodies in their own gravity
  'polytrope', 'polytrope-dipole', 'polytrope-random', 'polytrope-rotating', 'white-dwarf', 'sub-chandra', 'planet', 'icy-world',
  // Gravitational collapse
  'jeans', 'evrard', 'sphere', 'isothermal-collapse', 'second-collapse', 'zeldovich-pancake', 'plummer', 'plummer-collapse',
  // Binaries and encounters: two bodies, at least one of them gas
  'roche-lobe-overflow', 'roche-lobe-overflow-stars', 'common-envelope', 'common-envelope-ideal',
  'tidal-disruption', 'tidal-disruption-hhe', 'tidal-disruption-full', 'tidal-disruption-n3', 'tidal-disruption-n3-full', 'tidal-disruption-dipole', 'tidal-disruption-random', 'tidal-disruption-full-random',
  'wd-collision', 'wd-collision-burning', 'moon-forming-impact',
  // Accretion disks
  'binary', 'bondi', 'bondi-hoyle', 'mri-disk', 'shearing-wave', 'mri-box',
  // Galaxies
  'galaxy-disk', 'galaxy-disk-3d', 'galaxy-shocks', 'galaxy-shocks-3d', 'galaxy-gas', 'galaxy-ism', 'galaxy', 'galaxy-live-ism',
  // Magnetic fields
  'orszag-tang', 'mhd-blast', 'mhd-rotor', 'brio-wu', 'field-loop', 'field-loop-dense', 'alfven-wave', 'alfven-collision', 'alfven-packets', 'tearing', 'island-coalescence', 'x-point', 'driven-turbulence-mhd',
  // Special relativity
  'sr-blast-1', 'sr-blast-2', 'sr-blast-transverse', 'sr-blast-2d', 'sr-riemann-2d', 'sr-shock-cloud', 'sr-kelvin-helmholtz', 'sr-orszag-tang', 'sr-jet', 'sr-jet-cold', 'sr-jet-amr', 'sr-jet-axisymmetric', 'sr-jet-breakout', 'sr-jet-breakout-amr', 'sr-jet-breakout-cooling', 'sr-jet-breakout-3d', 'sr-jet-breakout-cooling-3d',
  // General relativity
  'gr-torus', 'gr-torus-spin', 'gr-torus-rz', 'gr-torus-field', 'gr-torus-field-rz', 'gr-torus-tilted', 'gr-torus-amr', 'gr-torus-field-amr', 'gr-bondi',
  'black-holes-orbit', 'black-holes-wave', 'black-holes-head-on', 'black-holes-single', 'relativistic-star', 'relativistic-star-collapse', 'relativistic-star-moving', 'relativistic-star-collision', 'relativistic-star-orbit',
  // Fuzzy dark matter
  'soliton-merger',
  // Tests and sandbox
  'advection', 'sound-pulse-4d', 'sound-pulse-3d', 'atmosphere', 'rock-in-water', 'empty', 'empty-mhd', 'shaderous-logo',
];

const whole = new Map<string, SetupSpec>();
/** A preset's whole document (its `extends` resolved), or undefined if this build has no such preset. */
export function presetSpec(id: string): SetupSpec | undefined {
  let s = whole.get(id);
  if (!s && PRESET_FILES[id]) whole.set(id, (s = resolveExtends(PRESET_FILES[id], (parent) => PRESET_FILES[parent])));
  return s;
}

const rank = (id: string) => {
  const i = PRESET_ORDER.indexOf(id);
  return i < 0 ? PRESET_ORDER.length : i;
};
export const PRESET_IDS: string[] = Object.keys(PRESET_FILES).sort((a, b) => rank(a) - rank(b) || a.localeCompare(b));

const compiled = new Map<string, Compiled>();
/** A preset, compiled (once). */
export function preset(id: string): Compiled {
  let c = compiled.get(id);
  if (!c) {
    const spec = presetSpec(id);
    if (!spec) throw new Error(`unknown problem: ${id}`);
    compiled.set(id, (c = compiledFrom(spec)));
  }
  return c;
}

/** A problem in the menu: one or more variants of the same setup, each a preset of its own. */
export interface ProblemFamily {
  id: string;
  label: string;
  /** `spec` is its document; `problem` compiles it (preset), so listing presets should not read it: some take a second. */
  variants: { id: string; label: string; spec: SetupSpec; readonly problem: Problem }[];
}

/** The problem menu, in loose groups. The first variant of a problem is the one it opens with. */
export const MENU: { group: string; families: ProblemFamily[] }[] = [];
for (const id of PRESET_IDS) {
  const spec = presetSpec(id)!;
  const groupName = spec.group ?? 'Other';
  let group = MENU.find((g) => g.group === groupName);
  if (!group) MENU.push((group = { group: groupName, families: [] }));
  const famId = spec.family ?? id;
  let fam = group.families.find((f) => f.id === famId);
  if (!fam) group.families.push((fam = { id: famId, label: spec.familyName ?? spec.name ?? id, variants: [] }));
  fam.variants.push({ id, label: spec.variant ?? 'Standard', spec, get problem() { return preset(id).problem; } });
}

export const FAMILIES: ProblemFamily[] = MENU.flatMap((g) => g.families);

export const problemById = (id: string): Problem => preset(id).problem;

/** The menu entry a preset belongs to. */
export const familyOf = (id: string): ProblemFamily => {
  const f = FAMILIES.find((q) => q.variants.some((v) => v.id === id));
  if (!f) throw new Error(`unknown problem: ${id}`);
  return f;
};

/** A menu entry by its id. */
export const familyById = (id: string): ProblemFamily => {
  const f = FAMILIES.find((q) => q.id === id);
  if (!f) throw new Error(`unknown problem: ${id}`);
  return f;
};
