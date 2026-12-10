// "Surprise me": a random, legal setup that is worth watching and fits the GPU memory budget,
// and a short summary of it for the page's modal.
//
// The setup comes from the random generator (random.ts, the one the randomized tests use), kept to
// the features that make something happen on the screen: the presets (the first of the menu three
// times as often), gravity, the equations of state, cooling, radiation, burning, relativity,
// viscosity, the kinds of body and the built-in flows. Options that only change numerics (limiters,
// floors, units, mirror planes, faces) stay at what the preset or the box has.
//
// It is a deterministic function of the seed and the budget: the document carries the seed in its
// name and blurb, so a draw that is liked can be shared as a link (the page's links hold a custom
// setup whole) or drawn again from its seed.
import { BS, MAX_AMR_LEVELS } from '../amr/tree';
import { AmrSim } from '../amr/amr_sim';
import { maxAmrLevels, gridBytes, leafIndexBytes } from '../create';
import { EOS_LABELS } from '../eos/eos';
import { PRESET_IDS, presetSpec } from '../presets';
import { configFor, onBlocks, Sim } from '../sim';
import { compiledFrom } from './compile';
import { FLOWS } from './parts/flow';
import { cloneSetup, type Part, type SetupSpec } from './spec';
import { errorsOf, generate, type Feature } from './random';

/** The share of the budget a drawn setup may take: the rest is for what the estimate leaves out (gravity's solver, radiation, the view). */
export const HEADROOM = 0.75;

/** Options whose features make a visible difference to a run; the rest only matter to a test. */
const VISIBLE_OPTIONS = /^(physics\.(gravity|eos|cooling|radiation|burn:|viscosity$|conductivity$|resistivity$|driving\.accel$|relativity|rotation\.omega$|sinks\.on$|stars\.on$|cosmology$|shear$)|domain\.geometry)/;
/** Kinds of body worth drawing (a field of its own is drawn with the flows). */
const VISIBLE_PARTS = new Set(['cluster', 'mass', 'orbit', 'star', 'disk', 'region', 'obstacle', 'tunnel', 'inflow', 'galaxy']);

/** Whether a feature of the option table is one Surprise me draws. */
export function visible(f: Feature): boolean {
  if (f.type === 'flow') return !f.path;
  if (f.type === 'part') return !f.path && VISIBLE_PARTS.has(f.kind!);
  if (f.type === 'face') return false;
  return VISIBLE_OPTIONS.test(f.id);
}

/** The presets a draw starts from: the menu's first thirty, which show off the code, three times as often as the rest. */
function presetPool(): string[] {
  return [...PRESET_IDS.slice(0, 30), ...PRESET_IDS.slice(0, 30), ...PRESET_IDS];
}

/**
 * GPU bytes a document takes at the least, by the estimates the page's own check uses: the root
 * blocks of an adaptive mesh, with as many again to refine into (AmrSim.blockBytesFor, which
 * counts the field, the species, radiation and implicit pressure), or a uniform grid's cells.
 */
export function needBytes(doc: SetupSpec): number {
  const d = doc.domain ?? {};
  const [n, ndim] = [d.n ?? 128, (d.ndim ?? 3) as 1 | 2 | 3];
  const problem = compiledFrom(doc).problem;
  const amr = problem.shear ? 0 : d.amr ?? 0;
  const cfg = configFor(problem, n, { ndim, amrLevels: amr });
  if (onBlocks(cfg)) {
    const bb = AmrSim.blockBytesFor(cfg);
    const roots = ((n >> amr) / BS) ** ndim;
    return (amr > 0 ? 2 * roots : roots * (1 << (ndim * amr))) * bb + leafIndexBytes(n, ndim);
  }
  // A uniform grid: its textures, and what the field, the species and the radiation add on top.
  let per = Sim.cellBytes(ndim) + Sim.implicitBytes(cfg) + Sim.primBytes(cfg);
  if (problem.mhd) per += 96;
  if (problem.species?.length) per += 16 * Math.ceil(problem.species.length / 4) * 4;
  if (cfg.radiation === 'm1') per += 80;
  return n ** ndim * per;
}

/** Coarsen a document until it fits `limit` bytes: false if it cannot be made to. */
function shrink(doc: SetupSpec, limit: number): boolean {
  const d = (doc.domain ??= {});
  const ndim = (d.ndim ?? 3) as 1 | 2 | 3;
  const floor = ndim === 3 ? 32 : ndim === 2 ? 64 : 256;
  for (let guard = 0; guard < 12 && needBytes(doc) > limit; guard++) {
    const n = d.n ?? 128;
    const amr = d.amr ?? 0;
    // Fewer root blocks: a coarser root grid under the same finest cells (one more level), else fewer cells.
    if (amr > 0 && amr < Math.min(MAX_AMR_LEVELS, ndim === 3 ? 4 : 7) && amr + 1 <= maxAmrLevels(n)) d.amr = amr + 1;
    else if (n / 2 >= floor && (amr === 0 || (n >> amr) / 2 >= BS)) d.n = n / 2;
    else return false;
  }
  return needBytes(doc) <= limit;
}

export interface Surprise {
  seed: number;
  /** the document: its name and blurb carry the seed */
  doc: SetupSpec;
  /** the preset it started from, if built on one */
  preset?: string;
  /** GPU bytes it needs at the least, and the budget it was drawn for */
  need: number;
  budget: number;
  summary: Summary;
}

/** A random seed (the button's click). */
export const newSeed = () => 1 + Math.floor(Math.random() * 9_999_999);

/** Draws allowed to find one that is legal and fits, before the fallback. */
const TRIES = 40;

/**
 * The setup for a seed under a budget in bytes (the page's `gpumem`): drawn, coarsened until it
 * fits (needBytes against HEADROOM of the budget), and checked as the page checks a document
 * (including its memory test); a draw that fails any of it is replaced by the next, which the same
 * seed always gives. If none passes, a plain 2D shear layer.
 */
export function surprise(seed: number, budget: number): Surprise {
  const limit = budget * HEADROOM;
  for (let k = 0; k < TRIES; k++) {
    const mode = (seed + k) % 5 < 3 ? 'preset' : 'compose';
    let gen;
    try {
      gen = generate(seed + k * 1000003, { mode, pool: visible, presets: presetPool(), count: mode === 'preset' ? [0, 2] : [2, 4] });
    } catch {
      continue;
    }
    const doc = gen.doc;
    // A composed box of plain gas with a patch in it is not worth a surprise: it needs a body or a flow.
    if (mode === 'compose' && !(doc.parts ?? []).some((p) => p.kind !== 'region' && p.kind !== 'field')) continue;
    try {
      if (!shrink(doc, limit)) continue;
      const d = doc.domain ?? {};
      if (errorsOf(doc, { need: gridBytes(d.n ?? 128, d.ndim ?? 3, d.amr ?? 0), budget }).length) continue;
      return finish(seed, doc, gen.preset, budget);
    } catch {
      continue;
    }
  }
  const doc = cloneSetup(presetSpec('kelvin-helmholtz')!);
  doc.domain = { ...doc.domain, ndim: 2, n: 128, amr: 0 };
  return finish(seed, doc, 'kelvin-helmholtz', budget);
}

function finish(seed: number, doc: SetupSpec, preset: string | undefined, budget: number): Surprise {
  delete doc.featured;
  delete doc.id;
  const summary = summarize(doc, { seed, preset, need: needBytes(doc), budget });
  doc.name = `Surprise me ${seed}: ${summary.title}`;
  doc.blurb = `A random setup, seed ${seed}${preset ? ` (built on the ${presetSpec(preset)?.name ?? preset} preset)` : ''}, drawn to fit ${(budget / 2 ** 30).toFixed(1)} GB of GPU memory.`;
  return { seed, doc, preset, need: needBytes(doc), budget, summary };
}

// ---- the summary ----

export interface Summary {
  /** what the setup is, one line */
  title: string;
  /** the dimension and grid, the box's contents, the memory it takes */
  lines: { label: string; text: string }[];
  /** the physics that is on, and the notable parts */
  chips: string[];
  /** all of it as plain text */
  text: string;
}

const count = (n: number, one: string, many = `${one}s`) => (n === 1 ? `${/^[aeiou]/.test(one) ? 'an' : 'a'} ${one}` : `${n} ${many}`);
const gb = (b: number) => (b >= 2 ** 30 ? `${(b / 2 ** 30).toFixed(1)} GB` : `${Math.max(1, Math.round(b / 2 ** 20))} MB`);
const SUPER = ['⁰', '¹', '²', '³'];

const EOS_SHORT: Record<string, string> = {
  barotropic: 'barotropic gas',
  liquid: 'liquid',
  gas_radiation: 'gas with radiation pressure',
  degenerate: 'degenerate gas',
  ionizing: 'ionizing hydrogen',
  helmholtz: 'white dwarf matter',
  hhe: 'hydrogen and helium (H₂, ionization)',
  aneos: 'rock, iron and water (ANEOS)',
};

/** The box's contents, as a phrase: "a star, 2 obstacles and a disk", or null for gas alone. */
function contents(parts: Part[]): { phrase: string | null; notable: string[] } {
  const flows = parts.filter((p) => p.kind === 'flow').map((p) => FLOWS[(p as { name: string }).name]?.label ?? (p as { name: string }).name);
  const by = (k: string) => parts.filter((p) => p.kind === k).length;
  const bits: string[] = [];
  const add = (n: number, one: string, many?: string) => n && bits.push(count(n, one, many));
  add(by('star'), 'star');
  add(by('mass'), 'point mass', 'point masses');
  add(by('orbit'), 'orbiting body', 'orbiting bodies');
  add(by('disk'), 'disk');
  add(by('cluster'), 'star cluster');
  add(by('galaxy'), 'galaxy', 'galaxies');
  add(by('region'), 'gas region');
  add(by('obstacle'), 'obstacle');
  add(by('tunnel'), 'wind tunnel');
  add(by('inflow'), 'inflow');
  add(by('field'), 'magnetic field');
  const notable = [...bits, ...flows];
  const all = [...flows, ...bits];
  const phrase = all.length ? (all.length === 1 ? all[0] : `${all.slice(0, -1).join(', ')} and ${all[all.length - 1]}`) : null;
  return { phrase, notable };
}

/** What a document is, in a few lines and chips, for the page's modal. */
export function summarize(doc: SetupSpec, info: { seed?: number; preset?: string; need?: number; budget?: number } = {}): Summary {
  const d = doc.domain ?? {};
  const [n, ndim] = [d.n ?? 128, (d.ndim ?? 3) as 1 | 2 | 3];
  const problem = compiledFrom(doc).problem;
  const amr = problem.shear ? 0 : d.amr ?? 0;
  const cfg = configFor(problem, n, { ndim, amrLevels: amr });
  const parts = doc.parts ?? [];
  const { phrase, notable } = contents(parts);
  const base = info.preset ? presetSpec(info.preset) : undefined;

  const onlyFlows = parts.length > 0 && parts.every((p) => p.kind === 'flow');
  const title = base?.name ?? (phrase ? `${phrase[0].toUpperCase()}${phrase.slice(1)}${onlyFlows ? '' : ' in a box of gas'}` : 'A box of gas');
  const geometry = d.geometry && d.geometry !== 'cartesian' ? `${d.geometry}, ` : '';
  const finest = `${n}${SUPER[ndim]}`;
  const grid = amr > 0 ? `${ndim}D ${geometry}${n >> amr}${SUPER[ndim]} root cells, ${amr} level${amr > 1 ? 's' : ''} of refinement (finest ${finest})` : `${ndim}D ${geometry}${finest} cells`;

  const lines: Summary['lines'] = [];
  // A preset says what is in its box in its blurb (its first sentence); a composed box lists its parts.
  const blurb = base?.blurb?.split(/(?<=[.!?])\s/)[0]?.replace(/\.$/, '');
  let inBox = blurb && blurb.length <= 140 ? blurb : phrase ?? 'gas';
  // Not the title again: a flow says what it is in its tip.
  if (inBox.toLowerCase() === title.toLowerCase()) {
    const flow = parts.find((p) => p.kind === 'flow') as { name: string } | undefined;
    const tip = flow && FLOWS[flow.name]?.tip?.split(/(?<=[.!?])\s/)[0]?.replace(/\.$/, '');
    inBox = tip && tip.length <= 140 ? tip : 'a box of gas';
  }
  lines.push({ label: 'In the box', text: inBox });
  lines.push({ label: 'Grid', text: grid });
  if (info.need !== undefined && info.budget) lines.push({ label: 'GPU memory', text: `${gb(info.need)} of ${gb(info.budget)}` });

  const chips: string[] = [];
  if (problem.gravity === 'isolated' || problem.gravity === 'periodic') chips.push('self-gravity');
  else if (problem.gravity === 'constant') chips.push('uniform gravity');
  if (problem.mhd) chips.push('magnetic field (MHD)');
  if (cfg.radiation === 'm1') chips.push('radiation transport');
  if (cfg.cooling !== 'off') chips.push(`cooling (${cfg.cooling})`);
  if (problem.burn || doc.physics?.burn) chips.push('nuclear burning');
  chips.push(cfg.eos === 'ideal' ? `ideal gas (γ = ${+cfg.eosParams.gamma.toPrecision(3)})` : (EOS_SHORT[cfg.eos] ?? EOS_LABELS[cfg.eos]));
  if (cfg.relativity === 'special') chips.push('special relativity');
  if (cfg.relativity === 'general') chips.push('general relativity');
  if (cfg.viscosity > 0) chips.push('viscosity');
  if (cfg.conductivity > 0) chips.push('heat conduction');
  if (cfg.resistivity > 0) chips.push('resistivity');
  if (cfg.driving?.accel > 0) chips.push('driven turbulence');
  if (problem.rotation) chips.push('rotating frame');
  if (problem.shear) chips.push('shearing box');
  if (problem.cosmology) chips.push('cosmic expansion');
  if (problem.sinks) chips.push('sink particles');
  if (problem.stars) chips.push('star formation');
  for (const x of notable) chips.push(x);
  const seen = new Set([title.toLowerCase()]);
  const unique = chips.filter((c) => !seen.has(c.toLowerCase()) && seen.add(c.toLowerCase()));

  const text = [title, ...lines.map((l) => `${l.label}: ${l.text}`), unique.join(', '), info.seed !== undefined ? `Seed ${info.seed}` : ''].filter(Boolean).join('\n');
  return { title, lines, chips: unique, text };
}
