// The shape of a box on the D-dimensional solver (Problem.hyper, src/hyper/sim_n.ts), and what
// such a run turns away. Types only from the rest of the code, so that src/sim.ts can import this.
import type { SimConfig } from '../sim';
import { HYPER_MAX_OBSTACLES, type HyperSpec } from '../problems/types';
import type { SetupSpec } from '../setup/spec';
import { HYPER_FACES, MAX_DIMS, predFields, stateFields, valueBytes, type StoreOpts } from './gen';

/**
 * Bytes a box of D dimensions and this many cells takes on the GPU: the state twice and the half
 * step's primitives, a barotropic gas at single precision unless `store` says otherwise.
 */
export const hyperBytes = (D: number, cells: number, store: StoreOpts = { energy: false, half: false }): number =>
  valueBytes(store.half) * cells * (2 * stateFields(D, store.energy) + predFields(D, store.energy));

/** How a run's state is kept: an energy equation for a gas with one (an ideal gas), and the precision of its storage. */
export const hyperStore = (c: Pick<SimConfig, 'problem' | 'eos' | 'riemann'>): StoreOpts => ({ energy: c.eos !== 'barotropic', half: c.problem.hyper?.precision === 'f16', hll: c.riemann === 'hll' });

/** Sides offered for a box of more than three dimensions (the menu's resolutions). */
export const HYPER_RES = [8, 12, 16, 24, 32, 48, 64, 96, 128];

/** Exponents as the page writes them. */
const SUP = '⁰¹²³⁴⁵⁶⁷⁸⁹';

/**
 * A grid's size as the page writes it: 64⁴, or 64³ × 32² where the axes past z have another
 * side. `dims` and `nw` are a D-dimensional box's (Problem.hyper); `ndim` the grid's otherwise.
 */
export function gridSize(n: number, ndim: number, nw?: number): string {
  if (ndim <= 3 || nw === undefined || nw === n) return `${n}${SUP[ndim]}`;
  return `${n}³ × ${nw}${ndim > 4 ? SUP[ndim - 3] : ''}`;
}

/** The dimensions of a setup document's box: its domain.hyper's, else the grid's (domain.ndim, 3 by default). */
export const specDims = (s: SetupSpec): number => s.domain?.hyper?.dims ?? s.domain?.ndim ?? 3;

/**
 * Give a setup document a box of D dimensions: past three, a periodic box on the
 * D-dimensional solver (domain.hyper, keeping its other keys; a uniform grid of n along
 * x, y, z); up to three, the usual grid, the box past z dropped.
 */
export function setSpecDims(s: SetupSpec, D: number): void {
  const d = (s.domain ??= {});
  if (D <= 3) {
    delete d.hyper;
    d.ndim = D as 1 | 2 | 3;
    return;
  }
  const was = d.hyper;
  d.hyper = { ...was, dims: D };
  d.ndim = 3;
  delete d.amr;
  // (Periodic on every face: the only box it has, and the compiler's default for it.)
  if (!was) delete d.bc;
}

/** The run is on the D-dimensional solver. */
export const hyperOn = (c: Pick<SimConfig, 'problem'>): boolean => !!c.problem.hyper;

/** Cells along each axis: n along x, y and z, nw along the others. */
export function hyperSides(c: Pick<SimConfig, 'problem' | 'n'>): number[] {
  const h = c.problem.hyper as HyperSpec;
  return [...Array(h.dims).keys()].map((a) => (a < 3 ? c.n : (h.nw ?? c.n)));
}

/** The 3D box the page shows: the cut's cells (1 along the axes a run of fewer than three dimensions lacks). */
export function hyperDims(c: Pick<SimConfig, 'problem' | 'n'>): [number, number, number] {
  const s = hyperSides(c);
  return [s[0], s[1] ?? 1, s[2] ?? 1];
}

/** Why a configuration cannot run on the D-dimensional solver, or null. */
export function hyperUnsupported(c: SimConfig): string | null {
  const h = c.problem.hyper;
  if (!h) return null;
  const p = c.problem;
  if (!Number.isInteger(h.dims) || h.dims < 1 || h.dims > MAX_DIMS) return `a box of 1 to ${MAX_DIMS} dimensions, not ${h.dims}`;
  if (c.ndim !== Math.min(h.dims, 3)) return `a ${h.dims}-dimensional box runs with ${Math.min(h.dims, 3)} as the grid's dimensions`;
  if (hyperSides(c).some((n) => !Number.isInteger(n) || n < 4)) return 'every axis needs at least 4 cells';
  if (c.eos !== 'barotropic' && c.eos !== 'ideal') return 'a barotropic (isothermal or polytropic) gas or an ideal gas only';
  if (c.eos === 'ideal' && c.riemann !== 'hllc' && c.riemann !== 'hll') return 'the HLLC or HLL Riemann solver only';
  if (h.precision !== undefined && h.precision !== 'f32' && h.precision !== 'f16') return `storage at f32 or f16, not ${h.precision}`;
  // (Two values to a 4-byte word, written slab by slab: an even number along x.)
  if (h.precision === 'f16' && hyperSides(c)[0] % 2) return 'half-precision storage needs an even number of cells along x';
  if (c.amrLevels > 0) return 'no adaptive mesh';
  // Faces: those of x, y and z the run's, those past z the box's own; a uniform field.
  const D = h.dims;
  const names = 'xyzwvu';
  const lo = [...Array(D).keys()].map((a) => (a < 3 ? c.bcLo[a] : (h.bc?.lo[a - 3] ?? 0)));
  const hi = [...Array(D).keys()].map((a) => (a < 3 ? c.bcHi[a] : (h.bc?.hi[a - 3] ?? 0)));
  for (let a = 0; a < D; a++) {
    if (![lo[a], hi[a]].every((k) => HYPER_FACES.includes(k))) return `periodic, outflow, outflow-only, reflecting or no-slip faces only (not a moving wall), along ${names[a]}`;
    if ((lo[a] === 0) !== (hi[a] === 0)) return `the faces along ${names[a]}: periodic faces come in pairs`;
  }
  if (c.gravity !== 'off' && c.gravity !== 'constant') return 'a uniform field only: no self-gravity';
  const obs = h.obstacles ?? [];
  if (obs.length > HYPER_MAX_OBSTACLES) return `at most ${HYPER_MAX_OBSTACLES} obstacles`;
  for (const o of obs) {
    const axisOk = (a: number) => Number.isInteger(a) && a >= 0 && a < D;
    const plane = (p?: number[]) => p === undefined || (p.length === 2 && p.every(axisOk) && p[0] !== p[1]);
    const ok = o.shape === 'ball' ? o.radius > 0 && (o.center ?? []).every(Number.isFinite) && (o.axes ?? []).every(axisOk)
      : o.shape === 'torus' ? o.radius > 0 && o.tube > 0 && (o.radius2 === undefined || o.radius2 > 0) && (o.center ?? []).every(Number.isFinite) && plane(o.axes) && plane(o.axes2)
        && (o.axes2 === undefined || !(o.axes ?? [0, 1]).some((a) => o.axes2!.includes(a)))
      : o.shape === 'box';
    if (!ok) return 'obstacles are balls of a positive radius, boxes along the box\'s axes, or tori of positive radii in planes of two different axes (two planes with no axis in common)';
  }
  if (c.viscosity > 0 || c.conductivity > 0 || c.resistivity > 0) return 'no viscosity, conduction or resistivity';
  if (c.cooling !== 'off') return 'no cooling';
  if (c.relativity !== 'off') return 'Newtonian gas only';
  if (c.symmetry?.some(Boolean)) return 'no mirror symmetry';
  if (c.restart) return 'no restarts from a snapshot';
  if (p.mhd) return 'no magnetic field';
  if (p.species?.length) return 'no species';
  if (p.geometry && p.geometry !== 'cartesian') return 'a Cartesian box only';
  if (p.shear) return 'no shearing box';
  if (p.cosmology) return 'no comoving coordinates';
  if (p.radiation && p.radiation !== 'off') return 'no radiation';
  if (p.masses || p.particles || p.sinks) return 'no point masses, particles or sinks';
  if (p.bodies?.length || p.moving?.length) return 'obstacles of its own (domain.hyper.obstacles), not the uniform grid\'s';
  if (p.burn) return 'no burning';
  if (p.damping) return 'no damping zone';
  if (p.quantum) return 'no fuzzy dark matter';
  return null;
}
