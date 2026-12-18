// The shape of a box on the D-dimensional solver (Problem.hyper, src/hyper/sim_n.ts), and what
// such a run turns away. Types only from the rest of the code, so that src/sim.ts can import this.
import type { SimConfig } from '../sim';
import type { HyperSpec } from '../problems/types';
import type { SetupSpec } from '../setup/spec';
import { MAX_DIMS, predFields, stateFields } from './gen';

/** Bytes a box of D dimensions and this many cells takes on the GPU: the state twice and the half step's primitives. */
export const hyperBytes = (D: number, cells: number): number => 4 * cells * (2 * stateFields(D) + predFields(D));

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
  if (c.eos !== 'barotropic') return 'only a barotropic (isothermal or polytropic) gas, so far';
  if (c.amrLevels > 0) return 'no adaptive mesh';
  if ([...c.bcLo, ...c.bcHi].some((b) => b !== 0)) return 'periodic faces only';
  if (c.gravity !== 'off' || c.gext.some((g) => g !== 0)) return 'no gravity';
  if (c.driving.accel > 0) return 'no turbulence driving yet';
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
  if (p.bodies?.length || p.moving?.length) return 'no obstacles';
  if (p.burn) return 'no burning';
  if (p.damping) return 'no damping zone';
  if (p.quantum) return 'no fuzzy dark matter';
  return null;
}
