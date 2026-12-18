// The shape of a box on the D-dimensional solver (Problem.hyper, src/hyper/sim_n.ts), and what
// such a run turns away. Types only from the rest of the code, so that src/sim.ts can import this.
import type { SimConfig } from '../sim';
import type { HyperSpec } from '../problems/types';
import { MAX_DIMS } from './gen';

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
  return null;
}
