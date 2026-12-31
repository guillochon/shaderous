// The shape of a globe's run (Problem.globe; src/sphere/sphere_run.ts), and what such a run turns
// away. Types only from the rest of the code, so that src/sim.ts can import this.
import type { SimConfig } from '../sim';


/** Cells along a diamond's side that a globe may have: the grid is halved from an icosahedron. */
export const GLOBE_RES = [16, 32, 64, 128, 256];

export const globeOn = (c: Pick<SimConfig, 'problem'>): boolean => !!c.problem.globe;

/** The map of longitude and latitude the page is shown: some 1.6 texels to a cell at the equator, within a texture's side. */
export function globeMap(n: number): [number, number, number] {
  const w = Math.min(8 * n, 2048);
  return [w, w / 2, 1];
}

/** Longitude, latitude and height: some 1.2 texels to a cell at the equator on the finer grids. */
export function airVolumeDims(n: number): [number, number, number] {
  const w = Math.min(8 * n, 768);
  return [w, w / 2, n > 128 ? 32 : 40];
}
/** Bytes the view in depth takes on the GPU, once it is shown. */
export function airVolumeBytes(n: number): number {
  const [w, h, z] = airVolumeDims(n);
  return 8 * w * h * z + 16 * w * h + 4 * (10 * n * n + 2) * z;
}

/**
 * Bytes a globe takes on the GPU: 624 a cell for its state, fluxes and tables, and the map's. Air in many layers
 * (src/sphere/air_run.ts): 56 a cell and layer, up to 256 MB for the sides of the layers in hand, and 450 a cell for its tables, and the view in depth's.
 */
export function globeBytes(n: number, layers = 0, vertical = false, clouds = false): number {
  const [w, h] = globeMap(n);
  const cells = 10 * n * n + 2;
  // (Air that may speed up and down keeps 44 bytes more, and 48 at the sides of each layer in hand and the one below.)
  const rising = vertical ? 44 * cells * layers + 48 * cells * (Math.min(layers, 2 ** 28 / (264 * cells)) + 1) : 0;
  // (Clouds and falling rain: 16 bytes, and 48 at the sides of each layer in hand.)
  const drops = clouds ? 16 * cells * layers + 48 * cells * Math.min(layers, 2 ** 28 / (264 * cells)) : 0;
  if (layers) return rising + drops + 56 * cells * layers + Math.max(264 * cells, Math.min(264 * cells * layers, 2 ** 28)) + 522 * cells + 52 * w * h + airVolumeBytes(n);
  return 624 * (10 * n * n + 2) + 52 * w * h;
}

/** Why a configuration cannot run on a globe, or null. */
export function globeUnsupported(c: SimConfig): string | null {
  const p = c.problem;
  if (!p.globe) return null;
  if (!GLOBE_RES.includes(c.n)) return `a grid of ${GLOBE_RES.join(', ')} cells a side of each of its ten diamonds, not ${c.n}`;
  if (c.ndim !== 2) return 'a two-dimensional run';
  if (c.eos !== 'barotropic' || c.eosParams.gamma !== 2) return 'a layer of fluid, whose pressure goes as the square of its depth';
  if (c.amrLevels > 0) return 'no adaptive mesh';
  if (c.gravity !== 'off') return 'no other gravity';
  if (c.pressure !== 'explicit') return 'explicit pressure only';
  if (c.relativity !== 'off') return 'Newtonian gas only';
  if (c.viscosity > 0 || c.conductivity > 0 || c.resistivity > 0) return 'no viscosity, conduction or resistivity';
  if (c.cooling !== 'off') return 'no cooling';
  if (c.driving.accel > 0) return 'no stirring yet';
  if (c.symmetry?.some(Boolean)) return 'no mirror symmetry';
  if (c.restart) {
    const saved = c.restart.globe;
    if (!saved) return 'a saved state of a planet, which this is not (it has no ShaderousGlobe)';
    if (saved.info.n !== c.n || saved.info.layers !== (p.globe.layers ?? 0)) return `the grid that the state was saved on: ${saved.info.n} cells a side and ${saved.info.layers || 1} layers, not ${c.n} and ${p.globe.layers || 1}`;
    const [was, now] = [saved.info.zoom, p.globe.zoom?.(c.params)];
    const same = !was === !now && (!was || !now || [...now.at, now.by].every((v, i) => Math.abs(v - was[i]) < 1e-5 * Math.max(1, Math.abs(v))));
    if (!same) return 'the place that the cells of the saved state crowd around, and as strongly';
  }
  if (p.hyper || p.mhd || p.species?.length || p.shear || p.cosmology || p.quantum || p.burn || p.damping || p.rotation) return 'the layer alone: no magnetic field, species, burning or other frames';
  if (p.geometry && p.geometry !== 'cartesian') return 'no other coordinates';
  if (p.radiation && p.radiation !== 'off') return 'no radiation';
  if (p.masses || p.particles || p.sinks) return 'no point masses, particles or sinks';
  if (p.bodies?.length || p.moving?.length) return 'no obstacles';
  return null;
}
