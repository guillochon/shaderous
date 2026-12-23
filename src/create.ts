// Picks the grid for a configuration: uniform, or block-adaptive when refinement levels are set.
import type { Gpu } from './gpu/device';
import { burnSpec, hydroSlots, onBlocks, Sim, type SimConfig, type Simulation } from './sim';
import { isNetworkBurn } from './burn/burn';
import { hybridTables } from './burn/hybrid';
import { loadNetWeights, NetBurnPass, watchesOnly, type NetworkBurnSpec } from './burn/network';
import { loadEosTable } from './eos/tables';
import { MetricGpu } from './gr/z4c';
import { problemCoefficients } from './species/mixture';
import { speciesGroups } from './species/species';
import { AmrSim } from './amr/amr_sim';
import { BS, MAX_AMR_LEVELS } from './amr/tree';
import { FdmRun } from './fdm/fdm_run';
import { memoryBudget } from './gpu/memory';
import type { Problem } from './problems/types';
import { SimN } from './hyper/sim_n';
import { hyperOn } from './hyper/shape';
import { AirRun } from './sphere/air_run';
import { SphereRun } from './sphere/sphere_run';
import { globeOn } from './sphere/shape';

/**
 * Whether a preset can run on the adaptive grid: all but a shearing box and fuzzy dark matter,
 * whose spectral solver needs a periodic uniform grid. (With a magnetic field the mesh stays as
 * the initial conditions refined it, until regridding carries the field: docs/numerics.md
 * section 21.)
 */
export const supportsAmr = (p: Problem) => !p.shear && !p.quantum;

/** The deepest refinement that leaves at least one whole block per side at the coarsest level. */
export function maxAmrLevels(n: number): number {
  let l = 0;
  while (l < MAX_AMR_LEVELS && (n >> (l + 1)) % BS === 0 && n >> (l + 1) >= BS) l++;
  return l;
}

/** The leaf index of an adaptive grid (AmrSim's 'leaf index' texture): one r32uint per block of the finest level. */
export const leafIndexBytes = (n: number, ndim: 1 | 2 | 3) => 4 * (n / BS) ** ndim;

/**
 * Whether a grid of n cells per side at the finest of `levels` fits the GPU memory budget: its
 * root blocks, with as many again to refine into, and its leaf index.
 */
export function amrFits(n: number, ndim: 1 | 2 | 3, levels: number): boolean {
  return gridBytes(n, ndim, levels) <= memoryBudget();
}

/**
 * GPU memory a grid takes at the least: a uniform grid's cells, or an adaptive one's root
 * blocks with as many again to refine into, and its leaf index.
 */
export function gridBytes(n: number, ndim: 1 | 2 | 3, levels: number, quantum = false): number {
  if (levels > 0) return 2 * ((n >> levels) / BS) ** ndim * AmrSim.blockBytes(ndim) + leafIndexBytes(n, ndim);
  // A uniform grid past a texture's side is blocks with nothing to refine into (onBlocks).
  if (onBlocks({ n, ndim, amrLevels: 0 })) return (n / BS) ** ndim * AmrSim.blockBytes(ndim) + leafIndexBytes(n, ndim);
  return n ** ndim * (Sim.cellBytes(ndim) + (quantum ? FdmRun.cellBytes : 0));
}

/** The fewest levels of refinement (at least 1) whose root blocks fit, or 0 if none do. */
export function minAmrLevels(n: number, ndim: 1 | 2 | 3): number {
  for (let l = 1; l <= maxAmrLevels(n); l++) if (amrFits(n, ndim, l)) return l;
  return 0;
}

/** The shader that displays a configuration's run (Simulation.fieldShader), before it exists. */
export const fieldShaderFor = (cfg: SimConfig) => (hyperOn(cfg) || globeOn(cfg) ? 'render/field.wgsl' : onBlocks(cfg) ? AmrSim.fieldShader : Sim.fieldShader);

/** The burning network a configuration's run burns with, if it does. */
function networkOf(cfg: SimConfig): NetworkBurnSpec | null {
  const burn = burnSpec(cfg);
  return burn && isNetworkBurn(burn) && !watchesOnly(cfg.problem.species) ? burn : null;
}

/**
 * Start fetching the tables a configuration's run reads (its equation of state's, its burning
 * network's), all at once: the run, which asks for them one after another as it is built, finds
 * them there or on their way. It also reports one that fails.
 */
export function prefetchTables(cfg: SimConfig) {
  const network = networkOf(cfg);
  for (const p of [loadEosTable(cfg.eos, cfg.eosParams), network && loadNetWeights(), network && network.tables !== false && hybridTables()]) if (p) p.catch(() => {});
}

/**
 * @param opts.deferUpdate on the adaptive mesh, return before the slowest pass has compiled: the
 *   run can be drawn meanwhile, and is `preparing` (takes no steps) until it has (AmrSim.create).
 */
export async function createSim(gpu: Gpu, cfg: SimConfig, opts: { deferUpdate?: boolean } = {}): Promise<Simulation> {
  prefetchTables(cfg);
  // What a run makes last and is slow to compile, asked for first: the metric beside a star's
  // gas, and the burning network.
  if (cfg.metric?.together && !onBlocks(cfg)) MetricGpu.prefetch(gpu.device, true);
  const network = networkOf(cfg);
  if (network && !cfg.viewOnly) NetBurnPass.pipeline(gpu.device, network, { comp: !!problemCoefficients(cfg.problem, cfg.eosParams.gamma), leaves: onBlocks(cfg), groups: speciesGroups(cfg.problem), slots: hydroSlots(cfg) }).pipe.catch(() => {});
  // (A uniform 1D or 2D grid past a 3D texture's side runs on blocks with no levels: onBlocks.)
  // A box of any number of dimensions on its own solver (src/hyper/sim_n.ts).
  if (hyperOn(cfg)) return SimN.create(gpu, cfg);
  // A layer of fluid on a planet, on its own grid (src/sphere/sphere_run.ts).
  if (globeOn(cfg)) return cfg.problem.globe!.air ? AirRun.create(gpu, cfg) : SphereRun.create(gpu, cfg);
  return onBlocks(cfg) ? AmrSim.create(gpu, cfg, opts) : Sim.create(gpu, cfg);
}
