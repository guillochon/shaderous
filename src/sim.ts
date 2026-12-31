// The simulation: owns the state textures and encodes hydro + gravity steps.
import { SimBase } from './sim_base';
import { lensCells, type LensSource } from './render/lens_box';
import { packGalaxy } from './gravity/galaxy';
import { primToCons } from './reference/sr';
import { FLAT, horizon, ksRadius, metricAt } from './reference/gr_metric';
import { kerrSchildStored, storedCons, StoredMetricTextures, type MetricField, type StoredMetric } from './gr/stored';
import { primToCons as grPrimToCons } from './reference/grmhd';
import { FACE_KEYS, noWallVelocity, OUTFLOW, OUTFLOW_ONLY, PERIODIC, REFLECT, type WallVelocity } from './problems/boundaries';
import { defaultDrive, type DriveParams, writeDrive } from './hydro/drive';
import { prepareEosTable } from './eos/tables';
import { assemble, relativitySlot, shaderFiles } from './gpu/shaders';
import { RegionPass, type RegionGroups } from './hydro/region_pass';
import { bindGroup, bindGroupUsed, computePipeline, readTexture, tex3d, writeTexture, readBack, type Bindable, type Gpu } from './gpu/device';
import { COMPILE_STAGE, INIT_STAGE, compileSetup, endLoadStage, setLoadStage, settleStage, showLoadStage } from './gpu/progress';
import { memoryBudget, noteAllocation } from './gpu/memory';
import { MetricRun, halfTurnSymmetric, type MetricTallies } from './gr/metric_run';
import { FdmRun, fdmGridIssue, type FdmSettings } from './fdm/fdm_run';
import { GasAndMetric } from './gr/coupled';
import type { MetricAbout } from './gr/about';
import { MetricGpu } from './gr/z4c';
import { horizon as apparentHorizon } from './gr/z4c_holes';
import type { Data, Edge } from './reference/z4c';
import { MAX, MIN, Reducer, SUM } from './gpu/reduce';
import { bodyForcesFrom, FORCE_CHANNELS, forcesOn, WallForces, wallSlots, type BodyForce } from './hydro/forces';
import { cutGeometry, cutSlot, CutTextures, type CutGeometry } from './hydro/cut';
import { MAX_MOVING, movingBodies, movingFlags } from './hydro/moving';
import { beginPass } from './gpu/timing';
import { encodeStreamPack, packPipeline, streamVars, type StreamPackPlanner, type StreamPacked } from './stream/gpu_encode';
import { PackQueue, type StreamTap } from './stream/tap';
import { uniformMesh } from './stream/gpu_pack';
import { Multigrid } from './gravity/multigrid';
import { LayzerIrvine, LI_FLOATS, withLayzerIrvine } from './gravity/layzer_irvine';
import { LumpReader, lumpGrid } from './gravity/lumps';
import { MassSums } from './gravity/mass_sums';
import type { Lump } from './gravity/preview';
import { comovingEosSlot, defaultEosParams, eosForMoments, eosHasEnergy, hheUnsupported, EOS_MODULES, eosConstants1, eosConstants2, makeEos, physicalEosParams, type Eos, type EosKind, type EosParams } from './eos/eos';
import { PF_CLOSED, PF_OPEN, PF_PERIODIC, PressureSolver } from './pressure/multigrid';
import { cellMark, isSelfGravity, problemUnits, sizedProblem, type Bc3, type ForceRef, type GravityMode, type PointMass, type Problem } from './problems/types';
import { createBurnPass, type AnyBurnSpec, type Burner } from './burn/burn';
import { COOLING_MODULES, defaultCoolingParams, galaxyCoolingParams, packCooling, type CoolingKind, type CoolingParams } from './cooling/cooling';
import type { Restart, SnapshotSpacetime } from './io/snapshot';
import { heatCells, inFrame, placedSettling, Settler, settlingOf, SETTLE_ROUNDS, SETTLE_TOL, type PlacedStar, type SettleCells, type Settling } from './problems/settle';
import { laneEmdenCached, polytropeK } from './problems/lane_emden';
import { packSpecies, speciesConst, speciesGroups, speciesSlot, SPECIES_PER_GROUP } from './species/species';
import { DampProbe, type DampTarget } from './hydro/damp_probe';
import { DebrisBuffers, debrisSlot, debrisSpec, type DebrisLedger, type DebrisReport } from './debris/debris';
import { hydrogenParticles, materialEosParams, mixMoments, problemCoefficients, problemCompSlot, type Moments } from './species/mixture';
import { cellField, initialFaces, MhdPasses, mhdOn, mhdUnsupported, type MagDiagnostics } from './mhd/mhd';
import { compiledFrom } from './setup/compile';
import { hyperUnsupported } from './hyper/shape';
import { globeUnsupported } from './sphere/shape';
import type { AirLevel } from './sphere/air';
import type { AirVolume } from './sphere/air_volume';
import type { Sky } from './sphere/sky';
import type { AirColumn, AirSection } from './sphere/air_run';
import { domainHi, domainLo, gridDims, onBlocks, rectangular, UNIFORM_TEXTURE } from './domain';
export { gridDims, onBlocks, rectangular, UNIFORM_TEXTURE } from './domain';
import { spherical, sphGrid, sphParams } from './spherical';
import { hubble, omegaK, scaleFactor, type Cosmology } from './cosmo';
import { codeLightSpeed, defaultOpacityParams, OPACITY_MODULES, packOpacity, physicalOpacity, type OpacityKind, type OpacityParams } from './opacity/opacity';
import { packRadiation, radiationOn, radiationUnsupported, syncRadiationEos, type RadiationKind, type RadSolver } from './radiation/radiation';
import { COMPOSITIONS, meanMolecularWeight } from './units/composition';
import { RadPasses, type RadDiagnostics } from './radiation/passes';
import { ParticleSet, DEFAULT_PARTICLE_CAPACITY, particleMassMax, particleMassSum, type ParticleData, type ParticleHost, type ParticleTotals, type SinkHost } from './particles/particles';
import { diffusionFlux, splitPressure } from './radiation/init';

import type { LimiterKind, RiemannKind } from './problems/types';
import { buildReference, packReference, refAt, REF_CELLS, type RefKind, type RefState } from './hydro/refstate';
export { REF_KINDS, type RefKind } from './hydro/refstate';
export { LIMITER_KINDS, RIEMANN_KINDS, type LimiterKind, type RiemannKind } from './problems/types';

export interface SimConfig {
  /**
   * Cells per side. The grid is n x n x n, or n x n x 1 (periodic in z) when ndim is 2, or
   * n x 1 x 1 when ndim is 1 (docs/numerics.md section 30: y and z periodic, each cell its own
   * neighbor across them, so their fluxes cancel; a spherical run's one theta cell spans the sphere).
   */
  n: number;
  ndim: 1 | 2 | 3;
  /** Uniform external gravitational acceleration. */
  gext: [number, number, number];
  /** Values of the preset's own parameters (Problem.params). */
  params: Record<string, number>;
  problem: Problem;
  eos: EosKind;
  eosParams: EosParams;
  riemann: RiemannKind;
  limiter: LimiterKind;
  gravity: GravityMode;
  G: number;
  bcLo: Bc3;
  bcHi: Bc3;
  cfl: number;
  tEnd: number; // Infinity runs forever
  rhoFloor: number;
  pFloor: number;
  etaDual: number;
  shockThresh: number;
  jeansFloor: boolean;
  /** Cells per Jeans length that the pressure floor enforces (Truelove's minimum is 4). */
  jeansCells: number;
  vcycles: number; // V-cycles per step (warm-started)
  levelsInOrder: boolean; // block mesh: self-gravity level by level each step (off: all levels together)
  /** Flux-form gravitational work (conserves total energy) instead of kick-consistent energy. */
  gravEnergyFlux: boolean;
  /**
   * Well-balanced pressure reconstruction: deviations from hydrostatic balance are what is
   * reconstructed, so a static stratified state holds to round-off (hydro/q.wgsl). Applies
   * with gravity and an equation of state that carries an energy. Always on, but for the
   * tests that compare against the plain reconstruction.
   */
  wellBalanced: boolean;
  /**
   * Adaptive mesh: number of refinement levels below the coarsest (0 = uniform grid). `n` is
   * then the finest resolution and the coarsest level has n >> amrLevels cells per side.
   */
  amrLevels: number;
  /** Atlas slots per side for the adaptive mesh (0 = choose from the root grid). */
  amrBudget: number;
  /**
   * View only (docs/architecture.md, "Viewing a checkpoint too large to run"): a checkpoint loaded to be looked at, never stepped. The
   * adaptive mesh then holds only what the display reads (AmrSim.viewBlockBytes).
   */
  viewOnly?: boolean;
  /**
   * View only, holding one field (docs/architecture.md, "Viewing a checkpoint too large to run"): the adaptive mesh keeps no state, only the
   * field shown and the density at each cell, baked from the checkpoint (AmrSim.bake) and baked
   * again when the field changes (io/view.ts viewBakedBlockBytes: some 0.1 MB a block in 3D).
   */
  viewBaked?: boolean;
  /** With viewBaked: the face field is held too (AmrSim.loadFaces), for field lines. */
  viewFaces?: boolean;
  /**
   * Adaptive mesh: per-block timesteps. A block may step up to 2^timeBins times less often
   * than the fastest one, where its own signal speeds allow (0 = one timestep for all;
   * TIME_BINS_AUTO = as many as there may be, wherever they are available).
   */
  timeBins: number;
  /**
   * Keep per-block timesteps on even while they save too little work to pay for their extra
   * passes. Otherwise such stretches of a run are stepped with one timestep (tests set this).
   */
  timeBinsAlways: boolean;
  /**
   * Uniform grid: convert each cell to primitives once a step and store them
   * (hydro/prim_load_on.wgsl), instead of converting at every load. Unset: on where the equation
   * of state is costly to convert (primStored).
   */
  storedPrims?: boolean;
  /** Optically thin cooling and heating (cooling/*.wgsl); needs an equation of state with an energy. */
  cooling: CoolingKind;
  coolParams: CoolingParams;
  /**
   * Kinematic viscosity nu: the stress is rho nu (grad v + its transpose - 2/3 div v), and the
   * walls of obstacles hold the gas (hydro/diffusion.wgsl). 0 is off.
   */
  viscosity: number;
  /**
   * Thermal conduction: the heat flux is -conductivity * rho * grad T, so an ideal gas's
   * temperature diffuses at (gamma - 1) * conductivity. Needs an equation of state with an
   * energy. 0 is off.
   */
  conductivity: number;
  /**
   * Magnetic diffusivity eta, with a field: the edge electric fields gain eta J, J = curl B, the
   * energy flux eta J x B, and the internal energy the Ohmic heat eta J^2 (mhd/ohm.wgsl). 0 is off.
   */
  resistivity: number;
  /** Velocity of each face that is a moving wall (hydro/boundary.wgsl), along the wall. */
  wallVelocity: WallVelocity;
  /**
   * Turbulence driving (hydro/drive.ts): a random acceleration in a band of large scales,
   * correlated over tau. An rms acceleration of 0 is off.
   */
  driving: DriveParams;
  /**
   * The preset's damping zone (Problem.damping): where it starts, as a distance from the box
   * center, and how fast it relaxes the gas at the box's edge (the preset defines the unit).
   * A rate of 0 switches it off.
   */
  dampRadius: number;
  dampRate: number;
  /** Start from a snapshot: its time, step count and point masses rather than the preset's. */
  restart?: Restart;
  /**
   * The angular velocity of the frame turning with a circular binary, as its stars' settling
   * found it (problems/settle.ts OrbitFinder), in place of the point-mass one Problem.rotation
   * gives. The simulations set it on the configuration they write from (orbitConfig).
   */
  orbitOmega?: number;
  /**
   * A time the clock stops at short of tEnd, as it does at tEnd: the page sets it to the next
   * checkpoint, and moves it on once the checkpoint is written. Not a setting of the run.
   */
  tStop?: number;
  /**
   * A soft stop: a movie's next frame time with a time cadence (ui/api.ts record()). The clock
   * holds at the step boundary nearest to it, and never shortens a step to land on it
   * (hydro/clock.wgsl). Not a setting of the run.
   */
  tFrame?: number;
  /**
   * A block is split where its refinement indicator (a normalized second derivative, between 0
   * and 1: amr/flag.wgsl) exceeds refineHi, merged below refineLo.
   */
  refineHi: number;
  refineLo: number;
  /** Gas below this density does not ask for refinement (amr/flag.wgsl); 0 is off. */
  refineRho: number;
  /** adaptive mesh: density above which gas is always refined to the finest level (0: none) */
  refineDense: number;
  /**
   * adaptive mesh, with radiation: refine on the radiation energy too, where it is above this
   * (amr/rad_flag.wgsl), so a front refines in gas that asks for nothing; 0 is off
   */
  refineRad: number;
  /**
   * Limits on tenuous gas (hydro/fluff.wgsl): below density `rho`, the specific internal
   * energy is capped at `u` and the speed at `v`. A zero density switches them off. With a
   * magnetic field, `va` caps the Alfven speed everywhere by adding mass (0 or absent: none).
   */
  fluff: { rho: number; u: number; v: number; va?: number };
  /**
   * Start-up damping (hydro/damping.wgsl): every cell's velocity in the frame is damped at
   * `rate` (per unit time) at the start, falling smoothly to zero at time `time`. A zero rate
   * or time switches it off.
   */
  startDamping: { rate: number; time: number };
  /** With self-gravity, refine where the Jeans length is under this many cells (0 = off). */
  jeansRefine: number;
  /**
   * Mirror symmetry (Problem.symmetry): per axis, whether only the half above the plane through
   * the origin is computed. That axis's domain is then [0, box] (src/domain.ts), its lower face
   * is a plane of symmetry (reflecting for the gas, and marked in Params.sym so that gravity and
   * the well-balanced reconstruction treat it as one), and the totals are reported for the whole
   * configuration. configFor keeps only the axes the problem allows (none along z in 2D).
   */
  symmetry: [boolean, boolean, boolean];
  /**
   * How the pressure acts (plans/incompressible.md, stage 2). 'explicit': in the fluxes, the
   * timestep following the sound speed. 'implicit': advection is explicit and the pressure is
   * solved for each step (src/pressure), so the timestep follows the flow; for the liquid
   * equation of state on a uniform grid (implicitUnsupported).
   */
  pressure: 'explicit' | 'implicit';
  /**
   * The gas stored as its deviation from a reference state at rest in hydrostatic balance
   * (hydro/ref_on.wgsl, hydro/refstate.ts; docs/numerics.md section 7): 'uniform', the initial
   * state's mean, for a run without gravity; 'column', the initial state's mean in each layer
   * across the uniform field, rebalanced. Single precision then holds slow flow's small pressure
   * differences under a large background pressure, and a steep atmosphere at rest, to their own
   * size. The ideal gas on the uniform grid (refUnsupported).
   */
  reference: RefKind;
  /**
   * Special-relativistic gas, c = 1 in code units (docs/numerics.md section 29; hydro/sr.wgsl):
   * the stored state is (D, S, tau) with the proper internal energy beside it, the velocity of
   * the primitives u = W v, and the flux HLLE. The ideal gas on the uniform grid, with none of
   * the physics that has no relativistic form here yet (relativityUnsupported).
   */
  relativity: 'off' | 'special' | 'general';
  /**
   * General relativity (relativity 'general'; docs/numerics.md section 31, gr/metric.wgsl): the
   * black hole whose fixed Kerr metric, in Cartesian Kerr-Schild coordinates with G = c = 1,
   * the gas moves on. `mass` and `spin` (a, along +z, |a| < mass); `pos` its place in the run's
   * coordinates (the origin unless given); cells within `excise` of it (the Kerr-Schild radius;
   * 0.8 of the horizon's unless given) or beyond `outer` (none unless given) are held at their
   * initial state. The setup's velocity is that of the observers at rest in the slicing,
   * v = u~ / W, which far from the hole is the ordinary one.
   */
  metric?: {
    mass: number; spin?: number; pos?: readonly [number, number, number]; excise?: number; outer?: number;
    /**
     * A stored metric in place of the closed form (plans/evolving-metric.md stage 4; gr/stored.ts):
     * the lapse, shift and spatial metric held at the cell centers, filled once from this function
     * of the place from `pos`, or from the Kerr-Schild metric of `mass` and `spin` itself
     * ('kerr-schild'). With a function, `mass` only sets the floors' fall with radius and the
     * default excised sphere, and may be 0 (no hole: a star). The uniform 3D grid, no field.
     */
    stored?: MetricField | 'kerr-schild';
    /** With a stored metric: cells whose lapse is below this are held as they are. */
    lapseFloor?: number;
    /**
     * With a metric that evolves: the air about a star. Gas whose density (as the slices'
     * observers count it, rho W) is under `under` (100 `rho` unless given) is brought to rest
     * after every update, at its own density (no mass is made or lost) and on the adiabat of
     * gas of density `rho` and pressure `p`. Without it the air falls onto the star at half
     * the speed of light, is shocked there, and the hot thin gas that makes ends at the speed
     * limit (plans/evolving-metric.md, the moving star's air).
     */
    air?: { rho: number; p: number; under?: number };
    /**
     * The stored metric changes in time (plans/evolving-metric.md stage 5; gr/coupled.ts writes
     * it and its rate of change each step): the gas's energy takes the source that gives.
     */
    evolving?: boolean;
    /**
     * With `evolving` on the uniform grid: the metric is evolved here, beside this gas
     * (gr/coupled.ts GasAndMetric; plans/evolving-metric.md stage 7), from these data, a
     * function of the place from `pos` as `stored` is, at a fixed step of `courant` cells. `gamma`:
     * the gas's adiabatic index. A star that rings, or collapses to a black hole.
     */
    together?: {
      data: Data; gamma: number; courant: number; velocity?: [number, number, number]; keep?: number;
      /** Several stars (adaptive mesh): a hole is looked for where the lapse is least, and the metric kept fine there, not where one star would have moved to. */
      track?: boolean;
      /** Data that take a while to find (several stars': gr/star_pair_solve.ts): awaited before the gas is laid down, so that it is found off the page's thread. */
      prepare?: () => Promise<void>;
    };
  };
  /** No step longer than this (a metric that evolves steps the gas at its own fixed step). */
  dtMax?: number;
  /**
   * Black holes in vacuum with the metric evolved (plans/evolving-metric.md stage 7;
   * gr/metric_run.ts), G = c = 1 and the holes' center at the middle of the box. The run's gas
   * is then not stepped: its grid is the box the metric's fields are drawn on, `box` across
   * (render/field_value.wgsl names the channels). The metric has its own box of half side
   * `extent`, `levels` of refinement about each hole and cells of 1/2 out to `zone`; `half`
   * as SetupSpec's physics.metric.half.
   */
  spacetime?: { holes: { m: number; at: [number, number, number]; p: [number, number, number]; s: [number, number, number] }[]; extent: number; levels: number; zone: number; half: 'auto' | 'off' };
  /**
   * The density reconstructed along the adiabat (hydro/q.wgsl isen_on, P.flags bit 7): what is
   * limited is each neighbor's density brought to the cell's pressure adiabatically, so that a
   * stratified layer's face states keep its entropy (docs/numerics.md section 8). For the ideal
   * gas; what it changes is bounded where the gas is not smooth (shocks, reaction zones, fast
   * infall). On by default.
   */
  isentropicRecon: boolean;
  /**
   * Partly filled cells (plans/wind-tunnel.md 8.1; hydro/cut.ts): obstacles cut cells where their
   * surfaces lie, each cell holding gas in a share of its volume and each face open in a share of
   * its area, in place of cells wholly gas or wholly solid. The liquid with implicit pressure, on
   * the uniform grid, with obstacles at rest (cutUnsupported).
   */
  cutCells: boolean;
  /**
   * Implicit pressure: the multigrid V-cycles a step takes (warm-started), and the residual,
   * relative to the largest right-hand side, above which a step's solve is counted as
   * unconverged (pressure/tally.wgsl).
   */
  pressureCycles: number;
  pressureTol: number;
  /**
   * Implicit pressure: the most acoustic steps one step may span. The sound speed enters the
   * timestep divided by this, which is what bounds the step of a liquid at rest.
   */
  acousticCfl: number;
  /**
   * Gray radiation transport with the M1 closure (radiation/radiation.ts): its settings. With it
   * on, the equation of state's own radiation term is off (eosParams.arad is 0; radA keeps it).
   */
  radiation: RadiationKind;
  opacity: OpacityKind;
  opacityParams: OpacityParams;
  radC: number;
  radChat: number;
  radA: number;
  radLocalC: boolean;
  radSolver: RadSolver;
  radSweeps: number;
}

/** One cell of the grid as the query tool reads it (Simulation.probe). */
export interface CellProbe {
  /** cell center, relative to the box center */
  pos: [number, number, number];
  /** index of the cell among the cells of its level across the whole box */
  index: number[];
  /** cell size */
  dx: number;
  /** conserved state: (rho, rho v) and (E, rho e, rho s, solid flag) */
  u1: number[];
  u2: number[];
  /** Adaptive mesh: the leaf block that holds the cell. */
  block?: { level: number; coords: number[]; slot: number; indicator: number | null };
  /** With probe(f, { stencil: true }): the cell's neighbors, for the readout's equation terms. */
  stencil?: CellStencil;
  /**
   * A view that holds one field (SimConfig.viewBaked): it has no state, only the field shown and
   * the density at each cell (u1 holds the density, the rest zero).
   */
  held?: { value: number; rho: number };
  /** Gas on a stored metric (gr/stored.ts): the cell's metric as the textures hold it. */
  metric?: StoredMetric;
  /** A metric that evolves (black holes in vacuum, a star with its metric): its fields on the cells about this one (gr/about.ts), read with the stencil. */
  spacetime?: MetricAbout;
  /** A box of more than three dimensions (src/hyper/sim_n.ts): the cell's position and momentum (rho v) along w, v, u, as many as it has. */
  past?: { pos: number[]; mom: number[] };
  /** A globe (src/sphere/sphere_run.ts): where the point is, in degrees, and the derivatives of the wind there. */
  globe?: { lon: number; lat: number; vorticity: number; potentialVorticity: number; divergence: number; /** Air in many layers: the temperature (K) at the level shown, and its height (km), or its pressure (1000 hPa) where the level is a height. */ air?: { temperature: number; level: number; by: 'pressure' | 'height'; /** Moist air: vapor there (g/kg), and rain (mm a day). */ vapor?: number; rain?: number; /** The air over the place, layer by layer from the top. */ column?: AirColumn } };
}

/** A stored metric's numbers at a texel, as its three textures hold them (gr/stored.ts storedCells). */
export const storedAt = (t0: ArrayLike<number>, t1: ArrayLike<number>, t2: ArrayLike<number>): StoredMetric => ({
  alpha1: t0[0], beta: [t0[1], t0[2], t0[3]], gamma: [t1[0], t2[0], t2[1], t1[1], t2[2], t1[2]],
});

/**
 * A cell and its 26 neighbors, slot (i + 1) + 3 (j + 1) + 9 (k + 1) for the neighbor at offset
 * (i, j, k); slot 13 is the cell. A neighbor that is not a cell of the same grid (beyond the box,
 * or on the adaptive mesh beyond the cell's block) is null.
 */
export interface CellStencil {
  u1: (number[] | null)[];
  u2: (number[] | null)[];
  /** self-gravity's acceleration at the cell (zero without self-gravity) */
  g: [number, number, number];
  /** MHD: the cell-centered field of each slot (null where its faces are not at hand) */
  b?: (number[] | null)[];
  /** burning: the cell's heating rate over the last step, per unit volume */
  heat?: number;
  /** radiation: (E, Fx, Fy, Fz) of each slot */
  rad?: (number[] | null)[];
  /** species: rho X of each species, in the problem's order, of each slot */
  species?: (number[] | null)[];
  /** the frame's acceleration (gravity/bh.wgsl Masses.frame), where the run has point masses */
  frameAccel?: [number, number, number];
  /** the damping zone's rate and target at the cell (hydro/damp_probe.ts), where the run has one */
  damp?: DampTarget;
  /** gas on a stored metric (gr/stored.ts): the metric of each slot, and where it evolves the rate of its fields at the cell */
  metric?: (StoredMetric | null)[];
  metricRate?: StoredMetric;
}

/** The textures besides the state that a stencil reads, each laid out as the state is. */
export interface StencilSources {
  gfield?: GPUTexture | null;
  /** face field (MHD): texel t holds the lower faces' components of cell t */
  faces?: GPUTexture | null;
  /** axes along which the face beyond the last cell is not stored (periodic on the uniform grid) */
  facesWrap?: boolean[];
  heat?: GPUTexture | null;
  rad?: GPUTexture | null;
  /** species: rho X four to a texel, group g at the state's texel moved by offset(g) */
  species?: { texture: GPUTexture; count: number; offset: (group: number) => [number, number, number] } | null;
  /** the point masses' block, whose head holds the frame's acceleration */
  bh?: GPUBuffer | null;
  /** a stored metric's textures (StoredMetricTextures.targets): its three fields, then their three rates if it evolves */
  metric?: readonly GPUTexture[] | null;
}

const sameSize = (a: GPUTexture, b: GPUTexture) => a.width === b.width && a.height === b.height && a.depthOrArrayLayers === b.depthOrArrayLayers;

/** Where a window from at - before to at + after lies inside [lo, hi] along each axis (inclusive). */
function window3(at: number[], lo: number[], hi: number[], before = 1, after = 1): { from: [number, number, number]; size: [number, number, number] } {
  const from = at.map((c, a) => Math.max(lo[a], c - before)) as [number, number, number];
  const size = at.map((c, a) => Math.min(hi[a], c + after) - from[a] + 1) as [number, number, number];
  return { from, size };
}

/**
 * Read the stencil around texel `at` of the state textures (u1, u2), the window kept within
 * [lo, hi] (a flat axis has lo = hi), with what `src` adds: self-gravity's acceleration and the
 * heating rate at `at`, and the radiation, species and cell-centered magnetic field of every slot.
 */
export async function readStencil(d: GPUDevice, state: GPUTexture[], at: [number, number, number], lo: number[], hi: number[], src: StencilSources = {}): Promise<CellStencil> {
  const w = window3(at, lo, hi);
  const ok = (t: GPUTexture | null | undefined): t is GPUTexture => !!t && sameSize(t, state[0]);
  // Every texture read over the window, each from the window moved by its offset.
  const wins: { key: string; tex: GPUTexture; off: number[] }[] = [
    { key: 'u1', tex: state[0], off: [0, 0, 0] },
    { key: 'u2', tex: state[1], off: [0, 0, 0] },
  ];
  if (ok(src.rad)) wins.push({ key: 'rad', tex: src.rad, off: [0, 0, 0] });
  const metric = src.metric && src.metric.length >= 3 && src.metric.every(ok) ? src.metric : null;
  if (metric) for (let q = 0; q < 3; q++) wins.push({ key: `m${q}`, tex: metric[q], off: [0, 0, 0] });
  const sp = src.species && src.species.count > 0 ? src.species : null;
  const groups = sp ? Math.ceil(sp.count / 4) : 0;
  for (let g = 0; g < groups; g++) wins.push({ key: `s${g}`, tex: sp!.texture, off: sp!.offset(g) });
  const faces = src.faces && src.faces.width > 1 ? src.faces : null;
  const flat = lo.map((l, a) => l === hi[a]);
  // Faces: cell c's lower face is texel c, its upper one c + 1 (the faces beyond the window's
  // last cell included, where the texture has them).
  const fdims = faces ? [faces.width, faces.height, faces.depthOrArrayLayers] : [1, 1, 1];
  const fw = window3(at, lo, hi.map((h, a) => (flat[a] ? h : Math.min(h + 1, fdims[a] - 1))), 1, 2);
  // Rows padded to 256 bytes; each region at its own 256-aligned offset.
  const region = 256 * w.size[1] * w.size[2];
  const fOff = wins.length * region;
  const fRegion = faces ? 256 * fw.size[1] * fw.size[2] : 0;
  const centers: [string, GPUTexture][] = [];
  if (ok(src.gfield)) centers.push(['g', src.gfield]);
  if (ok(src.heat)) centers.push(['heat', src.heat]);
  if (metric && metric.length >= 6) for (let q = 0; q < 3; q++) centers.push([`mr${q}`, metric[3 + q]]);
  const cOff = fOff + fRegion;
  const bhOff = cOff + 256 * centers.length;
  const all = new Float32Array(await readBack(d, bhOff + 256, (enc, buf) => {
    wins.forEach((v, i) => {
      const origin = w.from.map((f, a) => f + v.off[a]) as [number, number, number];
      enc.copyTextureToBuffer({ texture: v.tex, origin }, { buffer: buf, offset: region * i, bytesPerRow: 256, rowsPerImage: w.size[1] }, w.size);
    });
    if (faces) enc.copyTextureToBuffer({ texture: faces, origin: fw.from }, { buffer: buf, offset: fOff, bytesPerRow: 256, rowsPerImage: fw.size[1] }, fw.size);
    centers.forEach(([, t], i) => enc.copyTextureToBuffer({ texture: t, origin: at }, { buffer: buf, offset: cOff + 256 * i }, [1, 1, 1]));
    if (src.bh) enc.copyBufferToBuffer(src.bh, 0, buf, bhOff, 16);
  }));
  const read: Record<string, (number[] | null)[]> = {};
  for (const v of wins) read[v.key] = new Array(27).fill(null);
  const b: (number[] | null)[] = new Array(27).fill(null);
  const species: (number[] | null)[] = new Array(27).fill(null);
  // Component a of the face texel at texture coordinates t, or null outside the face window.
  const face = (t: number[], a: number): number | null => {
    const x = t.map((v, i) => v - fw.from[i]);
    if (x.some((v, i) => v < 0 || v >= fw.size[i])) return null;
    return all[(fOff + x[2] * fw.size[1] * 256 + x[1] * 256 + x[0] * 16) / 4 + a];
  };
  for (let k = -1; k <= 1; k++) {
    for (let j = -1; j <= 1; j++) {
      for (let i = -1; i <= 1; i++) {
        const c = [at[0] + i, at[1] + j, at[2] + k];
        const x = c[0] - w.from[0];
        const y = c[1] - w.from[1];
        const z = c[2] - w.from[2];
        if (x < 0 || y < 0 || z < 0 || x >= w.size[0] || y >= w.size[1] || z >= w.size[2]) continue;
        const n = i + 1 + 3 * (j + 1) + 9 * (k + 1);
        const o = (z * w.size[1] * 256 + y * 256 + x * 16) / 4;
        wins.forEach((v, r) => (read[v.key][n] = [...all.slice(r * (region / 4) + o, r * (region / 4) + o + 4)]));
        if (sp) species[n] = Array.from({ length: groups }, (_, g) => read[`s${g}`][n]!).flat().slice(0, sp.count);
        if (!faces) continue;
        // The mean of the cell's two faces along each axis; along a flat axis its one face.
        const bc: number[] = [];
        for (let a = 0; a < 3; a++) {
          const lower = face(c, a);
          if (flat[a]) {
            bc.push(lower ?? NaN);
            continue;
          }
          const up = [...c];
          up[a] += 1;
          const upper = src.facesWrap?.[a] && c[a] === hi[a] ? null : face(up, a);
          bc.push(lower === null || upper === null ? NaN : 0.5 * (lower + upper));
        }
        b[n] = bc.every(Number.isFinite) ? bc : null;
      }
    }
  }
  const center = (name: string) => {
    const i = centers.findIndex(([n]) => n === name);
    return i < 0 ? null : [...all.slice(cOff / 4 + 64 * i, cOff / 4 + 64 * i + 4)];
  };
  const g = center('g');
  const heat = center('heat');
  const mr = [center('mr0'), center('mr1'), center('mr2')];
  return {
    ...(metric ? { metric: read.m0.map((t0, n) => (t0 ? storedAt(t0, read.m1[n]!, read.m2[n]!) : null)) } : {}),
    ...(mr[0] && mr[1] && mr[2] ? { metricRate: storedAt(mr[0], mr[1], mr[2]) } : {}),
    u1: read.u1, u2: read.u2,
    g: g ? [g[0], g[1], g[2]] : [0, 0, 0],
    ...(faces ? { b } : {}),
    ...(heat ? { heat: heat[0] } : {}),
    ...(read.rad ? { rad: read.rad } : {}),
    ...(sp ? { species } : {}),
    ...(src.bh ? { frameAccel: [all[bhOff / 4], all[bhOff / 4 + 1], all[bhOff / 4 + 2]] as [number, number, number] } : {}),
  };
}

/**
 * Read one texel of each texture, at the same coordinates, in one round trip. Each lands at its
 * own 256-byte offset of the buffer.
 */
export async function readTexels(d: GPUDevice, textures: GPUTexture[], at: [number, number, number]): Promise<Float32Array[]> {
  const all = new Float32Array(await readBack(d, 256 * textures.length, (enc, buf) =>
    textures.forEach((t, i) => enc.copyTextureToBuffer({ texture: t, origin: at }, { buffer: buf, offset: 256 * i }, [1, 1, 1]))));
  return textures.map((_, i) => all.slice(64 * i, 64 * i + 4));
}

/** What the front end, renderer and tests need from a simulation, uniform or adaptive. */
/** Implicit pressure's solves since a run was built: how many, the last one's relative residual, and how many ended above the tolerance. */
export interface SolveStats {
  solves: number;
  residual: number;
  unconverged: number;
}

/** The status line's note on the implicit pressure solves: the last residual, and the solves that ended above the tolerance, if any. */
export function pressureNote(s: SolveStats): string {
  if (s.solves === 0) return '';
  const late = s.unconverged > 0 ? `, ${s.unconverged} of ${s.solves} above tolerance` : '';
  return `pressure solve ${s.residual.toExponential(1)}${late}`;
}

/**
 * The blocks of a metric evolved on a mesh of its own, beside the gas's: as boxes (x, y, z,
 * size, in fractions of the box), and as a grid over the box of the metric's finest blocks
 * (`n` a side; x fastest), each cell 1 + how many times its block is the finest's size,
 * doubled. An outline draws these first, and the gas's blocks where they are others.
 */
export interface MetricBoxes {
  boxes: Float32Array;
  n: [number, number, number];
  spans: Uint8Array<ArrayBuffer>;
}

export interface Simulation {
  readonly device: GPUDevice;
  cfg: SimConfig;
  /** With implicit pressure: its solver, for the tally of its solves (pressureNote). */
  prs?: { stats(): Promise<SolveStats> };
  /** finest cells per side, and along z (1 in 2D) */
  readonly n: number;
  readonly nz: number;
  /** parity of the state textures holding the current state */
  cur: number;
  readonly paramBuffer: GPUBuffer;
  /** The clock on the GPU: (dt, t, Kahan term, steps), as float32. */
  readonly clockBuffer: GPUBuffer;
  /** Black holes in vacuum (SimConfig.spacetime): the metric's run, whose fields this run's grid shows (Sim). */
  readonly spacetime?: MetricRun;
  /** The metric a lensed volume view bends its rays through (render/lens_box.ts), of a run whose metric is stored or evolves; null where there is none over the view's box. */
  lensSource?(): LensSource | null;
  /** A star whose metric evolves beside it (SimConfig.metric.together), collapsed: its horizon, to draw. */
  readonly starHorizon?: { center: [number, number, number]; shape: Float64Array; mass: number; spin: number; common: boolean } | null;
  /** Such a run: whether the field shown is one made from the Weyl tensor or the constraints. */
  spacetimeNeeds?(derived: boolean): void;
  /**
   * Encode up to `count` steps; returns how many were encoded. `mayHold`: the clock may hold
   * within them (a movie's frame time or a stop is near), and the caller will say with held() how
   * many it held. `speculate`: up to this many steps may be queued behind an adaptive mesh's
   * refinement check before its answer is read (the page's own loop), held on the GPU if it
   * re-meshes. The run takes the same steps either way. `split`: a cycle of per-block timesteps
   * (an adaptive mesh's) may stop after `count` of its substeps and go on in the next calls, so
   * that frames are drawn between them (midCycle); the run takes the same steps.
   */
  encodeSteps(enc: GPUCommandEncoder, count: number, mayHold?: boolean, speculate?: number, split?: boolean): number;
  /**
   * Between substeps of a cycle that encodeSteps() split: the blocks stand at different times,
   * so the display shows the picture last made, and edits and readouts wait for the cycle's end.
   */
  readonly midCycle?: boolean;
  /**
   * Self-gravity was switched on in a run built without its solver (AmrSim builds it only for a
   * run with self-gravity): a rebuild of the passes (buildHydro) builds it, and the run goes on.
   */
  readonly solverMissing?: boolean;
  /**
   * The last `units` steps of the last encodeSteps() call were held by the clock (taken at dt = 0,
   * they did nothing): the adaptive mesh does not count them toward its refinement checks.
   * `call`: an earlier call's lastCall, where calls have been made since.
   */
  held?(units: number, call?: object): void;
  /** The last encodeSteps() call, for held() (an adaptive mesh's). */
  readonly lastCall?: object;
  /** Call after submitting an encoder that encodeSteps() wrote to. */
  submitted(): void;
  /**
   * A run that watches for burning (burn/watch.ts): the share of a cell's internal energy that
   * the network's reactions would release in a step, once it has passed the setup's threshold
   * (the run should stop for the switch to all the network's species), else null.
   */
  burnSwitch?(): number | null;
  /**
   * When encodeSteps() took fewer steps than asked because it is waiting on a refinement check,
   * a promise that settles once the check is answered and stepping can go on; otherwise null.
   */
  stepsResume(): Promise<void> | null;
  readDiagnostics(): Promise<Diagnostics | null>;
  /** The block grid: before a display of a field with derivatives, the primitives of the state as it is (amr/amr_sim.ts). */
  encodeDisplayPrimitives?(enc: GPUCommandEncoder): void;
  diagnostics(): Promise<Diagnostics>;
  runToEnd(batch?: number, maxSteps?: number): Promise<number>;
  /** Load the initial conditions (the adaptive mesh's may wait on workers: amr/init_pool.ts). */
  reset(): void | Promise<void>;
  /** A star in the initial conditions is still being settled, or a pass compiling: no steps are taken yet. */
  readonly preparing: boolean;
  /** A pass the steps need is still compiling (part of `preparing`). */
  readonly compiling?: boolean;
  writeParams(): void;
  buildHydro(): Promise<void>;
  refreshPotential(): void;
  /** Encode one application of an editing brush to the current state (running or paused). */
  encodeBrush(enc: GPUCommandEncoder, op: BrushOp): void;
  /**
   * Place a star (a `star` brush). On an adaptive mesh the star is first refined to the finest
   * level, and the blocks that does not need are merged again afterwards. Submits its own work;
   * nothing may be encoded meanwhile.
   */
  placeStar(op: BrushOp): Promise<void>;
  /**
   * Settle a star just placed into the grid's own hydrostatic balance (problems/settle.ts), as
   * a preset's star is. Resolves with '' once it has, or with why it could not be.
   */
  settleStar(star: PlacedStar): Promise<string>;
  /** Call once gas has been added or removed, with the new total mass: self-gravity is re-solved. */
  massChanged(mass: number): void;
  /**
   * Add a point mass to the run (a reset removes it). Returns false if there is no room for
   * another, or this grid cannot hold point masses.
   */
  addMass(m: PointMass): boolean;
  /**
   * The point masses as they are now, or null if there are none or the last such read has not
   * come back yet. Cheap enough to call every frame.
   */
  readMasses(): Promise<Required<PointMass>[] | null>;
  /** Light particles (particles/particles.ts), if the run has any. */
  particles?: ParticleSet;
  /** The tools' tracers are light particles here (else point masses, which use the 32 slots). */
  readonly toolTracers?: boolean;
  /** The query tool's tracers where they are not light particles of the run's (a box past three dimensions: src/hyper/tools.ts). */
  readonly tools?: ToolTracers;
  /** The volume view hues the gas by this texture (render/raymarch.wgsl HUE) while hyperHue holds: a box past three dimensions' hypervolume (src/hyper/sim_n.ts). */
  readonly hue?: GPUTexture;
  readonly hyperHue?: boolean;
  /** A globe (Problem.globe): what its view finds the cell under a pixel by (render/globe.wgsl). */
  readonly globeFind?: GPUBuffer;
  /**
   * ... and what its views draw over the colors (render/globe_look.wgsl): the map that holds the wind, the ground's height on the same map,
   * and at a time: how steep to draw the relief and of what (the height of a shore, for the ground; 0, the layer's surface; steepness 0: there is none), the
   * direction of the star over the equator, and the fastest wind.
   */
  readonly globeLook?: { wind: GPUTexture; ground: GPUTexture; at(t: number): { relief: [number, number]; star: [number, number]; fastest: number } };
  /** Air in many layers (sphere/air_run.ts): cut the map the page is shown at this pressure or height. */
  setLevel?(level: AirLevel): void;
  /** ... and its field in depth, for render/air_volume.wgsl. */
  readonly airVolume?: AirVolume;
  /** ... and moist air's clouds and rain, for the view from space. */
  readonly sky?: Sky;
  /** Air in many layers: the mean over longitude of each layer, against latitude. */
  readSection?(): Promise<AirSection | null>;
  /** One layer of fluid on a planet: the mean over longitude of the wind east (code units), in even bands of latitude from the south. */
  readZonal?(): Promise<Float32Array>;
  /** Remove the point masses added with addMass(), keeping the preset's. */
  removeAddedMasses(): void;
  /** Hold the tracer at this place among the run's masses where it is, or let it move, as gravity or (`withGas`) the gas takes it (writeTracerFixed). */
  setTracerFixed(index: number, fixed: boolean, withGas?: boolean): void;
  /** How many point masses the run holds: one added with addMass() is the last of them. */
  readonly massCount: number;
  /**
   * Remove these point masses, by their place among the run's (only ones added with addMass()):
   * those after them move up to take their places.
   */
  removeMasses(indices: number[]): void;
  /**
   * The gas as it is now, as lumps: each a region's mass at its center of mass, for previews of
   * a point mass's orbit (gravity/preview.ts). Null while the last such read is in flight.
   */
  readGasLumps(): Promise<Lump[] | null>;
  /**
   * Give the preset's point masses the softening and sink radii its current parameters ask
   * for, leaving them where they are and as they move.
   */
  retuneMasses(): void;
  /** The cell at `f` (in fractions of the box, each in [0, 1)) as it is now; with `stencil`, its neighbors too. */
  probe(f: [number, number, number], opts?: { stencil?: boolean }): Promise<CellProbe | null>;
  /** Replace the sources and sinks (at most MAX_SOURCES; a reset removes them all). */
  setSources(list: SourceSpec[]): void;
  destroy(): void;
  /** Size of the uniform volume the renderer displays, and the pass that fills it. */
  readonly displayDims: [number, number, number];
  readonly fieldShader: string;
  /**
   * The display pass's resources with the state at `parity`, the species at `speciesParity` and
   * the radiation (binding 16, uniform grid) at `radParity`.
   */
  fieldResources(parity: number, speciesParity: number, radParity?: number): Record<number, GPUBuffer | GPUTextureView>;
  /** Radiation (radiation/passes.ts): the parity of its texture holding the current radiation. */
  readonly radCur?: number;
  /**
   * With a field: reduce its magnetic diagnostics for the state at `parity`, which the display's
   * magnetic fields read (fieldResources' binding 14).
   */
  encodeMagnetic?(pass: GPUComputePassEncoder, parity: number): void;
  /**
   * Species (species/species.ts): the parity of the textures holding rho X now, and the
   * texels along z from one group of four to the next (0 without species).
   */
  speciesCur: number;
  readonly speciesStride: number;
  /** Extra text for the status line. */
  status(): string;
  /**
   * Adaptive mesh: the leaf blocks, each as the corner nearest the origin and the side (four
   * numbers, in fractions of the box), and a version that changes whenever they do.
   */
  blockBoxes?(): { version: number; boxes: Float32Array; metric?: MetricBoxes };
  /** Called after the uniform block is written (writeParams): the session log watches the clock's stop time in it. */
  onParams?: () => void;
  /** An adaptive mesh: called as a re-mesh its refinement check decided is applied, with the steps the tree took (AmrSim.onRegrid). */
  onRegrid?: (steps: number[][]) => void;
  /** An adaptive mesh: whether it makes refinement checks of its own (AmrSim.autoRegrid). */
  autoRegrid?: boolean;
  /** An adaptive mesh: re-mesh by these steps, as a replay does (AmrSim.replayRegrid). */
  replayRegrid?(steps: number[][]): void;
  /** An adaptive mesh: called as a pause of the per-block timesteps' cycles takes effect, with its length in steps (AmrSim.onBins). */
  onBins?: (pause: number) => void;
  /** An adaptive mesh: whether it decides pauses of its per-block timesteps itself (AmrSim.autoBins). */
  autoBins?: boolean;
  /** An adaptive mesh: pause the per-block timesteps' cycles for this many steps, as a replay does (AmrSim.replayBins). */
  replayBins?(pause: number): void;
  /** An adaptive mesh: re-mesh from these indicators, as a replay of a first-version log does (AmrSim.forceRegrid). */
  forceRegrid?(indicators: Float32Array): void;
  /**
   * A 3D adaptive mesh: what the volume view needs to ray-march the leaf blocks at their own
   * resolution (render/volume_atlas.wgsl) instead of the resampled display volume.
   */
  displayAtlas?(): DisplayAtlas | null;
  /**
   * Debris energies (debris/debris.ts): the gas binned by its orbital energy about the
   * problem's chosen point mass, what has left the box and what is in it, with the return rate
   * of the bound part. Null if the problem does not ask for them. Takes a census of the grid,
   * so call it between steps.
   */
  debris(): Promise<DebrisReport | null>;
  /** The mass that has left the box per energy bin, as a snapshot keeps it; null without debris. */
  debrisLedger(): Promise<DebrisLedger | null>;
}

/** See Simulation.displayAtlas. */
export interface DisplayAtlas {
  /** atlas texels along each side (the state atlas's) */
  side: number;
  slotsPerSide: number;
  /** root blocks per side, and the finest level */
  roots: number;
  /** mask of the mirrored axes halved on a rectangular grid (src/domain.ts gridDims) */
  halved?: number;
  levels: number;
  /** leaf slot per block of the finest level, and the list of leaf slots with how many there are */
  idx: GPUTexture;
  list: GPUBuffer;
  leaves: number;
}

export function configFor(problem: Problem, n: number, over: Partial<SimConfig> = {}): SimConfig {
  const ndim = over.ndim ?? 3;
  // 2D: one periodic layer in z, and no self-gravity (the multigrid solver is 3D only).
  const bc2 = problem.bc2d ?? {
    lo: [problem.bcLo[0], problem.bcLo[1], 0] as Bc3,
    hi: [problem.bcHi[0], problem.bcHi[1], 0] as Bc3,
  };
  // 1D: y and z periodic, but a spherical run's theta keeps its poles.
  const bc1 = {
    lo: [problem.bcLo[0], problem.geometry === 'spherical' ? bc2.lo[1] : 0, 0] as Bc3,
    hi: [problem.bcHi[0], problem.geometry === 'spherical' ? bc2.hi[1] : 0, 0] as Bc3,
  };
  const params = Object.fromEntries((problem.params ?? []).map((q) => [q.id, q.value]));
  const cfg: Omit<SimConfig, 'symmetry'> & { symmetry?: [boolean, boolean, boolean] } = {
    n,
    ndim,
    gext: problem.gext?.(ndim) ?? [0, 0, 0],
    params,
    problem: sizedProblem(problem, params),
    eos: problem.eos,
    eosParams: {
      ...defaultEosParams(),
      ...physicalEosParams(problemUnits(problem, params), problem.composition),
      ...problem.eosParams,
      ...materialEosParams(problem.species),
      ...(problem.cosmology ? { comovingA3: problem.cosmology.aStart ** 3 } : {}),
    },
    riemann: 'hllc',
    limiter: 'koren',
    // (An axisymmetric run keeps it: it solves for its potential in (R, z).)
    gravity: ndim === 2 && isSelfGravity(problem.gravity) && problem.geometry !== 'cylindrical' && problem.geometry !== 'spherical' ? 'off' : problem.gravity,
    G: problem.G,
    bcLo: ndim === 1 ? bc1.lo : ndim === 2 ? bc2.lo : problem.bcLo,
    bcHi: ndim === 1 ? bc1.hi : ndim === 2 ? bc2.hi : problem.bcHi,
    cfl: 0.8,
    tEnd: problem.tEnd,
    rhoFloor: problem.rhoFloor ?? 1e-10,
    pFloor: problem.pFloor ?? 1e-14,
    etaDual: 1e-3,
    shockThresh: 0.5,
    jeansFloor: problem.jeansFloor ?? false,
    jeansCells: problem.jeansCells ?? 4,
    // Started from the potential extrapolated in time (gravity/advance.wgsl). On the uniform
    // grid one cycle from that guess leaves the solve closer to converged than two from the last
    // potential did: on the isothermal collapse to t = 2 total momentum drifted 2.4e-5 of the
    // sum of |momentum| against 2.2e-4 (and 2.5e-3 with one cycle from the last potential), and
    // on the Evrard collapse the solve's cost to the total energy was 4.6e-4 against 1.1e-3
    // (docs/numerics.md section 13). On the adaptive mesh this is the most a step runs: cycles
    // after the first run only while they still cut the residual (amr/gravity/gate.wgsl), and
    // three help where the potential changes fast, as at the bounce of a stellar collision.
    vcycles: (over.amrLevels ?? 0) > 0 ? 3 : 1,
    levelsInOrder: true,
    // (A spherical run's energy takes gravity's work in kick form: with the flux form and the
    // well-balanced reconstruction a settled polytrope's fundamental mode grew, 8% in 16 time
    // units; docs/numerics.md section 22.)
    gravEnergyFlux: problem.geometry !== 'spherical',
    wellBalanced: true,
    pressure: 'explicit',
    reference: 'off',
    relativity: 'off',
    isentropicRecon: true,
    cutCells: false,
    pressureCycles: 3,
    pressureTol: 1e-4,
    acousticCfl: 1000,
    amrLevels: 0,
    amrBudget: 0,
    timeBins: 0,
    timeBinsAlways: false,
    // FLASH's defaults for the same indicator.
    refineHi: 0.8,
    refineLo: 0.2,
    refineRho: problem.refineRho ?? problem.fluff?.rho ?? (problem.star ? 10 * problem.star.rhoAmb : 0),
    refineDense: problem.refineDense ?? 0,
    refineRad: 0,
    fluff: { ...(problem.fluff ?? { rho: 0, u: 0, v: 0 }) },
    startDamping: { ...(problem.startDamping ?? { rate: 0, time: 0 }) },
    jeansRefine: 16,
    cooling: problem.cooling ?? 'off',
    coolParams: { ...defaultCoolingParams(), ...physicalCooling(problem, params), ...problem.coolParams },
    viscosity: problem.viscosity ?? 0,
    conductivity: problem.conductivity ?? 0,
    resistivity: problem.resistivity ?? 0,
    driving: { ...defaultDrive(), ...problem.driving },
    wallVelocity: { ...noWallVelocity(), ...problem.wallVelocity },
    dampRadius: problem.damping?.radius ?? 0,
    dampRate: problem.damping?.rate ?? 0,
    ...radiationDefaults(problem, params),
    // A problem compiled from a setup document brings the solver's and the mesh's settings too.
    ...(problem.setup ? compiledFrom(problem.setup).overrides : {}),
    ...over,
  };
  const want = cfg.symmetry;
  return syncRadiationEos(withSymmetry({ ...cfg, symmetry: [false, false, false] } as SimConfig, want));
}

/**
 * Refresh what a run takes from its problem's units, for units that follow its parameters: the
 * equation of state's physical constants (the problem's own values still win), and with them the
 * speed of light, the radiation constant and the physical opacities. A reduced speed of light
 * that was the speed of light stays it. Changes `c` in place.
 */
export function unitConstants(c: SimConfig): void {
  const units = problemUnits(c.problem, c.params);
  const comp = c.problem.composition;
  c.coolParams = { ...c.coolParams, ...physicalCooling(c.problem, c.params), ...c.problem.coolParams };
  Object.assign(c.eosParams, physicalEosParams(units, comp), c.problem.eosParams, materialEosParams(c.problem.species));
  const oldC = c.radC;
  c.radC = c.problem.radC ?? codeLightSpeed(units);
  c.radChat = c.radChat >= oldC ? c.radC : Math.min(c.radChat, c.radC);
  c.opacityParams = { ...c.opacityParams, ...(units ? physicalOpacity(units, comp ?? COMPOSITIONS.solar) : {}), ...c.problem.opacityParams };
  // The radiation constant is the equation of state's new one (moved to radA with radiation on).
  if (!(c.eosParams.arad > 0)) c.radA = 0;
  Object.assign(c, syncRadiationEos(c));
}

/**
 * The galaxy cooling module's constants (cooling/galaxy.wgsl) from a problem's units and
 * composition: its heating rate, kelvin per code unit of temperature and hydrogen atoms per cm^3
 * per code unit of density. Nothing without units or for another module.
 */
function physicalCooling(problem: Problem, params: Record<string, number>): Partial<CoolingParams> {
  const units = problemUnits(problem, params);
  if (problem.cooling !== 'galaxy' || !units) return {};
  const comp = problem.composition ?? COMPOSITIONS.solarNeutral;
  const X = comp.species.reduce((s, sp, i) => s + (sp.name === 'h1' || sp.name === 'h2' ? comp.X[i] : 0), 0);
  return galaxyCoolingParams(units, meanMolecularWeight(comp), X);
}

/**
 * A problem's radiation settings (SimConfig.radiation and the rest): its own, over the physical
 * opacities and speed of light of its units and composition, over the defaults. The radiation
 * constant is the equation of state's (radA is set from eosParams.arad by syncRadiationEos).
 */
function radiationDefaults(problem: Problem, params: Record<string, number>): Pick<SimConfig, 'radiation' | 'opacity' | 'opacityParams' | 'radC' | 'radChat' | 'radA' | 'radLocalC' | 'radSolver' | 'radSweeps'> {
  const units = problemUnits(problem, params);
  const radC = problem.radC ?? codeLightSpeed(units);
  return {
    radiation: problem.radiation ?? 'off',
    opacity: problem.opacity ?? 'constant',
    opacityParams: { ...defaultOpacityParams(), ...(units ? physicalOpacity(units, problem.composition ?? COMPOSITIONS.solar) : {}), ...problem.opacityParams },
    radC,
    radChat: Math.min(problem.radChat ?? radC, radC),
    radA: 0,
    radLocalC: true,
    radSolver: 'hll',
    radSweeps: 8,
  };
}

/**
 * The configuration with the mirrors `want` asks for, as far as the problem allows them: the
 * mirrored axes' lower faces become reflecting (their planes of symmetry).
 */
export function withSymmetry(cfg: SimConfig, want: readonly boolean[] | undefined): SimConfig {
  // (A magnetic field must be declared symmetric too, or no mirror is offered: the whole box
  // runs, as for a problem with no mirrors, rather than a link's mirror stopping the page.)
  const fieldOk = !cfg.problem.mhd || !!cfg.problem.symmetry?.mhd;
  const allowed = fieldOk ? (cfg.problem.symmetry?.axes ?? [false, false, false]) : [false, false, false];
  const sym = [0, 1, 2].map((a) => !!want?.[a] && allowed[a] && a < cfg.ndim) as [boolean, boolean, boolean];
  // (An axisymmetric run's lower x face is its axis, which reflects as such a plane does.)
  // (A 3D spherical run's phi faces bound the half of space x > 0: docs/numerics.md.)
  const sph3 = spherical(cfg) && cfg.ndim === 3;
  const bcLo = cfg.bcLo.map((b, a) => (sym[a] || (a === 0 && cylindrical(cfg)) || (a === 1 && spherical(cfg)) || (a === 2 && sph3) ? REFLECT : b)) as Bc3;
  // (A spherical run's theta faces are both its axis: they reflect, v_phi odd across them.)
  const bcHi = cfg.bcHi.map((b, a) => ((a === 1 && spherical(cfg)) || (a === 2 && sph3) ? REFLECT : b)) as Bc3;
  return { ...cfg, symmetry: sym, bcLo, bcHi };
}

/**
 * A 1D run's self-gravity (docs/numerics.md section 30), the LINE constant of the monopole passes
 * (gravity/sph_monopole.wgsl, amr/sph_monopole.wgsl): 0 a spherical run's monopole, 1 a
 * Cartesian run's slabs (isolated), 2 the same in a periodic box, 3 an axisymmetric run's rings.
 */
export function lineGravity(c: SimConfig): number {
  if (c.problem.geometry === 'spherical') return 0;
  if (c.problem.geometry === 'cylindrical') return 3;
  return c.gravity === 'periodic' ? 2 : 1;
}

/** The run is axisymmetric, in (R, z) (Problem.geometry). */
export const cylindrical = (c: SimConfig): boolean => c.problem.geometry === 'cylindrical' && c.ndim < 3;

/**
 * Why an axisymmetric run cannot go as configured, or null. The first version: hydrodynamics on
 * a uniform 2D grid, with a uniform field along z (docs/numerics.md section 22).
 */
export function cylindricalUnsupported(c: SimConfig): string | null {
  if (c.problem.geometry !== 'cylindrical') return null;
  if (c.ndim === 3) return 'an axisymmetric run is two-dimensional, in (R, z), or one-dimensional, in R';
  if (c.problem.mhd && c.amrLevels > 0 && c.timeBins > 0) return 'per-block timesteps are not available with a magnetic field in an axisymmetric run yet';
  for (const m of c.problem.masses?.(c.params, c.G, c.problem.box / c.n, c.ndim) ?? [])
    if ((m.pos[0] ?? 0) !== 0 || (m.pos[2] ?? 0) !== 0 || (m.vel[0] ?? 0) !== 0 || (m.vel[2] ?? 0) !== 0) return 'a point mass must sit on the axis (R = 0) and move along it';
  for (const p of c.problem.setup?.parts ?? []) {
    if (p.kind === 'orbit') return 'an orbit puts its bodies off the axis: an axisymmetric run takes bodies only on it';
    if (p.kind === 'star' && ((p.pos?.[0] ?? 0) !== 0 || (p.pos?.[2] ?? 0) !== 0 || (p.vel?.[0] ?? 0) !== 0 || (p.vel?.[2] ?? 0) !== 0)) return 'a star must sit on the axis (R = 0) and move along it';
  }
  if (c.problem.rotation || c.problem.shear || c.problem.cosmology) return 'an axisymmetric run has no rotating frame, shear or expansion';
  // (A mirror across z = 0 halves the run, as in Cartesian coordinates; R already starts at the axis.)
  if (c.symmetry?.[0]) return 'an axisymmetric run is mirrored across z = 0 only (code y): R already starts at the axis';
  if (uniformField(c)[0] !== 0) return 'a uniform field must lie along the axis';
  if (c.driving.accel > 0) return 'turbulence driving is not available in axisymmetric runs';
  if (c.gravity === 'periodic') return 'an axisymmetric run’s self-gravity is isolated (its axis is no periodic face)';
  return null;
}

/**
 * Why a run cannot go as configured, or null: what either simulator refuses before it builds
 * anything (src/ui/api.ts check() and the Setup dialog ask the same, so a setup they pass loads).
 */
/** The run has light particles (particles/particles.ts): its problem's, or sinks made from the gas. */
export function particlesOn(c: SimConfig): boolean {
  return !!c.problem.particles || !!c.problem.sinks || !!c.problem.stars;
}

/**
 * The density above which gas makes a sink or is taken by one (Problem.sinks): the setup's, or the
 * one at which the Jeans length, sqrt(pi cs^2 / (G rho)), is four finest cells (Truelove et al.
 * 1997's condition). cs^2 is K for an isothermal gas (barotropic with gamma 1); for any other, the
 * sound speed of the gas the run starts with at the box's center, and with radiation transport its
 * isothermal one, p / rho: gas that radiates in far less than its free-fall time collapses at its
 * temperature (the radiating molecular cloud's cools in a century). Null without sinks, or without
 * gravity or a sound speed to take it from.
 */
export function sinkThreshold(c: SimConfig, dxf: number): number | null {
  const s = c.problem.sinks;
  if (!s) return null;
  if (s.density !== undefined) return s.density;
  if (!(c.problem.G > 0)) return null;
  let cs2 = 0;
  if (c.eos === 'barotropic' && (c.eosParams.gamma ?? 1) === 1) cs2 = c.eosParams.K;
  else {
    // (Evaluating the initial state can take a while: kept per problem and parameters.)
    const iso = radiationOn(c);
    const key = `${c.problem.id}|${c.eos}|${JSON.stringify(c.eosParams)}|${JSON.stringify(c.params)}|${c.n}|${c.ndim}|${iso}`;
    const known = soundAtCenter.get(key);
    if (known !== undefined) cs2 = known;
    else {
      try {
        const eos = makeEos(c.eos, c.eosParams);
        const w = c.problem.init(c.n, eos, c.ndim, c.params)(0, 0, 0);
        const p = eos.hasEnergy ? w.p : eos.pressure(w.rho, 0);
        cs2 = iso ? p / w.rho : eos.soundSpeed(w.rho, p) ** 2;
      } catch {
        cs2 = 0;
      }
      if (soundAtCenter.size > 32) soundAtCenter.clear();
      soundAtCenter.set(key, cs2);
    }
  }
  return cs2 > 0 && Number.isFinite(cs2) ? (Math.PI * cs2) / (16 * c.problem.G * dxf * dxf) : null;
}
const soundAtCenter = new Map<string, number>();

/** What the sinks need of a grid of finest cell dxf: null without sinks. */
export function sinkHost(c: SimConfig, dxf: number, cells: number, blocks: boolean): SinkHost | undefined {
  const stars = c.problem.stars && makeEos(c.eos, c.eosParams).hasEnergy ? c.problem.stars : undefined;
  // Stars without sinks: the sinks' machinery with no sink to make or feed (its threshold out of reach).
  if (!c.problem.sinks) return stars ? { threshold: 3e38, radius: 2.5 * dxf, max: 1, cells, blocks, make: false, light: 0, stars } : undefined;
  const thr = sinkThreshold(c, dxf);
  if (thr === null) return undefined;
  const s = c.problem.sinks!;
  // (The accretion luminosity heats the gas: with an energy equation only.)
  const light = s.luminosity! > 0 && s.starRadius! > 0 && makeEos(c.eos, c.eosParams).hasEnergy ? s.luminosity! / s.starRadius! : 0;
  return { threshold: thr, radius: (s.radiusCells ?? 2.5) * dxf, max: Math.min(4096, s.max ?? 4096), cells, blocks, make: true, light, ...(stars ? { stars } : {}) };
}

/**
 * The run carries a particle set: its problem's particles or sinks, or else a small one for the
 * tools' tracers (the query tool's pin: plans/hybrid-particles.md section 4), wherever particles
 * can live (particlesUnsupported's grids). A tools-only set has no deposit and no sinks: its
 * tracers pull on nothing.
 */
export function particleSetOn(c: SimConfig): boolean {
  if (c.viewOnly || c.problem.quantum) return false;
  if (particlesOn(c)) return true;
  return c.ndim !== 1 && c.problem.geometry !== 'cylindrical' && c.problem.geometry !== 'spherical' && !c.symmetry?.some((s) => s) && !cosmologyOf(c) && !c.problem.shear;
}

/** Particles the tools may place in a run whose problem has none. */
export const TOOL_PARTICLE_CAPACITY = 4096;

/** Light particles live on a Cartesian grid in two or three dimensions, without mirrors or a moving frame of coordinates. */
export function particlesUnsupported(c: SimConfig): string | null {
  if (!particlesOn(c)) return null;
  if (c.ndim === 1) return 'not in one dimension';
  if (c.problem.geometry === 'cylindrical' || c.problem.geometry === 'spherical') return 'on a Cartesian grid only';
  if (c.symmetry?.some((s) => s)) return 'not with mirror symmetry';
  if (cosmologyOf(c)) return 'not with comoving coordinates';
  if (c.problem.shear) return 'not in a shearing box';
  if (c.problem.sinks) {
    if (!isSelfGravity(c.gravity) || c.ndim !== 3) return 'sinks need self-gravity, in 3D';
    if (implicitPressure(c)) return 'sinks: not with implicit pressure';
    if (c.problem.sinks.density === undefined && sinkThreshold(c, c.problem.box / c.n) === null) return 'sinks need a threshold density: the gas at the box\u2019s center has no sound speed to take one from';
  }
  return null;
}

/** The particles a run starts with, and how many it can hold. */
export function initialParticles(c: SimConfig, dx: number): { data: ParticleData | null; capacity: number } {
  // (A run from a snapshot starts from its particles, not the problem's.)
  const saved = c.restart?.particles;
  const data = saved ? { pos: saved.pos, vel: saved.vel, mass: saved.mass, flags: saved.flags } : (c.problem.particles?.(c.params, { box: c.problem.box, ndim: c.ndim, G: c.problem.G, dx }) ?? null);
  const n = data ? data.pos.length / 3 : 0;
  // (A run with no particles of its own holds the tools' few.)
  const own = particlesOn(c) ? (c.problem.particleCapacity ?? DEFAULT_PARTICLE_CAPACITY) : TOOL_PARTICLE_CAPACITY;
  return { data, capacity: Math.max(n, own) };
}

/** Why a fuzzy dark matter run (fdm/fdm_run.ts) cannot go as configured, or null. */
export function quantumUnsupported(c: SimConfig, limits?: GPUSupportedLimits): string | null {
  if (!c.problem.quantum || c.viewOnly) return null;
  const grid = fdmGridIssue(c.n, c.ndim, c.amrLevels, limits);
  if (grid) return grid;
  if ((c.problem.geometry ?? 'cartesian') !== 'cartesian') return 'in Cartesian coordinates only';
  if (c.symmetry?.some(Boolean)) return 'not with mirror symmetry';
  if (c.bcLo.some((b) => b !== PERIODIC) || c.bcHi.some((b) => b !== PERIODIC)) return 'needs periodic boundaries on every face';
  if (c.gravity !== 'periodic' && c.gravity !== 'off') return 'gravity is periodic or off';
  if (c.gext.some((g) => g !== 0)) return 'not with an external gravitational field';
  if (mhdOn(c) || radiationOn(c) || relativistic(c) || implicitPressure(c) || c.reference !== 'off') return 'evolves the wavefunction alone, without gas physics, magnetic fields, radiation or relativity';
  if (cosmologyOf(c) || c.problem.shear || rotating(c) || c.problem.frame) return 'in a non-rotating, non-comoving inertial box only';
  if (speciesGroups(c.problem) > 0 || burnSpec(c)) return 'not with species or nuclear burning';
  if (particlesOn(c) || (c.problem.masses?.(c.params, c.G, c.problem.box / c.n, c.ndim).length ?? 0) > 0 || c.problem.galaxy) return 'not with point masses, particles or a static galaxy potential';
  if (c.problem.bodies?.length || c.problem.moving?.length || c.cutCells) return 'not with obstacles';
  if (c.restart) {
    if (!c.restart.quantum) return 'this saved state has no wavefunction (ShaderousWavefunction)';
    if (c.restart.quantum.length !== 2 * c.n ** 3) {
      const fileN = Math.round(Math.cbrt(c.restart.quantum.length / 2));
      return `saved wavefunction is ${fileN}³, not ${c.n}³: restart at ${fileN}³`;
    }
  }
  return null;
}

export function refusal(c: SimConfig, limits?: GPUSupportedLimits): string | null {
  const why: [string, string | null][] = [
    ['Fuzzy dark matter', quantumUnsupported(c, limits)],
    [`${c.problem.hyper?.dims}-dimensional box`, hyperUnsupported(c)],
    ['Globe', globeUnsupported(c)],
    ['One-dimensional run', c.problem.hyper ? null : oneDimUnsupported(c)],
    ['MHD', mhdOn(c) ? (uniformFieldTooBig(c) ?? mhdUnsupported(c)) : null],
    ['Liquid', c.eos === 'liquid' ? liquidUnsupported(c) : null],
    ['Implicit pressure', implicitPressure(c) ? implicitUnsupported(c) : null],
    ['Reference state', refUnsupported(c)],
    ['Mirror symmetry', symmetryUnsupported(c)],
    ['Comoving coordinates', cosmologyUnsupported(c)],
    ['Shearing box', shearUnsupported(c)],
    ['Axisymmetric run', cylindricalUnsupported(c)],
    ['Spherical run', sphericalUnsupported(c)],
    ['Radiation', radiationUnsupported(c)],
    ['Moving bodies', movingUnsupported(c)],
    ['Partly filled cells', cutUnsupported(c)],
    ['Hydrogen and helium', hheUnsupported(c.eos, c.eosParams, c.problem.composition?.name)],
    ['Particles', particlesUnsupported(c)],
    [generalRelativity(c) ? 'General relativity' : 'Special relativity', relativityUnsupported(c)],
  ];
  const hit = why.find(([, w]) => w);
  return hit ? `${hit[0]}: ${hit[1]}` : null;
}

/**
 * A magnetic field on the uniform grid keeps its faces in textures one texel longer than the
 * grid along x (mhd/mhd.ts), and no side of a 3D texture may pass UNIFORM_TEXTURE: so 1024
 * cells a side at most (a random 1D setup of 2048 cells failed to make its face textures).
 */
export const UNIFORM_FIELD_MAX = UNIFORM_TEXTURE / 2;
function uniformFieldTooBig(c: SimConfig): string | null {
  if (c.amrLevels > 0 || onBlocks(c) || c.n <= UNIFORM_FIELD_MAX) return null;
  return `a magnetic field on the uniform grid takes at most ${UNIFORM_FIELD_MAX} cells a side (its faces need one more texel than a texture holds)${c.ndim === 1 ? '' : ': refine instead'}`;
}

/**
 * Why a 1D run (docs/numerics.md section 30) cannot go as configured, or null. Each module not
 * built for 1D yet says which phase of the plan brings it; some never apply in 1D.
 */
export function oneDimUnsupported(c: SimConfig): string | null {
  if (c.ndim !== 1) return null;
  if (c.problem.shear) return 'a shearing box needs two axes';
  if (c.problem.disk) return 'a disk needs two axes';
  // (An obstacle of a box or a sphere is a solid interval of the row; a mesh has no 1D form.)
  if (c.cutCells) return 'partly filled cells do not apply in 1D: an obstacle fills whole cells of the row';
  if ((c.problem.setup?.parts ?? []).some((p) => (p.kind === 'obstacle' || p.kind === 'inflow' || p.kind === 'region') && p.shape.type === 'mesh')) return 'meshes do not apply in 1D';
  // Magnetic fields and implicit pressure: on the uniform grid (up to UNIFORM_TEXTURE cells),
  // not yet on one-row blocks, whose face and edge passes and sub-block multigrid they need
  // (docs/numerics.md section 30).
  const blocks = onBlocks(c);
  if (c.problem.mhd && blocks) return `magnetic fields in 1D are on the uniform grid only, so far (${UNIFORM_FIELD_MAX} cells at most, no refinement)`;
  // (Comoving coordinates go, with the periodic self-gravity of slabs: lineGravity. An
  // accelerating frame follows point masses, which a 1D run has but at a spherical run's center,
  // and an axisymmetric run has no rotating frame in 2D either.)
  if (c.problem.rotation || c.problem.frame) return 'rotating and accelerating frames do not apply in 1D: no point masses to follow, and no axis to turn about but an axisymmetric run\u2019s, which has none in 2D either';
  if ((implicitPressure(c) || c.eos === 'liquid') && blocks) return 'implicit pressure and the liquid in 1D are on the uniform grid only, so far (2048 cells at most, no refinement)';
  // (Moving obstacles are on the uniform grid only in any dimension: movingUnsupported.)
  if (c.problem.debris) return 'debris tallies follow bodies on orbits, which a 1D run has not';
  // A point mass is a sheet across a Cartesian run and a line along an axisymmetric one: only a
  // spherical run's, at its center, is one (sphericalUnsupported).
  if (c.problem.geometry !== 'spherical' && (c.problem.masses?.(c.params, c.G, c.problem.box / c.n, c.ndim).length ?? 0) > 0) return 'point masses sit only at a spherical run’s center in 1D';
  if ((c.problem.setup?.parts ?? []).some((p) => p.kind === 'star')) return 'stars are not available in 1D';
  return null;
}

/** The gas is special-relativistic (SimConfig.relativity, hydro/sr.wgsl). */
export const relativistic = (c: SimConfig): boolean => c.relativity === 'special' || c.relativity === 'general';
/** The gas moves on a black hole's metric (SimConfig.relativity 'general', gr/metric.wgsl). */
export const generalRelativity = (c: SimConfig): boolean => c.relativity === 'general';
/** The longest step: SimConfig.dtMax, or with a metric evolved beside the gas (metric.together) its fixed step, `courant` cells. */
export const fixedStep = (c: SimConfig): number | undefined => (c.metric?.together ? (c.metric.together.courant * c.problem.box) / c.n : c.dtMax);
/** A run's black hole with its defaults filled in (SimConfig.metric), or null without general relativity. */
export function metricOf(c: SimConfig): { mass: number; spin: number; pos: [number, number, number]; excise: number; outer: number; stored: MetricField | null; lapseFloor: number; evolving: boolean; air: [number, number, number] } | null {
  if (!generalRelativity(c)) return null;
  const m = c.metric ?? { mass: 1 };
  const spin = m.spin ?? 0;
  const pos = m.pos ?? [0, 0, 0];
  // (0.8 of the horizon: hot thin gas falling in, a blast's cavity, broke in the band from 0.6 to
  // 0.8 of it, with the Lorentz factor at its limit and the energy growing without bound: random
  // test seed 61001. Nothing inside the horizon reaches the gas outside.)
  const excise = m.excise ?? 0.8 * horizon({ mass: m.mass, spin });
  const stored = m.stored === 'kerr-schild' ? kerrSchildStored({ mass: m.mass, spin }, Math.max(0.25 * excise, 0.05 * m.mass)) : m.stored ?? null;
  return { mass: m.mass, spin, pos: [pos[0], pos[1], pos[2]], excise, outer: m.outer ?? Infinity, stored, lapseFloor: m.lapseFloor ?? 0, evolving: !!m.evolving && !!stored, air: m.air ? [m.air.rho, m.air.p, m.air.under ?? 100 * m.air.rho] : [0, 0, 0] };
}
/** The hole as the shaders take it: its place from the grid's lower corner. */
const metricSlot = (c: SimConfig) => {
  const m = metricOf(c);
  if (!m) return null;
  const lo = domainLo(c);
  return { mass: m.mass, spin: m.spin, x0: [m.pos[0] - lo[0], m.pos[1] - lo[1], m.pos[2] - lo[2]] as [number, number, number], excise: m.excise, outer: m.outer, stored: !!m.stored, lapseMin: m.lapseFloor, air: m.air, evolving: m.evolving, mirror: c.symmetry ?? [false, false, false] };
};

/**
 * Why a run cannot be special-relativistic as configured, or null (docs/numerics.md section 29): the ideal gas with gamma at most 2, on the uniform grid or blocks, in Cartesian,
 * axisymmetric or spherical coordinates, with obstacles, mirror symmetry, any of the box faces,
 * species and cooling, and with none of the physics that has no
 * relativistic form here yet. Gravity waits for a metric: Newtonian gravity with relativistic
 * gas is not consistent.
 */
export function relativityUnsupported(c: SimConfig): string | null {
  if (!relativistic(c)) return null;
  if (c.eos !== 'ideal') return 'for the ideal gas only, so far';
  if (!(c.eosParams.gamma > 1 && c.eosParams.gamma <= 2)) return 'gamma must be above 1 and at most 2 (the sound speed stays below light)';
  if (c.problem.shear || cosmologyOf(c)) return 'not in a shearing box or comoving coordinates';
  if (isSelfGravity(c.gravity) || uniformField(c).some((v) => v !== 0) || (c.problem.masses?.(c.params, c.G, c.problem.box / c.n, c.ndim) ?? []).length > 0 || c.problem.galaxy) return 'not with gravity of any kind: Newtonian gravity with relativistic gas is not consistent';
  if (radiationOn(c)) return 'not with radiation';
  // With a magnetic field (mhd/rel.wgsl; docs/numerics.md section 31): the uniform
  // Cartesian grid, ideal MHD, HLLE.
  if (c.problem.mhd) {
    if ((c.problem.geometry ?? 'cartesian') !== 'cartesian' && !cylindrical(c)) return 'with a magnetic field: in Cartesian coordinates or axisymmetric (R, z) only, so far';
    if (c.symmetry?.some((v) => v) || c.resistivity > 0 || speciesGroups(c.problem) > 0) return 'with a magnetic field: not with mirror symmetry, resistivity or species, so far';
  }
  if (implicitPressure(c)) return 'with explicit pressure only';
  if (c.reference !== 'off') return 'not with a reference state';
  if (c.viscosity > 0 || conducts(c) || burnSpec(c)) return 'not with viscosity, conduction or burning';
  if (rotationOf(c).some((v) => v !== 0) || c.problem.frame) return 'not in a rotating or accelerating frame';
  if (c.problem.damping || c.driving.accel > 0 || (c.startDamping?.rate ?? 0) > 0) return 'not with damping zones, driving or start-up damping';
  if (c.problem.moving?.length || c.cutCells || particlesOn(c) || c.problem.debris) return 'not with moving obstacles, partly filled cells, particles or debris tallies';
  // On a metric (docs/numerics.md section 31): the uniform 3D Cartesian grid so far.
  if (generalRelativity(c)) {
    const m = metricOf(c)!;
    if (m.stored) {
      // A stored metric (gr/stored.ts): the uniform 3D grid without a field, so far; on refined
      // blocks only one that evolves there too (gr/coupled.ts), every block on one timestep.
      if (c.ndim !== 3 || (c.problem.geometry ?? 'cartesian') !== 'cartesian' || c.problem.mhd) return 'on a stored metric: 3D Cartesian coordinates without a magnetic field, so far';
      if (c.amrLevels > 0 && (!m.evolving || c.timeBins > 0 || c.symmetry?.some((v) => v))) return 'on a stored metric on refined blocks: only a metric that evolves, without per-block timesteps or mirror symmetry, so far';
      if (!(m.mass >= 0) || (m.mass > 0 && !(Math.abs(m.spin) < m.mass))) return 'the mass must not be negative and the spin below it';
      // (Mirror symmetry: the stored metric is mirrored with the gas, gpu/shaders.ts storedSlot. A hole's own metric is not.)
      if (speciesGroups(c.problem) > 0 || (c.symmetry?.some((v) => v) && c.metric?.stored === 'kerr-schild')) return 'not with species, or mirror symmetry about a black hole, so far';
      if (m.mass > 0 && !(m.excise > c.problem.box / c.n)) return 'the excised sphere must be more than a cell in radius';
      if (c.metric?.together && (!m.evolving || !(c.metric.together.courant > 0))) return 'a metric evolved beside the gas: one that evolves, at a fixed step';
      return null;
    }
    if (!(m.mass > 0) || !(Math.abs(m.spin) < m.mass)) return 'the hole\u2019s mass must be positive and its spin below its mass';
    // (Stage 5, without a field: an axisymmetric (R, z) run with the hole on its axis.)
    const rz = c.ndim === 2 && c.problem.geometry === 'cylindrical';
    if (rz && metricOf(c)!.pos[0] !== 0) return 'in (R, z): with the hole on the axis';
    if (!rz && (c.ndim !== 3 || (c.problem.geometry ?? 'cartesian') !== 'cartesian')) return 'in 3D Cartesian coordinates or axisymmetric (R, z) only, so far';
    if (speciesGroups(c.problem) > 0) return 'not with species, so far';
    if (c.symmetry?.some((v) => v)) return 'not with mirror symmetry, so far';
    if (!(m.excise > c.problem.box / c.n)) return 'the excised sphere must be more than a cell in radius';
    // (A box inside the excised sphere: every cell held, nothing to set a step, and the run went to
    // its end in one: random test seed 60064, a torus's box made 0.5 across about a hole of mass 1.)
    const lo = domainLo(c);
    const hi = domainHi(c);
    const far = Math.hypot(...[0, 1, 2].slice(0, c.ndim).map((a) => Math.max(Math.abs(lo[a] - m.pos[a]), Math.abs(hi[a] - m.pos[a]))));
    if (!(far > m.excise + 2 * (c.problem.box / c.n))) return 'the box must reach beyond the hole’s excised sphere (every cell is inside it)';
    // The faces must be open. The slicing's shift crosses every face, so a wall's mirrored ghosts
    // still carry gas through it, and the metric does not repeat across a periodic face: gas piled
    // up at the box's corners until it went non-finite (random test, a uniform field about a hole
    // with walls; seed 61091, a Brio-Wu tube with walls). (The (R, z) axis is a wall of its own.)
    for (let a = 0; a < c.ndim; a++) {
      for (const [side, b] of [['lo', c.bcLo[a]], ['hi', c.bcHi[a]]] as const) {
        if (rz && a === 0 && side === 'lo') continue;
        if (b !== OUTFLOW && b !== OUTFLOW_ONLY) return 'about a black hole, every face of the box must be open (outflow): its metric does not repeat across a periodic face, and its shift carries gas through a wall';
      }
    }
  }
  return null;
}

/** The gas is stored as its deviation from a reference state (SimConfig.reference, hydro/ref_on.wgsl). */
export const refOn = (c: SimConfig): boolean => c.reference !== 'off' && !refUnsupported(c);

/**
 * Why a run cannot store its gas as a deviation from a reference state as configured, or null.
 * The first version (docs/numerics.md section 7): the ideal gas, explicit pressure, on the uniform
 * grid in Cartesian coordinates, with no gravity ('uniform') or a uniform field along one axis
 * with walls or open faces across it ('column'), and none of the physics whose passes read the
 * state as it is (cooling, burning, diffusion, sources, damping, driving, species, radiation, a
 * magnetic field, bodies, point masses, self-gravity, rotating or accelerating frames).
 */
export function refUnsupported(c: SimConfig): string | null {
  if (c.reference === 'off') return null;
  if (c.eos !== 'ideal') return 'for the ideal gas only, so far';
  if (onBlocks(c)) return `on the uniform grid only, so far (${UNIFORM_TEXTURE} cells a side at most)`;
  if (implicitPressure(c)) return 'with explicit pressure only, so far';
  if (c.problem.mhd || radiationOn(c) || (c.problem.species?.length ?? 0) > 0) return 'not with a magnetic field, radiation or species, so far';
  if (c.problem.geometry || c.problem.shear || cosmologyOf(c) || (c.symmetry ?? []).some(Boolean)) return 'in Cartesian coordinates, without mirror symmetry, a shearing box or comoving coordinates';
  if (isSelfGravity(c.gravity) || (c.problem.masses?.(c.params, c.G, c.problem.box / c.n, c.ndim) ?? []).length > 0) return 'not with self-gravity or point masses, so far';
  if (rotationOf(c).some((v) => v !== 0) || c.problem.frame) return 'not in a rotating or accelerating frame';
  if (c.viscosity > 0 || conducts(c) || c.cooling !== 'off' || burnSpec(c)) return 'not with viscosity, conduction, cooling or burning, so far';
  if (c.problem.bodies?.length || c.problem.obstacleDistances || c.problem.moving?.length || c.problem.damping || c.driving.accel > 0 || c.fluff.rho > 0) return 'not with obstacles, damping zones, driving or tenuous-gas limits, so far';
  if ((c.startDamping?.rate ?? 0) > 0) return 'not with start-up damping';
  const g = uniformField(c).slice(0, c.ndim);
  const on = g.filter((v) => v !== 0).length;
  if (c.reference === 'uniform' && on > 0) return 'a uniform reference is for a run without gravity: in a uniform field, take the column';
  if (c.reference === 'column') {
    if (on !== 1) return 'a column needs a uniform field along one axis of the grid';
    const a = g.findIndex((v) => v !== 0);
    if (c.bcLo[a] === 0 || c.bcHi[a] === 0) return 'a column needs walls or open faces across its field, not periodic ones';
    if (gridDims(c)[a] > REF_CELLS) return `a column may have at most ${REF_CELLS} cells along its field`;
  }
  return null;
}

/** Partly filled cells are in force: asked for, with obstacles to cut (hydro/cut.ts). */
export const cutOn = (c: SimConfig): boolean => c.cutCells && !!c.problem.obstacleDistances && !cutUnsupported(c);

/** Why partly filled cells cannot go as configured, or null. The first version: obstacles at rest, the liquid with implicit pressure, the uniform grid. */
export function cutUnsupported(c: SimConfig): string | null {
  if (!c.cutCells) return null;
  if (c.eos !== 'liquid' || !implicitPressure(c)) return 'partly filled cells are for the liquid with implicit pressure, so far';
  if (onBlocks(c)) return `partly filled cells are on the uniform grid only, so far (${UNIFORM_TEXTURE} cells a side at most)`;
  if (c.problem.moving?.length) return 'obstacles must be at rest, so far';
  if (c.problem.mhd || c.problem.geometry || (c.problem.species?.length ?? 0) > 0 || radiationOn(c)) return 'not with a magnetic field, species, radiation or curved coordinates';
  if ((c.symmetry ?? []).some(Boolean) || c.problem.shear || c.problem.cosmology) return 'not with mirror symmetry, a shearing box or comoving coordinates';
  return null;
}

/** Moving bodies with gas and open fractions (plans/wind-tunnel.md 8.1's cheap form): the liquid with implicit pressure. */
export const movingFractions = (c: SimConfig): boolean => !!c.problem.moving?.length && c.eos === 'liquid' && implicitPressure(c);

/**
 * Why a run with moving obstacles (hydro/moving.ts) cannot go as configured, or null. The first
 * version: spheres and boxes on the uniform grid, in Cartesian coordinates, with the gas alone.
 */
export function movingUnsupported(c: SimConfig): string | null {
  const m = c.problem.moving;
  if (!m?.length) return null;
  if (onBlocks(c)) return `moving obstacles are on the uniform grid only, so far (${UNIFORM_TEXTURE} cells a side at most)`;
  if (m.length > MAX_MOVING) return `at most ${MAX_MOVING} obstacles may move`;
  if (m.some((b) => b.shape.type !== 'sphere' && b.shape.type !== 'box')) return 'a moving obstacle must be a sphere or a box, so far';
  if (c.problem.mhd || c.problem.geometry || (c.problem.species?.length ?? 0) > 0 || radiationOn(c)) return 'not with a magnetic field, species, radiation or curved coordinates';
  if ((c.symmetry ?? []).some(Boolean) || c.problem.shear || c.problem.cosmology) return 'not with mirror symmetry, a shearing box or comoving coordinates';
  return null;
}

/**
 * Why a run of the weakly compressible liquid (eos/liquid.wgsl) cannot go as configured, or
 * null. Its pressure takes both signs, which the hydro passes allow for (p_signed) and the MHD
 * passes, the self-gravity closures and comoving coordinates do not.
 */
export function liquidUnsupported(c: SimConfig): string | null {
  if (c.problem.mhd) return 'a magnetic field is not available with the liquid equation of state';
  if (isSelfGravity(c.gravity)) return 'self-gravity is not available with the liquid equation of state';
  if (c.problem.cosmology) return 'comoving coordinates are not available with the liquid equation of state';
  if (!(c.eosParams.liqRho > 0 && c.eosParams.liqC > 0)) return 'the liquid needs a reference density and a sound speed above zero';
  return null;
}

/** The run solves for its pressure each step (SimConfig.pressure). */
export const implicitPressure = (c: SimConfig): boolean => c.pressure === 'implicit';

/**
 * The uniform grid's flux-form gravitational work is charged with the potential a step starts
 * from and corrected after the solve to the mean of the two solves (gravity/correct.wgsl,
 * docs/numerics.md section 14): with the multigrid's self-gravity, the flux form, a gas with an
 * energy, and neither implicit pressure (whose faces take the work) nor comoving coordinates
 * (kick form).
 */
export function energyCorrection(c: SimConfig): boolean {
  const solved = isSelfGravity(c.gravity) && (c.ndim === 3 || (cylindrical(c) && c.ndim === 2)) && !spherical(c);
  return solved && c.gravEnergyFlux && c.eos !== 'barotropic' && !cosmologyOf(c) && !implicitPressure(c);
}
/** The clock's build constants for implicit pressure: a gas with an energy combines its two step limits (hydro/clock.wgsl PSPLIT_GAS). */
export const clockPressure = (c: SimConfig): Record<string, number> => (implicitPressure(c) && eosHasEnergy(c.eos) ? { PSPLIT_GAS: 1 } : {});

/**
 * Why a run cannot take implicit pressure as configured, or null. What is built is the liquid's
 * form (plans/incompressible.md 4.2.1) and the ideal gas's, in Cartesian coordinates, with any of
 * the box faces, obstacles, inflows, viscosity and driving (on blocks, implicitBlocksUnsupported).
 */
export function implicitUnsupported(c: SimConfig): string | null {
  if (c.eos !== 'liquid' && c.eos !== 'ideal') return 'it is built for the liquid and the ideal gas only, so far';
  if (c.problem.geometry === 'cylindrical' || c.problem.geometry === 'spherical') return 'it is not available in axisymmetric or spherical runs';
  // (A uniform field is the pressure passes' own: pressure/correct.wgsl.)
  if (c.problem.masses) {
    // (Their pull kicks the faces, pressure/kick.wgsl. What a sink takes is removed by the
    // explicit scheme's second gravity kick, which this step does not run.)
    if (c.eos === 'liquid') return 'point masses are not available with it for a liquid yet';
    const sinks = c.problem.masses(c.params, c.G, c.problem.box / c.n, c.ndim).some((m) => (m.sinkRadius ?? m.soft ?? 1) > 0);
    if (sinks) return 'point masses that take gas in are not available with it yet (set their sink radius to 0)';
  }
  // (A rotating frame for the liquid: the update gives it the frame's whole kick before the solve, hydro/update.wgsl.)
  if ((c.problem.rotation && c.eos !== 'liquid') || c.problem.shear || c.problem.frame) return 'rotating frames (but for a liquid) and shearing boxes are not available with it';
  if ((c.symmetry ?? []).some(Boolean)) return 'mirror symmetry is not available with it yet';
  // (Species are moved after the correction, and scaled to its density; where they set the
  // equation of state, the pressure passes select each cell's composition from the step's start.
  // Burning would have to know it through the solve as well.)
  if (c.problem.burn) return 'burning is not available with it';
  // (A liquid's damping zone, a wind tunnel's sponge, relaxes the advected state before the solve.)
  if (c.cooling !== 'off' || (c.problem.damping && c.eos !== 'liquid')) return 'cooling, and damping zones for a gas, are not available with it';
  return null;
}

/**
 * Why a run on the block grid cannot take implicit pressure as configured, or null: what the
 * uniform grid's takes (implicitUnsupported), less per-block timesteps (one solve couples every cell at one time: plans/incompressible.md 5.5).
 */
export function implicitBlocksUnsupported(c: SimConfig): string | null {
  if (c.timeBins > 0) return 'per-block timesteps are not available with it: one solve couples every cell at one time';
  return null;
}

export { spherical } from './spherical';

/**
 * Why a spherical (r, theta) run cannot go as configured, or null: hydrodynamics in 2D, on the
 * uniform grid or on blocks (per-block timesteps included), with the monopole of its own gravity
 * and point masses at the origin (docs/numerics.md section 22).
 */
export function sphericalUnsupported(c: SimConfig): string | null {
  if (c.problem.geometry !== 'spherical') return null;
  const s = c.problem.sphere;
  if (!s || !(s.rMin > 0)) return 'a spherical run needs an inner radius above zero';
  // 3D (docs/numerics.md): phi from -pi/2 to pi/2 between reflecting faces, the poles cut
  // out; hydrodynamics, special relativity, species and cooling.
  if (c.ndim === 3) {
    const cut = s.thetaCut ?? 0;
    if (!(cut > 0 && cut < 0.5)) return 'a 3D spherical run leaves out cones about the poles: their half-angle must be above 0 and below about 28 degrees';
    if (isSelfGravity(c.gravity) || uniformField(c).some((g) => g !== 0) || (c.problem.masses?.(c.params, c.G, c.problem.box / c.n, c.ndim) ?? []).length > 0) return 'gravity is not available in 3D spherical runs yet';
    if (radiationOn(c)) return 'radiation is not available in 3D spherical runs yet';
  }
  if (c.problem.mhd) return 'magnetic fields are not available in spherical runs yet';
  if (c.viscosity > 0 || c.conductivity > 0) return 'viscosity and conduction are not available in spherical runs yet';
  for (const m of c.problem.masses?.(c.params, c.G, c.problem.box / c.n, c.ndim) ?? [])
    if (m.pos.some((x) => (x ?? 0) !== 0) || m.vel.some((v) => (v ?? 0) !== 0)) return 'a point mass must sit at the origin, at rest';
  if (c.problem.rotation || c.problem.shear || c.problem.cosmology || c.problem.frame) return 'a spherical run has no rotating or accelerating frame, shear or expansion';
  if ((c.symmetry ?? []).some(Boolean)) return 'mirror symmetry is not available in spherical runs (both poles are in the grid)';
  if (uniformField(c).some((g) => g !== 0)) return 'a uniform field is not available in spherical runs';
  if (c.driving.accel > 0 || (c.problem.damping && !c.problem.damping.spherical)) return 'driving and damping zones are not available in spherical runs';
  if (c.gravity === 'periodic') return 'a spherical run\u2019s self-gravity is its monopole (isolated), not periodic';
  if (c.problem.debris) return 'debris tallies are not available in spherical runs';
  if (c.problem.burn) return 'burning is not available in spherical runs';
  if ((c.problem.setup?.parts ?? []).some((p) => p.kind === 'star')) return 'stars are not settled in spherical runs yet';
  if (c.bcLo[0] === PERIODIC || c.bcHi[0] === PERIODIC) return 'the radial faces of a spherical run cannot be periodic';
  if (c.problem.sphere?.log && c.n & (c.n - 1)) return 'a spherical run needs a power-of-two grid';
  return null;
}

export { TIME_BINS_AUTO } from './setup/compile';

/** The run's background expansion (Problem.cosmology), or null. */
export function cosmologyOf(c: SimConfig): Cosmology | null {
  return c.problem.cosmology ?? null;
}

/**
 * Equations of state that iterate, solve or read a table to convert the conserved state, so
 * that converting each cell once a step (stored primitives) saves much more arithmetic than its
 * texture traffic costs. Measured on an A100 (paper/research/performance-unity.md): a 3D white
 * dwarf's step 3.0 to 3.1 times faster with Helmholtz and 1.35 to 1.46 times with the degenerate
 * gas, an ANEOS planet's 2.7 to 3.9 times; with the ideal gas 1 to 3 percent faster, and 3 to 5
 * percent slower on an RTX 3080, so the closed-form ones are left out.
 */
const COSTLY_EOS: readonly EosKind[] = ['gas_radiation', 'degenerate', 'ionizing', 'helmholtz', 'hhe', 'aneos'];

/**
 * Whether a uniform-grid run stores its primitives once a step (hydro/prim_load_on.wgsl):
 * SimConfig.storedPrims, or by default where the equation of state is costly. Never on blocks
 * (they store theirs anyway, amr/assemble.wgsl), with a field (the MHD passes have their own
 * loads) or in comoving coordinates (the scale factor moves on between the rates pass, which
 * stores them, and the predictor).
 */
export function primStored(c: SimConfig): boolean {
  if (onBlocks(c) || c.problem.mhd || cosmologyOf(c) || refOn(c)) return false;
  return c.storedPrims ?? COSTLY_EOS.includes(c.eos);
}

/**
 * Why a run in comoving coordinates cannot go as configured, or null. A periodic box of gas
 * with or without self-gravity, magnetic field (ideal) and viscosity, on a uniform grid or on
 * blocks that share one timestep (docs/numerics.md section 22).
 */
export function cosmologyUnsupported(c: SimConfig): string | null {
  if (!cosmologyOf(c)) return null;
  if (c.problem.masses) return 'point masses and sinks are not available in comoving coordinates';
  if (![...c.bcLo, ...c.bcHi].every((b) => b === PERIODIC)) return 'comoving coordinates need a periodic box';
  if (c.gravity !== 'off' && c.gravity !== 'periodic') return 'comoving coordinates take periodic self-gravity or none';
  if (uniformField(c).some((g) => g !== 0)) return 'a uniform field is not available in comoving coordinates';
  if (c.eos === 'helmholtz' || c.eos === 'hhe' || c.eos === 'aneos') return 'the tabulated equations of state are not available in comoving coordinates';
  if (c.conductivity > 0) return 'conduction is not available in comoving coordinates';
  if (c.problem.mhd && c.resistivity > 0) return 'resistivity is not available in comoving coordinates yet';
  if (c.amrLevels > 0 && c.timeBins > 0) return 'per-block timesteps are not available in comoving coordinates (each block would expand by its own a)';
  if (rotating(c) || c.problem.shear) return 'a rotating frame is not available in comoving coordinates';
  if (c.driving.accel > 0 || c.problem.damping) return 'driving and damping zones are not available in comoving coordinates';
  return null;
}

/**
 * Why a shearing box cannot go as configured, or null. The first version: hydrodynamics on a
 * uniform grid, periodic along y (and z), without self-gravity (docs/numerics.md section 22).
 */
export function shearUnsupported(c: SimConfig): string | null {
  const s = c.problem.shear;
  if (!s) return null;
  if (onBlocks(c)) return `the block grid is not available for a shearing box (a block\u2019s neighbors across the boundary change with time), so neither refinement nor more than ${UNIFORM_TEXTURE} cells a side`;
  if (c.problem.mhd && (c.resistivity > 0 || c.viscosity > 0)) return 'resistivity and viscosity are not available in a magnetized shearing box yet';
  if (c.bcLo[0] !== PERIODIC || c.bcHi[0] !== PERIODIC || c.bcLo[1] !== PERIODIC || c.bcHi[1] !== PERIODIC) return 'a shearing box is periodic along x (with the shear) and y';
  if (c.ndim === 3 && !s.stratified && (c.bcLo[2] !== PERIODIC || c.bcHi[2] !== PERIODIC)) return 'an unstratified shearing box is periodic along z';
  if (isSelfGravity(c.gravity) || c.problem.masses) return 'self-gravity and point masses are not available in a shearing box';
  if (c.problem.rotation || cosmologyOf(c)) return 'a shearing box has its own rotation and no expansion';
  if (c.viscosity > 0 || c.conductivity > 0) return 'viscosity and conduction are not available in a shearing box yet';
  if ((c.symmetry ?? []).some(Boolean)) return 'mirror symmetry is not available in a shearing box';
  return null;
}

/** The shearing box's offset of its x faces along y at `time` (Part D), or 0. */
export function shearOffset(c: SimConfig, time: number): number {
  const s = c.problem.shear;
  if (!s) return 0;
  const L = c.problem.box;
  const d = (s.q * s.omega * L * time) % L;
  return d < 0 ? d + L : d;
}

/** How many axes are mirrored: the computed part is 2^-k of the whole configuration. */
export const mirrors = (c: SimConfig): number => (c.symmetry ?? []).filter(Boolean).length;

/**
 * Why a run with mirror symmetry cannot go as configured, or null. What the mirrors would get
 * wrong is refused rather than run: anything that is not itself symmetric under them.
 */
export function symmetryUnsupported(c: SimConfig): string | null {
  const sym = c.symmetry ?? [false, false, false];
  if (!sym.some(Boolean)) return null;
  const axes = [0, 1, 2].filter((a) => sym[a]);
  const name = (a: number) => 'xyz'[a];
  for (const a of axes) {
    if (c.bcHi[a] === PERIODIC) return `the upper ${name(a)} face is periodic, which a plane of symmetry at the lower one cannot be`;
    if (uniformField(c)[a] !== 0) return `the uniform field has a part along ${name(a)}, across a plane of symmetry`;
  }
  if (c.gravity === 'periodic') return 'periodic self-gravity needs a periodic box';
  if (c.problem.mhd && !c.problem.symmetry?.mhd) return 'the magnetic field is not symmetric under the mirrors';
  if (c.driving.accel > 0) return 'turbulence driving is not symmetric under the mirrors';
  const w = rotationOf(c);
  for (const a of axes)
    for (let b = 0; b < 3; b++) if (b !== a && w[b] !== 0) return `a frame turning about an axis other than ${name(a)} is not symmetric under the ${name(a)} mirror`;
  for (const m of c.problem.masses?.(c.params, c.G, c.problem.box / c.n, c.ndim) ?? [])
    for (const a of axes) if ((m.pos[a] ?? 0) !== 0 || (m.vel[a] ?? 0) !== 0) return `a point mass lies or moves off the ${name(a)} plane of symmetry`;
  // Stars, as many as there are, each on every plane (settling holds their centers there).
  const parts = c.problem.setup?.parts ?? [];
  for (const s of parts.filter((p) => p.kind === 'star')) for (const a of axes) if (((s as { pos?: number[] }).pos?.[a] ?? 0) !== 0) return `a star lies off the ${name(a)} plane of symmetry`;
  // An orbit places its bodies in the plane z = 0, apart along x and y.
  for (const o of parts.filter((p) => p.kind === 'orbit')) {
    if (sym[0] || sym[1]) return 'an orbit places its bodies off the x and y planes of symmetry (mirror z alone)';
    if (((o as { incl?: number }).incl ?? 0) !== 0) return 'a tilted orbit takes its bodies off the z plane of symmetry';
  }
  return null;
}

/**
 * The uniform gravitational acceleration on the gas: the preset's own, plus the constant field
 * of strength G pointing down (-y in 2D, -z in 3D) when gravity is 'constant'.
 */
export function uniformField(c: SimConfig): [number, number, number] {
  const g = [...c.gext] as [number, number, number];
  // (Down: -z in 3D, -y in 2D, -x in 1D.)
  if (c.gravity === 'constant') g[c.ndim - 1] -= c.G;
  return g;
}

/** The run's burning of fuel to ash (burn/burn.ts), from the preset and its parameters, or null. */
export const burnSpec = (c: SimConfig): AnyBurnSpec | null => c.problem.burn?.(c.params) ?? null;

/** The modules the hydro shaders are assembled with. */
export function hydroSlots(c: SimConfig): Record<string, string> {
  return {
    // Comoving coordinates: the module behind wrappers that convert to proper densities.
    eos: cosmologyOf(c) ? comovingEosSlot(c.eos, shaderFiles) : EOS_MODULES[c.eos],
    // With implicit pressure the flux is advection's alone (hydro/riemann/advect.wgsl), and the
    // predictor takes the last solve's pressure gradient (hydro/predictor.wgsl).
    // (Special relativity takes its own: HLLC, Mignone & Bodo's, for both HLLC choices, and HLLE for HLL.)
    riemann: implicitPressure(c) ? 'hydro/riemann/advect.wgsl' : relativistic(c) ? (c.riemann === 'hll' ? 'hydro/riemann/sr_hlle.wgsl' : generalRelativity(c) ? 'hydro/riemann/gr_hllc.wgsl' : 'hydro/riemann/sr_hllc.wgsl') : `hydro/riemann/${c.riemann}.wgsl`,
    // Special-relativistic gas (hydro/sr.wgsl), or Newtonian.
    // (On a hole's metric too: gr/metric.wgsl, and then HLLE alone.)
    relativity: relativitySlot(relativistic(c), metricSlot(c), !!c.problem.mhd),
    // (PSPLIT_CENTER: the time-centered step of pressure/theta.wgsl, on the uniform grid and on blocks.)
    psplit: `const PSPLIT = ${implicitPressure(c)};\nconst PSPLIT_LAG = ${implicitPressure(c)};\nconst PSPLIT_CENTER = ${implicitPressure(c)};\n`,
    psplit_grad: implicitPressure(c) ? 'pressure/predict_on.wgsl' : 'pressure/predict_off.wgsl',
    // A gas with an energy: the update keeps the face velocities that carried its fluxes.
    psplit_store: implicitPressure(c) && eosHasEnergy(c.eos) ? 'pressure/store_on.wgsl' : 'pressure/store_off.wgsl',
    limiter: `hydro/limiters/${c.limiter}.wgsl`,
    cooling: COOLING_MODULES[c.cooling],
    // Which diffusive fluxes are compiled in (hydro/diffusion.wgsl); their strengths are in P.diff.
    diffusion: `const VISCOSITY = ${c.viscosity > 0};\nconst CONDUCTION = ${conducts(c)};\nconst RESISTIVITY = ${resists(c)};\n`,
    // The preset's damping zone (hydro/damping.wgsl), or none.
    damping: c.problem.damping?.wgsl ?? NO_DAMPING,
    // Whether the update records face mass fluxes for the species pass (species/species.ts) and
    // the radiation's advection (radiation/advect.wgsl).
    species: speciesSlot(speciesGroups(c.problem) + (radiationOn(c) ? 1 : 0)),
    // Radiation's push on the timestep (radiation/rate_on.wgsl), and the opacity law.
    rad_rate: radiationOn(c) ? 'radiation/rate_on.wgsl' : 'radiation/rate_off.wgsl',
    // With a field too, its energy for the radiation's commit (radiation/field_on.wgsl).
    rad_field: radiationOn(c) && mhdOn(c) ? 'radiation/field_on.wgsl' : 'radiation/field_off.wgsl',
    // (MHD's block assembly takes the radiation's push from a binding of its own: amr/amr_sim.ts.)
    mhd_rad_rate: 'radiation/rate_off.wgsl',
    opacity: OPACITY_MODULES[c.opacity],
    // One composition everywhere, or the species' own in every cell (species/mixture.ts).
    comp: problemCompSlot(c.problem, c.eosParams.gamma, speciesGroups(c.problem)),
    // Whether the update tallies the gas leaving the box by its orbital energy (debris/debris.ts).
    debris: debrisSlot(c),
    // Forces of a non-inertial frame that depend on the velocity (gravity/frame_off.wgsl): a
    // rotating frame's Coriolis force, or the expansion drag of comoving coordinates.
    frame: cosmologyOf(c) ? 'gravity/frame_cosmo.wgsl' : coriolisByFlux(c) ? 'gravity/frame_flux.wgsl' : rotating(c) ? 'gravity/frame_rot.wgsl' : 'gravity/frame_off.wgsl',
    // A galaxy's static potential (gravity/galaxy.wgsl), compiled in only for a run that has one.
    galaxy: c.problem.galaxy ? 'gravity/galaxy.wgsl' : 'gravity/galaxy_off.wgsl',
    // A spherical run (hydro/common.wgsl spherical()), and a shearing box (shear_on()).
    geometry: `const SPHERICAL = ${spherical(c)};\nconst SHEAR_BOX = ${!!c.problem.shear};\n`,
    // Forces on bodies (hydro/forces.ts): the passes that write each cell's wall forces.
    ...wallSlots(forcesOn(c)),
    // Moving bodies (hydro/moving.ts): walls that move, on the uniform grid.
    moving: movingFlags(onBlocks(c) ? [] : (c.problem.moving ?? []), movingFractions(c)),
    // Partly filled cells (hydro/cut.ts), on the uniform grid.
    cut: cutSlot(cutOn(c)),
    // A gas stored as its deviation from a reference state (hydro/ref_on.wgsl), or as it is.
    refdev: refOn(c) ? 'hydro/ref_on.wgsl' : 'hydro/ref_off.wgsl',
    // Stored primitives on the uniform grid (primStored): the rates pass writes them, load_q reads them.
    ...(primStored(c) ? { prim_load: 'hydro/prim_load_on.wgsl', prim_store: 'hydro/prim_store_on.wgsl' } : {}),
  };
}

/**
 * A rotating frame (Problem.rotation) as Params.rot holds it: the angular velocity, and 1 for
 * the centrifugal force. In 2D only the part along z can turn the plane into itself.
 */
export function rotationOf(c: SimConfig): [number, number, number, number] {
  // A shearing box turns about z: the Coriolis force alone, its tidal force taking the place of
  // the centrifugal one (gravity/rot.wgsl).
  if (c.problem.shear) return [0, 0, c.problem.shear.omega, 0];
  const r = c.problem.rotation?.(c.params, c.ndim);
  if (!r) return [0, 0, 0, 0];
  const w: [number, number, number] = c.ndim === 1 ? [0, 0, 0] : c.ndim === 2 ? [0, 0, r.omega[2]] : [...r.omega];
  if (w.every((x) => x === 0)) return [0, 0, 0, 0];
  // A binary's frame, at the Omega its settled stars orbit at (SimConfig.orbitOmega, or a snapshot's).
  const settled = c.orbitOmega ?? c.restart?.orbitOmega;
  if (settled !== undefined && w[2] !== 0) w[2] = settled;
  return [...w, r.centrifugal === false ? 0 : 1];
}

/** The run is in a rotating frame. */
export const rotating = (c: SimConfig): boolean => rotationOf(c).some((x) => x !== 0);

/**
 * The Coriolis force comes from the step's mass fluxes (gravity/frame_flux.wgsl), which keeps the
 * angular momentum, in place of a turn of each cell's momentum (gravity/frame_rot.wgsl): in a
 * frame with the centrifugal force, on Cartesian cells. Without that force (an f-plane, a
 * shearing box) there is no angular momentum to keep, and the turn is exact. MHD, implicit
 * pressure, cut cells and a gas stored as its deviation from a reference keep the turn too.
 */
export const coriolisByFlux = (c: SimConfig): boolean =>
  rotationOf(c)[3] === 1 && !mhdOn(c) && !implicitPressure(c) && !relativistic(c) && !cylindrical(c) && !spherical(c) && !refOn(c) && !cutOn(c);

const NO_DAMPING = 'const DAMPING = false;\nfn damping_target(x: vec3<f32>, t: f32) -> DampTarget { return DampTarget(0.0, 1.0, vec3<f32>(0.0), 1.0); }\n';

/** Thermal conduction is on: it needs a coefficient and an equation of state with an energy. */
export const conducts = (c: SimConfig): boolean => c.conductivity > 0 && eosHasEnergy(c.eos);

/** Which diffusive fluxes the shaders must be built with: a change here means rebuilding them. */
export const diffusionKey = (c: SimConfig): string => `${c.viscosity > 0}/${conducts(c)}/${resists(c)}`;

/** Resistivity is on: it needs a coefficient and a magnetic field. */
export const resists = (c: SimConfig): boolean => c.resistivity > 0 && !!c.problem.mhd;

export const MAX_MASSES = 32;
/** Floats per mass in the Masses block (gravity/bh.wgsl). */
export const MASS_STRIDE = 40;
/** Floats before the first mass in the Masses block: the frame's acceleration, and a followed frame's state (frameTrack). */
export const MASS_HEADER = 16;
/** Floats in the Masses block: its header, then MASS_STRIDE per mass. */
export const MASS_FLOATS = MASS_HEADER + MASS_STRIDE * MAX_MASSES;

/**
 * A rotating frame that follows a binary (Problem.rotation track): its state as the Masses
 * block's header holds it after the frame's acceleration (gravity/bh.wgsl Masses.track and
 * track2): the angular velocity now, its rate of change, the one it started at, and its phase
 * (1, then 2 once the axis it keeps is taken, before the first step; for a frame released after
 * a merger 3, then 4, then 5 once at rest); that axis, as the cosine and sine of twice its angle,
 * the density below which gas is not counted, and for a released frame how much the mass still
 * looks like a binary (gravity/bh_kick.wgsl follow_binary). From a snapshot, as it was: a frame
 * saved before it was released is released from there on, and one saved released carries on
 * releasing even if the setup no longer asks. Eight zeros when the frame does not follow one.
 */
export function frameTrack(c: SimConfig, _masses?: readonly Required<PointMass>[]): number[] {
  const r = c.problem.rotation?.(c.params, c.ndim);
  const w0 = rotationOf(c)[2];
  if (!r?.track || w0 === 0) return [0, 0, 0, 0, 0, 0, 0, 0];
  const saved = c.restart?.frame;
  if (saved?.length === 8) {
    const f = [...saved];
    // Saved following the axis, now to be released: from the next step, with e taken afresh.
    if (r.track.release && (f[3] === 1 || f[3] === 2)) {
      f[3] += 2;
      f[7] = -1;
    }
    return f;
  }
  // (The axis it keeps is taken on the GPU before the first step: 1, or 3, in the fourth until then.)
  return [w0, 0, w0, r.track.release ? 3 : 1, 0, 0, Math.min(r.track.rhoMin, 3e38), 0];
}

/** Channels of a followed frame's sums over the gas (gravity/frame_cell.wgsl). */
export const FRAME_SUMS = 23;

/** The point-mass kick's frame sums where the frame follows no binary: zeros it never reads. */
export function frameZeros(d: GPUDevice): GPUBuffer {
  return d.createBuffer({ label: 'no binary frame', size: FRAME_SUMS * 4, usage: GPUBufferUsage.STORAGE });
}

/** Where Params.rot.z (the rotating frame's angular velocity about z) lies. */
export const PARAM_ROT_Z_BYTE = (100 + 2) * 4;
/** Where a followed frame's angular velocity lies in the Masses block (frameTrack). */
export const MASS_TRACK_BYTE = 4 * 4;
/** The frame follows a binary: its angular velocity is the GPU's own, copied into the params. */
export const followsBinary = (c: SimConfig): boolean => !!c.problem.rotation?.(c.params, c.ndim)?.track && rotationOf(c)[2] !== 0;

/**
 * The point masses a run starts with: the preset's, with what a snapshot recorded laid over
 * them. `dx` is the cell size (the coarsest level's on an adaptive mesh).
 */
export function initialMasses(c: SimConfig, dx: number): Required<PointMass>[] {
  const base = c.problem.masses?.(c.params, c.G, dx, c.ndim) ?? [];
  const saved = c.restart?.masses ?? [];
  const out = base.map((m, i) => completeMass({ ...m, ...saved[i] }, dx));
  // Masses placed by hand before the snapshot was taken come back whole.
  for (const m of saved.slice(base.length)) {
    if (m.gm !== undefined && m.pos && m.vel) out.push(completeMass(m as PointMass, dx));
  }
  return out.slice(0, MAX_MASSES);
}

/** A point mass with its defaults filled in: softening of two cells, a sink of that radius. */
export function completeMass(q: PointMass, dx: number): Required<PointMass> {
  const soft = q.soft ?? 2 * dx;
  return {
    gm: q.gm, pos: q.pos, vel: q.vel, soft, sinkRadius: q.sinkRadius ?? soft, sinkRate: q.sinkRate ?? 1,
    accreted: q.accreted ?? 0, accretedMomentum: q.accretedMomentum ?? [0, 0, 0], accretedSpin: q.accretedSpin ?? [0, 0, 0],
    massless: q.massless ?? false, fixed: q.fixed ?? false, onOrbit: q.onOrbit ?? false,
    // (Held, or on an orbit, nothing moves it: the gas no more than anything else.)
    withGas: !!q.withGas && !q.fixed && !q.onOrbit, relGas: !!q.withGas && !!q.relGas && !q.fixed && !q.onOrbit,
  };
}

/**
 * Write the softening and sink radii of the preset's point masses, and their flags (from its
 * current parameters), into the Masses block, leaving their positions, velocities and masses as
 * the run has them.
 */
export function writeMassRadii(d: GPUDevice, bh: GPUBuffer, c: SimConfig, dx: number, count: number) {
  const base = (c.problem.masses?.(c.params, c.G, dx, c.ndim) ?? []).slice(0, count);
  base.forEach((q, i) => {
    const m = completeMass(q, dx);
    const at = 4 * MASS_HEADER + 4 * MASS_STRIDE * i;
    d.queue.writeBuffer(bh, at + 28, new Float32Array([m.soft]));
    d.queue.writeBuffer(bh, at + 44, new Float32Array([m.sinkRadius]));
    // Whether it is held on its orbit can change mid-run too.
    d.queue.writeBuffer(bh, at + 60, new Float32Array([massFlags(m)]));
  });
}

/**
 * Keep only the point masses whose bits are set in `mask`, closing up the list
 * (gravity/bh_remove.wgsl); returns the pass's pipeline, compiled here when `pipe` is not given:
 * at once (a few lines), since the masses' places among the run's change as the caller returns.
 * The pass is queued behind whatever steps are in flight.
 */
export function dropMasses(d: GPUDevice, bh: GPUBuffer, mask: number, pipe?: GPUComputePipeline): GPUComputePipeline {
  const keep = d.createBuffer({ size: 16, usage: GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST });
  d.queue.writeBuffer(keep, 0, new Uint32Array([mask >>> 0, 0, 0, 0]));
  pipe ??= d.createComputePipeline({
    label: 'point mass removal',
    layout: 'auto',
    compute: { module: d.createShaderModule({ code: assemble('gravity/bh_remove.wgsl') }), entryPoint: 'main' },
  });
  const enc = d.createCommandEncoder();
  const pass = enc.beginComputePass({ label: 'point mass removal' });
  pass.setPipeline(pipe);
  pass.setBindGroup(0, bindGroup(d, pipe, { 0: bh, 1: keep }));
  pass.dispatchWorkgroups(1);
  pass.end();
  d.queue.submit([enc.finish()]);
  keep.destroy();
  return pipe;
}

/**
 * Hold a tracer (a massless point mass, not on an orbit) where it is, or let it go to move as
 * the forces on it take it, or (`withGas`) as the gas carries it. Held, it is also brought to
 * rest: let go again, it starts from rest. Let go with the gas, it starts at the gas's velocity.
 */
export function writeTracerFixed(d: GPUDevice, bh: GPUBuffer, index: number, fixed: boolean, withGas = false) {
  const at = 4 * MASS_HEADER + 4 * MASS_STRIDE * index;
  const m = { massless: true, fixed, onOrbit: false, withGas: withGas && !fixed, relGas: true } as Required<PointMass>;
  d.queue.writeBuffer(bh, at + 60, new Float32Array([massFlags(m)]));
  if (fixed || m.withGas) {
    // The velocity and its Kahan compensation (packMasses). With the gas: its velocity relative
    // to the gas, which the next kick adds (gravity/bh_kick.wgsl).
    d.queue.writeBuffer(bh, at + 16, new Float32Array([0, 0, 0]));
    d.queue.writeBuffer(bh, at + 112, new Float32Array([0, 0, 0]));
  }
}

/** A mass's flags as the Masses block holds them (gravity/bh.wgsl). */
const massFlags = (m: Required<PointMass>): number =>
  (m.massless ? 1 : 0) + (m.fixed ? 2 : 0) + (m.onOrbit ? 4 : 0) + (m.withGas ? 8 : 0) + (m.withGas && m.relGas ? 32 : 0);

/** Pack the Masses block, with a followed frame's state (frameTrack). The layout must match the struct in gravity/bh.wgsl. */
export function packMasses(list: Required<PointMass>[], track?: readonly number[]): Float32Array<ArrayBuffer> {
  const f = new Float32Array(MASS_FLOATS);
  if (track) f.set(track, 4);
  // A value summed with Kahan compensation goes in as its float32 rounding, with the
  // compensation set to what that rounding added, so that nothing is lost in the round trip.
  const c = (v: number) => Math.fround(v) - v;
  list.forEach((m, i) =>
    f.set(
      [
        ...m.pos, m.gm, ...m.vel, m.soft, 0, 0, 0, m.sinkRadius, m.sinkRate, m.accreted, 0, massFlags(m), ...m.accretedMomentum, 0, ...m.accretedSpin, 0,
        c(m.gm), c(m.accreted), 0, 0, ...m.vel.map(c), 0, ...m.accretedMomentum.map(c), 0, ...m.accretedSpin.map(c), 0,
      ],
      MASS_HEADER + MASS_STRIDE * i,
    ),
  );
  return f;
}

/** The point masses in a Masses block read back from the GPU. */
export function unpackMasses(f: Float32Array, count: number): Required<PointMass>[] {
  const out: Required<PointMass>[] = [];
  for (let i = 0; i < count; i++) {
    const o = MASS_HEADER + MASS_STRIDE * i;
    // Kahan-summed values, less their compensation (gravity/bh.wgsl), in double precision.
    const v3 = (at: number, c: number) => [f[at] - f[c], f[at + 1] - f[c + 1], f[at + 2] - f[c + 2]];
    out.push({
      gm: f[o + 3] - f[o + 24], pos: [f[o], f[o + 1], f[o + 2]], vel: v3(o + 4, o + 28), soft: f[o + 7], sinkRadius: f[o + 11], sinkRate: f[o + 12],
      accreted: f[o + 13] - f[o + 25], accretedMomentum: v3(o + 16, o + 32), accretedSpin: v3(o + 20, o + 36),
      massless: (f[o + 15] & 1) !== 0, fixed: (f[o + 15] & 2) !== 0, onOrbit: (f[o + 15] & 4) !== 0,
      withGas: (f[o + 15] & 8) !== 0, relGas: (f[o + 15] & 32) !== 0,
    });
  }
  return out;
}

/** The query tool's tracers: placed, held or let go, taken out, read (particles/particles.ts ParticleSet, or src/hyper/tools.ts). */
export interface ToolTracers {
  addTool(pos: readonly number[]): Promise<number>;
  setToolFixed(slot: number, fixed: boolean, withGas?: boolean): void;
  removeTool(slot: number): void;
  readSlot(slot: number): Promise<{ pos: number[]; vel: number[]; mass: number; flags: number; past?: number[] } | null>;
}

/** One application of an editing brush (edit/brush_core.wgsl). */
export interface BrushOp {
  /**
   * `eos-out` and `eos-in` act on every cell: see switchEos in ui/app.ts and edit/brush_core.wgsl.
   * `field` and `pull` change the magnetic field (edit/field_brush_core.wgsl): scale it by
   * exp(amount) at full weight, or carry it by `vel` (fractions of the box). `storm` and `dye` are a
   * globe's (sphere/brush.wgsl): a vortex in balance, its strongest wind `amount` at `radius` from
   * its center, counterclockwise where positive, and dye in the layer.
   */
  kind: 'mass' | 'velocity' | 'temperature' | 'obstacle' | 'eos-out' | 'eos-in' | 'star' | 'field' | 'pull' | 'storm' | 'dye';
  /** center and radius, in fractions of the box */
  pos: [number, number, number];
  radius: number;
  /** 0: hard edge; 1: falls off all the way from the center */
  softness: number;
  /**
   * mass: density added at the center (negative removes); temperature: log of the factor;
   * obstacle: positive makes the cells solid, negative turns them back into gas;
   * star: central density; field: log of the factor on the field; pull: the grip, the share of
   * the drag the field at the brush's center moves by (below 1)
   */
  amount: number;
  /** velocity tool: the velocity to set; star: its velocity; pull: the drag, in fractions of the box */
  vel: [number, number, number];
  /** mass tool: new gas brings no momentum (otherwise it arrives with the local velocity) */
  atRest?: boolean;
  /** obstacle tool: the outline, drawn on the screen and cut through the box along the line of sight */
  outline?: Outline;
  /** star: see starBrush() */
  star?: StarProfile;
}

/** Whether a brush changes the magnetic field (edit/field_brush_core.wgsl) rather than the gas. */
export const isFieldBrush = (b: BrushOp): boolean => b.kind === 'field' || b.kind === 'pull';

/** Most substeps one pull is cut into: a frame's drag the tool allows needs about 20. */
const MAX_PULL_SUBSTEPS = 64;

/**
 * A field brush as the passes apply it, and how many times: a pull is cut into substeps that
 * move the field by at most half a cell of the finest level (`n` across the box), as the upwind
 * induction step it is needs (edit/field_brush_core.wgsl); the strength brush is one step.
 */
export function fieldBrushSteps(op: BrushOp, n: number): { op: BrushOp; steps: number } {
  if (op.kind !== 'pull') return { op, steps: 1 };
  const move = Math.min(Math.max(op.amount, 0), 0.95) * Math.hypot(...op.vel) * n;
  const steps = Math.min(MAX_PULL_SUBSTEPS, Math.max(1, Math.ceil(move / 0.5)));
  return { op: { ...op, vel: op.vel.map((v) => v / steps) as [number, number, number] }, steps };
}

/** A polytrope for the star brush: p = K rho^gamma, and rho / rho_c at evenly spaced r / R from 0 to 1. */
export interface StarProfile {
  K: number;
  gamma: number;
  table: Float32Array;
}

/** Entries of StarProfile.table: as STAR_TABLE in edit/brush_core.wgsl. */
export const STAR_TABLE = 64;

/**
 * The star brush for an n polytrope of central density `rhoc` and radius `radius` (in units
 * of the box, which is `box` across), at `pos` (in fractions of the box) moving at `vel`.
 */
export function starBrush(n: number, rhoc: number, radius: number, box: number, G: number, pos: [number, number, number], vel: [number, number, number]): BrushOp {
  const poly = laneEmdenCached(n);
  const table = new Float32Array(STAR_TABLE);
  for (let i = 0; i < STAR_TABLE - 1; i++) table[i] = Math.pow(poly.theta(i / (STAR_TABLE - 1)), n);
  return {
    kind: 'star', pos, radius, softness: 0, amount: rhoc, vel,
    star: { K: polytropeK(poly, rhoc, radius * box, G), gamma: 1 + 1 / n, table },
  };
}

export interface Outline {
  /**
   * Takes a point of the box (in fractions of it, with a 1 appended) to homogeneous screen
   * coordinates, the units the outline is given in. Column-major, 16 numbers.
   */
  matrix: number[];
  /** an ellipse: center and half-axes ... */
  ellipse?: [number, number, number, number];
  /** ... or a polygon: x, y of each vertex, at most MAX_OUTLINE_VERTICES of them */
  polygon?: number[];
}

/** Whether a point of the box (in fractions of it) lies behind an outline: as in edit/brush_core.wgsl. */
export function outlineContains(o: Outline, x: number, y: number, z: number): boolean {
  const m = o.matrix;
  const w = m[3] * x + m[7] * y + m[11] * z + m[15];
  if (w <= 0) return false;
  const sx = (m[0] * x + m[4] * y + m[8] * z + m[12]) / w;
  const sy = (m[1] * x + m[5] * y + m[9] * z + m[13]) / w;
  if (o.ellipse) {
    const [cx, cy, hx, hy] = o.ellipse;
    return ((sx - cx) / hx) ** 2 + ((sy - cy) / hy) ** 2 <= 1;
  }
  const p = o.polygon ?? [];
  let inside = false;
  for (let i = 0, j = p.length - 2; i < p.length; j = i, i += 2) {
    if (p[i + 1] > sy !== p[j + 1] > sy && sx < ((p[j] - p[i]) * (sy - p[i + 1])) / (p[j + 1] - p[i + 1]) + p[i]) inside = !inside;
  }
  return inside;
}

/** A source or sink of gas (hydro/sources.wgsl). */
export interface SourceSpec {
  /** center and radius, in fractions of the box */
  pos: [number, number, number];
  radius: number;
  softness: number;
  /** velocity of the gas a source adds; zero for one that spreads evenly */
  vel: [number, number, number];
  /** a source: density added per unit time at its center */
  rate: number;
  /** a sink: fraction of the gas removed per unit time at its center (0 for a source) */
  decay: number;
  /**
   * The point mass it rides, by its place among the run's: the source is then where that mass
   * is, and the gas it adds moves as the mass does (`pos` and `vel` are not used).
   */
  carrier?: number;
}

export const MAX_SOURCES = 256;
/** Bins of the box the sources are sorted into (hydro/sources.wgsl), and the 32-bit words of each bin's mask. */
export const SOURCE_BINS = 512;
export const SOURCE_BIN_WORDS = MAX_SOURCES / 32;
export const SOURCE_BYTES = 16 + 48 * MAX_SOURCES + 4 * SOURCE_BINS * SOURCE_BIN_WORDS;

/** Bins along x, y and z: 8^3 in 3D, 16^2 in 2D, 512 in 1D. */
export function sourceBinDims(ndim: number): [number, number, number] {
  return ndim === 3 ? [8, 8, 8] : ndim === 2 ? [16, 16, 1] : [SOURCE_BINS, 1, 1];
}

/**
 * Which sources can reach the cells of each bin, as a mask of SOURCE_BIN_WORDS words per bin:
 * a cell's update tests only those (hydro/sources.wgsl), in the same order as before, so the
 * result is the same. The test is a box around each ball, padded for float32 rounding and
 * wrapped across every face (a source is put in a bin it cannot reach, never left out of one it
 * can). A source that rides a point mass may be anywhere when the update runs: it is in every bin.
 */
export function binSources(list: SourceSpec[], ndim: number): Uint32Array {
  const nb = sourceBinDims(ndim);
  const out = new Uint32Array(SOURCE_BINS * SOURCE_BIN_WORDS);
  list.slice(0, MAX_SOURCES).forEach((q, i) => {
    const word = i >> 5;
    const bit = (1 << (i & 31)) >>> 0;
    const r = q.radius * (1 + 1e-4) + 1e-4;
    const span = nb.map((n, a) => {
      if (q.carrier !== undefined || n === 1 || 2 * r * n + 2 >= n) return Array.from({ length: n }, (_, b) => b);
      const lo = Math.floor((q.pos[a] - r) * n);
      const hi = Math.floor((q.pos[a] + r) * n);
      const bins = new Set<number>();
      for (let b = lo; b <= hi; b++) bins.add(((b % n) + n) % n);
      return [...bins];
    });
    for (const z of span[2]) for (const y of span[1]) for (const x of span[0]) out[((z * nb[1] + y) * nb[0] + x) * SOURCE_BIN_WORDS + word] |= bit;
  });
  return out;
}

/** Pack the Sources block. The layout must match the struct in hydro/sources.wgsl. */
export function packSources(list: SourceSpec[], ndim = 3): ArrayBuffer {
  const buf = new ArrayBuffer(SOURCE_BYTES);
  const f = new Float32Array(buf);
  const u = new Uint32Array(buf);
  const use = list.slice(0, MAX_SOURCES);
  u[0] = use.length;
  u.set(sourceBinDims(ndim), 1);
  use.forEach((q, i) => f.set([...q.pos, q.radius, ...q.vel, q.softness, q.rate, q.decay, (q.carrier ?? -1) + 1, 0], 4 + 12 * i));
  u.set(binSources(use, ndim), 4 + 12 * MAX_SOURCES);
  return buf;
}

export const MAX_OUTLINE_VERTICES = 32;
export const BRUSH_BYTES = 384;

/** Pack the Brush block. The layout must match the struct in edit/brush_core.wgsl. */
export function packBrush(b: BrushOp): ArrayBuffer {
  const buf = new ArrayBuffer(BRUSH_BYTES);
  const f = new Float32Array(buf);
  f.set([...b.pos, b.radius, ...b.vel, b.softness], 0);
  const u = new Uint32Array(buf);
  u[8] = ['mass', 'velocity', 'temperature', 'obstacle', 'eos-out', 'eos-in', 'star', 'field', 'pull'].indexOf(b.kind);
  f[9] = b.amount;
  u[10] = b.atRest ? 1 : 0;
  if (b.outline) {
    const poly = (b.outline.polygon ?? []).slice(0, 2 * MAX_OUTLINE_VERTICES);
    u[11] = poly.length / 2;
    f.set(b.outline.matrix, 12);
    f.set(b.outline.ellipse ?? [0, 0, 1, 1], 28);
    f.set(poly, 32);
  }
  if (b.star) {
    f.set([b.star.K, b.star.gamma], 28);
    f.set(b.star.table.subarray(0, STAR_TABLE), 32);
  }
  return buf;
}

/** Channels of the diagnostics reduction (DIAG_OPS). */
const DIAG_CHANNELS = 28;
/** Number of floats the diagnostics readback holds: clock (4), reduction, the Masses block. */
/** Floats and bytes of the clock (hydro/common.wgsl Clock). */
export const CLOCK_FLOATS = 11;
export const CLOCK_BYTES = 4 * CLOCK_FLOATS;
/** The clock's hold (Clock.hold): where it sits, in bytes. */
export const CLOCK_HOLD_BYTE = 40;

/**
 * The clock as a run starts it, at `time` after `steps` steps: (dt, t, Kahan compensation,
 * steps), then the scale factor at t three times and the expansion rate (Part C; 1, 1, 1, 0
 * without comoving coordinates), then the shearing box's offset and its compensation, then the
 * hold of an adaptive mesh's refinement check (amr/flag_hold.wgsl), off.
 */
export function clockState(c: SimConfig, time = 0, steps = 0): Float32Array<ArrayBuffer> {
  const k = cosmologyOf(c);
  const a = k ? scaleFactor(k, time) : 1;
  const shear = shearOffset(c, time);
  return new Float32Array([0, time, 0, steps, a, a, a, k ? hubble(k, a) : 0, shear, 0, 0]);
}

/** Then the forces on bodies (hydro/forces.ts), where a run has any, then the Layzer-Irvine integral's buffer (comoving runs). */
export const DIAG_FLOATS = CLOCK_FLOATS + DIAG_CHANNELS + MASS_FLOATS + FORCE_CHANNELS + LI_FLOATS;
/** Where the forces on bodies start in a diagnostics readback, in floats. */
export const FORCE_FLOAT = CLOCK_FLOATS + DIAG_CHANNELS + MASS_FLOATS;
/** Where the Layzer-Irvine integral's buffer starts in a diagnostics readback, in floats (gravity/layzer_irvine.ts). */
export const LI_FLOAT = FORCE_FLOAT + FORCE_CHANNELS;

const forceRefs = new WeakMap<object, { key: string; ref: ForceRef | undefined }>();
/** The run's force reference (Problem.forceRef), for its grid and parameters: worked out once per problem, grid and parameters. */
function forceRefOf(c: SimConfig): ForceRef | undefined {
  const r = c.problem.forceRef;
  if (typeof r !== 'function') return r;
  const key = `${c.ndim}/${c.n}/${JSON.stringify(c.params ?? {})}`;
  const got = forceRefs.get(c.problem);
  if (got?.key === key) return got.ref;
  const ref = r(c.ndim, c.n, c.params);
  forceRefs.set(c.problem, { key, ref });
  return ref;
}

/** The forces on a run's bodies from a diagnostics readback, into `d`. */
export function withForces(d: Diagnostics, a: Float32Array, c: SimConfig): Diagnostics {
  if (forcesOn(c)) d.bodies = bodyForcesFrom(a.subarray(FORCE_FLOAT), c.problem.bodies!, forceRefOf(c));
  return d;
}

/** Burning's heating rate texture where a run does not burn: one texel of nothing. */
export function noHeat(d: GPUDevice): GPUTexture {
  return d.createTexture({ label: 'no nuclear heating', size: [1, 1, 1], dimension: '3d', format: 'r32float', usage: GPUTextureUsage.TEXTURE_BINDING });
}

/** Where Params.cosmo.w (the state's scale factor, read by cosmo_a3 in hydro/common.wgsl) lies. */
export const PARAM_SCALE_BYTE = (108 + 3) * 4;

/**
 * Comoving coordinates: copy the scale factor at the end of the last step (clock.a1) into
 * Params.cosmo.w, so that passes without the clock (the timestep's rates, the diagnostics, the
 * display) convert the equation of state at the state's own a. Encoded between passes.
 */
export function syncScale(enc: GPUCommandEncoder, c: SimConfig, clock: GPUBuffer, params: GPUBuffer, bh?: GPUBuffer): void {
  if (cosmologyOf(c)) enc.copyBufferToBuffer(clock, 6 * 4, params, PARAM_SCALE_BYTE, 4);
  // A galaxy's spiral: the time its ramp is at, the clock's (gravity/galaxy.wgsl P.gal[3].w).
  if (c.problem.galaxy?.spiral) enc.copyBufferToBuffer(clock, 4, params, PARAM_GAL_TIME_BYTE, 4);
  // A frame that follows a binary: its angular velocity as the point masses' pass last set it
  // (gravity/bh_kick.wgsl follow_binary), into Params.rot.z.
  if (bh && followsBinary(c)) enc.copyBufferToBuffer(bh, MASS_TRACK_BYTE, params, PARAM_ROT_Z_BYTE, 4);
}

/** Comoving coordinates: the state's scale factor from the clock (where the last step ended, a1). */
export function withScale(d: Diagnostics, clock: Float32Array): Diagnostics {
  d.scale = clock[6];
  d.redshift = 1 / clock[6] - 1;
  return d;
}

/** Decode a diagnostics readback: [clock (CLOCK_FLOATS), reduction channels, the Masses block]. */
export function diagnosticsFrom(a: Float32Array, nMasses: number): Diagnostics {
  const r = a.subarray(CLOCK_FLOATS);
  const masses = unpackMasses(a.subarray(CLOCK_FLOATS + DIAG_CHANNELS), nMasses);
  const ranges: [number, number][] = [];
  for (let i = 0; i < 5; i++) ranges.push([r[10 + 2 * i], r[11 + 2 * i]]);
  return {
    t: a[1] + a[0],
    dt: a[0],
    steps: a[3] + (a[0] > 0 ? 1 : 0),
    held: a[10] !== 0,
    mass: r[0],
    momentum: [r[1], r[2], r[3]],
    eKin: r[4],
    eInt: r[5],
    eGrav: r[6],
    eTot: r[4] + r[5] + r[6],
    maxMach: r[7],
    floored: r[8],
    jeansUnresolved: r[9],
    nuclearHeating: r[23],
    com: [r[20] / r[0], r[21] / r[0], r[22] / r[0]],
    perturber: masses.length ? (masses[0].pos as [number, number, number]) : null,
    masses,
    ranges,
    ...frameOf(a.subarray(CLOCK_FLOATS + DIAG_CHANNELS)),
  };
}

/**
 * A followed frame's angular velocity and its rate of change, from a Masses block, if it follows
 * a binary; for one released after a merger, how much the mass still looks like a binary and
 * whether the frame has come to rest (frameTrack).
 */
function frameOf(bh: Float32Array): Pick<Diagnostics, 'frame'> {
  if (!(bh[7] >= 1)) return {};
  const frame: NonNullable<Diagnostics['frame']> = { omega: bh[4], omegaDot: bh[5], omega0: bh[6] };
  if (bh[7] >= 3) frame.release = { binaryLike: bh[11] >= 0 ? bh[11] : null, atRest: bh[7] >= 5 };
  if (bh[3] !== 0) frame.balance = bh[3];
  return { frame };
}

/**
 * Diagnostics of a run with mirror symmetry, for the whole configuration: the grid holds one
 * 2^k-th of it. Extensive totals (mass, energies, burning's heating, the field's energy) are
 * times 2^k; momentum and the center of mass are zero along the mirrored axes and times 2^k
 * (momentum) or unchanged (center) along the others. Cell counts stay the grid's.
 */
export function unfoldDiagnostics(d: Diagnostics, symmetry: readonly boolean[] | undefined, axisymmetric = false): Diagnostics {
  // An axisymmetric run's rings have no net radial or azimuthal momentum, and their center of
  // mass is on the axis: what is left is along z (code y).
  if (axisymmetric) {
    d.momentum = [0, d.momentum[1], 0];
    d.com = [0, d.com[1], 0];
  }
  d.symmetry = [0, 1, 2].map((a) => !!symmetry?.[a]) as [boolean, boolean, boolean];
  const k = d.symmetry.filter(Boolean).length;
  if (!k) return d;
  const f = 2 ** k;
  d.mass *= f;
  d.eKin *= f;
  d.eInt *= f;
  d.eGrav *= f;
  d.eTot *= f;
  d.nuclearHeating *= f;
  d.momentum = d.momentum.map((p, a) => (d.symmetry![a] ? 0 : p * f)) as [number, number, number];
  d.com = d.com.map((x, a) => (d.symmetry![a] ? 0 : x)) as [number, number, number];
  if (d.magnetic) d.magnetic.eMag *= f;
  return d;
}

/** Where P.gal[3].w, the time a galaxy's spiral's ramp is at, lies in the Params block. */
const PARAM_GAL_TIME_BYTE = 4 * (140 + 15);

/** Size of the Params uniform block (hydro/common.wgsl). */
export const PARAM_BYTES = 640 + 16 * REF_CELLS;

/** Pack the Params block. The layout must match the struct in hydro/common.wgsl. */
export function packParams(
  c: SimConfig,
  x: { dims: number[]; rect?: boolean; dx: number; rhoMean: number; selfGravity: boolean; masses: number; amr?: number[]; refine?: number[]; solids?: boolean; sources?: boolean; scale?: number; vref?: number; pref?: number; gravCorrection?: boolean; ref?: RefState | null },
): ArrayBuffer {
  const buf = new ArrayBuffer(PARAM_BYTES);
  const u = new Uint32Array(buf);
  const f = new Float32Array(buf);
  u.set([...c.bcLo, 0], 0);
  u.set([...c.bcHi, 0], 4);
  f.set(eosConstants1(c.eos, c.eosParams), 8);
  // The fourth: 1 on a rectangular uniform grid (gridDims; hydro/common.wgsl grid_n).
  u.set([...x.dims, x.rect ? 1 : 0], 12);
  // 2D quantities are per unit length along z, 1D ones per unit area across x.
  f.set([x.dx ** c.ndim, c.ndim, ...(x.refine ?? [0, 0])], 16);
  f.set([...uniformField(c), 0], 20);
  // Point masses: how many, whether the frame follows the gas, whether there are any, and
  // whether they are all the field texture holds (no Poisson potential).
  f.set([x.masses, c.problem.frame === 'gas' ? 1 : c.problem.frame === 'masses' ? 2 : 0, x.masses > 0 ? 1 : 0, x.selfGravity ? 0 : 1], 24);
  const fl = c.fluff;
  f.set(fl.rho > 0 ? [fl.rho, fl.u > 0 ? fl.u : 1e30, fl.v > 0 ? fl.v : 1e30] : [0, 0, 0], 28);
  f[31] = c.problem.mhd && (fl.va ?? 0) > 0 ? fl.va! : 0;
  u.set(x.amr ?? [0, 0, 0, 0], 32);
  // The potential of point masses alone is not periodic: its ghosts are extrapolated.
  // (Flux-form gravitational work, bit 0, is off in comoving coordinates: it charges the energy
  // with the potential's differences, while the kick takes the proper field grad(phi) / a, so
  // there the two disagreed by a factor a, and in cold gas E - KE was that disagreement. The kick
  // form adds the kinetic energy the kick adds, exactly.)
  // Bit 3, the well-balanced reconstruction (hydro/q.wgsl), only where there is a potential to
  // balance against: with none every potential step is zero, the reconstruction is the plain one
  // bit for bit, and computing the steps was wasted work (a 3D Sedov step took 1.66 ms with them
  // and 1.32 without, a 2D Kelvin-Helmholtz step 0.28 and 0.23, on an RTX 3080). Point masses
  // placed during a run turn it on with the next write of this block.
  const potential = c.gravity !== 'off' || x.masses > 0 || rotationOf(c)[3] !== 0 || !!c.problem.shear || !!c.problem.galaxy || uniformField(c).some((g) => g !== 0);
  const wb = c.wellBalanced && eosHasEnergy(c.eos) && !cosmologyOf(c) && potential;
  // (Bit 7, the density along the adiabat, not for special-relativistic gas: its scheme is the
  // plain reconstruction of the float64 reference, reference/sr_hydro.ts.)
  u.set([c.n, x.selfGravity || x.masses > 0 ? 1 : 0, c.gravity === 'isolated' || !x.selfGravity || spherical(c) ? 1 : 0, (c.gravEnergyFlux && !cosmologyOf(c) ? 1 : 0) | (x.solids ? 2 : 0) | (x.sources ? 4 : 0) | (wb ? 8 : 0) | (c.problem.refineMasses && c.amrLevels > 0 ? 16 : 0) | (c.problem.mhd ? 32 : 0) | (x.gravCorrection ? 64 : 0) | (c.isentropicRecon && c.eos === 'ideal' && !relativistic(c) ? 128 : 0)], 36);
  f.set(
    [
      x.dx,
      c.cfl,
      c.G,
      x.rhoMean,
      c.rhoFloor,
      // A liquid's pressure takes both signs: a negative floor says so (hydro/common.wgsl p_signed).
      c.eos === 'liquid' ? -1e30 : c.pFloor,
      c.etaDual,
      Math.min(Number.isFinite(c.tEnd) ? c.tEnd : 1e30, c.tStop ?? 1e30),
      fixedStep(c) ?? 1e30,
      c.shockThresh,
      c.jeansFloor ? (c.jeansCells / 4) ** 2 : 0, // scales the 4-cell floor pressure
      c.problem.box,
    ],
    40,
  );
  f.set(packCooling(c.cooling, c.coolParams), 52);
  f.set([Math.max(0, c.viscosity), Math.max(0, c.conductivity), Math.max(0, c.dampRadius), Math.max(0, c.dampRate)], 56);
  f.set([Math.max(0, c.refineRho), Math.max(0, c.refineDense), c.tFrame ?? 1e30, 0], 60);
  f.set(eosConstants2(c.eos, c.eosParams), 64);
  // (The second: one over the acoustic steps a step may span with implicit pressure, hydro/rates.wgsl.)
  // (The third: the speed a liquid's velocity refinement indicator measures ripples against, amr/flag.wgsl.
  // The fourth: the reference pressure of a gas's implicit solve, pressure/source_gas.wgsl.)
  f.set([resists(c) ? c.resistivity : 0, implicitPressure(c) ? 1 / Math.max(c.acousticCfl, 1) : 0, x.vref ?? 0, x.pref ?? 0], 68);
  FACE_KEYS.forEach((k, i) => f.set([...c.wallVelocity[k], 0], 72 + 4 * i));
  f.set([...domainLo(c), 0], 96);
  f.set(rotationOf(c), 100);
  // The fourth: a mask of the mirrored axes halved on a rectangular grid (src/domain.ts
  // gridDims), for the block grid's fractions (amr/grid.wgsl cube_scale).
  const gd = gridDims(c);
  const halved = [0, 1, 2].reduce((m, a) => m | (gd[a] * 2 === c.n ? 1 << a : 0), 0);
  u.set([...[0, 1, 2].map((a) => (a === 0 && cylindrical(c) ? 2 : c.symmetry?.[a] ? 1 : 0)), halved], 104);
  const k = cosmologyOf(c);
  // The fourth is the scale factor of the state (cosmo_a3, hydro/common.wgsl): the CPU's latest
  // here, and the clock's own copied in by syncScale after every step.
  f.set(k ? [k.omegaM, omegaK(k), k.omegaL, x.scale ?? k.aStart] : [0, 0, 0, 0], 108);
  const sh = c.problem.shear;
  f.set(sh ? [sh.omega, sh.q, sh.stratified ? 1 : 0, 1] : [0, 0, 0, 0], 112);
  f.set(sphParams(c), 116);
  // Radiation (radiation/radiation.ts): P.rad, P.rad2, and the opacity law's constants P.kap.
  f.set(packRadiation(c), 124);
  f.set(packOpacity(c.opacity, c.opacityParams), 132);
  // Start-up damping (hydro/damping.wgsl P.calm): off unless both its rate and its time are positive.
  const sd = c.startDamping;
  f.set(sd && sd.rate > 0 && sd.time > 0 ? [sd.rate, sd.time, 0, 0] : [0, 0, 0, 0], 136);
  // A galaxy's static potential (gravity/galaxy.wgsl P.gal), or zeros.
  f.set(packGalaxy(c.problem.galaxy), 140);
  // The reference state the gas is stored as its deviation from (hydro/refstate.ts), or none.
  packReference(f, 156, x.ref ?? null);
  return buf;
}

// Channel layout of the diagnostics reduction (hydro/diagnostics.wgsl).
export const DIAG_OPS = [SUM, SUM, SUM, SUM, SUM, SUM, SUM, MAX, SUM, SUM, MIN, MAX, MIN, MAX, MIN, MAX, MIN, MAX, MIN, MAX, SUM, SUM, SUM, SUM, SUM, SUM, SUM, SUM];

export interface Diagnostics {
  /** Black holes in vacuum (SimConfig.spacetime): the metric's tallies (gr/metric_run.ts), its horizons without their shapes. The gas's tallies are then all zero. */
  spacetime?: Omit<MetricTallies, 'horizons'> & { horizons: { center: [number, number, number]; mass: number; spin: number; common: boolean }[] };
  t: number;
  dt: number;
  steps: number;
  /** The clock is held for an adaptive mesh's refinement check (amr/flag_hold.wgsl): dt = 0 is no stop. */
  held?: boolean;
  mass: number;
  momentum: [number, number, number];
  /** A box of more than three dimensions (Problem.hyper): the momentum along the axes past z. */
  momentumExtra?: number[];
  /** A globe (Problem.globe): the angular momentum about its axis, the enstrophy of its absolute vorticity, the fastest wind, and the vorticities' ranges. */
  globe?: { angularMomentum: number; enstrophy: number; maxWind: number; vorticity: [number, number]; potentialVorticity: [number, number]; /** Air in many layers: the ranges of the ground's pressure (1000 hPa) and the temperature (K). */ air?: { ground: [number, number]; temperature: [number, number] } };
  /** The same: the volume-weighted rms Mach number. */
  machRms?: number;
  eKin: number;
  eInt: number;
  eGrav: number;
  eTot: number;
  maxMach: number;
  floored: number;
  jeansUnresolved: number;
  /** burning: the energy it released per unit time over the last step, summed over the gas (0 without) */
  nuclearHeating: number;
  /** center of mass of the gas, relative to the box center */
  com: [number, number, number];
  /** position of the first point mass relative to the box center, if there is one */
  perturber: [number, number, number] | null;
  /** the point masses as they are now */
  masses: Required<PointMass>[];
  /**
   * A rotating frame that follows a binary: its angular velocity about z now, its rate of change,
   * and where it started; released after a merger, how much the mass still looks like a binary
   * (smoothed, 1 for two points, 0 for a body symmetric about z; null until taken) and whether
   * the frame has come to rest
   */
  /** balance: while the start-up damping holds the stars, the Omega their pull asks for (gravity/bh_kick.wgsl balance_omega2) */
  frame?: { omega: number; omegaDot: number; omega0: number; balance?: number; release?: { binaryLike: number | null; atRest: boolean } };
  /**
   * The mirrored axes (SimConfig.symmetry): the totals above are then those of the whole
   * configuration, of which the grid holds one 2^k-th (unfoldDiagnostics).
   */
  symmetry?: [boolean, boolean, boolean];
  /**
   * Obstacles of the setup (Problem.bodies): the force and torque the gas exerts on each, as
   * the last step's wall faces carried it (hydro/forces.ts), and its coefficients with a reference.
   */
  bodies?: BodyForce[];
  /** Comoving coordinates: the scale factor of the state, and its redshift 1 / a - 1. */
  scale?: number;
  redshift?: number;
  /**
   * Comoving coordinates: the Layzer-Irvine check (gravity/layzer_irvine.ts). energy is K + U + W
   * now (eKin + eInt + eGrav), start what it was where the integral was started (at aStart),
   * integral the time integral since of H (2K + W + 3P), and residual energy + integral - start,
   * which the equations keep at zero; relative is the residual over K + U + |W| now.
   */
  layzerIrvine?: { energy: number; start: number; integral: number; residual: number; relative: number; aStart: number };
  /** [min, max] per renderable field, in FIELDS order */
  ranges: [number, number][];
  /**
   * With a magnetic field: its energy, which eTot includes and
   * eInt then does not, and the largest |div B| dx relative to the largest |B|.
   */
  magnetic?: MagDiagnostics;
  /**
   * Around a black hole (SimConfig.metric): what goes in through the horizon per unit time, summed
   * over a shell two cells thick just outside it (MagDiagnostics.hole describes each; without a
   * magnetic field the flux and phi are 0).
   */
  hole?: NonNullable<MagDiagnostics['hole']>;
  /** With radiation transport: its totals, luminosity and warnings (radiation/passes.ts). */
  radiation?: RadDiagnostics;
  /** With light particles: their totals (particles/particles.ts). */
  particles?: ParticleTotals;
}

export interface RestartState {
  time: number;
  steps: number;
  masses?: Required<PointMass>[];
  /** a rotating frame that follows a binary: its state (frameTrack) */
  frame?: number[];
  /** the angular velocity of a binary's orbit, as its settling found it (SimConfig.orbitOmega) */
  orbitOmega?: number;
}

/**
 * The configuration a simulation writes its uniforms from: `c` with the angular velocity its
 * settling found for a binary's orbit (SimConfig.orbitOmega), which the page's own copy of the
 * configuration, set on the simulation again whenever a control changes, does not carry.
 */
export function orbitConfig(c: SimConfig, orbitOmega: number | undefined): SimConfig {
  return orbitOmega === undefined ? c : { ...c, orbitOmega };
}

/**
 * After a settling: the angular velocity its binary's orbit was found at, if the run's frame is
 * the one turning with that binary (it turned at `omega0`, the settling's Omega to begin with).
 */
export function settledOrbit(c: SimConfig, set: Settling, omega0: number | undefined): number | undefined {
  if (!set.binary?.orbit || omega0 === undefined || set.binary.omega === omega0) return undefined;
  const w = rotationOf(c)[2];
  return Math.abs(w - omega0) <= 1e-6 * Math.abs(omega0) ? set.binary.omega : undefined;
}

/** Read the clock and the point masses back, for a snapshot. */
export async function readRestart(d: GPUDevice, clock: GPUBuffer, bh: GPUBuffer, nMasses: number): Promise<RestartState> {
  const f = new Float32Array(await readBack(d, CLOCK_BYTES + MASS_FLOATS * 4, (enc, buf) => {
    enc.copyBufferToBuffer(clock, 0, buf, 0, CLOCK_BYTES);
    enc.copyBufferToBuffer(bh, 0, buf, CLOCK_BYTES, MASS_FLOATS * 4);
  }));
  // The clock holds the start of the step last taken and its dt, banked as the next step
  // begins: the state is at their sum, as diagnosticsFrom has it.
  const block = f.subarray(CLOCK_FLOATS);
  return { time: f[1] + f[0], steps: f[3] + (f[0] > 0 ? 1 : 0), masses: nMasses ? unpackMasses(block, nMasses) : undefined, ...(block[7] >= 1 ? { frame: Array.from(block.subarray(4, 12)) } : {}) };
}

/**
 * Reads the point masses back without ever waiting on the GPU, for drawing them every frame:
 * a call made while the last one is still in flight returns null.
 */
export class MassReader {
  private buf: GPUBuffer;
  private busy = false;
  constructor(private device: GPUDevice, private bh: GPUBuffer) {
    this.buf = device.createBuffer({ size: MASS_FLOATS * 4, usage: GPUBufferUsage.COPY_DST | GPUBufferUsage.MAP_READ });
  }
  async read(count: number): Promise<Required<PointMass>[] | null> {
    if (this.busy || count === 0) return null;
    this.busy = true;
    const enc = this.device.createCommandEncoder();
    enc.copyBufferToBuffer(this.bh, 0, this.buf, 0, MASS_FLOATS * 4);
    this.device.queue.submit([enc.finish()]);
    try {
      await this.buf.mapAsync(GPUMapMode.READ);
      const f = new Float32Array(this.buf.getMappedRange().slice(0));
      this.buf.unmap();
      return unpackMasses(f, count);
    } finally {
      this.busy = false;
    }
  }
}

type TogetherTallies = { ham: number; mom: number; lapseMin: number; finite: boolean; ham0: number; horizon: { mass: number; shape: Float64Array; center?: [number, number, number] } | null; horizonAt: number; guess: Float64Array | null };

/** What the uniform grid (Sim) and the adaptive mesh (amr/amr_sim.ts) do alike on the host: their shared buffers, point masses, sources, settling, diagnostics' readback and stream packs. */
export abstract class GridSim extends SimBase {
  /** Called after the uniform block is written (Simulation.onParams). */
  onParams?: () => void;
  /** The damping zone's probe for the query readout, made on first use. */
  protected dampProbe?: Promise<DampProbe>;
  readonly device: GPUDevice;
  cfg: SimConfig;
  /** (finest) cells along the longest axis */
  readonly n: number;

  /** state[parity] = [U1, U2]; `cur` is the parity holding the current state */
  state: GPUTexture[][] = [];
  /** half-step predicted primitives and per-cell flags (hydro/predict.wgsl) */
  pred: GPUTexture[] = [];
  /**
   * Stored primitives. On the uniform grid (primStored, hydro/prim_load_on.wgsl): what load_q
   * returns for each cell of the current state, written by the rates pass for the predictor and
   * the update; empty when off.
   */
  prim: GPUTexture[] = [];
  /** Burning: each cell's heating rate over the last step (r32float; one texel without burning). */
  heat!: GPUTexture;
  /** gravitational acceleration and half-step potential (gravity/field.wgsl) */
  gfield!: GPUTexture;
  cur = 0;
  /**
   * Species (species/species.ts): rho X in groups of four stacked along z (on the mesh in atlases
   * laid out like the state's), ping-pong with their own parity `speciesCur` (the state's can
   * return to where it was within a step). Empty without species.
   */
  species: GPUTexture[] = [];
  speciesCur = 0;
  readonly speciesGroups: number;
  /**
   * Where the species set the equation of state (species/mixture.ts): each species' share of
   * the four composition moments, and the moments of every cell, which the species pass writes
   * with rho X and the hydro passes read. Null and absent for a uniform composition.
   */
  get compCoeffs(): Moments[] | null {
    return problemCoefficients(this.cfg.problem, this.cfg.eosParams.gamma);
  }
  protected comp?: GPUTexture;
  /** The composition moments for a pass that reads them (binding 27), if they vary. */
  protected get compIn(): Record<number, GPUTextureView> {
    return this.comp ? { 27: this.comp.createView() } : {};
  }
  /** mass fractions half a step ahead (hydro/species_predict.wgsl) */
  protected speciesHalf?: GPUTexture;
  /** the face mass fluxes the update records */
  protected massFlux?: GPUBuffer;
  /** With implicit pressure: the species pass scaling to the corrected state's density (parity p). */
  protected gSpeciesFinal: GPUBindGroup[][] = [];
  /** Nuclear burning (burn/burn.ts, burn/network.ts), after the species pass; none without. */
  protected burn?: Burner;
  /** A stored metric's textures (gr/stored.ts). */
  storedMetric?: StoredMetricTextures;
  rhoMean = 0;

  protected params: GPUBuffer;
  protected clock: GPUBuffer;
  protected clockPreview: GPUBuffer;
  protected gClockPreview!: GPUBindGroup;
  protected pClock!: GPUComputePipeline;
  /** The clock for previewDt: leaves the driving alone (hydro/clock.wgsl ADVANCE_DRIVE). */
  protected pClockPreview!: GPUComputePipeline;
  protected pCorrect!: GPUComputePipeline;
  protected gCorrect: GPUBindGroup[] = [];
  protected gClock!: GPUBindGroup;
  protected redDt!: Reducer;
  protected redDiag!: Reducer;
  /** Comoving coordinates: the Layzer-Irvine integral, taken after every step (gravity/layzer_irvine.ts). */
  protected li?: LayzerIrvine;
  /** Forces on bodies (hydro/forces.ts), where the run has any. */
  walls?: WallForces;
  protected nMasses = 0;
  /** how many of them the preset (or a snapshot) brought, rather than addMass() */
  protected nOwnMasses = 0;
  /** a spherical run: the G M of its point masses, all at the origin (gravity/sph_monopole.wgsl) */
  protected centralGM = 0;
  /** A rotating frame that follows a binary: the gas's sums it keeps its axis by (gravity/frame_cell.wgsl) */
  protected redFrame?: Reducer;
  protected frameZeros?: GPUBuffer;
  /** the point masses (gravity/bh.wgsl) */
  protected bh: GPUBuffer;
  /** Light particles (particles/particles.ts), if the run has any. */
  particles?: ParticleSet;
  protected staging: GPUBuffer;
  protected brush: GPUBuffer;
  protected pBrush!: GPUComputePipeline;
  protected gBrush: GPUBindGroup[] = [];
  /** the grid holds solid or fixed cells, so the passes must look for them */
  protected solids = false;
  protected sources: GPUBuffer;
  protected nSources = 0;
  /** debris energies (debris/debris.ts), if the problem asks for them, and their census pass */
  protected debrisBuf?: DebrisBuffers;
  protected pCensus?: GPUComputePipeline;

  abstract mhd?: { diagnostics(parity: number): Promise<MagDiagnostics>; encodeMagnetic(pass: GPUComputePassEncoder, parity: number): void; destroy(): void };
  abstract rad?: { readonly cur: number; diagnostics(parity: number): Promise<Diagnostics['radiation'] | null>; destroy(): void };
  abstract prs?: { destroy(): void };
  abstract together?: { readonly t: number; readonly steps: number; readonly metric: { norms(): Promise<{ ham: number; mom: number; alphaMin: number; finite: boolean }>; destroy(): void } };

  /** `dx0`: the (coarsest) cell size. */
  protected constructor(gpu: Gpu, cfg: SimConfig, readonly dx0: number) {
    super();
    const d = (this.device = gpu.device);
    this.cfg = cfg;
    this.n = cfg.n;
    this.speciesGroups = speciesGroups(cfg.problem);
    // Before any pass is bound: the driving buffer is shared, bound where a pass declares it.
    writeDrive(d, cfg.driving, cfg.ndim, cfg.problem.box);
    const storage = GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_SRC | GPUBufferUsage.COPY_DST;
    const uniform = GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST;
    this.params = d.createBuffer({ size: PARAM_BYTES, usage: uniform });
    this.clock = d.createBuffer({ size: CLOCK_BYTES, usage: storage });
    this.clockPreview = d.createBuffer({ size: CLOCK_BYTES, usage: storage });
    this.bh = d.createBuffer({ size: MASS_FLOATS * 4, usage: storage });
    this.brush = d.createBuffer({ size: BRUSH_BYTES, usage: uniform });
    this.sources = d.createBuffer({ size: SOURCE_BYTES, usage: uniform });
    this.staging = d.createBuffer({ size: DIAG_FLOATS * 4, usage: GPUBufferUsage.COPY_DST | GPUBufferUsage.MAP_READ });
  }

  /** Push the current configuration to the GPU parameter block. */
  abstract writeParams(): void;
  abstract refreshPotential(): void;
  abstract get speciesStride(): number;
  abstract readonly fieldShader: string;
  abstract fieldResources(parity: number, species: number): Record<number, GPUBuffer | GPUTextureView>;
  protected abstract get selfGravity(): boolean;
  /** One invocation of a pass for every cell of the current state. */
  protected abstract overCells(pass: GPUComputePassEncoder): void;

  // ---------------------------------------------------------------- point masses, sources, brushes

  protected get hasMasses(): boolean {
    return this.nMasses > 0;
  }
  /** The masses' passes run: for point masses, or for a frame that follows a binary (which the kick turns). */
  protected get massPasses(): boolean {
    return this.hasMasses || !!this.redFrame;
  }
  get massCount(): number {
    return this.nMasses;
  }
  /** The cell size the masses' softening and sinks are worked out for. */
  get massDx(): number {
    return this.dx0;
  }

  setSources(list: SourceSpec[]) {
    this.nSources = Math.min(list.length, MAX_SOURCES);
    this.device.queue.writeBuffer(this.sources, 0, packSources(list, this.cfg.ndim));
    this.writeParams();
  }

  private massReader?: MassReader;
  readMasses() {
    this.massReader ??= new MassReader(this.device, this.bh);
    return this.massReader.read(this.nMasses);
  }
  protected lumpReader?: LumpReader;

  setTracerFixed(index: number, fixed: boolean, withGas = false) {
    if (index >= 0 && index < this.nMasses) writeTracerFixed(this.device, this.bh, index, fixed, withGas);
  }

  addMass(m: PointMass): boolean {
    if (this.nMasses >= MAX_MASSES) return false;
    // Only its own slot is written: the others are mid-orbit on the GPU.
    this.device.queue.writeBuffer(this.bh, 4 * MASS_HEADER + 4 * MASS_STRIDE * this.nMasses, packMasses([completeMass(m, this.dx0)]), MASS_HEADER, MASS_STRIDE);
    this.nMasses++;
    this.writeParams();
    this.refreshPotential();
    return true;
  }

  private pRemove?: GPUComputePipeline;
  removeMasses(indices: number[]) {
    const gone = new Set(indices.filter((i) => i >= this.nOwnMasses && i < this.nMasses));
    if (!gone.size) return;
    let mask = 0;
    for (let i = 0; i < this.nMasses; i++) if (!gone.has(i)) mask |= 1 << i;
    this.pRemove = dropMasses(this.device, this.bh, mask, this.pRemove);
    this.nMasses -= gone.size;
    this.writeParams();
    this.refreshPotential();
  }

  removeAddedMasses() {
    if (this.nMasses === this.nOwnMasses) return;
    this.nMasses = this.nOwnMasses;
    this.writeParams();
    // With no masses left the field texture goes out of use; otherwise rebuild it without them.
    this.refreshPotential();
  }

  retuneMasses() {
    writeMassRadii(this.device, this.bh, this.cfg, this.massDx, this.nOwnMasses);
    this.refreshPotential();
  }

  massChanged(mass: number) {
    // The periodic solver subtracts the mean density, so it has to follow the edit.
    this.rhoMean = mass / this.cfg.problem.box ** this.cfg.ndim;
    this.writeParams();
    this.refreshPotential();
  }

  /** A brush on the gas, into the other parity: its pass, for the faces and the end; null for one on the field, done with `fieldStep`. */
  protected beginBrush(enc: GPUCommandEncoder, op: BrushOp, fieldStep: (pass: GPUComputePassEncoder) => void): GPUComputePassEncoder | null {
    if (op.kind === 'obstacle' && !this.solids) {
      this.solids = true;
      this.writeParams();
    }
    const field = isFieldBrush(op);
    if (field && !this.mhd) return null;
    const { op: one, steps } = field ? fieldBrushSteps(op, this.n) : { op, steps: 0 };
    this.device.queue.writeBuffer(this.brush, 0, packBrush(one));
    const pass = beginPass(enc);
    if (field) {
      for (let i = 0; i < steps; i++) {
        fieldStep(pass);
        this.cur = 1 - this.cur;
      }
      pass.end();
      return null;
    }
    pass.setPipeline(this.pBrush);
    pass.setBindGroup(0, this.gBrush[this.cur]);
    this.overCells(pass);
    return pass;
  }

  /** Why burning called for the run's steps to change, if it did (Simulation.burnSwitch). */
  burnSwitch(): number | null {
    return this.burn?.triggered?.() ?? null;
  }

  // ---------------------------------------------------------------- settling

  /** Resolves once a star in the initial conditions has been settled (see problems/settle.ts). */
  settled: Promise<void> = Promise.resolve();
  protected settleEpoch = 0;
  /** the angular velocity the last settling found for a binary's orbit (SimConfig.orbitOmega) */
  protected orbitOmega: number | undefined;
  protected settling = false;
  /** largest relative change of density in each round of the last settling, and how long it took (inspection) */
  settleLog: number[] = [];
  settleMs = 0;

  /** After a settling: the frame turns at the Omega its binary's orbit was found at (settledOrbit). */
  protected adoptOrbit(set: Settling, omega0: number | undefined) {
    const w = settledOrbit(this.cfg, set, omega0);
    if (w === undefined) return;
    this.orbitOmega = w;
    this.device.queue.writeBuffer(this.bh, MASS_TRACK_BYTE, new Float32Array(frameTrack(orbitConfig(this.cfg, w))));
    this.writeParams();
  }

  /** A reset's settling, if its problem has one to settle; any still running is abandoned. */
  protected newSettling(): { set: Settling; eos: Eos; epoch: number } | null {
    const epoch = ++this.settleEpoch;
    const c = this.cfg;
    this.settling = false;
    this.settled = Promise.resolve();
    this.orbitOmega = undefined;
    if (c.restart || !c.wellBalanced || !this.selfGravity) return null;
    const eos = makeEos(c.eos, c.eosParams);
    const base = c.problem.settle ? c.problem.settle(c.params, eos) : c.problem.star ? settlingOf(c.problem.star, c.G) : null;
    // In a rotating frame the stars spin with it (problems/settle.ts, inFrame).
    return base && { set: inFrame(base, rotationOf(c)), eos, epoch };
  }

  /** Run a settling, `work`: no steps are taken until it is done. */
  protected settle(epoch: number, work: () => Promise<void>) {
    this.settling = true;
    const t0 = performance.now();
    this.settled = (async () => {
      try {
        await work();
      } finally {
        if (epoch === this.settleEpoch) {
          this.settling = false;
          setLoadStage('');
          this.settleMs = performance.now() - t0;
        }
      }
    })();
  }

  /** With a magnetic field, E holds its energy too: what is left of E in a cell once its gas's is taken out, to go back in after a settling. */
  protected fieldEnergy(u1: Float32Array, u2: Float32Array): Float32Array | null {
    if (!this.mhd) return null;
    const rest = new Float32Array(u1.length / 4);
    for (let q = 0, o = 0; q < rest.length; q++, o += 4) {
      const ke = (0.5 * (u1[o + 1] ** 2 + u1[o + 2] ** 2 + u1[o + 3] ** 2)) / Math.max(u1[o], 1e-30);
      rest[q] = Math.max(u2[o] - ke - u2[o + 1], 0);
    }
    return rest;
  }

  // ---------------------------------------------------------------- snapshots and debris

  /** Time, step count and point masses, for a snapshot (see io/snapshot.ts). */
  async readRestart(): Promise<RestartState> {
    // (A run from a snapshot keeps the snapshot's.)
    const orbitOmega = this.orbitOmega ?? this.cfg.restart?.orbitOmega;
    return { ...(await readRestart(this.device, this.clock, this.bh, this.nMasses)), ...(orbitOmega !== undefined ? { orbitOmega } : {}) };
  }

  async debrisLedger(): Promise<DebrisLedger | null> {
    return this.debrisBuf ? this.debrisBuf.readLedger() : null;
  }

  /** The census's bindings past the state: the potential, and a mesh's tables. */
  protected abstract censusBindings(): Record<number, Bindable>;
  async debris(): Promise<DebrisReport | null> {
    const b = this.debrisBuf;
    if (!b) return null;
    const d = await this.diagnostics();
    const v0 = d.momentum.map((p) => p / d.mass);
    const [u1, u2] = this.state[this.cur];
    const group = bindGroup(this.device, this.pCensus!, { 0: this.params, 1: u1.createView(), 2: u2.createView(), 20: this.bh, 21: b.census, ...this.censusBindings() });
    const census = await b.takeCensus((enc) => {
      const pass = beginPass(enc);
      pass.setPipeline(this.pCensus!);
      pass.setBindGroup(0, group);
      this.overCells(pass);
      pass.end();
    }, this.selfGravity, v0, d.ranges[0][1]);
    const r = await this.readRestart();
    return b.report(r.time, r.masses?.[b.spec.mass]?.gm ?? 0, await b.readLedger(), census);
  }

  // ---------------------------------------------------------------- diagnostics

  /** Comoving coordinates: the scale factor the diagnostics last read from the clock. */
  protected lastScale: number | undefined;

  /** The Layzer-Irvine integral for the diagnostics' reduction as built now, in comoving coordinates. (Not with a magnetic field, whose energy the reduction's E - KE holds and the integral does not take.) */
  protected async buildLayzerIrvine() {
    if (cosmologyOf(this.cfg) && !mhdOn(this.cfg)) {
      this.li ??= await LayzerIrvine.create(this.device);
      this.li.bind(this.params, this.clock, this.redDiag.result);
    } else {
      this.li?.destroy();
      this.li = undefined;
    }
  }

  /** The diagnostics' reduction of the state as it stands, and the Layzer-Irvine integral's step or start from it. */
  protected encodeLayzerIrvine(enc: GPUCommandEncoder) {
    const pass = beginPass(enc);
    this.redDiag.encode(pass, this.cur);
    this.li!.encode(pass);
    pass.end();
  }

  /** Whether the last diagnostics read copied the Layzer-Irvine integral (encodeDiagRead). */
  private liRead = false;

  /** The diagnostics' reductions and the clock, copied into the staging buffer. */
  protected encodeDiagRead(enc: GPUCommandEncoder) {
    const pass = beginPass(enc);
    this.redDiag.encode(pass, this.cur);
    pass.end();
    enc.copyBufferToBuffer(this.clock, 0, this.staging, 0, CLOCK_BYTES);
    enc.copyBufferToBuffer(this.redDiag.result, 0, this.staging, CLOCK_BYTES, DIAG_OPS.length * 4);
    enc.copyBufferToBuffer(this.bh, 0, this.staging, CLOCK_BYTES + DIAG_OPS.length * 4, MASS_FLOATS * 4);
    this.liRead = !!this.li && !this.li.fresh;
    if (this.liRead) enc.copyBufferToBuffer(this.li!.buf, 0, this.staging, LI_FLOAT * 4, LI_FLOATS * 4);
    if (this.walls) {
      const fp = beginPass(enc);
      this.walls.encode(fp);
      fp.end();
      enc.copyBufferToBuffer(this.walls.result, 0, this.staging, FORCE_FLOAT * 4, FORCE_CHANNELS * 4);
    }
  }

  /** The clock read holds no timestep yet, and one can be worked out (previewDt). */
  protected dtUnset(d: Diagnostics): boolean {
    return d.steps === 0 && d.dt === 0;
  }
  /** The diagnostics of the whole box, from the computed part's. */
  protected wholeBox(d: Diagnostics): Diagnostics {
    return unfoldDiagnostics(d, this.cfg.symmetry);
  }

  /** The diagnostics from the staging buffer, once encodeDiagRead()'s copies are submitted. */
  protected async finishDiagRead(): Promise<Diagnostics | null> {
    try {
      await this.staging.mapAsync(GPUMapMode.READ);
      const a = new Float32Array(this.staging.getMappedRange().slice(0));
      this.staging.unmap();
      const diag = withForces(diagnosticsFrom(a, this.nMasses), a, this.cfg);
      if (this.cfg.relativity === 'general') diag.hole = { mdot: a[CLOCK_FLOATS + 25], flux: 0, phi: 0, edot: a[CLOCK_FLOATS + 26], ldot: a[CLOCK_FLOATS + 27] };
      if (cosmologyOf(this.cfg)) this.lastScale = withScale(diag, a).scale;
      if (this.liRead) withLayzerIrvine(diag, a.subarray(LI_FLOAT));
      if (this.dtUnset(diag)) diag.dt = await this.previewDt();
      // A magnetic field: its diagnostics, and its energy taken out of the reduction's internal
      // energy (E - KE there includes B^2 / 2).
      if (this.mhd && !this.destroyed) {
        diag.magnetic = await this.mhd.diagnostics(this.cur);
        // (With relativity the internal energy is the gas's own already, and the field's is in
        // the other part of tau; the Lorentz factor and the floored cells are the field's pass's.)
        if (diag.magnetic.hole) diag.hole = diag.magnetic.hole;
        const rel = diag.magnetic.rel;
        if (rel) {
          diag.maxMach = rel.wMax;
          diag.floored = rel.floored;
        } else diag.eInt -= diag.magnetic.eMag;
      }
      if (this.rad && !this.destroyed) diag.radiation = (await this.rad.diagnostics(this.cur)) ?? undefined;
      if (this.particles && !this.destroyed && !this.particles.empty) diag.particles = (await this.particles.readTotals()) ?? undefined;
      const out = this.wholeBox(diag);
      if (this.together && !this.destroyed) {
        await this.readTogether();
        const m = this.togetherTallies;
        const h = this.starHorizon;
        out.spacetime = {
          t: this.together.t, steps: this.together.steps, ...this.togetherMesh(), ham: m.ham, mom: m.mom, lapseMin: m.lapseMin, finite: m.finite, holes: [],
          horizons: h ? [{ center: h.center, mass: h.mass, spin: NaN, common: false }] : [], mergedAt: null, waveRadius: NaN, psi4: NaN, psi4Re: NaN, psi4Im: NaN, radiated: NaN, mass: NaN, full: false, secondsPerM: 0,
        };
      }
      return out;
    } finally {
      this.stagingBusy = false;
    }
  }

  /** The timestep the next step will take, before any has been (or 0): Sim and AmrSim encode their rates, and readPreview() the rest. */
  protected abstract previewDt(): Promise<number>;
  /** The reduction of the rates that `pass` holds and the clock's pass on its copy; the timestep it gives. Called with the staging buffer held. */
  protected async readPreview(enc: GPUCommandEncoder, pass: GPUComputePassEncoder): Promise<number> {
    this.redDt.encode(pass);
    pass.setPipeline(this.pClockPreview);
    pass.setBindGroup(0, this.gClockPreview);
    pass.dispatchWorkgroups(1);
    pass.end();
    enc.copyBufferToBuffer(this.clockPreview, 0, this.staging, 0, 4);
    this.device.queue.submit([enc.finish()]);
    await this.staging.mapAsync(GPUMapMode.READ, 0, 4);
    const dt = new Float32Array(this.staging.getMappedRange(0, 4))[0];
    this.staging.unmap();
    return dt;
  }

  // ---------------------------------------------------------------- a star with its metric (gr/coupled.ts)

  protected togetherInside = false;
  /** Its tallies as last read (readDiagnostics): the constraints, the least lapse, a horizon once there is one. */
  protected togetherTallies = this.noTallies();
  protected noTallies(): TogetherTallies {
    return { ham: NaN, mom: NaN, lapseMin: NaN, finite: true, ham0: NaN, horizon: null, horizonAt: -Infinity, guess: null };
  }
  /** The horizon of a collapsed star, to draw (as MetricRun's). */
  abstract get starHorizon(): Simulation['starHorizon'];
  protected abstract togetherMesh(): { blocks: number; capacity: number; finestCell: number };
  /** The metric's tallies, read now, with a look for a horizon. */
  protected abstract readTogether(): Promise<void>;
  /** The metric's constraints and least lapse, read now: whether to look for a horizon, which is once the lapse has collapsed, every 0.5 of time. */
  protected async readNorms(): Promise<boolean> {
    const g = this.together!;
    const m = this.togetherTallies;
    const n = await g.metric.norms();
    if (this.destroyed || g !== this.together) return false;
    m.ham = n.ham;
    m.mom = n.mom;
    m.lapseMin = n.alphaMin;
    m.finite = n.finite;
    if (g.steps === 0 || !(m.ham0 > 0)) m.ham0 = n.ham;
    if (!(n.finite && n.alphaMin < 0.15 && Math.abs(g.t - m.horizonAt) >= 0.5)) return false;
    m.horizonAt = g.t;
    return true;
  }
  protected togetherStatus(parts: string[]): string {
    const m = this.togetherTallies;
    if (m.horizon) parts.push(`a black hole of mass ${m.horizon.mass.toFixed(3)}`);
    if (!m.finite) parts.push('stopped: a field is no longer finite');
    else if (m.ham > m.ham0 * 30 && m.ham > 1e-2) parts.push('the constraints have grown: the run is going wrong (more cells across the star)');
    return parts.join(', ');
  }

  // ---------------------------------------------------------------- display and streaming

  private pPack?: GPUComputePipeline;
  protected async packReady() {
    if (this.pPack) return;
    const h = hydroSlots(this.cfg);
    const code = assemble(this.fieldShader, { eos: h.eos, cooling: COOLING_MODULES[this.cfg.cooling], diffusion: h.diffusion, comp: h.comp, opacity: h.opacity, refdev: h.refdev, relativity: h.relativity });
    this.pPack = await packPipeline(this.device, code);
  }
  /** The blocks a pack is of. */
  protected abstract packMesh(): { levels: Int32Array; locations: Int32Array };
  /** Packs encoded with the steps, read back once submitted, and the frames tapped from them (setStreamTap). */
  protected packs = new PackQueue((enc, plan) => {
    const d = this.device;
    const p = plan(this.packMesh());
    const res = { 9: this.noFaces().createView(), ...this.fieldResources(this.cur, this.speciesCur), 0: this.params };
    const packed = encodeStreamPack(d, enc, this.pPack!, res, p, this.cfg.ndim, { stride: this.speciesStride, groups: this.speciesGroups });
    const clock = d.createBuffer({ label: 'stream pack: clock', size: CLOCK_BYTES, usage: GPUBufferUsage.COPY_DST | GPUBufferUsage.MAP_READ });
    enc.copyBufferToBuffer(this.clock, 0, clock, 0, CLOCK_BYTES);
    return { clock, scratch: packed.scratch, read: packed.read, plan: p };
  });
  async setStreamTap(tap: StreamTap | null) {
    if (tap) await this.packReady();
    this.packs.tap = tap;
  }

  get radCur(): number {
    return this.rad?.cur ?? 0;
  }
  /** The display pass's face field without a magnetic field: one texel of nothing. */
  private placeholderFaces?: GPUTexture;
  protected noFaces(): GPUTexture {
    this.placeholderFaces ??= tex3d(this.device, 1, 'rgba32float', 'no face field', 1);
    return this.placeholderFaces;
  }
  private placeholderMag?: GPUBuffer;
  /** Without a field, the display's magnetic reduction binding: four words nothing reads. */
  protected noMag(): GPUBuffer {
    this.placeholderMag ??= this.device.createBuffer({ size: 16, usage: GPUBufferUsage.STORAGE });
    return this.placeholderMag;
  }
  encodeMagnetic(pass: GPUComputePassEncoder, parity: number) {
    this.mhd?.encodeMagnetic(pass, parity);
  }

  destroy() {
    this.destroyed = true;
    this.settleEpoch++; // abandon a settling in progress: its textures are going
    for (const t of [...this.state.flat(), ...this.pred, ...this.prim, this.gfield, ...this.species]) t.destroy();
    for (const x of [
      this.together?.metric, this.storedMetric, this.lumpReader, this.particles, this.burn, this.li, this.heat, this.walls, this.comp,
      this.speciesHalf, this.massFlux, this.prs, this.debrisBuf, this.mhd, this.rad, this.placeholderFaces,
    ]) x?.destroy();
  }
}

export class Sim extends GridSim implements Simulation {
  /** cells along x and y: n, or n / 2 along a halved mirrored axis (gridDims) */
  readonly nx: number;
  readonly ny: number;
  /** cells along z: n (or n / 2), or 1 in 2D */
  readonly nz: number;
  readonly dx: number;

  private pSpeciesPredict?: GPUComputePipeline;
  private pSpecies?: GPUComputePipeline;
  /** gSpecies[state parity][species parity], and the same for the predictor */
  private gSpecies: GPUBindGroup[][] = [];
  private gSpeciesPredict: GPUBindGroup[][] = [];
  /** Radiation transport (radiation/passes.ts); none without. */
  rad?: RadPasses;
  mg!: Multigrid;

  private pPrim!: GPUComputePipeline;
  /** The hydro step's passes; null with a magnetic field, whose step is its own (mhd/mhd.ts). */
  private pUpdate: RegionPass | null = null;
  /** Implicit pressure (SimConfig.pressure): its solver, and the source and correction passes. */
  prs?: PressureSolver;
  private pPsSource?: GPUComputePipeline;
  private pPsCorrect?: GPUComputePipeline;
  private gPsSource: GPUBindGroup[] = [];
  private gPsCorrect: GPUBindGroup[] = [];
  /** The solved pressure is still to be started from the state's (pressure/init.wgsl): after a reset. */
  private prsFresh = true;
  private pPsInit?: GPUComputePipeline;
  private gPsInit: GPUBindGroup[] = [];
  /** A gas's reference pressure for the implicit solve: its mean when the state was set (0 for a liquid). */
  private pRef = 0;
  /** The reference state the gas is stored as its deviation from (SimConfig.reference), or null. */
  private ref: RefState | null = null;
  /** The face velocities the update kept, for a gas's correction (pressure/store_on.wgsl). */
  private faceVel?: GPUTexture;
  /** A gas's implicit solve is for the pressure's change: the pressure at the start of the step, and the new one (for the predictor), both less the reference. */
  private pLag?: GPUTexture;
  private pOld?: GPUTexture;
  private pFull?: GPUTexture;
  private pPredict: RegionPass | null = null;
  private pField!: GPUComputePipeline;
  private pBhDrift!: GPUComputePipeline;
  private pBhKick!: GPUComputePipeline;
  /** the kick pipeline that only evaluates the accelerations */
  private pBhEval!: GPUComputePipeline;
  private gBhDrift!: GPUBindGroup;
  private gBhKick!: GPUBindGroup;
  private gBhEval!: GPUBindGroup;
  /** a spherical run's monopole gravity: its passes, their bind groups by parity, and its buffer */
  private sphMono: { shells: GPUComputePipeline; enclose: GPUComputePipeline; field: GPUComputePipeline; g: GPUBindGroup[][]; buf: GPUBuffer } | null = null;
  private redBh!: MassSums;
  /** (Every run with a particle set: the uniform grid steps them every step.) */
  get toolTracers(): boolean {
    return !!this.particles;
  }
  private gPredict: RegionGroups[] = [];
  private gField!: GPUBindGroup;
  private gPrim: GPUBindGroup[] = [];
  private gUpdate: RegionGroups[] = [];
  /** Moving bodies (hydro/moving.ts): the poses' buffer, the new marks, the passes and their bind groups (by parity). */
  private moving?: {
    poses: GPUBuffer;
    mk: GPUTexture;
    /** with fractions: the gas and open fractions the stamp writes and the solve reads */
    gf?: GPUTexture;
    pPose: GPUComputePipeline;
    pStamp: GPUComputePipeline;
    pExchange: GPUComputePipeline;
    gPose: GPUBindGroup;
    gStamp: GPUBindGroup[];
    gExchange: GPUBindGroup[];
  };

  /** Partly filled cells (hydro/cut.ts): the geometry, made once for the run. */
  private cut?: CutTextures;
  private cutGeo?: CutGeometry;
  private cutPasses?: { pShear: GPUComputePipeline; pMeans: GPUComputePipeline; pFinal: GPUComputePipeline; textures: GPUTexture[]; gShear: GPUBindGroup[]; gMeans: GPUBindGroup[]; gMeansBare: GPUBindGroup[]; gFinal: GPUBindGroup[] };

  /** The cut geometry of the run's obstacles where they start. */
  private cutGeometry(): CutGeometry {
    const c = this.cfg;
    this.cutGeo ??= cutGeometry(c.problem.obstacleDistances!(c.n, c.ndim, c.params), [this.nx, this.ny, this.nz], this.dx, domainLo(c));
    return this.cutGeo;
  }

  /** The three passes after the correction: the wall's shear, the neighborhoods' means, the redistributed state. */
  private async buildCut(slots: Record<string, string>) {
    const d = this.device;
    const v = (t: GPUTexture) => t.createView();
    const [pShear, pMeans, pFinal] = await Promise.all([
      computePipeline(d, assemble('hydro/cut_shear.wgsl', slots), 'cut cells: wall shear'),
      computePipeline(d, assemble('hydro/cut_means.wgsl', slots), 'cut cells: neighborhood means'),
      computePipeline(d, assemble('hydro/cut_final.wgsl', slots), 'cut cells: redistribution'),
    ]);
    const t = (label: string, f: GPUTextureFormat = 'rgba32float') => tex3d(d, this.nx, f, `cut cells: ${label}`, this.nz, this.ny);
    // (A shear of nothing, for the redistribution after advection.)
    const [cn, dm, dm0, uh1, uh2] = [t('counts', 'r32float'), t('shear'), t('no shear'), t('means'), t('means 2')];
    const wv = this.walls!.updateBindings()[57];
    const passes = {
      pShear, pMeans, pFinal, textures: [cn, dm, dm0, uh1, uh2],
      gShear: [0, 1].map((p) => bindGroup(d, pShear, { 0: this.params, 1: this.clock, 2: v(this.state[p][0]), 4: v(cn), 5: v(dm), 57: wv })),
      gMeans: [0, 1].map((p) => bindGroup(d, pMeans, { 0: this.params, 2: v(this.state[p][0]), 3: v(this.state[p][1]), 4: v(cn), 5: v(dm), 6: v(uh1), 7: v(uh2) })),
      gMeansBare: [0, 1].map((p) => bindGroup(d, pMeans, { 0: this.params, 2: v(this.state[p][0]), 3: v(this.state[p][1]), 4: v(cn), 5: v(dm0), 6: v(uh1), 7: v(uh2) })),
      gFinal: [0, 1].map((p) => bindGroup(d, pFinal, { 0: this.params, 1: this.clock, 4: v(cn), 6: v(uh1), 7: v(uh2), 8: v(this.state[p][0]), 9: v(this.state[p][1]) })),
    };
    // The neighborhoods' counts depend on the geometry alone: made now, for the first step's
    // redistribution after advection (the shear pass makes them again each step).
    const enc = d.createCommandEncoder();
    const pass = beginPass(enc);
    pass.setPipeline(pShear);
    pass.setBindGroup(0, passes.gShear[0]);
    pass.dispatchWorkgroups(Math.ceil(this.nx / 8), Math.ceil(this.ny / 8), Math.ceil(this.nz / 4));
    pass.end();
    d.queue.submit([enc.finish()]);
    return passes;
  }

  /**
   * Partly filled cells, after advection (into parity q, in place): redistribution alone, so
   * that the pressure's passes see no sliver's amplified state (Berger and Giuliani redistribute
   * after every stage of an update).
   */
  private encodeCutAdvected(pass: GPUComputePassEncoder, q: number) {
    const k = this.cutPasses;
    if (!k) return;
    for (const [pipe, g] of [[k.pMeans, k.gMeansBare[q]], [k.pFinal, k.gFinal[q]]] as const) {
      pass.setPipeline(pipe);
      pass.setBindGroup(0, g);
      pass.dispatchWorkgroups(Math.ceil(this.nx / 8), Math.ceil(this.ny / 8), Math.ceil(this.nz / 4));
    }
  }

  /** Partly filled cells: the wall's shear and redistribution, on the state in parity p, in place. */
  private encodeCut(pass: GPUComputePassEncoder, p: number) {
    const k = this.cutPasses;
    if (!k) return;
    for (const [pipe, g] of [[k.pShear, k.gShear[p]], [k.pMeans, k.gMeans[p]], [k.pFinal, k.gFinal[p]]] as const) {
      pass.setPipeline(pipe);
      pass.setBindGroup(0, g);
      pass.dispatchWorkgroups(Math.ceil(this.nx / 8), Math.ceil(this.ny / 8), Math.ceil(this.nz / 4));
    }
  }

  private async buildMoving(slots: Record<string, string>) {
    const d = this.device;
    const c = this.cfg;
    const v = (t: GPUTexture) => t.createView();
    const body = movingBodies(c.problem.moving!, { box: c.problem.box, n: c.n, ndim: c.ndim });
    const s = { ...slots, moving_body: body };
    const [pPose, pStamp, pExchange] = await Promise.all([
      computePipeline(d, assemble('hydro/moving_pose.wgsl', s), 'moving bodies: poses'),
      computePipeline(d, assemble('hydro/moving_stamp.wgsl', s), 'moving bodies: stamp'),
      computePipeline(d, assemble('hydro/moving_exchange.wgsl', s), 'moving bodies: exchange'),
    ]);
    const poses = d.createBuffer({ label: 'moving bodies: poses', size: 4 * 5 * 16, usage: GPUBufferUsage.STORAGE });
    const mk = tex3d(d, this.nx, 'rgba32float', 'moving bodies: new marks', this.nz, this.ny);
    const gf = movingFractions(c) ? tex3d(d, this.nx, 'rgba32float', 'moving bodies: gas fractions', this.nz, this.ny) : undefined;
    const g = (t?: GPUTexture, b = 58): Record<number, GPUTextureView> => (t ? { [b]: v(t) } : {});
    const noFractions = d.createTexture({ label: 'moving bodies: no fractions', size: [1, 1, 1], dimension: '3d', format: 'rgba32float', usage: GPUTextureUsage.STORAGE_BINDING | GPUTextureUsage.TEXTURE_BINDING });
    const moving = {
      poses, mk, gf, pPose, pStamp, pExchange,
      gPose: bindGroupUsed(d, pPose, { 0: this.params, 1: this.clock, 2: poses }),
      // (Without fractions the stamp still names its texture: one texel no one writes.)
      gStamp: [0, 1].map((p) => bindGroupUsed(d, pStamp, { 0: this.params, 2: poses, 3: v(this.state[p][1]), 4: v(mk), 59: v(gf ?? noFractions) })),
      gExchange: [0, 1].map((p) => bindGroupUsed(d, pExchange, { 0: this.params, 1: this.clock, 2: v(this.state[p][0]), 3: v(this.state[p][1]), 4: v(mk), 5: v(this.state[1 - p][0]), 6: v(this.state[1 - p][1]), 7: v(this.walls!.wx), ...g(gf) })),
    };
    return moving;
  }

  /**
   * Moving bodies: their poses at the end of the step just encoded, each cell's new mark, and the
   * exchange of the cells that change kind, into the other parity (hydro/moving_*.wgsl).
   */
  private encodeMoving(pass: GPUComputePassEncoder, stamped = false) {
    const m = this.moving;
    if (!m) return;
    const q = this.cur;
    const groups: [number, number, number] = [Math.ceil(this.nx / 8), Math.ceil(this.ny / 8), Math.ceil(this.nz / 4)];
    // (With fractions the bodies were stamped before the solve, at the same time: pressure/source.wgsl reads them.)
    if (!stamped) this.encodeMovingStamp(pass, q);
    pass.setPipeline(m.pExchange);
    pass.setBindGroup(0, m.gExchange[q]);
    pass.dispatchWorkgroups(...groups);
    this.cur = 1 - q;
  }

  /** The bodies' poses at the step's end, and each cell's new mark (and fractions), from parity q's marks. */
  private encodeMovingStamp(pass: GPUComputePassEncoder, q: number) {
    const m = this.moving!;
    pass.setPipeline(m.pPose);
    pass.setBindGroup(0, m.gPose);
    pass.dispatchWorkgroups(1);
    pass.setPipeline(m.pStamp);
    pass.setBindGroup(0, m.gStamp[q]);
    pass.dispatchWorkgroups(Math.ceil(this.nx / 8), Math.ceil(this.ny / 8), Math.ceil(this.nz / 4));
  }

  /** Stamp the moving bodies where they start (the clock's t and dt at a reset), now. */
  private stampMoving() {
    if (!this.moving) return;
    const enc = this.device.createCommandEncoder();
    const pass = beginPass(enc);
    this.encodeMoving(pass);
    pass.end();
    this.device.queue.submit([enc.finish()]);
  }
  /** Ideal MHD (mhd/mhd.ts): the face field and the passes that take a step with it; none without. */
  mhd?: MhdPasses;

  private constructor(gpu: Gpu, cfg: SimConfig) {
    super(gpu, cfg, cfg.problem.box / cfg.n);
    [this.nx, this.ny, this.nz] = gridDims(cfg);
    this.dx = this.dx0;
  }

  /**
   * GPU bytes per cell of a uniform grid: seven rgba32float textures (two state pairs, predictor
   * pair, gravity field) and, in 3D, the multigrid solver's r32float levels (potential, source,
   * residual at each coarser level, about 8/7 of a grid each, and the previous potential).
   */
  static cellBytes(ndim: 1 | 2 | 3): number {
    // (3D: the old potential, the energy's correction (8, with self-gravity: gravity/rhs.wgsl)
    // and the multigrid levels.)
    return 7 * 16 + (ndim === 3 ? 4 + 8 + 3 * 4 * (8 / 7) : 0);
  }

  /**
   * GPU bytes per cell that implicit pressure adds (src/pressure): the solver's pressure,
   * right-hand side, residual (4 each) and coefficients (16) on every multigrid level, the old
   * density (4), the pressure and face velocities or momenta at the start of the step (16), the
   * solved pressure (4), and for a gas with an energy the face velocities the update kept (16).
   */
  /** GPU bytes per cell of the stored primitives (two rgba32float textures), if the run has them. */
  static primBytes(cfg: SimConfig): number {
    return primStored(cfg) ? 32 : 0;
  }

  static implicitBytes(cfg: SimConfig): number {
    if (!implicitPressure(cfg)) return 0;
    return 28 * (cfg.ndim === 3 ? 8 / 7 : 4 / 3) + 24 + (eosHasEnergy(cfg.eos) ? 16 : 0);
  }

  static async create(gpu: Gpu, cfg: SimConfig): Promise<Sim> {
    // A tabulated equation of state needs its table on the device (eos/tables.ts).
    await prepareEosTable(gpu.device, cfg.eos, cfg.eosParams);
    // Every grid, 2D included, lives in 3D textures, whose side WebGPU caps (2048 on most
    // adapters). Past it the textures are invalid and every step would silently do nothing.
    const side = gpu.device.limits.maxTextureDimension3D;
    if (cfg.n > side) {
      throw new Error(`a uniform grid of ${cfg.n} cells per side is larger than this GPU's 3D textures allow (${side}); use the adaptive mesh`);
    }
    const why = refusal(cfg, gpu.device.limits);
    if (why) throw new Error(why);
    const cells = gridDims(cfg).reduce((a, b) => a * b, 1);
    noteAllocation(cells * (Sim.cellBytes(cfg.ndim) + (cfg.problem.quantum ? FdmRun.cellBytes : 0) + (mhdOn(cfg) ? MhdPasses.cellBytes : 0) + Sim.implicitBytes(cfg) + Sim.primBytes(cfg) + (radiationOn(cfg) ? RadPasses.cellBytes : 0)));
    setLoadStage('Allocating the grid');
    const sim = new Sim(gpu, cfg);
    const d = sim.device;
    const n = cfg.n;
    const { nx, ny, nz } = sim;
    const t = (label: string) => tex3d(d, nx, 'rgba32float', label, nz, ny);
    d.pushErrorScope('out-of-memory');
    for (let p = 0; p < 2; p++) sim.state.push([t(`U1 ${p}`), t(`U2 ${p}`)]);
    sim.pred = [t('PA'), t('PB')];
    sim.gfield = t('gravity field');
    const oom = await d.popErrorScope();
    if (oom) {
      sim.destroy();
      const gb = (cells * Sim.cellBytes(cfg.ndim)) / 1024 ** 3;
      throw new Error(`out of GPU memory for a uniform grid of ${cfg.n}^${cfg.ndim} cells (about ${gb.toFixed(1)} GB): ${oom.message}`);
    }
    const G = sim.speciesGroups;
    // The face mass fluxes the update records, for the species and the radiation's advection.
    if (G > 0 || radiationOn(cfg)) {
      sim.massFlux = d.createBuffer({ label: 'face mass fluxes', size: 3 * 4 * (nx + 1) * (ny + 1) * (nz + 1), usage: GPUBufferUsage.STORAGE });
    }
    if (G > 0) {
      for (let p = 0; p < 2; p++) sim.species.push(tex3d(d, nx, 'rgba32float', `species ${p}`, nz * G, ny));
      sim.speciesHalf = tex3d(d, nx, 'rgba32float', 'species half step', nz * G, ny);
      if (sim.compCoeffs) sim.comp = t('composition');
    }
    // Burning: each cell's heating rate over the last step (burn/burn.ts); else one texel of nothing.
    sim.heat = burnSpec(cfg) && G > 0 ? tex3d(d, nx, 'r32float', 'nuclear heating', nz, ny) : noHeat(d);
    const spec = debrisSpec(cfg);
    if (spec) sim.debrisBuf = new DebrisBuffers(d, spec);
    sim.writeParams();

    // Every pipeline is asked for before any is awaited, so the browser compiles them all at
    // once (gpu/device.ts). The hydro passes wait only for the solver's potential and the
    // timestep's first records, which they bind.
    const v = (t: GPUTexture) => t.createView();
    setLoadStage(COMPILE_STAGE);
    compileSetup(['uniform', cfg]);
    // The hydro passes are the slowest to compile, and buildHydro asks for them only once the
    // solver and the timestep's reduction have compiled: asked for here, they compile alongside
    // those, and buildHydro finds them compiled or compiling. On a cold shader cache the update
    // alone took 2.5 s, and was asked for 1.2 s into the load of a 2D Kelvin-Helmholtz run.
    sim.prefetchHydro();
    // Light particles: their buffers now, so the solver's source can read their deposit; their
    // pipelines once the solver's potential exists (they read it).
    if (particleSetOn(cfg)) sim.particles = new ParticleSet(sim.particleHost(), initialParticles(cfg, sim.dx).capacity);
    const hydro = (async () => {
      // Self-gravity is 3D only. A 2D run keeps a 2^3 placeholder solver so the shared bindings
      // (potential, multipoles) still exist; it is never dispatched.
      [sim.mg, sim.redDt] = await Promise.all([
        // (A spherical run's monopole writes the solver's potential textures in its place.)
        // (A 1D run's self-gravity is a prefix sum, gravity/sph_monopole.wgsl's, not this
        // solver's: as a spherical run's monopole, it writes these textures in its place.)
        Multigrid.create(d, cfg.ndim === 2 && !cylindrical(cfg) && !spherical(cfg) ? 2 : [nx, ny, nz], cfg.problem.box, sim.params, [sim.state[0][0], sim.state[1][0]], cfg.symmetry, sim.clock, cylindrical(cfg) || spherical(cfg), energyCorrection(cfg), sim.particles?.densitySource()),
        Reducer.create(
          d,
          [nx, ny, nz],
          [MAX, MAX],
          '',
          {},
          [],
          'timestep',
          [nx, ny, nz].map((m) => Math.ceil(m / 4)), // the primitives pass does the first stage
        ),
      ]);
      await sim.buildHydro();
    })();
    // (Light particles hold the step to their own speeds: particles/clock_on.wgsl.)
    const pclock: Record<string, string> = particleSetOn(cfg) ? { pclock: 'particles/clock_on.wgsl' } : {};
    // (And they pull on the point masses: particles/heavy.wgsl.)
    const light = sim.particles?.lightPull() ?? { slots: {}, bindings: {} };
    [sim.pClock, sim.pClockPreview, sim.pField, sim.redBh, sim.pBhDrift, sim.pBhKick, sim.pBhEval, sim.pCensus] = await Promise.all([
      computePipeline(d, assemble('hydro/clock.wgsl', pclock), 'clock', clockPressure(cfg)),
      computePipeline(d, assemble('hydro/clock.wgsl', pclock), 'clock preview', { ADVANCE_DRIVE: 0, ...clockPressure(cfg) }),
      computePipeline(d, assemble('gravity/field.wgsl'), 'gravity field'),
      // Point masses: their pull on the gas and what their sinks take are reduced each step, and
      // drive their orbits, their growth and (in the gas's frame) the frame's acceleration.
      MassSums.create(
        d,
        MAX_MASSES,
        [nx, ny, nz],
        'gravity/bh_moment.wgsl',
        {},
        [0, 1].map((p) => ({ 0: sim.params, 1: v(sim.state[p][0]), 2: sim.bh, 3: v(sim.state[p][1]), 4: sim.clock })),
        'point masses',
        { source: 'gravity/mass_gas.wgsl' },
      ),
      computePipeline(d, assemble('gravity/bh_drift.wgsl'), 'point mass drift'),
      computePipeline(d, assemble('gravity/bh_kick.wgsl', light.slots), 'point mass kick'),
      computePipeline(d, assemble('gravity/bh_kick.wgsl', light.slots), 'point mass accelerations', { LIVE: 0 }),
      spec ? computePipeline(d, assemble('debris/census.wgsl'), 'debris census') : undefined,
      hydro,
    ]);
    if (followsBinary(cfg)) {
      sim.redFrame = await Reducer.create(d, [nx, ny, nz], new Array(FRAME_SUMS).fill(SUM), 'gravity/frame_moment.wgsl', {}, [0, 1].map((p) => ({ 0: sim.params, 1: v(sim.state[p][0]), 2: sim.bh, 3: v(sim.state[p][1]), 4: v(sim.gfield) })), 'binary frame');
    } else sim.frameZeros = frameZeros(d);
    const phi = sim.mg.phi;
    await sim.particles?.build();
    const prate = (sim.particles ? { 4: sim.particles.head } : {}) as Record<number, GPUBuffer>;
    sim.gClock = bindGroup(d, sim.pClock, { 0: sim.params, 1: sim.redDt.result, 2: sim.clock, 3: sim.bh, ...prate });
    sim.gClockPreview = bindGroup(d, sim.pClockPreview, { 0: sim.params, 1: sim.redDt.result, 2: sim.clockPreview, 3: sim.bh, ...prate });
    sim.gField = bindGroup(d, sim.pField, { 0: sim.params, 1: v(phi), 2: v(sim.mg.phiOld), 3: v(sim.gfield), 4: sim.clock, 5: sim.mg.dtPrev });
    if (spherical(cfg) || (cfg.ndim === 1 && isSelfGravity(cfg.gravity))) {
      const code = assemble('gravity/sph_monopole.wgsl');
      const line = { LINE: lineGravity(cfg) };
      const [shells, enclose, field] = await Promise.all(['shells', 'enclose', 'field'].map((e) => computePipeline(d, code, `spherical monopole ${e}`, line, e)));
      const buf = d.createBuffer({ label: 'spherical monopole', size: 4 * (4 + 4 * n), usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST });
      const g = [0, 1].map((p) => [
        bindGroup(d, shells, { 0: sim.params, 1: v(sim.state[p][0]), 2: buf }),
        bindGroup(d, enclose, { 0: sim.params, 2: buf, 5: sim.clock }),
        bindGroup(d, field, { 0: sim.params, 2: buf, 3: v(phi), 4: v(sim.gfield), 5: sim.clock }),
      ]);
      sim.sphMono = { shells, enclose, field, g, buf };
    }
    sim.gBhDrift = bindGroup(d, sim.pBhDrift, { 0: sim.params, 1: sim.clock, 2: sim.bh });
    const kick = { 0: sim.params, 1: sim.clock, 2: sim.redBh.result, 3: sim.bh, 4: sim.redFrame?.result ?? sim.frameZeros!, ...light.bindings };
    sim.gBhKick = bindGroup(d, sim.pBhKick, kick);
    sim.gBhEval = bindGroup(d, sim.pBhEval, kick);
    if (cfg.problem.quantum) {
      // Fuzzy dark matter: the wavefunction's own run; this grid is where it is drawn as a fluid.
      try {
        sim.quantum = await FdmRun.create(d, sim.n, cfg.problem.box, sim.fdmSettings(), { state: sim.state.map((p) => [p[0], p[1]] as [GPUTexture, GPUTexture]), gfield: sim.gfield, phi: sim.mg.phi });
      } catch (e) {
        sim.destroy();
        throw e;
      }
    }
    await showLoadStage(INIT_STAGE);
    sim.reset();
    endLoadStage(INIT_STAGE);
    await sim.settled;
    if (cfg.spacetime) {
      // Black holes in vacuum: the metric's own run; this grid is where its fields are drawn.
      const st = cfg.spacetime;
      const host = 8 * 16 * sim.nx * sim.ny * sim.nz; // (about what this grid's own textures take)
      try {
        sim.spacetime = await MetricRun.create(d, {
          holes: st.holes, extent: st.extent, dx0: 4, levels: st.levels, reach: 32, zone: st.zone,
          symmetry: st.half === 'auto' && halfTurnSymmetric(st.holes) ? 'halfturn' : 'none',
          budget: Math.max(0.2 * 2 ** 30, memoryBudget() - host - 0.2 * 2 ** 30),
        }, (text) => setLoadStage(text), cfg.restart?.spacetime);
      } catch (e) {
        sim.destroy();
        throw e;
      } finally {
        setLoadStage('');
      }
      sim.showSpacetime();
    }
    const tg = cfg.metric?.together;
    if (tg) {
      // A star: the metric on this grid, evolved beside the gas (gr/coupled.ts).
      try {
        const lo = domainLo(cfg);
        const pos = cfg.metric?.pos ?? [0, 0, 0];
        const sym = cfg.symmetry ?? [];
        const edges = [0, 1, 2].flatMap((a): Edge[] => [sym[a] ? 'mirror' : 'outgoing', 'outgoing']) as [Edge, Edge, Edge, Edge, Edge, Edge];
        const metric = await MetricGpu.create(d, { n: [sim.nx, sim.ny, sim.nz], dx: sim.dx, origin: [lo[0] - pos[0], lo[1] - pos[1], lo[2] - pos[2]], edges, matter: true });
        metric.set(tg.data);
        sim.together = await GasAndMetric.create(sim, metric, fixedStep(cfg)!, tg.gamma);
        if (cfg.restart) sim.resumeTogether(cfg.restart.spacetime);
      } catch (e) {
        sim.destroy();
        throw e;
      }
    }
    return sim;
  }

  /** Fuzzy dark matter (cfg.problem.quantum): the wavefunction's run. The gas of this grid is then not stepped; its state, gravity field and potential hold the wavefunction as a fluid. */
  quantum?: FdmRun;

  /** What the wavefunction's run reads of this grid's configuration. */
  private fdmSettings(): FdmSettings {
    const c = this.cfg;
    return { problem: c.problem, params: c.params, cfl: c.cfl, G: c.gravity === 'off' ? 0 : c.G };
  }

  /** Hard stop for the wavefunction's run: the end time or a checkpoint stop (never a movie's soft frame stop). */
  private quantumStop(): number {
    return Math.min(this.cfg.tEnd, this.cfg.tStop ?? Infinity);
  }

  private quantumClockHeld = false;
  private quantumHeld(): boolean {
    return this.quantum!.held(this.quantumStop(), this.cfg.tFrame ?? Infinity);
  }

  /**
   * The wavefunction's time onto the clock, as the gas's is laid out (diagnosticsFrom): the time
   * before the last step and that step, or dt = 0 with the time reached once it has stopped.
   */
  private showQuantum(hold = false): void {
    const run = this.quantum!;
    const held = run.steps === 0 || hold || this.quantumHeld();
    this.quantumClockHeld = held;
    const words = held ? [0, run.t, 0, run.steps] : [run.dt, run.t - run.dt, 0, run.steps - 1];
    this.device.queue.writeBuffer(this.clock, 0, new Float32Array(words));
  }

  /** A star (cfg.metric.together): the metric of this grid, evolved beside its gas. */
  together?: GasAndMetric;
  /** The horizon of a collapsed star, to draw (as MetricRun's). */
  get starHorizon(): { center: [number, number, number]; shape: Float64Array; mass: number; spin: number; common: boolean } | null {
    const h = this.togetherTallies.horizon;
    const pos = this.cfg.metric?.pos ?? [0, 0, 0];
    const vel = this.cfg.metric?.together?.velocity ?? [0, 0, 0];
    const t = this.togetherTallies.horizonAt;
    return h ? { center: [pos[0] + vel[0] * t, pos[1] + vel[1] * t, pos[2] + vel[2] * t], shape: h.shape, mass: h.mass, spin: 0, common: false } : null;
  }

  /**
   * A star's run to go on from (Snapshot.spacetime, in the layout of the black holes' so that
   * files hold it the same way: one "block" of the whole grid): the metric's fields, then the
   * gas's conserved state as the textures hold it. The file's primitives are not what the run
   * goes on from: single-precision primitives turned back into a state would not be the same run.
   */
  async saveTogether(): Promise<SnapshotSpacetime> {
    const g = this.together!;
    const cells = this.nx * this.ny * this.nz;
    const metric = await g.metric.read();
    const u1 = await readTexture(this.device, this.state[this.cur][0], this.nx, 4, this.nz, this.ny);
    const u2 = await readTexture(this.device, this.state[this.cur][1], this.nx, 4, this.nz, this.ny);
    const fields = new Float32Array(metric.length + 8 * cells);
    fields.set(metric, 0);
    fields.set(u1, metric.length);
    fields.set(u2, metric.length + 4 * cells);
    return { levels: new Int32Array([0]), locations: new Int32Array([0, 0, 0]), perBlock: fields.length, fields, info: { kind: 'star', n: [this.nx, this.ny, this.nz], ...g.place } };
  }
  private resumeTogether(saved: SnapshotSpacetime | undefined): void {
    const g = this.together!;
    const cells = this.nx * this.ny * this.nz;
    const info = saved?.info as { kind?: string; n?: number[]; steps?: number; extra?: number } | undefined;
    if (!saved || info?.kind !== 'star') throw new Error('This saved state does not hold the metric of its star (it was written before that was kept): the run cannot go on from it');
    if (!info.n || info.n[0] !== this.nx || info.n[1] !== this.ny || info.n[2] !== this.nz || saved.fields.length <= 8 * cells) throw new Error(`The saved state's metric is on ${info.n?.join(' x ')} cells, the run on ${this.nx} x ${this.ny} x ${this.nz}`);
    const nm = saved.fields.length - 8 * cells;
    g.metric.load(saved.fields.subarray(0, nm));
    writeTexture(this.device, this.state[this.cur][0], this.nx, 4, saved.fields.subarray(nm, nm + 4 * cells), this.nz, this.ny);
    writeTexture(this.device, this.state[this.cur][1], this.nx, 4, saved.fields.subarray(nm + 4 * cells), this.nz, this.ny);
    g.resume(info.steps ?? 0, info.extra ?? 0);
  }

  /** `count` steps of the gas with the metric (gr/coupled.ts), submitted here: to the end time, a stop or a movie's frame, as the gas's clock holds there. */
  private stepTogether(count: number): number {
    const g = this.together!;
    const c = this.cfg;
    this.togetherInside = true;
    try {
      const stop = Math.min(c.tEnd, c.tStop ?? Infinity);
      const left = stop - g.t;
      // (A movie's frame: the clock holds at the step boundary nearest to it. hydro/clock.wgsl)
      const toFrame = c.tFrame === undefined ? Infinity : Math.max(0, Math.ceil((c.tFrame - g.t) / g.dt - 0.5));
      const whole = Math.min(count, Math.floor(left / g.dt + 1e-6), toFrame, this.togetherTallies.finite ? Infinity : 0);
      if (whole > 0) g.step(whole);
      else if (toFrame > 0 && this.togetherTallies.finite && left > 1e-6 * Math.abs(stop)) g.stepShort(left);
      else this.step(1); // held: the clock then reads dt = 0
      // (The gas's steps submitted, a held one too: the caller reads the clock after them.)
      return Math.max(whole, 1);
    } finally {
      this.togetherInside = false;
    }
  }

  protected togetherMesh() {
    return { blocks: NaN, capacity: 0, finestCell: this.dx };
  }
  protected async readTogether(): Promise<void> {
    const g = this.together!;
    const m = this.togetherTallies;
    if (!(await this.readNorms())) return;
    const [nx, ny, nz] = g.metric.cfg.n;
    const reach = 0.45 * Math.min(nx, ny, nz) * this.dx * (this.cfg.symmetry?.some((v) => v) ? 2 : 1);
    const vel = this.cfg.metric?.together?.velocity ?? [0, 0, 0];
    const hz = await apparentHorizon(await g.metric.snapshot(), [vel[0] * g.t, vel[1] * g.t, vel[2] * g.t], 1.5 * this.dx, reach, this.dx);
    if (this.destroyed || g !== this.together) return;
    m.horizon = hz.found > 0.5 && hz.mass > 0 ? { mass: hz.mass, shape: hz.shape ?? new Float64Array([hz.radius * Math.sqrt(4 * Math.PI)]) } : null;
  }

  /** Black holes in vacuum (cfg.spacetime): the metric's run. The gas of this grid is then not stepped; its two textures hold the metric's fields, to draw. */
  spacetime?: MetricRun;
  private spacetimeWork: Promise<void> | null = null;
  private spacetimeDerived = false;
  /** The page shows a field that needs the Weyl tensor or the constraints formed (the wave, the Hamiltonian constraint): they are, at each picture, while this is set. */
  spacetimeNeeds(on: boolean): void {
    if (on === this.spacetimeDerived) return;
    this.spacetimeDerived = on;
    if (on && this.spacetime && !this.spacetimeWork) this.showSpacetime();
  }

  lensSource(): LensSource | null {
    const c = this.cfg;
    if (c.ndim !== 3 || this.nx !== this.ny || this.nx !== this.nz) return null;
    const run = this.spacetime;
    if (run) {
      const lo = domainLo(c);
      const side = c.problem.box;
      return {
        version: run.t,
        fill: (out, n, at) => {
          const { first, cell } = lensCells(lo, side, n, at);
          return run.lens(out, first, cell, [n, n, n]);
        },
        // (The holes as tracked, each with the mass it started with.)
        holes: run.tallies.holes.map((p, i) => ({ center: [0, 1, 2].map((a) => (p[a] - lo[a]) / side - 0.5) as [number, number, number], mass: (c.spacetime?.holes[i]?.m ?? 1) / side })),
      };
    }
    if (!this.storedMetric) return null;
    return { version: this.together?.steps ?? 0, stored: { fields: this.storedMetric.fields, dims: [this.nx, this.ny, this.nz] } };
  }

  /** The metric's fields onto this grid, and its time onto the clock. */
  showSpacetime(): void {
    const run = this.spacetime;
    if (!run || this.destroyed) return;
    const lo = domainLo(this.cfg);
    const dx = this.dx;
    run.show([this.state[this.cur][0], this.state[this.cur][1]], [lo[0] + 0.5 * dx, lo[1] + 0.5 * dx, lo[2] + 0.5 * dx], dx, [this.nx, this.ny, this.nz], this.spacetimeDerived);
    this.device.queue.writeBuffer(this.clock, 0, new Float32Array([this.spacetimeHeld() ? 0 : run.stepTime, run.t, 0, run.tallies.steps]));
  }

  /** Where the metric's run next stops: the end time, a stop (a checkpoint, a run to a time) or a movie's frame time. */
  private spacetimeStop(): number {
    return Math.min(this.cfg.tEnd, this.cfg.tStop ?? Infinity, this.cfg.tFrame ?? Infinity);
  }
  /** Whether it is held there, or stopped on a field no longer finite (the clock then reads dt = 0). */
  private spacetimeHeld(): boolean {
    const run = this.spacetime!;
    return run.t >= this.spacetimeStop() - 1e-9 || !run.tallies.finite;
  }

  /** The metric forward by `count` of its steps, off the frame: stepsResume() says when it is done. */
  private advanceSpacetime(count: number): void {
    const run = this.spacetime!;
    if (this.spacetimeWork || !run.tallies.finite) return;
    // (Not past the end time by more than a step.)
    const left = Math.max(1, Math.ceil((this.spacetimeStop() - run.t) / run.stepTime - 1e-6));
    // (As many as take about a third of a second, so that the picture keeps up.)
    const each = run.tallies.secondsPerM * run.stepTime;
    const fit = each > 0 ? Math.max(1, Math.round(0.3 / each)) : 1;
    const work = run.advance(Math.min(count, left, fit, 16) * run.stepTime).catch((e) => console.error('black holes:', e)).then(() => {
      if (this.spacetimeWork === work) this.spacetimeWork = null;
      this.showSpacetime();
    });
    this.spacetimeWork = work;
  }

  /**
   * What the light particles need of this grid: they read self-gravity's field texture and
   * potential, and (with self-gravity, in 3D) deposit their mass into a sum per cell that the
   * Poisson source adds to the gas's density.
   */
  private particleHost(): ParticleHost {
    const c = this.cfg;
    const lo = domainLo(c);
    const dims = [this.nx, this.ny, this.nz];
    const hi = lo.map((l, a) => (a === 2 && c.ndim === 2 ? 0 : l + dims[a] * this.dx));
    const v = (t: GPUTexture) => t.createView();
    return {
      device: this.device, params: this.params, clock: this.clock, bh: this.bh, ndim: c.ndim as 2 | 3, lo, hi, dxFinest: this.dx,
      selfGravity: this.selfGravity,
      slots: { pgather: 'particles/gather_uniform.wgsl', ppotential: 'particles/potential_uniform.wgsl' },
      fieldBindings: () => ({ 75: v(this.gfield), 78: v(this.mg.phi) }),
      gasBindings: (p) => ({ 89: v(this.state[p][0]) }),
      // (The tools' tracers alone have no mass: no deposit then.)
      depositCells: particlesOn(c) && this.selfGravity && c.ndim === 3 ? this.nx * this.ny * this.nz : undefined,
      sinks: sinkHost(c, this.dx, this.nx * this.ny * this.nz, false),
      G: c.problem.G,
    };
  }

  /** The run's particles have mass (set at reset): they pull on the gas and on one another through the solve. */
  private massiveParticles = false;

  /**
   * V-cycles per step. Particles with mass are sharper sources than the gas: one particle crosses
   * up to a cell a step, and with one V-cycle from the extrapolated guess its own potential lags
   * behind it and drags on it. Two particles 16 cells apart on a circular orbit drifted 4.9% in
   * separation over a period with one, 0.6% with two (0.3% with four); a point mass and a
   * particle lost 1% of their momentum with one, 6e-4 with two (validation particles-two-body,
   * particles-heavy-light).
   */
  private get vcycles(): number {
    return this.massiveParticles ? Math.max(2, this.cfg.vcycles) : this.cfg.vcycles;
  }

  /** The particles' mass, deposited for the solve that comes next (with self-gravity). */
  private encodeDeposit(pass: GPUComputePassEncoder) {
    if (this.selfGravity) this.particles?.encodeDeposit(pass);
  }

  /** The stored primitives (bindings 61 and 62 of the rates pass, the predictor and the update), if any. */
  private get primViews(): Record<number, GPUTextureView> {
    return this.prim.length ? { 61: this.prim[0].createView(), 62: this.prim[1].createView() } : {};
  }

  /** (Re)build every pipeline that depends on the EOS, Riemann solver or limiter. */
  /** Ask for buildHydro's slowest pipelines, with its arguments, without waiting for them. */
  private prefetchHydro() {
    const d = this.device;
    const c = this.cfg;
    if (c.problem.mhd) return;
    const slots = hydroSlots(c);
    const dims = [this.nx, this.ny, this.nz];
    computePipeline(d, assemble('hydro/rates.wgsl', slots), 'timestep rates').catch(() => {});
    RegionPass.prefetch(d, assemble('hydro/predict.wgsl', slots), 'predict', dims);
    RegionPass.prefetch(d, assemble('hydro/update.wgsl', slots), 'update', dims, {}, true);
  }

  async buildHydro() {
    const d = this.device;
    const c = this.cfg;
    // Partly filled cells (hydro/cut.ts): the geometry first, shared with every pass built below.
    if (cutOn(c)) {
      this.cut ??= new CutTextures(d, this.cutGeometry(), [this.nx, this.ny, this.nz]);
      this.cut.share();
    }
    // A stored metric (gr/stored.ts): its textures first, likewise.
    const sm = metricOf(c);
    if (sm?.stored) {
      const lo = domainLo(c);
      this.storedMetric ??= new StoredMetricTextures(d, sm.stored, [this.nx, this.ny, this.nz], this.dx, [lo[0] - sm.pos[0], lo[1] - sm.pos[1], lo[2] - sm.pos[2]], sm.evolving);
      this.storedMetric.share();
    }
    // Stored primitives come and go with the equation of state (primStored).
    if (primStored(c) !== this.prim.length > 0) {
      for (const t of this.prim) t.destroy();
      this.prim = primStored(c) ? ['W1', 'W2'].map((l) => tex3d(d, this.nx, 'rgba32float', l, this.nz, this.ny)) : [];
    }
    const slots = hydroSlots(c);
    const v = (t: GPUTexture) => t.createView();
    const k = this.compIn;
    const phi = this.mg.phi;
    const dims = [this.nx, this.ny, this.nz];
    // The diagnostics' reduction compiles alongside the hydro passes.
    const diag = Reducer.create(
      d,
      [this.nx, this.ny, this.nz],
      DIAG_OPS,
      c.problem.quantum ? 'fdm/diagnostics.wgsl' : 'hydro/diagnostics.wgsl',
      c.problem.quantum ? {} : slots,
      [0, 1].map((p) => (c.problem.quantum ? { 0: this.params, 1: v(this.state[p][0]), 2: v(this.state[p][1]), 3: v(phi) } : { 0: this.params, 1: v(this.state[p][0]), 2: v(this.state[p][1]), 3: v(phi), 4: v(this.heat), ...k })),
      'diagnostics',
    );
    diag.catch(() => {}); // a failure is reported where it is awaited, below
    // Forces on bodies: the textures the update (and the correction) write, and their reduction.
    this.walls?.destroy();
    this.walls = forcesOn(c)
      ? await WallForces.create(d, (label) => tex3d(d, this.nx, 'rgba32float', label, this.nz, this.ny), c.viscosity > 0 || implicitPressure(c), c.problem.bodies!, dims, 'hydro/forces.wgsl', slots, this.params, {}, !!c.problem.moving?.length && !c.amrLevels)
      : undefined;
    // Moving bodies (hydro/moving.ts): their poses, each cell's new mark, and the three passes.
    this.moving?.mk.destroy();
    this.moving?.gf?.destroy();
    this.moving?.poses.destroy();
    this.moving = c.problem.moving?.length && !c.amrLevels ? await this.buildMoving(slots) : undefined;
    this.stampMoving();
    this.cutPasses = this.cut ? await this.buildCut(slots) : undefined;
    // Implicit pressure: the solver (kept across rebuilds, with its warm start) and its passes.
    if (implicitPressure(c)) {
      // (A gas's open faces carry no pressure gradient, pressure/source_gas.wgsl: closed, to the solve.)
      const kind = (b: number) => (b === PERIODIC ? PF_PERIODIC : (b === OUTFLOW || b === OUTFLOW_ONLY) && !eosHasEnergy(c.eos) ? PF_OPEN : PF_CLOSED);
      this.prs ??= await PressureSolver.create(d, [this.nx, this.ny, this.nz], this.dx, c.bcLo.map(kind), c.bcHi.map(kind));
      const gas = eosHasEnergy(c.eos);
      [this.pPsSource, this.pPsCorrect, this.pPsInit] = await Promise.all([
        computePipeline(d, assemble(gas ? 'pressure/source_gas.wgsl' : 'pressure/source.wgsl', slots), 'pressure source'),
        // (With species, the correction leaves the step's whole mass fluxes for them: pressure/mf_on.wgsl.)
        computePipeline(d, assemble(gas ? 'pressure/correct_gas.wgsl' : 'pressure/correct.wgsl', { ...slots, psplit_mf: this.speciesGroups > 0 || radiationOn(c) ? 'pressure/mf_on.wgsl' : 'pressure/mf_off.wgsl' }), 'pressure correct'),
        computePipeline(d, assemble('pressure/init.wgsl', slots), 'pressure start'),
      ]);
      const prs = this.prs;
      prs.setTolerance(c.pressureTol);
      if (gas) this.faceVel ??= tex3d(d, this.nx, 'rgba32float', 'face velocities', this.nz, this.ny);
      // The pressure at the start of the step with the face velocities (a gas) or momenta (the
      // liquid) the step started from, for the time-centered correction (pressure/theta.wgsl);
      // and the solved pressure the step ends with.
      this.pOld ??= tex3d(d, this.nx, 'rgba32float', 'pressure and face velocities at the start of the step', this.nz, this.ny);
      this.pFull ??= tex3d(d, this.nx, 'r32float', 'pressure', this.nz, this.ny);
      // The pressure the predictor and the timestep take the gradient of.
      this.pLag = this.pFull;
      this.gPsInit = [0, 1].map((p) => bindGroup(d, this.pPsInit!, { 0: this.params, 1: v(this.state[p][0]), 2: v(this.pLag!), 3: v(this.state[p][1]), ...k }));
      this.gPsSource = [0, 1].map((p) =>
        bindGroup(d, this.pPsSource!, {
          0: this.params, 1: this.clock, 2: v(this.state[p][0]), 3: v(this.state[1 - p][0]), 4: v(this.state[1 - p][1]),
          5: v(prs.levels[0].rhs), 6: v(prs.levels[0].coef), 8: v(prs.p),
          10: v(this.pOld!), 11: v(this.pFull!),
          // (prs.rho0: the old density for the liquid, the compression switch for a gas.)
          7: v(prs.rho0),
          ...((this.moving?.gf ? { 58: v(this.moving.gf) } : {}) as Record<number, Bindable>),
          ...((gas ? { 9: v(this.state[p][1]), 12: v(this.gfield), 20: this.bh } : {}) as Record<number, Bindable>), ...k,
        }),
      );
      this.gPsCorrect = [0, 1].map((p) =>
        bindGroup(d, this.pPsCorrect!, {
          0: this.params, 1: this.clock, 2: v(this.state[1 - p][0]), 3: v(this.state[1 - p][1]), 4: v(prs.p),
          6: v(this.state[p][0]), 7: v(this.state[p][1]),
          10: v(this.pOld!), 11: v(this.pFull!),
          5: v(prs.rho0),
          ...((this.speciesGroups > 0 || radiationOn(c) ? { 13: this.massFlux! } : {}) as Record<number, Bindable>),
          ...(this.walls?.correctBindings() ?? {}),
          ...((this.moving?.gf ? { 58: v(this.moving.gf) } : {}) as Record<number, Bindable>),
          ...((gas ? { 9: v(this.faceVel!), 12: v(this.gfield), 20: this.bh } : {}) as Record<number, Bindable>), ...k,
        }),
      );
    } else {
      this.prs?.destroy();
      this.prs = undefined;
    }
    // A magnetized run steps with the MHD passes alone: the hydro update (the slowest pass of all
    // to compile) and prediction are not built for it.
    const hydro = !c.problem.mhd;
    [this.pPrim, this.pPredict, this.pUpdate, this.pCorrect, this.pBrush] = await Promise.all([
      computePipeline(d, assemble('hydro/rates.wgsl', slots), 'timestep rates'),
      hydro ? RegionPass.create(d, assemble('hydro/predict.wgsl', slots), 'predict', dims) : null,
      hydro ? RegionPass.create(d, assemble('hydro/update.wgsl', slots), 'update', dims, {}, true) : null,
      // With a field the correction keeps its energy out of what it rebuilds (MHD).
      // (Sinks take their gas in it: particles/sinks_on.wgsl.)
      computePipeline(d, assemble('gravity/correct.wgsl', { ...slots, ...(this.particles?.sinkPass()?.slots ?? {}) }), 'gravity correct', { MHD: mhdOn(c) ? 1 : 0 }),
      computePipeline(d, assemble('edit/brush.wgsl', slots), 'brush'),
    ]);
    if (radiationOn(c)) {
      if (this.rad) await this.rad.rebuild(slots, k);
      else {
        this.rad = await RadPasses.create({
          device: d, cfg: c, dims: [this.nx, this.ny, this.nz], params: this.params, clock: this.clock, state: this.state, massFlux: this.massFlux!, slots, comp: k,
        });
      }
    }
    this.gBrush = [0, 1].map((p) =>
      bindGroup(d, this.pBrush, {
        0: this.params, 1: this.brush, 2: v(this.state[p][0]), 3: v(this.state[p][1]), 5: v(this.state[1 - p][0]), 6: v(this.state[1 - p][1]), ...k,
      }),
    );
    this.gPrim = [];
    this.gUpdate = [];
    this.gCorrect = [];
    this.gPredict = [];
    for (let p = 0; p < 2; p++) {
      const o = 1 - p;
      // (With radiation, one for each parity of its texture too: the rates read it, binding 30.)
      for (let q = 0; q < 2; q++)
        this.gPrim.push(
          bindGroup(d, this.pPrim, {
            0: this.params,
            20: this.bh,
            1: v(this.state[p][0]),
            2: v(this.state[p][1]),
            5: v(this.gfield),
            6: this.redDt.first,
            ...this.primViews,
            // (And with implicit pressure, the pressure whose gradient limits the step.)
            ...((this.rad ? { 41: v(this.rad.R[q]) } : {}) as Record<number, GPUTextureView>),
            ...((this.prs ? { 30: v(this.pLag!) } : {}) as Record<number, GPUTextureView>),
            ...k,
          }),
        );
      if (!this.pPredict || !this.pUpdate) continue;
      this.gPredict.push(
        this.pPredict.groups({
          0: this.params,
          20: this.bh,
          1: this.clock,
          2: v(this.state[p][0]),
          3: v(this.state[p][1]),
          4: v(this.gfield),
          5: v(this.pred[0]),
          6: v(this.pred[1]),
          ...this.primViews,
          ...((this.prs ? { 30: v(this.pLag!) } : {}) as Record<number, GPUTextureView>),
          ...k,
        }),
      );
      this.gUpdate.push(
        this.pUpdate.groups({
          0: this.params,
          20: this.bh,
          1: this.clock,
          2: v(this.state[p][0]),
          3: v(this.state[p][1]),
          6: v(this.gfield),
          7: v(this.state[o][0]),
          8: v(this.state[o][1]),
          9: v(this.pred[0]),
          10: v(this.pred[1]),
          ...this.primViews,
          ...((this.faceVel && implicitPressure(c) && eosHasEnergy(c.eos) ? { 32: v(this.faceVel) } : {}) as Record<number, GPUTextureView>),
          ...(this.walls?.updateBindings() ?? {}),
          11: this.sources,
          ...((this.massFlux ? { 13: this.massFlux } : {}) as Record<number, GPUBuffer>),
          ...(this.debrisBuf?.bindings(this.bh) ?? {}),
          ...k,
        }),
      );
    }
    if (this.speciesGroups > 0) {
      // (And the geometry: a spherical run's species are weighed by its cells' faces, hydro/species.wgsl.)
      // (SPECIES_MHD: the species passes follow the MHD faces' guard between two materials, hydro/species.wgsl.)
      const ns = { species_n: speciesConst(this.speciesGroups) + `const SPECIES_MHD = ${!!this.cfg.problem.mhd};\n`, comp: slots.comp, geometry: slots.geometry, relativity: slots.relativity };
      [this.pSpeciesPredict, this.pSpecies] = await Promise.all([
        computePipeline(d, assemble('hydro/species_predict.wgsl', ns), 'species half step'),
        computePipeline(d, assemble('hydro/species.wgsl', ns), 'species'),
      ]);
      const both = (pipe: GPUComputePipeline, more: (p: number, q: number) => Record<number, GPUBindingResource | GPUBuffer>) =>
        [0, 1].map((p) =>
          [0, 1].map((q) =>
            bindGroup(d, pipe, { 0: this.params, 1: this.clock, 3: v(this.state[p][1]), 5: v(this.species[q]), ...more(p, q) }),
          ),
        );
      this.gSpeciesPredict = both(this.pSpeciesPredict, (p) => ({ 2: v(this.state[p][0]), 6: v(this.speciesHalf!) }));
      // (Where the species set the equation of state: the moments out, and the predictor's flag.)
      const kio = (this.comp ? { 26: v(this.comp), 24: v(this.pred[1]) } : {}) as Record<number, GPUTextureView>;
      this.gSpecies = both(this.pSpecies, (p, q) => ({
        4: v(this.state[1 - p][0]),
        6: v(this.species[1 - q]),
        7: this.massFlux!,
        8: v(this.speciesHalf!),
        ...kio,
      }));
      // With implicit pressure the density is final only after the correction, which writes it
      // back into parity p: the species are moved then, and scaled to that density.
      // (Built only then, and with the composition's bindings like the other: without them every
      // uniform run whose species set the equation of state reported a WebGPU validation error.)
      this.gSpeciesFinal = implicitPressure(c) ? both(this.pSpecies, (p, q) => ({ 4: v(this.state[p][0]), 6: v(this.species[1 - q]), 7: this.massFlux!, 8: v(this.speciesHalf!), ...kio })) : [];
    }
    this.burn?.destroy();
    this.burn = undefined;
    const burn = burnSpec(c);
    if (burn && this.speciesGroups > 0) {
      this.burn = await createBurnPass(d, burn, { ...c.problem, units: problemUnits(c.problem, c.params) }, {
        dims: [this.nx, this.ny, this.nz], stride: this.nz, groups: this.speciesGroups, slots,
        params: this.params, clock: this.clock, state: this.state, species: this.species, pb: this.pred[1], heat: this.heat, comp: this.comp,
      });
    }
    this.redDiag = await diag;
    await this.buildLayzerIrvine();
    if (mhdOn(c)) {
      if (this.mhd) {
        await this.mhd.rebuild(this.redDt.first, slots, k);
      } else {
        this.mhd = await MhdPasses.create(
          {
            device: d, cfg: c, n: this.n, ny: this.ny, nz: this.nz, params: this.params, clock: this.clock, state: this.state, half: this.pred, slots, comp: k,
            gfield: this.gfield, bh: this.bh, massFlux: this.massFlux, brush: this.brush, radR: this.rad?.R,
          },
          this.redDt.first,
        );
      }
      // The radiation's commit takes the field's energy off the total (radiation/field_on.wgsl).
      this.rad?.setFaces(this.mhd.faces);
    }
    // The second half kick, from the updated state (parity o) back into p; with a field, it reads
    // the updated faces too (a placeholder texel without one).
    this.gCorrect = [0, 1].map((p) => {
      const o = 1 - p;
      return bindGroup(d, this.pCorrect, {
        0: this.params, 1: this.clock, 2: v(this.state[o][0]), 3: v(this.state[o][1]), 4: v(this.gfield),
        5: v(this.state[p][0]), 6: v(this.state[p][1]), 7: this.bh, 8: v(this.mhd?.faces[o] ?? this.noFaces()), ...k,
        43: v(this.mg.aux), 44: v(this.mg.phiOld), ...(this.particles?.sinkPass()?.bindings ?? {}),
      });
    });
  }

  writeParams() {
    const c = orbitConfig(this.cfg, this.orbitOmega);
    const buf = packParams(c, {
      dims: [this.nx, this.ny, this.nz],
      rect: rectangular(c),
      dx: this.dx,
      rhoMean: this.rhoMean,
      // Comoving coordinates: the state's scale factor as last read (syncScale keeps it current).
      scale: this.lastScale,
      selfGravity: this.selfGravity,
      masses: this.nMasses,
      solids: this.solids,
      // (The solver's correction texture is full size only if the run started with it on.)
      gravCorrection: this.selfGravity && !this.sphMono && energyCorrection(c) && this.mg?.aux.width === this.nx,
      sources: this.nSources > 0,
      pref: this.pRef,
      ref: this.ref,
    });
    this.device.queue.writeBuffer(this.params, 0, buf);
    this.prs?.setTolerance(c.pressureTol);
    if (this.quantum) {
      this.quantum.configure(this.fdmSettings());
      if (this.quantumHeld() && !this.quantumClockHeld) this.showQuantum();
    }
    this.onParams?.();
  }

  /** Load the problem's initial conditions and solve for the initial potential. */
  reset() {
    if (this.spacetime) {
      // Black holes: the metric back to its data (kept from the first solve).
      const run = this.spacetime;
      this.spacetimeResetting = true;
      const wait = this.spacetimeWork ?? Promise.resolve();
      const work = wait.then(() => run.reset()).catch((e) => console.error('black holes:', e)).then(() => {
        this.spacetimeResetting = false;
        if (this.spacetimeWork === work) this.spacetimeWork = null;
        this.showSpacetime();
      });
      this.spacetimeWork = work;
      return work;
    }
    if (this.quantum) {
      // Fuzzy dark matter: load the wavefunction directly, without evaluating or solving a gas grid.
      const c = this.cfg;
      this.cur = 0;
      this.nMasses = this.nOwnMasses = 0;
      this.centralGM = 0;
      this.solids = false;
      this.nSources = 0;
      this.device.queue.writeBuffer(this.bh, 0, packMasses([]));
      this.device.queue.writeBuffer(this.sources, 0, packSources([], c.ndim));
      this.quantum.configure(this.fdmSettings());
      this.quantum.reset(this.cur, c.restart?.quantum ? { psi: c.restart.quantum, time: c.restart.time, steps: c.restart.steps } : undefined);
      this.rhoMean = this.quantum.rhoMean;
      this.device.queue.writeBuffer(this.clock, 0, clockState(c, c.restart?.time ?? 0, c.restart?.steps ?? 0));
      this.writeParams();
      this.showQuantum(true);
      return;
    }
    this.prsFresh = true;
    const c = this.cfg;
    const n = this.n;
    const { nx, ny, nz } = this;
    const cells = nx * ny * nz;
    const eos = makeEos(c.eos, c.eosParams);
    const fn = c.problem.init(n, eos, c.ndim, c.params);
    const sph = spherical(c) ? sphGrid(c) : null;
    // A spherical run's point masses sit at the origin: their pull joins the monopole field
    // (gravity/sph_monopole.wgsl), and they are not kept as particles.
    const masses = sph ? [] : initialMasses(c, this.dx);
    this.centralGM = sph ? initialMasses(c, this.dx).reduce((a, m) => a + m.gm, 0) : 0;
    this.nMasses = this.nOwnMasses = masses.length;
    this.device.queue.writeBuffer(this.bh, 0, packMasses(masses, frameTrack(c, masses)));
    // Light particles: the problem's, before the potential is solved (setState) and their
    // accelerations taken from it.
    const parts = initialParticles(c, this.dx).data;
    this.particles?.set(parts);
    // The deposit's fixed point: the heaviest particle's whole mass in one cell.
    const vol = this.dx ** c.ndim;
    // (With sinks and no particle of mass yet, the sinks' threshold: a sink starts with about that in a cell.)
    this.particles?.setDepositScale(particleMassMax(parts) / vol || (sinkThreshold(c, this.dx) ?? 1));
    this.massiveParticles = particleMassMax(parts) > 0 || !!c.problem.sinks;
    this.debrisBuf?.reset(c.restart?.debris);
    const u1 = new Float32Array(cells * 4);
    const u2 = new Float32Array(cells * 4);
    const G = this.speciesGroups;
    const sp = new Float32Array(cells * 4 * G);
    const kc = this.compCoeffs;
    const km = kc ? new Float32Array(cells * 4) : undefined;
    const lo = domainLo(c);
    // The magnetic field on the faces, and its energy in each cell's total.
    const faces = mhdOn(c) ? initialFaces(c, n, nz, this.dx) : null;
    // Each cell's B^2 / 2, which a star's settling (it rebuilds E) adds back.
    const emag = faces ? new Float32Array(cells) : null;
    let mass = 0;
    let o = 0;
    // Radiation (radiation/init.ts): (E, F) per cell, and what the flux's diffusion value needs.
    const radOn = radiationOn(c);
    const rad = radOn ? new Float32Array(cells * 4) : null;
    const radRho = radOn ? new Float32Array(cells) : null;
    const radT = radOn ? new Float32Array(cells) : null;
    const radGiven = radOn ? new Uint8Array(cells) : null;
    this.solids = false;
    this.nSources = 0;
    this.device.queue.writeBuffer(this.sources, 0, packSources([], this.cfg.ndim));
    // Partly filled cells: which cells are solid comes from the cut geometry (hydro/cut.ts).
    const cutMarks = cutOn(c) && !c.restart ? this.cutGeometry().solid : null;
    // A gas stored as its deviation from a reference (hydro/refstate.ts): each cell's density,
    // internal energy and kinetic energy in double precision, which the reference is built from
    // and taken from before anything is rounded to single precision.
    const dev = refOn(c) ? { rho: new Float64Array(cells), eint: new Float64Array(cells), ke: new Float64Array(cells) } : null;
    const sr = relativistic(c);
    const hole = metricOf(c);
    this.ref = null;
    // The equations of state of the cells' compositions, one for each (eosForMoments).
    let eosOf: ((k: readonly number[]) => Eos) | undefined;
    for (let k = 0; k < nz; k++) {
      // (A 3D spherical run's third coordinate is phi.)
      const z = nz === 1 ? 0 : sph ? sph.phi(k) : (k + 0.5) * this.dx + lo[2];
      for (let j = 0; j < ny; j++) {
        // (A spherical run's init takes (r, theta).)
        // (A 1D run's line is y = z = 0, as a 2D run's plane is z = 0.)
        const y = sph ? sph.theta(j) : ny === 1 ? 0 : (j + 0.5) * this.dx + lo[1];
        for (let i = 0; i < nx; i++, o += 4) {
          const x = sph ? sph.r(i) : (i + 0.5) * this.dx + lo[0];
          const w = fn(x, y, z);
          // Where the species set the equation of state, the cell's own.
          let ce = eos;
          if (km) {
            const m = mixMoments(kc!, w.X);
            km.set(m, o);
            ce = (eosOf ??= eosForMoments(c.eos, c.eosParams, hydrogenParticles(c.problem.composition)))(m);
          }
          const p = ce.hasEnergy ? w.p : ce.pressure(w.rho, 0);
          let eint = ce.eintFromP(w.rho, p);
          if (rad) {
            // The problem's pressure is the gas's and the radiation's: split where the equation
            // of state had a radiation term of its own; E = a T^4 unless given.
            const q = o / 4;
            // (A cell that gives its radiation, as a snapshot's do, gives the gas's pressure alone.)
            const sp = w.erad === undefined ? splitPressure(c, ce, w.rho, p, km ? [...km.subarray(o, o + 4)] : undefined, km ? hydrogenParticles(c.problem.composition) : undefined) : { eint, T: ce.temperature(w.rho, eint) };
            eint = sp.eint;
            radRho![q] = w.rho;
            radT![q] = sp.T;
            rad[o] = w.erad ?? c.radA * sp.T ** 4;
            if (w.frad) {
              rad.set(w.frad, o + 1);
              radGiven![q] = 1;
            }
          }
          // With partly filled cells, a cell is solid only where it holds no gas (hydro/cut.ts):
          // one the surface crosses is gas whatever side its center is on, at rest where it was painted solid.
          let mark = cutMarks ? cutMarks[o / 4] || (w.fixed ? -1 : 0) : cellMark(w);
          // On a hole's metric: its place from the hole, and the cells held inside the excised
          // sphere and beyond the outer one (as fixed cells are: gr/metric.wgsl gr_held).
          // (An (R, z) run is the plane y = 0, its vectors along (R, z, phi): gr/metric.wgsl gr_xc.)
          // (A stored metric, gr/stored.ts: the metric of this cell's center.)
          const sm: StoredMetric | null = hole?.stored ? hole.stored(x - hole.pos[0], y - hole.pos[1], z - hole.pos[2]) : null;
          let gm = hole && !sm ? metricAt({ mass: hole.mass, spin: hole.spin }, cylindrical(c) ? [x - hole.pos[0], 0, y - hole.pos[1]] : [x - hole.pos[0], y - hole.pos[1], z - hole.pos[2]]) : null;
          if (gm && cylindrical(c)) gm = { ...gm, l: [gm.l[0], gm.l[2], gm.l[1]] };
          if (gm && !mark && (gm.r < hole!.excise || gm.r > hole!.outer)) mark = -1;
          if (sm && !mark) {
            const rk = ksRadius({ mass: hole!.mass, spin: hole!.spin }, [x - hole!.pos[0], y - hole!.pos[1], z - hole!.pos[2]]);
            if (rk < hole!.excise || rk > hole!.outer || 1 + sm.alpha1 < hole!.lapseFloor) mark = -1;
          }
          if (mark) this.solids = true;
          const go = mark > 0 ? 0 : 1; // the gas kept inside an obstacle is at rest
          u1[o] = w.rho;
          u1[o + 1] = w.rho * w.vx * go;
          u1[o + 2] = w.rho * w.vy * go;
          u1[o + 3] = w.rho * w.vz * go;
          u2[o] = eint + 0.5 * w.rho * (w.vx * w.vx + w.vy * w.vy + w.vz * w.vz) * go;
          if (faces) {
            const B = cellField(c, faces, n, nz, i, j, k);
            emag![o / 4] = 0.5 * (B[0] * B[0] + B[1] * B[1] + B[2] * B[2]);
            u2[o] += emag![o / 4];
          }
          u2[o + 1] = eint;
          u2[o + 2] = w.rho * w.s;
          u2[o + 3] = mark;
          // Special relativity: the state (D, S, tau) of the setup's (rho, v, p), and e beside it.
          if (sr) {
            let vx = w.vx * go;
            let vy = w.vy * go;
            let vz = w.vz * go;
            // (Inside the excised sphere, held and never evolved, gas the setup moves faster than
            // the slicing's observers can see is held at rest to them: near the hole's center any
            // speed is, and a region moving at 0.7 over the box made the load throw.)
            if (gm && mark === -1 && gm.r < hole!.excise && !(vx * vx + vy * vy + vz * vz + 2 * gm.H * (gm.l[0] * vx + gm.l[1] * vy + gm.l[2] * vz) ** 2 < 1)) vx = vy = vz = 0;
            const v2 = vx * vx + vy * vy + vz * vz;
            if (!(v2 < 1)) throw new Error(`Special relativity: the gas at (${x.toPrecision(3)}, ${y.toPrecision(3)}, ${z.toPrecision(3)}) moves at ${Math.sqrt(v2).toPrecision(4)}, not below the speed of light (1 in code units)`);
            const W = 1 / Math.sqrt(1 - v2);
            // (On a metric the setup's velocity is the normal observer's, v = u~ / W with the
            // metric's W: gamma_ij v^i v^j < 1.)
            let s = primToCons({ rho: w.rho, u: [W * vx, W * vy, W * vz], p }, c.eosParams.gamma);
            if (sm) {
              const gc = storedCons(w.rho, [vx, vy, vz], p, sm, c.eosParams.gamma);
              s = { D: gc.D, S: gc.S, tau: gc.E, e: p / (c.eosParams.gamma - 1) };
            } else if (gm) {
              const vl = gm.l[0] * vx + gm.l[1] * vy + gm.l[2] * vz;
              const g2 = v2 + 2 * gm.H * vl * vl;
              if (!(g2 < 1)) throw new Error(`General relativity: the gas at (${x.toPrecision(3)}, ${y.toPrecision(3)}, ${z.toPrecision(3)}) moves at ${Math.sqrt(g2).toPrecision(4)} to the observers of the slicing, not below the speed of light (1 in code units)`);
              const Wg = 1 / Math.sqrt(1 - g2);
              // (With a field, mhd/rel.wgsl: the momentum and the energy hold its part, with the
              // cell's field, the mean of its faces.)
              // A held cell stores its gas without a field (mhd/common.wgsl mhd_prim_field).
              const B = faces && mark !== -1 ? cellField(c, faces, n, nz, i, j, k) : [0, 0, 0];
              const gc = grPrimToCons({ rho: w.rho, u: [Wg * vx, Wg * vy, Wg * vz], p, B: [B[0], B[1], B[2]] }, gm, c.eosParams.gamma);
              s = { D: gc.D, S: gc.S, tau: gc.E, e: p / (c.eosParams.gamma - 1) };
            } else if (faces) {
              const B = cellField(c, faces, n, nz, i, j, k);
              const mc = grPrimToCons({ rho: w.rho, u: [W * vx, W * vy, W * vz], p, B: [B[0], B[1], B[2]] }, FLAT, c.eosParams.gamma);
              s = { D: mc.D, S: mc.S, tau: mc.E, e: p / (c.eosParams.gamma - 1) };
            }
            u1[o] = s.D;
            u1[o + 1] = s.S[0];
            u1[o + 2] = s.S[1];
            u1[o + 3] = s.S[2];
            u2[o] = s.tau;
            u2[o + 1] = s.e;
            u2[o + 2] = s.D * w.s;
            mass += s.D - w.rho;
          }
          if (dev) {
            dev.rho[o / 4] = w.rho;
            dev.eint[o / 4] = eint;
            dev.ke[o / 4] = 0.5 * w.rho * (w.vx * w.vx + w.vy * w.vy + w.vz * w.vz) * go;
          }
          // (Special relativity: the species ride on D = rho W, as the passive scalar does.)
          if (G) packSpecies(sp, o, cells * 4, G, sr ? u1[o] : w.rho, w.X);
          mass += w.rho;
        }
      }
    }
    if (dev) {
      const gamma = c.eosParams.gamma;
      const ref = buildReference(c.reference as 'uniform' | 'column', [nx, ny, nz], dev.rho, dev.eint.map((e) => (gamma - 1) * e), gamma, uniformField(c), this.dx);
      if (typeof ref === 'string') throw new Error(`Reference state: ${ref}`);
      this.ref = ref;
      for (let q = 0, o = 0; q < cells; q++, o += 4) {
        const [rr, , er] = refAt(ref, [nx, ny, nz], q);
        const ed = dev.eint[q] - er;
        u1[o] = dev.rho[q] - rr;
        u2[o] = ed + dev.ke[q];
        u2[o + 1] = ed;
      }
    }
    // (A periodic box subtracts the mean of the gas's density and the particles'.)
    this.setState(u1, u2, mass / cells + particleMassSum(parts) / (cells * this.dx ** c.ndim));
    if (faces) this.mhd!.setFaces(faces);
    if (rad) {
      diffusionFlux(c, [nx, ny, nz], this.dx, rad, radRho!, radT!, radGiven!);
      this.rad!.set(rad);
      this.rad!.resetEscaped();
    }
    if (G) {
      this.speciesCur = 0;
      writeTexture(this.device, this.species[0], nx, 4, sp, nz * G, ny);
      if (km) writeTexture(this.device, this.comp!, nx, 4, km, nz, ny);
    }
    // The clock (clockState), at the snapshot's time for a restart.
    this.device.queue.writeBuffer(this.clock, 0, clockState(c, c.restart?.time ?? 0, c.restart?.steps ?? 0));
    if (this.li) this.li.fresh = true;
    this.startSettling(u1, u2, emag);
    if (this.together) {
      // A star: the metric back to its data.
      // (From a saved state: back to it, the metric too.)
      if (c.restart) this.resumeTogether(c.restart.spacetime);
      else {
        this.together.metric.set(c.metric!.together!.data);
        this.together.restart();
      }
      this.togetherTallies = this.noTallies();
    }
  }

  get preparing(): boolean {
    return this.settling || this.spacetimeResetting;
  }
  private spacetimeResetting = false;

  /**
   * Settle a star into the grid's own hydrostatic balance: no steps are taken until it has.
   * A reset meanwhile abandons it.
   */
  private startSettling(u1: Float32Array, u2: Float32Array, emag: Float32Array | null = null) {
    const s = this.newSettling();
    if (s) this.settleCells(s.set, u1, u2, s.eos, emag ? (_s, q) => emag[q] : undefined, s.epoch, true);
  }

  /**
   * Settle the star `star` just placed with the star tool (placeStar) among the gas that is
   * there. Returns why not, if it cannot be settled; '' once it has been.
   */
  async settleStar(star: PlacedStar): Promise<string> {
    const c = this.cfg;
    if (!c.wellBalanced || !this.selfGravity) return 'it needs self-gravity and the well-balanced scheme';
    const epoch = ++this.settleEpoch;
    const { u1, u2 } = await this.readState();
    if (epoch !== this.settleEpoch) return '';
    const eos = makeEos(c.eos, c.eosParams);
    const placed = placedSettling(star, c.G, this.cellsOf(u1, u2), eos.pressure, c.problem.box);
    if (typeof placed === 'string') return placed;
    const set = inFrame(placed, rotationOf(c));
    const rest = this.fieldEnergy(u1, u2);
    this.settleCells(set, u1, u2, eos, rest ? (st, q) => (st.rewrote[q] ? rest[q] : 0) : undefined, epoch);
    await this.settled;
    return '';
  }

  /** The grid's cells and this state of them, for settling. */
  private cellsOf(u1: Float32Array, u2: Float32Array): SettleCells {
    // (With mirrors each cell stands for 2^k: problems/settle.ts SettleCells.vol.)
    const unfold = 2 ** mirrors(this.cfg);
    const mirror = this.cfg.symmetry;
    const vol = this.dx ** 3 * unfold;
    const { nx, ny } = this;
    const lo = domainLo(this.cfg);
    const at = (i: number, a: number) => (i + 0.5) * this.dx + lo[a];
    // In (R, z), (R, z, 0), and a cell is a ring of 2 pi R dx^2: the settling's sums are of
    // volumes, so a star on the axis settles as a body of revolution (plan E5).
    if (this.cfg.problem.geometry === 'cylindrical') {
      const area = 2 * Math.PI * this.dx * this.dx;
      return { count: u1.length / 4, pos: (q) => [at(q % nx, 0), at(Math.floor(q / nx) % ny, 1), 0], vol: (q) => area * at(q % nx, 0) * unfold, u1, u2, mirror };
    }
    return {
      count: u1.length / 4,
      pos: (q) => [at(q % nx, 0), at(Math.floor(q / nx) % ny, 1), at(Math.floor(q / (nx * ny)), 2)],
      vol: () => vol,
      u1,
      u2,
      mirror,
    };
  }

  /** The rounds of a settling on the state (u1, u2), which is the grid's. `emag`: magnetic energy to add to a cell's E afterward. */
  private settleCells(set: Settling, u1: Float32Array, u2: Float32Array, eos: Eos, emag: ((s: Settler, q: number) => number) | undefined, epoch: number, fresh = false) {
    const cells = this.cellsOf(u1, u2);
    const omega0 = set.binary?.omega;
    this.settle(epoch, async () => {
      let peak = 0;
      for (let o = 0; o < u1.length; o += 4) peak = Math.max(peak, u1[o]);
      const settler = new Settler(set, cells);
      this.settleLog = [];
      for (let round = 0; round < SETTLE_ROUNDS; round++) {
        setLoadStage(settleStage(round));
        const phi = await this.readPotential();
        if (epoch !== this.settleEpoch) return;
        const change = settler.round(phi);
        this.settleLog.push(change / peak);
        writeTexture(this.device, this.state[this.cur][0], this.nx, 4, u1, this.nz, this.ny);
        this.refreshPotential();
        if (change < (set.tol ?? SETTLE_TOL) * peak) break;
      }
      // (With radiation, the settled pressure is the gas's and the radiation's: split as the
      // initial conditions split it, radiation/init.ts.)
      settler.finish(this.rad ? (rho, p) => splitPressure(this.cfg, eos, rho, p).eint : eos.eintFromP);
      // The settled E is the gas's own: a magnetic field's energy goes back in.
      if (emag) for (let q = 0; q < cells.count; q++) u2[4 * q] += emag(settler, q);
      if (fresh && this.cfg.problem.heat) heatCells(this.cfg.problem.heat(this.cfg.params, eos), cells);
      writeTexture(this.device, this.state[this.cur][0], this.nx, 4, u1, this.nz, this.ny);
      writeTexture(this.device, this.state[this.cur][1], this.nx, 4, u2, this.nz, this.ny);
      if (this.rad) await this.settledRadiation(u1, u2, eos, fresh ? null : settler.rewrote);
      this.refreshPotential();
      this.adoptOrbit(set, omega0);
    });
  }

  /**
   * With radiation, after a settling: E = a T^4 at the settled gas's temperature and F its
   * diffusion value (radiation/init.ts), in every cell, or only in those the settling rewrote.
   */
  private async settledRadiation(u1: Float32Array, u2: Float32Array, eos: Eos, rewrote: ArrayLike<boolean | number> | null) {
    const rad = this.rad!;
    const c = this.cfg;
    const cells = u1.length / 4;
    const R = rewrote ? await rad.read() : new Float32Array(cells * 4);
    const rho = new Float32Array(cells);
    const T = new Float32Array(cells);
    const given = new Uint8Array(cells);
    for (let q = 0; q < cells; q++) {
      rho[q] = u1[4 * q];
      T[q] = eos.temperature(Math.max(rho[q], c.rhoFloor), u2[4 * q + 1]);
      if (rewrote && !rewrote[q]) given[q] = 1;
      else R[4 * q] = c.radA * T[q] ** 4;
    }
    diffusionFlux(c, [this.nx, this.ny, this.nz], this.dx, R, rho, T, given);
    rad.set(R);
  }

  /** Replace the state with raw conserved arrays (rho, m), (E, e_int, rho s, 0). */
  setState(u1: Float32Array, u2: Float32Array, rhoMean: number) {
    const d = this.device;
    const { nx, ny, nz } = this;
    this.cur = 0;
    this.rhoMean = rhoMean;
    this.prsFresh = true;
    this.pRef = 0;
    if (implicitPressure(this.cfg) && eosHasEnergy(this.cfg.eos)) {
      // The mean pressure of the gas: what the solve's pressure is measured from.
      const eos = makeEos(this.cfg.eos, this.cfg.eosParams);
      let sum = 0;
      let count = 0;
      let lo = Infinity;
      let hi = 0;
      for (let o = 0; o < u1.length; o += 4) {
        if (u2[o + 3] !== 0) continue;
        const p = eos.pressure(u1[o], u2[o + 1]);
        sum += p;
        lo = Math.min(lo, p);
        hi = Math.max(hi, p);
        count++;
      }
      // Where the pressure spans decades (a stratified gas) no one reference serves, and none
      // is taken: single precision then holds each cell's pressure to its own size.
      this.pRef = count && hi < 4 * lo ? sum / count : 0;
    }
    writeTexture(d, this.state[0][0], nx, 4, u1, nz, ny);
    writeTexture(d, this.state[0][1], nx, 4, u2, nz, ny);
    if (this.selfGravity) writeTexture(d, this.mg.phi, nx, 1, new Float32Array(nx * ny * nz), nz, ny);
    d.queue.writeBuffer(this.clock, 0, clockState(this.cfg));
    if (this.li) this.li.fresh = true;
    writeDrive(d, this.cfg.driving, this.cfg.ndim, this.cfg.problem.box);
    this.writeParams();
    this.refreshPotential();
    this.stampMoving();
  }

  /** Solve for the potential of the current state from the current guess. */
  solvePotential(cycles: number) {
    if (!this.selfGravity) return;
    const enc = this.device.createCommandEncoder();
    const pass = beginPass(enc);
    if (this.sphMono) {
      this.device.queue.writeBuffer(this.sphMono.buf, 0, new Float32Array([this.centralGM, isSelfGravity(this.cfg.gravity) ? 1 : 0, 0, 0]));
      this.encodeMonopole(pass, this.cur);
      this.encodeMonopole(pass, this.cur);
      pass.end();
      this.device.queue.submit([enc.finish()]);
      return;
    }
    this.encodeDeposit(pass);
    this.mg.encodeSource(pass, this.cur, this.cfg.gravity === 'isolated');
    for (let i = 0; i < cycles; i++) this.mg.encodeVCycle(pass);
    pass.end();
    this.device.queue.submit([enc.finish()]);
  }

  /** Call after changing the gravity mode or G at run time. */
  refreshPotential() {
    if (this.quantum) {
      this.quantum.configure(this.fdmSettings());
      this.quantum.refreshPotential(this.cur);
      return;
    }
    if (!this.fieldOn) {
      // No field to read: the particles' accelerations are the uniform field's, the masses' and the frame's.
      if (this.particles) {
        const enc = this.device.createCommandEncoder();
        const pass = beginPass(enc);
        this.particles.encodeKick(pass, false, this.cur);
        pass.end();
        this.device.queue.submit([enc.finish()]);
      }
      return;
    }
    this.solvePotential(16);
    const enc = this.device.createCommandEncoder();
    if (this.selfGravity && !this.sphMono) this.copyPhiToOld(enc);
    const pass = beginPass(enc);
    // No step is being taken: the masses' accelerations are evaluated, nothing more.
    if (this.massPasses) this.encodeMassKick(pass, this.cur, false);
    // (A spherical run's monopole has written the field already.)
    if (!this.sphMono) this.encodeField(pass);
    this.particles?.encodeKick(pass, false, this.cur);
    pass.end();
    this.device.queue.submit([enc.finish()]);
  }

  protected get selfGravity(): boolean {
    // (A spherical run's monopole holds its point masses' pull too.)
    if (spherical(this.cfg)) return isSelfGravity(this.cfg.gravity) || this.centralGM !== 0;
    // (A 1D run's is a prefix sum: lineGravity.)
    if (this.cfg.ndim === 1) return isSelfGravity(this.cfg.gravity);
    // (An axisymmetric run solves for its potential in (R, z): gravity/stencil.wgsl.)
    return isSelfGravity(this.cfg.gravity) && (this.cfg.ndim === 3 || cylindrical(this.cfg));
  }

  /**
   * A spherical run's gravity from the state at `parity`: the shells' masses, their prefix sum,
   * the field and potential textures (gravity/sph_monopole.wgsl). The previous potential moves
   * to its place first: encoding it twice leaves the two the same.
   */
  private encodeMonopole(pass: GPUComputePassEncoder, parity: number) {
    const m = this.sphMono!;
    const n = this.n;
    pass.setPipeline(m.shells);
    pass.setBindGroup(0, m.g[parity][0]);
    pass.dispatchWorkgroups(Math.ceil(n / 64));
    pass.setPipeline(m.enclose);
    pass.setBindGroup(0, m.g[parity][1]);
    pass.dispatchWorkgroups(1);
    pass.setPipeline(m.field);
    pass.setBindGroup(0, m.g[parity][2]);
    pass.dispatchWorkgroups(Math.ceil(n / 8), Math.ceil(n / 8), 1);
  }

  /** The gravity field texture is in use: by self-gravity, point masses or both. */
  private get fieldOn(): boolean {
    return this.selfGravity || this.hasMasses;
  }

  /**
   * Reduce the masses' pull on the gas of the given parity and what their sinks take from it,
   * then finish their step (`live`) or only evaluate their accelerations.
   */
  private encodeMassKick(pass: GPUComputePassEncoder, parity: number, live: boolean) {
    // The light particles' pull on the masses, where both are now.
    if (this.hasMasses) this.particles?.encodeHeavy(pass);
    this.redBh.encode(pass, parity, this.nMasses);
    this.redFrame?.encode(pass, parity);
    pass.setPipeline(live ? this.pBhKick : this.pBhEval);
    pass.setBindGroup(0, live ? this.gBhKick : this.gBhEval);
    pass.dispatchWorkgroups(1);
  }

  /** First stage of the timestep reduction: the signal rates of the state at `parity`. */
  private encodeRates(pass: GPUComputePassEncoder, parity: number) {
    if (this.mhd) {
      this.mhd.encodeRates(pass, parity, this.rad?.cur ?? 0);
      return;
    }
    pass.setPipeline(this.pPrim);
    pass.setBindGroup(0, this.primGroup(parity));
    this.overCells(pass);
  }

  /** The timestep rates' bind group for the state at `parity` (and the radiation as it is now). */
  private primGroup(parity: number): GPUBindGroup {
    return this.gPrim[2 * parity + (this.rad?.cur ?? 0)];
  }

  protected censusBindings(): Record<number, Bindable> {
    return { 3: this.mg.phi.createView() };
  }

  protected overCells(pass: GPUComputePassEncoder) {
    pass.dispatchWorkgroups(Math.ceil(this.nx / 8), Math.ceil(this.ny / 8), Math.ceil(this.nz / 4));
  }

  /** Acceleration and half-step potential from the current and previous potentials. */
  private encodeField(pass: GPUComputePassEncoder) {
    pass.setPipeline(this.pField);
    pass.setBindGroup(0, this.gField);
    this.overCells(pass);
  }

  private copyPhiToOld(enc: GPUCommandEncoder) {
    enc.copyTextureToTexture({ texture: this.mg.phi }, { texture: this.mg.phiOld }, [this.nx, this.ny, this.nz]);
  }

  /** Encode `count` full steps: primitives, timestep, predictor, update, then gravity if enabled. */
  encodeSteps(enc: GPUCommandEncoder, count: number): number {
    if (this.settling) return 0; // a star is still being settled
    if (this.together && !this.togetherInside) return this.stepTogether(count);
    if (this.quantum) {
      // (At its stop it takes none, but counts one held step as the gas does past its end time,
      // so that a caller reads the clock back and sees dt = 0.)
      const k = this.quantum.encodeSteps(enc, count, this.quantumStop(), this.cur, this.cfg.tFrame ?? Infinity);
      this.showQuantum();
      if (k > 0) this.packs.stepped(enc, k);
      return k > 0 ? k : count > 0 ? 1 : 0;
    }
    if (this.spacetime) {
      // (Its steps read the holes back between them: they run on their own, and none is counted here.)
      if (!this.spacetimeHeld()) this.advanceSpacetime(count);
      else this.showSpacetime();
      return 0;
    }
    const selfGravity = this.selfGravity;
    // (A rotating frame needs the correction pass for its centrifugal kick and closing turn, and
    // comoving coordinates for the second half of the expansion drag.)
    const anyGravity = this.fieldOn || uniformField(this.cfg).some((g) => g !== 0) || rotating(this.cfg) || !!cosmologyOf(this.cfg) || !!this.cfg.problem.galaxy;
    syncScale(enc, this.cfg, this.clock, this.params, this.bh);
    // The Layzer-Irvine integral started from the state as it stands, before its first step.
    if (this.li?.fresh) this.encodeLayzerIrvine(enc);
    for (let i = 0; i < count; i++) {
      const p = this.cur;
      let pass = beginPass(enc);
      if (this.prs && this.prsFresh) {
        pass.setPipeline(this.pPsInit!);
        pass.setBindGroup(0, this.gPsInit[p]);
        this.overCells(pass);
        this.prsFresh = false;
      }
      this.encodeRates(pass, p);
      this.redDt.encode(pass);
      pass.setPipeline(this.pClock);
      pass.setBindGroup(0, this.gClock);
      pass.dispatchWorkgroups(1);
      // Light particles: the opening half kick and the drift to the step's end, so that their
      // mass is where it will be when the potential is solved (plans/hybrid-particles.md 3.3).
      this.particles?.encodeDrift(pass);
      if (this.mhd) {
        // Ideal MHD: its own two-stage step, with gravity's first half kick and cooling in it
        // (mhd/update.wgsl); the second half kick follows below as for the gas alone.
        this.mhd.encode(pass, p);
      } else {
        this.pPredict!.encode(pass, this.gPredict[p]);
        this.pUpdate!.encode(pass, this.gUpdate[p]);
      }
      // (With implicit pressure the second of the two species passes waits for the correction.)
      const speciesPass = (pipe: GPUComputePipeline, g: GPUBindGroup) => {
        pass.setPipeline(pipe);
        pass.setBindGroup(0, g);
        pass.dispatchWorkgroups(Math.ceil(this.nx / 8), Math.ceil(this.ny / 8), Math.ceil(this.nz / 4));
      };
      if (this.pSpecies) {
        const q = this.speciesCur;
        speciesPass(this.pSpeciesPredict!, this.gSpeciesPredict[p][q]);
        if (!this.prs) {
          speciesPass(this.pSpecies, this.gSpecies[p][q]);
          this.speciesCur = 1 - q;
        }
      }
      // Implicit pressure with self-gravity: the potential of the advected density, before the
      // pressure passes, whose face kicks take it as it is (gravity/field.wgsl). The gas the kicks
      // act on is then the gas the potential is of. With the potential of the step before
      // extrapolated half a step instead, a star crossing the grid at 0.8 of a cell a step was
      // pulled back toward where its field lagged it, and lost 10% of its momentum in a
      // dynamical time.
      const early = !!this.prs && selfGravity && !this.sphMono;
      if (early) {
        this.mg.encodeAdvance(pass);
        this.encodeDeposit(pass);
        this.mg.encodeSource(pass, 1 - p, this.cfg.gravity === 'isolated');
        for (let v = 0; v < this.vcycles; v++) this.mg.encodeVCycle(pass);
        this.encodeField(pass);
      }
      if (this.prs) {
        // Implicit pressure: the equation from the old state (parity p) and the advected one
        // (parity 1 - p), the solve, and the correction back into parity p.
        // (Moving bodies with fractions: where they will be at the step's end, for the solve.)
        if (this.moving?.gf) this.encodeMovingStamp(pass, p);
        this.encodeCutAdvected(pass, 1 - p);
        pass.setPipeline(this.pPsSource!);
        pass.setBindGroup(0, this.gPsSource[p]);
        this.overCells(pass);
        this.prs.encodeCoarsen(pass);
        this.prs.encodeSolve(pass, this.cfg.pressureCycles);
        pass.setPipeline(this.pPsCorrect!);
        pass.setBindGroup(0, this.gPsCorrect[p]);
        this.overCells(pass);
        this.encodeCut(pass, p);
        if (this.pSpecies) {
          speciesPass(this.pSpecies, this.gSpeciesFinal[p][this.speciesCur]);
          this.speciesCur = 1 - this.speciesCur;
        }
      }
      // (With implicit pressure the final state is in parity p already, and the potential is its.)
      const gp = this.prs ? p : 1 - p;
      // Radiation carried with the gas, by the update's mass fluxes (radiation/advect.wgsl).
      this.rad?.encodeAdvect(pass, p);
      if (selfGravity && this.sphMono) {
        this.encodeMonopole(pass, 1 - p);
      } else if (selfGravity && !early) {
        // Keep the old potential and solve for that of the updated density, from the old one
        // extrapolated in time (gravity/advance.wgsl).
        this.mg.encodeAdvance(pass);
        this.encodeDeposit(pass);
        this.mg.encodeSource(pass, gp, this.cfg.gravity === 'isolated');
        for (let v = 0; v < this.vcycles; v++) this.mg.encodeVCycle(pass);
      }
      if (this.massPasses) {
        // Move the masses to the new time, then their pull on the updated gas and what their
        // sinks take from it (removed in the correction pass below).
        // (With implicit pressure they are given what the correction gave the advected gas, and
        // drift within the kick's pass: gravity/bh_kick.wgsl.)
        if (!this.prs) {
          pass.setPipeline(this.pBhDrift);
          pass.setBindGroup(0, this.gBhDrift);
          pass.dispatchWorkgroups(1);
        }
        this.encodeMassKick(pass, 1 - p, true);
      }
      if (this.fieldOn && !this.sphMono) this.encodeField(pass);
      // Light particles: their accelerations in the new field, and the closing half kick.
      this.particles?.encodeKick(pass, true, 1 - p);
      if (this.prs) {
        // (The state is back in parity p: the pressure passes ran before the potential's solve, above.)
      } else if (anyGravity) {
        // Second half kick, with the acceleration of the updated state; sinks claim the cells
        // they take gas from first, and are given it after (particles/sink_claim.wgsl).
        this.particles?.encodeClaim(pass);
        pass.setPipeline(this.pCorrect);
        pass.setBindGroup(0, this.gCorrect[p]);
        this.overCells(pass);
        this.particles?.encodeFinalize(pass);
        if (this.mhd) {
          // The state is back in parity p; its faces follow it.
          pass.end();
          this.mhd.copyFaces(enc, 1 - p, p);
          pass = beginPass(enc);
        }
      } else {
        this.cur = 1 - p;
      }
      if (this.rad) {
        // The radiation sweeps, then the gas's side of them folded into the other parity.
        this.rad.encodeSweeps(pass, this.cur);
        if (this.mhd) {
          // The radiation does not touch the field: the faces follow the state to the other parity.
          pass.end();
          this.mhd.copyFaces(enc, this.cur, 1 - this.cur);
          pass = beginPass(enc);
        }
        this.cur = 1 - this.cur;
      }
      if (this.burn) {
        // Burn the step's end state into the other parities (burn/burn.ts).
        this.burn.encode(pass, this.cur, this.speciesCur);
        if (this.mhd) {
          // The burnt state is in the other parity; its faces follow it.
          pass.end();
          this.mhd.copyFaces(enc, this.cur, 1 - this.cur);
          pass = beginPass(enc);
        }
        this.cur = 1 - this.cur;
        this.speciesCur = 1 - this.speciesCur;
      }
      // Moving bodies: where they are at the step's end, and the cells that changed kind.
      this.encodeMoving(pass, !!this.moving?.gf);
      pass.end();
      syncScale(enc, this.cfg, this.clock, this.params, this.bh);
      if (this.li) this.encodeLayzerIrvine(enc);
      // A frame tapped from the steps, if one is due (setStreamTap).
      this.packs.stepped(enc, 1);
    }
    return count;
  }

  submitted() {
    this.packs.submitted();
    this.burn?.poll?.();
  }

  stepsResume(): Promise<void> | null {
    return this.spacetimeWork;
  }

  encodeBrush(enc: GPUCommandEncoder, op: BrushOp) {
    const pass = this.beginBrush(enc, op, (p) => this.mhd!.encodeFieldBrush(p, this.cur));
    if (!pass) return;
    pass.end();
    // A brush leaves the field as it is: the faces go along to the brushed state's parity.
    this.mhd?.copyFaces(enc, this.cur, 1 - this.cur);
    this.cur = 1 - this.cur;
  }

  async placeStar(op: BrushOp) {
    const enc = this.device.createCommandEncoder();
    this.encodeBrush(enc, op);
    this.device.queue.submit([enc.finish()]);
  }

  readGasLumps() {
    this.lumpReader ??= new LumpReader(this.device, 'gravity/lumps.wgsl');
    const k = lumpGrid(this.n, this.nz);
    this.device.queue.writeBuffer((this.lumpGrid ??= this.device.createBuffer({ size: 16, usage: GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST })), 0, new Uint32Array([...k, 0]));
    const [u1, u2] = this.state[this.cur];
    return this.lumpReader.read(k[0] * k[1] * k[2], { 0: this.params, 1: u1.createView(), 2: u2.createView(), 3: this.lumpGrid }, (pass) =>
      pass.dispatchWorkgroups(Math.ceil(k[0] / 4), Math.ceil(k[1] / 4), Math.ceil(k[2] / 4)),
    );
  }
  private lumpGrid?: GPUBuffer;
  protected packMesh() {
    return uniformMesh([this.nx, this.ny, this.nz]);
  }

  async probe(f: [number, number, number], opts?: { stencil?: boolean }): Promise<CellProbe | null> {
    // Fractions of the computed box along each axis (domain.ts boxFrac): of half the box along
    // a halved mirrored axis (gridDims).
    const dims = this.displayDims;
    const cell = (x: number, a: number) => Math.min(dims[a] - 1, Math.max(0, Math.floor(x * dims[a])));
    const index = [cell(f[0], 0), cell(f[1], 1), cell(f[2], 2)];
    const sm = this.storedMetric;
    const [u1, u2, ...mt] = await readTexels(this.device, [...this.state[this.cur], ...(sm ? sm.fields : [])], index as [number, number, number]);
    const lo = domainLo(this.cfg);
    const pos = index.map((i, a) => (i + 0.5) * this.dx + lo[a]) as [number, number, number];
    if (this.nz === 1) pos[2] = 0;
    const t = this.state[this.cur][0];
    const stencil = opts?.stencil
      ? await readStencil(this.device, this.state[this.cur], index as [number, number, number], [0, 0, 0], [t.width - 1, t.height - 1, t.depthOrArrayLayers - 1], {
          gfield: this.gfield, heat: this.heat, rad: this.rad?.R[this.rad.cur],
          faces: this.mhd?.faces[this.cur], facesWrap: [0, 1, 2].map((a) => this.cfg.bcLo[a] === 0 && !(a === 0 && !!this.cfg.problem.shear)),
          // Groups stacked along z, nz texels apart.
          species: this.speciesGroups > 0 ? { texture: this.species[this.speciesCur], count: this.cfg.problem.species?.length ?? 0, offset: (g) => [0, 0, g * this.nz] } : null,
          bh: this.bh, metric: sm?.targets,
        })
      : undefined;
    if (stencil && this.cfg.problem.damping) {
      this.dampProbe ??= DampProbe.create(this.device, hydroSlots(this.cfg), this.params, this.clock);
      stencil.damp = await (await this.dampProbe).at(pos, this.dx);
    }
    // A metric that evolves: its own fields about the cell (the metric's run's, or this grid's).
    const about = !stencil ? null : this.spacetime ? await this.spacetime.about(pos) : this.together ? await this.together.metric.about(index as [number, number, number]) : null;
    return { pos, index: this.nz === 1 ? index.slice(0, 2) : index, dx: this.dx, u1: [...u1], u2: [...u2], stencil, ...(mt.length === 3 ? { metric: storedAt(mt[0], mt[1], mt[2]) } : {}), ...(about ? { spacetime: about } : {}) };
  }

  get displayDims(): [number, number, number] {
    return [this.nx, this.ny, this.nz];
  }
  static readonly fieldShader = 'render/field.wgsl';
  readonly fieldShader = Sim.fieldShader;
  fieldResources(parity: number, speciesParity: number, radParity = 0): Record<number, GPUBuffer | GPUTextureView> {
    const r: Record<number, GPUBuffer | GPUTextureView> = {
      2: this.state[parity][0].createView(), 3: this.state[parity][1].createView(), 7: this.gfield.createView(), 10: this.pred[1].createView(), 20: this.bh,
      13: (this.mhd?.faces[parity] ?? this.noFaces()).createView(),
      14: this.mhd?.magResult ?? this.noMag(), 15: this.heat.createView(),
      16: (this.rad?.R[radParity] ?? this.noFaces()).createView(),
      // (The velocity past z of a box of more dimensions, src/hyper/sim_n.ts: none here.)
      17: this.noFaces().createView(),
    };
    if (this.speciesGroups) r[9] = this.species[speciesParity].createView();
    return { ...r, ...this.compIn };
  }
  get speciesStride(): number {
    return this.speciesGroups ? this.nz : 0;
  }

  /** A uniform grid's live stream frames are made on the GPU (stream/gpu_pack.ts StreamSource) when cut into blocks of 16. */
  get canStreamPack(): boolean {
    return [this.nx, this.ny, this.nz].every((n) => n === 1 || n % 16 === 0);
  }
  /** The grid as the live stream's frames cut it (io/view.ts blocksOfUniform), its level, and the variables packed. */
  streamGrid() {
    const m = uniformMesh([this.nx, this.ny, this.nz]);
    return { rootSize: m.rootSize, blockSize: m.blockSize, fileLevel: m.fileLevel, vars: streamVars(!!this.mhd, this.speciesGroups ? this.cfg.problem.species : []) };
  }
  /**
   * The live stream's frame made on the GPU from the state as it stands (AmrSim.streamPack): a
   * submission of its own, between the page's batches of steps, read back while they go on.
   */
  async streamPack(plan: StreamPackPlanner): Promise<StreamPacked> {
    await this.packReady();
    const d = this.device;
    return new Promise<StreamPacked>((done, fail) => {
      const enc = d.createCommandEncoder();
      this.packs.encode(enc, { plan, done, fail });
      d.queue.submit([enc.finish()]);
      this.packs.submitted();
    });
  }
  status(): string {
    if (this.quantum) return this.quantum.status();
    if (this.together) return this.togetherStatus([]);
    const run = this.spacetime;
    if (!run) return '';
    const m = run.tallies;
    const parts = [`metric: ${m.blocks} blocks, cells of M/${Math.round(1 / m.finestCell)} at the holes`];
    if (m.mergedAt !== null) parts.push(`merged at t = ${m.mergedAt.toFixed(0)}`);
    if (run.advancing && m.secondsPerM > 0) parts.push(`${m.secondsPerM.toFixed(1)} s per M`);
    if (m.full) parts.push('its mesh is full (more GPU memory would let it follow the holes)');
    if (!m.finite) parts.push('stopped: a field is no longer finite');
    else if (m.ham > this.spacetimeHam0 * 30 && m.ham > 1e-2) parts.push('the constraints have grown: the run is going wrong (finer cells at the holes, or a larger box)');
    return parts.join(', ');
  }
  /** The Hamiltonian constraint's norm when the metric's run started. */
  private get spacetimeHam0(): number {
    const run = this.spacetime!;
    if (run.tallies.steps === 0 || !(this.ham0 > 0)) this.ham0 = run.tallies.ham;
    return this.ham0;
  }
  private ham0 = 0;

  /**
   * Time each pass in isolation: milliseconds per execution, measured with a readback so the
   * number is real GPU time in every browser. The state is scratch afterwards; call reset().
   */
  async profile(reps = 20): Promise<Record<string, number>> {
    const d = this.device;
    const p = this.cur;
    const buf = d.createBuffer({ size: CLOCK_BYTES, usage: GPUBufferUsage.COPY_DST | GPUBufferUsage.MAP_READ });
    const time = async (count: number, fn: (pass: GPUComputePassEncoder) => void) => {
      const run = async (k: number) => {
        const enc = d.createCommandEncoder();
        const pass = beginPass(enc);
        for (let i = 0; i < k; i++) fn(pass);
        pass.end();
        enc.copyBufferToBuffer(this.clock, 0, buf, 0, CLOCK_BYTES);
        d.queue.submit([enc.finish()]);
        const t0 = performance.now();
        await buf.mapAsync(GPUMapMode.READ);
        buf.unmap();
        return performance.now() - t0;
      };
      // Difference of two batch sizes cancels the fixed readback latency.
      const a = await run(count);
      const b = await run(3 * count);
      return (b - a) / (2 * count);
    };
    const out: Record<string, number> = {};
    out.rates = await time(reps, (pass) => {
      pass.setPipeline(this.pPrim);
      pass.setBindGroup(0, this.primGroup(p));
      this.overCells(pass);
    });
    out.timestep = await time(reps, (pass) => this.redDt.encode(pass));
    out.predict = await time(reps, (pass) => {
      this.pPredict?.encode(pass, this.gPredict[p]);
    });
    out.update = await time(reps, (pass) => {
      this.pUpdate?.encode(pass, this.gUpdate[p]);
    });
    out.diagnostics = await time(reps, (pass) => this.redDiag.encode(pass, p));
    if (this.selfGravity) {
      out.gravity_source = await time(reps, (pass) => this.mg.encodeSource(pass, p, this.cfg.gravity === 'isolated'));
      out.vcycle = await time(reps, (pass) => this.mg.encodeVCycle(pass));
      out.gravity_field = await time(reps, (pass) => this.encodeField(pass));
      out.gravity_kick = await time(reps, (pass) => {
        pass.setPipeline(this.pCorrect);
        pass.setBindGroup(0, this.gCorrect[1 - p]);
        this.overCells(pass);
      });
    }
    buf.destroy();
    for (const k of Object.keys(out)) out[k] = +out[k].toFixed(3);
    return out;
  }

  step(count = 1) {
    const enc = this.device.createCommandEncoder();
    this.encodeSteps(enc, count);
    this.device.queue.submit([enc.finish()]);
  }

  /**
   * Reduce and read back the diagnostics. Returns null if a readback is already in flight,
   * so the frame loop can call this freely without ever waiting on the GPU.
   */
  async readDiagnostics(): Promise<Diagnostics | null> {
    if (this.stagingBusy) return null;
    this.stagingBusy = true;
    const enc = this.device.createCommandEncoder();
    this.encodeDiagRead(enc);
    this.device.queue.submit([enc.finish()]);
    return this.finishDiagRead();
  }
  protected dtUnset(d: Diagnostics): boolean {
    return this.quantum ? d.dt === 0 && !this.quantumHeld() : super.dtUnset(d);
  }
  protected wholeBox(d: Diagnostics): Diagnostics {
    // Particles with mass: their energy is part of the total (the gas's eGrav is half its density
    // times the whole potential, theirs half their mass times it: together the whole).
    if (d.particles && d.particles.mass > 0) d.eTot += d.particles.eKin + d.particles.eGrav;
    return this.withSpacetime(unfoldDiagnostics(d, this.cfg.symmetry, cylindrical(this.cfg) || spherical(this.cfg)));
  }

  /**
   * The timestep the next step will take, before any has been: the clock holds a step's dt only
   * once the step starts, so a run loaded paused would show 0. The step's own timestep passes run
   * on a copy of the clock; the primitives they rewrite are rebuilt by every step anyway.
   * Called with the staging buffer held.
   */

  protected async previewDt(): Promise<number> {
    if (this.destroyed) return 0;
    if (this.settling) return 0;
    if (this.quantum) return this.quantumHeld() ? 0 : this.quantum.nextDt(this.quantumStop());
    const enc = this.device.createCommandEncoder();
    enc.copyBufferToBuffer(this.clock, 0, this.clockPreview, 0, CLOCK_BYTES);
    const pass = beginPass(enc);
    this.encodeRates(pass, this.cur);
    return this.readPreview(enc, pass);
  }

  /** Black holes in vacuum: the metric's tallies, and the gas's (there is no gas) as nothing. */
  withSpacetime(d: Diagnostics): Diagnostics {
    const run = this.spacetime;
    if (!run) return d;
    const o = d as unknown as Record<string, unknown>;
    for (const k of Object.keys(o)) {
      if (typeof o[k] === 'number') o[k] = 0;
      else if (Array.isArray(o[k]) && k !== 'ranges') o[k] = (o[k] as unknown[]).map((v) => (typeof v === 'number' ? 0 : v));
    }
    d.t = run.t;
    // (dt = 0 says the run has stopped: at its end time, or on a field no longer finite.)
    d.dt = this.spacetimeHeld() ? 0 : run.stepTime;
    d.steps = run.tallies.steps;
    d.spacetime = { ...run.tallies, horizons: run.tallies.horizons.map((h) => ({ center: h.center, mass: h.mass, spin: h.spin, common: h.common })) };
    return d;
  }

  /** Step until the clock reaches cfg.tEnd. Returns the number of steps taken. */
  async runToEnd(batch = 16, maxSteps = 1e6): Promise<number> {
    if (!Number.isFinite(this.cfg.tEnd)) throw new Error('runToEnd needs a finite tEnd');
    await this.settled;
    if (this.spacetime) {
      // Black holes: the metric's own steps, to the end time.
      const run = this.spacetime;
      const from = run.tallies.steps;
      while (!this.spacetimeHeld() && !this.destroyed) {
        this.advanceSpacetime(16);
        await this.spacetimeWork;
      }
      return run.tallies.steps - from;
    }
    return this.stepToEnd(batch, maxSteps, batch);
  }

  /**
   * Flux determinism check: evaluates one step's face mass fluxes and counts the
   * faces where the two cells sharing the face disagree in any bit (a shearing box's x faces,
   * averaged across the boundary, left out). The state is not advanced.
   */
  async fluxMismatch(): Promise<{ faces: number; mismatched: number; maxDiff: number; mirror: number }> {
    const d = this.device;
    const { nx, ny } = this;
    const c = this.cfg;
    const slots = hydroSlots(c);
    // The real pass, with its face-flux tile, so that faces between workgroups are checked too.
    const pipe = await RegionPass.create(d, assemble('hydro/update.wgsl', slots), 'update (flux debug)', [nx, ny, this.nz], { DEBUG_FLUX: 1 }, true);
    const p = this.cur;
    const o = 1 - p;
    const v = (t: GPUTexture) => t.createView();
    const group = pipe.groups({
      0: this.params, 1: this.clock, 2: v(this.state[p][0]), 3: v(this.state[p][1]),
      6: v(this.gfield), 20: this.bh,
      7: v(this.state[o][0]), 8: v(this.state[o][1]), 9: v(this.pred[0]), 10: v(this.pred[1]), ...this.primViews, 11: this.sources,
      ...((this.massFlux ? { 13: this.massFlux } : {}) as Record<number, GPUBuffer>),
      ...(this.debrisBuf?.bindings(this.bh) ?? {}),
      ...this.compIn,
    });
    const enc = d.createCommandEncoder();
    const pass = beginPass(enc);
    pass.setPipeline(this.pPrim);
    pass.setBindGroup(0, this.primGroup(p));
    this.overCells(pass);
    if (!this.pPredict) throw new Error('fluxMismatch checks the hydro update, which a magnetized run does not have');
    this.pPredict.encode(pass, this.gPredict[p]);
    pipe.encode(pass, group);
    pass.end();
    d.queue.submit([enc.finish()]);
    const f1 = await readTexture(d, this.state[o][0], nx, 4, this.nz, ny);
    const f2 = await readTexture(d, this.state[o][1], nx, 4, this.nz, ny);
    const flux = (i: number, j: number, k: number, f: number) => {
      const cell = ((k * ny + j) * nx + i) * 4;
      return f < 4 ? f1[cell + f] : f2[cell + f - 4];
    };
    let faces = 0;
    let mismatched = 0;
    let maxDiff = 0;
    // The largest mass flux through a plane of mirror symmetry (SimConfig.symmetry): zero.
    let mirror = 0;
    for (let k = 0; k < this.nz; k++)
      for (let j = 0; j < ny; j++)
        for (let i = 0; i < nx; i++)
          for (let a = 0; a < 3; a++) if (c.symmetry[a] && [i, j, k][a] === 0) mirror = Math.max(mirror, Math.abs(flux(i, j, k, 2 * a)));
    const dims = [nx, ny, this.nz];
    for (let k = 0; k < this.nz; k++)
      for (let j = 0; j < ny; j++)
        for (let i = 0; i < nx; i++)
          for (let a = 0; a < 3; a++) {
            const q = [i, j, k];
            q[a]++;
            if (q[a] >= dims[a]) {
              if (c.bcLo[a] !== 0) continue; // only periodic faces have a partner cell
              // A shearing box's x faces: each side takes the mean of its own flux and the other
              // side's remapped one (hydro/update.wgsl shear_face), which agree in total, not face by face.
              if (a === 0 && c.problem.shear) continue;
              q[a] = 0;
            }
            const mine = flux(i, j, k, 2 * a + 1); // my upper face
            const theirs = flux(q[0], q[1], q[2], 2 * a); // neighbor's lower face
            faces++;
            if (mine !== theirs) {
              mismatched++;
              maxDiff = Math.max(maxDiff, Math.abs(mine - theirs));
            }
          }
    return { faces, mismatched, maxDiff, mirror };
  }

  /** Current conserved state as float arrays (validation only). */
  async readState(): Promise<{ u1: Float32Array; u2: Float32Array }> {
    const [a, b] = this.state[this.cur];
    const u1 = await readTexture(this.device, a, this.nx, 4, this.nz, this.ny);
    const u2 = await readTexture(this.device, b, this.nx, 4, this.nz, this.ny);
    // A gas stored as its deviation from a reference (hydro/refstate.ts): the whole state, the
    // reference added in double precision and rounded once.
    const ref = this.ref;
    if (ref) {
      const dims = [this.nx, this.ny, this.nz];
      for (let q = 0, o = 0; o < u1.length; q++, o += 4) {
        const [rr, , er] = refAt(ref, dims, q);
        u1[o] += rr;
        u2[o] += er;
        u2[o + 1] += er;
      }
    }
    return { u1, u2 };
  }

  /** The state as the textures hold it: for a gas stored as its deviation from a reference, the deviations (validation). */
  async readStoredState(): Promise<{ u1: Float32Array; u2: Float32Array }> {
    const [a, b] = this.state[this.cur];
    return { u1: await readTexture(this.device, a, this.nx, 4, this.nz, this.ny), u2: await readTexture(this.device, b, this.nx, 4, this.nz, this.ny) };
  }

  /**
   * Mass fractions of every cell (validation): X[i][cell], the cells in the order of
   * readState(). Empty without species.
   */
  async readSpecies(): Promise<Float32Array[]> {
    const G = this.speciesGroups;
    if (!G) return [];
    const raw = await readTexture(this.device, this.species[this.speciesCur], this.nx, 4, this.nz * G, this.ny);
    const { u1 } = await this.readState();
    const cells = this.nx * this.ny * this.nz;
    const ns = this.cfg.problem.species!.length;
    const X = Array.from({ length: ns }, () => new Float32Array(cells));
    for (let i = 0; i < ns; i++) {
      const g = Math.floor(i / SPECIES_PER_GROUP);
      const k = i % SPECIES_PER_GROUP;
      for (let q = 0; q < cells; q++) X[i][q] = raw[(g * cells + q) * 4 + k] / u1[q * 4];
    }
    return X;
  }

  async readPotential(): Promise<Float32Array> {
    return readTexture(this.device, this.mg.phi, this.nx, 1, this.nz, this.ny);
  }

  /** Max |residual| of the Poisson solve on the finest level. */
  async poissonResidual(): Promise<number> {
    const enc = this.device.createCommandEncoder();
    const pass = beginPass(enc);
    this.mg.encodeResidual(pass);
    pass.end();
    this.device.queue.submit([enc.finish()]);
    const r = await readTexture(this.device, this.mg.levels[0].res, this.nx, 1, this.nz, this.ny);
    let m = 0;
    for (let i = 0; i < r.length; i++) m = Math.max(m, Math.abs(r[i]));
    return m;
  }

  destroy() {
    super.destroy();
    this.quantum?.destroy();
    this.spacetime?.destroy();
    this.cut?.destroy();
    for (const t of this.cutPasses?.textures ?? []) t.destroy();
    this.lumpGrid?.destroy();
    this.faceVel?.destroy();
    this.pOld?.destroy();
    this.pFull?.destroy();
    this.mg?.destroy();
  }

  /** Magnetic energy and divergence of the current state; null without a magnetic field. */
  async magnetic(): Promise<MagDiagnostics | null> {
    return this.mhd ? this.mhd.diagnostics(this.cur) : null;
  }
}
