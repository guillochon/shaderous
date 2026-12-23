// Block-structured adaptive mesh refinement on the GPU.
//
// The grid is a tree of 16^3-cell blocks (src/amr/tree.ts) packed into one 3D texture atlas
// per field, with two ghost layers stored around each block. All blocks take the same
// timestep, unless per-block timesteps are on (cfg.timeBins, see encodeCycle()). A step is:
//
//   assemble   primitives for every block, ghosts included, straight from the conserved state
//   timestep   reduce the signal rate over leaf cells; set dt
//   predict    half-step states for every block and its first ghost layer
//   update     leaf cells only, with fluxes matched at refinement boundaries
//
// Re-meshing is driven from the CPU. Every few steps a pass reduces a refinement indicator per
// block; the result is read back without blocking, the tree is adapted, and one pass refills
// the new leaves (copy, prolong or restrict) into the other state texture.
//
// With self-gravity (3D, or 2D in (R, z)), the potential is solved on every tree level after the update
// (src/amr/gravity.ts), and the second half of the gravity kick runs as its own pass.
import { lensCells, type LensSource } from '../render/lens_box';
import { domainSide, domainLo } from '../domain';
import { ParticleSet, particleMassMax, particleMassSum, type ParticleHost } from '../particles/particles';
import { prepareEosTable } from '../eos/tables';
import { assemble } from '../gpu/shaders';
import { bindGroup, bindGroupUsed, computePipeline, readTexture, rendersTo3d, tex3d, type Bindable, type Gpu } from '../gpu/device';
import { COMPILE_STAGE, INIT_STAGE, compileSetup, endLoadStage, setLoadStage, settleStage, showLoadStage } from '../gpu/progress';
import { MAX, Reducer, SUM } from '../gpu/reduce';
import { LayzerIrvine, LI_FLOATS, withLayzerIrvine } from '../gravity/layzer_irvine';
import { mhdOn } from '../mhd/mhd';
import { beginPass } from '../gpu/timing';
import { encodeStreamPack, packPipeline, streamVars, type StreamPackPlanner, type StreamPacked } from '../stream/gpu_encode';
import { PackQueue, type StreamTap } from '../stream/tap';
import { memoryBudget, noteAllocation } from '../gpu/memory';
import { FIX_BYTES, AmrGravity, FIELD_SLOTS, FIELD_SLOTS_BINS } from './gravity';
import { AmrPressure } from './pressure';
import { PF_CLOSED, PF_OPEN, PF_PERIODIC } from '../pressure/multigrid';
import { Multipoles } from '../gravity/multipole';
import { LumpReader } from '../gravity/lumps';
import { MassSums } from '../gravity/mass_sums';
import { makeEos, type Eos } from '../eos/eos';
import { createBurnPass, flagBurnSlot, isNetworkBurn, type Burner } from '../burn/burn';
import { isSelfGravity, PERIODIC, problemUnits } from '../problems/types';
import { heatCells, holdPull, inFrame, OrbitFinder, placedSettling, Settler, settlingOf, SETTLE_ROUNDS, SETTLE_TOL, type PlacedStar, type SettleCells, type Settling } from '../problems/settle';

/** Most cells of a mesh the star tool's settling reads back (about 100 bytes each). */
const SETTLE_CPU_CELLS = 4e7;
import { writeDrive } from '../hydro/drive';
import { gridDims } from '../domain';
import { sphSetup, spherical } from '../spherical';
import { FORCE_CHANNELS, forcesOn, WallForces } from '../hydro/forces';
import { type MetricBoxes, fixedStep, CLOCK_FLOATS, lineGravity, implicitPressure, TIME_BINS_AUTO, rotationOf, orbitConfig, settledOrbit, MASS_TRACK_BYTE, clockPressure, implicitBlocksUnsupported, refusal, particlesOn, particleSetOn, initialParticles, sinkHost, sinkThreshold, CLOCK_BYTES, CLOCK_HOLD_BYTE, clockState, syncScale, cosmologyOf, withScale, cylindrical, mirrors, unfoldDiagnostics, type CellProbe, type DisplayAtlas, readTexels, readStencil, storedAt, writeTracerFixed, dropMasses, completeMass, MassReader, MAX_MASSES, BRUSH_BYTES, DIAG_FLOATS, DIAG_OPS, diagnosticsFrom, withForces, FORCE_FLOAT, LI_FLOAT, hydroSlots, initialMasses, MASS_FLOATS, MASS_HEADER, MASS_STRIDE, MAX_SOURCES, frameTrack, followsBinary, frameZeros, FRAME_SUMS, outlineContains, packBrush, packMasses, packParams, packSources, PARAM_BYTES, readRestart, SOURCE_BYTES, type RestartState, type BrushOp, metricOf, type Diagnostics, type Outline, type SimConfig, type Simulation, type SourceSpec, writeMassRadii, burnSpec, noHeat, isFieldBrush, fieldBrushSteps } from '../sim';
import { blockTier, type Zone } from './zones';
import { BlockTree, BS, BT_STRIDE, NG, PAD, RG_STRIDE, type Block, gridBox, type GridBox, type RegridOp, type AdaptStep } from './tree';
import { indicator, leafState, samplesPerCell, surfaceOf, type LeafState } from './init_cpu';
import { InitRun } from './init_pool';
import { BodyBands } from './bodies';
import { burnInterior, FLAT_ROWS, interior3d, padded3d, rows, SLAB_QUADS } from './dispatch';
import { DampProbe } from '../hydro/damp_probe';
import { flagSpeciesSlot, speciesAtlasSize, speciesGroupOffset, speciesGroups, SPECIES_PER_GROUP } from '../species/species';
import { DebrisBuffers, debrisSpec, type DebrisLedger, type DebrisReport } from '../debris/debris';
import { compSrcSlot, problemCoefficients, type Moments } from '../species/mixture';
import { AmrMhd, maxBinding, MHD_BLOCK_BYTES, registerBytes } from '../mhd/amr_mhd';
import { viewBakedBlockBytes, viewBlockBytes, viewFacesBlockBytes, type ViewBatch } from '../io/view';
import { COOLING_MODULES } from '../cooling/cooling';
import { AmrRad } from './radiation';
import { radiationOn } from '../radiation/radiation';
import { diffusionFlux, splitPressure } from '../radiation/init';

/**
 * Steps between refinement checks. Signals cross at most about a third of a cell per step, and a
 * block is 16 cells with a buffer block kept around flagged ones, so 8 steps cannot carry a
 * feature out of its refinement. A cycle of per-block timesteps is taken whole, up to
 * 2^MAX_TIME_BINS = 32 substeps.
 *
 * A check is answered, and its re-mesh applied, before the next step is taken, whoever drives
 * the run and however fast the GPU reads back: the run takes the same steps on the same meshes
 * in the page, through the API and in a replay. (The flow once ran on up to 24 steps past an
 * unanswered check, and a re-mesh landed wherever its readback happened to.)
 */
const REGRID_EVERY = 8;

/** A step (or cycle, of `units` steps) encodeSteps() took, for taking it back if the clock held it. */
interface PassRecord {
  units: number;
  /** It counted binPause down. */
  paused: boolean;
  /** A cycle's work, first substep and as single steps (binWork). */
  first: number;
  full: number;
  /** Taken back already (a step behind a check that held the clock, read as held from the clock too). */
  back?: boolean;
}

/** The largest float32 at or below x: for a float32 value v, v > x exactly when v > f32Below(x). */
function f32Below(x: number): number {
  const f = Math.fround(x);
  if (f <= x || !Number.isFinite(f)) return f;
  if (f === 0) return -1.401298464324817e-45; // the float32 just below zero
  const b = new Float32Array([f]);
  const u = new Int32Array(b.buffer);
  u[0] += f > 0 ? -1 : 1;
  return b[0];
}
/** Most bytes read back from the GPU in one staging buffer (AmrSim.readBoxes). */
const READ_CHUNK_BYTES = 256 * 1024 * 1024;
/** Bytes per block of the species' face mass fluxes (amr/species.wgsl): (BS + 1)^d faces of three axes. */
const speciesFaceBytes = (ndim: 1 | 2 | 3) => (BS + 1) ** 2 * (ndim === 3 ? BS + 1 : 1) * 3 * 4;
/** The GPU's settling (amr/settle.wgsl): its uniform's size, and the most stars it takes. */
const SETTLE_BYTES = 736;
const SETTLE_MAX_STARS = 4;
/** The most point masses the GPU's settling takes in a binary's Roche potential. */
const SETTLE_MAX_MASSES = 4;
/** The first window of the face mass flux records: a binding's largest size, aligned for the second's offset. */
const massFluxWindowBytes = (d: GPUDevice) => Math.floor(d.limits.maxStorageBufferBindingSize / d.limits.minStorageBufferOffsetAlignment) * d.limits.minStorageBufferOffsetAlignment;
/** Most bytes of face mass flux records: two windows, in a buffer no larger than a buffer may be. */
const massFluxMaxBytes = (d: GPUDevice) => Math.min(d.limits.maxBufferSize, massFluxWindowBytes(d) + d.limits.maxStorageBufferBindingSize);
/**
 * Most bins of per-block timesteps. The mesh is checked between cycles only, so a cycle of
 * 2^K substeps runs that long on a mesh flagged from its start: at a third of a cell per
 * substep, 32 substeps carry a feature some 11 cells, inside the 16-cell buffer block kept
 * around flagged ones (see REGRID_EVERY). 128 would carry it 43 cells, out of its refinement:
 * more bins need the finer levels re-meshed within a cycle.
 */
export const MAX_TIME_BINS = 5;
/**
 * With self-gravity, at most cycles of 16 substeps. The potential of a block not being solved is
 * carried forward at the rate it last changed, and over 32 substeps that lagged an Evrard collapse
 * (128 finest, 3 levels, to t = 0.8) enough to lose 2.3e-3 of its energy, against 5.7e-4 with one
 * timestep and 6.0e-4 with cycles of 16 (validation amr-time-bins-32).
 */
const MAX_TIME_BINS_SELF_GRAVITY = 4;
/** Bins of per-block timesteps where the setup leaves them automatic (TIME_BINS_AUTO): cycles of 16, see AmrSim.timeBins. */
const TIME_BINS_AUTO_MOST = 4;
/** The dispatch-size table of per-block timesteps (amr/bins_args.wgsl): 64 words, triple i at 12 i bytes. */
const BIN_ARGS_BYTES = 256;
const ARG = (i: number) => 12 * i;
/** Workgroups per block of a flat dispatch (amr/list.wgsl, inv_flat) out to `reach` ghost layers. */
// (A 1D run's block is a row: one workgroup takes it and its ghosts, amr/list.wgsl inv_flat.)
const flatGroups = (ndim: number, reach: number) => Math.ceil((BS + 2 * reach) ** ndim / 64);
/** The width of a 1D run's leaf index, folded into rows of it (amr/grid.wgsl IDX1_W). */
const IDX1_W = 2048;
/** Blocks of a 1D run to one of a 2D dispatch's quads: amr/list.wgsl ROWS1_INTERIOR and ROWS1_PADDED, four of them. */
const QUAD1_INTERIOR = 4 * 16;
const QUAD1_PADDED = 4 * 24;
const BIN_TOTALS = 60;
/** The slowest bin a leaf asked for in the cycle just ended (amr/bins_cap.wgsl). */
const BIN_WANT = 62;
/**
 * Cycles between the one whose slowest leaf sets a cycle's length (binAsk) and that cycle: the
 * answer comes back while the cycles between run.
 */
const BIN_ASK_LAG = 4;
/** The first line of a (GPU error) message. */
const firstLine = (s: string) => s.split(/\r?\n/)[0];
/**
 * Per-block timesteps pay for their extra passes only when enough blocks sit out enough
 * substeps. Every few cycles the share of block updates actually made is read back; above
 * these shares (measured: about 0.8 without a gravity field, 0.65 with one, where every
 * substep also relaxes the potential) the run goes back to one timestep for a while, a
 * longer while each time the answer is the same.
 */
const BIN_POLL_CYCLES = 4;
const BIN_SHARE_MAX = { hydro: 0.8, field: 0.65 };
const BIN_PAUSE_STEPS = 192;
/**
 * A run starts with this many single steps before its first cycle. Initial conditions are
 * often out of balance (gas at rest in a deep potential falls at once), and the timestep can
 * fall 30-fold within the first few steps; a cycle commits 2^K substeps to the timestep of its
 * start, and one begun at t = 0 took them all at the step the gas at rest allowed (an (r,
 * theta) run with a heavy point mass, found by tools/random-test). Single steps measure the
 * timestep every step.
 */
const BIN_START_STEPS = 16;
const BIN_PAUSE_MAX = 1536;

interface RegridPlan {
  ops: RegridOp[];
  /** For a re-mesh the refinement check decided: the steps the tree took (BlockTree.adapt, see onRegrid). */
  steps?: AdaptStep[];
}

export interface LeafCells {
  /** per leaf cell: position of the center, cell size, and the conserved state */
  x: Float32Array;
  y: Float32Array;
  z: Float32Array;
  dx: Float32Array;
  u1: Float32Array; // 4 per cell
  u2: Float32Array;
  count: number;
}

/** Why a checkpoint opened for viewing does not step. */
export const VIEW_ONLY_REFUSAL = 'this checkpoint is open for viewing only: load it to run it (it may need more GPU memory than this device has)';

export type { StreamPackPlan, StreamPackPlanner, StreamPacked } from '../stream/gpu_encode';

import { storedCells, StoredMetricTextures, type StoredMetric } from '../gr/stored';
import { GasAndMetricBlocks, meshForGas } from '../gr/coupled';
import { MetricBlocks } from '../gr/z4c_blocks';
import { ball, buildMesh, type MetricMesh } from '../gr/z4c_mesh';
import type { SnapshotSpacetime } from '../io/snapshot';
import { horizon as findHorizon } from '../gr/z4c_holes';
export class AmrSim implements Simulation {
  /** The damping zone's probe for the query readout, made on first use. */
  private dampProbe?: Promise<DampProbe>;
  readonly device: GPUDevice;
  cfg: SimConfig;
  /** finest cells per side */
  readonly n: number;
  readonly nz: number;
  readonly levels: number;
  /** cells per side at level 0, and its cell size */
  readonly n0: number;
  readonly dx0: number;
  /**
   * Atlas slots per side of a layer, layers of slots along z (in 3D as many as slotsPerSide, a
   * cube; in 2D one cell deep each, as many as the budget needs), and slots in total.
   */
  readonly slotsPerSide: number;
  readonly layers: number;
  readonly cap: number;
  tree!: BlockTree;
  cur = 0;

  state: GPUTexture[][] = [];
  private prim: GPUTexture[] = [];
  private pred: GPUTexture[] = [];
  /** Burning: each texel's heating rate over the last step (r32float; one texel without burning). */
  private heat!: GPUTexture;
  /**
   * Species (species/species.ts), in atlases laid out like the state's with the groups of four
   * stacked along z, `speciesDepth` texels apart: rho X ping-pong with its own parity
   * `speciesCur`, the fractions with ghosts (SX) and half a step ahead (SH), and the face mass
   * fluxes the update records for them. Empty without species, which also turn per-block
   * timesteps off.
   */
  species: GPUTexture[] = [];
  speciesCur = 0;
  readonly speciesGroups: number;
  /**
   * Where the species set the equation of state (species/mixture.ts): each species' share of
   * the composition moments, and the moments of every cell in an atlas like the primitives',
   * ghosts included (amr/assemble.wgsl writes them all; the species passes write the leaves'
   * cells with rho X). Null and absent for a uniform composition.
   */
  get compCoeffs(): Moments[] | null {
    return problemCoefficients(this.cfg.problem, this.cfg.eosParams.gamma);
  }
  private comp?: GPUTexture;
  private speciesDepth = 0;
  /** Radiation transport (amr/radiation.ts), when it is on. */
  rad?: AmrRad;
  /** With radiation and a field: the radiation's assembled atlas, made before the field's passes bind it (AmrRad owns it after). */
  private radRA?: GPUTexture;
  /** The update records its face mass fluxes: for the species, and for the radiation it carries. */
  private get recordsMassFlux(): boolean {
    return !this.cfg.viewOnly && (this.speciesGroups > 0 || radiationOn(this.cfg));
  }
  private speciesX?: GPUTexture;
  private speciesHalf?: GPUTexture;
  private massFlux?: GPUBuffer;
  /**
   * The face mass flux records as the shaders bind them (amr/species_index.wgsl): MF (binding 7
   * in the species pass, 12 in the updates) the first window, MF_HI (32) the rest, and the
   * index of the first record past the first window. A mesh whose records fit in one binding
   * has the whole buffer as MF and no MF_HI: its shaders bind no more than they ever did (one
   * more storage buffer took the MHD update with self-gravity and time bins past the 8 a stage
   * may have on most devices).
   */
  massFluxWindows: { lo: Bindable; hi: Bindable | null; split: number } | null = null;
  /** The mf_load and mf_store slots (amr/species.wgsl, amr/species_on.wgsl, mhd/amr_update.wgsl). */
  private get mfSlots(): Record<string, string> {
    const w = this.massFluxWindows;
    if (!w?.hi) return {};
    const decl = (access: string) => `@group(0) @binding(32) var<storage, ${access}> MF_HI: array<f32>;\nconst MF_SPLIT: u32 = ${w.split}u;\n`;
    return {
      mf_load: decl('read') + 'fn mf_load(i: u32) -> f32 {\n  if (i < MF_SPLIT) { return MF[i]; }\n  return MF_HI[i - MF_SPLIT];\n}\n',
      mf_store: decl('read_write') + 'fn mf_store(i: u32, v: f32) {\n  if (i < MF_SPLIT) { MF[i] = v; } else { MF_HI[i - MF_SPLIT] = v; }\n}\n',
      // (Implicit pressure on a gas adds to the record: amr/pressure/mf_on.wgsl.)
      mf_add: 'fn mf_add(i: u32, v: f32) {\n  if (i < MF_SPLIT) { MF[i] += v; } else { MF_HI[i - MF_SPLIT] += v; }\n}\n',
    };
  }
  private pSpecies: GPUComputePipeline[] = [];
  /** per pipeline (assemble, predict, move, regrid): [state parity][species parity] */
  private gSpecies: GPUBindGroup[][][] = [];
  /** Burning of fuel to ash (burn/burn.ts), over the whole atlas after the species pass; none without. */
  private burn?: Burner;
  /** A stored metric's textures, of the atlas's shape (gr/stored.ts). */
  storedMetric?: StoredMetricTextures;
  /** For a metric that evolves beside this gas (gr/coupled.ts): the tables its passes read. */
  get meshTables(): { blockTable: GPUBuffer; leafIndex: GPUTexture; slotsPerSide: number; roots: number; levels: number; dx0: number } {
    return { blockTable: this.bt, leafIndex: this.idx, slotsPerSide: this.slotsPerSide, roots: this.n0 / BS, levels: this.levels, dx0: this.dx0 };
  }
  private idx: GPUTexture;
  private params: GPUBuffer;
  private clock: GPUBuffer;
  /** A copy of the clock, for the timestep of a step not yet taken (previewDt). */
  private clockPreview: GPUBuffer;
  private gClockPreview!: GPUBindGroup;
  /** The clock for previewDt: leaves the driving alone (hydro/clock.wgsl ADVANCE_DRIVE). */
  private pClockPreview!: GPUComputePipeline;
  private bt: GPUBuffer;
  private listAll: GPUBuffer;
  private listLeaf: GPUBuffer;
  private flags: GPUBuffer;
  private flagStaging: GPUBuffer;
  private rg: GPUBuffer;
  /** what amr/regrid.wgsl paints in new blocks near an obstacle's surface (amr/bodies.ts) */
  private paintBuf: GPUBuffer;
  private painted = false;
  /** the obstacles' surfaces that ask for refinement, on a mesh with levels */
  private bands: BodyBands | null = null;
  /** one list per tree level, for the per-level gravity solve */
  private listLevel: GPUBuffer[] = [];
  private nLevel: number[] = [];
  /** gravity field atlas: acceleration and half-step potential */
  private gfield: GPUTexture;
  /** the point masses (gravity/bh.wgsl) */
  private bh: GPUBuffer;
  /** Light particles (particles/particles.ts), if the run has any. */
  particles?: ParticleSet;
  /**
   * The tools' tracers are light particles here: with a particle set, and without local timesteps,
   * whose cycles do not step the particles yet (plans/hybrid-particles.md 3.3).
   */
  get toolTracers(): boolean {
    return !!this.particles && this.builtBins === 0;
  }
  /** debris energies (debris/debris.ts), if the problem asks for them, and their census pass */
  private debrisBuf?: DebrisBuffers;
  private pCensus?: GPUComputePipeline;
  private nMasses = 0;
  private nOwnMasses = 0;
  private grav?: AmrGravity;
  /**
   * A spherical run's gravity (amr/sph_monopole.wgsl): the monopole of its gas and its point
   * masses at the origin, which are not particles. Its passes, their bind groups by parity (and
   * the field's over all blocks or, with per-block timesteps, those starting a step), its buffer
   * and its potential atlas.
   */
  private sphMono?: {
    rows: GPUComputePipeline; shells: GPUComputePipeline; enclose: GPUComputePipeline; field: GPUComputePipeline; fieldNow: GPUComputePipeline;
    gRows: GPUBindGroup[]; gShells: GPUBindGroup; gEnclose: GPUBindGroup; gField: GPUBindGroup; gFieldNow: GPUBindGroup[];
    buf: GPUBuffer; phi: GPUTexture;
  };
  /** a spherical run: the G M of its point masses, all at the origin */
  private centralGM = 0;
  private dummyPhi: GPUTexture;
  private redMp?: Multipoles;
  /**
   * Self-gravity's net force and torque on the gas (amr/self_force.wgsl), which an isolated body's
   * gravity does not have but the adaptive mesh's does, and the pass that keeps them off the field
   * (amr/gravity/self_force.wgsl, into AmrGravity.fix). See encodeSelfForce.
   */
  private redSelf?: Reducer;
  private pSelfFix?: GPUComputePipeline;
  private gSelfFix?: GPUBindGroup;
  private redBh?: MassSums;
  /** A rotating frame that follows a binary: the gas's sums it keeps its axis by (gravity/frame_cell.wgsl) */
  private redFrame?: Reducer;
  private frameZeros?: GPUBuffer;
  private pBhDrift?: GPUComputePipeline;
  private pBhKick?: GPUComputePipeline;
  private pBhEval?: GPUComputePipeline;
  private gBhDrift?: GPUBindGroup;
  private gBhKick?: GPUBindGroup;
  private gBhEval?: GPUBindGroup;
  /** 2D: the field pass for point masses alone (a 3D run uses its gravity solver's) */
  private pMassField?: GPUComputePipeline;
  private gMassField?: GPUBindGroup;
  private pCorrect!: GPUComputePipeline;
  /** The largest speed of the initial conditions: the scale of the liquid's velocity refinement indicator (amr/flag.wgsl). */
  private vRef = 0;
  /** The initial conditions' gas pressures: sum, count, least, greatest (the implicit solve's reference pressure). */
  private pStat: [number, number, number, number] = [0, 0, Infinity, 0];
  private gSpeciesFinal: GPUBindGroup[][] = [];
  /** Implicit pressure for a gas with an energy: the face velocities the update keeps (lower, upper). */
  private faceVel?: GPUTexture[];
  /** And its solved pressure, carried from step to step with ghosts (amr/pressure/lag_fill.wgsl). */
  private lagP?: GPUTexture;
  /** That pressure is to be started from the state's: at the start, and after a regrid. */
  private lagFresh = true;
  /** Implicit pressure (SimConfig.pressure): the solve and its passes on the leaves (amr/pressure.ts). */
  prs?: AmrPressure;
  private gCorrect: GPUBindGroup[] = [];
  private brush: GPUBuffer;
  private pBrush!: GPUComputePipeline;
  private gBrush: GPUBindGroup[] = [];
  /** the grid holds solid or fixed cells, so the passes must look for them */
  private solids = false;
  private sources: GPUBuffer;
  private nSources = 0;
  /** counts re-meshes made outside the usual cycle; a refinement check from before one is dropped */
  private meshEpoch = 0;
  private rhoMean = 0;
  private staging: GPUBuffer;
  private stagingBusy = false;

  // Per-block timesteps (amr/bins_on.wgsl): bins and their scratch copy, the per-substep
  // block lists with their counters and dispatch sizes, and the passes that maintain them.
  private bins: GPUBuffer;
  private binsB: GPUBuffer;
  private listAct: GPUBuffer;
  private listUpd: GPUBuffer;
  private listEnd: GPUBuffer;
  /** Per-block timesteps: the leaves that only take a deposit this substep (amr/bins_lists.wgsl, LD). */
  private listDep: GPUBuffer;
  private binCnt: GPUBuffer;
  private binArgs: GPUBuffer;
  private pTick?: GPUComputePipeline;
  /**
   * The passes that depend on the length of a cycle, 2^k substeps, for k = 1 .. builtBins
   * ([k - 1]): the substep counter (bins_tick), the timestep (clock) and the cut of the bins
   * (bins_cap). The run's cycles are as long as the slowest leaf needs (binK).
   */
  private pAdvance: GPUComputePipeline[] = [];
  private gAdvance: GPUBindGroup[] = [];
  private pSetDt: GPUComputePipeline[] = [];
  private gSetDt: GPUBindGroup[] = [];
  private pBinsCap: GPUComputePipeline[] = [];
  private gBinsCap: GPUBindGroup[] = [];
  private gCorrectB: GPUBindGroup[] = [];
  private gCommitL: GPUBindGroup[] = [];
  /** the point masses' reduction, in which a sink takes gas from the blocks finishing a step */
  private redBhB?: MassSums;
  private gBhKickB?: GPUBindGroup;
  /** 2D: the point masses' field over the blocks starting a step, and over all of them */
  private pMassFieldB?: GPUComputePipeline;
  private gMassFieldB: GPUBindGroup[] = [];
  private pBinsInit?: GPUComputePipeline;
  private pBinsDilate?: GPUComputePipeline;
  private pBinsRelax?: GPUComputePipeline;
  private pBinsLists?: GPUComputePipeline;
  private pBinsArgs?: GPUComputePipeline;
  private pCommit?: GPUComputePipeline;
  private gTick?: GPUBindGroup;
  private gBinsInit?: GPUBindGroup;
  private gBinsDilate?: GPUBindGroup;
  private gBinsRelax: GPUBindGroup[] = [];
  private gBinsLists?: GPUBindGroup;
  private gBinsArgs?: GPUBindGroup;
  /** bind groups over the per-substep lists; [parity] where the state is bound */
  private gAssembleB: GPUBindGroup[] = [];
  private gPredictB?: GPUBindGroup;
  private gUpdateB: GPUBindGroup[] = [];
  private gCommit: GPUBindGroup[] = [];
  private gCommitB: GPUBindGroup[] = [];
  /** the bins the pipelines were built for, and whether the bin buffer is set up for cycles */
  private builtBins = 0;
  /**
   * The bins the cycles take now, at most builtBins: a cycle is 2^binK substeps. Cycle c (binCycles
   * before it) takes the slowest bin a leaf asked for in cycle c - BIN_ASK_LAG (amr/bins_cap.wgsl),
   * so that its length is the same in every run however its calls are cut or fast the GPU reads
   * back; the first BIN_ASK_LAG take one bin.
   */
  private binK = 1;
  /** What each cycle asked for, by binCycles at its end; a cycle taken back and run again asks again. */
  private binAsk = new Map<number, { value: number | null; buf: GPUBuffer; wait: Promise<void> | null }>();
  /** Asks copied in the encoder not yet submitted, read once it is (submitted()). */
  private binAskCopied: { value: number | null; buf: GPUBuffer; wait: Promise<void> | null }[] = [];
  /** An ask the next cycle needs whose answer is not back: the caller waits for it (stepsResume). */
  private binAskWait: Promise<void> | null = null;
  private binsPrimed: boolean | null = null;
  /** block updates made, and what a single timestep would have made (per-block timesteps) */
  private binCycles = 0;
  private binFullWork = 0;
  private binFirstWork = 0;
  // The automatic choice between cycles and single steps (see BIN_SHARE_MAX).
  private binStaging: GPUBuffer;
  private binPollBusy = false;
  /** The read of a poll in flight (pollBins): the next poll waits on it, if it must. */
  private binPollWait: Promise<void> | null = null;
  private wantBinPoll: { first: number; full: number; early: boolean } | null = null;
  /** binCycles at the last poll. */
  private binPolledTo = 0;
  /**
   * A poll of the cycles' saving is due: taken as the next call starts, where the last poll's
   * answer is taken up (pollBins). Polls come with refinement checks, at the first after every
   * BIN_POLL_CYCLES cycles, so that they too fall at the same step in every run.
   */
  private binPollDue = false;
  /**
   * Steps queued behind a refinement check before its answer came back (encodeSteps' speculate):
   * flag_hold.wgsl decides on the GPU whether the check may re-mesh, and if so holds the clock.
   * spec holds its buffers and passes; null where held steps would not be exact no-ops, or the
   * mesh's own checks are off (see specAllowed).
   */
  private spec: { u: GPUBuffer; ref: GPUBuffer; cand: GPUBuffer; diff: GPUBuffer; gCmp: GPUBindGroup; gHold: GPUBindGroup; pCmp: GPUComputePipeline; pHold: GPUComputePipeline } | null = null;
  /** What flag_hold.wgsl reads of the mesh (BlockTree.adaptWatch), packed, and the mesh it is of (treeVersion). */
  private specTables: { ref: Uint32Array; cand: Int32Array; nCand: number; version: number } | null = null;
  /** Counts the meshes the run has had (applyRegrid, reset). */
  private treeVersion = 0;
  /** The check encoded and not yet read: its thresholds and the tables it was decided with. */
  private specCheck: { hi: number; lo: number; tables: { ref: Uint32Array; cand: Int32Array; nCand: number } } | null = null;
  /** The check in flight was compared on the GPU: steps may go on behind it. */
  private specLive = false;
  /** The steps taken behind the check in flight, taken back if it held the clock. */
  private specPasses: PassRecord[] = [];
  /** The last check held the clock: let it go as the next call starts. */
  private specRelease = false;
  private binSeen = { updates: 0, single: 0 };
  private binEpoch = 0;
  private cyclesSincePoll = 0;
  /** single steps left before cycles are tried again, and how many the next pause will be */
  private binPause = BIN_START_STEPS;
  private binPauseNext = BIN_PAUSE_STEPS;
  /** share of block updates made in the last cycles measured (1 = no saving), or null */
  binShare: number | null = null;

  private pAssemble!: GPUComputePipeline;
  /** The hydro prediction and update: not built with a magnetic field, whose step is its own (mhd/amr_mhd.ts). */
  private pPredict!: GPUComputePipeline;
  private pUpdate!: GPUComputePipeline;
  /**
   * Without per-block timesteps: the update compiled without matching fluxes at refinement
   * boundaries (amr/update.wgsl, MATCH), for the leaves with no refined neighbor, and its bind
   * groups and the matching pipeline's over the two halves of the leaf list (uploadTree).
   */
  private pUpdatePlain: GPUComputePipeline | null = null;
  private gUpdatePlain: GPUBindGroup[] = [];
  private gUpdateMatch: GPUBindGroup[] = [];
  private listPlain: GPUBuffer;
  private listMatch: GPUBuffer;
  private nPlain = 0;
  private nMatch = 0;
  private pClock!: GPUComputePipeline;
  private pFlag!: GPUComputePipeline;
  private pRegrid!: GPUComputePipeline;
  private gAssemble: GPUBindGroup[] = [];
  /** With a varying composition: the assembly also reads rho X, so [state parity][species parity]. */
  private gAssembleQ: GPUBindGroup[][] = [];
  private gPredict!: GPUBindGroup;
  private gUpdate: GPUBindGroup[] = [];
  private gRegrid: GPUBindGroup[] = [];
  private gClock!: GPUBindGroup;
  private gFlag!: GPUBindGroup;
  private redDt!: Reducer;
  /** the block list changed since the timestep records were last cleared */
  private dtStale = true;
  private redDiag!: Reducer;
  /** Comoving coordinates: the Layzer-Irvine integral, taken after every step (gravity/layzer_irvine.ts). */
  private li?: LayzerIrvine;
  /** Forces on bodies (hydro/forces.ts), where the run has any. */
  walls?: WallForces;

  private nAll = 0;
  private nLeaf = 0;
  private stepsSinceFlag = 0;
  /**
   * The steps the last encodeSteps() call encoded, in order: each a single step or a cycle (its
   * length in steps), and whether it counted binPause down. held() takes back those the clock held.
   */
  private lastPasses: PassRecord[] = [];
  /**
   * A cycle of per-block timesteps encoded in part (encodeSteps' `split`): the substep it goes on
   * from, its length, and whether it began behind an unanswered refinement check (speculate).
   * Between its substeps the blocks stand at different times, so nothing but the rest of it may
   * be encoded on the state: midCycle says so, and closeCycle() ends it. If that check re-meshes,
   * the clock held every substep of it (amr/flag_hold.wgsl): it is dropped, as an unsplit cycle
   * behind the check is taken back (readFlags).
   */
  private openCycle: { s: number; n: number; behind: boolean } | null = null;
  /** A diagnostics read asked for mid-cycle: encoded where the cycle ends, read once that is submitted. */
  private diagAtClose: (() => void) | null = null;
  private diagEncoded = false;
  /**
   * A refinement check fell due on a step the clock may have held (encodeSteps' mayHold): it is
   * encoded as the next call starts, once held() has said whether that step was taken at all.
   */
  private flagDue = false;
  /**
   * Pipelined refinement checks: a check's re-mesh is applied one check later, REGRID_EVERY steps
   * after the state it measured, instead of before the next step. The steps in between run while
   * its answer comes back, so the run waits only if that takes longer than they do. The re-mesh
   * still lands at a fixed step, the same in the page, through the API and in a replay. A feature
   * then has two check intervals, not one, to stay inside its buffer block: 16 steps at a third of
   * a cell carry it some 5 cells of the 16. Not with per-block timesteps, whose cycles of up to 32
   * substeps would carry it past that (MAX_TIME_BINS).
   */
  pipelinedChecks = true;
  /** A pipelined check was encoded and its re-mesh is not applied yet. */
  private lagOpen = false;
  /** Whether the check now being read back is a pipelined one. */
  private checkLagged = false;
  /** The pipelined check's answer, once read back: decides its re-mesh (sets pending) when called. */
  private lagAnswer: (() => void) | null = null;
  private wantMap = false;
  private flagInFlight = false;
  private flagWait: Promise<void> | null = null;
  private pending: RegridPlan | null = null;
  /**
   * Called as a re-mesh that a refinement check decided is applied (at the start of the batch
   * of steps it is encoded in), with the steps the tree took: a session log keeps them
   * (ui/session.ts), since the step it lands on depends on when the check was read back.
   */
  onRegrid?: (steps: AdaptStep[]) => void;
  /** Called after the uniform block is written (Simulation.onParams). */
  onParams?: () => void;
  /**
   * Off, the run makes no refinement checks of its own: a replay re-meshes where the log says
   * (replayRegrid()).
   */
  autoRegrid = true;
  /**
   * Per-block timesteps: called as a pause of their cycles that the run decided takes effect,
   * with its length in single steps, for the session log (ui/session.ts). The decision is read
   * back from the GPU while the run goes on, so the step it lands on depends on timing.
   */
  onBins?: (pause: number) => void;
  /** Off, the run decides no pauses of its own: a replay pauses where the log says (replayBins()). */
  autoBins = true;
  /** A pause pollBins() decided, applied at the start of the next encodeSteps() call. */
  private pendingBinPause: number | null = null;
  /** total re-meshes applied, for the status line and tests */
  regrids = 0;
  /** Cycles encoded in part and dropped, behind a check that re-meshed (dropCycle). */
  cyclesDropped = 0;
  /** the most recent refinement indicators, by slot (inspection only) */
  lastIndicators: Float32Array | null = null;
  /** Each leaf's indicator at the last re-mesh, by block (slots are reused as the mesh changes). */
  private indicatorOf = new WeakMap<Block, number>();
  /** The refinement zones (mesh.zones, amr/zones.ts), and each block's tier among them, worked out once per block. */
  private zones: Zone[] | null = null;
  private tierOf = new WeakMap<Block, number>();

  /** How many tiers of the refinement zones the starting mesh held (the lowest give way first). */
  private startTiers = 0;

  /** The refinement zones of this configuration (an adaptive mesh's only). */
  private zoneList(): Zone[] {
    return (this.zones ??= this.levels > 0 ? (this.cfg.problem.refineZones?.(this.cfg.params) ?? []) : []);
  }

  /** A block's tier among the refinement zones (amr/zones.ts): Infinity outside them all. */
  private tier = (b: Block): number => {
    const zones = this.zoneList();
    if (!zones.length) return Infinity;
    let t = this.tierOf.get(b);
    if (t === undefined) {
      const dx = this.dx0 / (1 << b.level);
      const lo = domainLo(this.cfg);
      const side = BS * dx;
      // Sampled at half a finest block, so that no zone a finest block could hold is missed.
      t = blockTier(zones, [0, 1, 2].map((a) => lo[a] + (b.c[a] ?? 0) * side), side, this.cfg.ndim, (0.5 * BS * this.dx0) / (1 << this.levels));
      this.tierOf.set(b, t);
    }
    return t;
  };

  /** Per tier of the refinement zones: its leaves, and the share of them at the finest level. */
  zoneCoverage(): { tier: number; leaves: number; finest: number }[] {
    const by = new Map<number, { tier: number; leaves: number; finest: number }>();
    for (const b of this.tree.leaves()) {
      const t = this.tier(b);
      if (t === Infinity) continue;
      const e = by.get(t) ?? { tier: t, leaves: 0, finest: 0 };
      e.leaves++;
      if (b.level === this.levels) e.finest++;
      by.set(t, e);
    }
    return [...by.values()].sort((a, b) => a.tier - b.tier);
  }

  get paramBuffer(): GPUBuffer {
    return this.params;
  }

  private constructor(gpu: Gpu, cfg: SimConfig, slots = 0) {
    const d = (this.device = gpu.device);
    this.cfg = cfg;
    // Before any pass is bound: the driving buffer is shared, bound where a pass declares it.
    writeDrive(d, cfg.driving, cfg.ndim, cfg.problem.box);
    this.speciesGroups = speciesGroups(cfg.problem);
    this.n = cfg.n;
    this.nz = cfg.ndim < 3 ? 1 : cfg.n;
    this.levels = cfg.amrLevels;
    this.n0 = cfg.n >> this.levels;
    if (this.n0 % BS !== 0 || this.n0 < BS) throw new Error(`the coarsest level needs a multiple of ${BS} cells per side (got ${this.n0})`);
    this.dx0 = cfg.problem.box / this.n0;
    const nr = this.n0 / BS;
    const roots = nr ** cfg.ndim;
    // Default size: what refining everywhere would need (leaves plus their parents), within the
    // device's GPU memory budget (atlasShape). create() falls back to a smaller atlas if the GPU
    // cannot hold that.
    const full = Math.ceil(roots * (1 << (cfg.ndim * this.levels)) * (cfg.ndim === 3 ? 8 / 7 : cfg.ndim === 2 ? 4 / 3 : 2));
    const explicit = slots || cfg.amrBudget;
    const fit = AmrSim.atlasLimits(d, {
      ndim: cfg.ndim,
      blockBytes: AmrSim.blockBytesFor(cfg),
      // (A view's flux register is one block's, and it records no fluxes: amr_mhd.ts.)
      register: !!cfg.problem.mhd && !cfg.viewOnly,
      massFlux: this.recordsMassFlux,
      // The species' atlas holds them only with the state (not in a view of one field).
      groups: cfg.viewBaked ? 0 : this.speciesGroups,
    });
    const shape = AmrSim.atlasShape(d, cfg.ndim, fit, explicit || (cfg.ndim === 3 ? Math.max(216, full, roots * 2) : Math.max(full, roots * 2, 144)));
    this.slotsPerSide = shape.slotsPerSide;
    this.layers = shape.layers;
    this.cap = shape.cap;
    if (roots > this.cap) {
      throw new Error(
        fit.blocks < Infinity && roots > fit.blocks
          ? `${roots} root blocks need more GPU memory than this device allows (${Math.round(memoryBudget() / 2 ** 20)} MB): pick a lower resolution or more refinement levels`
          : `${roots} root blocks do not fit in an atlas of ${this.cap}`,
      );
    }
    noteAllocation(this.cap * AmrSim.blockBytesFor(cfg));

    const side = this.slotsPerSide * PAD;
    const t = (label: string) => tex3d(d, side, 'rgba32float', label, this.layers * (cfg.ndim < 3 ? 1 : PAD));
    // View only: what the steps alone use is one texel, so its bindings stay valid (viewBlockBytes).
    const view = cfg.viewOnly;
    const st = (label: string) => (view ? tex3d(d, 1, 'rgba32float', `${label} (view only: unused)`, 1) : t(label));
    // One field held (viewBaked): not even the state, only the baked field (bakedTex below).
    const bk = (label: string) => (cfg.viewBaked ? st(label) : t(label));
    for (let p = 0; p < 2; p++) this.state.push(p === 0 ? [bk(`U1 ${p}`), bk(`U2 ${p}`)] : [st(`U1 ${p}`), st(`U2 ${p}`)]);
    this.prim = [bk('W1'), st('W2')];
    // A stored metric (gr/stored.ts): its fields and their rates at every texel of the atlas,
    // filled by the metric that evolves beside this gas (gr/coupled.ts) before every step.
    if (metricOf(cfg)?.stored) this.storedMetric = StoredMetricTextures.blank(d, [side, side, this.layers * PAD]);
    if (cfg.viewBaked) {
      const a = this.slotsPerSide;
      this.bakedTex = d.createTexture({
        label: 'view only: the field shown',
        size: [a * BS, a * BS, cfg.ndim < 3 ? this.layers : this.layers * BS],
        dimension: '3d',
        format: 'rg32float',
        usage: GPUTextureUsage.STORAGE_BINDING | GPUTextureUsage.TEXTURE_BINDING | GPUTextureUsage.COPY_SRC,
      });
    }
    this.pred = [st('PA'), st('PB')];
    const G = this.speciesGroups;
    if (G > 0) {
      this.speciesDepth = this.layers * (cfg.ndim < 3 ? 1 : PAD);
      // The groups stack along z, and past 2048 texels in further stacks along y (species/species.ts).
      const [, sy, sz] = speciesAtlasSize(side, side, this.speciesDepth, G);
      if (Math.max(sy, sz) > d.limits.maxTextureDimension3D) {
        throw new Error(`${cfg.problem.species!.length} species need an atlas ${sy} x ${sz} texels, more than this GPU allows (${d.limits.maxTextureDimension3D}): pick a lower resolution`);
      }
      const ts = (label: string) => tex3d(d, side, 'rgba32float', label, sz, sy);
      this.species = [cfg.viewBaked ? st('species 0') : ts('species 0'), view ? st('species 1') : ts('species 1')];
      this.speciesX = view ? st('species fractions') : ts('species fractions');
      this.speciesHalf = view ? st('species half step') : ts('species half step');
      if (this.compCoeffs) this.comp = bk('composition');
    }
    if (this.recordsMassFlux) {
      const bytes = this.cap * speciesFaceBytes(cfg.ndim);
      this.massFlux = d.createBuffer({ label: 'face mass fluxes', size: bytes, usage: GPUBufferUsage.STORAGE });
      const window = massFluxWindowBytes(d);
      this.massFluxWindows =
        bytes <= window
          ? { lo: this.massFlux, hi: null, split: 0xffffffff }
          : { lo: { buffer: this.massFlux, offset: 0, size: window }, hi: { buffer: this.massFlux, offset: window, size: bytes - window }, split: window / 4 };
    }
    // Burning: each texel's heating rate over the last step (burn/burn.ts); else one texel of nothing.
    this.heat = burnSpec(cfg) ? tex3d(d, side, 'r32float', 'nuclear heating', this.layers * (cfg.ndim < 3 ? 1 : PAD)) : noHeat(d);
    const m = nr << this.levels;
    this.idx = d.createTexture({
      label: 'leaf index',
      // (A 1D run's is a row of m, folded into rows of IDX1_W: amr/grid.wgsl idx_texel.)
      size: cfg.ndim === 1 ? [Math.min(m, IDX1_W), Math.ceil(m / IDX1_W), 1] : [m, m, cfg.ndim === 3 ? m : 1],
      dimension: '3d',
      format: 'r32uint',
      // COPY_SRC: re-meshing a magnetic field reads the old index (mhd/amr_regrid.wgsl).
      usage: GPUTextureUsage.TEXTURE_BINDING | GPUTextureUsage.COPY_DST | GPUTextureUsage.COPY_SRC,
    });
    const storage = GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST | GPUBufferUsage.COPY_SRC;
    this.params = d.createBuffer({ size: PARAM_BYTES, usage: GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST });
    this.clock = d.createBuffer({ size: CLOCK_BYTES, usage: storage });
    this.clockPreview = d.createBuffer({ size: CLOCK_BYTES, usage: storage });
    this.brush = d.createBuffer({ size: BRUSH_BYTES, usage: GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST });
    this.sources = d.createBuffer({ size: SOURCE_BYTES, usage: GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST });
    this.bt = d.createBuffer({ size: this.cap * BT_STRIDE * 4, usage: storage });
    this.listAll = d.createBuffer({ size: (this.cap + 1) * 4, usage: storage });
    this.listLeaf = d.createBuffer({ size: (this.cap + 1) * 4, usage: storage });
    this.listPlain = d.createBuffer({ size: (this.cap + 1) * 4, usage: storage });
    this.listMatch = d.createBuffer({ size: (this.cap + 1) * 4, usage: storage });
    for (let l = 0; l <= this.levels; l++) this.listLevel.push(d.createBuffer({ size: (this.cap + 1) * 4, usage: storage }));
    this.gfield = st('gravity field');
    this.bh = d.createBuffer({ size: MASS_FLOATS * 4, usage: storage });
    this.dummyPhi = d.createTexture({ size: [1, 1, 1], dimension: '3d', format: 'r32float', usage: GPUTextureUsage.TEXTURE_BINDING });
    this.flags = d.createBuffer({ size: this.cap * 4, usage: storage });
    this.rg = d.createBuffer({ size: this.cap * RG_STRIDE * 4, usage: storage });
    this.paintBuf = d.createBuffer({ size: this.levels > 0 && cfg.problem.surfaces ? BodyBands.bytes(cfg.ndim, this.cap) : 4 * (2 + this.cap), usage: storage });
    this.flagStaging = d.createBuffer({ size: this.cap * 4, usage: GPUBufferUsage.COPY_DST | GPUBufferUsage.MAP_READ });
    const list = () => d.createBuffer({ size: (this.cap + 1) * 4, usage: storage });
    this.bins = list();
    this.binsB = list();
    this.listAct = list();
    this.listUpd = list();
    this.listEnd = list();
    this.listDep = list();
    this.binCnt = d.createBuffer({ size: 16, usage: storage });
    this.binArgs = d.createBuffer({ size: BIN_ARGS_BYTES, usage: storage | GPUBufferUsage.INDIRECT });
    this.binStaging = d.createBuffer({ size: BIN_ARGS_BYTES, usage: GPUBufferUsage.COPY_DST | GPUBufferUsage.MAP_READ });
    this.staging = d.createBuffer({ size: DIAG_FLOATS * 4, usage: GPUBufferUsage.COPY_DST | GPUBufferUsage.MAP_READ });
  }

  /**
   * What bounds a run's atlas on this device: `blocks`, the most blocks it may hold, and
   * `groups`, the species' groups stacked in its atlas (whose sides bound it too: atlasShape).
   */
  static atlasLimits(
    d: GPUDevice,
    o: { ndim: 1 | 2 | 3; blockBytes: number; register: boolean; massFlux: boolean; groups: number },
  ): { blocks: number; groups: number } {
    const { ndim, groups } = o;
    // The device's GPU memory budget (gpu/memory.ts: set by the user, or guessed: 2.5 GB on a
    // desktop, 1 GB on a phone, less after a crash), the atlas being nearly all of a run's memory.
    let fit = Math.floor(memoryBudget() / o.blockBytes);
    // A magnetic field's flux register is one buffer of a few kB per block: no more blocks than it may hold.
    if (o.register) fit = Math.min(fit, Math.floor(maxBinding(d) / registerBytes(ndim)));
    // With species, the face mass fluxes are one buffer of some 59 kB per block in 3D, bound as
    // two windows of at most a binding's size each (massFluxWindows).
    if (o.massFlux) fit = Math.min(fit, Math.floor(massFluxMaxBytes(d) / speciesFaceBytes(ndim)));
    // Where the atlas textures cannot be render attachments, WebGPU zero-fills each on first use
    // through one staging buffer of its size, which may be no larger than a buffer may be (4 GiB
    // on NVIDIA; see tex3d in gpu/device.ts): a 35^3-block atlas's 5.5 GB textures lost the
    // device. Each atlas texture holds PAD^d texels of 16 bytes per block; the species' one
    // stacks its groups along z.
    if (!rendersTo3d(d)) fit = Math.min(fit, Math.floor(d.limits.maxBufferSize / (PAD ** ndim * 16 * Math.max(1, groups))));
    return { blocks: Math.max(0, fit), groups };
  }

  /**
   * The most blocks a view-only atlas (SimConfig.viewOnly) of `blockBytes` a block may hold on
   * this device: what io/view.ts planView plans a checkpoint's view against. `groups`: the
   * species' groups, held with the state (0 when one field is held).
   */
  static viewCapacity(d: GPUDevice, ndim: 1 | 2 | 3, blockBytes: number, groups: number): number {
    return AmrSim.atlasShape(d, ndim, AmrSim.atlasLimits(d, { ndim, blockBytes, register: false, massFlux: false, groups })).cap;
  }

  /**
   * The atlas's shape for `want` blocks (Infinity: as many as fit), within `fit` (atlasLimits)
   * and what a texture's sides hold: a cube of slots in 3D, layers of squares in 2D. Its `cap`
   * may be less than `want` or `fit.blocks`, rounded down to that shape.
   */
  static atlasShape(d: GPUDevice, ndim: 1 | 2 | 3, fit: { blocks: number; groups: number }, want = Infinity): { slotsPerSide: number; layers: number; cap: number } {
    const limit = Math.floor(Math.min(d.limits.maxTextureDimension3D, 2048) / PAD);
    if (ndim === 3) {
      // 3D passes over the blocks, self-gravity's multigrid's too, run in slabs along z
      // (amr/dispatch.ts), so the dispatch limit does not bound the blocks.
      let side = Math.min(limit, Math.ceil(Math.cbrt(want) - 1e-9), Math.max(1, Math.floor(Math.cbrt(fit.blocks) + 1e-9)));
      // With species, their atlas's stacks of groups must fit a texture's sides too (thirteen
      // species, four groups: 51^3 blocks).
      if (fit.groups > 0) {
        const fits = (s: number) => Math.max(...speciesAtlasSize(s * PAD, s * PAD, s * PAD, fit.groups).slice(1)) <= d.limits.maxTextureDimension3D;
        while (side > 1 && !fits(side)) side--;
      }
      return { slotsPerSide: side, layers: side, cap: side ** 3 };
    }
    const w = Math.min(want, Math.max(1, fit.blocks));
    if (ndim === 1) {
      // A 1D block is a row of PAD texels (amr/grid.wgsl blk_origin): `side` slots to a row of
      // the atlas, `side` PAD rows to a layer, as many layers as it takes.
      const per = (s: number) => s * s * PAD;
      let side = 1;
      while (side < limit && per(side) < w) side++;
      while (side > 1 && per(side) > fit.blocks) side--;
      const layers = Math.max(1, Math.min(Math.ceil(w / per(side)), Math.floor(fit.blocks / per(side))));
      return { slotsPerSide: side, layers, cap: per(side) * layers };
    }
    const layers = Math.ceil(w / limit ** 2);
    const side = Math.min(limit, Math.floor(Math.sqrt(fit.blocks / layers) + 1e-9), Math.ceil(Math.sqrt(w / layers) - 1e-9));
    return { slotsPerSide: side, layers, cap: side ** 2 * layers };
  }

  /**
   * GPU bytes per atlas block: nine rgba32float textures (two state pairs, primitives,
   * predictor, gravity field) and two r32float ones (gravity's previous potential and its rate).
   */
  static blockBytes(ndim: 1 | 2 | 3, mhd = false, speciesGroups = 0, comp = false): number {
    // A magnetic field adds its own atlas textures and its flux register (mhd/amr_mhd.ts).
    // Species add four atlas textures of their groups (the fractions at both parities, at the
    // half step and as fractions), the composition's moments where they set the equation of
    // state, and their face mass fluxes: for the 13 network species, more than the rest of a
    // block together.
    // (Burning, which needs species, adds its heating rate: 4 bytes a texel, counted with them.)
    const texel = 9 * 16 + 2 * 4 + (mhd ? MHD_BLOCK_BYTES : 0) + speciesGroups * 4 * 16 + (speciesGroups > 0 ? 4 : 0) + (speciesGroups > 0 && comp ? 16 : 0);
    return PAD ** ndim * texel + (mhd ? registerBytes(ndim) : 0) + (speciesGroups > 0 ? speciesFaceBytes(ndim) : 0);
  }

  /**
   * GPU bytes per atlas block in view only (SimConfig.viewOnly): io/view.ts viewBlockBytes.
   */
  static viewBlockBytes(cfg: SimConfig): number {
    const groups = speciesGroups(cfg.problem);
    return viewBlockBytes(cfg.ndim, cfg.problem.mhd !== undefined, groups, groups > 0 && problemCoefficients(cfg.problem, cfg.eosParams.gamma) !== null);
  }

  /** Bytes of one block of the atlas for a run's problem (blockBytes with its field and species). */
  static blockBytesFor(cfg: SimConfig): number {
    if (cfg.viewBaked) return viewBakedBlockBytes(cfg.ndim) + (cfg.viewFaces ? viewFacesBlockBytes(cfg.ndim) : 0);
    if (cfg.viewOnly) return AmrSim.viewBlockBytes(cfg);
    const groups = speciesGroups(cfg.problem);
    // Implicit pressure (amr/pressure.ts): six one-channel atlases, the state the step started
    // from (four channels), and a gas's switches (one).
    const implicit = implicitPressure(cfg) ? (10 + (cfg.eos === 'liquid' ? 0 : 1)) * 4 * PAD ** cfg.ndim : 0;
    // Radiation (amr/radiation.ts): its atlases, and the face mass fluxes if the species do not already record them.
    const rad = radiationOn(cfg) ? AmrRad.blockBytes(cfg.ndim) + (groups > 0 ? 0 : speciesFaceBytes(cfg.ndim)) : 0;
    // Forces on bodies (hydro/forces.ts): two four-channel atlases.
    const walls = forcesOn(cfg) ? 2 * 16 * PAD ** cfg.ndim : 0;
    return AmrSim.blockBytes(cfg.ndim, cfg.problem.mhd !== undefined, groups, groups > 0 && problemCoefficients(cfg.problem, cfg.eosParams.gamma) !== null) + implicit + rad + walls;
  }

  /**
   * Build the simulation; if the GPU runs out of memory, try again with a smaller atlas.
   * @param opts.deferUpdate return before the update pass has compiled (the slowest by far:
   *   2.2 s of a 3.4 s build on a cold cache, measured for the 2D default). The run can be
   *   shown meanwhile; it is `preparing`, and takes no steps, until `compiled` resolves.
   */
  static async create(gpu: Gpu, cfg: SimConfig, opts: { deferUpdate?: boolean } = {}): Promise<AmrSim> {
    // A tabulated equation of state needs its table on the device (eos/tables.ts).
    await prepareEosTable(gpu.device, cfg.eos, cfg.eosParams);
    await cfg.metric?.together?.prepare?.();
    const why = refusal(cfg) ?? (implicitPressure(cfg) && implicitBlocksUnsupported(cfg) ? `Implicit pressure: ${implicitBlocksUnsupported(cfg)}` : null);
    if (why) throw new Error(why);
    let lastTried: number | null = null;
    for (let slots = 0; ; ) {
      // A resource the GPU cannot make (out of memory, or larger than it allows one to be, which
      // is a validation error) fails the attempt, which is made again with fewer blocks. The
      // validation scope also keeps the errors that follow from it (views of a texture that was
      // never made) out of the page's error list.
      gpu.device.pushErrorScope('out-of-memory');
      gpu.device.pushErrorScope('validation');
      let sim: AmrSim | null = null;
      let failure: unknown = null;
      // The errors of making the resources, asked for once they are all made: an atlas the GPU
      // could not make is given up then, not after the initial conditions are set up and a star
      // settled on it (with gravity broken, all 30 rounds), which made each retry take minutes.
      let early: GPUError | null = null;
      const allocated = async () => {
        const inv = await gpu.device.popErrorScope();
        early = (await gpu.device.popErrorScope()) ?? inv;
        gpu.device.pushErrorScope('out-of-memory');
        gpu.device.pushErrorScope('validation');
        if (early) throw early;
      };
      try {
        sim = await AmrSim.build(gpu, cfg, slots, !!opts.deferUpdate, (s) => ((sim = s), allocated()));
        await gpu.device.queue.onSubmittedWorkDone();
      } catch (e) {
        if (e !== early) failure = e;
      }
      const later = await gpu.device.popErrorScope();
      const invalid: GPUError | null = early ?? later;
      const oom = early ?? (await gpu.device.popErrorScope()) ?? later;
      if (early) await gpu.device.popErrorScope(); // the out-of-memory scope, still open
      if (!oom && sim && !failure) {
        try {
          await sim.pairMetric();
        } catch (e) {
          sim.destroy();
          throw e;
        }
        return sim;
      }
      const tried = sim?.cap ?? slots;
      sim?.destroy();
      const next = Math.floor(tried * 0.85 ** cfg.ndim);
      const roots = ((cfg.n >> cfg.amrLevels) / BS) ** cfg.ndim;
      // An atlas no smaller than the last one tried (a 3D atlas rounds a request up to a cube)
      // fails again the same way: give up rather than try it forever.
      const stuck = lastTried !== null && tried >= lastTried;
      lastTried = tried;
      if (!oom || !tried || next < roots * 2 || stuck) {
        throw failure ?? new Error(`not enough GPU memory for the adaptive mesh at this resolution${invalid ? ` (${firstLine(invalid.message)})` : ''}`);
      }
      console.warn(`adaptive mesh: ${invalid ? `could not make its resources (${firstLine(invalid.message)})` : 'out of GPU memory'} with ${tried} blocks, retrying with ${next}`);
      slots = next;
    }
  }

  /** `allocated`: called with the simulation once its resources are made, before it is set up; throws if they failed. */
  private static async build(gpu: Gpu, cfg: SimConfig, slots: number, deferUpdate: boolean, allocated: (sim: AmrSim) => Promise<void>): Promise<AmrSim> {
    setLoadStage('Allocating the mesh');
    const sim = new AmrSim(gpu, cfg, slots);
    setLoadStage(COMPILE_STAGE);
    compileSetup(['adaptive', slots, deferUpdate, cfg]);
    const d = sim.device;
    const v = (t: GPUTexture) => t.createView();
    const depth = cfg.ndim < 3 ? 1 : BS;
    // Every pipeline is asked for before any is awaited, so the browser compiles them all at
    // once (gpu/device.ts). The hydro passes, the slowest, start first; buildHydro below finds
    // them compiled or compiling.
    sim.hydroPipelines();
    // With species the indicator also reads their fractions, ghosts included (amr/species_assemble.wgsl).
    // With burning, also how fast it burns (burn/burn.ts).
    const burn = burnSpec(cfg);
    const flagSlots: Record<string, string> = { flag_species: flagSpeciesSlot(sim.speciesGroups, sim.speciesDepth), relativity: hydroSlots(cfg).relativity };
    // (The network's fronts are refined on the jumps in its species alone.)
    if (burn && !isNetworkBurn(burn)) Object.assign(flagSlots, { flag_burn: flagBurnSlot(burn, cfg.problem.species), eos: hydroSlots(cfg).eos });
    const spec = debrisSpec(cfg);
    if (spec) sim.debrisBuf = new DebrisBuffers(d, spec);
    // The self-gravity solver (multigrid, multipoles: some 25 passes, compiled alongside the
    // update) only for a run with self-gravity: 3D, or an axisymmetric (R, z) run (its passes in
    // their 2D form). Switched on later, it is built then (buildHydro). Without it the field
    // atlas holds the point masses alone. (A 1D run's is a prefix sum, the monopole passes':
    // buildMonopole.)
    const solver = sim.wantsSolver;
    // (Light particles hold the step to their own speeds: particles/clock_on.wgsl.)
    const pclock: Record<string, string> = particleSetOn(cfg) && (particlesOn(cfg) || sim.timeBins === 0) ? { pclock: 'particles/clock_on.wgsl' } : {};
    // Light particles: their buffers now (their pipelines once the field and potential atlases exist),
    // and their pull on the point masses (particles/heavy.wgsl).
    // (A tools-only set only without local timesteps: their cycles do not step particles, and the
    // two never share a run, as a setup's particles turn the timesteps off: timeBins.)
    if (particleSetOn(cfg) && (particlesOn(cfg) || sim.timeBins === 0)) sim.particles = new ParticleSet(sim.particleHost(), initialParticles(cfg, sim.dx0 / (1 << sim.levels)).capacity);
    const light = sim.particles?.lightPull() ?? { slots: {}, bindings: {} };
    // The point masses' passes: in a view only (nothing stepped) for masses whose field it
    // shows (encodeSolve at reset), else not compiled (their sums alone took 1.1 s).
    const massPasses = !cfg.viewOnly || followsBinary(cfg) || (!spherical(cfg) && initialMasses(cfg, sim.massDx).length > 0);
    [sim.redDt, sim.pClock, sim.pFlag, sim.redBh, sim.pBhDrift, sim.pBhKick, sim.pBhEval, sim.pMassField, sim.pCensus] = await Promise.all([
      Reducer.create(
        d,
        [sim.cap * BS, BS, depth],
        [MAX, MAX],
        '',
        {},
        [],
        'amr timestep',
        [flatGroups(cfg.ndim, NG), sim.cap, 1], // one record per workgroup of the assembly pass
      ),
      computePipeline(d, assemble('hydro/clock.wgsl', pclock), 'clock', { PER_DX: 1, ...clockPressure(cfg) }),
      computePipeline(d, assemble('amr/flag.wgsl', flagSlots), 'amr flag'),
      // Point masses, in 2D and 3D: their reduction over the leaf cells and their orbit passes.
      massPasses
        ? MassSums.create(
            d, MAX_MASSES, [sim.cap * BS, BS, depth], 'amr/bh_moment.wgsl', { bins: 'amr/bins_off.wgsl' },
            [0, 1].map((p) => ({ 0: sim.params, 1: v(sim.state[p][0]), 2: sim.bh, 3: v(sim.state[p][1]), 4: sim.clock, 30: sim.bt })), 'amr point masses',
            { source: 'amr/mass_gas.wgsl', bindings: { 79: v(sim.idx) } },
          )
        : undefined,
      massPasses ? computePipeline(d, assemble('gravity/bh_drift.wgsl'), 'point mass drift') : undefined,
      massPasses ? computePipeline(d, assemble('gravity/bh_kick.wgsl', light.slots), 'point mass kick') : undefined,
      massPasses ? computePipeline(d, assemble('gravity/bh_kick.wgsl', light.slots), 'point mass accelerations', { LIVE: 0 }) : undefined,
      // No solver: the field atlas holds the point masses alone.
      !solver ? computePipeline(d, assemble('amr/gravity/field.wgsl', FIELD_SLOTS), 'amr point mass field') : undefined,
      spec ? computePipeline(d, assemble('debris/census_amr.wgsl'), 'amr debris census') : undefined,
      solver ? sim.buildSolver() : undefined,
    ]);
    await sim.particles?.build();
    sim.particles?.setSelfGravity(sim.selfGravity);
    const prate = (sim.particles ? { 4: sim.particles.head } : {}) as Record<number, GPUBuffer>;
    sim.gClock = bindGroup(d, sim.pClock, { 0: sim.params, 1: sim.redDt.result, 2: sim.clock, 3: sim.bh, ...prate });
    sim.pClockPreview = await computePipeline(d, assemble('hydro/clock.wgsl', pclock), 'clock preview', { PER_DX: 1, ADVANCE_DRIVE: 0, ...clockPressure(cfg) });
    sim.gClockPreview = bindGroup(d, sim.pClockPreview, { 0: sim.params, 1: sim.redDt.result, 2: sim.clockPreview, 3: sim.bh, ...prate });
    if (cfg.problem.mhd) {
      const side = sim.slotsPerSide * PAD;
      if (radiationOn(cfg)) {
        const at = sim.state[0][0];
        sim.radRA = tex3d(d, at.width, 'rgba32float', 'radiation with ghosts', at.depthOrArrayLayers, at.height);
      }
      // View only: the display reads the faces at the parity of the state (fieldResources); the rest is one texel.
      sim.mhd = await AmrMhd.create({
        device: d, cfg, cap: sim.cap,
        texture: (label, format = 'rgba32float') =>
          cfg.viewOnly && ((cfg.viewBaked && !cfg.viewFaces) || label !== 'face field 0') ? tex3d(d, 1, format, `${label} (view only: unused)`, 1) : tex3d(d, side, format, label, sim.layers * (cfg.ndim < 3 ? 1 : PAD)),
        prim: sim.prim,
        params: sim.params, clock: sim.clock, bt: sim.bt, listLeaf: sim.listLeaf, idx: sim.idx, rg: sim.rg, brush: sim.brush,
        state: sim.state, half: sim.pred, rates: sim.redDt.first, slots: sim.slots, gfield: sim.gfield, bh: sim.bh, massFlux: sim.massFluxWindows ?? undefined, radRA: sim.radRA,
        bins: { A: sim.bins, LL: sim.listEnd, LU: sim.listUpd, LD: sim.listDep, args: sim.binArgs },
        ...(sim.comp ? { comp: { texture: sim.comp, species: sim.species, parity: () => sim.speciesCur } } : {}),
      });
    }
    // With a magnetic field the refinement indicator reads its assembly's primitives (the same layout).
    const flagW = sim.mhd ? sim.mhd.primitives : sim.prim;
    sim.gFlag = bindGroup(d, sim.pFlag, {
      0: sim.params, 1: v(flagW[0]), 2: v(flagW[1]), 3: sim.flags, 4: sim.bh, 30: sim.bt, 31: sim.listLeaf,
      ...((sim.speciesX ? { 5: v(sim.speciesX) } : {}) as Record<number, GPUTextureView>),
    });
    if (sim.specAllowed) {
      const [pCmp, pHold] = await Promise.all([
        computePipeline(d, assemble('amr/flag_hold.wgsl'), 'amr check decide', { MODE: 0, NCH: 1 << cfg.ndim, NFACE: 2 * cfg.ndim }),
        computePipeline(d, assemble('amr/flag_hold.wgsl'), 'amr check hold', { MODE: 1, NCH: 1 << cfg.ndim, NFACE: 2 * cfg.ndim }),
      ]);
      const u = d.createBuffer({ label: 'amr check hold', size: 16, usage: GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST });
      const ref = d.createBuffer({ label: 'amr check refinable', size: sim.cap * 4, usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST });
      const cand = d.createBuffer({ label: 'amr check mergeable', size: sim.cap * (1 + 2 * cfg.ndim) * 4, usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST });
      const diff = d.createBuffer({ label: 'amr check re-meshes', size: 4, usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST });
      sim.spec = {
        u, ref, cand, diff, pCmp, pHold,
        gCmp: bindGroup(d, pCmp, { 1: sim.flags, 2: ref, 3: diff, 4: sim.clock, 5: u, 6: cand }),
        gHold: bindGroup(d, pHold, { 1: sim.flags, 2: ref, 3: diff, 4: sim.clock, 5: u, 6: cand }),
      };
    }
    if (sim.pBhDrift) sim.gBhDrift = bindGroup(d, sim.pBhDrift, { 0: sim.params, 1: sim.clock, 2: sim.bh });
    if (followsBinary(cfg)) {
      sim.redFrame = await Reducer.create(
        d, [sim.cap * BS, BS, depth], new Array(FRAME_SUMS).fill(SUM), 'amr/frame_moment.wgsl', {},
        [0, 1].map((p) => ({ 0: sim.params, 1: v(sim.state[p][0]), 2: sim.bh, 3: v(sim.state[p][1]), 4: v(sim.gfield), 30: sim.bt })), 'amr binary frame',
      );
    } else sim.frameZeros = frameZeros(d);
    if (sim.redBh && sim.pBhKick && sim.pBhEval) {
      const kick = { 0: sim.params, 1: sim.clock, 2: sim.redBh.result, 3: sim.bh, 4: sim.redFrame?.result ?? sim.frameZeros!, ...light.bindings };
      sim.gBhKick = bindGroup(d, sim.pBhKick, kick);
      sim.gBhEval = bindGroup(d, sim.pBhEval, kick);
    }
    if ((spherical(cfg) && (isSelfGravity(cfg.gravity) || (cfg.problem.masses?.(cfg.params, cfg.G, cfg.problem.box / cfg.n, cfg.ndim).length ?? 0) > 0)) || (cfg.ndim === 1 && isSelfGravity(cfg.gravity))) await sim.buildMonopole();
    if (sim.pMassField) {
      // The potential bindings are never read (there is none), but the pass declares them.
      sim.gMassField = bindGroup(d, sim.pMassField, {
        0: sim.params, 1: v(sim.dummyPhi), 2: v(sim.dummyPhi), 3: v(sim.gfield), 5: sim.clock, 30: sim.bt, 31: sim.listAll,
      });
    }
    await sim.buildHydro(deferUpdate);
    await allocated(sim);
    await showLoadStage(INIT_STAGE);
    await sim.reset();
    endLoadStage(INIT_STAGE);
    await sim.settled;
    return sim;
  }

  /** Bins of per-block timesteps in use (0 = off). */
  private get timeBins(): number {
    // A view (viewOnly) steps nothing: none of their passes is compiled.
    if (this.cfg.viewOnly) return 0;
    // Species are moved with one timestep for all blocks (amr/species.wgsl).
    if (this.speciesGroups > 0) return 0;
    // So is the radiation, and all blocks sweep together (amr/radiation.ts).
    if (radiationOn(this.cfg)) return 0;
    // Light particles step with the whole mesh: their deposit must be in every solve, and
    // within a cycle the potential is solved block by block (plans/hybrid-particles.md 3.3).
    if (particlesOn(this.cfg)) return 0;
    const most = isSelfGravity(this.cfg.gravity) ? MAX_TIME_BINS_SELF_GRAVITY : MAX_TIME_BINS;
    if (this.cfg.timeBins === TIME_BINS_AUTO) {
      // Automatic: cycles of up to 16 substeps, wherever per-block timesteps are available. The
      // polls of their saving (BIN_SHARE_MAX) go back to one timestep while they save too little.
      // Not 32: a 6-level 2D Sedov blast took 1.1 to 1.2 s to t = 0.01 with 16, 1.3 s with 32
      // (the same block updates), and a movie's frame times held cycles of 32 so that the run
      // went on differently from one not recorded (tests/gpu/api.spec.ts, a movie with a time
      // cadence), where 16 and fewer leave it exactly as it was.
      // Not with self-gravity, where they are asked for by name: a 3D tidal disruption (6 levels,
      // n = 1024, to t = 2) took 9% less time with them but drifted 40% more in total energy
      // (+0.0113 against +0.0082 of -0.429), the potential of blocks between solves being carried
      // forward at its last rate (MAX_TIME_BINS_SELF_GRAVITY).
      // Nor on blocks without levels of refinement (a uniform grid past a texture's side), which
      // step as the uniform grid does, nor with obstacles, whose forces are summed over steps all
      // blocks take together (validation force-balance: the force on a cylinder in a channel no
      // longer matched the momentum it took up).
      // Nor, so far, with a magnetic field in an axisymmetric run (the extrapolated coarse faces and edges have no radial weights).
      const refused = this.levels === 0 || !!this.cfg.problem.surfaces || implicitPressure(this.cfg) || cosmologyOf(this.cfg) !== null || isSelfGravity(this.cfg.gravity) || (cylindrical(this.cfg) && !!this.cfg.problem.mhd);
      return refused ? 0 : Math.min(most, TIME_BINS_AUTO_MOST);
    }
    return Math.max(0, Math.min(most, Math.floor(this.cfg.timeBins || 0)));
  }
  /** Per-block timesteps are stepping the run (they are on, and not paused for saving too little). */
  private get binsLive(): boolean {
    return this.builtBins > 0 && this.binPause === 0;
  }

  private get slots() {
    const on = this.timeBins > 0;
    return {
      ...hydroSlots(this.cfg),
      // Implicit pressure for a gas with an energy: the update keeps its face velocities.
      ap_store: implicitPressure(this.cfg) && this.cfg.eos !== 'liquid' ? 'amr/pressure/store_on.wgsl' : 'amr/pressure/store_off.wgsl',
      ap_lag: implicitPressure(this.cfg) && this.cfg.eos !== 'liquid' ? 'amr/pressure/lag_gas.wgsl' : 'amr/pressure/lag_liquid.wgsl',
      ...(implicitPressure(this.cfg) && this.cfg.eos !== 'liquid' ? { ap_acc: 'const AP_ACC = true;\n#include "amr/pressure/acc_gas.wgsl"\n' } : {}),
      bins: on ? 'amr/bins_on.wgsl' : 'amr/bins_off.wgsl',
      mid: on ? 'amr/mid_on.wgsl' : 'amr/mid_off.wgsl',
      species: this.recordsMassFlux ? 'amr/species_on.wgsl' : 'amr/species_off.wgsl',
      ...(radiationOn(this.cfg) ? { rad_rate: 'amr/rad_rate_on.wgsl', mhd_rad_rate: 'mhd/amr_rad_rate_on.wgsl', rad_field: this.cfg.problem.mhd ? 'mhd/amr_rad_field_on.wgsl' : 'radiation/field_off.wgsl' } : {}),
      comp_src: compSrcSlot(this.compCoeffs, this.speciesDepth),
      ...this.mfSlots,
    };
  }

  /** The composition moments for a pass that reads them (binding 27), if they vary. */
  private get compIn(): Record<number, GPUTextureView> {
    return this.comp ? { 27: this.comp.createView() } : {};
  }

  /**
   * Before the display of a field with derivatives (render/renderer.ts DERIVATIVE_FIELDS): the
   * primitives, ghosts and all, of the state as it is now, which amr/field.wgsl takes them from.
   * A step with implicit pressure leaves those of its advected state, before the correction
   * (encodeSteps), and drawn from those the liquid's density gradient showed the pressure the
   * correction removes: a different picture after the page's own steps than after a script's,
   * whose diagnostics readout came between. Every step rebuilds them as it starts (previewDt).
   */
  encodeDisplayPrimitives(enc: GPUCommandEncoder): void {
    if (this.settling || this.compiling || this.destroyed) return;
    const pass = beginPass(enc);
    if (this.mhd) {
      this.mhd.encodeAssembly(pass, this.cur, () => this.flat(pass, this.nLeaf, NG));
    } else {
      this.rad?.encodeAssemble(pass, this.cur, this.nLeaf);
      pass.setPipeline(this.pAssemble);
      pass.setBindGroup(0, this.assembleGroup(this.cur));
      this.flat(pass, this.nAll, NG);
    }
    pass.end();
  }

  /** The assembly's bind group for the state of parity p (and the species as they are now). */
  private assembleGroup(p: number): GPUBindGroup {
    return this.comp ? this.gAssembleQ[p][this.speciesCur] : this.gAssemble[p];
  }

  /**
   * The update's face-flux tile (amr/tile.wgsl): on if it fits in the device's workgroup
   * memory. 576 faces in 2D, 896 in 3D, of 32 bytes each plus 16 for the viscous part; 3D with
   * viscosity (43 KB) gathers instead.
   */
  private tileConstants(): Record<string, number> {
    const flat = this.cfg.ndim < 3;
    const bytes = (flat ? 576 : 896) * (this.cfg.viscosity > 0 ? 48 : 32);
    const fits = bytes <= this.device.limits.maxComputeWorkgroupStorageSize;
    // (A 1D run's blocks are rows, which the tile's boxes of four 2D blocks are not: it gathers.)
    return { TILE: fits && this.cfg.ndim !== 1 ? 1 : 0, TILE_2D: flat ? 1 : 0 };
  }

  /**
   * The hydro passes' pipelines for the current settings (compiled once, see gpu/device.ts). A
   * magnetized run steps with the MHD passes alone: no prediction or update (the update, the
   * slowest pass of all to compile, would only hold its load up); and a view (viewOnly) steps
   * not at all.
   */
  private hydroPipelines() {
    const d = this.device;
    const slots = this.slots;
    const hydro = !this.cfg.problem.mhd && !this.cfg.viewOnly;
    return [
      computePipeline(d, assemble('amr/assemble.wgsl', slots), 'amr assemble'),
      hydro ? computePipeline(d, assemble('amr/predict.wgsl', slots), 'amr predict') : null,
      hydro ? computePipeline(d, assemble('amr/update.wgsl', slots), 'amr update', this.tileConstants()) : null,
      computePipeline(d, assemble('amr/regrid.wgsl', slots), 'amr regrid'),
      // With a field the correction keeps its energy out of what it rebuilds (MHD).
      // (Sinks take their gas in it: particles/sinks_on.wgsl.)
      computePipeline(d, assemble('amr/correct.wgsl', { ...slots, ...(this.particles?.sinkPass()?.slots ?? {}) }), 'amr gravity correct', { MHD: this.cfg.problem.mhd ? 1 : 0 }),
      computePipeline(d, assemble('amr/brush.wgsl', slots), 'amr brush'),
      // On an adaptive mesh without per-block timesteps, the update again for the leaves with no
      // refined neighbor: without the matching at refinement boundaries (see pUpdatePlain).
      hydro && this.levels > 0 && this.timeBins === 0
        ? computePipeline(d, assemble('amr/update.wgsl', slots), 'amr update (no refined faces)', { ...this.tileConstants(), MATCH: 0 })
        : null,
    ] as const;
  }

  /**
   * (Re)build every pipeline that depends on the EOS, Riemann solver or limiter. Deferred, the
   * update pass is bound once it has compiled, and steps wait for it (see `create`).
   */
  async buildHydro(deferUpdate = false) {
    this.closeCycle();
    if (this.solverMissing) {
      // Self-gravity switched on in a run built without it: its solver now, its potential
      // started as reset() starts it (refreshPotential() then solves it).
      await this.buildSolver();
      const flat = this.cfg.ndim < 3;
      this.grav!.clear([...this.tree.lists().byLevel[0]].map((slot) => this.origin(slot).map((o, a) => (flat && a === 2 ? o : o - NG))));
      this.particles?.setSelfGravity(this.selfGravity);
    }
    const epoch = ++this.hydroEpoch;
    const d = this.device;
    const slots = this.slots;
    const v = (t: GPUTexture) => t.createView();
    // The diagnostics' reduction compiles alongside the hydro passes.
    const diag = Reducer.create(
      d,
      [this.cap * BS, this.cfg.ndim === 1 ? 1 : BS, this.cfg.ndim < 3 ? 1 : BS],
      DIAG_OPS,
      'amr/diagnostics.wgsl',
      slots,
      [0, 1].map((p) => ({ 0: this.params, 1: v(this.state[p][0]), 2: v(this.state[p][1]), 3: v(this.grav?.phi ?? this.sphMono?.phi ?? this.dummyPhi), 4: v(this.heat), 30: this.bt, ...this.compIn })),
      'amr diagnostics',
    );
    diag.catch(() => {}); // a failure is reported where it is awaited, below
    const [assembleP, predictP, updateP, regridP, correctP, brushP, plainP] = this.hydroPipelines();
    // Not deferred, the update pass changes over together with the others.
    let pUpdate: GPUComputePipeline | null | undefined;
    let pPlain: GPUComputePipeline | null | undefined;
    let pPredict: GPUComputePipeline | null;
    [this.pAssemble, pPredict, this.pRegrid, this.pCorrect, this.pBrush, pUpdate, pPlain] = await Promise.all([
      assembleP, predictP, regridP, correctP, brushP, deferUpdate ? undefined : updateP, deferUpdate ? undefined : plainP,
    ]);
    if (pPredict) this.pPredict = pPredict;
    if (radiationOn(this.cfg)) {
      if (this.rad) await this.rad.rebuild(slots, this.compIn);
      else {
        const at = this.state[0][0];
        this.rad = await AmrRad.create(
          {
            device: d, cfg: this.cfg, cap: this.cap,
            texture: (label, format = 'rgba32float') => tex3d(d, at.width, format, label, at.depthOrArrayLayers, at.height),
            params: this.params, clock: this.clock, bt: this.bt, listLeaf: this.listLeaf, rg: this.rg, state: this.state, prim: this.prim[0],
            massFlux: this.massFluxWindows!,
            flat: (pass, count, reach) => this.flat(pass, count, reach),
            interior: (pass, count) => this.interior(pass, count),
            ra: this.radRA, faces: this.mhd?.faces, flags: this.flags,
          },
          slots, this.compIn,
        );
      }
    } else {
      this.rad?.destroy();
      this.rad = undefined;
    }
    // Forces on bodies: their atlases (both parts, so that viscosity may be turned on mid-run) and reduction, once.
    if (forcesOn(this.cfg) && !this.walls) {
      const at = this.state[0][0];
      this.walls = await WallForces.create(
        d, (label) => tex3d(d, at.width, 'rgba32float', `amr ${label}`, at.depthOrArrayLayers, at.height), true, this.cfg.problem.bodies!,
        [this.cap * BS, this.cfg.ndim === 1 ? 1 : BS, this.cfg.ndim < 3 ? 1 : BS], 'amr/forces.wgsl', slots, this.params, { 30: this.bt },
      );
    }
    if (implicitPressure(this.cfg)) {
      const c = this.cfg;
      if (c.eos !== 'liquid' && !this.faceVel) {
        const at = this.state[0][0];
        this.faceVel = [0, 1].map((i) => tex3d(d, at.width, 'rgba32float', `amr face velocities ${i}`, at.depthOrArrayLayers, at.height));
        this.lagP = tex3d(d, at.width, 'r32float', 'amr carried pressure', at.depthOrArrayLayers, at.height);
      }
      // (A gas's open face carries no pressure gradient, as on the uniform grid: amr/pressure/coef_gas.wgsl.)
      const kind = (b: number) => (b === PERIODIC ? PF_PERIODIC : (b === 1 || b === 3) && this.cfg.eos === 'liquid' ? PF_OPEN : PF_CLOSED);
      this.prs ??= await AmrPressure.create({
        device: d, params: this.params, clock: this.clock, bt: this.bt, listLeaf: this.listLeaf, listLevel: this.listLevel, levels: this.levels,
        state: this.state, prim: this.prim[0], prim2: this.prim[1], slots, walls: this.walls?.correctBindings(),
        massFlux: this.recordsMassFlux && this.massFluxWindows ? this.massFluxWindows : undefined,
        gas: this.faceVel ? { faceLo: this.faceVel[0], faceHi: this.faceVel[1], lag: this.lagP!, gfield: this.gfield, bh: this.bh } : undefined,
        flat: (pass, count, reach) => this.flat(pass, count, reach),
        rootDims: [this.n0, this.n0, c.ndim < 3 ? 1 : this.n0], dx0: this.dx0, lo: c.bcLo.map(kind), hi: c.bcHi.map(kind),
        interior: (pass, count) => this.interior(pass, count),
        ...(this.comp ? { comp: this.comp } : {}),
      });
      this.prs.setTolerance(c.pressureTol);
    } else {
      this.prs?.destroy();
    for (const t of this.faceVel ?? []) t.destroy();
    this.lagP?.destroy();
      this.prs = undefined;
    }
    this.gBrush = [0, 1].map((p) =>
      bindGroup(d, this.pBrush, {
        0: this.params, 1: this.brush, 2: v(this.state[p][0]), 3: v(this.state[p][1]), 5: v(this.state[1 - p][0]), 6: v(this.state[1 - p][1]),
        30: this.bt, 31: this.listLeaf, ...this.compIn,
      }),
    );
    const K = (this.builtBins = this.timeBins);
    await this.mhd?.setBins(K > 0, this.cfg, slots);
    if (K > 0) await this.buildBins(K);
    // Off, every block is in bin 0, as the display's time-bin field shows it (amr/field.wgsl).
    else d.queue.writeBuffer(this.bins, 0, new Uint32Array(this.cap + 1));
    // With per-block timesteps the passes also read the bins, and the assembly the half-step
    // predictions of blocks part way through a step.
    const bin: Record<number, Bindable> = K > 0 ? { 29: this.bins! } : {};
    const mid: Record<number, Bindable> = K > 0 ? { 7: v(this.pred[0]), 8: v(this.pred[1]) } : {};
    const predict = (list: GPUBuffer) =>
      bindGroup(d, this.pPredict, {
        0: this.params, 1: this.clock, 2: v(this.prim[0]), 3: v(this.prim[1]), 4: v(this.gfield), 5: v(this.pred[0]), 6: v(this.pred[1]), 20: this.bh, 30: this.bt, 31: list, ...bin,
        ...((this.lagP && implicitPressure(this.cfg) ? { 47: v(this.lagP) } : {}) as Record<number, GPUTextureView>),
        ...this.compIn,
      });
    const assembly = (p: number, list: GPUBuffer, q = -1) =>
      bindGroup(d, this.pAssemble, {
        0: this.params, 1: v(this.state[p][0]), 2: v(this.state[p][1]), 3: v(this.prim[0]), 4: v(this.prim[1]),
        5: v(this.gfield), 6: this.redDt.first, 20: this.bh, 30: this.bt, 31: list, ...bin, ...mid,
        ...((this.lagP && implicitPressure(this.cfg) ? { 47: v(this.lagP) } : {}) as Record<number, GPUTextureView>),
        ...((q >= 0 ? { 25: v(this.species[q]), 26: v(this.comp!) } : {}) as Record<number, GPUTextureView>),
        ...((this.rad ? { 28: v(this.rad.RA) } : {}) as Record<number, GPUTextureView>),
      });
    if (pPredict) this.gPredict = predict(this.listLeaf);
    this.gAssemble = [];
    this.gRegrid = [];
    this.gCorrect = [];
    this.gAssembleB = [];
    this.gCommit = [];
    this.gCommitB = [];
    this.gCorrectB = [];
    this.gCommitL = [];
    if (K > 0 && pPredict) this.gPredictB = predict(this.listEnd);
    for (let p = 0; p < 2; p++) {
      const o = 1 - p;
      // Second half kick: from the updated state (the other parity) back into this one.
      const correct = (list: GPUBuffer) =>
        bindGroup(d, this.pCorrect, {
          0: this.params, 1: this.clock, 2: v(this.state[o][0]), 3: v(this.state[o][1]), 4: v(this.gfield),
          5: v(this.state[p][0]), 6: v(this.state[p][1]), 7: this.bh, 30: this.bt, 31: list, ...bin, ...this.compIn,
          8: v(this.mhd?.faces[o] ?? this.noFaces()), ...(this.particles?.sinkPass()?.bindings ?? {}),
        });
      if (K > 0) {
        this.gAssembleB.push(assembly(p, this.listAct));
        // Back from the other parity into this one.
        const commit = (list: GPUBuffer) =>
          bindGroup(d, this.pCommit!, { 0: this.params, 1: v(this.state[o][0]), 2: v(this.state[o][1]), 3: v(this.state[p][0]), 4: v(this.state[p][1]), 31: list });
        this.gCommit.push(commit(this.listLeaf));
        this.gCommitB.push(commit(this.listUpd));
        this.gCommitL.push(commit(this.listEnd));
        this.gCorrectB.push(correct(this.listEnd));
      }
      this.gCorrect.push(correct(this.listLeaf));
      if (this.comp) this.gAssembleQ[p] = [0, 1].map((q) => assembly(p, this.listAll, q));
      else this.gAssemble.push(assembly(p, this.listAll));
      this.gRegrid.push(
        bindGroup(d, this.pRegrid, {
          0: this.params, 1: v(this.state[p][0]), 2: v(this.state[p][1]),
          3: v((this.mhd?.primitives ?? this.prim)[0]), 4: v((this.mhd?.primitives ?? this.prim)[1]),
          5: v(this.state[o][0]), 6: v(this.state[o][1]), 7: this.rg, 8: this.paintBuf, 9: v(this.mhd?.centered ?? this.dummyPhi), 30: this.bt, 31: this.listLeaf,
        }),
      );
    }
    const bindUpdate = (pipe: GPUComputePipeline, plain: GPUComputePipeline | null) => {
      if (epoch !== this.hydroEpoch) return; // rebuilt since
      this.pUpdate = pipe;
      this.gUpdate = [0, 1].map((p) => this.updateGroup(pipe, p));
      this.gUpdateB = K > 0 ? [0, 1].map((p) => this.updateGroup(pipe, p, this.listUpd)) : [];
      this.pUpdatePlain = K === 0 ? plain : null;
      this.gUpdatePlain = this.pUpdatePlain ? [0, 1].map((p) => this.updateGroup(this.pUpdatePlain!, p, this.listPlain)) : [];
      this.gUpdateMatch = this.pUpdatePlain ? [0, 1].map((p) => this.updateGroup(pipe, p, this.listMatch)) : [];
      this.compiling = false;
    };
    if (pUpdate) bindUpdate(pUpdate, pPlain ?? null);
    if (this.speciesGroups > 0) await this.buildSpecies();
    this.redDiag = await diag;
    // Comoving coordinates: the Layzer-Irvine integral, from the diagnostics' reduction after every
    // step, as on the uniform grid (not with a magnetic field).
    if (cosmologyOf(this.cfg) && !mhdOn(this.cfg)) {
      this.li ??= await LayzerIrvine.create(d);
      this.li.bind(this.params, this.clock, this.redDiag.result);
    } else {
      this.li?.destroy();
      this.li = undefined;
    }
    if (!deferUpdate || !updateP) {
      this.compiled = Promise.resolve();
      this.compiling = false;
      return;
    }
    this.compiling = true;
    this.compiled = Promise.all([updateP, plainP]).then(([u, plain]) => bindUpdate(u, plain), (e) => {
      // Nothing awaits a deferred build: say what went wrong where errors are shown.
      if (epoch === this.hydroEpoch) globalThis.dispatchEvent?.(new CustomEvent('shaderous-gpu-error', { detail: `The update pass failed to compile: ${(e as Error)?.message ?? e}` }));
      throw e;
    });
    this.compiled.catch(() => {});
  }

  /** Pipelines and bind groups of the species passes (amr/species_*.wgsl). */
  private async buildSpecies() {
    const d = this.device;
    const v = (t: GPUTexture) => t.createView();
    // (And the geometry: a spherical run's species are weighed by its cells' faces, amr/species.wgsl.)
    // (SPECIES_MHD: the species passes follow the MHD faces' guard between two materials, amr/species.wgsl.)
    const ns = { species_n: `const NG: u32 = ${this.speciesGroups}u;\nconst SP_DEPTH: i32 = ${this.speciesDepth};\nconst SPECIES_MHD = ${!!this.cfg.problem.mhd};\n`, comp: hydroSlots(this.cfg).comp, geometry: hydroSlots(this.cfg).geometry, relativity: hydroSlots(this.cfg).relativity, ...this.mfSlots };
    const kout = (this.comp ? { 26: v(this.comp) } : {}) as Record<number, GPUTextureView>;
    const kflag = (this.comp ? { 24: v(this.pred[1]) } : {}) as Record<number, GPUTextureView>;
    this.pSpecies = await Promise.all(
      ['assemble', 'predict', '', 'regrid'].map((k) =>
        computePipeline(d, assemble(k ? `amr/species_${k}.wgsl` : 'amr/species.wgsl', ns), `amr species ${k || 'move'}`),
      ),
    );
    const [pA, pP, pM, pR] = this.pSpecies;
    const sx = v(this.speciesX!);
    const sh = v(this.speciesHalf!);
    const per = (f: (p: number, q: number) => GPUBindGroup) => [0, 1].map((p) => [0, 1].map((q) => f(p, q)));
    this.gSpecies = [
      per((_p, q) => bindGroup(d, pA, { 0: this.params, 3: v(this.species[q]), 4: v(this.speciesX!), 30: this.bt, 31: this.listLeaf })),
      // The velocities with their ghosts: the hydro assembly's, or with a field the MHD
      // assembly's (the same layout; as the species pass runs after the step, the half step's).
      per(() => bindGroup(d, pP, { 0: this.params, 1: this.clock, 2: v(this.mhd?.prim ?? this.prim[0]), 4: sx, 5: v(this.speciesHalf!), 30: this.bt, 31: this.listLeaf })),
      per((p, q) =>
        bindGroup(d, pM, {
          0: this.params, 1: this.clock, 3: v(this.state[p][1]), 4: v(this.state[1 - p][0]), 5: v(this.species[q]), 6: v(this.species[1 - q]),
          7: this.massFluxWindows!.lo, ...((this.massFluxWindows!.hi ? { 32: this.massFluxWindows!.hi } : {}) as Record<number, Bindable>), 8: sx, 9: sh, 30: this.bt, 31: this.listLeaf, ...kout, ...kflag,
        }),
      ),
      // Re-meshing goes from the state of parity p to the other.
      per((p, q) => bindGroup(d, pR, { 0: this.params, 2: v(this.species[q]), 4: v(this.state[1 - p][0]), 6: v(this.species[1 - q]), 7: this.rg, 31: this.listLeaf, ...kout })),
    ];
    // With implicit pressure the density is final only after the correction, back in parity p:
    // the species are moved then, and scaled to that density (as on the uniform grid).
    this.gSpeciesFinal = per((p, q) =>
      bindGroup(d, pM, {
        0: this.params, 1: this.clock, 3: v(this.state[p][1]), 4: v(this.state[p][0]), 5: v(this.species[q]), 6: v(this.species[1 - q]),
        7: this.massFluxWindows!.lo, ...((this.massFluxWindows!.hi ? { 32: this.massFluxWindows!.hi } : {}) as Record<number, Bindable>), 8: sx, 9: sh, 30: this.bt, 31: this.listLeaf, ...kout, ...kflag,
      }),
    );
    this.burn?.destroy();
    this.burn = undefined;
    const burn = burnSpec(this.cfg);
    if (burn) {
      const t = this.state[0][0];
      // Pointwise, copying what it does not burn: the network's pass over the leaves' interior
      // cells (burnDispatch), the one-reaction pass over every texel of the atlas.
      this.burn = await createBurnPass(d, burn, { ...this.cfg.problem, units: problemUnits(this.cfg.problem, this.cfg.params) }, {
        dims: [t.width, t.height, t.depthOrArrayLayers], stride: this.speciesDepth, groups: this.speciesGroups, slots: hydroSlots(this.cfg),
        params: this.params, clock: this.clock, state: this.state, species: this.species, pb: this.pred[1], heat: this.heat, comp: this.comp, blockTable: this.bt,
        leaves: this.listLeaf,
      });
    }
  }

  /** Burn the state as it is now into the other parities (burn/burn.ts), in a pass of its own. */
  private encodeBurn(enc: GPUCommandEncoder) {
    if (!this.burn) return;
    const pass = beginPass(enc);
    this.burn.encode(pass, this.cur, this.speciesCur, (p) => this.burnDispatch(p, this.nLeaf));
    // With a field: the burnt state is in the other parity, and the leaves' faces follow it.
    this.mhd?.encodeCommitFaces(pass, 1 - this.cur);
    pass.end();
    this.cur = 1 - this.cur;
    this.speciesCur = 1 - this.speciesCur;
  }

  /**
   * The interior cells of the first `count` blocks of the leaf list, in workgroups of 8 x 4 x 2
   * (hydro/burn_net.wgsl, burn_watch.wgsl), laid out as interior() lays them out (amr/list.wgsl
   * inv_interior).
   */
  private burnDispatch(pass: GPUComputePassEncoder, count: number) {
    pass.dispatchWorkgroups(...burnInterior(this.cfg.ndim, count));
  }

  /** Move the species through the step just updated from parity p (after the update's dispatch). */
  private encodeSpecies(pass: GPUComputePassEncoder, p: number) {
    if (!this.speciesGroups) return;
    const q = this.speciesCur;
    const [pA, pP, pM] = this.pSpecies;
    pass.setPipeline(pA);
    pass.setBindGroup(0, this.gSpecies[0][p][q]);
    this.flat(pass, this.nLeaf, NG);
    pass.setPipeline(pP);
    pass.setBindGroup(0, this.gSpecies[1][p][q]);
    this.flat(pass, this.nLeaf, 1);
    // (With implicit pressure the move waits for the correction: encodeSpeciesMove.)
    if (this.prs) return;
    pass.setPipeline(pM);
    pass.setBindGroup(0, this.gSpecies[2][p][q]);
    this.interior(pass, this.nLeaf);
    this.speciesCur = 1 - q;
  }

  /** Implicit pressure: the species' move, after the correction has put the final state in parity p. */
  private encodeSpeciesMove(pass: GPUComputePassEncoder, p: number) {
    if (!this.speciesGroups) return;
    const q = this.speciesCur;
    pass.setPipeline(this.pSpecies[2]);
    pass.setBindGroup(0, this.gSpeciesFinal[p][q]);
    this.interior(pass, this.nLeaf);
    this.speciesCur = 1 - q;
  }

  /**
   * The update of every leaf from parity p, in one step for all blocks: the leaves with no refined
   * neighbor through the pipeline without flux matching, where there is one, and the rest through
   * the full one. (Each leaf writes only its own cells.)
   */
  private encodeUpdate(pass: GPUComputePassEncoder, p: number) {
    if (!this.pUpdatePlain) {
      pass.setPipeline(this.pUpdate);
      pass.setBindGroup(0, this.gUpdate[p]);
      this.interior(pass, this.nLeaf);
      return;
    }
    if (this.nPlain > 0) {
      pass.setPipeline(this.pUpdatePlain);
      pass.setBindGroup(0, this.gUpdatePlain[p]);
      this.interior(pass, this.nPlain);
    }
    if (this.nMatch > 0) {
      pass.setPipeline(this.pUpdate);
      pass.setBindGroup(0, this.gUpdateMatch[p]);
      this.interior(pass, this.nMatch);
    }
  }

  private updateGroup(pipe: GPUComputePipeline, p: number, list = this.listLeaf): GPUBindGroup {
    const v = (t: GPUTexture) => t.createView();
    const o = 1 - p;
    const bin: Record<number, Bindable> = this.builtBins > 0 ? { 29: this.bins! } : {};
    return bindGroup(this.device, pipe, {
      0: this.params, 1: this.clock, 2: v(this.state[p][0]), 3: v(this.state[p][1]), 4: v(this.prim[0]), 5: v(this.prim[1]), 6: v(this.gfield),
      7: v(this.state[o][0]), 8: v(this.state[o][1]), 9: v(this.pred[0]), 10: v(this.pred[1]), 11: this.sources, 20: this.bh, 30: this.bt, 31: list,
      ...((this.faceVel && implicitPressure(this.cfg) ? { 45: v(this.faceVel[0]), 46: v(this.faceVel[1]) } : {}) as Record<number, GPUTextureView>),
      ...(this.walls?.updateBindings() ?? {}),
      ...bin,
      ...this.compIn,
      ...((this.massFluxWindows ? { 12: this.massFluxWindows.lo, ...(this.massFluxWindows.hi ? { 32: this.massFluxWindows.hi } : {}) } : {}) as Record<number, Bindable>),
      ...(this.debrisBuf?.bindings(this.bh) ?? {}),
    });
  }

  /** Buffers, pipelines and bind groups of per-block timesteps, for cycles of 2^K substeps. */
  private async buildBins(K: number) {
    const d = this.device;
    const ks = Array.from({ length: K }, (_, i) => i + 1);
    const perK = Promise.all(ks.map((k) => Promise.all([
      computePipeline(d, assemble('amr/bins_tick.wgsl'), 'bins substep', { MODE: 1, CYCLE: 1 << k }),
      computePipeline(d, assemble('hydro/clock.wgsl'), 'bins timestep', { PER_DX: 1, BANK: 0, CYCLE: 1 << k }),
      computePipeline(d, assemble('amr/bins_cap.wgsl'), 'bins cap', { KCYC: k }),
    ])));
    [this.pTick, this.pBinsInit, this.pBinsDilate, this.pBinsRelax, this.pBinsLists, this.pBinsArgs, this.pCommit] = await Promise.all([
      computePipeline(d, assemble('amr/bins_tick.wgsl'), 'bins clock', { MODE: 0 }),
      computePipeline(d, assemble('amr/bins_init.wgsl'), 'bins init', { KMAX: K, ASM_WG: flatGroups(this.cfg.ndim, NG) }),
      // With a magnetic field, blocks sharing only an edge are neighbors too (amr/bins_edges.wgsl).
      computePipeline(d, assemble('amr/bins_relax.wgsl'), 'bins dilate', { KMAX: K, DILATE: 1, EDGES: this.mhd ? 1 : 0 }),
      computePipeline(d, assemble('amr/bins_relax.wgsl'), 'bins relax', { KMAX: K, EDGES: this.mhd ? 1 : 0 }),
      computePipeline(d, assemble('amr/bins_lists.wgsl'), 'bins lists', { EDGES: this.mhd ? 1 : 0 }),
      computePipeline(d, assemble('amr/bins_args.wgsl'), 'bins dispatch sizes'),
      computePipeline(d, assemble('amr/commit.wgsl'), 'amr commit'),
    ]);
    const A = this.bins;
    const B = this.binsB;
    // 0: Kahan summation of the clock reads P (opaque() in hydro/common.wgsl), in both modes.
    this.gTick = bindGroup(d, this.pTick, { 0: this.params, 1: this.clock, 2: A, 3: this.binCnt });
    const byK = await perK;
    this.pAdvance = byK.map((q) => q[0]);
    this.pSetDt = byK.map((q) => q[1]);
    this.pBinsCap = byK.map((q) => q[2]);
    this.gAdvance = this.pAdvance.map((pipe) => bindGroup(d, pipe, { 0: this.params, 1: this.clock, 2: A, 3: this.binCnt }));
    this.gBinsCap = this.pBinsCap.map((pipe) => bindGroup(d, pipe, { 1: A, 2: this.binArgs, 3: this.clock, 30: this.bt, 31: this.listAll }));
    await this.grav?.setBins();
    const v = (t: GPUTexture) => t.createView();
    this.redBhB ??= await MassSums.create(
      d, MAX_MASSES, [this.cap * BS, this.cfg.ndim === 1 ? 1 : BS, this.cfg.ndim < 3 ? 1 : BS], 'amr/bh_moment.wgsl', { bins: 'amr/bins_on.wgsl' },
      [0, 1].map((p) => ({ 0: this.params, 1: v(this.state[p][0]), 2: this.bh, 3: v(this.state[p][1]), 4: this.clock, 29: A, 30: this.bt })), 'amr point masses (bins)',
      { source: 'amr/mass_gas.wgsl', bindings: { 79: v(this.idx) } },
    );
    this.gBhKickB = bindGroup(d, this.pBhKick!, { 0: this.params, 1: this.clock, 2: this.redBhB.result, 3: this.bh, 4: this.redFrame?.result ?? this.frameZeros! });
    if (!this.grav && !this.pMassFieldB) {
      // 2D: no potential (the bindings are declared but never read).
      this.pMassFieldB = await computePipeline(d, assemble('amr/gravity/field.wgsl', FIELD_SLOTS_BINS), 'amr point mass field (bins)');
      this.gMassFieldB = [this.listAct, this.listAll].map((list) =>
        bindGroup(d, this.pMassFieldB!, { 0: this.params, 1: v(this.dummyPhi), 3: v(this.gfield), 5: this.clock, 6: v(this.dummyPhi), 29: A, 30: this.bt, 31: list }),
      );
    }
    this.gSetDt = this.pSetDt.map((pipe) => bindGroup(d, pipe, { 0: this.params, 1: this.redDt.result, 2: this.clock, 3: this.bh }));
    // The rates come one row per block of the assembly's list: with a field, the leaves (parents
    // are set from their children by the sweeps that follow).
    this.gBinsInit = bindGroup(d, this.pBinsInit, { 0: this.params, 1: this.clock, 2: this.redDt.first, 3: A, 30: this.bt, 31: this.mhd ? this.listLeaf : this.listAll });
    const idx = v(this.idx);
    this.gBinsDilate = bindGroup(d, this.pBinsDilate, { 0: this.params, 1: A, 2: B, 28: idx, 30: this.bt, 31: this.listAll });
    this.gBinsRelax = [
      bindGroup(d, this.pBinsRelax, { 0: this.params, 1: B, 2: A, 28: idx, 30: this.bt, 31: this.listAll }),
      bindGroup(d, this.pBinsRelax, { 0: this.params, 1: A, 2: B, 28: idx, 30: this.bt, 31: this.listAll }),
    ];
    this.gBinsLists = bindGroup(d, this.pBinsLists, { 0: this.params, 1: this.listAct, 2: this.listUpd, 3: this.binCnt, 4: this.listEnd, 5: this.listDep, 28: idx, 29: A, 30: this.bt, 31: this.listAll });
    this.gBinsArgs = bindGroup(d, this.pBinsArgs, { 0: this.params, 1: this.listAct, 2: this.listUpd, 3: this.binCnt, 4: this.binArgs, 5: this.listEnd, 6: this.listDep, 7: this.clock });
    this.binsPrimed = null;
    // What was measured with other bins says nothing about these.
    this.binPause = BIN_START_STEPS;
    this.pendingBinPause = null;
    this.binPauseNext = BIN_PAUSE_STEPS;
    this.binShare = null;
    this.forgetAsks();
  }

  /**
   * Whenever the run changes between cycles and single steps (point masses come or go), or
   * starts: clear the bins, which makes every block step every time with the clock's dt until
   * a cycle assigns them, and drop the history of the potential.
   */
  private primeBins(enc: GPUCommandEncoder) {
    if (this.builtBins === 0) return;
    const live = this.binsLive;
    if (this.binsPrimed === live) return;
    this.device.queue.writeBuffer(this.bins, 0, new Uint32Array(this.cap + 1));
    if (this.selfGravity) {
      const pass = beginPass(enc);
      if (live && this.binsPrimed === false) this.grav!.encodeSeed(pass, this.nAll);
      else this.grav!.encodeForget(pass, this.nAll);
      pass.end();
    }
    this.binsPrimed = live;
  }

  /**
   * One cycle of per-block timesteps: 2^K substeps of the smallest step, after which every
   * block is at the same time again. On the first substep every block steps, with the passes
   * and lists of a single timestep; in between come the timestep and the bins, from the rates
   * the assembly has just measured. On the others the blocks that start a step, and those
   * owed the second half of a faster neighbor's fluxes, are gathered into lists on the GPU
   * and the same passes run over those. The state stays in one parity: the update writes the
   * other, and a copy brings the blocks that stepped back.
   */
  private encodeCycle(enc: GPUCommandEncoder, from = 0, to = 1 << this.binK) {
    const p = this.cur;
    const o = 1 - p;
    const K = this.binK;
    const n = 1 << K;
    const blocks = Math.ceil(this.nAll / 64);
    const g = this.selfGravity ? this.grav! : null;
    const field = this.fieldOn;
    const run = (pass: GPUComputePassEncoder, pipe: GPUComputePipeline, group: GPUBindGroup) => {
      pass.setPipeline(pipe);
      pass.setBindGroup(0, group);
    };
    // The field atlas for every block (count >= 0) or for the blocks starting a step (-1).
    const fieldB = (pass: GPUComputePassEncoder, count: number) => {
      if (this.grav) return this.grav.encodeFieldB(pass, count);
      if (this.sphMono) {
        // A spherical run: the monopole of the leaves as they stand, the potential now (the
        // blocks' half steps differ).
        this.encodeMonopole(pass, p);
        run(pass, this.sphMono.fieldNow, this.sphMono.gFieldNow[count < 0 ? 0 : 1]);
        if (count < 0) pass.dispatchWorkgroupsIndirect(this.binArgs, ARG(0));
        else this.padded(pass, count);
        return;
      }
      run(pass, this.pMassFieldB!, this.gMassFieldB[count < 0 ? 0 : 1]);
      if (count < 0) pass.dispatchWorkgroupsIndirect(this.binArgs, ARG(0));
      else this.padded(pass, count);
    };
    // The point masses move with the smallest step, every substep.
    const stepMasses = (pass: GPUComputePassEncoder) => {
      run(pass, this.pBhDrift!, this.gBhDrift!);
      pass.dispatchWorkgroups(1);
      this.redBhB!.encode(pass, p, this.nMasses);
      this.redFrame?.encode(pass, p);
      run(pass, this.pBhKick!, this.gBhKickB!);
      pass.dispatchWorkgroups(1);
    };
    // The timestep from the rates the assembly measured, then the bins.
    const setBins = (pass: GPUComputePassEncoder) => {
      this.redDt.encode(pass);
      run(pass, this.pSetDt[K - 1], this.gSetDt[K - 1]);
      pass.dispatchWorkgroups(1);
      run(pass, this.pBinsInit!, this.gBinsInit!);
      pass.dispatchWorkgroups(blocks);
      run(pass, this.pBinsDilate!, this.gBinsDilate!);
      pass.dispatchWorkgroups(blocks);
      // An odd number of sweeps, so the result lands back in the buffer the passes read.
      // Each rule moves a bin one block per sweep, and no chain is longer than the number
      // of bins plus the depth of the tree.
      const sweeps = (this.builtBins + this.levels + 2) | 1;
      for (let i = 0; i < sweeps; i++) {
        run(pass, this.pBinsRelax!, this.gBinsRelax[i % 2]);
        pass.dispatchWorkgroups(blocks);
      }
      // The slowest bin the leaves asked for, for the poll, and the bins cut to this cycle's length.
      run(pass, this.pBinsCap[K - 1], this.gBinsCap[K - 1]);
      pass.dispatchWorkgroups(blocks);
    };
    const mhd = this.mhd;
    for (let s = from; s < to; s++) {
      const pass = beginPass(enc);
      run(pass, this.pTick!, this.gTick!);
      pass.dispatchWorkgroups(1);
      if (mhd) {
        // A magnetic field (mhd/amr_mhd.ts): every leaf steps on the first substep, the leaves
        // starting a step and those owed a deposit on the others; then cells and faces back.
        // Gravity as for the gas alone: each block's own field once the bins are known, the
        // source of the potential from the cells just committed, and the closing kick below
        // (which reads the faces in this parity, where the commit has left them, for the
        // field's energy, and changes none of them).
        if (s === 0) {
          mhd.encodeFull(pass, p, () => this.flat(pass, this.nLeaf, NG), () => {
            setBins(pass);
            if (field) fieldB(pass, this.nAll);
          });
          run(pass, this.pCommit!, this.gCommit[p]);
          this.interior(pass, this.nLeaf);
          g?.encodeSource(pass, p, this.nLevel, this.nLeaf);
        } else {
          mhd.encodeSubstep(pass, p);
          run(pass, this.pCommit!, this.gCommitB[p]);
          pass.dispatchWorkgroupsIndirect(this.binArgs, ARG(1));
          g?.encodeSourceB(pass, p);
        }
      } else if (s === 0) {
        run(pass, this.pAssemble, this.assembleGroup(p));
        this.flat(pass, this.nAll, NG);
        setBins(pass);
        // The half-step potential is each block's own: again, now that the bins are known.
        if (field) fieldB(pass, this.nAll);
        run(pass, this.pPredict, this.gPredict);
        this.flat(pass, this.nLeaf, 1);
        run(pass, this.pUpdate, this.gUpdate[p]);
        this.interior(pass, this.nLeaf);
        run(pass, this.pCommit!, this.gCommit[p]);
        this.interior(pass, this.nLeaf);
        g?.encodeSource(pass, p, this.nLevel, this.nLeaf);
      } else {
        run(pass, this.pAssemble, this.gAssembleB[p]);
        pass.dispatchWorkgroupsIndirect(this.binArgs, ARG(14));
        run(pass, this.pPredict, this.gPredictB!);
        pass.dispatchWorkgroupsIndirect(this.binArgs, ARG(13));
        run(pass, this.pUpdate, this.gUpdateB[p]);
        pass.dispatchWorkgroupsIndirect(this.binArgs, ARG(1));
        run(pass, this.pCommit!, this.gCommitB[p]);
        pass.dispatchWorkgroupsIndirect(this.binArgs, ARG(1));
        g?.encodeSourceB(pass, p);
      }
      // On to the next substep: the blocks that start a step then are the ones that have
      // just finished one. At the end of the cycle that is every block.
      run(pass, this.pAdvance[K - 1], this.gAdvance[K - 1]);
      pass.dispatchWorkgroups(1);
      const last = s === n - 1;
      if (!last) {
        run(pass, this.pBinsLists!, this.gBinsLists!);
        pass.dispatchWorkgroups(blocks);
        run(pass, this.pBinsArgs!, this.gBinsArgs!);
        pass.dispatchWorkgroups(1);
      }
      if (field) {
        // The field for the time now reached, where it is needed: the blocks finishing a step
        // get its closing kick from it, and start their next step in it.
        if (g && last) {
          // Isolated boundaries: the multipole moments of the gas, once per cycle. They set
          // the potential at the edge of the box, which changes slowly. (Every substep was
          // tried: it costs a pass over every cell and changes the energy error by nothing.)
          if (this.cfg.gravity === 'isolated') this.redMp!.encode(pass, p);
          g.encodeSolve(pass, this.nLevel, this.nAll, this.cfg.vcycles, false, !this.cfg.levelsInOrder);
          g.encodeSync(pass, this.nAll);
        } else if (g) {
          g.encodeExtrap(pass, this.nAll);
          g.encodeSolveB(pass, this.cfg.vcycles);
          g.encodeSync(pass, -1);
        }
        if (this.massPasses) stepMasses(pass);
        fieldB(pass, last ? this.nAll : -1);
        // Self-gravity's net force on the gas, from the field just written, for the next field.
        if (last && g) this.encodeSelfForce(pass, p);
        // The kick goes through the other state texture and back.
        run(pass, this.pCorrect, last ? this.gCorrect[o] : this.gCorrectB[o]);
        if (last) this.interior(pass, this.nLeaf);
        else pass.dispatchWorkgroupsIndirect(this.binArgs, ARG(2));
        run(pass, this.pCommit!, last ? this.gCommit[p] : this.gCommitL[p]);
        if (last) this.interior(pass, this.nLeaf);
        else pass.dispatchWorkgroupsIndirect(this.binArgs, ARG(2));
      }
      pass.end();
    }
    if (to < n) return;
    this.binCycles++;
    this.binFirstWork += this.nLeaf;
    this.binFullWork += this.nLeaf << K;
  }

  /**
   * Forget a cycle encoded in part (the state is about to be replaced), and answer a diagnostics
   * read waiting on it from the state as it stands.
   */
  private dropCycle() {
    // The substep counter went on through the substeps taken, held or not (amr/bins_tick.wgsl):
    // back to a cycle's start, where a cycle run to its end would have left it.
    if (this.openCycle) {
      this.device.queue.writeBuffer(this.bins, 0, new Uint32Array([0]));
      this.cyclesDropped++;
    }
    this.openCycle = null;
    // (A frame waiting for the cycle: packed from the state as it stands, as the diagnostics.)
    if (this.packWant) {
      const enc = this.device.createCommandEncoder();
      this.encodePack(enc);
      this.device.queue.submit([enc.finish()]);
      this.packs.submitted();
    }
    const go = this.diagAtClose;
    this.diagAtClose = null;
    this.diagEncoded = false;
    if (go) {
      const enc = this.device.createCommandEncoder();
      this.encodeDiagRead(enc);
      this.device.queue.submit([enc.finish()]);
      go();
    }
  }

  /** Between substeps of a cycle encoded in part (see openCycle). */
  get midCycle(): boolean {
    return this.openCycle !== null;
  }

  /**
   * End a cycle encoded in part: its remaining substeps, in a submission of their own, for work
   * that needs every block at the same time. The page's own loop ends one by encodeSteps()
   * instead, which counts the substeps.
   */
  closeCycle() {
    if (!this.openCycle) return;
    const enc = this.device.createCommandEncoder();
    this.encodeSteps(enc, 1);
    this.device.queue.submit([enc.finish()]);
    this.submitted();
  }

  /**
   * After the last substep of a cycle: its bookkeeping, a diagnostics read waiting on it, and a
   * refinement check if one is due. Returns whether that ends the batch (as flagAfterStep).
   */
  private cycleDone(enc: GPUCommandEncoder, behind: boolean, mayHold: boolean): boolean {
    if (this.diagAtClose && !this.diagEncoded) {
      this.encodeDiagRead(enc);
      this.diagEncoded = true;
    }
    // A live stream's frame waiting for the cycle's end: every block in step here.
    if (this.packWant) this.encodePack(enc);
    const cycle = 1 << this.binK;
    // A frame tapped from the steps, if one is due: not from steps that may be taken back.
    this.packs.stepped(enc, cycle, !behind && !mayHold);
    // What the cycle asked for (amr/bins_cap.wgsl), for the cycle BIN_ASK_LAG after it.
    const ask = { value: null, buf: this.device.createBuffer({ size: 4, usage: GPUBufferUsage.COPY_DST | GPUBufferUsage.MAP_READ }), wait: null };
    enc.copyBufferToBuffer(this.binArgs, 4 * BIN_WANT, ask.buf, 0, 4);
    enc.clearBuffer(this.binArgs, 4 * BIN_WANT, 4);
    this.binAsk.set(this.binCycles, ask);
    this.binAskCopied.push(ask);
    this.cyclesSincePoll++;
    this.stepsSinceFlag += cycle;
    const rec = { units: cycle, paused: false, first: this.nLeaf, full: this.nLeaf << this.binK };
    this.lastPasses.push(rec);
    if (behind) this.specPasses.push(rec);
    // Without checks of the mesh's own, polls go by the count of cycles alone.
    const polled = !(this.levels > 0 && this.autoRegrid) && this.cyclesSincePoll >= BIN_POLL_CYCLES;
    if (polled) this.binPollDue = true;
    return this.flagAfterStep(enc, mayHold) || polled;
  }

  /**
   * Work done with per-block timesteps since the last reset: block updates made (deposits of
   * a neighbor's fluxes included), and what a single timestep would have made.
   */
  async binWork(): Promise<{ cycles: number; updates: number; single: number }> {
    this.closeCycle();
    const buf = this.device.createBuffer({ size: BIN_ARGS_BYTES, usage: GPUBufferUsage.COPY_DST | GPUBufferUsage.MAP_READ });
    const enc = this.device.createCommandEncoder();
    enc.copyBufferToBuffer(this.binArgs, 0, buf, 0, BIN_ARGS_BYTES);
    this.device.queue.submit([enc.finish()]);
    await buf.mapAsync(GPUMapMode.READ);
    const later = new Uint32Array(buf.getMappedRange().slice(0))[BIN_TOTALS];
    buf.destroy();
    return { cycles: this.binCycles, updates: this.binFirstWork + later, single: this.binFullWork };
  }

  /** Comoving coordinates: the scale factor the diagnostics last read from the clock. */
  private lastScale: number | undefined;

  writeParams() {
    const c = orbitConfig(this.cfg, this.orbitOmega);
    const buf = packParams(c, {
      // (A 1D run's y has one cell, as a 2D run's z: hydro/common.wgsl grid_n, amr/grid.wgsl is1d.)
      dims: [this.n0, c.ndim === 1 ? 1 : this.n0, c.ndim < 3 ? 1 : this.n0],
      dx: this.dx0,
      rhoMean: this.rhoMean,
      // Comoving coordinates: the state's scale factor as last read (syncScale keeps it current).
      scale: this.lastScale,
      // (A spherical run's monopole is the potential the diagnostics read.)
      selfGravity: this.selfGravity || !!this.sphMono,
      masses: this.hasMasses ? this.nMasses : 0,
      amr: [this.slotsPerSide, this.n0 / BS, this.levels, this.layers],
      refine: [c.refineHi, c.jeansRefine],
      solids: this.solids,
      vref: this.vRef,
      // A gas's reference pressure for the implicit solve: its mean at the start, where the
      // pressure does not span decades (Sim.setState has the uniform grid's).
      pref: implicitPressure(this.cfg) && this.cfg.eos !== 'liquid' && this.pStat[1] > 0 && this.pStat[3] < 4 * this.pStat[2] ? this.pStat[0] / this.pStat[1] : 0,
      sources: this.nSources > 0,
    });
    this.device.queue.writeBuffer(this.params, 0, buf);
    this.onParams?.();
    // The block table records what lies beyond each face of the domain: follow a change of
    // boundary. (A face may not become periodic this way: the blocks on either side of it
    // would have to be balanced first. The front end restarts the run for that.)
    const tree = this.tree;
    if (tree && (tree.bcLo.some((b, a) => b !== c.bcLo[a]) || tree.bcHi.some((b, a) => b !== c.bcHi[a]))) {
      this.flush();
      tree.bcLo = c.bcLo;
      tree.bcHi = c.bcHi;
      this.device.queue.writeBuffer(this.bt, 0, tree.table() as Int32Array<ArrayBuffer>);
    }
  }

  /** Self-gravity is on and needs the solver (3D, or axisymmetric 2D), not viewOnly. */
  private get wantsSolver(): boolean {
    const c = this.cfg;
    return isSelfGravity(c.gravity) && !c.viewOnly && (c.ndim === 3 || (cylindrical(c) && c.ndim === 2));
  }

  /** Self-gravity switched on in a run built without its solver: buildHydro() builds it. */
  get solverMissing(): boolean {
    return this.wantsSolver && !this.grav;
  }

  /** Build the self-gravity solver: the multipoles, AmrGravity, and (3D) the net force's passes. */
  private async buildSolver() {
    const sim = this;
    const cfg = this.cfg;
    const d = this.device;
    const v = (t: GPUTexture) => t.createView();
    const depth = cfg.ndim < 3 ? 1 : BS;
    const flatGravity = cylindrical(cfg) && cfg.ndim === 2;
    const u1 = [0, 1].map((p) => v(sim.state[p][0]));
    // (With light particles of mass, their deposit is in the source and the moments too.)
    const extra = sim.particles?.densitySource();
    sim.redMp = await Multipoles.create(d, [sim.cap * BS, BS, depth], flatGravity ? 'amr/multipole_cyl.wgsl' : 'amr/multipole.wgsl', u1.map((t) => ({ 0: sim.params, 1: t, 30: sim.bt, ...(extra?.bindings ?? {}) })), 'amr multipole', cfg.symmetry, extra?.slots);
    sim.grav = await AmrGravity.create({
      device: d, slotsPerSide: sim.slotsPerSide, flat: cfg.ndim < 3, layers: sim.layers, levels: sim.levels, params: sim.params, bt: sim.bt,
      listAll: sim.listAll, listLeaf: sim.listLeaf, listLevel: sim.listLevel, rg: sim.rg, clock: sim.clock, bh: sim.bh,
      multipole: sim.redMp.result, stateU1: [sim.state[0][0], sim.state[1][0]], gfield: sim.gfield,
      bins: sim.bins, listAct: sim.listAct, listUpd: sim.listUpd, binArgs: sim.binArgs, extra,
    });
    if (cfg.ndim === 3 && !flatGravity) {
      // Self-gravity's net force on the gas (encodeSelfForce), free along every axis but a
      // plane of mirror symmetry's, and its net torque, free about an axis every mirror is normal to.
      const mirrored = (cfg.symmetry ?? []).reduce((m, s, a) => m | (s ? 1 << a : 0), 0);
      [sim.redSelf, sim.pSelfFix] = await Promise.all([
        Reducer.create(d, [sim.cap * BS, BS, depth], new Array<number>(16).fill(SUM), 'amr/self_force.wgsl', {}, u1.map((t) => ({ 0: sim.params, 1: t, 4: v(sim.gfield), 30: sim.bt })), 'amr self-gravity net force'),
        computePipeline(d, assemble('amr/gravity/self_force.wgsl', sim.particles ? { pself: 'particles/self_force_on.wgsl' } : {}), 'amr self-gravity net force off the field', { MASK: 7 & ~mirrored, TMASK: [0, 1, 2].reduce((t, a) => t | (mirrored & ~(1 << a) ? 0 : 1 << a), 0) }),
      ]);
      sim.gSelfFix = bindGroup(d, sim.pSelfFix, { 0: sim.redSelf.result, 1: sim.grav.fix, ...((sim.particles ? { 2: sim.particles.sums } : {}) as Record<number, GPUBuffer>) });
    }
  }

  private get selfGravity(): boolean {
    return isSelfGravity(this.cfg.gravity) && !!this.grav;
  }

  /** A spherical run's monopole gravity (amr/sph_monopole.wgsl): its passes and buffers. */
  private async buildMonopole() {
    const d = this.device;
    const code = assemble('amr/sph_monopole.wgsl');
    // (A 1D run's gravity too, by its geometry: sim.ts lineGravity.)
    const LINE = this.cfg.ndim === 1 ? lineGravity(this.cfg) : 0;
    const [rows, shells, enclose, field, fieldNow] = await Promise.all([
      computePipeline(d, code, 'spherical monopole rows', { LINE }, 'rows'),
      computePipeline(d, code, 'spherical monopole shells', { LINE }, 'shells'),
      computePipeline(d, code, 'spherical monopole enclose', { LINE }, 'enclose'),
      computePipeline(d, code, 'spherical monopole field', { LINE }, 'field'),
      computePipeline(d, code, 'spherical monopole field (now)', { HALF: 0, LINE }, 'field'),
    ]);
    const n = this.n;
    const buf = d.createBuffer({ label: 'spherical monopole', size: 4 * (4 + 9 * n + 4 + this.cap * BS), usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST });
    const phi = tex3d(d, this.slotsPerSide * PAD, 'r32float', 'spherical potential', this.layers);
    const v = (t: GPUTexture) => t.createView();
    this.sphMono = {
      rows, shells, enclose, field, fieldNow, buf, phi,
      gRows: [0, 1].map((p) => bindGroup(d, rows, { 0: this.params, 1: v(this.state[p][0]), 2: buf, 30: this.bt, 31: this.listLeaf })),
      gShells: bindGroup(d, shells, { 0: this.params, 2: buf, 30: this.bt, 31: this.listLeaf }),
      gEnclose: bindGroup(d, enclose, { 0: this.params, 2: buf, 5: this.clock }),
      gField: bindGroup(d, field, { 0: this.params, 2: buf, 3: v(phi), 4: v(this.gfield), 5: this.clock, 30: this.bt, 31: this.listAll }),
      gFieldNow: [this.listAct, this.listAll].map((list) => bindGroup(d, fieldNow, { 0: this.params, 2: buf, 3: v(phi), 4: v(this.gfield), 5: this.clock, 30: this.bt, 31: list })),
    };
  }

  /**
   * A spherical run's shells from the state at `parity`: the leaves' rows, the finest shells'
   * masses and the sums inside and outside each (the last ones kept: encoding it twice leaves
   * no history).
   */
  private encodeMonopole(pass: GPUComputePassEncoder, parity: number) {
    const m = this.sphMono!;
    pass.setPipeline(m.rows);
    pass.setBindGroup(0, m.gRows[parity]);
    pass.dispatchWorkgroups(Math.ceil((this.nLeaf * BS) / 64));
    pass.setPipeline(m.shells);
    pass.setBindGroup(0, m.gShells);
    pass.dispatchWorkgroups(Math.ceil(this.n / 64));
    pass.setPipeline(m.enclose);
    pass.setBindGroup(0, m.gEnclose);
    pass.dispatchWorkgroups(1);
  }
  private get hasMasses(): boolean {
    return this.nMasses > 0;
  }

  /** The masses' passes run: for point masses, or for a frame that follows a binary (which the kick turns). */
  private get massPasses(): boolean {
    return this.hasMasses || !!this.redFrame;
  }

  /** What the light particles need of this mesh: they read the field atlas and the potential through the leaf index. */
  private particleHost(): ParticleHost {
    const c = this.cfg;
    const lo = domainLo(c);
    const box = c.problem.box;
    const hi = lo.map((l, a) => (a === 2 && c.ndim === 2 ? 0 : l + box));
    const v = (t: GPUTexture) => t.createView();
    return {
      device: this.device, params: this.params, clock: this.clock, bh: this.bh, ndim: c.ndim as 2 | 3, lo, hi, dxFinest: this.dx0 / (1 << this.levels),
      // (Whether self-gravity's field is read is set again once the solver exists: build below.)
      selfGravity: isSelfGravity(c.gravity) && (c.ndim === 3 || cylindrical(c)),
      slots: { pgather: 'particles/gather_blocks.wgsl', ppotential: 'particles/potential_blocks.wgsl' },
      fieldBindings: () => ({ 30: this.bt, 75: v(this.gfield), 78: v(this.grav?.phi ?? this.dummyPhi), 79: v(this.idx) }),
      gasBindings: (p) => ({ 89: v(this.state[p][0]) }),
      // With self-gravity in 3D their mass is deposited into a sum per leaf cell for the source.
      depositSlots: particlesOn(c) && isSelfGravity(c.gravity) && c.ndim === 3 ? this.cap : undefined,
      sinks: sinkHost(c, this.dx0 / (1 << this.levels), this.cap * BS * BS * BS, true),
      G: c.problem.G,
    };
  }

  /** The run's particles have mass (set at reset): they pull on the gas and on one another through the solve. */
  private massiveParticles = false;

  /**
   * Whether the warm-started solve relaxes every level together (amr/gravity.ts encodeSolve). It
   * does unless particles have mass: each level then relaxes against the boundary values its
   * coarser level had at the start of the cycle, and a body feels its own pull from where it was.
   * The net force of that drag is taken off the field (encodeSelfForce), which is enough for a
   * star; but two particles 16 cells apart on a circular orbit each felt their own, and spiralled
   * in from 0.5 to 0.42 within a period, whatever the number of V-cycles. Level by level, each
   * against its coarser level's finished solution, they keep the orbit (validation particles-blocks).
   * The setting physics.levelsInOrder asks for the same: on a deep mesh the lag shows as jumps of
   * the potential energy in the steps after the mesh changes.
   */
  private get solveTogether(): boolean {
    return !this.massiveParticles && !this.cfg.levelsInOrder;
  }

  /** Light particles: their accelerations from the field just written, and the closing half kick (`live`), in a pass of their own. */
  private encodeParticleKick(enc: GPUCommandEncoder, live: boolean) {
    if (!this.particles) return;
    const pass = beginPass(enc);
    this.particles.encodeKick(pass, live, this.cur);
    pass.end();
  }

  /** Acceleration and half-step potential for every block, into the field atlas. */
  private encodeField(pass: GPUComputePassEncoder) {
    if (this.sphMono) {
      pass.setPipeline(this.sphMono.field);
      pass.setBindGroup(0, this.sphMono.gField);
      this.padded(pass, this.nAll);
    } else if (this.grav) {
      this.grav.encodeField(pass, this.nAll);
    } else {
      pass.setPipeline(this.pMassField!);
      pass.setBindGroup(0, this.gMassField!);
      this.padded(pass, this.nAll);
    }
  }
  /** The gravity field atlas is in use: by self-gravity, point masses or both. */
  private get fieldOn(): boolean {
    return this.selfGravity || this.hasMasses || !!this.sphMono;
  }

  /**
   * Encode a full gravity solve for the state of the given parity into an open pass: source,
   * multipoles, every level's solve (with self-gravity), and optionally the point masses:
   * 'kick' evaluates their accelerations, 'step' moves them through a step. The field pass
   * is separate because the "previous potential" copy may have to happen in between.
   */
  private encodeSolve(pass: GPUComputePassEncoder, parity: number, cycles: number, perturber: 'none' | 'kick' | 'step', cold = false, together = false) {
    if (this.selfGravity) {
      const g = this.grav!;
      // Light particles: their mass where they now are, for the source.
      this.particles?.encodeDeposit(pass);
      g.encodeSource(pass, parity, this.nLevel, this.nLeaf);
      if (this.cfg.gravity === 'isolated') this.redMp!.encode(pass, parity);
      g.encodeSolve(pass, this.nLevel, this.nAll, cycles, cold, together);
    }
    if (this.sphMono) this.encodeMonopole(pass, parity);
    if (this.massPasses && perturber !== 'none') {
      const live = perturber === 'step';
      if (live) {
        pass.setPipeline(this.pBhDrift!);
        pass.setBindGroup(0, this.gBhDrift!);
        pass.dispatchWorkgroups(1);
      }
      // The light particles' pull on the masses, where both are now.
      if (this.hasMasses) this.particles?.encodeHeavy(pass);
      this.redBh!.encode(pass, parity, this.nMasses);
      this.redFrame?.encode(pass, parity);
      pass.setPipeline(live ? this.pBhKick! : this.pBhEval!);
      pass.setBindGroup(0, live ? this.gBhKick! : this.gBhEval!);
      pass.dispatchWorkgroups(1);
    }
  }

  /** Solve for the potential of the current state from scratch-ish, and rebuild the field. */
  private encodeFreshPotential(enc: GPUCommandEncoder, cycles: number, perturber: 'none' | 'kick', newBlocks: boolean) {
    let pass = beginPass(enc);
    if (newBlocks && this.selfGravity) this.grav!.encodeNewBlocks(pass, this.nLeaf);
    // Without new blocks to seed this is a cold start: each level begins from the coarser one.
    this.encodeSolve(pass, this.cur, cycles, perturber, !newBlocks);
    // (A spherical run's monopole twice: no history either.)
    if (this.sphMono) this.encodeMonopole(pass, this.cur);
    pass.end();
    // No history on this mesh: the half-step extrapolation starts from the potential itself.
    if (this.selfGravity) this.grav!.copyPhiToOld(enc, this.tree.highSlot);
    pass = beginPass(enc);
    if (this.selfGravity) this.grav!.encodeForget(pass, this.nAll);
    this.encodeField(pass);
    // (The clock's dt is zero or the step's: the particles' accelerations are only evaluated.)
    this.particles?.encodeKick(pass, false, this.cur);
    pass.end();
  }

  /**
   * Self-gravity's net force and torque on the gas, kept off its field (isolated boundaries, 3D Cartesian).
   * An isolated body's gravity exerts no net force on it, but the adaptive mesh's does: the
   * levels of a warm-started solve each relax against the boundary values their coarser level
   * had a step before, so a body moving across the mesh feels its own pull from where it was,
   * a drag; and a converged potential differenced across refinement boundaries pulls a body
   * toward or away from them. A white dwarf moving through the box lost a part in 500 of its
   * momentum per unit time; in a frame turning with a binary, drag toward the frame's rest sent
   * the binary's center of mass off the axis on an outward spiral, e-folding every two orbits.
   * The sums of m g over the leaves of the field each step has just written give what is left
   * of the net force, and the next step's field takes the whole of it off: a step behind, as
   * the net force changes little from one step to the next. (What is taken off lags what there
   * is by a step, so over many steps the two sums differ by one step's at most.)
   *
   * The net torque about the center of mass goes the same way, as the acceleration of a rigid turn
   * (amr/gravity/self_force.wgsl), so that every part of a binary keeps its share. Left in, it
   * changed the orbit of a double white dwarf held for 90 orbits: 1e-4 of the stars' pull times
   * their separation, two thirds of it from the refinement boundaries, it put in three times the
   * angular momentum the gas leaving the box took away, and the orbit widened.
   */
  private encodeSelfForce(pass: GPUComputePassEncoder, parity: number) {
    if (!this.redSelf || !this.selfGravity || this.cfg.gravity !== 'isolated') return;
    this.redSelf.encode(pass, parity);
    // (The particles' share of the same field's net force: their sums, taken now.)
    this.particles?.encodeReduce(pass);
    pass.setPipeline(this.pSelfFix!);
    pass.setBindGroup(0, this.gSelfFix!);
    pass.dispatchWorkgroups(1);
  }

  /** Call after changing the gravity mode or G at run time. */
  refreshPotential() {
    // Only isolated boundaries keep self-gravity's net force and torque off the field.
    if (this.grav && this.cfg.gravity !== 'isolated') this.device.queue.writeBuffer(this.grav.fix, 0, new Float32Array(FIX_BYTES / 4));
    if (!this.fieldOn) {
      if (this.particles) {
        const enc = this.device.createCommandEncoder();
        this.encodeParticleKick(enc, false);
        this.device.queue.submit([enc.finish()]);
      }
      return;
    }
    const enc = this.device.createCommandEncoder();
    this.encodeFreshPotential(enc, 12, 'kick', false);
    this.device.queue.submit([enc.finish()]);
  }

  // ---------------------------------------------------------------- initial conditions

  private finerInSnapshot(b: Block, levelAt: (x: number, y: number, z: number) => number): boolean {
    const three = this.cfg.ndim === 3;
    const size = (BS * this.dx0) / (1 << b.level);
    const lo = domainLo(this.cfg);
    for (let o = 0; o < (three ? 8 : 4); o++) {
      const at = (a: number) => (b.c[a] + (((o >> a) & 1) + 0.5) / 2) * size + lo[a];
      if (levelAt(at(0), at(1), three ? at(2) : 0) > b.level) return true;
    }
    return false;
  }

  /** Time, step count and point masses, for a snapshot (see io/snapshot.ts). */
  async readRestart(): Promise<RestartState> {
    this.closeCycle();
    // (A run from a snapshot keeps the snapshot's.)
    const orbitOmega = this.orbitOmega ?? this.cfg.restart?.orbitOmega;
    return { ...(await readRestart(this.device, this.clock, this.bh, this.hasMasses ? this.nMasses : 0)), ...(orbitOmega !== undefined ? { orbitOmega } : {}) };
  }

  async debrisLedger(): Promise<DebrisLedger | null> {
    this.closeCycle();
    return this.debrisBuf ? this.debrisBuf.readLedger() : null;
  }

  async debris(): Promise<DebrisReport | null> {
    this.closeCycle();
    const b = this.debrisBuf;
    if (!b) return null;
    const d = await this.diagnostics();
    const v0 = d.momentum.map((p) => p / d.mass);
    const v = (t: GPUTexture) => t.createView();
    const group = bindGroup(this.device, this.pCensus!, {
      0: this.params, 1: v(this.state[this.cur][0]), 2: v(this.state[this.cur][1]), 3: v(this.grav?.phi ?? this.dummyPhi), 20: this.bh, 21: b.census, 30: this.bt, 31: this.listLeaf,
    });
    const census = await b.takeCensus((enc) => {
      const pass = beginPass(enc);
      pass.setPipeline(this.pCensus!);
      pass.setBindGroup(0, group);
      this.interior(pass, this.nLeaf);
      pass.end();
    }, this.selfGravity, v0, d.ranges[0][1]);
    const r = await this.readRestart();
    return b.report(r.time, r.masses?.[b.spec.mass]?.gm ?? 0, await b.readLedger(), census);
  }

  /**
   * Load the problem's initial conditions on a mesh refined to fit them. The CPU work (sampling
   * the setup for the mesh, and each leaf's state) is spread over workers where it can be
   * (amr/init_pool.ts), and done on the page otherwise, with the same result.
   */
  async reset() {
    this.dropCycle();
    this.lagFresh = true;
    this.resetting = true;
    try {
      await this.resetState();
      if (this.together) {
        if (this.cfg.restart) {
          // (From a saved state: back to it, the metric too.)
          const saved = this.savedTogether();
          this.flush();
          this.together.metric.remesh(saved.mesh);
          this.loadTogether(this.together.metric, saved);
          this.together.resume(saved.steps, saved.t);
        } else this.together.restart(this.cfg.metric!.together!.data);
        this.togetherTallies = { ham: NaN, mom: NaN, lapseMin: NaN, finite: true, ham0: NaN, horizon: null, horizonAt: -Infinity, guess: null };
        this.holeAt = null;
      }
    } finally {
      this.resetting = false;
    }
  }

  private async resetState() {
    const c = this.cfg;
    // The zones of this configuration, worked out afresh (amr/zones.ts).
    this.zones = null;
    this.tierOf = new WeakMap();
    const d = this.device;
    const eos = makeEos(c.eos, c.eosParams);
    // (A spherical run's setup takes (r, theta): src/spherical.ts sphSetup.)
    const fn = sphSetup(c, c.problem.init(this.n, eos, c.ndim, c.params, c.amrLevels));
    const surface = surfaceOf(fn, eos);
    let run = await InitRun.start(c, this.n, this.dx0, this.levels);
    // Obstacles ask for their surfaces' bands from their shapes (amr/bodies.ts).
    const lo = domainLo(c);
    this.bands = this.levels > 0 && c.problem.surfaces && !spherical(c) ? new BodyBands(c.problem.surfaces(this.n, c.ndim, lo, c.params), c.ndim, lo, this.dx0, this.levels) : null;
    if (this.bands && !this.bands.surfaces.length) this.bands = null;
    // With self-gravity a level that only partly fits the block budget is left out altogether:
    // a refinement boundary that cuts a steep hydrostatic gradient at an arbitrary place
    // disturbs the balance far more than resolving all of it one level coarser.
    const strict = this.selfGravity;
    const levelAt = c.restart?.levelAt;
    const sampled = new Map<Block, { sub: number; ind: number }>();
    // Refinement zones (amr/zones.ts) that do not all fit give way by tier before a level does:
    // the lowest tier's zones are left out first, then the next, and a level only once none is
    // left. (The run itself keeps them all: there the tiers decide who gives up blocks.)
    const zoneTiers = [...new Set(this.zoneList().map((z) => z.tier))].sort((a, b) => a - b);
    this.startTiers = zoneTiers.length;
    build: for (let limit = this.levels; ; limit--)
    for (let keep = zoneTiers.length; keep >= 0; keep--) {
      const cutoff = keep > 0 ? zoneTiers[keep - 1] : -Infinity;
      const tier = (b: Block) => {
        const t = this.tier(b);
        return t <= cutoff ? t : Infinity;
      };
      // A rectangular grid (src/domain.ts gridDims): half the root blocks along a halved axis.
      const gd = gridDims(c);
      // (A 1D run's tree has one root along y and z: a row of blocks, each split in two.)
      const lim = [0, 1, 2].map((a) => (a >= c.ndim ? 1 : gd[a] * 2 === c.n ? this.n0 / BS / 2 : this.n0 / BS));
      this.tree = new BlockTree(c.ndim, this.n0 / BS, this.levels, this.cap, c.bcLo, c.bcHi, c.problem.mhd !== undefined, lim);
      this.tree.levelLimit = limit;
      this.startTiers = keep;
      for (let pass = 0; pass < limit; pass++) {
        // From a snapshot: the mesh it was saved on. A block is refined wherever the snapshot
        // is finer than it at the center of one of its children.
        if (levelAt) {
          // In tier order (amr/zones.ts), so that if the file's mesh does not fit this run's
          // budget (a restart with more species, whose blocks are larger) the zones keep theirs.
          if (!this.tree.adapt((b) => (this.finerInSnapshot(b, levelAt) ? 1 : 0), 0.5, -1, tier)) break;
          continue;
        }
        // A block kept from the last pass was sampled at least as finely then (the budget is
        // shared by more leaves now): only new blocks are sampled. The indicators of all the
        // leaves are found first (adapt asks for exactly these), on the workers if there are any.
        const leaves = this.tree.leaves();
        const todo: { b: Block; sub: number }[] = [];
        for (const b of leaves) {
          const sub = samplesPerCell(c, this.levels, b.level, leaves.length);
          const seen = sampled.get(b);
          if (!seen || seen.sub < sub) todo.push({ b, sub });
        }
        let values: Float64Array | null = null;
        if (run && todo.length > 1) values = await run.indicators(todo.map(({ b, sub }) => ({ level: b.level, c: b.c, sub }))).catch(() => ((run = null), null));
        todo.forEach(({ b, sub }, i) => sampled.set(b, { sub, ind: values ? values[i] : indicator(c, this.dx0, b, surface, sub) }));
        if (!this.tree.adapt((b) => this.withBodies(b, sampled.get(b)!.ind), c.refineHi, c.refineLo, tier)) break;
      }
      if (levelAt || !strict || limit === 0 || this.tree.freeSlots >= this.tree.nchild) break build;
      // Too many blocks: without the lowest tier's zones next, and a level fewer once none is left.
      if (keep === 0) continue build;
    }
    if (this.startTiers < zoneTiers.length) console.warn(`refinement zones: the starting mesh holds only tiers ${zoneTiers.slice(0, this.startTiers).join(', ') || 'none'} of ${zoneTiers.join(', ')} (the block budget)`);

    const three = c.ndim === 3;
    const depth = three ? BS : 1;
    const G = this.speciesGroups;
    const blockCells = BS * this.blockRows * depth;
    const layout = { bytesPerRow: BS * 16, rowsPerImage: BS };
    const leaves = this.tree.leaves();
    // Each leaf's mass, summed in leaf order at the end, so the total is the same whoever made them.
    const leafMass = new Float64Array(leaves.length);
    this.solids = false;
    this.vRef = 0;
    this.pStat = [0, 0, Infinity, 0];
    this.nSources = 0;
    d.queue.writeBuffer(this.sources, 0, packSources([], this.cfg.ndim));
    const write = (i: number, s: LeafState) => {
      const origin = this.origin(leaves[i].slot);
      if (s.faces) this.mhd!.writeFaces(origin, s.faces);
      d.queue.writeTexture({ texture: this.state[0][0], origin }, s.u1, layout, [BS, this.blockRows, depth]);
      d.queue.writeTexture({ texture: this.state[0][1], origin }, s.u2, layout, [BS, this.blockRows, depth]);
      if (s.km) d.queue.writeTexture({ texture: this.comp!, origin }, s.km, layout, [BS, this.blockRows, depth]);
      if (s.rad && this.rad) d.queue.writeTexture({ texture: this.rad.R[0], origin }, s.rad, layout, [BS, this.blockRows, depth]);
      for (let g = 0; g < G; g++) {
        const go = speciesGroupOffset(g, this.speciesDepth);
        const og = [origin[0] + go[0], origin[1] + go[1], origin[2] + go[2]];
        d.queue.writeTexture({ texture: this.species[0], origin: og }, s.sp!.subarray(g * blockCells * 4, (g + 1) * blockCells * 4), layout, [BS, this.blockRows, depth]);
      }
      leafMass[i] = s.mass;
      if (s.solids) this.solids = true;
      this.vRef = Math.max(this.vRef, s.vmax ?? 0);
      if (s.pstat) {
        this.pStat[0] += s.pstat[0];
        this.pStat[1] += s.pstat[1];
        this.pStat[2] = Math.min(this.pStat[2], s.pstat[2]);
        this.pStat[3] = Math.max(this.pStat[3], s.pstat[3]);
      }
    };
    // One field held: the leaves are filled by bake(), from the file, not from a setup.
    let filled = !!c.viewBaked;
    if (!filled && run && leaves.length > 1) filled = await run.leaves(leaves, write).then(() => true, () => false);
    if (!filled) {
      const ctx = { cfg: c, dx0: this.dx0, levels: this.levels, fn, eos, kc: this.compCoeffs, groups: G, mhd: !!this.mhd, rad: !!this.rad };
      leaves.forEach((b, i) => write(i, leafState(ctx, b)));
    }
    let mass = 0;
    for (const m of leafMass) mass += m;
    this.cur = 0;
    this.speciesCur = 0;
    if (this.rad) {
      this.rad.cur = 0;
      this.rad.resetEscaped();
    }
    this.pending = null;
    this.stepsSinceFlag = 0;
    this.flagDue = false;
    this.lagOpen = false;
    this.lagAnswer = null;
    this.binPollDue = false;
    this.lastPasses = [];
    this.treeVersion++;
    this.specPasses = [];
    this.specRelease = false;
    this.regrids = 0;
    this.binsPrimed = null;
    this.binCycles = this.binFirstWork = this.binFullWork = 0;
    this.binEpoch++;
    this.binSeen = { updates: 0, single: 0 };
    this.wantBinPoll = null;
    this.cyclesSincePoll = 0;
    this.binPause = BIN_START_STEPS;
    this.pendingBinPause = null;
    this.binPauseNext = BIN_PAUSE_STEPS;
    this.binShare = null;
    this.forgetAsks();
    this.mhd?.forgetCorrection();
    d.queue.writeBuffer(this.binArgs, 0, new Uint32Array(BIN_ARGS_BYTES / 4));
    this.rhoMean = mass / c.problem.box ** c.ndim;
    // The clock (clockState), at the snapshot's time for a restart.
    d.queue.writeBuffer(this.clock, 0, clockState(c, c.restart?.time ?? 0, c.restart?.steps ?? 0));
    if (this.li) this.li.fresh = true;
    // A spherical run's point masses sit at the origin: their pull joins the monopole field
    // (amr/sph_monopole.wgsl), and they are not kept as particles.
    const sph = spherical(c);
    const masses = sph ? [] : initialMasses(c, this.massDx);
    this.centralGM = sph ? initialMasses(c, this.massDx).reduce((a, m) => a + m.gm, 0) : 0;
    if (this.sphMono) d.queue.writeBuffer(this.sphMono.buf, 0, new Float32Array([this.centralGM, isSelfGravity(c.gravity) ? 1 : 0, 0, 0]));
    this.nMasses = this.nOwnMasses = masses.length;
    d.queue.writeBuffer(this.bh, 0, packMasses(masses, frameTrack(c, masses)));
    // Light particles: the problem's, before the potential is solved and their accelerations taken from it.
    const dxf = this.dx0 / (1 << this.levels);
    const parts = initialParticles(c, dxf).data;
    this.particles?.set(parts);
    // The deposit's fixed point: the heaviest particle's whole mass in one finest cell.
    // (With sinks and no particle of mass yet, the sinks' threshold: a sink starts with about that in a cell.)
    this.particles?.setDepositScale(particleMassMax(parts) / dxf ** c.ndim || (sinkThreshold(c, dxf) ?? 1));
    this.massiveParticles = particleMassMax(parts) > 0 || !!c.problem.sinks;
    // (A periodic box subtracts the mean of the gas's density and the particles'.)
    this.rhoMean += particleMassSum(parts) / c.problem.box ** c.ndim;
    this.debrisBuf?.reset(c.restart?.debris);
    writeDrive(d, c.driving, c.ndim, c.problem.box);
    this.writeParams();
    this.uploadTree();
    if (this.selfGravity) {
      // The root level's potential from zero, not from the last run's (AmrGravity.clear).
      // (In 2D the corner's z is the slot's layer, which has no ghosts.)
      const flat = this.cfg.ndim < 3;
      this.grav!.clear([...this.tree.lists().byLevel[0]].map((slot) => this.origin(slot).map((o, a) => (flat && a === 2 ? o : o - NG))));
    }
    if (this.fieldOn) {
      // Cold start: enough cycles per level to converge from zero. The clock's dt is zero, so
      // the point masses' accelerations are only evaluated.
      const enc = d.createCommandEncoder();
      this.encodeFreshPotential(enc, 12, 'kick', false);
      d.queue.submit([enc.finish()]);
    } else if (this.particles) {
      const enc = d.createCommandEncoder();
      this.encodeParticleKick(enc, false);
      d.queue.submit([enc.finish()]);
    }
    this.startSettling();
  }

  /** Resolves once a star in the initial conditions has been settled (see problems/settle.ts). */
  settled: Promise<void> = Promise.resolve();
  private settleEpoch = 0;
  /** the angular velocity the last settling found for a binary's orbit (SimConfig.orbitOmega) */
  private orbitOmega: number | undefined;

  /** After a settling: the frame turns at the Omega its binary's orbit was found at (settledOrbit). */
  private adoptOrbit(set: Settling, omega0: number | undefined) {
    const w = settledOrbit(this.cfg, set, omega0);
    if (w === undefined) return;
    this.orbitOmega = w;
    this.device.queue.writeBuffer(this.bh, MASS_TRACK_BYTE, new Float32Array(frameTrack(orbitConfig(this.cfg, w))));
    this.writeParams();
  }
  private settling = false;
  get preparing(): boolean {
    return this.settling || this.compiling || this.resetting;
  }
  /** reset() is building the initial state (it waits on workers): no steps are taken yet. */
  private resetting = false;
  /** The update pass is still compiling (a deferred build, see `create`): no steps are taken yet. */
  compiling = false;
  /** Resolves once the update pass is compiled and bound. */
  compiled: Promise<void> = Promise.resolve();
  private hydroEpoch = 0;
  /** largest relative change of density in each round of the last settling, and how long it took (inspection) */
  settleLog: number[] = [];
  settleMs = 0;

  /**
   * Settle a star into the mesh's own hydrostatic balance: no steps are taken until it has.
   * A reset meanwhile abandons it. The mesh stays as the analytic star refined it.
   */
  private startSettling() {
    const epoch = ++this.settleEpoch;
    const c = this.cfg;
    this.settling = false;
    this.settled = Promise.resolve();
    this.orbitOmega = undefined;
    if (c.restart || !c.wellBalanced || !this.selfGravity) return;
    const eos = makeEos(c.eos, c.eosParams);
    const base = c.problem.settle ? c.problem.settle(c.params, eos) : c.problem.star ? settlingOf(c.problem.star, c.G) : null;
    if (!base) return;
    // In a rotating frame the stars spin with it (problems/settle.ts, inFrame).
    const set = inFrame(base, rotationOf(c));
    const omega0 = set.binary?.omega;
    this.settling = true;
    const tree = this.tree;
    const t0 = performance.now();
    // On the GPU where every star's gas is one the GPU knows; the CPU's settling reads the whole
    // mesh back, some 100 bytes a cell, which a mesh of tens of GB does not fit in a page.
    // (The GPU's sums are of cubes: an axisymmetric run's rings settle on the CPU.)
    // (With radiation the settled pressure is split between gas and radiation, on the CPU.)
    const onGpu = !this.rad && c.problem.geometry !== 'cylindrical' && !set.keep && set.stars.length <= SETTLE_MAX_STARS && set.stars.every((st) => st.barotrope.gpu) && (set.binary?.masses.length ?? 0) <= SETTLE_MAX_MASSES && !(globalThis as { shaderousCpuSettling?: boolean }).shaderousCpuSettling;
    this.settled = (async () => {
      try {
        setLoadStage(settleStage(0));
        const stale = () => epoch !== this.settleEpoch || tree !== this.tree;
        if (onGpu) await this.settleOnGpu(set, stale);
        else {
          const leaf = await this.readLeaves();
          if (epoch !== this.settleEpoch) return;
          await this.settleOnCpu(set, eos, leaf, stale);
        }
        if (!stale()) this.adoptOrbit(set, omega0);
        if (!stale() && c.problem.heat) await this.heatSettled(c.problem.heat(c.params, eos), stale);
      } finally {
        if (epoch === this.settleEpoch) {
          this.settling = false;
          setLoadStage('');
          this.settleMs = performance.now() - t0;
        }
      }
    })();
  }

  /** Put the problem's heat (Problem.heat) into the settled mesh: every leaf is read, and those it changes written back. */
  private async heatSettled(heat: (x: number, y: number, z: number, rho: number) => number | undefined, stale: () => boolean) {
    const leaf = await this.readLeaves();
    if (stale()) return;
    const per = BS * this.blockRows * (this.cfg.ndim === 3 ? BS : 1);
    const cells = AmrSim.cellsOf(leaf, this.cfg.problem.geometry === 'cylindrical', this.cfg.symmetry);
    const leaves = this.tree.leaves();
    const touched = new Uint8Array(cells.count);
    if (!heatCells(heat, cells, touched)) return;
    const changed = leaves.filter((_, i) => touched.subarray(i * per, (i + 1) * per).some((t) => t > 0));
    const d = this.device;
    const depth = this.cfg.ndim === 3 ? BS : 1;
    const layout = { bytesPerRow: BS * 16, rowsPerImage: BS };
    const index = new Map(leaves.map((b, i) => [b, i]));
    for (const b of changed) {
      const i = index.get(b)!;
      d.queue.writeTexture({ texture: this.state[this.cur][1], origin: this.origin(b.slot) }, leaf.u2.subarray(i * per * 4, (i + 1) * per * 4) as Float32Array<ArrayBuffer>, layout, [BS, this.blockRows, depth]);
    }
  }

  /** The leaves' cells as readLeaves() returned them, for settling. */
  private static cellsOf(leaf: LeafCells, cyl = false, mirror?: readonly boolean[]): SettleCells {
    // In (R, z) a cell is a ring, 2 pi R dx^2: the settling's sums are of its volume; with mirrors,
    // its images' too (problems/settle.ts SettleCells.vol).
    const unfold = 2 ** (mirror ?? []).filter(Boolean).length;
    const vol = cyl ? (q: number) => 2 * Math.PI * leaf.x[q] * leaf.dx[q] ** 2 * unfold : (q: number) => leaf.dx[q] ** 3 * unfold;
    return { count: leaf.count, pos: (q) => [leaf.x[q], leaf.y[q], leaf.z[q]], vol, u1: leaf.u1, u2: leaf.u2, mirror };
  }

  /**
   * The rounds of a settling on the CPU, on the leaves' cells as read back. `emag`: magnetic
   * energy to add to a cell's E afterward. `stale`: the run was reset or the mesh changed.
   */
  private async settleOnCpu(set: Settling, eos: Eos, leaf: LeafCells, stale: () => boolean, emag?: (s: Settler, q: number) => number) {
    const d = this.device;
    const tree = this.tree;
    const cells = AmrSim.cellsOf(leaf, this.cfg.problem.geometry === 'cylindrical', this.cfg.symmetry);
    const { u1, u2 } = cells;
    let peak = 0;
    for (let q = 0; q < cells.count; q++) peak = Math.max(peak, u1[q * 4]);
    const settler = new Settler(set, cells);
    // A block's cells: one layer of them in 2D (an axisymmetric run's).
    const depth = this.cfg.ndim === 3 ? BS : 1;
    const per = BS * this.blockRows * depth;
    // Only the blocks a star may reach are ever rewritten.
    const leaves = tree.leaves().filter((_, i) => settler.owner.subarray(i * per, (i + 1) * per).some((o) => o >= 0));
    const index = new Map(tree.leaves().map((b, i) => [b, i]));
    const layout = { bytesPerRow: BS * 16, rowsPerImage: BS };
    const upload = (tex: GPUTexture, u: Float32Array) =>
      leaves.forEach((b) => {
        const i = index.get(b)!;
        d.queue.writeTexture({ texture: tex, origin: this.origin(b.slot) }, u.subarray(i * per * 4, (i + 1) * per * 4) as Float32Array<ArrayBuffer>, layout, [BS, this.blockRows, depth]);
      });
    this.settleLog = [];
    for (let round = 0; round < SETTLE_ROUNDS; round++) {
      setLoadStage(settleStage(round));
      const phi = await this.readLeafPotential();
      if (stale()) return;
      const change = settler.round(phi);
      this.settleLog.push(change / peak);
      upload(this.state[this.cur][0], u1);
      this.refreshPotential();
      if (change < (set.tol ?? SETTLE_TOL) * peak) break;
    }
    // (With radiation, the settled pressure is the gas's and the radiation's: split as the
    // initial conditions split it, radiation/init.ts.)
    settler.finish(this.rad ? (rho, p) => splitPressure(this.cfg, eos, rho, p).eint : eos.eintFromP);
    if (emag) for (let q = 0; q < cells.count; q++) u2[4 * q] += emag(settler, q);
    upload(this.state[this.cur][0], u1);
    upload(this.state[this.cur][1], u2);
    if (this.rad) {
      // The radiation of the rewritten blocks: E = a T^4 at the settled gas's temperature, and
      // F its diffusion value within each block.
      const c = this.cfg;
      const R = new Float32Array(per * 4);
      const rho = new Float32Array(per);
      const T = new Float32Array(per);
      const given = new Uint8Array(per);
      for (const b of leaves) {
        const i = index.get(b)!;
        for (let q = 0; q < per; q++) {
          const o = 4 * (i * per + q);
          rho[q] = u1[o];
          T[q] = eos.temperature(Math.max(rho[q], c.rhoFloor), u2[o + 1]);
          R[4 * q] = c.radA * T[q] ** 4;
        }
        diffusionFlux({ ...c, bcLo: [1, 1, 1] }, [BS, this.blockRows, depth], this.dx0 / (1 << b.level), R, rho, T, given);
        d.queue.writeTexture({ texture: this.rad.current, origin: this.origin(b.slot) }, R, layout, [BS, this.blockRows, depth]);
      }
    }
    this.refreshPotential();
  }

  /**
   * Settle the star `star` just placed with the star tool (placeStar) among the gas that is
   * there, on the CPU: the whole mesh is read back, so a mesh of more than SETTLE_CPU_CELLS
   * cells is left as the tool placed it. Returns why not, if it is not settled; '' once it is.
   */
  async settleStar(star: PlacedStar): Promise<string> {
    this.closeCycle();
    const c = this.cfg;
    if (!c.wellBalanced || !this.selfGravity) return 'it needs self-gravity and the well-balanced scheme';
    if (this.tree.leaves().length * BS ** 3 > SETTLE_CPU_CELLS) return 'the mesh is too large to read back';
    const epoch = ++this.settleEpoch;
    const tree = this.tree;
    const stale = () => epoch !== this.settleEpoch || tree !== this.tree;
    const leaf = await this.readLeaves();
    if (stale()) return '';
    const eos = makeEos(c.eos, c.eosParams);
    const { u1, u2 } = leaf;
    const placed = placedSettling(star, c.G, AmrSim.cellsOf(leaf, this.cfg.problem.geometry === 'cylindrical', this.cfg.symmetry), eos.pressure, c.problem.box);
    if (typeof placed === 'string') return placed;
    const set = inFrame(placed, rotationOf(c));
    // With a magnetic field, E holds its energy too: what is left of E in a cell goes back in.
    const rest = this.mhd ? new Float32Array(leaf.count) : null;
    if (rest) {
      for (let q = 0, o = 0; q < rest.length; q++, o += 4) {
        const ke = (0.5 * (u1[o + 1] ** 2 + u1[o + 2] ** 2 + u1[o + 3] ** 2)) / Math.max(u1[o], 1e-30);
        rest[q] = Math.max(u2[o] - ke - u2[o + 1], 0);
      }
    }
    this.settling = true;
    const t0 = performance.now();
    this.settled = (async () => {
      try {
        await this.settleOnCpu(set, eos, leaf, stale, rest ? (st, q) => (st.rewrote[q] ? rest[q] : 0) : undefined);
      } finally {
        if (epoch === this.settleEpoch) {
          this.settling = false;
          setLoadStage('');
          this.settleMs = performance.now() - t0;
        }
      }
    })();
    await this.settled;
    return '';
  }

  /**
   * startSettling() on the GPU (amr/settle.wgsl): the same rounds, with every cell's density
   * worked out where it lies. Each round finds each star's constant C from per-block sums of its
   * mass at trial values of C (16 a pass: first spread out from the bottom of the well, then
   * across the bracket found), which the host adds in double precision; only those sums come
   * back. `stale`: the run was reset or the mesh changed, and the settling is to be dropped.
   */
  private async settleOnGpu(set: Settling, stale: () => boolean) {
    const d = this.device;
    const code = assemble('amr/settle.wgsl', this.slots);
    const [pMeasure0, pMeasure1, pMeasure2, pMeasure3, pApply, pFinish, pCopy] = await Promise.all([
      computePipeline(d, code, 'settle masses', { MODE: 0 }, 'measure'),
      computePipeline(d, code, 'settle least potential', { MODE: 1 }, 'measure'),
      computePipeline(d, code, 'settle trial masses', { MODE: 2 }, 'measure'),
      computePipeline(d, code, 'settle centers of mass', { MODE: 3 }, 'measure'),
      computePipeline(d, code, 'settle apply', undefined, 'apply'),
      computePipeline(d, code, 'settle finish', undefined, 'finish'),
      computePipeline(d, code, 'settle copy back', undefined, 'copy_back'),
    ]);
    if (stale()) return;
    this.flush();
    const nRows = this.nLeaf;
    const NC = 16;
    const bytes = Math.max(1, nRows) * NC * 4;
    const uni = d.createBuffer({ label: 'settle', size: SETTLE_BYTES, usage: GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST });
    const out = d.createBuffer({ label: 'settle sums', size: bytes, usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_SRC });
    const back = d.createBuffer({ label: 'settle sums readback', size: bytes, usage: GPUBufferUsage.COPY_DST | GPUBufferUsage.MAP_READ });
    const v = (t: GPUTexture) => t.createView();
    const phi = v(this.grav!.phi);
    const groups = rows(1, nRows);
    const f = new Float32Array(SETTLE_BYTES / 4);
    const u = new Uint32Array(f.buffer);
    const stars = set.stars;
    const mass = stars.map(() => 0);
    const C: number[] = stars.map(() => 0);
    // Where each star's mass is: the others' pull on it is taken from there. (In a binary: the pull holding it in place, none to begin with.)
    const at = stars.map((st) => (set.binary ? [0, 0, 0] : [st.center[0], st.center[1], st.center[2] ?? 0]));
    const relax = set.relax ?? 1;
    const held: number[][] = [];
    const orbit = new OrbitFinder(set);
    // The uniform (amr/settle.wgsl, Settle): star S of the measures, and their trial values of C.
    const pack = (star: number, cands: number[] = []) => {
      f.fill(0);
      u[0] = stars.length;
      u[1] = star;
      f.set([set.rhoCut, set.rhoAmb, set.pAmb, relax, set.G, set.binary ? 1 : 0], 4);
      if (set.binary) {
        const ms = set.binary.masses;
        f.set([set.binary.omega, ms.length], 140);
        ms.forEach((m, j) => {
          f.set([m.at[0], m.at[1], m.at[2] ?? 0, m.gm], 144 + 4 * j);
          f[160 + j] = m.soft;
        });
        const lobe = set.binary.lobe;
        if (lobe) {
          // After the rotating frame's spin (164).
          stars.forEach((st, i) => (f[168 + i] = st.lobe ? 1 : 0));
          lobe.bodies.forEach((b, j) => {
            f.set([b.at[0], b.at[1], b.at[2] ?? 0, b.gm], 172 + 4 * j);
            f[180 + j] = b.soft;
          });
          f[182] = lobe.phi;
        }
      }
      // A rotating frame's spin (Settling.omega), after the binary's point masses' softenings.
      f.set([...(set.omega ?? [0, 0, 0]), 0], 164);
      stars.forEach((st, i) => {
        const o = 12 + 24 * i;
        const g = st.barotrope.gpu!;
        f.set([st.center[0], st.center[1], st.center[2] ?? 0, st.R, st.reach ?? 3e38, mass[i], st.scalar, g.kind === 'polytrope' ? 0 : 1], o);
        f.set(g.kind === 'polytrope' ? [g.n, g.K, (g.n + 1) * g.K, 0] : [g.degRho, g.degP, g.c1 ?? 0, g.rho0 ?? 1], o + 8);
        f.set([st.vel[0], st.vel[1], st.vel[2] ?? 0, st.spin ?? 0], o + 12);
        const hi = Math.fround(C[i]);
        f.set([hi, C[i] - hi], o + 16);
        f.set(at[i], o + 20);
      });
      cands.forEach((c, k) => {
        const hi = Math.fround(c);
        f.set([hi, c - hi], 108 + 2 * k);
      });
      d.queue.writeBuffer(uni, 0, f);
    };
    // Bind groups for the current parity: the measures read it; apply and finish write the other.
    const groupsFor = (p: number) => ({
      measure: [pMeasure0, pMeasure1, pMeasure2, pMeasure3].map((pipe) =>
        bindGroup(d, pipe, { 0: this.params, 10: uni, 2: v(this.state[p][0]), 4: phi, 11: out, 30: this.bt, 31: this.listLeaf }),
      ),
      apply: bindGroup(d, pApply, {
        0: this.params, 10: uni, 2: v(this.state[p][0]), 3: v(this.state[p][1]), 4: phi, 5: v(this.state[1 - p][0]), 6: v(this.state[1 - p][1]),
        11: out, 30: this.bt, 31: this.listLeaf,
      }),
      finish: bindGroup(d, pFinish, {
        0: this.params, 10: uni, 2: v(this.state[p][0]), 3: v(this.state[p][1]), 5: v(this.state[1 - p][0]), 6: v(this.state[1 - p][1]),
        30: this.bt, 31: this.listLeaf, ...this.compIn,
      }),
      copy: bindGroup(d, pCopy, { 0: this.params, 2: v(this.state[p][0]), 3: v(this.state[p][1]), 5: v(this.state[1 - p][0]), 6: v(this.state[1 - p][1]), 31: this.listLeaf }),
    });
    // The state stays in its parity: what apply and finish write into the other is copied back.
    const bg = groupsFor(this.cur);
    const back2 = groupsFor(1 - this.cur).copy;
    const encode = (pipe: GPUComputePipeline, group: GPUBindGroup) => {
      const enc = d.createCommandEncoder();
      const pass = enc.beginComputePass();
      pass.setPipeline(pipe);
      pass.setBindGroup(0, group);
      if (nRows > 0) pass.dispatchWorkgroups(...groups);
      pass.end();
      return enc;
    };
    // Runs a pass and returns its per-block results, NC floats a block.
    const measure = async (pipe: GPUComputePipeline, group: GPUBindGroup): Promise<Float32Array> => {
      const enc = encode(pipe, group);
      enc.copyBufferToBuffer(out, 0, back, 0, nRows * NC * 4);
      d.queue.submit([enc.finish()]);
      await back.mapAsync(GPUMapMode.READ);
      const r = new Float32Array(back.getMappedRange().slice(0));
      back.unmap();
      return r;
    };
    const swap = () => d.queue.submit([encode(pCopy, back2).finish()]);
    try {
      // The stars' masses as the initial conditions placed them, and the densest cell.
      pack(0);
      const m0 = await measure(pMeasure0, bg.measure[0]);
      let peak = 0;
      // (With mirrors the leaves hold 2^-k of each star: its whole mass is what pulls.)
      const unfold = 2 ** mirrors(this.cfg);
      for (let r = 0; r < nRows; r++) {
        for (let i = 0; i < stars.length; i++) mass[i] += unfold * m0[r * NC + i];
        peak = Math.max(peak, m0[r * NC + 4]);
      }
      // Star i's mass at trial values of C.
      const trial = async (i: number, cands: number[]): Promise<number[]> => {
        pack(i, cands);
        const m = await measure(pMeasure2, bg.measure[2]);
        const sums = cands.map(() => 0);
        for (let r = 0; r < nRows; r++) for (let k = 0; k < NC; k++) sums[k] += unfold * m[r * NC + k];
        return sums;
      };
      const solveC = async (i: number) => {
        pack(i);
        const least = await measure(pMeasure1, bg.measure[1]);
        let phiMin = Infinity;
        for (let r = 0; r < nRows; r++) phiMin = Math.min(phiMin, least[r * NC]);
        if (!(phiMin < 1e38)) return;
        const scale = Math.abs(phiMin) + 1e-6;
        // Out from the bottom of the well, doubling, until the mass is reached...
        let lo = phiMin;
        let mLo = 0;
        let hi = NaN;
        let mHi = NaN;
        for (let start = -12; Number.isNaN(hi) && start < 60; start += NC) {
          const cands = Array.from({ length: NC }, (_, k) => phiMin + scale * 2 ** (start + k));
          const m = await trial(i, cands);
          const k = m.findIndex((x) => x >= mass[i]);
          if (k < 0) {
            lo = cands[NC - 1];
            mLo = m[NC - 1];
            continue;
          }
          if (k > 0) {
            lo = cands[k - 1];
            mLo = m[k - 1];
          }
          hi = cands[k];
          mHi = m[k];
        }
        if (Number.isNaN(hi)) throw new Error('settling: no constant gives the star its mass');
        // ...then across the bracket, cut into 17 a pass, and the mass interpolated in the last.
        for (let pass = 0; pass < 12 && hi - lo > 1e-11 * scale; pass++) {
          const cands = Array.from({ length: NC }, (_, k) => lo + ((hi - lo) * (k + 1)) / (NC + 1));
          const m = await trial(i, cands);
          const k = m.findIndex((x) => x >= mass[i]);
          if (k < 0) {
            lo = cands[NC - 1];
            mLo = m[NC - 1];
            continue;
          }
          hi = cands[k];
          mHi = m[k];
          if (k > 0) {
            lo = cands[k - 1];
            mLo = m[k - 1];
          }
        }
        C[i] = mHi > mLo ? lo + ((hi - lo) * (mass[i] - mLo)) / (mHi - mLo) : hi;
      };
      this.settleLog = [];
      for (let round = 0; round < SETTLE_ROUNDS; round++) {
        setLoadStage(settleStage(round));
        if (stale()) return;
        if (stars.length > 1 || set.binary) {
          pack(0);
          const mom = await measure(pMeasure3, bg.measure[3]);
          const coms = stars.map((st, i) => {
            const s4 = [0, 0, 0, 0];
            for (let r = 0; r < nRows; r++) for (let a = 0; a < 4; a++) s4[a] += mom[r * NC + 4 * i + a];
            // (On a mirrored axis the star is on the plane.)
            const sym = this.cfg.symmetry ?? [false, false, false];
            return s4[0] > 0 ? [0, 1, 2].map((a) => (sym[a] ? 0 : s4[a + 1] / s4[0])) : [st.center[0], st.center[1], st.center[2] ?? 0];
          });
          // In a binary the others' pull is not undone, and the slot holds the pull holding each
          // star in place, at the Omega of its orbit as the last round found it.
          orbit.turn();
          stars.forEach((_, i) => (at[i] = set.binary ? holdPull(set, i, coms, (held[i] ??= [0, 0, 0])) : coms[i]));
          if (set.binary) orbit.record(coms, at);
        }
        for (let i = 0; i < stars.length; i++) await solveC(i);
        pack(0);
        const ch = await measure(pApply, bg.apply);
        let change = 0;
        for (let r = 0; r < nRows; r++) change = Math.max(change, ch[r * NC]);
        swap();
        this.refreshPotential();
        this.settleLog.push(change / peak);
        if (change < (set.tol ?? SETTLE_TOL) * peak) break;
      }
      if (stale()) return;
      pack(0);
      d.queue.submit([encode(pFinish, bg.finish).finish()]);
      swap();
      this.refreshPotential();
    } finally {
      uni.destroy();
      out.destroy();
      back.destroy();
    }
  }

  /** Atlas texel of a slot's first interior cell. */
  /** Rows of cells in a block: one in 1D (amr/grid.wgsl blk_origin), else BS. */
  get blockRows(): number {
    return this.cfg.ndim === 1 ? 1 : BS;
  }
  private origin(slot: number): [number, number, number] {
    const a = this.slotsPerSide;
    // (A 1D block is a row: amr/grid.wgsl blk_origin.)
    if (this.cfg.ndim === 1) return [(slot % a) * PAD + NG, Math.floor(slot / a) % (a * PAD), Math.floor(slot / (a * a * PAD))];
    if (this.cfg.ndim < 3) return [(slot % a) * PAD + NG, (Math.floor(slot / a) % a) * PAD + NG, Math.floor(slot / (a * a))];
    return [(slot % a) * PAD + NG, (Math.floor(slot / a) % a) * PAD + NG, Math.floor(slot / (a * a)) * PAD + NG];
  }

  private meshVersion = 0;
  private boxes: { version: number; boxes: Float32Array; metric?: MetricBoxes } | null = null;
  blockBoxes() {
    // (The metric's mesh changes apart from the gas's.)
    const version = this.meshVersion * 65536 + ((this.together?.remeshes ?? 0) % 65536);
    if (this.boxes?.version !== version) {
      const leaves = this.tree.leaves();
      const out = new Float32Array(4 * leaves.length);
      leaves.forEach((b, i) => {
        const size = (BS * this.dx0) / (1 << b.level) / this.cfg.problem.box;
        out.set([b.c[0] * size, b.c[1] * size, b.c[2] * size, size], 4 * i);
      });
      const metric = this.metricBoxes();
      this.boxes = { version, boxes: out, ...(metric ? { metric } : {}) };
    }
    return this.boxes;
  }
  /**
   * The blocks of a metric evolved with the gas (MetricBoxes): over a hole the gas's mesh
   * coarsens while the metric's stays fine. Null without such a metric, or where its box is
   * not the gas's cube.
   */
  private metricBoxes(): MetricBoxes | null {
    const g = this.together;
    const c = this.cfg;
    if (!g || c.ndim !== 3) return null;
    const side = c.problem.box;
    const mesh = g.metric.mesh;
    const ext = g.metric.extent;
    const lo = domainLo(c);
    const pos = c.metric?.pos ?? [0, 0, 0];
    for (let a = 0; a < 3; a++) {
      if (Math.abs(ext.lo[a] + pos[a] - lo[a]) > 1e-6 * side || Math.abs(ext.hi[a] - ext.lo[a] - side) > 1e-6 * side) return null;
    }
    const top = mesh.leaves.reduce((m, l) => Math.max(m, l.level), 0);
    const n: [number, number, number] = [mesh.root[0] << top, mesh.root[1] << top, mesh.root[2] << top];
    const spans = new Uint8Array(n[0] * n[1] * n[2]);
    const boxes: number[] = [];
    for (const l of mesh.leaves) {
      const size = 1 / (mesh.root[0] << l.level);
      boxes.push(l.x * size, l.y * size, l.z * size, size);
      const w = 1 << (top - l.level);
      for (let k = l.z * w; k < (l.z + 1) * w; k++) {
        for (let j = l.y * w; j < (l.y + 1) * w; j++) spans.fill(top - l.level + 1, (k * n[1] + j) * n[0] + l.x * w, (k * n[1] + j) * n[0] + (l.x + 1) * w);
      }
    }
    return { boxes: new Float32Array(boxes), n, spans };
  }

  private uploadTree() {
    this.meshVersion++;
    const d = this.device;
    const { all, leaves, byLevel } = this.tree.lists();
    // (What a live stream's pack reads the GPU's tree as, once one has asked: streamPack.)
    if (this.gpuLeaves) this.gpuLeaves = this.leafMesh();
    this.nAll = all.length;
    this.dtStale = true;
    this.nLeaf = leaves.length;
    this.mhd?.setLeaves(this.nLeaf);
    this.nLevel = byLevel.map((l) => l.length);
    // Only the count and the listed slots: what lies past them is never read.
    const pack = (list: Uint32Array) => {
      const out = new Uint32Array(list.length + 1);
      out[0] = list.length;
      out.set(list, 1);
      return out;
    };
    d.queue.writeBuffer(this.bt, 0, this.tree.table() as Int32Array<ArrayBuffer>);
    d.queue.writeBuffer(this.listAll, 0, pack(all));
    d.queue.writeBuffer(this.listLeaf, 0, pack(leaves));
    // The leaves with a refined neighbor across a face, and the rest (pUpdatePlain).
    const t = this.tree.table();
    const faces = this.cfg.ndim < 3 ? 4 : 6;
    const refinedNext = (s: number) => {
      for (let f = 0; f < faces; f++) {
        const nb = t[s * BT_STRIDE + 6 + f];
        if (nb >= 0 && (t[nb * BT_STRIDE + 4] & 3) !== 3) return true;
      }
      return false;
    };
    const match = leaves.filter(refinedNext);
    const plain = leaves.filter((s) => !refinedNext(s));
    this.nMatch = match.length;
    this.nPlain = plain.length;
    d.queue.writeBuffer(this.listMatch, 0, pack(match));
    d.queue.writeBuffer(this.listPlain, 0, pack(plain));
    byLevel.forEach((l, i) => d.queue.writeBuffer(this.listLevel[i], 0, pack(l)));
    // Only what changed: a re-mesh at a fine level touches a few slabs of the grid.
    const m = (this.n0 / BS) << this.levels;
    const boxes: GridBox[] = [];
    const grid = this.tree.indexGrid(boxes) as Uint32Array<ArrayBuffer>;
    // Each box is copied out on its own and written from its start. Writing it straight from
    // the whole grid, at an offset with the grid's row and image strides, is valid WebGPU, but
    // Firefox drew stale blocks that way (the index kept slots the re-mesh had reused), while
    // Chrome drew the same state correctly.
    for (const { o, s } of boxes) {
      if (this.cfg.ndim === 1) {
        // A row of m, written as the pieces of the texture's rows of IDX1_W it falls on.
        for (let at = o[0]; at < o[0] + s[0]; ) {
          const row = Math.floor(at / IDX1_W);
          const end = Math.min(o[0] + s[0], (row + 1) * IDX1_W);
          const data = grid.slice(at, end) as Uint32Array<ArrayBuffer>;
          d.queue.writeTexture({ texture: this.idx, origin: [at - row * IDX1_W, row, 0] }, data, { offset: 0, bytesPerRow: (end - at) * 4, rowsPerImage: 1 }, [end - at, 1, 1]);
          at = end;
        }
        continue;
      }
      const data = gridBox(grid, m, o, s) as Uint32Array<ArrayBuffer>;
      d.queue.writeTexture({ texture: this.idx, origin: o }, data, { offset: 0, bytesPerRow: s[0] * 4, rowsPerImage: s[1] }, s);
    }
  }

  // ---------------------------------------------------------------- stepping

  // See amr/list.wgsl: in 2D each workgroup covers four blocks, and a long list is cut into
  // slabs along z, to stay within the workgroups a dispatch may have along an axis.
  private padded(pass: GPUComputePassEncoder, count: number) {
    if (this.cfg.ndim < 3) {
      const q = Math.ceil(count / (this.cfg.ndim === 1 ? QUAD1_PADDED : 4));
      pass.dispatchWorkgroups(Math.min(q, SLAB_QUADS) * 3, 3, Math.ceil(q / SLAB_QUADS));
    } else pass.dispatchWorkgroups(...padded3d(count));
  }
  /** Dispatch for inv_flat() (amr/list.wgsl): cells and `reach` ghost layers of `count` blocks. */
  private flat(pass: GPUComputePassEncoder, count: number, reach: number) {
    if (count > 0) pass.dispatchWorkgroups(flatGroups(this.cfg.ndim, reach), Math.min(count, FLAT_ROWS), Math.ceil(count / FLAT_ROWS));
  }
  private interior(pass: GPUComputePassEncoder, count: number) {
    if (this.cfg.ndim < 3) {
      const q = Math.ceil(count / (this.cfg.ndim === 1 ? QUAD1_INTERIOR : 4));
      pass.dispatchWorkgroups(Math.min(q, SLAB_QUADS) * 2, 2, Math.ceil(q / SLAB_QUADS));
    } else pass.dispatchWorkgroups(...interior3d(count));
  }

  private applyRegrid(enc: GPUCommandEncoder) {
    this.treeVersion++;
    const plan = this.pending!;
    this.pending = null;
    this.lagFresh = true;
    if (plan.steps) this.onRegrid?.(plan.steps);
    if (this.mhd) {
      // Before the new tree replaces it: the primitives of the current state with their ghosts
      // (the slopes of prolongation), and a copy of the old block table and leaf index, which
      // the field's re-meshing looks up. Submitted now, ahead of the new tree's upload.
      const pre = this.device.createCommandEncoder();
      const pp = beginPass(pre);
      this.mhd.encodeAssembly(pp, this.cur, () => this.flat(pp, this.nLeaf, NG));
      pp.end();
      this.mhd.snapshotTree(pre);
      this.device.queue.submit([pre.finish()]);
    }
    if (this.rad) {
      // Before the new tree replaces it: the radiation with its ghosts on the old mesh, for the
      // slopes of new children (amr/rad_regrid.wgsl).
      const pre = this.device.createCommandEncoder();
      const pp = beginPass(pre);
      this.rad.encodeAssemble(pp, this.cur, this.nLeaf);
      pp.end();
      this.device.queue.submit([pre.finish()]);
    }
    this.uploadTree();
    this.device.queue.writeBuffer(this.rg, 0, BlockTree.regridTable(plan.ops, this.cap) as Int32Array<ArrayBuffer>);
    // New blocks near an obstacle take its cells from its shape (amr/bodies.ts).
    const paint = this.bands?.paint(plan.ops, this.tree.leaves(), this.cap);
    if (paint) this.device.queue.writeBuffer(this.paintBuf, 0, paint as Uint32Array<ArrayBuffer>);
    else if (this.painted) this.device.queue.writeBuffer(this.paintBuf, 0, new Uint32Array(2 + this.cap));
    this.painted = !!paint;
    const pass = beginPass(enc);
    pass.setPipeline(this.pRegrid);
    pass.setBindGroup(0, this.gRegrid[this.cur]);
    this.interior(pass, this.nLeaf);
    // The field's faces, then the energy rebuilt and everything back in this parity.
    this.mhd?.encodeRegrid(pass, this.cur);
    if (this.speciesGroups) {
      pass.setPipeline(this.pSpecies[3]);
      pass.setBindGroup(0, this.gSpecies[3][this.cur][this.speciesCur]);
      this.interior(pass, this.nLeaf);
      this.speciesCur = 1 - this.speciesCur;
    }
    this.rad?.encodeRegrid(pass, this.nLeaf);
    pass.end();
    if (!this.mhd) this.cur = 1 - this.cur;
    this.regrids++;
    // The potential and field belong to the old mesh: solve again on the new one, starting
    // new blocks from their parents' values.
    if (this.fieldOn) this.encodeFreshPotential(enc, Math.max(2, this.cfg.vcycles), 'kick', true);
  }

  /**
   * Encode up to `count` steps and return how many were encoded. Fewer are taken while a
   * refinement check is overdue, so the flow never runs far ahead of the mesh.
   *
   * The encoder must be submitted, and submitted() called, before the next call: a re-mesh
   * replaces the tables that earlier passes in an unsubmitted encoder would still expect.
   */
  encodeSteps(enc: GPUCommandEncoder, count: number, mayHold = false, speculate = 0, split = false): number {
    if (this.cfg.viewOnly) return 0; // a checkpoint to look at: the step's own atlases are not there
    if (this.together && !this.togetherInside) return this.stepTogether(count);
    if (this.settling || this.compiling) return 0; // a star is still being settled, or the update pass compiling
    this.lastPasses = [];
    if (this.openCycle) {
      // The rest of a cycle begun in an earlier call: `count` more of its substeps if split, else
      // all. Nothing else comes between its substeps (checks, polls, re-meshes wait for its end),
      // so the run takes the same steps as with the cycle in one call.
      const c = this.openCycle;
      const to = split ? Math.min(c.n, c.s + Math.max(1, count)) : c.n;
      this.encodeCycle(enc, c.s, to);
      const taken = to - c.s;
      c.s = to;
      if (to < c.n) return taken;
      this.openCycle = null;
      // (Still behind the check it began behind, if that is unanswered: taken back with the rest.)
      this.cycleDone(enc, c.behind && (this.flagInFlight || this.wantMap), mayHold);
      return taken;
    }
    // A check put off at the end of the last call (mayHold, or steps queued behind the last check
    // as far as the next), still due now that its answer is in and the steps the clock held are
    // taken back: on the state the last step taken left, as it would have been encoded right
    // after that step.
    let checked = false;
    let pre: GPUCommandEncoder | null = null;
    if (this.flagDue && !this.flagInFlight) {
      this.flagDue = false;
      // Pipelined checks: the re-mesh that fell due as the last call ended, then the next check on
      // the new mesh, in a submission of their own so the check's answer comes back while the
      // steps after it run.
      if (this.lagMode || this.lagOpen) {
        pre = this.device.createCommandEncoder();
        if (this.lagOpen && this.stepsSinceFlag >= REGRID_EVERY) this.takeLagged(pre);
      }
      // Queuing steps behind it: in a submission of its own, so that its answer comes back while
      // they run. Otherwise the caller waits for its answer (stepsResume()) before the next step.
      else if (speculate > 0 && this.spec && this.flagReady) pre = this.device.createCommandEncoder();
      checked = this.flagReady;
    }
    if (this.specRelease) {
      // The last check held the clock (amr/flag_hold.wgsl): let it go, before anything else.
      (pre ?? enc).clearBuffer(this.clock, CLOCK_HOLD_BYTE, 4);
      this.specRelease = false;
    }
    if (checked) this.encodeFlags(pre ?? enc);
    if (pre) {
      this.device.queue.submit([pre.finish()]);
      this.readFlags();
    }
    // A poll of the cycles' saving, with the check it comes with (binPollDue): the last poll's
    // answer is taken up here, where the session log stamps it with the steps taken so far, and
    // the next copied. Should the last be unanswered yet, the caller waits for it.
    const poll = (this.binPollDue || (checked && this.builtBins > 0)) && this.cyclesSincePoll >= BIN_POLL_CYCLES;
    this.binPollDue = false;
    if (poll) {
      if (this.binPollBusy || this.wantBinPoll) {
        this.binPollDue = true;
        return 0;
      }
      if (this.pendingBinPause !== null) {
        this.binPause = this.pendingBinPause;
        this.pendingBinPause = null;
        this.onBins?.(this.binPause);
      }
      if (this.binPause === 0) this.encodeBinPoll(enc);
      else this.cyclesSincePoll = 0; // paused: the next poll is of the cycles after
    }
    if (checked && !pre && !this.lagOpen) return 0;
    if (this.pending) this.applyRegrid(enc);
    if (this.dtStale) {
      // The block list changed: drop timestep records of workgroups it no longer covers.
      enc.clearBuffer(this.redDt.first);
      this.dtStale = false;
    }
    this.primeBins(enc);
    syncScale(enc, this.cfg, this.clock, this.params, this.bh);
    // The Layzer-Irvine integral started from the state as it stands, before its first step.
    if (this.li?.fresh) this.encodeLayzerIrvine(enc);
    let cycle = 0;
    let done = 0;
    for (; done < count; done += cycle || 1) {
      // Cycles or single steps, step by step: a run's first BIN_START_STEPS are single, and a call
      // longer than that goes on in cycles (decided once, at the call's start, a single call of
      // many steps took none: the validation's runs with time bins had none since that start).
      if (this.binsLive && !this.takeAsk()) break;
      cycle = this.binsLive ? 1 << this.binK : 0;
      // Not a step past an unanswered refinement check: its re-mesh comes before the next step
      // (REGRID_EVERY), so the caller waits on it. Unless the GPU decides that (speculate): then
      // up to `speculate` steps go on behind it (never past the next check, which waits), and
      // if it re-meshes, the clock holds them all (amr/flag_hold.wgsl) and readFlags() takes them
      // back. They need only cover the time its answer takes to come back: the more there are,
      // the more a re-mesh throws away.
      // (Not into a change between cycles and single steps, which primes the bins.)
      // A pipelined check holds the steps up only once its re-mesh is due and its answer is out.
      if (this.lagOpen && this.stepsSinceFlag >= REGRID_EVERY) {
        this.flagDue = true;
        break;
      }
      const behind = !this.lagOpen && this.levels > 0 && (this.flagInFlight || this.wantMap);
      if (behind) {
        const go = this.specLive && !this.wantMap && this.stepsSinceFlag < Math.min(REGRID_EVERY, speculate) && (this.builtBins === 0 || this.binsPrimed === this.binsLive);
        if (!go) {
          if (this.flagInFlight && this.stepsSinceFlag >= REGRID_EVERY) this.flagDue = true;
          break;
        }
      }
      this.primeBins(enc);
      if (cycle) {
        // Whole cycles: the mesh, the display and the diagnostics need every block at the same
        // time. May run past `count`. Unless split (the page's own loop): then a cycle may stop
        // after `count` substeps and go on in the next calls, so that a long one does not keep
        // the GPU from drawing frames until it ends (openCycle). Not where the clock may hold
        // (mayHold), nor with a magnetic field or radiation, whose diagnostics read the state
        // as it stands.
        const part = split && !mayHold && !this.mhd && !this.rad ? Math.min(cycle, Math.max(1, count - done)) : cycle;
        this.encodeCycle(enc, 0, part);
        if (part < cycle) {
          this.openCycle = { s: part, n: cycle, behind };
          return done + part;
        }
        if (this.cycleDone(enc, behind, mayHold)) {
          done += cycle;
          break;
        }
        continue;
      }
      const paused = this.binPause > 0;
      if (paused) this.binPause--;
      const rec = { units: 1, paused, first: 0, full: 0 };
      this.lastPasses.push(rec);
      if (behind) this.specPasses.push(rec);
      const p = this.cur;
      if (this.mhd) {
        const mp = beginPass(enc);
        // Radiation: with its ghosts as the step starts, for the assembly's timestep and the advection.
        this.rad?.encodeAssemble(mp, p, this.nLeaf);
        this.mhd.encode(
          mp,
          p,
          () => this.flat(mp, this.nLeaf, NG),
          () => {
            this.redDt.encode(mp);
            mp.setPipeline(this.pClock);
            mp.setBindGroup(0, this.gClock);
            mp.dispatchWorkgroups(1);
            this.particles?.encodeDrift(mp);
          },
        );
        // The species move with the mass fluxes the update recorded (amr/species.wgsl).
        this.encodeSpecies(mp, p);
        // So does the radiation (amr/rad_advect.wgsl), its E / rho and F / rho upwind with the
        // primitives the field's assembly left: those of the step's midpoint.
        this.rad?.encodeAdvect(mp, p, this.nLeaf);
        mp.end();
        if (this.fieldOn) {
          // Self-gravity or point masses: as for the gas alone below, the second half kick
          // brings the cells back into this parity, and the faces follow them.
          if (this.selfGravity) this.grav!.copyPhiToOld(enc, this.tree.highSlot);
          const gp = beginPass(enc);
          this.encodeSolve(gp, 1 - p, this.cfg.vcycles, 'step', false, this.solveTogether);
          this.encodeField(gp);
          this.encodeSelfForce(gp, 1 - p);
          // Light particles: their closing half kick before the sinks take their gas (as on the
          // uniform grid: particles/sinks_on.wgsl has why).
          this.particles?.encodeKick(gp, true, 1 - p);
          this.particles?.encodeClaim(gp);
          gp.setPipeline(this.pCorrect);
          gp.setBindGroup(0, this.gCorrect[p]);
          this.interior(gp, this.nLeaf);
          this.particles?.encodeFinalize(gp);
          this.mhd.encodeCommitFaces(gp, p);
          gp.end();
        } else {
          this.cur = 1 - p;
          this.encodeParticleKick(enc, true);
        }
        if (this.rad) {
          // The radiation's sweeps and their commit into the other parity, as for the gas alone
          // below; the leaves' faces follow the state there.
          const rp = beginPass(enc);
          this.rad.encodeSweeps(rp, this.cur, this.nLeaf);
          this.mhd.encodeCommitFaces(rp, 1 - this.cur);
          rp.end();
          this.cur = 1 - this.cur;
        }
        this.encodeBurn(enc);
        this.packs.stepped(enc, 1, !behind && !mayHold);
        this.stepsSinceFlag++;
        if (this.flagAfterStep(enc, mayHold)) {
          done++;
          break;
        }
        continue;
      }
      // Implicit pressure with self-gravity: the potential is solved for the advected density,
      // before the pressure passes that kick the faces with it (below; src/sim.ts has why).
      const early = !!this.prs && this.selfGravity && !this.sphMono;
      if (early) this.grav!.copyPhiToOld(enc, this.tree.highSlot);
      const pass = beginPass(enc);
      if (this.prs && this.lagFresh) {
        // A gas's carried pressure, from the state's: at the start and after a regrid.
        this.prs.encodeInit(pass, p, this.nLeaf);
        this.lagFresh = false;
      }
      // Radiation: with its ghosts as the step starts, for the timestep and the advection.
      this.rad?.encodeAssemble(pass, p, this.nLeaf);
      pass.setPipeline(this.pAssemble);
      pass.setBindGroup(0, this.assembleGroup(p));
      this.flat(pass, this.nAll, NG);
      this.redDt.encode(pass);
      pass.setPipeline(this.pClock);
      pass.setBindGroup(0, this.gClock);
      pass.dispatchWorkgroups(1);
      // Light particles: the opening half kick and the drift to the step's end (src/sim.ts).
      this.particles?.encodeDrift(pass);
      pass.setPipeline(this.pPredict);
      pass.setBindGroup(0, this.gPredict);
      this.flat(pass, this.nLeaf, 1);
      this.encodeUpdate(pass, p);
      this.encodeSpecies(pass, p);
      // The radiation moves with the mass fluxes too (amr/rad_advect.wgsl); with implicit pressure,
      // with the whole step's, after the correction.
      if (!this.prs) this.rad?.encodeAdvect(pass, p, this.nLeaf);
      if (this.prs) {
        // Implicit pressure: the advected state's primitives, ghosts and all, then the equation,
        // the solve and the correction back into this parity (amr/pressure.ts).
        this.prs.encodeKeep(pass, this.nLeaf);
        pass.setPipeline(this.pAssemble);
        pass.setBindGroup(0, this.assembleGroup(1 - p));
        this.flat(pass, this.nAll, NG);
        if (early) {
          this.encodeSolve(pass, 1 - p, this.cfg.vcycles, 'none', false, this.solveTogether);
          this.encodeField(pass);
        }
        this.prs.encode(pass, p, this.nLevel, this.nLeaf, this.cfg.pressureCycles);
        this.encodeSpeciesMove(pass, p);
        this.rad?.encodeAdvect(pass, p, this.nLeaf);
      }
      pass.end();
      if (this.prs) {
        // (The state is back in parity p.) A gas's own gravity was solved above, for the advected
        // density, as on the uniform grid: src/sim.ts.
        // And the point masses move through the step, given what the correction gave the
        // advected gas (the other parity): amr/bh_moment.wgsl, gravity/bh_kick.wgsl.
        if (this.fieldOn) {
          if (this.selfGravity && !early) this.grav!.copyPhiToOld(enc, this.tree.highSlot);
          const gp = beginPass(enc);
          if (!early) this.encodeSolve(gp, p, this.cfg.vcycles, 'none', false, this.solveTogether);
          if (this.massPasses) {
            this.redBh!.encode(gp, 1 - p, this.nMasses);
            this.redFrame?.encode(gp, 1 - p);
            gp.setPipeline(this.pBhKick!);
            gp.setBindGroup(0, this.gBhKick!);
            gp.dispatchWorkgroups(1);
          }
          this.encodeField(gp);
          // (The state is back in this parity: the correction has kicked it.)
          this.encodeSelfForce(gp, p);
          gp.end();
        }
      } else if (this.fieldOn) {
        // Keep the old potential, solve for that of the updated state (warm-started), move
        // the point masses, rebuild the field, and apply the second half kick (and the
        // masses' sinks) back into this parity.
        if (this.selfGravity) this.grav!.copyPhiToOld(enc, this.tree.highSlot);
        const gp = beginPass(enc);
        this.encodeSolve(gp, 1 - p, this.cfg.vcycles, 'step', false, this.solveTogether);
        this.encodeField(gp);
        this.encodeSelfForce(gp, 1 - p);
        // Light particles: their accelerations in the new field and the closing half kick, before
        // the sinks take their gas (as on the uniform grid: particles/sinks_on.wgsl has why). Then
        // sinks claim the cells they take gas from, take it in the second kick, and are given it after.
        this.particles?.encodeKick(gp, true, 1 - p);
        this.particles?.encodeClaim(gp);
        gp.setPipeline(this.pCorrect);
        gp.setBindGroup(0, this.gCorrect[p]);
        this.interior(gp, this.nLeaf);
        this.particles?.encodeFinalize(gp);
        gp.end();
      } else {
        this.cur = 1 - p;
      }
      // Light particles otherwise: their accelerations in the new field, and the closing half kick.
      if (this.prs || !this.fieldOn) this.encodeParticleKick(enc, true);
      if (this.rad) {
        // The radiation's sweeps on the gas as the step left it, and their commit into the other
        // parity (amr/radiation.ts), as on the uniform grid.
        const rp = beginPass(enc);
        this.rad.encodeSweeps(rp, this.cur, this.nLeaf);
        rp.end();
        this.cur = 1 - this.cur;
      }
      syncScale(enc, this.cfg, this.clock, this.params, this.bh);
      if (this.li) this.encodeLayzerIrvine(enc);
      this.encodeBurn(enc);
      this.packs.stepped(enc, 1, !behind && !mayHold);
      this.stepsSinceFlag++;
      if (this.flagAfterStep(enc, mayHold)) {
        done++;
        break;
      }
    }
    return done;
  }

  /**
   * Copy the block-update totals for a poll of how much work the cycles saved (pollBins, from
   * submitted()). Its answer is taken up at the next poll, where encodeSteps() waits for it if it
   * must, so that it lands at the same step in every run however fast the GPU reads back.
   */
  private encodeBinPoll(enc: GPUCommandEncoder) {
    enc.copyBufferToBuffer(this.binArgs, 0, this.binStaging, 0, BIN_ARGS_BYTES);
    // (Cycles before the first whose length a leaf's ask set, ran shorter than they will.)
    this.wantBinPoll = { first: this.binFirstWork, full: this.binFullWork, early: this.binPolledTo < BIN_ASK_LAG };
    this.binPolledTo = this.binCycles;
    this.cyclesSincePoll = 0;
  }

  /**
   * The last `units` steps encodeSteps() encoded were held by the clock (a movie's frame time, a
   * stop: hydro/clock.wgsl) and did nothing: they count for nothing, so a recorded run checks its
   * refinement and starts its cycles at the steps the unrecorded one does. Held steps are only ever
   * the last of a call (once held, the clock stays held), and are read from its clock afterwards.
   * `call`: the call they are of (lastCall, as it returned), where later calls have been made
   * since (the page's own loop keeps batches in flight); by default the last.
   */
  held(units: number, call: object = this.lastPasses) {
    const passes = call as PassRecord[];
    for (let i = passes.length - 1; i >= 0 && units > 0; i--) {
      units -= passes[i].units;
      this.takeBack(passes[i]);
    }
    if (passes === this.lastPasses) this.lastPasses = [];
  }

  /** The steps the last encodeSteps() call took, for held() to name it by. */
  get lastCall(): object {
    return this.lastPasses;
  }

  /**
   * After a step: a refinement check, if one is due (encodeFlags), and whether it ends the batch.
   * Where the clock may hold (mayHold), the step just encoded may be one it holds, taken at dt = 0,
   * and a check after it would come early. The batch ends there all the same, and the check is
   * left for the next call, which takes it once held() has had its say.
   */
  private flagAfterStep(enc: GPUCommandEncoder, mayHold: boolean): boolean {
    if (this.lagOpen && this.stepsSinceFlag >= REGRID_EVERY) {
      // A pipelined check's re-mesh is due: as the next call starts, and the next check on the
      // new mesh after it. (Not here: the new tables are written ahead of the whole encoder, and
      // the steps already in it expect the old ones.)
      this.flagDue = true;
      return true;
    }
    if (!this.flagReady) {
      // A check due while the last is still out: the next call takes it before any step, as the
      // next turn of the loop would. (A call that ended on its count here went on without it once
      // the answer was in, a step later or not depending on how fast it came back: cycles of
      // differing length can end past REGRID_EVERY behind a check.)
      if (this.levels > 0 && this.autoRegrid && this.stepsSinceFlag >= REGRID_EVERY && this.flagInFlight) this.flagDue = true;
      return false;
    }
    if (mayHold) this.flagDue = true;
    else {
      this.encodeFlags(enc);
      // A poll comes with the check after every BIN_POLL_CYCLES cycles (binPollDue).
      if (this.builtBins > 0 && this.cyclesSincePoll >= BIN_POLL_CYCLES) this.binPollDue = true;
    }
    return true;
  }

  /** Read the block-update totals copied by encodeSteps(), and pause the cycles if they save too little. */
  private pollBins() {
    const at = this.wantBinPoll;
    if (!at) return;
    this.wantBinPoll = null;
    this.binPollBusy = true;
    const epoch = this.binEpoch;
    this.binPollWait = this.binStaging
      .mapAsync(GPUMapMode.READ)
      .then(() => {
        const later = new Uint32Array(this.binStaging.getMappedRange().slice(0))[BIN_TOTALS];
        this.binStaging.unmap();
        if (epoch !== this.binEpoch) return; // the run was reset meanwhile
        const updates = at.first + later;
        const du = updates - this.binSeen.updates;
        const ds = at.full - this.binSeen.single;
        this.binSeen = { updates, single: at.full };
        if (ds <= 0) return;
        this.binShare = du / ds;
        if (this.cfg.timeBinsAlways || !this.autoBins) return;
        // Cycles shorter than the leaves asked for save less than they will: no pause for them.
        if (at.early) return;
        if (this.binShare > (this.fieldOn ? BIN_SHARE_MAX.field : BIN_SHARE_MAX.hydro)) {
          // Taken up at the next poll (encodeSteps), where it is logged.
          this.pendingBinPause = this.binPauseNext;
          this.binPauseNext = Math.min(BIN_PAUSE_MAX, 2 * this.binPauseNext);
        } else {
          this.binPauseNext = BIN_PAUSE_STEPS;
        }
      })
      .catch(() => {})
      .finally(() => {
        this.binPollBusy = false;
      });
  }

  private get flagReady(): boolean {
    return this.levels > 0 && this.autoRegrid && !this.flagInFlight && !this.wantMap && this.stepsSinceFlag >= REGRID_EVERY;
  }
  /**
   * Every REGRID_EVERY steps, measure the refinement indicator of every leaf. Returns whether a
   * check was encoded: the batch then ends, so the check is read back as soon as it is done, and
   * its re-mesh is applied before the next step (encodeSteps).
   */
  private encodeFlags(enc: GPUCommandEncoder): boolean {
    if (!this.flagReady) return false;
    enc.clearBuffer(this.flags);
    const fp = beginPass(enc);
    // The indicator reads the primitives of the state as it is now, assembled afresh, not those
    // the last step assembled as it started: a step the clock held (a movie's frame, steps behind
    // a check) assembles the state it leaves, and a check after one read other primitives than
    // the unrecorded run's. A re-mesh the check decides then takes its slopes of prolongation
    // from these too (amr/regrid.wgsl), held steps or not.
    this.encodeAssemblyNow(fp);
    fp.setPipeline(this.pFlag);
    fp.setBindGroup(0, this.gFlag);
    this.interior(fp, this.nLeaf);
    // (And, where a setup asks for it, the radiation's: amr/rad_flag.wgsl.)
    if (this.rad && this.cfg.refineRad > 0) this.rad.encodeFlags(fp, this.cur, this.nLeaf, this.cfg.refineRad);
    // (Sinks keep their neighborhood at the finest level.)
    this.particles?.encodeSinkFlags(fp, this.flags);
    fp.end();
    enc.copyBufferToBuffer(this.flags, 0, this.flagStaging, 0, this.cap * 4);
    this.specCheck = null;
    this.checkLagged = this.lagOpen = this.lagMode;
    if (this.spec && this.autoRegrid && !this.lagMode) {
      // Whether its answer will re-mesh, on the GPU at once (amr/flag_hold.wgsl).
      const t = this.adaptWatch();
      const hi = f32Below(this.cfg.refineHi);
      const lo = f32Below(this.cfg.refineLo);
      const u = new ArrayBuffer(16);
      new Float32Array(u, 0, 2).set([hi, lo]);
      new Uint32Array(u, 8, 2).set([t.ref.length, t.nCand]);
      this.device.queue.writeBuffer(this.spec.u, 0, u);
      enc.clearBuffer(this.spec.diff);
      const hp = beginPass(enc);
      hp.setPipeline(this.spec.pCmp);
      hp.setBindGroup(0, this.spec.gCmp);
      if (t.ref.length + t.nCand) hp.dispatchWorkgroups(Math.ceil((t.ref.length + t.nCand) / 64));
      hp.setPipeline(this.spec.pHold);
      hp.setBindGroup(0, this.spec.gHold);
      hp.dispatchWorkgroups(1);
      hp.end();
      this.specCheck = { hi, lo, tables: t };
    }
    this.wantMap = true;
    this.stepsSinceFlag = 0;
    return true;
  }

  /** The primitives (and species fractions) of the state as it is now, ghosts included: for a check and a re-mesh. */
  private encodeAssemblyNow(fp: GPUComputePassEncoder) {
    if (this.mhd) this.mhd.encodeAssembly(fp, this.cur, () => this.flat(fp, this.nLeaf, NG));
    else {
      fp.setPipeline(this.pAssemble);
      fp.setBindGroup(0, this.assembleGroup(this.cur));
      this.flat(fp, this.nAll, NG);
      if (this.speciesGroups) {
        // The species' fractions with ghosts, for their part of the indicator.
        fp.setPipeline(this.pSpecies[0]);
        fp.setBindGroup(0, this.gSpecies[0][this.cur][this.speciesCur]);
        this.flat(fp, this.nLeaf, NG);
      }
    }
  }

  /**
   * Whether refinement checks are pipelined (pipelinedChecks): with one timestep for all, and
   * while per-block timesteps of cycles up to 16 substeps are paused (their poll found them saving
   * too little). A cycle that starts with a pipelined check open runs whole before its re-mesh:
   * 7 single steps and a cycle of 16 carry a feature some 8 cells of its 16-cell buffer. Not
   * while cycles run, nor with cycles of 32, which would carry it 13.
   */
  private get lagMode(): boolean {
    return this.pipelinedChecks && this.levels > 0 && (this.builtBins === 0 || (this.builtBins <= TIME_BINS_AUTO_MOST && !this.binsLive));
  }

  /**
   * Apply the re-mesh of the pipelined check now due, if its answer is in. Returns false if it is
   * still out. The re-mesh takes its slopes from the state as it is now, assembled afresh: the
   * check's own primitives are REGRID_EVERY steps old.
   */
  private takeLagged(enc: GPUCommandEncoder): boolean {
    if (!this.lagOpen) return true;
    if (this.flagInFlight || this.wantMap) return false;
    const answer = this.lagAnswer;
    this.lagAnswer = null;
    this.lagOpen = false;
    answer?.(); // none if its read failed, or the run was reset meanwhile
    if (!this.pending) return true;
    if (!this.mhd) {
      // Submitted now, ahead of the new tree's upload, which the queue writes before anything in
      // `enc`. (A magnetic field's re-mesh assembles its own the same way, applyRegrid.)
      const pre = this.device.createCommandEncoder();
      const fp = beginPass(pre);
      this.encodeAssemblyNow(fp);
      fp.end();
      this.device.queue.submit([pre.finish()]);
    }
    this.applyRegrid(enc);
    if (this.dtStale) {
      enc.clearBuffer(this.redDt.first);
      this.dtStale = false;
    }
    return true;
  }

  /**
   * At the end of a run (runToEnd), the re-mesh of a pipelined check still outstanding, now: the
   * run ends on the mesh its last check decided, as it did when a check's re-mesh came before the
   * next step. Only at the end time, which every way of driving the run stops at alike; a stop
   * part way (the API's `until`, a movie's frame) leaves it to fall due as the run goes on.
   */
  private async settleLagged() {
    if (!this.lagOpen) return;
    if (this.wantMap) this.readFlags();
    if (this.flagWait) await this.flagWait.catch(() => {});
    const enc = this.device.createCommandEncoder();
    this.takeLagged(enc);
    this.device.queue.submit([enc.finish()]);
  }

  /**
   * Steps may be queued behind a refinement check before its answer (encodeSteps' speculate)
   * where BlockTree.adapt reads indicators only as flag_hold.wgsl classes them (no obstacles, no
   * refinement zones) and where a step the clock holds changes nothing at all: none of gravity,
   * point masses, a magnetic field, radiation, implicit pressure, species or burning, whose passes
   * still move on (a potential's solve, a sweep) at dt = 0.
   */
  private get specAllowed(): boolean {
    return this.levels > 0 && !this.cfg.viewOnly && !this.bands && !this.zoneList().length && !this.fieldOn && !this.mhd && !this.rad && !this.prs && !this.burn && this.speciesGroups === 0;
  }

  /** BlockTree.adaptWatch of the mesh as it is, packed for flag_hold.wgsl and uploaded: once a mesh. */
  private adaptWatch(): { ref: Uint32Array; cand: Int32Array; nCand: number } {
    if (this.specTables?.version === this.treeVersion) return this.specTables;
    const w = this.tree.adaptWatch();
    const nface = 2 * this.cfg.ndim;
    const ref = new Uint32Array(w.refine.map((b) => b.slot));
    const cand = new Int32Array(w.merge.length * (1 << this.cfg.ndim) * (1 + nface));
    let o = 0;
    for (const kids of w.merge) {
      for (const { child, next } of kids) {
        cand[o++] = child.slot;
        for (const nb of next) cand[o++] = nb === undefined ? -1 : nb === null ? -2 : nb.slot;
      }
    }
    if (ref.length) this.device.queue.writeBuffer(this.spec!.ref, 0, ref);
    if (cand.length) this.device.queue.writeBuffer(this.spec!.cand, 0, cand);
    this.specTables = { ref, cand, nCand: w.merge.length, version: this.treeVersion };
    return this.specTables;
  }

  /** flag_hold.wgsl's decision, made again from the indicators read back: whether it held the clock. */
  private adaptWould(ind: Float32Array, sc: NonNullable<AmrSim['specCheck']>): boolean {
    const x = (slot: number) => (ind[slot] === 0 ? -1 : ind[slot]);
    for (const slot of sc.tables.ref) if (x(slot) > sc.hi) return true;
    const nch = 1 << this.cfg.ndim;
    const nface = 2 * this.cfg.ndim;
    const c = sc.tables.cand;
    cands: for (let j = 0; j < sc.tables.nCand; j++) {
      for (let k = 0; k < nch; k++) {
        const o = (j * nch + k) * (1 + nface);
        const v = x(c[o]);
        if (v > sc.lo) continue cands;
        if (v < 0) continue;
        for (let f = 0; f < nface; f++) {
          const nb = c[o + 1 + f];
          if (nb !== -1 && (nb === -2 ? 0 : x(nb)) > sc.hi) continue cands;
        }
      }
      return true;
    }
    return false;
  }

  /** Take back the bookkeeping of a step the clock held (held(), and steps behind a check that held it). */
  private takeBack(p: PassRecord) {
    if (p.back) return;
    p.back = true;
    this.stepsSinceFlag = Math.max(0, this.stepsSinceFlag - p.units);
    if (p.paused) this.binPause++;
    if (p.full) {
      // A held cycle: no work done, nor saved (the GPU's totals leave it out: amr/bins_args.wgsl).
      this.cyclesSincePoll = Math.max(0, this.cyclesSincePoll - 1);
      this.binCycles--;
      this.binFirstWork -= p.first;
      this.binFullWork -= p.full;
    }
  }

  /** Whether the edge of an outline passes through a block: some of the block inside, some not. */
  private crossesOutline(b: Block, outline: Outline): boolean {
    const size = (BS * this.dx0) / (1 << b.level) / this.cfg.problem.box; // as a fraction of the box
    const n = 8; // samples every two cells, faces included
    const nz = this.cfg.ndim === 3 ? n : 0;
    let first: boolean | undefined;
    for (let k = 0; k <= nz; k++)
      for (let j = 0; j <= n; j++)
        for (let i = 0; i <= n; i++) {
          const inside = outlineContains(outline, (b.c[0] + i / n) * size, (b.c[1] + j / n) * size, nz ? (b.c[2] + k / n) * size : 0.5);
          if (first === undefined) first = inside;
          else if (inside !== first) return true;
        }
    return false;
  }

  /**
   * Refine the mesh to its finest level along the edge of an outline, so that an obstacle
   * drawn with it gets the sharpest boundary the grid can hold. Each level is its own re-mesh,
   * submitted here.
   */
  private refineOutline(outline: Outline) {
    this.flush();
    for (let level = 0; level < this.levels; level++) {
      const edge = this.tree.leaves().filter((b) => b.level < this.tree.levelLimit && this.crossesOutline(b, outline));
      if (!edge.length) break;
      // A flow can hold the whole block budget (a turbulent shear layer does): the obstacle's
      // edge comes first, so merge blocks elsewhere to make room for it.
      this.makeRoom(edge, this.tree.costToRefine(edge) - this.tree.freeSlots);
      // Refine where the edge passes; merge nothing.
      const want = new Set(edge);
      const ops = this.tree.adapt((b) => (want.has(b) ? 1 : 0), 0.5, -1);
      if (!ops) break;
      this.pending = { ops };
      this.flush();
    }
    this.meshEpoch++;
  }

  /**
   * Free at least `need` slots by merging refined blocks away from `keep`: those whose gas
   * asked least for refinement at the last re-mesh first. Blocks on the surface of an obstacle
   * (indicator 1) are never merged. Submitted here, as its own re-mesh.
   */
  private makeRoom(keep: Block[], need: number) {
    if (need <= 0) return;
    const tree = this.tree;
    // Keep the edge and its face neighbors, so refining the edge does not split them again.
    const near = new Set<Block>();
    for (const b of keep) {
      near.add(b);
      for (let f = 0; f < tree.nface; f++) {
        const nb = tree.neighbor(b, f);
        if (nb.kind !== 'bc') near.add(nb.block);
      }
    }
    const ind = this.lastIndicators;
    const score = (b: Block) => (ind && ind[b.slot] > 0 ? ind[b.slot] : 0);
    const parents = new Set<Block>();
    for (const b of tree.leaves()) if (b.parent) parents.add(b.parent);
    const candidates = [...parents]
      .filter((p) => tree.canCoarsen(p) && p.children!.every((ch) => !near.has(ch) && score(ch) < 0.999 && !(this.bands && this.bands.target(ch) >= ch.level)))
      .map((p) => ({ p, s: Math.max(...p.children!.map(score)) }))
      .sort((a, b) => a.s - b.s);
    const merge = new Set<Block>();
    let freed = 0;
    for (const { p } of candidates) {
      if (freed >= need) break;
      for (const ch of p.children!) merge.add(ch);
      freed += tree.nchild;
    }
    if (!merge.size) return;
    // Merge the chosen parents and nothing else; refine nothing.
    const ops = tree.adapt((b) => (merge.has(b) ? -1 : 1), 2, 0);
    if (!ops) return;
    this.pending = { ops };
    this.flush();
  }

  /** Whether a block reaches into a ball (center and radius in fractions of the box). */
  private touchesBall(b: Block, pos: [number, number, number], r: number): boolean {
    const size = (BS * this.dx0) / (1 << b.level) / this.cfg.problem.box;
    let d2 = 0;
    for (let a = 0; a < this.cfg.ndim; a++) {
      const lo = b.c[a] * size;
      // The nearest point of the block to the center, or to its periodic image.
      const shifts = this.cfg.bcLo[a] === PERIODIC ? [-1, 0, 1] : [0];
      d2 += Math.min(...shifts.map((k) => (Math.min(Math.max(pos[a] + k, lo), lo + size) - pos[a] - k) ** 2));
    }
    return d2 < r * r;
  }

  /** Refine the mesh to its finest level throughout a ball, one level per re-mesh, submitted here. */
  private refineBall(pos: [number, number, number], r: number) {
    this.flush();
    for (let level = 0; level < this.levels; level++) {
      const want = this.tree.leaves().filter((b) => b.level < this.tree.levelLimit && this.touchesBall(b, pos, r));
      if (!want.length) break;
      this.makeRoom(want, this.tree.costToRefine(want) - this.tree.freeSlots);
      const set = new Set(want);
      const ops = this.tree.adapt((b) => (set.has(b) ? 1 : 0), 0.5, -1);
      if (!ops) break;
      this.pending = { ops };
      this.flush();
    }
    this.meshEpoch++;
  }

  /** The refinement indicator of every leaf (by slot) for the current state, read back now. */
  private async measureIndicators(): Promise<Float32Array> {
    // The stepping's own read uses the same staging buffer: let it finish (and be ignored).
    this.meshEpoch++;
    this.wantMap = false;
    if (this.flagWait) await this.flagWait.catch(() => {});
    const enc = this.device.createCommandEncoder();
    enc.clearBuffer(this.flags);
    const pass = beginPass(enc);
    pass.setPipeline(this.pAssemble);
    pass.setBindGroup(0, this.assembleGroup(this.cur));
    this.flat(pass, this.nAll, NG);
    if (this.speciesGroups) {
      // The species' fractions with ghosts, for their part of the indicator.
      pass.setPipeline(this.pSpecies[0]);
      pass.setBindGroup(0, this.gSpecies[0][this.cur][this.speciesCur]);
      this.flat(pass, this.nLeaf, NG);
    }
    pass.setPipeline(this.pFlag);
    pass.setBindGroup(0, this.gFlag);
    this.interior(pass, this.nLeaf);
    if (this.rad && this.cfg.refineRad > 0) this.rad.encodeFlags(pass, this.cur, this.nLeaf, this.cfg.refineRad);
    this.particles?.encodeSinkFlags(pass, this.flags);
    pass.end();
    enc.copyBufferToBuffer(this.flags, 0, this.flagStaging, 0, this.cap * 4);
    this.device.queue.submit([enc.finish()]);
    this.flagInFlight = true;
    const done = this.flagStaging.mapAsync(GPUMapMode.READ).then(() => {
      const ind = new Float32Array(this.flagStaging.getMappedRange().slice(0));
      this.flagStaging.unmap();
      return ind;
    });
    this.flagWait = done.then(
      () => {},
      () => {},
    );
    try {
      return await done;
    } finally {
      this.flagInFlight = false;
      this.stepsSinceFlag = 0;
      this.flagDue = false;
    }
  }

  private submitBrush(op: BrushOp) {
    const enc = this.device.createCommandEncoder();
    this.encodeBrush(enc, op);
    this.device.queue.submit([enc.finish()]);
  }

  /**
   * Place a star: refine all of it to the finest level, write it, then merge the new blocks
   * that the refinement indicator of the gas as placed does not want (never below the mesh as
   * it was), and write it again on whatever was merged.
   */
  async placeStar(op: BrushOp) {
    this.closeCycle();
    if (this.levels === 0) return this.submitBrush(op);
    const tree = this.tree;
    const before = new Set(tree.leaves());
    this.refineBall(op.pos, op.radius);
    this.submitBrush(op);
    let merged = false;
    const between = 0.5 * (this.cfg.refineHi + this.cfg.refineLo);
    for (let level = 0; level < this.levels; level++) {
      const ind = await this.measureIndicators();
      if (tree !== this.tree) return; // the run was reset meanwhile
      // Only blocks the star made are judged, and only for merging: the rest neither refine nor merge.
      const ops = tree.adapt(
        (b) => (before.has(b) ? between : ind[b.slot] === 0 ? -1 : Math.min(ind[b.slot], this.cfg.refineHi)),
        this.cfg.refineHi,
        this.cfg.refineLo,
      );
      if (!ops) break;
      merged = true;
      this.pending = { ops };
      this.flush();
    }
    // Merging averaged the star's profile over the coarser cells: sample it there instead.
    if (merged) this.submitBrush(op);
    this.meshEpoch++;
  }

  /**
   * Apply an editing brush to the leaf cells. Like encodeSteps(), submit before the next call.
   * An obstacle first refines the mesh along its edge, in command buffers of its own, so `enc`
   * must hold nothing that depends on the mesh as it was.
   */
  encodeBrush(enc: GPUCommandEncoder, op: BrushOp) {
    this.closeCycle();
    if (op.kind === 'obstacle' && op.outline && this.levels > 0) this.refineOutline(op.outline);
    // A waiting re-mesh goes first: it replaces the tables this pass reads.
    if (this.pending) this.applyRegrid(enc);
    if (op.kind === 'obstacle' && !this.solids) {
      this.solids = true;
      this.writeParams();
    }
    if (isFieldBrush(op)) {
      if (!this.mhd) return;
      const { op: one, steps } = fieldBrushSteps(op, this.n);
      this.device.queue.writeBuffer(this.brush, 0, packBrush(one));
      const pass = beginPass(enc);
      for (let i = 0; i < steps; i++) {
        this.mhd.encodeFieldBrush(pass, this.cur, (p) => this.interior(p, this.nLeaf));
        this.cur = 1 - this.cur;
      }
      pass.end();
      return;
    }
    this.device.queue.writeBuffer(this.brush, 0, packBrush(op));
    const pass = beginPass(enc);
    pass.setPipeline(this.pBrush);
    pass.setBindGroup(0, this.gBrush[this.cur]);
    this.interior(pass, this.nLeaf);
    // A brush leaves the field as it is: the leaves' faces go along to the brushed state's parity.
    this.mhd?.encodeCommitFaces(pass, 1 - this.cur);
    pass.end();
    this.cur = 1 - this.cur;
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

  private lumpReader?: LumpReader;
  readGasLumps() {
    this.lumpReader ??= new LumpReader(this.device, 'amr/lumps.wgsl');
    const [u1, u2] = this.state[this.cur];
    const n = this.nLeaf;
    return this.lumpReader.read(n, { 0: this.params, 1: u1.createView(), 2: u2.createView(), 30: this.bt, 31: this.listLeaf }, (pass) =>
      pass.dispatchWorkgroups(Math.ceil(n / 64)),
    );
  }

  addMass(m: Parameters<Simulation['addMass']>[0]): boolean {
    if (this.nMasses >= MAX_MASSES) return false;
    this.device.queue.writeBuffer(this.bh, 4 * MASS_HEADER + 4 * MASS_STRIDE * this.nMasses, packMasses([completeMass(m, this.dx0)]), MASS_HEADER, MASS_STRIDE);
    this.nMasses++;
    this.writeParams();
    this.refreshPotential();
    return true;
  }

  get massCount(): number {
    return this.nMasses;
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
    this.refreshPotential();
  }

  /**
   * The cell size the preset's point masses are sized by (their default softening and sink
   * radius): the finest level's where the mesh is kept fully refined around them, otherwise
   * the coarsest level's, which is all they can count on.
   */
  get massDx(): number {
    return this.cfg.problem.refineMasses ? this.dx0 / (1 << this.levels) : this.dx0;
  }

  async probe(f: [number, number, number], opts?: { stencil?: boolean }): Promise<CellProbe | null> {
    this.closeCycle();
    this.flush();
    const three = this.cfg.ndim === 3;
    const axes = three ? 3 : 2;
    for (const b of this.tree.leaves()) {
      // Cells across the computed box at this level (half along a halved axis: f is a fraction of it).
      const h = this.halvedAxes();
      const index = f.slice(0, axes).map((x, a) => {
        const across = (this.n0 << b.level) >> (h[a] ? 1 : 0);
        return Math.min(across - 1, Math.max(0, Math.floor(x * across)));
      });
      if (!index.every((i, a) => Math.floor(i / BS) === b.c[a])) continue;
      const o = this.origin(b.slot);
      const at = [o[0] + index[0] - b.c[0] * BS, o[1] + index[1] - b.c[1] * BS, three ? o[2] + index[2] - b.c[2] * BS : o[2]] as [number, number, number];
      const tree = this.tree;
      const dx = this.dx0 / (1 << b.level);
      const lo = domainLo(this.cfg);
      const pos = [0, 1, 2].map((a) => (a < axes ? (index[a] + 0.5) * dx + lo[a] : 0)) as [number, number, number];
      const block = () => (tree === this.tree ? { level: b.level, coords: b.c.slice(0, axes), slot: b.slot, indicator: this.indicatorOf.get(b) ?? null } : undefined);
      if (this.cfg.viewBaked && this.bakedTex) {
        // One field held: no state, only the field shown and the density, in slots of BS cells
        // without ghosts (amr/grid.wgsl bk_texel).
        const a = this.slotsPerSide;
        const s = [b.slot % a, Math.floor(b.slot / a) % a, Math.floor(b.slot / (a * a))];
        const l = index.map((i, k) => i - b.c[k] * BS);
        const bk = (three ? [s[0] * BS + l[0], s[1] * BS + l[1], s[2] * BS + l[2]] : [s[0] * BS + l[0], s[1] * BS + l[1], s[2]]) as [number, number, number];
        const [v] = await readTexels(this.device, [this.bakedTex], bk);
        return { pos, index, dx, u1: [v[1], 0, 0, 0], u2: [0, 0, 0, 0], held: { value: v[0], rho: v[1] }, block: block() };
      }
      // (A stored metric, where one evolves on blocks beside the gas: laid out as the state is.)
      const sm = this.storedMetric && this.together ? this.storedMetric : null;
      const [u1, u2, ...mt] = await readTexels(this.device, [...this.state[this.cur], ...(sm ? sm.fields : [])], at);
      // The neighbors within the block: its ghosts may be from before the last step.
      const stencil = opts?.stencil
        ? await readStencil(this.device, this.state[this.cur], at, o, [o[0] + BS - 1, o[1] + BS - 1, three ? o[2] + BS - 1 : o[2]], {
            gfield: this.gfield, heat: this.heat, rad: this.rad?.R[this.rad.cur], faces: this.mhd?.faces[this.cur],
            species: this.speciesGroups > 0 ? { texture: this.species[this.speciesCur], count: this.cfg.problem.species?.length ?? 0, offset: (g) => speciesGroupOffset(g, this.speciesDepth) } : null,
            bh: this.bh, metric: sm?.targets,
          })
        : undefined;
      if (stencil && this.cfg.problem.damping) {
        this.dampProbe ??= DampProbe.create(this.device, hydroSlots(this.cfg), this.params, this.clock);
        stencil.damp = await (await this.dampProbe).at(pos, dx);
      }
      // A metric that evolves beside the gas: its own fields about the cell, on its own blocks.
      const mp = this.cfg.metric?.pos ?? [0, 0, 0];
      const about = stencil && this.together ? await this.together.metric.about([pos[0] - mp[0], pos[1] - mp[1], pos[2] - mp[2]]) : null;
      return {
        pos, index, dx, u1: [...u1], u2: [...u2], stencil,
        ...(mt.length === 3 ? { metric: storedAt(mt[0], mt[1], mt[2]) } : {}),
        ...(about ? { spacetime: about } : {}),
        // A block that has been split or merged since the read would show another's state.
        block: block(),
      };
    }
    return null;
  }

  setTracerFixed(index: number, fixed: boolean, withGas = false) {
    this.flush();
    if (index >= 0 && index < this.nMasses) writeTracerFixed(this.device, this.bh, index, fixed, withGas);
  }

  retuneMasses() {
    writeMassRadii(this.device, this.bh, this.cfg, this.massDx, this.nOwnMasses);
    this.refreshPotential();
  }

  massChanged(mass: number) {
    this.rhoMean = mass / this.cfg.problem.box ** this.cfg.ndim;
    this.writeParams();
    this.refreshPotential();
  }

  /** Call after submitting an encoder that encodeSteps() wrote to. */
  burnSwitch(): number | null {
    return this.burn?.triggered?.() ?? null;
  }

  submitted() {
    if (this.diagEncoded) {
      this.diagEncoded = false;
      const go = this.diagAtClose;
      this.diagAtClose = null;
      go?.();
    }
    this.packs.submitted();
    this.burn?.poll?.();
    this.pollBins();
    this.readAsks();
    this.readFlags();
  }

  /** Read the asks of the cycles just submitted (binAsk). */
  private readAsks() {
    for (const a of this.binAskCopied) {
      a.wait = a.buf
        .mapAsync(GPUMapMode.READ)
        .then(() => {
          a.value = new Uint32Array(a.buf.getMappedRange())[0];
          a.buf.unmap();
        })
        .catch(() => {
          a.value = this.builtBins; // destroyed with the run, or lost: as cycles were before asks
        })
        .finally(() => a.buf.destroy());
    }
    this.binAskCopied = [];
  }

  /** Forget the cycles' asks (a reset, or bins built anew): cycles start again at one bin. */
  private forgetAsks() {
    this.binK = 1;
    this.binAsk.clear(); // (buffers still mapping are destroyed once read)
    for (const a of this.binAskCopied) a.buf.destroy();
    this.binAskCopied = [];
    this.binAskWait = null;
    this.binPolledTo = 0;
  }

  /**
   * The length of the cycle about to start, from the ask of the cycle BIN_ASK_LAG before it.
   * False if that answer is not back yet: the batch ends there, and the caller waits for it.
   */
  private takeAsk(): boolean {
    const c = this.binCycles;
    if (c <= BIN_ASK_LAG) {
      this.binK = 1;
      return true;
    }
    const a = this.binAsk.get(c - BIN_ASK_LAG);
    if (!a) return true; // (asked before a reset of the counts: as it stands)
    if (a.value === null) {
      this.binAskWait = a.wait;
      return false;
    }
    this.binAskWait = null;
    this.binK = Math.max(1, Math.min(this.builtBins, a.value));
    for (const k of this.binAsk.keys()) if (k < c - 2 * BIN_ASK_LAG) this.binAsk.delete(k);
    return true;
  }

  /** Read back the refinement check just submitted, if any, and decide its re-mesh. */
  private readFlags() {
    if (!this.wantMap) return;
    this.wantMap = false;
    this.flagInFlight = true;
    const tree = this.tree;
    const epoch = this.meshEpoch;
    const sc = this.specCheck;
    this.specCheck = null;
    this.specLive = !!sc;
    const lagged = this.checkLagged;
    this.flagWait = this.flagStaging
      .mapAsync(GPUMapMode.READ)
      .then(() => {
        const ind = new Float32Array(this.flagStaging.getMappedRange().slice(0));
        this.flagStaging.unmap();
        // What flag_hold.wgsl decided, decided again: whether the clock is held, and so the
        // steps queued behind the check did nothing.
        const held = !!sc && this.adaptWould(ind, sc);
        if (held) {
          this.specRelease = true;
          if (tree === this.tree) for (const p of this.specPasses) this.takeBack(p);
          // A cycle begun behind it and not yet ended did nothing either: dropped (openCycle).
          if (tree === this.tree && this.openCycle?.behind) this.dropCycle();
        }
        this.specPasses = [];
        const decide = () => {
          if (tree !== this.tree || epoch !== this.meshEpoch) return; // the run was reset, or re-meshed by hand, meanwhile
          this.lastIndicators = ind;
          const leaves = tree.leaves();
          for (const b of leaves) this.indicatorOf.set(b, ind[b.slot]);
          if (!this.autoRegrid) return; // a check already in flight when a replay took over
          // Exactly 0: no gas in the block, only the inside of an obstacle (see amr/flag.wgsl).
          const indicator = (b: Block) => this.withBodies(b, ind[b.slot] === 0 ? -1 : ind[b.slot]);
          const ops = tree.adapt(indicator, this.cfg.refineHi, this.cfg.refineLo, this.tier);
          if (ops) this.pending = { ops, steps: tree.lastSteps };
          if (ops && sc && !held) console.error('amr: a refinement check re-meshed that flag_hold.wgsl let the steps behind it go on past');
        };
        // A pipelined check: decided when its re-mesh falls due (takeLagged), so the tree stays
        // the mesh the GPU steps on until then.
        if (lagged) this.lagAnswer = decide;
        else decide();
      })
      .finally(() => {
        this.flagInFlight = false;
        this.specLive = false;
      });
  }

  /**
   * Re-mesh now, taking the steps a refinement check's re-mesh took (BlockTree.lastSteps). For a
   * replay (ui/session.ts), with autoRegrid off: now, so that it keeps its place among the other
   * edits logged at the same step.
   */
  replayRegrid(steps: AdaptStep[]) {
    this.applyNow(this.tree.replayAdapt(steps));
  }

  /**
   * Pause the cycles of per-block timesteps for `pause` single steps, as a live run's read-back
   * of their saving decided (onBins). For a replay, with autoBins off: now, at the step logged.
   */
  replayBins(pause: number) {
    this.binPause = pause;
    this.pendingBinPause = null;
  }

  /**
   * Re-mesh now, as a refinement check with these indicators (one per leaf, in the order
   * BlockTree.leaves() lists them) would: a replay of a log of the first version, which kept the
   * indicators rather than the steps.
   */
  forceRegrid(indicators: Float32Array) {
    const leaves = this.tree.leaves();
    if (leaves.length !== indicators.length) throw new Error(`the mesh has ${leaves.length} leaves where the log's re-mesh had ${indicators.length}: the replay has gone another way`);
    const at = new Map(leaves.map((b, i) => [b, indicators[i]]));
    for (const b of leaves) this.indicatorOf.set(b, at.get(b)!);
    this.applyNow(this.tree.adapt((b) => this.withBodies(b, at.get(b) === 0 ? -1 : at.get(b)!), this.cfg.refineHi, this.cfg.refineLo, this.tier));
  }

  /** A block's refinement indicator with what the obstacles near it ask for (amr/bodies.ts). */
  private withBodies(b: Block, raw: number): number {
    return this.bands ? this.bands.indicator(b, raw, this.cfg.refineHi, this.cfg.refineLo, this.tree.levelLimit) : raw;
  }

  /** Apply a re-mesh the tree has just taken, now (after any re-mesh by hand that waits). */
  private applyNow(ops: RegridOp[] | null) {
    if (!ops) return;
    if (this.pending) {
      // A re-mesh by hand that waits (a star's, an obstacle's) goes first, as it would have.
      const first = this.device.createCommandEncoder();
      this.applyRegrid(first);
      this.device.queue.submit([first.finish()]);
    }
    this.pending = { ops, steps: this.tree.lastSteps };
    const enc = this.device.createCommandEncoder();
    this.applyRegrid(enc);
    this.device.queue.submit([enc.finish()]);
  }

  /** A star (cfg.metric.together): the metric on blocks of its own, evolved beside the gas (gr/coupled.ts). */
  together?: GasAndMetricBlocks;
  /** The metric a lensed volume view bends its rays through: the star's, resampled from its blocks (Simulation.lensSource). */
  lensSource(): LensSource | null {
    const g = this.together;
    const c = this.cfg;
    if (!g || c.ndim !== 3 || c.symmetry.some((s) => s)) return null;
    const side = c.problem.box;
    if (Math.abs(domainSide(c, 1) - side) > 1e-9 * side || Math.abs(domainSide(c, 2) - side) > 1e-9 * side) return null;
    const lo = domainLo(c);
    const pos = c.metric?.pos ?? [0, 0, 0];
    return {
      version: g.steps + 1e-3 * g.remeshes,
      fill: (out, n, at) => {
        const { first, cell } = lensCells([lo[0] - pos[0], lo[1] - pos[1], lo[2] - pos[2]], side, n, at);
        return g.metric.lens(out, first, cell, [n, n, n]);
      },
    };
  }
  private togetherInside = false;
  private togetherTallies: { ham: number; mom: number; lapseMin: number; finite: boolean; ham0: number; horizon: { mass: number; shape: Float64Array; center: [number, number, number] } | null; horizonAt: number; guess: Float64Array | null } =
    { ham: NaN, mom: NaN, lapseMin: NaN, finite: true, ham0: NaN, horizon: null, horizonAt: -Infinity, guess: null };
  /** The horizon of a collapsed star, to draw (as MetricRun's). */
  get starHorizon(): { center: [number, number, number]; shape: Float64Array; mass: number; spin: number; common: boolean } | null {
    const h = this.togetherTallies.horizon;
    return h ? { center: h.center, shape: h.shape, mass: h.mass, spin: 0, common: false } : null;
  }
  /**
   * Several stars (together.track): where the lapse is least, once it has collapsed (read with
   * the tallies, from the metric the gas's leaves hold). Until then nowhere: the dense gas
   * keeps both meshes fine where the stars are.
   */
  private holeAt: [number, number, number] | null = null;
  private async leastLapseAt(): Promise<[number, number, number]> {
    this.flush();
    const leaves = this.tree.leaves();
    const a = await this.readBoxes(this.storedMetric!.fields[0], leaves, 4);
    let best = Infinity, at = 0;
    for (let q = 0; q < a.length; q += 4) if (a[q] < best) { best = a[q]; at = q / 4; }
    const cell = BS ** 3;
    const b = leaves[Math.floor(at / cell)];
    const i = at % cell;
    const ijk = [i % BS, Math.floor(i / BS) % BS, Math.floor(i / (BS * BS))];
    const dx = this.meshTables.dx0 / 2 ** b.level;
    const lo = domainLo(this.cfg);
    const pos = this.cfg.metric?.pos ?? [0, 0, 0];
    return [0, 1, 2].map((k) => lo[k] - pos[k] + (b.c[k] * BS + ijk[k] + 0.5) * dx) as [number, number, number];
  }
  /** Where the star is now, from the metric's center: it moves as it started. */
  private starAt(): [number, number, number] {
    if (this.cfg.metric?.together?.track) return this.holeAt ?? [NaN, NaN, NaN];
    const v = this.cfg.metric?.together?.velocity ?? [0, 0, 0];
    const t = this.together?.t ?? 0;
    return [v[0] * t, v[1] * t, v[2] * t];
  }
  private async pairMetric(): Promise<void> {
    const cfg = this.cfg;
    const tg = cfg.metric?.together;
    if (!tg) return;
    await this.compiled;
    await this.settled;
    this.flush();
    const { roots, dx0 } = this.meshTables;
    const lo = domainLo(cfg);
    const pos = cfg.metric?.pos ?? [0, 0, 0];
    const origin: [number, number, number] = [lo[0] - pos[0], lo[1] - pos[1], lo[2] - pos[2]];
    // The metric stays at its finest over where the star is, whatever the gas's blocks: once the
    // gas has fallen into a black hole its blocks coarsen, and the hole is what needs the cells.
    const also = tg.keep ? (l: number, x: number, y: number, z: number) => ball(this.starAt(), tg.keep!, this.levels, dx0, origin)(l, x, y, z) : undefined;
    // From a saved state (saveTogether): the metric's mesh as it was, its fields and the gas's leaves as they were.
    const saved = cfg.restart ? this.savedTogether() : null;
    const mesh = saved ? saved.mesh : meshForGas(this.tree, roots, this.levels, also);
    const metric = await MetricBlocks.create(this.device, {
      dx0, origin, edges: ['outgoing', 'outgoing', 'outgoing', 'outgoing', 'outgoing', 'outgoing'],
      capacity: Math.max(64, 4 * mesh.leaves.length), matter: true,
    }, mesh);
    if (!saved) metric.set(tg.data);
    else this.loadTogether(metric, saved);
    this.together = await GasAndMetricBlocks.create(this, metric, fixedStep(cfg)!, tg.gamma, this.levels, also);
    if (saved) this.together.resume(saved.steps, saved.t);
  }
  /**
   * A star's run to go on from (Snapshot.spacetime, in the black holes' layout so that files
   * hold it the same way): the metric's leaves and their fields, then the gas's conserved
   * state leaf by leaf as the atlas holds it, packed into blocks of the metric's size
   * (level -1), the gas's leaves listed in `info`.
   */
  async saveTogether(): Promise<SnapshotSpacetime> {
    const g = this.together!;
    const ml = g.metric.mesh.leaves;
    const mf = await g.metric.read();
    const per = mf.length / ml.length;
    const { u1, u2 } = await this.readLeaves();
    const leaves = this.tree.leaves();
    const cell = BS ** 3;
    const pack = Math.floor(per / (8 * cell));
    const ng = Math.ceil(leaves.length / pack);
    const fields = new Float32Array((ml.length + ng) * per);
    fields.set(mf, 0);
    leaves.forEach((_, q) => {
      const to = (ml.length + Math.floor(q / pack)) * per + (q % pack) * 8 * cell;
      fields.set(u1.subarray(4 * cell * q, 4 * cell * (q + 1)), to);
      fields.set(u2.subarray(4 * cell * q, 4 * cell * (q + 1)), to + 4 * cell);
    });
    const levels = new Int32Array(ml.length + ng).fill(-1);
    const locations = new Int32Array(3 * (ml.length + ng));
    ml.forEach((l, b) => {
      levels[b] = l.level;
      locations.set([l.x, l.y, l.z], 3 * b);
    });
    return { levels, locations, perBlock: per, fields, info: { kind: 'star-blocks', metricBlocks: ml.length, gas: leaves.map((b) => [b.level, b.c[0], b.c[1], b.c[2]]), steps: g.steps, t: g.t } };
  }
  /** The saved state a run goes on from (cfg.restart, saveTogether): the metric's mesh as it was, and where each of its leaves is in the file. */
  private savedTogether(): { from: SnapshotSpacetime; mesh: MetricMesh; at: Map<string, number>; gas: number[][]; blocks: number; steps: number; t: number } {
    const from = this.cfg.restart?.spacetime;
    const info = from?.info as { kind?: string; metricBlocks?: number; gas?: number[][]; steps?: number; t?: number } | undefined;
    if (!from || info?.kind !== 'star-blocks' || !info.gas || !info.metricBlocks) throw new Error('This saved state does not hold the metric of its star (it was written before that was kept): the run cannot go on from it');
    const blocks = info.metricBlocks;
    if (from.perBlock * blocks > from.fields.length) throw new Error('The saved state\u2019s metric is cut short');
    const key = (l: number, x: number, y: number, z: number) => `${l},${x},${y},${z}`;
    const at = new Map<string, number>();
    const split = new Set<string>();
    for (let b = 0; b < blocks; b++) {
      let [l, x, y, z] = [from.levels[b], from.locations[3 * b], from.locations[3 * b + 1], from.locations[3 * b + 2]];
      at.set(key(l, x, y, z), b);
      while (l > 0) split.add(key(--l, (x >>= 1), (y >>= 1), (z >>= 1)));
    }
    const roots = this.meshTables.roots;
    const mesh = buildMesh([roots, roots, roots], this.levels, (l, x, y, z) => split.has(key(l, x, y, z)));
    if (mesh.leaves.length !== blocks || mesh.leaves.some((l) => !at.has(key(l.level, l.x, l.y, l.z)))) throw new Error('The saved state\u2019s metric is not on a mesh this run can hold');
    return { from, mesh, at, gas: info.gas, blocks, steps: info.steps ?? 0, t: info.t ?? 0 };
  }
  /**
   * The saved fields onto `metric` (on the saved mesh), and the gas's leaves written over what
   * the file's primitives gave (single-precision primitives turned back into a state would not
   * be the same run).
   */
  private loadTogether(metric: MetricBlocks, saved: ReturnType<AmrSim['savedTogether']>): void {
    const key = (l: number, x: number, y: number, z: number) => `${l},${x},${y},${z}`;
    const { from } = saved;
    metric.load(from.fields, (l) => saved.at.get(key(l.level, l.x, l.y, l.z))!);
    const cell = BS ** 3;
    const pack = Math.floor(from.perBlock / (8 * cell));
    const at = new Map(saved.gas.map((g, q) => [key(g[0], g[1], g[2], g[3]), q] as const));
    this.flush();
    for (const b of this.tree.leaves()) {
      const q = at.get(key(b.level, b.c[0], b.c[1], b.c[2]));
      if (q === undefined) throw new Error('The saved state\u2019s gas is not on the mesh the file gives');
      const o = (saved.blocks + Math.floor(q / pack)) * from.perBlock + (q % pack) * 8 * cell;
      for (let u = 0; u < 2; u++) {
        this.device.queue.writeTexture({ texture: this.state[this.cur][u], origin: this.origin(b.slot) }, from.fields.subarray(o + 4 * cell * u, o + 4 * cell * (u + 1)) as Float32Array<ArrayBuffer>, { bytesPerRow: 16 * BS, rowsPerImage: BS }, [BS, BS, BS]);
      }
    }
  }
  /** As Sim.stepTogether: steps of the gas with the metric, submitted here, to the end time, a stop or a movie's frame. */
  private stepTogether(count: number): number {
    const g = this.together!;
    const c = this.cfg;
    if (this.stepsResume()) return 0;
    this.togetherInside = true;
    try {
      const stop = Math.min(c.tEnd, c.tStop ?? Infinity);
      const left = stop - g.t;
      const toFrame = c.tFrame === undefined ? Infinity : Math.max(0, Math.ceil((c.tFrame - g.t) / g.dt - 0.5));
      const whole = Math.min(count, Math.floor(left / g.dt + 1e-6), toFrame, this.togetherTallies.finite ? Infinity : 0);
      let taken = 0;
      if (whole > 0) {
        while (taken < whole && g.stepNow()) taken++;
        return taken;
      }
      if (toFrame > 0 && this.togetherTallies.finite && left > 1e-6 * Math.abs(stop)) return g.stepNow(left) ? 1 : 0;
      // (Held: the clock then reads dt = 0.)
      return this.step(1);
    } finally {
      this.togetherInside = false;
    }
  }
  /** The metric's tallies, read now. */
  private async readTogether(): Promise<void> {
    const g = this.together!;
    const m = this.togetherTallies;
    const n = await g.metric.norms();
    if (this.destroyed || g !== this.together) return;
    m.ham = n.ham;
    m.mom = n.mom;
    m.lapseMin = n.alphaMin;
    m.finite = n.finite;
    if (g.steps === 0 || !(m.ham0 > 0)) m.ham0 = n.ham;
    // A horizon, looked for once the lapse has collapsed, every 0.5 of time, about where the star is.
    if (n.finite && n.alphaMin < 0.15 && Math.abs(g.t - m.horizonAt) >= 0.5) {
      m.horizonAt = g.t;
      const h = g.metric.dxFinest;
      if (this.cfg.metric?.together?.track) {
        // The center is kept while the least lapse is within two cells of it, or half the
        // horizon's radius once there is one: the least lapse is read off the gas's cells, which
        // coarsen over a hole, and a surface is about its center. Moved, the last surface is no start.
        const at = await this.leastLapseAt();
        if (this.destroyed || g !== this.together) return;
        const near = Math.max(2 * h, m.horizon ? (0.5 * m.horizon.shape[0]) / Math.sqrt(4 * Math.PI) : 0);
        if (!this.holeAt || Math.hypot(at[0] - this.holeAt[0], at[1] - this.holeAt[1], at[2] - this.holeAt[2]) > near) {
          this.holeAt = at;
          m.guess = null;
        }
      }
      const center = this.starAt();
      const reach = 0.2 * this.cfg.problem.box;
      let hz = await findHorizon(g.metric, center, 1.5 * h, reach, h, 40, 6, 12, m.guess ? { guess: m.guess } : {});
      if (!hz.converged && m.guess) hz = await findHorizon(g.metric, center, 1.5 * h, reach, h, 40, 6, 12);
      if (this.destroyed || g !== this.together) return;
      const pos = this.cfg.metric?.pos ?? [0, 0, 0];
      // (Several stars: only a surface converged on. Two stars just met are far from round, and the look along radii alone misjudges the area.)
      const ok = hz.found > 0.5 && hz.mass > 0 && (hz.converged || !this.cfg.metric?.together?.track);
      m.guess = hz.converged && hz.shape ? hz.shape : null;
      m.horizon = ok ? { mass: hz.mass, shape: hz.shape ?? new Float64Array([hz.radius * Math.sqrt(4 * Math.PI)]), center: [pos[0] + center[0], pos[1] + center[1], pos[2] + center[2]] } : null;
    }
  }

  stepsResume(): Promise<void> | null {
    if (this.compiling) return this.compiled.catch(() => {});
    const waits: Promise<void>[] = [];
    // (A pipelined check holds nothing up until its re-mesh falls due.)
    const lagFree = this.lagOpen && this.checkLagged && this.stepsSinceFlag < REGRID_EVERY;
    if (this.flagInFlight && this.flagWait && !lagFree) waits.push(this.flagWait.catch(() => {}));
    if (this.binPollBusy && this.binPollWait) waits.push(this.binPollWait);
    if (this.binAskWait) waits.push(this.binAskWait);
    return waits.length ? Promise.all(waits).then(() => {}) : null;
  }

  /**
   * Bring the GPU's mesh up to date with the tree. The tree is adapted as soon as indicators
   * arrive, but the GPU tables only change at the start of the next batch of steps; anything
   * that interprets GPU data through the tree must call this first.
   */
  flush() {
    if (!this.pending) return;
    const enc = this.device.createCommandEncoder();
    this.applyRegrid(enc);
    this.device.queue.submit([enc.finish()]);
  }

  step(count = 1): number {
    const enc = this.device.createCommandEncoder();
    const n = this.encodeSteps(enc, count);
    this.device.queue.submit([enc.finish()]);
    this.submitted();
    return n;
  }

  /** Take exactly `count` steps, re-meshing as it goes (tests). */
  async advance(count: number) {
    this.closeCycle();
    if (this.cfg.viewOnly) throw new Error(VIEW_ONLY_REFUSAL);
    await this.compiled;
    await this.settled;
    let left = count;
    while (left > 0) {
      left -= this.step(Math.min(left, REGRID_EVERY));
      await this.stepsResume();
    }
  }

  async readDiagnostics(): Promise<Diagnostics | null> {
    if (this.stagingBusy) return null;
    this.stagingBusy = true;
    if (this.openCycle) {
      // Mid-cycle the blocks stand at different times: read where the cycle ends (cycleDone).
      await new Promise<void>((resolve) => (this.diagAtClose = resolve));
    } else {
      const enc = this.device.createCommandEncoder();
      this.encodeDiagRead(enc);
      this.device.queue.submit([enc.finish()]);
    }
    return this.finishDiagRead();
  }

  /** The diagnostics' reduction of the state as it stands, and the Layzer-Irvine integral's step or start from it. */
  private encodeLayzerIrvine(enc: GPUCommandEncoder) {
    const pass = beginPass(enc);
    this.redDiag.encode(pass, this.cur);
    this.li!.encode(pass);
    pass.end();
  }

  /** Whether the last diagnostics read copied the Layzer-Irvine integral (encodeDiagRead). */
  private liRead = false;

  /** The diagnostics' reductions and the clock, copied into the staging buffer. */
  private encodeDiagRead(enc: GPUCommandEncoder) {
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

  /** The diagnostics from the staging buffer, once encodeDiagRead()'s copies are submitted. */
  private async finishDiagRead(): Promise<Diagnostics | null> {
    try {
      await this.staging.mapAsync(GPUMapMode.READ);
      const a = new Float32Array(this.staging.getMappedRange().slice(0));
      this.staging.unmap();
      const diag = withForces(diagnosticsFrom(a, this.hasMasses ? this.nMasses : 0), a, this.cfg);
      if (this.cfg.relativity === 'general') diag.hole = { mdot: a[CLOCK_FLOATS + 25], flux: 0, phi: 0, edot: a[CLOCK_FLOATS + 26], ldot: a[CLOCK_FLOATS + 27] };
      if (cosmologyOf(this.cfg)) this.lastScale = withScale(diag, a).scale;
      if (this.liRead) withLayzerIrvine(diag, a.subarray(LI_FLOAT));
      if (diag.steps === 0 && diag.dt === 0) diag.dt = await this.previewDt();
      // A magnetic field: its diagnostics, and its energy taken out of the reduction's internal
      // energy (E - KE there includes B^2 / 2).
      if (this.mhd && !this.destroyed) {
        diag.magnetic = await this.mhd.diagnostics(this.cur);
        // (With relativity: as the uniform grid's, sim.ts.)
        if (diag.magnetic.hole) diag.hole = diag.magnetic.hole;
        const rel = diag.magnetic.rel;
        if (rel) {
          diag.maxMach = rel.wMax;
          diag.floored = rel.floored;
        } else diag.eInt -= diag.magnetic.eMag;
      }
      if (this.rad && !this.destroyed) diag.radiation = (await this.rad.diagnostics(this.cur)) ?? undefined;
      if (this.particles && !this.destroyed && !this.particles.empty) diag.particles = (await this.particles.readTotals()) ?? undefined;
      const out = unfoldDiagnostics(diag, this.cfg.symmetry);
      if (this.together && !this.destroyed) {
        await this.readTogether();
        const m = this.togetherTallies;
        const h = this.starHorizon;
        out.spacetime = {
          t: this.together.t, steps: this.together.steps, blocks: this.together.metric.mesh.leaves.length, capacity: this.together.metric.capacity, finestCell: this.together.metric.dxFinest, ham: m.ham, mom: m.mom, lapseMin: m.lapseMin, finite: m.finite, holes: [],
          horizons: h ? [{ center: h.center, mass: h.mass, spin: NaN, common: false }] : [], mergedAt: null, waveRadius: NaN, psi4: NaN, psi4Re: NaN, psi4Im: NaN, radiated: NaN, mass: NaN, full: false, secondsPerM: 0,
        };
      }
      return out;
    } finally {
      this.stagingBusy = false;
    }
  }

  /**
   * The timestep the next step will take, before any has been: the clock holds a step's dt only
   * once the step starts, so a run loaded paused would show 0. The step's own timestep passes
   * (assembly, reduction, clock) run on a copy of the clock; what the assembly rewrites is
   * rebuilt by every step anyway. With per-block timesteps this is the smallest step, the one
   * the fastest blocks take. Called with the staging buffer held.
   */
  /**
   * Set by destroy(). A readback that was waiting when the run was replaced must not then
   * encode work on its destroyed textures (previewDt and the magnetic diagnostics, after
   * readDiagnostics' map).
   */
  private destroyed = false;

  private async previewDt(): Promise<number> {
    if (this.destroyed) return 0;
    // A re-mesh waiting to be applied, or a star being settled: the next step will tell.
    if (this.settling || this.pending) return 0;
    const enc = this.device.createCommandEncoder();
    if (this.dtStale) {
      // As encodeSteps does: drop timestep records of workgroups the block list no longer covers.
      enc.clearBuffer(this.redDt.first);
      this.dtStale = false;
    }
    enc.copyBufferToBuffer(this.clock, 0, this.clockPreview, 0, CLOCK_BYTES);
    const pass = beginPass(enc);
    if (this.mhd) {
      // A magnetic field: its own assembly measures the rates, with the fast magnetosonic speed.
      this.mhd.encodeAssembly(pass, this.cur, () => this.flat(pass, this.nLeaf, NG));
    } else {
      this.rad?.encodeAssemble(pass, this.cur, this.nLeaf);
      pass.setPipeline(this.pAssemble);
      pass.setBindGroup(0, this.assembleGroup(this.cur));
      this.flat(pass, this.nAll, NG);
    }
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

  async diagnostics(): Promise<Diagnostics> {
    for (;;) {
      const d = await this.readDiagnostics();
      if (d) return d;
      await new Promise((r) => setTimeout(r, 1));
    }
  }

  /** Step until the clock reaches cfg.tEnd, re-meshing as it goes. Returns the steps taken. */
  async runToEnd(_batch = 16, maxSteps = 1e6): Promise<number> {
    this.closeCycle();
    if (this.cfg.viewOnly) throw new Error(VIEW_ONLY_REFUSAL);
    if (!Number.isFinite(this.cfg.tEnd)) throw new Error('runToEnd needs a finite tEnd');
    await this.compiled;
    await this.settled;
    const buf = this.device.createBuffer({ size: CLOCK_BYTES, usage: GPUBufferUsage.COPY_DST | GPUBufferUsage.MAP_READ });
    try {
      for (;;) {
        const enc = this.device.createCommandEncoder();
        this.encodeSteps(enc, this.levels > 0 ? REGRID_EVERY : 16);
        enc.copyBufferToBuffer(this.clock, 0, buf, 0, CLOCK_BYTES);
        this.device.queue.submit([enc.finish()]);
        this.submitted();
        await buf.mapAsync(GPUMapMode.READ);
        const c = new Float32Array(buf.getMappedRange().slice(0));
        buf.unmap();
        await this.stepsResume();
        const [dt, t] = c;
        const steps = c[3];
        if (!(dt === dt) || !(t === t)) throw new Error(`clock is NaN after ${steps} steps`);
        if (dt === 0 && t > 0) {
          await this.settleLagged();
          return steps;
        }
        if (steps > maxSteps) throw new Error(`no convergence to tEnd after ${steps} steps (t = ${t})`);
      }
    } finally {
      buf.destroy();
    }
  }

  // ---------------------------------------------------------------- display and inspection

  /** Display volume: the finest resolution, capped so it stays a reasonable texture. */
  get displayDims(): [number, number, number] {
    const nd = Math.min(this.n, this.cfg.ndim < 3 ? 2048 : 256);
    // Half along a halved axis of a rectangular grid (src/domain.ts gridDims).
    const h = this.halvedAxes();
    return [h[0] ? nd / 2 : nd, this.cfg.ndim === 1 ? 1 : h[1] ? nd / 2 : nd, this.cfg.ndim < 3 ? 1 : h[2] ? nd / 2 : nd];
  }
  /** The mirrored axes halved on a rectangular grid (src/domain.ts gridDims). */
  halvedAxes(): boolean[] {
    const gd = gridDims(this.cfg);
    return [0, 1, 2].map((a) => gd[a] * 2 === this.cfg.n);
  }
  static readonly fieldShader = 'amr/field.wgsl';
  readonly fieldShader = AmrSim.fieldShader;
  get clockBuffer(): GPUBuffer {
    return this.clock;
  }
  displayAtlas(): DisplayAtlas | null {
    if (this.cfg.ndim !== 3) return null;
    return { side: this.slotsPerSide * PAD, slotsPerSide: this.slotsPerSide, roots: this.n0 / BS, halved: this.halvedAxes().reduce((m, h, a) => m | (h ? 1 << a : 0), 0), levels: this.levels, idx: this.idx, list: this.listLeaf, leaves: this.nLeaf };
  }
  get radCur(): number {
    return this.rad?.cur ?? 0;
  }
  /** View only, one field held (viewBaked): the field shown, its cells (bakedTex). */
  private bakedTex?: GPUTexture;
  private pBake?: GPUComputePipeline;
  private bakeBufs?: { ch: GPUBuffer; inp: GPUBuffer; view: GPUBuffer };

  /**
   * View only, one field held (SimConfig.viewBaked, docs/architecture.md, "Viewing a checkpoint too large to run"): work out field `field`
   * at every cell of a batch of the mesh's leaves from a checkpoint's primitives (io/view.ts
   * streamForView, with bakeVariables' variables), on the GPU (amr/field.wgsl `bake`), and keep it
   * with the density in place of the state. The display reads it as it would the state. `species`
   * names the variable of a mass fraction shown.
   */
  async bake(batch: ViewBatch, field: number, species: string | null): Promise<void> {
    this.closeCycle();
    const c = this.cfg;
    if (!c.viewBaked || !this.bakedTex) throw new Error('bake() is for a view that holds one field');
    const d = this.device;
    if (!this.pBake) {
      const h = hydroSlots(c);
      const code = assemble('amr/field.wgsl', { eos: h.eos, cooling: COOLING_MODULES[c.cooling], diffusion: h.diffusion, comp: h.comp, opacity: h.opacity, relativity: h.relativity });
      this.pBake = await computePipeline(d, code, 'view bake', { BAKED: 1 }, 'bake');
    }
    const n = batch.levels.length;
    const cells = c.ndim === 3 ? BS * BS * BS : BS * BS;
    const names = ['rho', 'press', 'vel1', 'vel2', 'vel3', 'r0', 'Bcc1', 'Bcc2', 'Bcc3', species ?? ''];
    const present = names.map((v) => (v && batch.data[v] ? batch.data[v] : null));
    const floats = present.reduce((m, a) => m + (a ? a.length : 0), 0);
    const inp = new Uint32Array(12 + n);
    inp[0] = n;
    inp[1] = cells;
    let off = 0;
    const ch = new Float32Array(Math.max(floats, 4));
    present.forEach((a, k) => {
      if (!a) return void (inp[2 + k] = 0xffffffff);
      if (a.length !== n * cells) throw new Error(`a batch's "${names[k]}" does not have ${n} blocks of ${cells} cells`);
      inp[2 + k] = off;
      ch.set(a, off);
      off += a.length;
    });
    for (let i = 0; i < n; i++) {
      const b = this.tree.get(batch.levels[i], [batch.locations[3 * i], batch.locations[3 * i + 1], c.ndim < 3 ? 0 : batch.locations[3 * i + 2]]);
      if (!b || b.children) throw new Error(`the mesh has no leaf at level ${batch.levels[i]}, [${batch.locations.slice(3 * i, 3 * i + 3)}]`);
      inp[12 + i] = b.slot;
    }
    const grow = (buf: GPUBuffer | undefined, bytes: number, usage: number, label: string) =>
      buf && buf.size >= bytes ? buf : (buf?.destroy(), d.createBuffer({ label, size: Math.ceil(bytes / 256) * 256, usage }));
    const store = GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST;
    const old = this.bakeBufs;
    const bufs = {
      ch: grow(old?.ch, ch.byteLength, store, 'view bake: primitives'),
      inp: grow(old?.inp, inp.byteLength, store, 'view bake: layout'),
      // (The field shader's View struct, amr/field.wgsl: 80 bytes.)
      view: old?.view ?? d.createBuffer({ label: 'view bake: field', size: 80, usage: GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST }),
    };
    this.bakeBufs = bufs;
    d.queue.writeBuffer(bufs.ch, 0, ch);
    d.queue.writeBuffer(bufs.inp, 0, inp);
    const v = new Uint32Array(16);
    v[0] = field;
    d.queue.writeBuffer(bufs.view, 0, v);
    // A bake that cannot run says why, rather than leaving the field blank.
    d.pushErrorScope('validation');
    const g = bindGroupUsed(d, this.pBake, { ...this.fieldResources(0, 0), 0: this.params, 1: bufs.view, 18: bufs.ch, 19: bufs.inp, 21: this.bakedTex.createView() }, 'view bake');
    const enc = d.createCommandEncoder();
    const pass = enc.beginComputePass();
    pass.setPipeline(this.pBake);
    pass.setBindGroup(0, g);
    pass.dispatchWorkgroups(Math.ceil((n * BS) / 8), BS / 8, c.ndim === 3 ? BS / 4 : 1);
    pass.end();
    d.queue.submit([enc.finish()]);
    const err = await d.popErrorScope();
    if (err) throw new Error(`the field could not be baked: ${err.message}`);
    await d.queue.onSubmittedWorkDone();
  }

  /** The live stream's pack (stream/pack.wgsl), and a request waiting for a cycle's end. */
  private pPack?: GPUComputePipeline;
  private packWant: { plan: StreamPackPlanner; done: (r: StreamPacked) => void; fail: (e: Error) => void } | null = null;
  /** Packs encoded with the steps, read back once submitted, and the frames tapped from them (setStreamTap). */
  private packs = new PackQueue((enc, plan) => this.encodePackOf(enc, plan));
  /** The leaves the GPU's tree has (as of the last uploadTree): the CPU's tree runs ahead of it while a re-mesh waits (pending). */
  private gpuLeaves: { levels: Int32Array; locations: Int32Array } | null = null;

  /** The CPU tree's leaves, level and position, in tree order. */
  private leafMesh() {
    const ls = this.tree.leaves();
    const locations = new Int32Array(3 * ls.length);
    ls.forEach((b, i) => locations.set([b.c[0], this.cfg.ndim > 1 ? b.c[1] : 0, b.c[2] ?? 0], 3 * i));
    return { levels: Int32Array.from(ls, (b) => b.level), locations };
  }

  /** Whether this run's live stream frames are made on the GPU (stream/gpu_pack.ts): all but a view holding one field, which has no state. */
  get canStreamPack(): boolean {
    return !this.cfg.viewBaked;
  }

  /** The grid as the live stream's frames have it, its finest level, and the variables packed (stream/gpu_pack.ts StreamSource). */
  streamGrid() {
    const c = this.cfg;
    const n0 = this.n >> c.amrLevels;
    return {
      rootSize: [n0, c.ndim > 1 ? n0 : 1, c.ndim > 2 ? n0 : 1],
      blockSize: [BS, c.ndim > 1 ? BS : 1, c.ndim > 2 ? BS : 1],
      fileLevel: c.amrLevels,
      vars: streamVars(!!this.mhd, this.speciesGroups ? c.problem.species : []),
    };
  }

  /**
   * The live stream's frame made on the GPU from the running state (plans/live-stream.md,
   * section 2.1), without ending a batch of steps: at the end of the cycle being encoded, or at
   * once between cycles, and read back while stepping goes on. `plan` says, from the mesh as the
   * GPU has it then, which blocks to send (each at its own level, the finest leaf under it
   * `depth` levels down), which variables (codes as stream/pack.wgsl) and what encodes them.
   */
  async streamPack(plan: StreamPackPlanner): Promise<StreamPacked> {
    if (!this.canStreamPack) throw new Error('this view holds one field, not the state: it has no frames to stream');
    if (this.packWant) throw new Error('a frame is being packed already');
    await this.packReady();
    const d = this.device;
    return new Promise<StreamPacked>((done, fail) => {
      this.packWant = { plan, done, fail };
      if (!this.openCycle) {
        const enc = d.createCommandEncoder();
        this.encodePack(enc);
        d.queue.submit([enc.finish()]);
        this.packs.submitted();
      }
    });
  }

  /**
   * Frames taken from the steps as they are encoded (stream/tap.ts): every `tap.every()` steps,
   * at a step or a cycle's end where every block stands at the same time, without ending a
   * batch. Null stops them.
   */
  async setStreamTap(tap: StreamTap | null) {
    if (tap) {
      if (!this.canStreamPack) throw new Error('this view holds one field, not the state: it has no frames to stream');
      await this.packReady();
    }
    this.packs.tap = tap;
  }

  /** The pack's pipeline, and the mesh the GPU holds. */
  private async packReady() {
    if (!this.pPack) {
      const h = hydroSlots(this.cfg);
      const code = assemble('amr/field.wgsl', { eos: h.eos, cooling: COOLING_MODULES[this.cfg.cooling], diffusion: h.diffusion, comp: h.comp, opacity: h.opacity, refdev: h.refdev, relativity: h.relativity });
      this.pPack = await packPipeline(this.device, code);
    }
    if (!this.gpuLeaves) {
      // The first frame: the GPU's tree is the CPU's but while a re-mesh waits to be applied.
      if (this.pending) throw new Error('the mesh is being changed: the next frame will be packed');
      this.gpuLeaves = this.leafMesh();
    }
  }

  /** The frame asked for once (packWant), into `enc`. */
  private encodePack(enc: GPUCommandEncoder) {
    const w = this.packWant;
    if (!w) return;
    this.packWant = null;
    this.packs.encode(enc, w);
  }

  /** A pack of the state as it stands in `enc`, and the clock there. */
  private encodePackOf(enc: GPUCommandEncoder, plan: StreamPackPlanner) {
    const d = this.device;
    const p = plan(this.gpuLeaves!);
    const res = { 9: this.noFaces().createView(), ...this.fieldResources(this.cur, this.speciesCur), 0: this.params };
    const packed = encodeStreamPack(d, enc, this.pPack!, res, p, this.cfg.ndim, { stride: this.speciesStride, groups: this.speciesGroups });
    const clock = d.createBuffer({ label: 'stream pack: clock', size: CLOCK_BYTES, usage: GPUBufferUsage.COPY_DST | GPUBufferUsage.MAP_READ });
    enc.copyBufferToBuffer(this.clock, 0, clock, 0, CLOCK_BYTES);
    return { clock, scratch: packed.scratch, read: packed.read, plan: p };
  }

  /**
   * View only, one field held (a live stream's viewer, stream/follow.ts): change the mesh to
   * these leaves in place, merging and splitting blocks of the tree so that a leaf in both
   * meshes keeps its slot and its baked field. The leaves that are new (split, merged) hold
   * nothing until baked. Returns false, the tree perhaps part changed, when the mesh cannot be
   * reached in place (too many blocks for the atlas, finer than the run's levels, a step that
   * balance refuses): build the view again then.
   */
  setViewMesh(levels: Int32Array, locations: Int32Array): boolean {
    const c = this.cfg;
    if (!c.viewOnly || !c.viewBaked) throw new Error('setViewMesh() is for a view that holds one field');
    this.closeCycle();
    const t = this.tree;
    const three = c.ndim === 3;
    const key = (l: number, x: number, y: number, z: number) => `${l}/${x}/${y}/${three ? z : 0}`;
    // The blocks with children in the new mesh: every leaf's ancestors.
    const leaves = new Set<string>();
    const inner = new Map<string, [number, number[]]>();
    for (let i = 0; i < levels.length; i++) {
      const l = levels[i];
      if (l > this.levels) return false;
      const p = [locations[3 * i], locations[3 * i + 1], three ? locations[3 * i + 2] : 0];
      leaves.add(key(l, p[0], p[1], p[2]));
      for (let a = l - 1; a >= 0; a--) {
        const q = p.map((v) => v >> (l - a));
        const k = key(a, q[0], q[1], q[2]);
        if (inner.has(k)) break;
        inner.set(k, [a, q]);
      }
    }
    if (leaves.size + inner.size > t.count + t.freeSlots) return false;
    // Merge first, finest first: what is split now and not in the new mesh. (Both meshes are
    // balanced, so the coarser of the two everywhere is too, and every step on the way.)
    const merge = t.all().filter((b) => b.children && !inner.has(key(b.level, b.c[0], b.c[1], b.c[2] ?? 0)));
    for (const p of merge.sort((a, b) => b.level - a.level)) {
      if (!t.canCoarsen(p)) return false;
      t.coarsen(p);
    }
    // Then split, coarsest first, to the new mesh.
    for (const [l, q] of [...inner.values()].sort((a, b) => a[0] - b[0])) {
      const b = t.get(l, q);
      if (!b) return false;
      if (!b.children && !t.refine(b).length) return false;
    }
    // (Balance split nothing more: the tree's leaves are the mesh's.)
    const now = t.leaves();
    if (now.length !== leaves.size || now.some((b) => !leaves.has(key(b.level, b.c[0], b.c[1], b.c[2] ?? 0)))) return false;
    this.uploadTree();
    this.treeVersion++;
    return true;
  }

  /**
   * View only, one field held with the face field (viewFaces): put a batch's faces (io/view.ts
   * streamForView with faces) into the field's face atlas, leaf by leaf, for field lines.
   */
  loadFaces(batch: ViewBatch) {
    if (!this.cfg.viewFaces || !this.mhd || !batch.faces) throw new Error('loadFaces() is for a view that holds the face field');
    const c = this.cfg;
    const W = BS + 1;
    const per = W * W * (c.ndim === 3 ? W : 1);
    const texels = new Float32Array(per * 4);
    for (let i = 0; i < batch.levels.length; i++) {
      const b = this.tree.get(batch.levels[i], [batch.locations[3 * i], batch.locations[3 * i + 1], c.ndim < 3 ? 0 : batch.locations[3 * i + 2]]);
      if (!b || b.children) throw new Error(`the mesh has no leaf at level ${batch.levels[i]}, [${batch.locations.slice(3 * i, 3 * i + 3)}]`);
      for (let t = 0; t < per; t++) for (let a = 0; a < 3; a++) texels[4 * t + a] = batch.faces[3 * (i * per + t) + a];
      this.mhd.writeFaces(this.origin(b.slot), texels);
    }
  }

  fieldResources(parity: number, speciesParity: number, radParity = 0): Record<number, GPUBuffer | GPUTextureView> {
    // With a magnetic field the primitives come from its own assembly (the same layout), and the
    // display reads the faces; without, one placeholder texel.
    const r: Record<number, GPUBuffer | GPUTextureView> = {
      2: this.state[parity][0].createView(), 3: this.state[parity][1].createView(), 5: this.idx.createView(),
      6: (this.mhd?.prim ?? this.prim[0]).createView(), 7: this.gfield.createView(), 10: this.pred[1].createView(),
      13: (this.mhd?.faces[parity] ?? this.noFaces()).createView(), 29: this.bins, 30: this.bt, 20: this.bh,
      17: (this.bakedTex ?? this.noFaces()).createView(),
      14: this.mhd?.magResult ?? this.noMag(), 15: this.heat.createView(),
      16: (this.rad?.R[radParity] ?? this.noFaces()).createView(),
    };
    if (this.speciesGroups) r[9] = this.species[speciesParity].createView();
    return { ...r, ...this.compIn };
  }
  get speciesStride(): number {
    return this.speciesGroups ? this.speciesDepth : 0;
  }
  /** The display pass's face field without a magnetic field: one texel of nothing. */
  private placeholderFaces?: GPUTexture;
  private placeholderMag?: GPUBuffer;
  /** Without a field, the display's magnetic reduction binding: four words nothing reads. */
  private noMag(): GPUBuffer {
    this.placeholderMag ??= this.device.createBuffer({ size: 16, usage: GPUBufferUsage.STORAGE });
    return this.placeholderMag;
  }
  encodeMagnetic(pass: GPUComputePassEncoder, parity: number) {
    this.mhd?.encodeMagnetic(pass, parity);
  }
  private noFaces(): GPUTexture {
    this.placeholderFaces ??= tex3d(this.device, 1, 'rgba32float', 'no face field', 1);
    return this.placeholderFaces;
  }

  status(): string {
    const s = this.tree.stats();
    if (this.together) {
      const m = this.togetherTallies;
      const parts = [`${s.leaves} blocks of gas, ${this.together.metric.mesh.leaves.length} of the metric`];
      if (m.horizon) parts.push(`a black hole of mass ${m.horizon.mass.toFixed(3)}`);
      if (!m.finite) parts.push('stopped: a field is no longer finite');
      else if (m.ham > m.ham0 * 30 && m.ham > 1e-2) parts.push('the constraints have grown: the run is going wrong (more cells across the star)');
      return parts.join(', ');
    }
    const full = this.tree.levelLimit < this.levels
      ? `, block budget limits refinement to ${this.tree.levelLimit} of ${this.levels} levels`
      : this.tree.freeSlots < this.tree.nchild ? `, block budget full (${this.cap} with their parents)` : '';
    // Per-block timesteps: what the last cycles measured saved, and whether they are in use.
    const share = this.binShare;
    const bins = this.builtBins === 0 || share === null ? ''
      : this.binPause > 0 ? `, local timesteps paused (would save ${Math.max(0, 100 * (1 - share)).toFixed(0)}% of block updates)`
      : `, local timesteps save ${Math.max(0, 100 * (1 - share)).toFixed(0)}% of block updates`;
    // The refinement zones: each tier's share of blocks at the finest level.
    const cov = this.zoneCoverage();
    const zones = cov.length ? `, zones at the finest level: ${cov.map((z) => `tier ${z.tier} ${((100 * z.finest) / z.leaves).toFixed(0)}%`).join(', ')}` : '';
    return `${s.leaves} blocks, ${((100 * s.cells) / this.n ** this.cfg.ndim).toFixed(0)}% of uniform${full}${zones}${bins}`;
  }

  /**
   * Boxes of `w` texels per side (w^3; w^2 in 2D) at the first interior cell of each block's
   * slot in an atlas texture (offset by `offset` texels, for the species' groups), packed
   * block by block as [z][y][x][channel]. Each box is copied on its own, into staging buffers
   * of at most READ_CHUNK_BYTES: a whole atlas texture of a large mesh is several GB, more
   * than the browser maps at once.
   */
  private async readBoxes(tex: GPUTexture, blocks: Block[], channels: 1 | 4, w = BS, offset: readonly number[] = [0, 0, 0]): Promise<Float32Array> {
    const d = this.device;
    const depth = this.cfg.ndim < 3 ? 1 : w;
    // (A 1D block is one row: amr/grid.wgsl blk_origin.)
    const h = this.cfg.ndim === 1 ? 1 : w;
    const rowBytes = w * channels * 4;
    const bytesPerRow = Math.ceil(rowBytes / 256) * 256;
    const perBlock = bytesPerRow * h * depth;
    const per = w * h * depth * channels;
    const out = new Float32Array(blocks.length * per);
    const chunk = Math.max(1, Math.floor(READ_CHUNK_BYTES / perBlock));
    const rowF = rowBytes / 4;
    const padF = bytesPerRow / 4;
    for (let start = 0; start < blocks.length; start += chunk) {
      const part = blocks.slice(start, start + chunk);
      const buf = d.createBuffer({ label: 'atlas readback', size: perBlock * part.length, usage: GPUBufferUsage.COPY_DST | GPUBufferUsage.MAP_READ });
      const enc = d.createCommandEncoder();
      part.forEach((b, i) => {
        const o = this.origin(b.slot);
        enc.copyTextureToBuffer({ texture: tex, origin: [o[0] + offset[0], o[1] + offset[1], o[2] + offset[2]] }, { buffer: buf, offset: i * perBlock, bytesPerRow, rowsPerImage: h }, [w, h, depth]);
      });
      d.queue.submit([enc.finish()]);
      await buf.mapAsync(GPUMapMode.READ);
      const src = new Float32Array(buf.getMappedRange());
      for (let i = 0; i < part.length; i++) {
        const from = (i * perBlock) / 4;
        const to = (start + i) * per;
        for (let r = 0; r < h * depth; r++) out.set(src.subarray(from + r * padF, from + r * padF + rowF), to + r * rowF);
      }
      buf.unmap();
      buf.destroy();
    }
    return out;
  }

  /** Every leaf cell with its position and size, the leaves in tree order. */
  async readLeaves(): Promise<LeafCells> {
    this.closeCycle();
    this.flush();
    const [a, b] = this.state[this.cur];
    const leaves = this.tree.leaves();
    const u1 = await this.readBoxes(a, leaves, 4);
    const u2 = await this.readBoxes(b, leaves, 4);
    const three = this.cfg.ndim === 3;
    const depth = three ? BS : 1;
    const line = this.cfg.ndim === 1;
    const rows = this.blockRows;
    const count = leaves.length * BS * rows * depth;
    const out: LeafCells = {
      x: new Float32Array(count), y: new Float32Array(count), z: new Float32Array(count), dx: new Float32Array(count),
      u1, u2, count,
    };
    const lo = domainLo(this.cfg);
    let q = 0;
    for (const blk of leaves) {
      const dx = this.dx0 / (1 << blk.level);
      for (let k = 0; k < depth; k++)
        for (let j = 0; j < rows; j++)
          for (let i = 0; i < BS; i++, q++) {
            out.x[q] = (blk.c[0] * BS + i + 0.5) * dx + lo[0];
            out.y[q] = line ? 0 : (blk.c[1] * BS + j + 0.5) * dx + lo[1];
            out.z[q] = three ? (blk.c[2] * BS + k + 0.5) * dx + lo[2] : 0;
            out.dx[q] = dx;
          }
    }
    return out;
  }

  /**
   * Write every leaf's conserved state back, in the order of readLeaves(), on the mesh it was read
   * from, and start the clock again from 0 with the potential of that state, as Sim.setState does
   * (validation: a test that stops the gas to settle it).
   */
  setLeaves(u1: Float32Array, u2: Float32Array) {
    this.flush();
    const depth = this.cfg.ndim === 3 ? BS : 1;
    const per = BS * this.blockRows * depth * 4;
    const layout = { bytesPerRow: BS * 16, rowsPerImage: BS };
    this.tree.leaves().forEach((b, i) => {
      const origin = this.origin(b.slot);
      this.device.queue.writeTexture({ texture: this.state[this.cur][0], origin }, u1.subarray(i * per, (i + 1) * per) as Float32Array<ArrayBuffer>, layout, [BS, this.blockRows, depth]);
      this.device.queue.writeTexture({ texture: this.state[this.cur][1], origin }, u2.subarray(i * per, (i + 1) * per) as Float32Array<ArrayBuffer>, layout, [BS, this.blockRows, depth]);
    });
    this.device.queue.writeBuffer(this.clock, 0, clockState(this.cfg));
    if (this.li) this.li.fresh = true;
    this.refreshPotential();
  }

  /** The radiation (E, F) of every leaf cell, four numbers each, the cells in the order of readLeaves(). */
  /** The stored metric of every leaf's cells (a star's, as the metric beside it last wrote it), in the order of readLeaves(). */
  async readLeafMetric(): Promise<(o: number) => StoredMetric> {
    this.flush();
    const leaves = this.tree.leaves();
    const [t0, t1, t2] = await Promise.all(this.storedMetric!.fields.map((t) => this.readBoxes(t, leaves, 4)));
    return storedCells(t0, t1, t2);
  }
  async readLeafRadiation(): Promise<Float32Array> {
    this.closeCycle();
    this.flush();
    return this.readBoxes(this.rad!.current, this.tree.leaves(), 4);
  }

  /**
   * Mass fractions of every leaf cell (validation): X[i][cell], the cells in the order of
   * readLeaves(). Empty without species.
   */
  async readLeafSpecies(): Promise<Float32Array[]> {
    this.closeCycle();
    const G = this.speciesGroups;
    if (!G) return [];
    this.flush();
    const leaves = this.tree.leaves();
    const tex = this.species[this.speciesCur];
    // Each group of four species is a stack of the atlas's depth along z.
    const raw: Float32Array[] = [];
    for (let g = 0; g < G; g++) raw.push(await this.readBoxes(tex, leaves, 4, BS, speciesGroupOffset(g, this.speciesDepth)));
    const depth = this.cfg.ndim === 3 ? BS : 1;
    const count = leaves.length * BS * this.blockRows * depth;
    const ns = this.cfg.problem.species!.length;
    const X = Array.from({ length: ns }, () => new Float32Array(count));
    for (let q = 0; q < count; q++) {
      let sum = 0;
      for (let g = 0; g < G; g++) for (let c = 0; c < 4; c++) sum += raw[g][q * 4 + c];
      for (let s = 0; s < ns; s++) X[s][q] = raw[Math.floor(s / SPECIES_PER_GROUP)][q * 4 + (s % SPECIES_PER_GROUP)] / sum;
    }
    return X;
  }

  /** The potential on every leaf cell, in the same order as readLeaves() (validation only). */
  async readLeafPotential(): Promise<Float32Array> {
    this.closeCycle();
    this.flush();
    return this.readBoxes(this.grav!.phi, this.tree.leaves(), 1);
  }

  /**
   * Flux consistency check on the current mesh. Evaluates one step's face mass fluxes and
   * compares the two sides of every leaf face: bit for bit between same-level leaves, and the
   * coarse flux against the mean of the fine ones at refinement boundaries.
   */
  async fluxMismatch(): Promise<{ faces: number; mismatched: number; coarseFine: number; worstCoarseFine: number }> {
    this.closeCycle();
    const d = this.device;
    this.flush();
    const pipe = await computePipeline(d, assemble('amr/update.wgsl', this.slots), 'amr update (flux debug)', { DEBUG_FLUX: 1, ...this.tileConstants() });
    const p = this.cur;
    const enc = d.createCommandEncoder();
    const pass = beginPass(enc);
    pass.setPipeline(this.pAssemble);
    pass.setBindGroup(0, this.assembleGroup(p));
    this.flat(pass, this.nAll, NG);
    pass.setPipeline(this.pPredict);
    pass.setBindGroup(0, this.gPredict);
    this.flat(pass, this.nLeaf, 1);
    pass.setPipeline(pipe);
    pass.setBindGroup(0, this.updateGroup(pipe, p));
    this.interior(pass, this.nLeaf);
    pass.end();
    d.queue.submit([enc.finish()]);
    const side = this.slotsPerSide * PAD;
    const depthTex = this.cfg.ndim < 3 ? this.layers : side;
    const f1 = await readTexture(d, this.state[1 - p][0], side, 4, depthTex);
    const f2 = await readTexture(d, this.state[1 - p][1], side, 4, depthTex);
    const three = this.cfg.ndim === 3;
    const flux = (b: Block, l: number[], f: number) => {
      const [ox, oy, oz] = this.origin(b.slot);
      const cell = (((oz + (three ? l[2] : 0)) * side + oy + l[1]) * side + ox + l[0]) * 4;
      return f < 4 ? f1[cell + f] : f2[cell + f - 4];
    };
    let faces = 0;
    let mismatched = 0;
    let coarseFine = 0;
    let worst = 0;
    const depth = three ? BS : 1;
    for (const b of this.tree.leaves()) {
      for (let axis = 0; axis < this.cfg.ndim; axis++) {
        for (let side = 0; side < 2; side++) {
          const nb = this.tree.neighbor(b, 2 * axis + side);
          // Physical boundaries have no partner; a coarser partner is checked from its own side.
          if (nb.kind !== 'same') continue;
          const refined = !!nb.block.children;
          if (!refined && side === 0) continue; // same-level pairs are counted once, from the lower block
          for (let k = 0; k < depth; k++)
            for (let j = 0; j < BS; j++)
              for (let i = 0; i < BS; i++) {
                const l = [i, j, k];
                if (l[axis] !== (side ? BS - 1 : 0)) continue;
                const mine = flux(b, l, 2 * axis + side);
                if (!refined) {
                  const m = l.slice();
                  m[axis] = 0;
                  faces++;
                  if (mine !== flux(nb.block, m, 2 * axis)) mismatched++;
                  continue;
                }
                // Mean of the fine fluxes through the same face, from the children beyond it.
                let sum = 0;
                let cnt = 0;
                const t = [0, 1, 2].filter((q) => q !== axis && (three || q !== 2));
                const sub = t.length === 2 ? [[0, 0], [1, 0], [0, 1], [1, 1]] : [[0], [1]];
                for (const sb of sub) {
                  const bits = [0, 0, 0];
                  const m = [0, 0, 0];
                  bits[axis] = side ? 0 : 1;
                  m[axis] = side ? 0 : BS - 1;
                  t.forEach((q, n) => {
                    bits[q] = l[q] >= BS / 2 ? 1 : 0;
                    m[q] = 2 * (l[q] - (BS / 2) * bits[q]) + sb[n];
                  });
                  const ch = nb.block.children![bits[0] | (bits[1] << 1) | (bits[2] << 2)];
                  sum += flux(ch, m, 2 * axis + (side ? 0 : 1));
                  cnt++;
                }
                coarseFine++;
                worst = Math.max(worst, Math.abs(mine - sum / cnt));
              }
        }
      }
    }
    return { faces, mismatched, coarseFine, worstCoarseFine: worst };
  }

  /** Ideal MHD on the blocks (mhd/amr_mhd.ts); none without a magnetic field. */
  mhd?: AmrMhd;

  /**
   * The cell-centered field of every leaf cell, three numbers a cell in readLeaves' order
   * (validation): the mean of a cell's two faces along each axis.
   */
  async leafField(): Promise<Float32Array> {
    this.closeCycle();
    this.flush();
    const side = this.slotsPerSide * PAD;
    const depth = this.layers * (this.cfg.ndim < 3 ? 1 : PAD);
    const f = await this.mhd!.readAtlas(this.cur, side, depth);
    const three = this.cfg.ndim === 3;
    const dz = three ? BS : 1;
    const rows = this.blockRows;
    const leaves = this.tree.leaves();
    const out = new Float32Array(3 * leaves.length * BS * rows * dz);
    let q = 0;
    for (const b of leaves) {
      const o = this.origin(b.slot);
      const at = (a: number, i: number, j: number, k: number) => f[4 * (((o[2] + k) * side + o[1] + j) * side + o[0] + i) + a];
      for (let k = 0; k < dz; k++)
        for (let j = 0; j < rows; j++)
          for (let i = 0; i < BS; i++, q++) {
            out[3 * q] = 0.5 * (at(0, i, j, k) + at(0, i + 1, j, k));
            out[3 * q + 1] = 0.5 * (at(1, i, j, k) + at(1, i, j + 1, k));
            out[3 * q + 2] = three ? 0.5 * (at(2, i, j, k) + at(2, i, j, k + 1)) : at(2, i, j, k);
          }
    }
    return out;
  }

  /**
   * Validation: every face two leaves both hold, compared. Between leaves at the same level the
   * copies should agree bit for bit; across a refinement boundary the coarse face should be the
   * mean of the fine faces on it (to rounding). Returns how many same-level copies differ, and
   * the largest coarse-fine difference over the largest face value.
   */
  async faceConsistency(): Promise<{ shared: number; mismatched: number; coarseFine: number; cfFaces: number; worst: string[] }> {
    this.closeCycle();
    // The tree may hold a re-mesh the GPU has not taken yet (a check answered as the run ended):
    // the faces are read through it.
    this.flush();
    const bins = await this.readBins();
    const worst: string[] = [];
    const side = this.slotsPerSide * PAD;
    const depth = this.layers * (this.cfg.ndim < 3 ? 1 : PAD);
    const f = await this.mhd!.readAtlas(this.cur, side, depth);
    const flat = this.cfg.ndim < 3;
    const at = (slot: number, l: number[], a: number) => {
      const o = this.origin(slot);
      const x = o[0] + l[0];
      const y = o[1] + l[1];
      const z = flat ? o[2] : o[2] + l[2];
      return f[4 * ((z * side + y) * side + x) + a];
    };
    let shared = 0;
    let mismatched = 0;
    let coarseFine = 0;
    let cfFaces = 0;
    let big = 0;
    const axes = flat ? 2 : 3;
    for (const b of this.tree.leaves()) {
      for (let k = 0; k < 2 * axes; k++) {
        const a = k >> 1;
        const up = (k & 1) === 1;
        const nb = this.tree.neighbor(b, k);
        if (nb.kind === 'bc') continue;
        // Same-level pairs are counted once, from the lower block; refined neighbors on either side.
        if (!up && !(nb.kind === 'same' && nb.block.children)) continue;
        const t1 = (a + 1) % 3;
        const t2 = (a + 2) % 3;
        const n1 = flat && t1 === 2 ? 1 : BS;
        const n2 = flat && t2 === 2 ? 1 : BS;
        for (let j = 0; j < n2; j++)
          for (let i = 0; i < n1; i++) {
            const l = [0, 0, 0];
            l[a] = up ? BS : 0;
            l[t1] = i;
            l[t2] = j;
            const mine = at(b.slot, l, a);
            big = Math.max(big, Math.abs(mine));
            if (nb.kind === 'same' && !nb.block.children) {
              const m = [...l];
              m[a] = 0;
              shared++;
              if (at(nb.block.slot, m, a) !== mine) {
                mismatched++;
                // The first few, for a failed test's report: where, and the two blocks' bins.
                if (worst.length < 8) {
                  const d = Math.abs(at(nb.block.slot, m, a) - mine);
                  worst.push(`L${b.level} [${b.c}] bin ${bins[b.slot]} / [${nb.block.c}] bin ${bins[nb.block.slot]}: axis ${a} at ${i},${j} off by ${d.toExponential(2)}`);
                }
              }
            } else if (nb.kind === 'same') {
              // Refined beyond: the mean of the children's faces on this one.
              let sum = 0;
              let count = 0;
              for (const ch of nb.block.children!) {
                if ((ch.c[a] & 1) !== (up ? 0 : 1)) continue; // the children on the near side
                for (let q = 0; q < (flat && t2 === 2 ? 1 : 2); q++)
                  for (let p = 0; p < (flat && t1 === 2 ? 1 : 2); p++) {
                    const gl = [0, 0, 0];
                    gl[a] = up ? 0 : BS;
                    gl[t1] = 2 * (b.c[t1] * BS + i) + p - ch.c[t1] * BS;
                    gl[t2] = flat && t2 === 2 ? 0 : 2 * (b.c[t2] * BS + j) + q - ch.c[t2] * BS;
                    if (gl[t1] < 0 || gl[t1] >= BS || gl[t2] < 0 || gl[t2] >= (flat && t2 === 2 ? 1 : BS)) continue;
                    sum += at(ch.slot, gl, a);
                    count++;
                  }
              }
              if (count) {
                const d = Math.abs(sum / count - mine);
                if (d > coarseFine && d > 1e-7 * big && worst.length < 8) {
                  worst.push(`coarse [${b.c}] bin ${bins[b.slot]} / fine bins ${nb.block.children!.map((c) => bins[c.slot])}: axis ${a} at ${i},${j} off by ${d.toExponential(2)}`);
                }
                coarseFine = Math.max(coarseFine, d);
                cfFaces++;
              }
            }
          }
      }
    }
    return { shared, mismatched, coarseFine: big > 0 ? coarseFine / big : 0, cfFaces, worst };
  }

  /**
   * The faces of each of `leaves` (mhd/amr_mhd.ts blockFaces' layout: (BS + 1)^d texels of four
   * floats, the fourth unused), as the run holds them now.
   */
  async leafFaces(leaves: Block[]): Promise<Float32Array[]> {
    this.closeCycle();
    const W = BS + 1;
    const per = W * W * (this.cfg.ndim < 3 ? 1 : W) * 4;
    const f = await this.readBoxes(this.mhd!.faces[this.cur], leaves, 4, W);
    return leaves.map((_, i) => f.subarray(i * per, (i + 1) * per));
  }

  /**
   * Self-gravity's multigrid since the run was built (amr/gravity/gate.wgsl's STATS): V-cycles run
   * beyond the first of each solve, residuals measured, and the last relative residual measured.
   * Null without self-gravity.
   */
  async gravityCycles(): Promise<{ extra: number; measured: number; residual: number } | null> {
    this.closeCycle();
    if (!this.grav) return null;
    const d = this.device;
    this.flush();
    const buf = d.createBuffer({ size: 16, usage: GPUBufferUsage.COPY_DST | GPUBufferUsage.MAP_READ });
    const enc = d.createCommandEncoder();
    enc.copyBufferToBuffer(this.grav.stats, 0, buf, 0, 16);
    d.queue.submit([enc.finish()]);
    await buf.mapAsync(GPUMapMode.READ);
    const u = new Uint32Array(buf.getMappedRange().slice(0));
    buf.destroy();
    return { extra: u[0], measured: u[2], residual: new Float32Array(u.buffer)[1] };
  }

  /**
   * Self-gravity's net force and torque on the gas (encodeSelfForce) in the last step's field, about
   * the center of mass: `force` and `torque` as they are left there, and what that step's field took
   * off, `forceOff` and `torqueOff` (its own then: what the next takes off is that plus what is left).
   * Null where they are not kept off.
   */
  async selfForce(): Promise<{ force: number[]; torque: number[]; forceOff: number[]; torqueOff: number[] } | null> {
    this.closeCycle();
    if (!this.grav || !this.redSelf) return null;
    const d = this.device;
    this.flush();
    const buf = d.createBuffer({ size: 64 + FIX_BYTES, usage: GPUBufferUsage.COPY_DST | GPUBufferUsage.MAP_READ });
    const enc = d.createCommandEncoder();
    enc.copyBufferToBuffer(this.redSelf.result, 0, buf, 0, 64);
    enc.copyBufferToBuffer(this.grav.fix, 0, buf, 64, FIX_BYTES);
    d.queue.submit([enc.finish()]);
    await buf.mapAsync(GPUMapMode.READ);
    const s = Array.from(new Float32Array(buf.getMappedRange()));
    buf.destroy();
    const m = s[0];
    const f = s.slice(1, 4);
    const c = s.slice(4, 7).map((x) => x / m);
    const cross = (a: number[], b: number[]) => [a[1] * b[2] - a[2] * b[1], a[2] * b[0] - a[0] * b[2], a[0] * b[1] - a[1] * b[0]];
    const cf = cross(c, f);
    const torque = s.slice(7, 10).map((t, i) => t - cf[i]);
    // The inertia tensor about the center of mass, on the angular acceleration taken off next.
    const [xx, yy, zz] = [0, 1, 2].map((i) => s[10 + i] - m * c[i] * c[i]);
    const [xy, xz, yz] = [s[13] - m * c[0] * c[1], s[14] - m * c[0] * c[2], s[15] - m * c[1] * c[2]];
    const [ax, ay, az] = s.slice(20, 23);
    const next = [(yy + zz) * ax - xy * ay - xz * az, (xx + zz) * ay - xy * ax - yz * az, (xx + yy) * az - xz * ax - yz * ay];
    return { force: f, torque, forceOff: f.map((v, i) => m * s[16 + i] - v), torqueOff: next.map((v, i) => v - torque[i]) };
  }

  /** Each slot's time bin (0 when they are off). */
  async readBins(): Promise<Uint32Array> {
    this.closeCycle();
    const d = this.device;
    const buf = d.createBuffer({ size: this.bins.size, usage: GPUBufferUsage.COPY_DST | GPUBufferUsage.MAP_READ });
    const enc = d.createCommandEncoder();
    enc.copyBufferToBuffer(this.bins, 0, buf, 0, this.bins.size);
    d.queue.submit([enc.finish()]);
    await buf.mapAsync(GPUMapMode.READ);
    const r = new Uint32Array(buf.getMappedRange().slice(0)).subarray(1);
    buf.destroy();
    return r;
  }

  /** Magnetic energy and divergence of the current state; null without a magnetic field. */
  async magnetic() {
    this.closeCycle();
    return this.mhd ? this.mhd.diagnostics(this.cur) : null;
  }

  destroy() {
    this.together?.metric.destroy();
    this.storedMetric?.destroy();
    this.walls?.destroy();
    this.li?.destroy();
    this.particles?.destroy();
    this.mhd?.destroy();
    this.rad?.destroy();
    this.prs?.destroy();
    this.placeholderFaces?.destroy();
    this.destroyed = true;
    this.lumpReader?.destroy();
    this.settleEpoch++; // abandon a settling in progress: its textures are going
    for (const s of this.state) for (const t of s) t.destroy();
    for (const t of [...this.prim, ...this.pred, this.idx, this.gfield, this.dummyPhi, ...this.species]) t.destroy();
    this.heat?.destroy();
    this.comp?.destroy();
    this.speciesX?.destroy();
    this.speciesHalf?.destroy();
    this.burn?.destroy();
    this.massFlux?.destroy();
    this.debrisBuf?.destroy();
    for (const b of [this.bins, this.binsB, this.listAct, this.listUpd, this.listEnd, this.listDep, this.binCnt, this.binArgs, this.binStaging]) b.destroy();
    this.grav?.destroy();
  }
}
