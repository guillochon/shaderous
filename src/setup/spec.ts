// The setup document: everything that describes a run before it starts, as plain JSON.
//
// A preset (src/presets/*.json) and a setup a user saves are the same kind of document. Every
// key but `format` and `version` is optional: what is absent takes the default of the option
// table (setup/options.ts). compileSetup (setup/compile.ts) turns one into the Problem and the
// SimConfig overrides the solvers already take. No code and no formulas: a file from a
// stranger is safe to open.
import type { HyperSetup } from '../hyper/init';
import type { GlobeSetup } from '../sphere/flows';
import type { Motion } from '../geometry/motion';
import type { CoolingKind, CoolingParams } from '../cooling/cooling';
import type { OpacityKind, OpacityParams } from '../opacity/opacity';
import type { RadiationKind, RadSolver } from '../radiation/radiation';
import type { EosKind, EosParams } from '../eos/eos';
import type { Bc3, GravityMode, LimiterKind, RiemannKind } from '../problems/types';
import type { ViewMode } from '../render/view_options';

// The names a choice of the document may hold, each written here once: the types below, the
// option table (and so the Setup dialog and the codec) and the generated schema all read them.
export const FRAMES = ['inertial', 'gas', 'masses'] as const;
export const ORBIT_TYPES = ['binary', 'flyby', 'collision'] as const;
export const STAR_TYPES = ['polytrope', 'white-dwarf', 'planet'] as const;
export const STAR_FIELD_TYPES = ['dipole', 'random', 'gm17-dipole', 'gm17-random'] as const;
/** How a dipole or random field falls off toward the surface: as the pressure, or as its square root. */
export const STAR_FIELD_TAPERS = ['pressure', 'sqrt'] as const;
export const DISK_PROFILES = ['thin', 'balanced'] as const;
export const DISK_HEIGHTS = ['H', 'length'] as const;
export const SHAPE_TYPES = ['sphere', 'box', 'half', 'mesh'] as const;
/** Which of a mesh file's axes is up (glTF's is y; the box's is z in 3D, y in 2D). */
export const MESH_UPS = ['x', 'y', 'z'] as const;
/** What a mesh's `center` places: the middle of its bounding box, or the file's own origin (a rotor's hub). */
export const MESH_ANCHORS = ['box', 'origin'] as const;
/** What an obstacle refines on an adaptive mesh: a band about its surface, all its surface sweeps as it moves, or nothing of its own. */
export const REFINE_MODES = ['surface', 'swept', 'off'] as const;

export const SETUP_FORMAT = 'shaderous-setup';
/** Counts changes to the document's shape: setup/codec.ts keeps one migration per step. */
export const SETUP_VERSION = 1;

export type Vec3 = [number, number, number];

/** A physical value for one code unit: `{ "pc": 0.01 }`, optionally per `per` code units of a part's quantity. */
export interface UnitValue {
  /** the unit's name (setup/units.ts UNIT_SI) */
  unit: string;
  value: number;
  /**
   * The code value that `value` units stand for: a number, or a part's quantity as
   * "<part id>.mass" or "<part id>.radius" (default 1).
   */
  per?: number | string;
}

/** What one code unit is. Length and mass (the clock then makes G = 1), or length, density and velocity. */
export interface UnitsSpec {
  name?: string;
  length: UnitValue;
  mass?: UnitValue;
  density?: UnitValue;
  velocity?: UnitValue;
}

export interface DomainSpec {
  /** The grid the setup opens on. Absent: the grid already chosen is kept (Problem.grid). */
  ndim?: 1 | 2 | 3;
  n?: number;
  amr?: number;
  /** side of the box: the domain is [-box/2, box/2]^3 */
  box?: number;
  supports2d?: boolean;
  /** The setup also makes sense on a 1D grid (docs/numerics.md section 30). */
  supports1d?: boolean;
  bc?: { lo: Bc3; hi: Bc3 };
  /** boundaries in 2D, where they differ */
  bc2d?: { lo: Bc3; hi: Bc3 };
  /**
   * The mirrors the setup is symmetric under, as the axes normal to them ('x', 'xy', 'xyz', ...):
   * a run may then compute only the part above those planes through the origin. `symmetricField`:
   * its magnetic field is symmetric too.
   */
  symmetric?: string;
  symmetricField?: boolean;
  /**
   * 'cylindrical': a 2D run that is a body of revolution about the y axis, in (R, z): x is R
   * from the axis (the lower x face) to the box side, y is z, the third velocity v_phi.
   */
  geometry?: 'cartesian' | 'cylindrical' | 'spherical';
  /**
   * A periodic box of `dims` dimensions (1 to 6) on the D-dimensional solver (src/hyper/sim_n.ts):
   * `nw` cells along each axis past z (default n), and its initial state (src/hyper/init.ts):
   * gas at rest at the background density, a sound wave along the diagonal, or random
   * velocity modes. ndim is then min(dims, 3), the cut the page shows.
   */
  hyper?: HyperSetup;
  /**
   * A thin layer of fluid over a whole turning planet (src/sphere/): the shallow-water equations on a
   * Goldberg grid of hexagons, `n` cells along a side of its ten diamonds (16 to 256). The code's units
   * are the planet's radius, the day and the mean depth. `flow`: a jet at northern middle latitudes, its
   * top speed `peak` in m/s, with a hill `bump` meters high (0 for none); a wind around the axis; a
   * layer at rest; jets both ways with a great spot between two of them; or `storms`, air in many layers
   * with its temperature (src/sphere/air_run.ts): two jets in balance that a small push sets off. The planet is the Earth
   * unless its radius, day or wave speed is given, and heating, drag and random eddies are off unless
   * asked for (src/sphere/flows.ts GlobeSetup).
   */
  globe?: GlobeSetup;
  /**
   * 'spherical' (2D, in (r, theta)): the inner radius, above zero, and whether the cells are
   * spaced evenly in ln r (`logR`) rather than in r. The box side is the outer radius; x is r,
   * y is theta from 0 to pi, the third velocity v_phi. Parts are placed in (R, z) = (x, y) as
   * in an axisymmetric run, and their velocities given in (v_R, v_z, v_phi). In 3D
   * (docs/numerics.md) theta runs from `thetaCut` (degrees, default 10) to 180 less it, the
   * cones about the poles left out, and z is phi from -90 to 90 degrees: the half of space x > 0,
   * the plane x = 0 a plane of symmetry. Parts are then placed at their Cartesian (x, y, z), and
   * their velocities given in (v_x, v_y, v_z).
   */
  rMin?: number;
  thetaCut?: number;
  logR?: boolean;
  /**
   * The mirrors this run uses (some of `symmetric`): each mirrored axis's domain is then
   * [0, box] and its lower face a plane of symmetry.
   */
  mirror?: string;
  /** velocity of each face that is a moving wall (problems/boundaries.ts), along the wall */
  wallVelocity?: Partial<Record<'xlo' | 'xhi' | 'ylo' | 'yhi' | 'zlo' | 'zhi', [number, number, number]>>;
  units?: UnitsSpec;
}

/** What the gas is made of: a named composition (units/composition.ts COMPOSITIONS) or mass fractions. */
export type CompositionSpec = string | { name: string; X: Record<string, number>; ionization?: 'full' | 'neutral' };

export type BurnSetup =
  /** switchAt: with the species he4, c12, o16 alone, the share of a cell's internal energy released in a step that stops the run for the switch to all thirteen (burn/watch.ts) */
  | { network: 'aprox13'; inShocks?: boolean; limiter?: number; switchAt?: number; batched?: boolean; tables?: boolean }
  | { fuel: string; ash: string; q: number; ea: number; k: number; inShocks?: boolean };

export interface PhysicsSpec {
  eos?: EosKind;
  /** the equation of state's parameters, over those the units and composition give */
  eosParams?: Partial<EosParams>;
  gravity?: GravityMode;
  /** G in code units, or 'units': what the setup's units make it */
  G?: number | 'units';
  /** uniform acceleration: a vector, or `down`, a strength along the axis drawn downward (-y in 2D, -z in 3D) */
  gext?: Vec3 | { down: number };
  cooling?: CoolingKind;
  coolParams?: Partial<CoolingParams>;
  /**
   * Radiation transport (radiation/radiation.ts): gray M1 or off; the opacity law and its
   * constants (code units, over those the units give); the speed of light (code units; from the
   * units without) and the reduced speed chat; chat chosen per cell; the face flux; sweeps per
   * hydro step.
   */
  radiation?: RadiationKind;
  opacity?: OpacityKind;
  opacityParams?: Partial<OpacityParams>;
  radC?: number;
  radChat?: number;
  radLocalC?: boolean;
  radSolver?: RadSolver;
  radSweeps?: number;
  viscosity?: number;
  conductivity?: number;
  /** magnetic diffusivity eta (with a field): the Ohmic electric field is eta curl B */
  resistivity?: number;
  /** turbulence driving (hydro/drive.ts): rms acceleration (0 off), correlation time, band, solenoidal weight, seed */
  driving?: { accel?: number; tau?: number; kMin?: number; kMax?: number; zeta?: number; seed?: number };
  riemann?: RiemannKind;
  limiter?: LimiterKind;
  cfl?: number;
  /** how the pressure acts: in the explicit fluxes, or solved for each step (SimConfig.pressure) */
  pressure?: 'explicit' | 'implicit';
  /** the gas stored as its deviation from a reference state (SimConfig.reference): 'uniform' without gravity, 'column' in a uniform field */
  reference?: 'off' | 'uniform' | 'column';
  /** special-relativistic gas, c = 1 in code units, or that around a black hole, G = c = 1 (SimConfig.relativity) */
  relativity?: 'off' | 'special' | 'general';
  /**
   * General relativity's black hole (SimConfig.metric): its mass and spin (a / M, along +z, between -1 and 1), its place (the origin unless given), and the Kerr-Schild radii within and beyond which
   * cells are held at their initial state (0 or absent: 0.8 of the horizon's, and none).
   */
  metric?: {
    mass?: number; spin?: number; pos?: [number, number, number]; excise?: number; outer?: number;
    /**
     * The metric itself evolves (SimConfig.spacetime; plans/evolving-metric.md): black holes in
     * vacuum, the setup's `puncture` parts, with G = c = 1 and the holes' center at the origin.
     * The box drawn is `domain.box` across; the metric has a box and a mesh of its own, of half
     * side `extent`, with `levels` of refinement about each hole below cells of 4 and cells of
     * 1/2 out to the radius `zone`, where the wave is read. `half`: two equal holes, each the
     * other turned half way about z, are run as one hole in half the space ('auto', the
     * default, where the holes allow it; 'off' never).
     */
    evolve?: boolean; extent?: number; levels?: number; zone?: number; half?: 'auto' | 'off';
  };
  /** the density reconstructed along the adiabat, bounded where the gas is not smooth (SimConfig.isentropicRecon); on by default */
  isentropicRecon?: boolean;
  /** obstacles cut the cells they cross (SimConfig.cutCells): the liquid with implicit pressure */
  cutCells?: boolean;
  /** uniform grid: convert each cell to primitives once a step and keep them (SimConfig.storedPrims); auto: where the equation of state is costly */
  storedPrims?: 'auto' | 'on' | 'off';
  pressureCycles?: number;
  pressureTol?: number;
  acousticCfl?: number;
  floors?: { rho?: number; p?: number };
  fluff?: { rho?: number; u?: number; v?: number; va?: number };
  /** start-up damping: every cell's velocity damped at `rate` per unit time, falling smoothly to zero at `time` */
  startDamping?: { rate?: number; time?: number };
  frame?: (typeof FRAMES)[number];
  /**
   * A frame turning at the angular velocity `omega` about an axis through the origin: the
   * Coriolis force, and the centrifugal force unless `centrifugal` is false. Velocities in the
   * document are those in the turning frame. In 2D only omega's z part is used.
   */
  rotation?: { omega?: Vec3; centrifugal?: boolean };
  /**
   * Comoving coordinates (src/cosmo.ts): an expanding background of matter density omegaM and
   * cosmological constant omegaL (today, in units of the critical density), from redshift
   * zStart (t = 0) to zEnd, which then sets the end time. Times are in 1/H0, the mean comoving
   * density is 1, and G follows from omegaM. Positions are comoving, velocities peculiar.
   * `boxMpc`: the box's comoving side in Mpc/h, with `h` (H0 / 100 km/s/Mpc, default 0.7),
   * gives the run physical units, in which the display shows proper densities and lengths.
   */
  cosmology?: { omegaM?: number; omegaL?: number; zStart?: number; zEnd?: number; h?: number; boxMpc?: number };
  /**
   * A shearing box: the local model of a disk turning at omega (about z) with shear parameter
   * q = -dln Omega / dln R (1.5 for Keplerian), x radial, y along the orbit, z vertical. Its x
   * faces are periodic with the shift the background flow v_y = -q omega x gives them, which
   * the initial state should hold. `stratified`: the vertical tidal pull, -omega^2 z.
   */
  shear?: { omega?: number; q?: number; stratified?: boolean };
  jeansFloor?: boolean;
  jeansCells?: number;
  /**
   * Sink particles made from the gas (Problem.sinks; particles/sinks_on.wgsl): with `on`, where gas
   * at the finest level collapses past `density` (absent: the Jeans density at four finest cells of
   * an isothermal gas) a sink is made, which takes the bound gas above that density within `radius`
   * finest cells of it. At most `max` sinks. Needs self-gravity, in 3D. With `luminosity` (f_acc;
   * 0 or absent is off) and an equation of state with an energy, the gas a sink takes releases
   * f_acc G M dm / starRadius as heat where it was: the accretion luminosity. `starRadius` in code
   * units; absent, 2.5 solar radii with physical units.
   */
  sinks?: { on?: boolean; density?: number; radius?: number; max?: number; luminosity?: number; starRadius?: number };
  /**
   * Stars by the Schmidt law (Problem.stars): with `on`, gas denser than `density` and no hotter
   * than `temperature` (code units) that converges makes star particles of `mass` at the mean rate
   * `efficiency` rho / t_ff (0.01 by default); their supernovae, `snEnergy` per unit mass formed
   * (code units), heat the cell the star is in by `snHeat` in temperature, stochastically, at an
   * even rate from `snStart` to `snEnd` after its birth (code time; `snEnd` 0: all at once, at its
   * birth). Needs self-gravity, 3D and an equation of state with an energy. Without `snEnergy`
   * with physical units: 1e51 erg per 100 solar masses, `snHeat` 10^7.5 K, and the window 3 to 40
   * Myr (without units: at birth). With a window, `snReturn` of each star's mass goes back to the
   * gas over it, with the energy: its ejecta and winds (0.1 with units, else 0).
   */
  stars?: { on?: boolean; density: number; temperature: number; efficiency?: number; mass: number; snEnergy?: number; snHeat?: number; snStart?: number; snEnd?: number; snReturn?: number; capacity?: number };
  vcycles?: number;
  gravEnergyFlux?: boolean;
  levelsInOrder?: boolean;
  composition?: CompositionSpec;
  /** species carried with the gas, by name, or 'aprox13' for the burning network's thirteen */
  species?: string[] | 'aprox13';
  speciesGamma?: Record<string, number>;
  burn?: BurnSetup;
  toolScale?: { rho: number; v: number };
}

/** Where a refinement zone is: a binary's L1, or a star (by id), with a radius. */
export interface ZoneAnchor {
  /** "L1" (a circular binary with a star's inner Lagrange point), or a star's id */
  at: string;
  /** radius, in code units, or in the star's radii with `radii` */
  r: number;
  radii?: boolean;
}

/**
 * A refinement zone (amr/zones.ts): kept at the finest level, with a tier (1 kept longest) that
 * says who gives up blocks first when the block budget runs out. A point is in the first zone
 * in the list that holds it.
 */
export type ZoneSpec = (
  | ({ shape: 'sphere'; rIn?: number } & ZoneAnchor)
  /** the cone tangent to two spheres, bridging them */
  | { shape: 'cone'; from: ZoneAnchor; to: ZoneAnchor }
) & {
  tier: number;
  /** keep only the side below (or above) a plane across an axis, in the box's coordinates */
  below?: { x?: number; y?: number; z?: number };
  above?: { x?: number; y?: number; z?: number };
  /** a name for the diagnostics */
  name?: string;
};

export interface MeshSpec {
  zones?: ZoneSpec[];
  refineHi?: number;
  refineLo?: number;
  refineMasses?: boolean;
  refineDense?: number;
  refineRho?: number;
  refineRad?: number;
  timeBins?: number;
  jeansRefine?: number;
}

export interface BackgroundSpec {
  rho?: number;
  p?: number;
  v?: Vec3;
  /** passive scalar */
  s?: number;
  /** mass fractions by species name */
  X?: Record<string, number>;
  /** With stars: the density below which a cell is ambient gas, not star. */
  cut?: number;
  /** `rho` and `cut` are fractions of this star's central density. */
  relativeTo?: string;
}

export interface RunSpec {
  /** null runs forever */
  tEnd?: number | null;
  checkpointDt?: number;
  tDyn?: number;
  startPaused?: boolean;
}

export interface ViewSpec {
  field?: number;
  log?: boolean;
  mode?: ViewMode;
  axis?: number;
  pitch?: number;
  /** the color ramp the setup opens with (a name from render/transfer COLORMAPS) */
  colormap?: string;
  /** the ramp run backwards */
  invert?: boolean;
  /** a color range the setup opens with and holds (both ends, hi above lo), not one fitted to the data */
  lo?: number;
  hi?: number;
  /** the volume view's camera distance, in box lengths */
  dist?: number;
  /** the volume view's least density drawn, a fraction of the way up the log range */
  minRho?: number;
  /** the volume view's fog opacity */
  opacity?: number;
  /** contours (isosurfaces in the volume view), how many, and how opaque the isosurfaces are */
  contours?: boolean;
  nContours?: number;
  /** a planet's air in many layers: the pressure (hPa) the view is cut at, or with atHeight its height (km) */
  level?: number;
  atHeight?: boolean;
  /** ... or on the globe the air in depth, and how many times taller than it is it is drawn */
  airVolume?: boolean;
  airHeight?: number;
  /** a planet's globe: as it looks from space, and how far (radians) the camera leans toward the horizon */
  fromSpace?: boolean;
  tilt?: number;
  surfaceOpacity?: number;
  /** the volume view's fog (off leaves the isosurfaces alone) */
  fog?: boolean;
}

// ---- parts ----

export interface MassPart {
  kind: 'mass';
  id?: string;
  /** G M */
  gm: number;
  pos?: Vec3;
  vel?: Vec3;
  /** softening length (at least two cells; absent: two cells) */
  soft?: number;
  /** sink radius (absent: the softening length; 0: none) */
  sink?: number;
  sinkRate?: number;
  massless?: boolean;
  fixed?: boolean;
  /** held on its orbit: moved by the other point masses, not by the gas */
  onOrbit?: boolean;
  /** moves with the gas: feels every force a parcel of the gas feels where it is (PointMass.withGas) */
  withGas?: boolean;
}

export interface OrbitPart {
  kind: 'orbit';
  id?: string;
  /** the two bodies, by id: point masses or stars */
  of: [string, string];
  /**
   * 'binary': both bodies about their center of mass, set at pericenter, speeds lowered for
   *   the softened pull (the binary accretion setup).
   * 'flyby': the second body on a parabola about the first, which stays at the origin (a
   *   tidal disruption in the star's rest frame).
   * 'collision': two stars on a parabola about their center of mass, started a few radii apart.
   */
  type: (typeof ORBIT_TYPES)[number];
  /** mass of the second body over the first: sets their masses ('binary': the total stays; 'flyby': the first stays) */
  q?: number;
  /** binary: semi-major axis and eccentricity */
  separation?: number;
  ecc?: number;
  /** binary: tilt of the orbit about the line through pericenter, degrees (3D) */
  incl?: number;
  /** binary: the orbit runs clockwise (2D) */
  retrograde?: boolean;
  /**
   * binary with a star first: the separation that makes that star this many times the size of
   * its Roche lobe (Eggleton 1983), in place of `separation`. 1 just fills it; above 1 it
   * overflows through L1 from the start.
   */
  fill?: number;
  /**
   * binary, circular: the run is in the frame turning with the orbit (Problem.rotation), so the
   * bodies start at rest in it. Off, they move about their center of mass.
   */
  corotating?: boolean;
  /**
   * binary, corotating: the frame follows the orbit, turning faster or slower to keep the line
   * of centers where it started as the orbit changes (gravity/bh_kick.wgsl follow_binary). The
   * line is the axis of the quadrupole of the stars' gas and the point masses.
   */
  track?: boolean;
  /**
   * binary, followed: once the mass no longer looks like a binary (a merger), the frame hands
   * over from following the orbit to coming to rest, over about an orbit, and the run carries on
   * in an inertial frame (gravity/bh_kick.wgsl follow_binary).
   */
  release?: boolean;
  /** flyby: tidal radius over pericenter distance */
  beta?: number;
  /** flyby: starting separation in tidal radii (never inside 1.5 pericenters) */
  start?: number;
  /** collision: pericenter over the sum of the two radii, and the starting separation in sums of radii */
  impact?: number;
  starts?: number;
  /** flyby: bin the debris by orbital energy about the second body (debris/debris.ts) */
  debris?: boolean;
}

export interface StarField {
  type: (typeof STAR_FIELD_TYPES)[number];
  /** plasma beta at the center (dipole, random) or Guillochon & McCourt's beta_M */
  beta: number;
  seed?: number;
  /** dipole, random: where the field ends, as a fraction of the central pressure (the field is
   * zero where the pressure is below it); the star's own if left out: 1% for a white dwarf or a
   * star from a table, 0 (the surface) for a polytrope */
  cut?: number;
  /** dipole, random: the taper of the vector potential, (p - p_cut) / (p_c - p_cut) or its square
   * root ('sqrt': B follows sqrt(p), so the plasma beta stays about the same out to the surface,
   * as in Guillochon & McCourt's fields); 'pressure' if left out */
  taper?: (typeof STAR_FIELD_TAPERS)[number];
}

export interface StarPart {
  kind: 'star';
  id?: string;
  /** a polytrope of index n, a cold white dwarf, or a planet of rock, iron or ice */
  type: (typeof STAR_TYPES)[number];
  /** polytrope: its index and radius, and either its mass or its central density */
  n?: number;
  radius?: number;
  mass?: number;
  rhoc?: number;
  /**
   * A point-mass core at its center (a giant's): `mass` of the star's mass is the core's and
   * the rest a polytropic envelope in balance with its own gravity and the core's softened
   * pull. `soft` is the core's softening length (default a twentieth of the radius).
   */
  core?: { mass: number; soft?: number };
  /**
   * A planet (problems/planet.ts; needs the ANEOS equation of state and physical units): a body
   * of `material` of mass `mass`, in balance along its adiabat from a surface at `surfaceT`
   * kelvin (default 2000). With `coreMaterial`, a core of that material holds `coreFraction` of
   * the mass (default 0.3). The two materials are the run's species, the mantle's first.
   */
  material?: string;
  coreMaterial?: string;
  coreFraction?: number;
  surfaceT?: number;
  pos?: Vec3;
  vel?: Vec3;
  /** passive scalar of its gas (default: spread over (0, 1] by its place among the stars) */
  dye?: number;
  /** mass fractions by species name */
  X?: Record<string, number>;
  field?: StarField;
}

export interface DiskPart {
  kind: 'disk';
  id?: string;
  /** the bodies it orbits, by id: point masses, stars, or both. The disk is centered on their center of mass and moves with it. */
  about: string[];
  /**
   * 'thin': a surface density with a cavity inside rIn and an outer taper, a Gaussian vertical
   *   profile of scale height cs / Omega, on circular orbits (the binary's disk).
   * 'balanced': a midplane density with tapers at rIn and rOut, in vertical balance with the
   *   softened potential, rotating as the pressure gradient asks (the magnetized disk).
   */
  profile: (typeof DISK_PROFILES)[number];
  rIn: number;
  rOut: number;
  /** surface density ('thin') or midplane density at r = 1 ('balanced'), and its slope in radius */
  sigma0: number;
  slope?: number;
  /**
   * A density profile of one's own in radius, as points (radius, density) in order of radius,
   * instead of sigma0, the slope and the tapers: the surface density ('thin') or the midplane
   * density ('balanced'). Between points the density is a power law of the radius (a straight
   * line where a point is zero); inside the first and outside the last there is no disk.
   */
  radial?: [number, number][];
  /**
   * Or the same as a formula of the radius `r`: "sigma0 * (r / rIn)^-1 * exp(-(r / rOut)^2)".
   * It may name r, rIn, rOut, sigma0, cs and H (the scale height cs / Omega at r), the numbers
   * pi and e, and the functions of setup/expr.ts. Where it is not a positive number there is no
   * disk. It wins over a table.
   */
  radialFn?: string;
  /**
   * A density profile of one's own in height, as points (height, density relative to the
   * midplane) in order of height, instead of the Gaussian ('thin') or the balance with the
   * potential ('balanced'). The same on both sides of the midplane, straight lines between
   * points, and the last point's value beyond it. Heights are in scale heights cs / Omega of
   * each radius, or in code lengths with `verticalIn: "length"`. Such a disk is not in vertical
   * balance unless the profile is: it settles as the run starts.
   */
  vertical?: [number, number][];
  /** Or the same as a formula of the height `z` above the midplane: "exp(-z^2 / 2)", "1 / cosh(z)^2". It wins over a table. */
  verticalFn?: string;
  verticalIn?: (typeof DISK_HEIGHTS)[number];
  /** sound speed */
  cs: number;
  /** density of the gas outside the disk, as a fraction of sigma0 ('thin') or absolute ('balanced') */
  floor?: number;
  /** a damping zone: from this radius out, at this rate per local orbit at the box's edge */
  damp?: { from: number; rate: number };
  /** poloidal field loops: plasma beta where two meet, each loop's span in radius as a factor, and how many */
  loops?: { beta: number; span: number; count: number };
  /** report the disk's stresses and MRI quality (Problem.disk) */
  stresses?: boolean;
}

export type Shape =
  | { type: 'sphere'; center?: Vec3; radius?: number; /** radius in finest cells, instead */ radiusCells?: number }
  /** `rotate`: degrees about its center, about x, then y, then z (in 2D, only z turns it) */
  | { type: 'box'; min: Vec3; max: Vec3; rotate?: Vec3 }
  /** the gas where (x - at) . normal < 0 */
  | { type: 'half'; normal: Vec3; at?: number }
  /**
   * A mesh file (plans/wind-tunnel.md 3.3; src/geometry): `file` by name (beside the setup
   * document, or dropped on the page) or URL, `node` the part of it (glTF node, OBJ group; all of
   * it if absent), `scale` a factor on its lengths or `fit` its longest side as a fraction of the
   * box (one of the two for STL, which has no units), `center` where its bounding box's center
   * (or, with `anchor` "origin", the file's origin) goes, `rotate` degrees about x, then y, then
   * z, `up` which of its axes is up
   */
  | { type: 'mesh'; file: string; node?: string; scale?: number; fit?: number; center?: Vec3; rotate?: Vec3; up?: (typeof MESH_UPS)[number]; anchor?: (typeof MESH_ANCHORS)[number] };
// SHAPE_TYPES names each shape, and nothing else.
const _shapes: [Shape['type']] extends [(typeof SHAPE_TYPES)[number]] ? ([(typeof SHAPE_TYPES)[number]] extends [Shape['type']] ? true : never) : never = true;
void _shapes;

export interface RegionPart {
  kind: 'region';
  id?: string;
  shape: Shape;
  rho?: number;
  p?: number;
  /** instead of p: this much energy in all, spread evenly over the region's cells */
  energy?: number;
  v?: Vec3;
  s?: number;
  X?: Record<string, number>;
  /**
   * With radiation transport: the radiation's energy density and flux inside the shape, instead
   * of those in equilibrium with the gas (radiation/init.ts). A beam is a flux of c times the
   * energy; with an `inflow` over the same shape, a lamp that shines for the whole run.
   */
  erad?: number;
  frad?: Vec3;
  /** cells the surface crosses take the share inside it, from this many samples a side */
  supersample?: number;
}

export interface ObstaclePart {
  kind: 'obstacle' | 'inflow';
  id?: string;
  shape: Shape;
  /**
   * An obstacle that moves (plans/wind-tunnel.md 6.1; geometry/motion.ts): `spin` (axis, a
   * point on it `about`, `rate` in radians per unit time), `slide` (`velocity`), `swing` (axis,
   * about, `amplitude` degrees, `period`, `phase`) or `path` (`pos` and `rotate` as formulas of
   * t). Rates may be formulas of t. A sphere or a box, on the uniform grid, for now
   */
  motion?: Motion;
  /** another obstacle (by id) whose motion this one's is made on top of: its pivots move with it */
  parent?: string;
  /**
   * On an adaptive mesh (setup/parts/surfaces.ts): `surface` (the default) refines every block
   * within `refineBand` finest cells of the obstacle's surface to `refineLevel` (the finest by
   * default), decided from its shape, not from the cells a coarse level has; `swept` the same
   * about everywhere its surface passes as it moves (a rotor's disk); `off` leaves it to the
   * flow's own refinement
   */
  refine?: (typeof REFINE_MODES)[number];
  refineBand?: number;
  refineLevel?: number;
}

/**
 * A galaxy's static potential about the box's center, in the plane z = 0 (gravity/galaxy.wgsl;
 * plans/hybrid-particles.md G4): a logarithmic dark halo of asymptotic circular speed v0, core
 * radius rc and flattening q; a Miyamoto-Nagai stellar disk of mass `mass`, scale length a and
 * height b; a Hernquist bulge of mass `mass` and scale a. Any may be left out. Masses in code units
 * (G from the setup). The gas in it is a flow's (galaxy-gas). At most one.
 */
export interface GalaxyPart {
  kind: 'galaxy';
  id?: string;
  halo?: { v0: number; rc: number; q?: number };
  disk?: { mass: number; a: number; b: number };
  bulge?: { mass: number; a: number };
  /**
   * Spiral arms: a logarithmic spiral potential of `arms` arms of pitch angle `pitch` (degrees),
   * static in the frame turning at the pattern speed (physics.rotation.omega's z), whose radial pull
   * at the arms is `strength` of the circular speed squared at r0 over R (5% is usual), tapered
   * inside rIn, of scale height zs in 3D, ramped up over `ramp` time units.
   */
  spiral?: { strength: number; arms: number; pitch: number; r0?: number; rIn?: number; zs?: number; ramp?: number };
  /**
   * Live stars (3D, with self-gravity): the disk and bulge as `count` and `bulgeCount` particles
   * (setup/parts/live_galaxy.ts) instead of a static potential, drawn from the same densities out
   * to rMax and, for the disk, zMax, with velocities that balance them (Hernquist 1993): the
   * disk's radial dispersion makes the stars' Toomre Q `toomre` at 8. Only the halo stays static.
   */
  live?: { count: number; bulgeCount?: number; toomre?: number; rMax?: number; zMax?: number; seed?: number };
}

/**
 * A relativistic star in equilibrium, of an evolving metric (physics.metric.evolve): the gas
 * p = K rho^gamma (gamma the ideal gas's) in balance with its own gravity, at the origin, with
 * G = c = 1. The gas and the metric are then evolved together (gr/coupled.ts): on the uniform grid, or
 * with an adaptive mesh the gas on its blocks and the metric on blocks of its own that follow them.
 * Two stars (an adaptive mesh): their data are solved for with both there (reference/star_pair.ts).
 */
export interface TovPart {
  kind: 'tov';
  id?: string;
  /** the central rest-mass density (1.28e-3: 1.4 solar masses with K = 100 and gamma = 2, in units of the solar mass) */
  rhoC?: number;
  /** the constant of p = K rho^gamma (100) */
  K?: number;
  /** the pressure the run starts with, as a fraction of the balanced one: a little less sets the star ringing, or tips one past the largest mass into collapse */
  pressure?: number;
  /** where its center starts ([0, 0, 0]) */
  pos?: [number, number, number];
  /** its speed along x, as a fraction of light's (0): the star and its metric boosted */
  vx?: number;
  /** its speed along y and along z (0) */
  vy?: number;
  vz?: number;
}

/** A black hole of an evolving metric (physics.metric.evolve): a puncture, with G = c = 1 and lengths from the origin. */
export interface PuncturePart {
  kind: 'puncture';
  id?: string;
  /** the puncture's mass parameter: the hole's mass is a little more with momentum, spin or company */
  mass?: number;
  pos?: Vec3;
  /** linear momentum */
  momentum?: Vec3;
  /** spin angular momentum, J (not J / M^2) */
  spin?: Vec3;
}

export interface FieldPart {
  kind: 'field';
  id?: string;
  /** a uniform field: its vector, or a strength along the axis drawn upward (y in 2D, z in 3D) */
  b?: Vec3;
  up?: number;
}

/**
 * Light particles (particles/particles.ts; plans/hybrid-particles.md part 1): `count` of them,
 * in a Plummer sphere of scale radius `radius` or a uniform ball of that radius (a disk in 2D),
 * at `pos` moving at `vel`. With `mass` 0 they are tracers, which pull on nothing; with a mass and
 * self-gravity they pull on the gas and on one another through the Poisson solve. 'virial' gives
 * each a velocity drawn from the Plummer sphere's own equilibrium (3D, Plummer only), else they
 * start at rest relative to `vel`.
 */
export interface ClusterPart {
  kind: 'cluster';
  id?: string;
  count: number;
  /** total mass (0: tracers) */
  mass?: number;
  profile?: (typeof CLUSTER_PROFILES)[number];
  radius: number;
  pos?: Vec3;
  vel?: Vec3;
  velocities?: (typeof CLUSTER_VELOCITIES)[number];
  /** which random draw */
  seed?: number;
}
export const CLUSTER_PROFILES = ['plummer', 'uniform'] as const;
export const CLUSTER_VELOCITIES = ['rest', 'virial'] as const;

export interface FlowPart {
  kind: 'flow';
  id?: string;
  /** a built-in initial condition (setup/parts/flows) */
  name: string;
  [param: string]: unknown;
}

export const TUNNEL_FLOORS = ['none', 'slip', 'fixed', 'moving'] as const;
export const TUNNEL_SIDES = ['slip', 'open', 'periodic'] as const;
export const AXES = ['x', 'y', 'z'] as const;

export interface TunnelPart {
  kind: 'tunnel';
  id?: string;
  /** the stream's speed (default 1) */
  speed?: number;
  /** the axis it flows along, toward + (default x) */
  axis?: (typeof AXES)[number];
  floor?: (typeof TUNNEL_FLOORS)[number];
  sides?: (typeof TUNNEL_SIDES)[number];
  /** the outlet's damping zone, as a fraction of the box's length (default 0.1; 0 for none) */
  sponge?: number;
  /** the stream's Mach number (default 0.1): its speed over the gas's sound speed */
  mach?: number;
  /** the gas's density (default 1) */
  rho?: number;
  /** cells held at the stream's state at the upstream face (default 2) */
  inlet?: number;
  /** the force coefficients' reference area (default: the first obstacle's shadow along the stream) and length */
  area?: number;
  length?: number;
  /**
   * A rotor's frame (plans/wind-tunnel.md section 5): the run turns at this angular velocity
   * about the stream's axis through the box's center (right-handed), so that a rotor there is
   * at rest. The stream, the inlet and the sponge's target are then U - Omega x r, and the cells
   * outside the cylinder the box holds are held at that state. 3D only
   */
  rotor?: number;
}

export type Part = MassPart | OrbitPart | StarPart | DiskPart | RegionPart | ObstaclePart | FieldPart | FlowPart | TunnelPart | ClusterPart | GalaxyPart | PuncturePart | TovPart;
export type PartKind = Part['kind'];

/** An option shown with the preset: a path into the document, and how the side bar presents it. */
export interface Featured {
  /** the path, or several that take the same value */
  path: string | string[];
  /** the name old links know it by (`p.<id>`) */
  id?: string;
  label?: string;
  tip?: string;
  min?: number;
  max?: number;
  step?: number;
  factor?: number;
  control?: 'number' | 'slider' | 'checkbox';
  /** the latitude or longitude (degrees) of a place on the Earth: with both featured, the side bar has a button that puts the viewer's own there */
  place?: 'lat' | 'lon';
  dims?: 1 | 2 | 3;
  /** shown in this unit with physical readouts: the code value times the featured value of id `times` */
  unit?: { label: string; times: string };
  unitChoices?: { label: string; value: number }[];
}

export interface SetupSpec {
  format: typeof SETUP_FORMAT;
  version: number;
  /** presets: the name links and tests use */
  id?: string;
  name?: string;
  /** its place in the preset list */
  group?: string;
  family?: string;
  familyName?: string;
  variant?: string;
  blurb?: string;
  /**
   * The long description: three paragraphs (what it is, for anyone; how it is set up and what it
   * assumes; references). Links are written [text](https://...). Not inherited through `extends`.
   */
  about?: string[];
  /** a preset this document gives only its differences from (resolved on load) */
  extends?: string;
  domain?: DomainSpec;
  physics?: PhysicsSpec;
  mesh?: MeshSpec;
  background?: BackgroundSpec;
  parts?: Part[];
  run?: RunSpec;
  view?: ViewSpec;
  featured?: (string | Featured)[];
}

/** An empty setup: the defaults of everything. */
export const emptySetup = (): SetupSpec => ({ format: SETUP_FORMAT, version: SETUP_VERSION });

/** Read a value at a dotted path ('parts.2.ecc'); undefined where the path leads nowhere. */
export function getPath(o: unknown, path: string): unknown {
  let at = o as Record<string, unknown> | undefined;
  for (const key of path.split('.')) {
    if (at === null || typeof at !== 'object') return undefined;
    at = at[key] as Record<string, unknown> | undefined;
  }
  return at;
}

/** Set a value at a dotted path, making objects on the way (never through a prototype). */
export function setPath(o: object, path: string, value: unknown): void {
  const keys = path.split('.');
  let at = o as Record<string, unknown>;
  for (let i = 0; i < keys.length; i++) {
    const key = keys[i];
    if (key === '__proto__' || key === 'constructor' || key === 'prototype') return;
    if (i === keys.length - 1) {
      if (value === undefined) delete at[key];
      else at[key] = value;
      return;
    }
    if (at[key] === null || typeof at[key] !== 'object') {
      // Nothing to remove where the path leads nowhere: no objects are made on the way.
      if (value === undefined) return;
      at[key] = /^\d+$/.test(keys[i + 1]) ? [] : {};
    }
    at = at[key] as Record<string, unknown>;
  }
}

export const cloneSetup = <T>(s: T): T => JSON.parse(JSON.stringify(s)) as T;

/** A featured entry in full. */
export const featuredOf = (f: string | Featured): Featured => (typeof f === 'string' ? { path: f } : f);
export const featuredPaths = (f: Featured): string[] => (Array.isArray(f.path) ? f.path : [f.path]);
/** The id a featured option goes by: its own, or its path's last key. */
export const featuredId = (f: Featured): string => f.id ?? featuredPaths(f)[0].split('.').pop()!;
