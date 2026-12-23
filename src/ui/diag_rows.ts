// The diagnostics panel's rows (ui/app.ts): what each measures, which runs show it, and in which of
// the two columns.

import { airMeasure, type Measure } from './units_view';

/** What a run must have for a row to be shown (app.ts diagGroups); 'all' rows always are. */
export type DiagGroup =
  | 'all' | 'gas' | 'mach' | 'floors' | 'box' | 'burn' | 'liquid' | 'comoving' | 'radiation' | 'stars' | 'starlight'
  | 'metric' | 'vacuum' | 'w' | 'v' | 'u' | 'globe' | 'air' | 'field' | 'hole' | 'disk';
/**
 * [group, the column it prefers (0 left, 1 right: balanceColumns), label (in tooltips), the label as TeX
 * (what the panel shows), CSV column, measure (the field's in code units), tooltip, a count].
 */
export type DiagRow = [DiagGroup, 0 | 1, string, string, string, Measure, string, boolean?];
/** The rows, in the order of the CSV's columns (app.ts diagValues gives their values in it). */
export const DIAG_ROWS: DiagRow[] = [
  ['all', 0, 't', 't', 't', 'time', 'Time'],
  ['all', 0, 'dt', '\\Delta t', 'dt', 'time', 'Timestep'],
  ['all', 0, 'steps', '\\text{steps}', 'steps', null, 'Steps taken', true],
  ['gas', 0, 'mass', 'M', 'mass', 'mass', 'Total mass'],
  ['mach', 0, 'Mach', '\\mathcal{M}_\\mathrm{max}', 'max_mach', null, 'Maximum Mach number'],
  ['floors', 0, 'floor', '\\text{floor}', 'floored_cells', null, 'Cells at the density or pressure floor (emptied voids, usually)', true],
  ['floors', 0, 'Jeans', '\\text{Jeans}', 'jeans_unresolved_cells', null, 'Cells whose thermal Jeans length is under 4 cells. With the Jeans floor on these are the cells it is holding up', true],
  ['box', 1, 'p x', 'p_x', 'p_x', 'momentum', 'Total x momentum'],
  ['box', 1, 'p y', 'p_y', 'p_y', 'momentum', 'Total y momentum'],
  ['box', 1, 'p z', 'p_z', 'p_z', 'momentum', 'Total z momentum'],
  ['gas', 1, 'E kin', 'E_\\mathrm{kin}', 'e_kin', 'energy', 'Kinetic energy'],
  ['gas', 1, 'E int', 'E_\\mathrm{int}', 'e_int', 'energy', 'Internal energy'],
  ['box', 1, 'E grav', 'E_\\mathrm{grav}', 'e_grav', 'energy', 'Gravitational energy'],
  ['gas', 1, 'E tot', 'E_\\mathrm{tot}', 'e_tot', 'energy', 'Total energy (with a magnetic field, its energy included)'],
  ['burn', 0, 'L nuc', 'L_\\mathrm{nuc}', 'l_nuc', 'power', 'Nuclear heating: the energy burning released per unit time over the last step, summed over the gas'],
  ['liquid', 0, 'δρ max', '\\delta\\rho_\\mathrm{max}', 'rho_deviation', null, 'A liquid: the largest departure of its density from the reference, |ρ / ρ₀ − 1|. It is about the Mach number squared, and is the error of treating the flow as incompressible: raise the sound speed to lower it'],
  ['comoving', 1, 'LI resid', '\\text{LI}', 'layzer_irvine', null, 'Comoving coordinates: the Layzer-Irvine check. The equations keep K + U + W plus the time integral of H (2K + W + 3P) at its starting value; this is how far it has moved, over K + U + |W| now. It measures the scheme’s energy error, falling with resolution (docs/numerics.md section 22)'],
  ['radiation', 0, 'L rad', 'L_\\mathrm{rad}', 'l_rad', 'power', 'Luminosity: the radiation energy leaving through the open faces of the box per unit time, averaged over the time since the readout before (summed step by step, so nothing between readouts is missed). Its history is the bolometric light curve, as seen at the box’s edge: light takes the box’s size over the reduced speed of light to get there'],
  ['radiation', 1, 'E rad', 'E_\\mathrm{rad}', 'e_rad', 'energy', 'Radiation energy in the box'],
  ['radiation', 1, 'E esc', 'E_\\mathrm{esc}', 'e_escaped', 'energy', 'Radiation energy that has left through the open faces of the box since the run started'],
  ['radiation', 0, 'T rad', 'T_\\mathrm{rad}', 't_rad_max', 'temperature', 'Largest radiation temperature, (E / a)^(1/4), of any cell'],
  ['radiation', 0, 'ĉ slow', '\\hat{c}\\,\\text{slow}', 'chat_slow_cells', null, 'Cells where the gas’s speed plus its sound speed is over a third of the reduced speed of light: raise the reduced speed of light if this is not zero', true],
  ['stars', 0, 'N★', 'N_\\star', 'stars', null, 'Stars made from the gas: sink particles, which keep taking it, or (a galaxy’s) stellar populations born at once by the Schmidt law', true],
  ['stars', 1, 'M★', 'M_\\star', 'star_mass', 'mass', 'Mass in stars'],
  ['stars', 0, 'SFE', '\\text{SFE}', 'sfe', null, 'Star formation efficiency: the stars’ share of the mass in the box, gas and stars'],
  ['stars', 1, 'Ṁ★', '\\dot{M}_\\star', 'star_mdot', [1, 0, -1], 'Rate the stars gain mass, all together, averaged over the time since the readout before: with stellar populations, the star formation rate'],
  ['starlight', 0, 'L★', 'L_\\star', 'star_lum', 'power', 'The stars’ accretion luminosity, all together: f_acc G Σ M Ṁ / R_*, averaged over the time since the readout before'],
  ['stars', 1, '★ max', 'M_\\star^\\mathrm{max}', 'star_mass_max', 'mass', 'Mass of the most massive star'],
  ['metric', 0, 'H', '\\mathcal{H}', 'metric_ham', null, 'An evolving metric: the Hamiltonian constraint left over, as a norm over the metric’s cells (read every 1 M). The true metric keeps it at zero; it is the error of the run, and one that grows without end is a run going wrong'],
  ['metric', 1, 'M', '\\mathcal{M}^i', 'metric_mom', null, 'An evolving metric: the momentum constraint left over, as a norm over the metric’s cells'],
  ['metric', 0, 'α min', '\\alpha_\\mathrm{min}', 'metric_lapse_min', null, 'An evolving metric: the least lapse. At a puncture it falls from its start to about 0.02 to 0.1 and stays there; at the center of a star it is 0.67 for 1.4 solar masses, and falls toward 0 as one collapses'],
  ['vacuum', 1, 'blocks', '\\text{blocks}', 'metric_blocks', null, 'An evolving metric: blocks of 16³ cells in its mesh now', true],
  ['metric', 0, 'M hole 1', 'M_1', 'metric_mass_1', null, 'An evolving metric: the mass of the first hole, from its horizon’s area and spin (found every 2 M); once the two are within one horizon, that one’s. With a star: the mass of the hole it collapsed to, once a horizon is found'],
  ['vacuum', 1, 'M hole 2', 'M_2', 'metric_mass_2', null, 'An evolving metric: the mass of the second hole, from its horizon'],
  ['vacuum', 0, 'a hole 1', 'a_1', 'metric_spin_1', null, 'An evolving metric: the first hole’s spin J / M² along z, from its horizon (the merged hole’s once there is one)'],
  ['vacuum', 1, 'sep', '\\text{sep}', 'metric_separation', null, 'An evolving metric: the coordinate distance between the two punctures'],
  ['vacuum', 0, 'r |ψ4|', 'r|\\psi_4|', 'metric_psi4_22', null, 'An evolving metric: the size of the l = 2, m = 2 part of the outgoing wave ψ4 on the sphere where it is read (5/6 of the wave zone’s radius), times that radius'],
  ['vacuum', 1, 'r Re ψ4', 'r\\mathrm{Re}\\psi_4', 'metric_psi4_22_re', null, 'An evolving metric: the waveform, the real part of the l = 2, m = 2 part of ψ4 on the sphere where it is read, times that radius. Its graph is the wave as a detector on that sphere would record it (at the time it passes the sphere, not the retarded time)'],
  ['vacuum', 0, 'r Im ψ4', 'r\\mathrm{Im}\\psi_4', 'metric_psi4_22_im', null, 'An evolving metric: the imaginary part of the same mode, the other polarization, a quarter of a cycle behind the real part for an orbit'],
  ['vacuum', 1, 'E gw', 'E_\\mathrm{gw}', 'metric_radiated', null, 'An evolving metric: the energy the wave’s l = 2 parts have carried through that sphere so far, as a fraction of the mass at the start'],
  ['w', 1, 'p w', 'p_w', 'p_w', 'momentum', 'A box of more than three dimensions: total momentum along w, the fourth axis'],
  ['v', 1, 'p v', 'p_v', 'p_v', 'momentum', 'A box of five or six dimensions: total momentum along v, the fifth axis'],
  ['u', 1, 'p u', 'p_u', 'p_u', 'momentum', 'A box of six dimensions: total momentum along u, the sixth axis'],
  ['w', 0, 'M rms', '\\mathcal{M}_\\mathrm{rms}', 'mach_rms', null, 'A box of more than three dimensions: the root mean square of the Mach number over its cells, with the velocity along every axis'],
  ['globe', 0, 'v max', 'v_\\mathrm{max}', 'wind_max', 'velocity', 'A globe: the fastest wind'],
  ['globe', 0, 'ζ max', '\\zeta_\\mathrm{max}', 'vorticity_max', 'rate', 'A globe: the largest vorticity of the wind, whichever way it turns'],
  ['globe', 1, 'L', 'L', 'angular_momentum', [1, 2, -1], 'A globe: the angular momentum of the layer about the planet’s axis, the planet’s own turning included. Without friction it is conserved: a change is the error of the solver'],
  ['globe', 1, 'Z', 'Z', 'enstrophy', [0, 2, -2], 'A globe: the enstrophy, half the square of the vorticity (the planet’s spin included) over the depth, summed over the ground. The flow winds it into finer and finer threads, and it is lost at the size of a cell'],
  ['air', 0, 'p low', 'p_\\mathrm{low}', 'ground_pressure_min', airMeasure(0, false), 'A planet’s air in many layers: the lowest pressure at the ground, in hPa: the deepest storm’s'],
  ['field', 1, 'E mag', 'E_\\mathrm{mag}', 'e_mag', 'energy', 'Magnetic energy, the sum of B² / 2 over the cells (code units: B_Gauss = √(4π) B)'],
  ['field', 0, '|B| max', '|B|_\\mathrm{max}', 'b_max', null, 'Largest field strength at a cell center (code units: B_Gauss = √(4π) B)'],
  ['field', 0, 'β min', '\\beta_\\mathrm{min}', 'beta_min', null, 'Least plasma beta, 2p / B², of any cell: below 1 the field’s pressure dominates the gas’s'],
  ['field', 1, '∇·B', '\\nabla\\!\\cdot\\!B', 'div_b', null, 'Largest |div B| dx of any cell, over the largest |B|: constrained transport keeps it at float32 round-off (about 1e-7)'],
  ['hole', 0, 'Ṁ hole', '\\dot{M}_\\mathrm{H}', 'hole_mdot', null, 'Rest mass falling through the black hole’s horizon per unit time (summed over a shell two cells thick just outside it)'],
  ['hole', 1, 'Φ hole', '\\Phi_\\mathrm{H}', 'hole_flux', null, 'Half the absolute magnetic flux through the horizon: the flux of one hemisphere of a field threading the hole'],
  ['hole', 0, 'φ hole', '\\phi_\\mathrm{H}', 'hole_phi', null, 'Φ hole / √Ṁ hole, the dimensionless flux on the hole: a magnetically arrested disk saturates near 15 in these units (50 in Gaussian ones)'],
  ['hole', 1, 'Ė hole', '\\dot{E}_\\mathrm{H}', 'hole_edot', null, 'Energy (rest mass included) falling through the horizon per unit time: 1 − Ė / Ṁ is the efficiency of the accretion'],
  ['hole', 0, 'L̇ hole', '\\dot{L}_\\mathrm{H}', 'hole_ldot', null, 'Angular momentum about the hole’s spin axis falling through the horizon per unit time'],
  ['disk', 0, 'α M', '\\alpha_\\mathrm{M}', 'alpha_maxwell', null, 'Maxwell α: a disk’s Maxwell stress −B_R B_φ summed over the disk between the sink and the damping zone, over its summed pressure: the Shakura-Sunyaev α the field carries. MRI turbulence gives some 0.01 to 0.1'],
  ['disk', 0, 'α R', '\\alpha_\\mathrm{R}', 'alpha_reynolds', null, 'Reynolds α: as the Maxwell α, for the Reynolds stress ρ v_R δv_φ, with δv_φ the orbital speed less the softened Keplerian one: typically a quarter to a half of the Maxwell stress in MRI turbulence'],
  ['disk', 1, 'Q z', 'Q_z', 'q_z', null, 'Mass-weighted mean over the disk of the MRI quality factor 2π |B_z| / (√ρ Ω dx): cells across the fastest-growing wavelength. Above about 8 the MRI grows at its proper rate (Hawley, Guan & Krolik 2011)'],
  ['disk', 1, 'Q φ', 'Q_\\phi', 'q_phi', null, 'As Q z, for the field along the orbit. Above about 20 the turbulence is resolved'],
];
/** A row's index, by its CSV column. */
export const diagRow = (csv: string): number => DIAG_ROWS.findIndex((r) => r[4] === csv);
/**
 * The order the panel shows the rows in, by index: DIAG_ROWS's, but for a box of more than three
 * dimensions' rows, its momenta along w, v, u under p z and its rms Mach number under the largest.
 */
export const DIAG_ORDER: number[] = (() => {
  const moved = ['mach_rms', 'p_w', 'p_v', 'p_u'].map(diagRow);
  const o = DIAG_ROWS.map((_, i) => i).filter((i) => !moved.includes(i));
  o.splice(o.indexOf(diagRow('max_mach')) + 1, 0, moved[0]);
  o.splice(o.indexOf(diagRow('p_z')) + 1, 0, ...moved.slice(1));
  return o;
})();
/**
 * The two columns of the panel for the groups a run has: each row in the column it prefers, then
 * the last rows of the longer column moved to the foot of the other until they differ by one at most.
 */
export function diagColumns(groups: ReadonlySet<DiagGroup>): [number[], number[]] {
  const shown = DIAG_ORDER.filter((i) => groups.has(DIAG_ROWS[i][0]));
  const cols: [number[], number[]] = [shown.filter((i) => DIAG_ROWS[i][1] === 0), shown.filter((i) => DIAG_ROWS[i][1] === 1)];
  const [long, short] = cols[0].length > cols[1].length ? cols : [cols[1], cols[0]];
  short.push(...long.splice(long.length - Math.floor((long.length - short.length) / 2)));
  return cols;
}

const MASS_RATE: Measure = [1, 0, -1];
const ANGULAR_MOMENTUM: Measure = [1, 2, -1];
const FORCE: Measure = [1, 1, -2];
const TORQUE: Measure = [1, 2, -2];
const DIMENSIONLESS: Measure = [0, 0, 0];
/** One field of a sink or a body: [CSV suffix (null: panel only), label, its TeX, tooltip, measure]; no label: CSV only. */
export type PartField = [string | null, string, string, string, Measure];
const xyz = (name: string, title: string, measure: Measure): PartField[] =>
  (['x', 'y', 'z'] as const).map((a) => [`${name}_${a}`, '', '', `${title}, ${a}`, measure]);
/**
 * Each sink's columns, one set per point mass that has been in the run. The rates are averaged over
 * the time since the readout before.
 */
export const SINK_FIELDS: PartField[] = [
  ['mass', 'M', 'M', 'Mass, with the gas it has taken in', 'mass'],
  ['mdot', 'Ṁ', '\\dot{M}', 'Accretion rate', MASS_RATE],
  ['accreted', 'ΔM', '\\Delta M', 'Gas mass taken in so far', 'mass'],
  [null, 'Δp', '\\Delta p', 'Momentum the accreted gas brought in (magnitude)', 'momentum'],
  [null, 'ΔL', '\\Delta L', '', ANGULAR_MOMENTUM], // its title depends on the dimension: app.ts colTitle
  ...xyz('p_acc', 'Momentum the accreted gas brought in', 'momentum'),
  ...xyz('l_acc', 'Angular momentum the accreted gas brought in, about the sink in its rest frame', ANGULAR_MOMENTUM),
  ...xyz('f_acc', 'Rate the accreted gas brings momentum in', FORCE),
  ...xyz('torque_acc', 'Rate the accreted gas brings angular momentum in', TORQUE),
  ...xyz('pos', 'Position from the box center', 'length'),
  ...xyz('vel', 'Velocity', 'velocity'),
];
/**
 * Each body's columns (Diagnostics.bodies: forces on the setup's obstacles, hydro/forces.ts), one
 * set per body. The coefficients need a reference (a tunnel's): without one they are blank.
 */
export const BODY_FIELDS: PartField[] = [
  ['cd', 'C_d', 'C_d', 'Drag coefficient: the force along the stream over rho U^2 A / 2', DIMENSIONLESS],
  ['cl', 'C_l', 'C_l', 'Lift coefficient: the force along the lift axis over rho U^2 A / 2', DIMENSIONLESS],
  ['cp', 'C_p', 'C_p', 'Power coefficient, in a rotor’s frame: Omega times the torque about the axis over rho U^3 pi R^2 / 2 (positive for a turbine; the Betz limit is 0.593)', DIMENSIONLESS],
  ['fx', 'F_x', 'F_x', 'Force the gas exerts on the body, x', FORCE],
  ['fy', 'F_y', 'F_y', 'Force the gas exerts on the body, y', FORCE],
  ['fz', 'F_z', 'F_z', 'Force the gas exerts on the body, z', FORCE],
  ['torque', 'τ', '\\tau', 'Torque the gas exerts on the body about its point (z in 2D; magnitude in 3D)', TORQUE],
  ...xyz('f_visc', 'Viscosity’s part of the force', FORCE),
  ...xyz('torque', 'Torque about the body’s point', TORQUE),
];
