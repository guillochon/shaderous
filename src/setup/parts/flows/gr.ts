// Gas around a black hole, for a run with general relativity (docs/numerics.md section 31;
// gr/metric.wgsl): the two steady solutions the solver is checked against
// (reference/gr_solutions.ts, validation/gr.ts). Both are built in float64 in Boyer-Lindquist
// coordinates and carried to the run's Cartesian Kerr-Schild ones; the hole is the setup's
// (physics.metric), and lengths are in units of G M / c^2 for a hole of mass 1.
//   gr-torus: the Fishbone-Moncrief torus, gas in circular orbits of constant u_phi u^t and
//     entropy, in balance between pressure, rotation and the hole's gravity, in thin gas at
//     rest to the observers of the slicing (which falls in).
//   gr-torus-field: the same torus with a loop of weak field inside it, along its surfaces of
//     constant density, from which the magnetorotational instability grows.
//   gr-bondi: the Bondi-Michel flow, the transonic radial inflow onto a hole without spin.
// Velocities go out as those of the slicing's observers, v = u~ / W (SimConfig.metric).
import type { Prim } from '../../../problems/types';
import { metricAt, type BlackHole, type MetricAt } from '../../../reference/gr_metric';
import { bondi, fmTorus } from '../../../reference/gr_solutions';
import { kinematics, type GrPrim } from '../../../reference/grmhd';
import type { FlowContext, FlowDef } from '../flow';

/** A setup's cell from the reference's gas at a point of the metric. */
export function grCell(q: GrPrim, m: MetricAt, s = 0): Prim {
  const lu = m.l[0] * q.u[0] + m.l[1] * q.u[1] + m.l[2] * q.u[2];
  const W = Math.sqrt(1 + q.u[0] ** 2 + q.u[1] ** 2 + q.u[2] ** 2 + 2 * m.H * lu * lu);
  return { rho: q.rho, vx: q.u[0] / W, vy: q.u[1] / W, vz: q.u[2] / W, p: q.p, s };
}

/** The setup's hole and its place. */
function holeOf(ctx: FlowContext): { bh: BlackHole; pos: readonly [number, number, number] } {
  const m = ctx.spec.physics?.metric ?? {};
  const mass = m.mass ?? 1;
  // (The document's spin is a / M.)
  return { bh: { mass, spin: (m.spin ?? 0) * mass }, pos: m.pos ?? [0, 0, 0] };
}

/**
 * A flow about the hole from its cell at a place from the hole in Cartesian Kerr-Schild
 * coordinates: as it is on a Cartesian grid; in an axisymmetric (R, z) run the plane y = 0, the
 * velocity along (R, z, phi) (gr/metric.wgsl gr_xc).
 */
function aboutHole(ctx: FlowContext, pos: readonly [number, number, number], cell: (at: [number, number, number]) => Prim) {
  if (ctx.spec.domain?.geometry !== 'cylindrical') return (x: number, y: number, z: number) => cell([x - pos[0], y - pos[1], z - pos[2]]);
  return (x: number, y: number) => {
    const q = cell([x - pos[0], 0, y - pos[1]]);
    return { ...q, vy: q.vz, vz: q.vy };
  };
}

const GENERAL = { fact: 'physics.relativity', is: 'general', reason: 'Gas around a black hole: turn on general relativity' };

interface TorusFlow { rIn: number; peak: number; rhoAir: number; pAir: number; tilt: number }

type V3 = [number, number, number];
/**
 * The turn about the x axis that tilts the torus's axis from the hole's by `deg` degrees (toward
 * -y), and its inverse. The torus is built about the hole's axis and carried over by the turn,
 * its u~ with it: an equilibrium only for a hole without spin, as a tilted torus is meant to be
 * (the hole's spin drags it around: Fragile et al. 2007).
 */
function tilted(deg: number): { to: (v: V3) => V3; from: (v: V3) => V3 } {
  const c = Math.cos((deg * Math.PI) / 180);
  const s = Math.sin((deg * Math.PI) / 180);
  return { to: (v) => [v[0], c * v[1] - s * v[2], s * v[1] + c * v[2]], from: (v) => [v[0], c * v[1] + s * v[2], -s * v[1] + c * v[2]] };
}

const torus: FlowDef<TorusFlow & Record<string, number | boolean>> = {
  name: 'gr-torus',
  label: 'Torus around a black hole (Fishbone-Moncrief)',
  tip: 'For a run with general relativity: a torus of gas in circular orbits around the hole, of constant angular momentum (u_phi u^t) and entropy, in balance between its pressure, its rotation and the hole’s gravity. The density is 1 at the pressure maximum. Around it, thin gas at rest to the observers of the slicing, its density falling as r^-3/2, which falls into the hole. Lengths are in units of the hole’s mass (G = c = 1)',
  wholeBox: true,
  requires: [GENERAL],
  fields: {
    rIn: { label: 'Inner edge', default: 8, min: 2, max: 1e3, step: 0.25, tip: 'Radius of the torus’s inner edge in the equatorial plane, in units of the hole’s mass. It must lie outside the cusp of the torus’s equipotentials, which is itself outside the innermost stable orbit (the defaults suit a hole without spin; around one of spin 0.94 an edge at 5 with the maximum at 1.8 times that does)' },
    peak: { label: 'Pressure maximum / inner edge', default: 1.75, min: 1.05, max: 10, step: 0.05, tip: 'Radius of the pressure maximum, where the gas is on the circular orbit of a free particle, over that of the inner edge. The larger, the larger and hotter the torus' },
    rhoAir: { label: 'Density of the thin gas at r = M', default: 1e-6, min: 1e-12, max: 1e-2, factor: 2, tip: 'Density of the gas outside the torus at r = M, falling as r^-3/2 (the torus’s peak is 1)' },
    pAir: { label: 'Pressure of the thin gas at r = M', default: 1e-9, min: 1e-16, max: 1e-3, factor: 2, tip: 'Its pressure at r = M, falling as r^-5/2' },
    tilt: { label: 'Tilt', default: 0, min: 0, max: 90, step: 5, tip: 'Angle in degrees between the torus’s axis and the hole’s spin, in a 3D run. A tilted torus around a spinning hole is not in balance: the hole’s spin drags its orbits around, the inner parts fastest, and the torus warps and precesses' },
  },
  issues: (ctx, q) => {
    const { bh } = holeOf(ctx);
    if (q.tilt !== 0 && ctx.spec.domain?.geometry === 'cylindrical') return 'a tilted torus is not axisymmetric: it needs a 3D run';
    try {
      fmTorus({ mass: 1, spin: bh.spin / bh.mass }, { rIn: q.rIn, rMax: q.rIn * q.peak, gamma: 4 / 3 });
    } catch (e) {
      return e instanceof Error ? e.message : String(e);
    }
    return null;
  },
  init: (ctx, q) => {
    const { bh, pos } = holeOf(ctx);
    const gamma = ctx.eos.params.gamma;
    // (Radii in units of the hole's mass.)
    const t = fmTorus(bh, { rIn: q.rIn * bh.mass, rMax: q.rIn * q.peak * bh.mass, gamma });
    const turn = tilted(q.tilt);
    return aboutHole(ctx, pos, (at) => {
      const m = metricAt(bh, at);
      const g = q.tilt ? t.at(turn.from(at)) : t.at(at);
      if (g) return grCell(q.tilt ? { ...g, u: turn.to(g.u) } : g, m, 1);
      const r = Math.max(m.r / bh.mass, 0.1);
      return { rho: q.rhoAir * r ** -1.5, vx: 0, vy: 0, vz: 0, p: q.pAir * r ** -2.5, s: 0 };
    });
  },
};

/**
 * The torus with a poloidal loop of field, from the vector potential A_phi = max(rho - cut, 0)
 * (rho the torus's density, 1 at its peak), as the test runs of accretion onto black holes start
 * (Porth et al. 2019): B = grad A_phi x grad phi, the run's B^i (gr/metric.wgsl; the metric's
 * determinant is 1). Its strength: the largest gas pressure over the largest b^2 / 2 in the
 * equatorial plane is `beta`.
 */
const torusField: FlowDef<TorusFlow & { beta: number; cut: number } & Record<string, number | boolean>> = {
  name: 'gr-torus-field',
  label: 'Magnetized torus around a black hole',
  tip: 'For a run with general relativity: the Fishbone-Moncrief torus with a loop of weak magnetic field inside it, along its surfaces of constant density. The orbits shear the field, the magnetorotational instability grows within a few turns, and the turbulence it drives carries angular momentum outward: the gas accretes onto the hole.',
  wholeBox: true,
  requires: [GENERAL],
  issues: (ctx, q) => torus.issues!(ctx, q),
  init: (ctx, q) => torus.init!(ctx, q),
  fields: {
    ...torus.fields,
    beta: { label: 'Gas over magnetic pressure', default: 100, min: 1, max: 1e6, factor: 2, tip: 'The largest gas pressure in the torus over the largest magnetic pressure (b² / 2) in its equatorial plane: 100 in the standard runs' },
    cut: { label: 'Density where the field ends', default: 0.2, min: 0.01, max: 0.9, step: 0.05, tip: 'The loop fills the torus where its density is above this share of the peak' },
  },
  potential: (ctx, q) => {
    const { bh, pos } = holeOf(ctx);
    const gamma = ctx.spec.physics?.eosParams?.gamma ?? 5 / 3;
    const t = fmTorus(bh, { rIn: q.rIn * bh.mass, rMax: q.rIn * q.peak * bh.mass, gamma });
    const aphi = (at: [number, number, number]) => Math.max((t.at(at)?.rho ?? 0) - q.cut, 0);
    // The equatorial plane: B^z = (1 / R) d A_phi / d R, and b^2 with the torus's own motion.
    let b2 = 0;
    let pMax = 0;
    const r0 = q.rIn * bh.mass;
    for (let i = 1; i < 2000; i++) {
      const R = r0 * (1 + (4 * q.peak * i) / 2000);
      const g = t.at([R, 0, 0]);
      if (!g) continue;
      const h = 1e-5 * R;
      const bz = (aphi([R + h, 0, 0]) - aphi([R - h, 0, 0])) / (2 * h * R);
      b2 = Math.max(b2, kinematics({ ...g, B: [0, 0, bz] }, metricAt(bh, [R, 0, 0])).b2);
      pMax = Math.max(pMax, g.p);
    }
    const k = b2 > 0 ? Math.sqrt((2 * pMax) / (q.beta * b2)) : 0;
    // (An (R, z) run: the potential about the axis is its third component, at (R, 0, z).)
    if (ctx.spec.domain?.geometry === 'cylindrical') {
      return (x, y) => {
        const R = x - pos[0];
        return [0, 0, R > 0 ? (k * aphi([R, 0, y - pos[1]])) / R : 0];
      };
    }
    // (A tilted torus: its loop about its own axis.)
    const turn = tilted(q.tilt);
    return (x, y, z) => {
      const at = turn.from([x - pos[0], y - pos[1], z - pos[2]]);
      const R2 = at[0] * at[0] + at[1] * at[1];
      if (!(R2 > 0)) return [0, 0, 0];
      const a = (k * aphi(at)) / R2;
      return turn.to([-a * at[1], a * at[0], 0]);
    };
  },
};

interface BondiFlow { rCrit: number; K: number }

const inflow: FlowDef<BondiFlow & Record<string, number | boolean>> = {
  name: 'gr-bondi',
  label: 'Radial inflow onto a black hole (Bondi-Michel)',
  tip: 'For a run with general relativity and a hole without spin: the steady, adiabatic, radial inflow that passes through the sound speed at the sonic radius and falls through the horizon. Give the hole an outer radius (physics.metric.outer) a few cells inside the box faces: the cells beyond it are held at this flow, which feeds the box',
  wholeBox: true,
  requires: [GENERAL],
  fields: {
    rCrit: { label: 'Sonic radius', default: 8, min: 2.5, max: 1e4, step: 0.5, tip: 'Where the inflow reaches the sound speed, in units of the hole’s mass' },
    K: { label: 'Entropy K', default: 1, min: 1e-6, max: 1e6, factor: 2, tip: 'p = K rho^gamma: it sets the density’s scale (the flow’s shape does not depend on it)' },
  },
  issues: (ctx) => (holeOf(ctx).bh.spin !== 0 ? 'the Bondi-Michel flow is for a hole without spin' : null),
  init: (ctx, q) => {
    const { bh, pos } = holeOf(ctx);
    const flow = bondi(bh, { rCrit: q.rCrit * bh.mass, K: q.K, gamma: ctx.eos.params.gamma });
    return aboutHole(ctx, pos, (at) => grCell(flow(at), metricAt(bh, at)));
  },
};

export const flows = [torus, torusField, inflow];
