// A galaxy's gas disk (plans/hybrid-particles.md G4.3): isothermal gas of sound speed cs in the
// setup's galaxy potential (its galaxy part: gravity/galaxy.ts), in exact equilibrium with it.
//
// The surface density is exponential, Sigma(R) = sigma0 exp(-R / rd), tapered inside rIn and
// outside rOut by exp(-(rIn / R)^4) and exp(-(R / rOut)^8). In 3D the gas is in vertical balance
// at every radius, rho = rho_mid(R) exp(-(Phi(R, z) - Phi(R, 0)) / cs^2), which is exact for an
// isothermal gas without self-gravity, and rho_mid is set so that the column is Sigma: the
// vertical integral of that exponential is found once per radius on a table. The rotation
// v_phi^2 = R dPhi/dR (R, 0) + cs^2 dln(rho_mid)/dln(R) then balances the radial forces at every
// height, since dln(rho)/dR at height z differs from the midplane's by exactly the difference of
// the potential's radial pull there, over cs^2: the disk rotates on cylinders. In 2D the same with
// Sigma as the density. The ambient gas is the same balance at `ambient` times the disk's midplane
// density at one scale length (not the center's, which a bulge makes thousands of times higher),
// so the whole box starts in equilibrium. In 3D each cell takes its density's mean over its height
// on the finest level (Simpson's rule): where the disk is thinner than a cell, near the center,
// a sample at the cell's center would miss it (with an even number of cells the midplane is a
// face) or overstate it. In a rotating frame (physics.rotation, about z)
// the velocities are the frame's: Omega R less.
//
// Beyond dampFrom the gas is relaxed toward that state (hydro/damping.wgsl), more strongly toward
// the box's edge, at dampRate times per local orbit there: the rotating gas in the corners of a
// square box would otherwise stream out through its faces and none come back.
import type { FlowContext, FlowDef } from '../flow';
import { galaxyOf } from '../galaxy';
import { galaxyPhi, galaxyVc2, type GalaxySpec } from '../../../gravity/galaxy';
import { f32 } from '../disk';

/** Radii of the table rho_mid(R) is interpolated from. */
const TABLE = 2048;
/** Nodes of the damping zone's piecewise-linear rho_mid(R) in WGSL. */
const DAMP_NODES = 48;

interface GalaxyGas { sigma0: number; rd: number; rIn: number; rOut: number; cs: number; ambient: number; dampFrom: number; dampRate: number }

/** The disk's midplane density on a table in radius, and what the state is built from. */
function gasDisk(ctx: FlowContext, q: GalaxyGas) {
  const g = galaxyOf(ctx.spec, ctx.G);
  if (!g) throw new Error('the galaxy-gas flow needs a galaxy part');
  const three = ctx.ndim === 3;
  // A barotropic gas's own sound speed wins (it is what the run will have).
  const eos = ctx.spec.physics?.eos;
  const K = ctx.spec.physics?.eosParams?.K;
  const cs = eos === 'barotropic' && typeof K === 'number' && K > 0 ? Math.sqrt(K) : q.cs;
  const cs2 = cs * cs;
  const sigma = (R: number) => q.sigma0 * Math.exp(-R / q.rd - (q.rIn > 0 ? (q.rIn / Math.max(R, 1e-9)) ** 4 : 0) - (R / q.rOut) ** 8);
  const half = ctx.box / 2;
  const rMax = Math.SQRT2 * half * 1.001;
  const dr = rMax / (TABLE - 1);
  const mid = new Float64Array(TABLE);
  const column = (R: number) => {
    // The integral of exp(-(Phi(R, z) - Phi(R, 0)) / cs^2) over z, Simpson's rule out to where
    // it has fallen below 1e-12 or to the box's face.
    const p0 = galaxyPhi(g, R, 0, 0);
    let zMax = half;
    for (let z = cs * 0.01; z < half; z *= 1.2) {
      if ((galaxyPhi(g, R, 0, z) - p0) / cs2 > 28) {
        zMax = z;
        break;
      }
    }
    const n = 400;
    const h = zMax / n;
    let s = 0;
    for (let i = 0; i <= n; i++) s += (i === 0 || i === n ? 1 : i % 2 ? 4 : 2) * Math.exp(-(galaxyPhi(g, R, 0, i * h) - p0) / cs2);
    return (2 * s * h) / 3;
  };
  for (let i = 0; i < TABLE; i++) {
    const R = i * dr;
    mid[i] = three ? sigma(R) / column(R) : sigma(R);
  }
  const at = (R: number) => {
    const f = Math.min(R / dr, TABLE - 1.000001);
    const i = Math.floor(f);
    const w = f - i;
    return { rho: mid[i] * (1 - w) + mid[i + 1] * w, slope: (mid[i + 1] - mid[i]) / dr };
  };
  return { g, three, cs2, amb: q.ambient * at(q.rd).rho, at, rMax, omega: ctx.spec.physics?.rotation?.omega?.[2] ?? 0 };
}

/** The damping zone's target: the initial state, from a coarse table of rho_mid beyond dampFrom. */
function dampingWgsl(ctx: FlowContext, q: GalaxyGas, d: ReturnType<typeof gasDisk>): string {
  const r0 = Math.max(q.dampFrom - 1, 0);
  const h = (d.rMax - r0) / (DAMP_NODES - 1);
  // rho_mid and its derivative in R, piecewise linear between nodes: a chain of comparisons (a
  // shader has no table to look them up in).
  let chain = '';
  for (let k = 0; k < DAMP_NODES - 1; k++) {
    const a = r0 + k * h;
    const ra = d.at(a).rho;
    const rb = d.at(a + h).rho;
    chain += `  ${k ? 'else ' : ''}if (R < ${f32(a + h)}) { return vec2<f32>(${f32(ra)} + (R - ${f32(a)}) * ${f32((rb - ra) / h)}, ${f32((rb - ra) / h)}); }\n`;
  }
  const last = d.at(d.rMax).rho;
  return `const DAMPING = true;
#include "gravity/galaxy.wgsl"
fn gal_mid(R: f32) -> vec2<f32> {
${chain}  return vec2<f32>(${f32(last)}, 0.0);
}
fn gal_vc2(R: f32) -> f32 {
  return -R * gal_accel(vec3<f32>(R, 0.0, 0.0)).x;
}
fn damping_target(x: vec3<f32>, t: f32) -> DampTarget {
  let half = ${f32(ctx.box / 2)};
  let r0 = P.diff.z;
  let R = max(length(x.xy), 1e-6);
  if (P.diff.w <= 0.0 || R <= r0 || r0 >= half) { return DampTarget(0.0, 1.0, vec3<f32>(0.0), 1.0); }
  let ramp = min((R - r0) / (half - r0), 1.0);
  let edge = min(R, half);
  let rate = P.diff.w * ramp * ramp * sqrt(max(gal_vc2(edge), 0.0)) / edge / 6.28318531;
  let cs2 = ${f32(d.cs2)};
  let m = gal_mid(R);
  let base = m.x + ${f32(d.amb)};
  ${d.three ? 'let rho = base * exp(-gal_dphi(vec3<f32>(x.xy, 0.0), vec3<f32>(0.0, 0.0, x.z)) / cs2);' : 'let rho = base;'}
  let v = sqrt(max(gal_vc2(R) + cs2 * R * m.y / base, 0.0)) - ${f32(d.omega)} * R;
  return DampTarget(rate, rho, vec3<f32>(-v * x.y / R, v * x.x / R, 0.0), cs2 * rho);
}
`;
}

const galaxyGas: FlowDef<GalaxyGas> = {
  name: 'galaxy-gas',
  label: 'Galaxy’s gas disk',
  tip: 'Isothermal gas in the galaxy’s potential (a galaxy part), in exact equilibrium: an exponential surface density, in vertical balance with the potential in 3D, on circular orbits with the pressure gradient’s correction, over ambient gas in the same balance. Beyond a radius it is relaxed toward that state, so the gas in the box’s corners does not stream out',
  wholeBox: true,
  requires: [{ fact: 'parts.galaxy' }],
  fields: {
    sigma0: { label: 'Central surface density', default: 1.6, min: 1e-12, max: 1e12, factor: 1.25, tip: 'The surface density the exponential disk extrapolates to at the center, in code units (with the galaxy presets’ units, 23 solar masses per square parsec each); in 2D the density' },
    rd: { label: 'Scale length', default: 6, min: 1e-6, max: 1e6, factor: 1.25, tip: 'The exponential surface density’s scale length' },
    rIn: { label: 'Inner radius', default: 0, min: 0, max: 1e6, step: 0.25, tip: 'Inside it the disk is tapered away (0: no hole)' },
    rOut: { label: 'Outer radius', default: 15, min: 1e-6, max: 1e6, factor: 1.1, tip: 'Outside it the disk is tapered away' },
    cs: { label: 'Sound speed', default: 0.8, min: 1e-6, max: 1e6, factor: 1.25, tip: 'The gas’s isothermal sound speed: it sets the disk’s thickness (a barotropic gas takes its own, cs² = K)' },
    ambient: { label: 'Ambient gas', default: 1e-4, min: 1e-12, max: 1, factor: 2, tip: 'The density of the gas around the disk, as a fraction of the disk’s midplane density at one scale length' },
    dampFrom: { label: 'Damping from r', default: 13, min: 0, max: 1e6, step: 0.5, tip: 'Beyond this radius the gas is relaxed toward its initial state, more strongly toward the box’s edge (at least the box’s half-width: none)' },
    dampRate: { label: 'Damping rate', default: 3, min: 0, max: 100, step: 0.5, tip: 'How many times per local orbit the gas at the box’s edge is relaxed toward its initial state; 0 is off' },
  },
  init: (ctx, q) => {
    const d = gasDisk(ctx, q);
    const { g, three, cs2, amb, at, omega } = d;
    const dz = ctx.box / ctx.n;
    /** The mean of exp(-(Phi(R, z) - Phi(R, 0)) / cs^2) over a finest cell's height about z. */
    const vertical = (x: number, y: number, z: number) => {
      const p0 = galaxyPhi(g as GalaxySpec, x, y, 0);
      let s = 0;
      for (let i = 0; i <= 8; i++) s += (i === 0 || i === 8 ? 1 : i % 2 ? 4 : 2) * Math.exp(-(galaxyPhi(g, x, y, z + (i / 8 - 0.5) * dz) - p0) / cs2);
      return s / 24;
    };
    return (x, y, z) => {
      const R = Math.hypot(x, y);
      const m = at(R);
      const base = m.rho + amb;
      const rho = three ? base * vertical(x, y, z) : base;
      // v^2 = R dPhi/dR + cs^2 R dln(rho_mid + ambient)/dR, on cylinders.
      const v2 = galaxyVc2(g, R) + (R > 0 ? (cs2 * R * m.slope) / base : 0);
      const v = Math.sqrt(Math.max(v2, 0)) - omega * R;
      const c = R > 0 ? v / R : 0;
      return { rho, vx: -c * y, vy: c * x, vz: 0, p: rho * cs2, s: m.rho > 10 * amb ? 1 : 0 };
    };
  },
  damping: (ctx, q) => (q.dampRate > 0 && q.dampFrom < ctx.box / 2 ? { wgsl: dampingWgsl(ctx, q, gasDisk(ctx, q)), radius: q.dampFrom, rate: q.dampRate } : undefined),
};

export const flows = [galaxyGas];
