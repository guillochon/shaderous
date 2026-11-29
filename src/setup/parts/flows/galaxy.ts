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
//
// With self-gravity (plans/hybrid-particles.md G5.1) the gas's own pull is in the balance too:
// vertically, at each radius on a table, cs^2 dln(rho)/dz = -(dPhi_ext/dz + 4 pi G m(z)), m the
// column from the midplane to z (the thin-disk form of its pull), shot on the midplane density
// until the column is Sigma; radially, the pull of a razor-thin exponential disk of the same sigma0
// and rd (Freeman 1970: src/gravity/galaxy.ts expDiskVc2; its tapers are left out of the pull).
// `toomre`, if set, gives sigma0 instead: the gas's Toomre Q = cs kappa / (pi G Sigma) at 8 kpc
// (kappa the potential's, without the gas). `perturb` multiplies the density by 1 + perturb n(x, y),
// n a smooth random field of values between -1 and 1 on a lattice of 0.25 kpc, the same at every
// resolution for a seed: the seed of the disk's arms.
//
// With `haloT` (an equation of state with an energy: plans/hybrid-particles.md G6.1) the gas around
// the disk is a hot halo instead of the cold ambient gas: isothermal at that temperature (p / rho),
// at rest in the inertial frame, in balance with the potential, rho = haloRho exp(-(Phi - Phi(0)) / T);
// where the disk and the halo overlap their densities and pressures add, and they share momentum by
// mass.
import type { FlowContext, FlowDef } from '../flow';
import type { GalaxyPart, SetupSpec } from '../../spec';
import { galaxyOf } from '../galaxy';
import { expDiskVc2, galaxyAccel, galaxyKappa2, galaxyPhi, galaxyVc2, type GalaxySpec } from '../../../gravity/galaxy';
import { f32 } from '../disk';
import { seeded } from '../cluster';

/** Radii of the table rho_mid(R) is interpolated from. */
const TABLE = 2048;
/** Nodes of the damping zone's piecewise-linear rho_mid(R) in WGSL. */
const DAMP_NODES = 48;
/** With self-gravity: radii of the vertical profiles' table, and heights in each. */
const SG_RADII = 512;
const SG_HEIGHTS = 400;
/** The seed field's lattice spacing (kpc in the galaxy presets' units). */
const SEED_LATTICE = 0.25;

interface GalaxyGas { sigma0: number; rd: number; rIn: number; rOut: number; cs: number; ambient: number; dampFrom: number; dampRate: number; toomre: number; perturb: number; seed: number; haloT: number; haloRho: number }

/** The vertical profile rho(z) / rho_mid at one radius with the gas's own pull: its heights' extent and values. */
interface Column { zMax: number; f: Float64Array }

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
  const self = !!ctx.spec.physics?.gravity && ctx.spec.physics.gravity !== 'off' && three;
  // The central surface density, or the one that makes the gas's Q at 8 kpc `toomre`.
  const sigma0 = q.toomre > 0 ? ((cs * Math.sqrt(galaxyKappa2(g, 8))) / (Math.PI * ctx.G * q.toomre)) * Math.exp(8 / q.rd) : q.sigma0;
  const sigma = (R: number) => sigma0 * Math.exp(-R / q.rd - (q.rIn > 0 ? (q.rIn / Math.max(R, 1e-9)) ** 4 : 0) - (R / q.rOut) ** 8);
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
  /** The height above which the potential alone has thinned the gas by e^-28, or the box's face. */
  const top = (R: number) => {
    const p0 = galaxyPhi(g, R, 0, 0);
    for (let z = cs * 0.01; z < half; z *= 1.2) if ((galaxyPhi(g, R, 0, z) - p0) / cs2 > 28) return z;
    return half;
  };
  // With self-gravity: each radius's profile, shot on its midplane density (bisection in its
  // logarithm) until its column is Sigma. Midpoint steps in height.
  const profiles: Column[] = [];
  const sgDr = rMax / (SG_RADII - 1);
  if (self) {
    const G4 = 4 * Math.PI * ctx.G;
    for (let i = 0; i < SG_RADII; i++) {
      const R = i * sgDr;
      const S = sigma(R);
      const zMax = top(R);
      const h = zMax / SG_HEIGHTS;
      const gz = new Float64Array(2 * SG_HEIGHTS + 1);
      for (let k = 0; k <= 2 * SG_HEIGHTS; k++) gz[k] = -galaxyAccel(g, R, 0, (k * h) / 2)[2];
      const shoot = (lnMid: number, out?: Float64Array) => {
        let y = lnMid;
        let m = 0;
        if (out) out[0] = 1;
        for (let k = 0; k < SG_HEIGHTS; k++) {
          const r0 = Math.exp(y);
          const ym = y - (0.5 * h * (gz[2 * k] + G4 * m)) / cs2;
          const mm = m + 0.5 * h * r0;
          const rm = Math.exp(ym);
          y -= (h * (gz[2 * k + 1] + G4 * mm)) / cs2;
          m += h * rm;
          if (out) out[k + 1] = Math.exp(y - lnMid);
          if (!(y > -700)) {
            if (out) out.fill(0, k + 2);
            break;
          }
        }
        return 2 * m;
      };
      // The column of the potential alone bounds the midplane density from below; the gas's own
      // pull only raises it.
      let lo = Math.log(Math.max(S, 1e-300) / (2 * zMax));
      let hi = lo + 40;
      for (let it = 0; it < 60 && S > 0; it++) {
        const midLn = 0.5 * (lo + hi);
        if (shoot(midLn) < S) lo = midLn;
        else hi = midLn;
      }
      const f = new Float64Array(SG_HEIGHTS + 1);
      shoot(0.5 * (lo + hi), f);
      profiles.push({ zMax, f });
      // (rho_mid at the table's radii, below.)
      (profiles[i] as Column & { mid?: number }).mid = S > 0 ? Math.exp(0.5 * (lo + hi)) : 0;
    }
  }
  for (let i = 0; i < TABLE; i++) {
    const R = i * dr;
    if (self) {
      const f = Math.min(R / sgDr, SG_RADII - 1.000001);
      const k = Math.floor(f);
      const w = f - k;
      const a = (profiles[k] as Column & { mid: number }).mid;
      const b = (profiles[k + 1] as Column & { mid: number }).mid;
      mid[i] = a * (1 - w) + b * w;
    } else mid[i] = three ? sigma(R) / column(R) : sigma(R);
  }
  /** With self-gravity: rho(R, z) / rho_mid(R) from the profiles, interpolated in radius and height. */
  const profileAt = (R: number, z: number) => {
    const f = Math.min(R / sgDr, SG_RADII - 1.000001);
    const k = Math.floor(f);
    const w = f - k;
    const one = (c: Column) => {
      const t = (Math.abs(z) / c.zMax) * SG_HEIGHTS;
      if (t >= SG_HEIGHTS) return c.f[SG_HEIGHTS];
      const j = Math.floor(t);
      return c.f[j] + (c.f[j + 1] - c.f[j]) * (t - j);
    };
    return one(profiles[k]) * (1 - w) + one(profiles[k + 1]) * w;
  };
  const at = (R: number) => {
    const f = Math.min(R / dr, TABLE - 1.000001);
    const i = Math.floor(f);
    const w = f - i;
    return { rho: mid[i] * (1 - w) + mid[i + 1] * w, slope: (mid[i + 1] - mid[i]) / dr };
  };
  // The gas's own radial pull: Freeman's thin exponential disk.
  const vcGas2 = (R: number) => (self ? expDiskVc2(ctx.G, sigma0, q.rd, R) : 0);
  // A hot halo (haloT) takes the place of the cold ambient gas.
  const hot = q.haloT > 0 && q.haloRho > 0;
  const phi0 = galaxyPhi(g, 0, 0, 0);
  const halo = (x: number, y: number, z: number) => (hot ? q.haloRho * Math.exp(-(galaxyPhi(g, x, y, z) - phi0) / q.haloT) : 0);
  return { g, three, cs2, amb: hot ? 0 : q.ambient * at(q.rd).rho, at, rMax, omega: ctx.spec.physics?.rotation?.omega?.[2] ?? 0, self, profileAt, vcGas2, hot, halo, phi0 };
}

/** The damping zone's target: the initial state, from a coarse table of rho_mid beyond dampFrom. */
function dampingWgsl(ctx: FlowContext, q: GalaxyGas, d: ReturnType<typeof gasDisk>): string {
  // With live stars (the galaxy part's `live`) the run's static potential is the halo's alone, and
  // the disk's and bulge's pull comes from the particles: the target keeps them in its balance as
  // the initial state does, through lv_phi (their analytic potential) and their circular speed in
  // gal_mid's third component.
  const gp = (ctx.spec.parts ?? []).find((p): p is GalaxyPart => p.kind === 'galaxy');
  const live = gp?.live && (gp.live.count > 0 || (gp.live.bulgeCount ?? 0) > 0) ? { disk: d.g.disk, bulge: d.g.bulge } : null;
  const liveVc2 = (R: number) => (live ? galaxyVc2(live, R) : 0);
  const lvPhi = live
    ? `fn lv_phi(x: vec3<f32>) -> f32 {
  var phi = 0.0;
${live.disk ? `  let w = ${f32(live.disk.a)} + sqrt(x.z * x.z + ${f32(live.disk.b * live.disk.b)});
  phi -= ${f32(live.disk.gm)} / sqrt(x.x * x.x + x.y * x.y + w * w);
` : ''}${live.bulge ? `  phi -= ${f32(live.bulge.gm)} / (length(x) + ${f32(live.bulge.a)});
` : ''}  return phi;
}
`
    : '';
  const r0 = Math.max(q.dampFrom - 1, 0);
  const h = (d.rMax - r0) / (DAMP_NODES - 1);
  // rho_mid and its derivative in R, piecewise linear between nodes: a chain of comparisons (a
  // shader has no table to look them up in).
  let chain = '';
  for (let k = 0; k < DAMP_NODES - 1; k++) {
    const a = r0 + k * h;
    const ra = d.at(a).rho;
    const rb = d.at(a + h).rho;
    const va = d.vcGas2(a) + liveVc2(a);
    const vb = d.vcGas2(a + h) + liveVc2(a + h);
    chain += `  ${k ? 'else ' : ''}if (R < ${f32(a + h)}) { let u = R - ${f32(a)}; return vec3<f32>(${f32(ra)} + u * ${f32((rb - ra) / h)}, ${f32((rb - ra) / h)}, ${f32(va)} + u * ${f32((vb - va) / h)}); }\n`;
  }
  const last = d.at(d.rMax).rho;
  const lastV = d.vcGas2(d.rMax) + liveVc2(d.rMax);
  return `const DAMPING = true;
#include "gravity/galaxy.wgsl"
${lvPhi}// (rho_mid, its derivative in R, and the circular speed squared of the gas's own pull, 0 without
// self-gravity, and of the live stars)
fn gal_mid(R: f32) -> vec3<f32> {
${chain}  return vec3<f32>(${f32(last)}, 0.0, ${f32(lastV)});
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
  ${d.three ? `let disk = base * exp(-(gal_dphi(vec3<f32>(x.xy, 0.0), vec3<f32>(0.0, 0.0, x.z))${live ? ' + lv_phi(x) - lv_phi(vec3<f32>(x.xy, 0.0))' : ''}) / cs2);` : 'let disk = base;'}
  let vd = sqrt(max(gal_vc2(R) + m.z + cs2 * R * m.y / max(base, 1e-30), 0.0)) - ${f32(d.omega)} * R;
  ${d.hot ? `let hot = ${f32(q.haloRho)} * exp(-(gal_phi(x)${live ? ' + lv_phi(x)' : ''} - ${f32(d.phi0)}) / ${f32(q.haloT)});` : 'let hot = 0.0;'}
  let both = disk + hot;
  // The target's temperature, the two's by mass (the halo's where both have thinned to nothing),
  // and its density no lower than the floor: a target thinner than the floor, its pressure then
  // floored, asked for an enormous temperature, which heated the box's corners to the tenuous gas's
  // cap and set the step.
  let tt = select(${d.hot ? f32(q.haloT) : 'cs2'}, (cs2 * disk + ${f32(q.haloT)} * hot) / both, both > 1e-30);
  let rho = max(both, P.rho_floor);
  // (The halo at rest in the inertial frame: -Omega R in a rotating one.)
  let v = select(0.0, (disk * vd - hot * ${f32(d.omega)} * R) / both, both > 1e-30);
  return DampTarget(rate, rho, vec3<f32>(-v * x.y / R, v * x.x / R, 0.0), tt * rho);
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
    toomre: { label: 'Toomre Q at 8 kpc', default: 0, min: 0, max: 100, step: 0.1, tip: 'If set, the central surface density is the one that makes the gas’s Q = cs κ / (π G Σ) this at 8 kpc (κ the potential’s): below about 1 a self-gravitating disk breaks into arms and clumps. 0: the central surface density above' },
    perturb: { label: 'Seed perturbations', default: 0, min: 0, max: 0.5, step: 0.01, tip: 'The density is multiplied by 1 plus this times a smooth random field between -1 and 1 (on a 0.25 kpc lattice, the same at every resolution): the seed of the arms a self-gravitating disk grows' },
    seed: { label: 'Random seed', default: 1, min: 1, max: 4294967295, step: 1, tip: 'Which random seed field' },
    haloT: { label: 'Hot halo temperature', default: 0, min: 0, max: 1e12, step: 10, tip: 'With an equation of state with an energy: the gas around the disk is a hot halo at this temperature (code units, p / ρ), at rest, in balance with the potential, instead of the cold ambient gas. 0: none' },
    haloRho: { label: 'Hot halo density', default: 1e-3, min: 0, max: 1e12, factor: 2, tip: 'The hot halo’s density at the center, where its balance would extrapolate it' },
  },
  init: (ctx, q) => {
    const d = gasDisk(ctx, q);
    const { g, three, cs2, amb, at, omega, self, profileAt, vcGas2, halo } = d;
    const dz = ctx.box / ctx.n;
    /** The vertical profile: exp(-(Phi(R, z) - Phi(R, 0)) / cs^2), or with self-gravity the shot one. */
    const shape = self ? (x: number, y: number, z: number) => profileAt(Math.hypot(x, y), z) : (x: number, y: number, z: number) => Math.exp(-(galaxyPhi(g as GalaxySpec, x, y, z) - galaxyPhi(g, x, y, 0)) / cs2);
    /** Its mean over a finest cell's height about z. */
    const vertical = (x: number, y: number, z: number) => {
      let s = 0;
      for (let i = 0; i <= 8; i++) s += (i === 0 || i === 8 ? 1 : i % 2 ? 4 : 2) * shape(x, y, z + (i / 8 - 0.5) * dz);
      return s / 24;
    };
    // The seed field: values in [-1, 1] on a lattice, bilinear between its points.
    const seedField = (() => {
      if (!(q.perturb > 0)) return null;
      const L = Math.ceil(ctx.box / SEED_LATTICE) + 2;
      const rnd = seeded(Math.round(q.seed) >>> 0);
      const v = new Float64Array(L * L);
      for (let i = 0; i < v.length; i++) v[i] = 2 * rnd() - 1;
      const lo = -ctx.box / 2 - SEED_LATTICE;
      return (x: number, y: number) => {
        const fx = (x - lo) / SEED_LATTICE;
        const fy = (y - lo) / SEED_LATTICE;
        const i = Math.max(0, Math.min(L - 2, Math.floor(fx)));
        const j = Math.max(0, Math.min(L - 2, Math.floor(fy)));
        const a = fx - i;
        const b = fy - j;
        return v[j * L + i] * (1 - a) * (1 - b) + v[j * L + i + 1] * a * (1 - b) + v[(j + 1) * L + i] * (1 - a) * b + v[(j + 1) * L + i + 1] * a * b;
      };
    })();
    return (x, y, z) => {
      const R = Math.hypot(x, y);
      const m = at(R);
      const base = m.rho + amb;
      let rho = three ? base * vertical(x, y, z) : base;
      if (seedField) rho *= 1 + q.perturb * seedField(x, y);
      // v^2 = R dPhi/dR (the potential's and, with self-gravity, the gas's own) + cs^2 R dln(rho_mid + ambient)/dR, on cylinders.
      // (Where there is no disk gas and no cold ambient gas, inside a hole with a hot halo, no pressure term: not 0 / 0.)
      const v2 = galaxyVc2(g, R) + vcGas2(R) + (R > 0 && base > 0 ? (cs2 * R * m.slope) / base : 0);
      const v = Math.sqrt(Math.max(v2, 0)) - omega * R;
      // A hot halo: added, at rest in the inertial frame; the two share momentum by mass.
      const h = halo(x, y, z);
      const total = rho + h;
      const c = R > 0 && total > 0 ? (rho * v - h * omega * R) / (total * R) : 0;
      return { rho: total, vx: -c * y, vy: c * x, vz: 0, p: rho * cs2 + h * q.haloT, s: m.rho > 10 * amb && m.rho > 0 && rho > h ? 1 : 0 };
    };
  },
  damping: (ctx, q) => (q.dampRate > 0 && q.dampFrom < ctx.box / 2 ? { wgsl: dampingWgsl(ctx, q, gasDisk(ctx, q)), radius: q.dampFrom, rate: q.dampRate } : undefined),
};

export const flows = [galaxyGas];

/**
 * A galaxy-gas flow's pull on what else the galaxy holds (its live stars: setup/parts/live_galaxy.ts),
 * where the run has self-gravity in 3D: its circular speed squared (Freeman's thin exponential
 * disk, as the flow's own balance takes it), its surface density, and its sound speed squared.
 * Null without such a flow.
 */
export function gasPull(spec: SetupSpec, G: number, ndim: 1 | 2 | 3): { vc2: (R: number) => number; sigma: (R: number) => number; cs2: number } | null {
  const part = (spec.parts ?? []).find((p) => p.kind === 'flow' && (p as { name?: string }).name === 'galaxy-gas') as Record<string, unknown> | undefined;
  const self = !!spec.physics?.gravity && spec.physics.gravity !== 'off' && ndim === 3;
  const g = galaxyOf(spec, G);
  if (!part || !self || !g) return null;
  const q = Object.fromEntries(Object.entries(galaxyGas.fields).map(([k, f]) => [k, typeof part[k] === 'number' ? (part[k] as number) : f.default])) as unknown as GalaxyGas;
  const K = spec.physics?.eosParams?.K;
  const cs = spec.physics?.eos === 'barotropic' && typeof K === 'number' && K > 0 ? Math.sqrt(K) : q.cs;
  const sigma0 = q.toomre > 0 ? ((cs * Math.sqrt(galaxyKappa2(g, 8))) / (Math.PI * G * q.toomre)) * Math.exp(8 / q.rd) : q.sigma0;
  const sigma = (R: number) => sigma0 * Math.exp(-R / q.rd - (q.rIn > 0 ? (q.rIn / Math.max(R, 1e-9)) ** 4 : 0) - (R / q.rOut) ** 8);
  return { vc2: (R) => expDiskVc2(G, sigma0, q.rd, R), sigma, cs2: cs * cs };
}
