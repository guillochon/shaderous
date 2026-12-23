// Point-mass orbits, second half: hand each mass the gas its sink took, then, from the reduced
// pull on the gas at the new positions, set the accelerations and apply the closing half kick.
//
// A mass (G M) pulls on the gas with total force F = sum of m a over the cells, so the gas pulls
// back on it with -F: an acceleration of -G F / (G M). The masses also pull on one another,
// each pair softened by the larger of its two lengths, so the pair's forces are equal and
// opposite.
//
// The frame is inertial unless P.bh.y is set. At 1 it accelerates with the gas, at abar, the
// mass-weighted mean of the masses' pull on it. In that frame the masses exert no net force on
// the gas, so its center of mass stays where it started, and every mass accelerates by -abar
// more. For one mass that is -(1 + m / M) abar.
//
// At 2 it accelerates with the point masses' center of mass instead, at the mean pull of the
// gas on them (their pulls on one another cancel), so that center stays put and the gas
// accelerates by -abar. The box, its boundaries and any damping zone then go where the masses
// go, as an outer disk held by a damping zone would: held fixed to the box instead, the disk
// takes up none of the masses' recoil, and pulls them on toward whichever side they are nearer.
// The momentum the sinks take in, and rounding in the masses' pulls on one another, would
// still move the center slowly: its velocity is set back to zero after every kick.
//
// Nothing here assumes the gas is a point, so an orbit responds to the tides it raises. Once
// gas leaves the box, "the gas" means what is still inside it.
//
// A mass may be held on its orbit (flag 4, PointMass.onOrbit): the gas then neither pulls on it
// nor changes its mass or momentum through its sink, so it follows the orbit the other point
// masses give it, as a binary of fixed orbit does in most studies of circumbinary disks. Its
// sink still takes gas, and what it took is still counted.
//
// (Two alternatives to the accelerating frame were tried and dropped. A restoring spring on
// the center of mass visibly shoves the remaining gas each time debris exits. Following a
// density-squared-weighted centroid instead keeps the densest gas centered, but lets the true
// center of mass wander by several percent of the stellar radius during a disruption.)
#include "hydro/common.wgsl"
#include "gravity/bh.wgsl"
#include "gravity/rot.wgsl"

@group(0) @binding(1) var<storage, read> clock: Clock;
@group(0) @binding(2) var<storage, read> RED: array<f32>;
@group(0) @binding(3) var<storage, read_write> BH: Masses;
// A rotating frame that follows a binary: the gas's sums (gravity/frame_cell.wgsl); a few
// zeros otherwise.
@group(0) @binding(4) var<storage, read> FR: array<f32>;
// The light particles' pull on each mass (particles/light_pull_on.wgsl), or none.
#include <plight>

// Mirror symmetry (Params.sym): the reduction summed one 2^k-th of the configuration, and the
// masses lie on the planes. The whole's totals are the grid's unfolded: a scalar times 2^k; a
// vector's component along a mirrored axis cancels against its images and the rest doubles per
// mirror; an angular momentum's (a pseudovector's) component survives only where every mirror
// is normal to it.
fn k_mirrors() -> f32 {
  return f32((P.sym.x & 1u) + (P.sym.y & 1u) + (P.sym.z & 1u));
}
fn unfold_s(s: f32) -> f32 {
  return s * exp2(k_mirrors());
}
fn unfold_v(v: vec3<f32>) -> vec3<f32> {
  var f = vec3<f32>(1.0);
  for (var a = 0; a < 3; a++) {
    if (P.sym[a] != 1u) { continue; }
    var g = vec3<f32>(2.0);
    g[a] = 0.0;
    f *= g;
  }
  return v * f;
}
fn unfold_l(l: vec3<f32>) -> vec3<f32> {
  var f = vec3<f32>(1.0);
  for (var a = 0; a < 3; a++) {
    if (P.sym[a] != 1u) { continue; }
    var g = vec3<f32>(0.0);
    g[a] = 2.0;
    f *= g;
  }
  return l * f;
}
// (An axisymmetric run's axis, P.sym.x = 2, is no mirror: only one across z = 0, P.sym.y, counts.)
fn red_s(i: u32) -> f32 {
  if (all(P.sym.xyz == vec3<u32>(0u))) { return RED[i]; }
  return unfold_s(RED[i]);
}
// An axisymmetric run (masses on its axis): each cell is a ring, whose pull, momentum and
// angular momentum about the axis have no part across it. What is left is along the axis (y),
// which a mirror across z = 0 cancels against its image.
fn red_v(i: u32) -> vec3<f32> {
  let v = vec3<f32>(RED[i], RED[i + 1u], RED[i + 2u]);
  if (cylindrical()) { return vec3<f32>(0.0, select(v.y, 0.0, P.sym.y == 1u), 0.0); }
  if (all(P.sym.xyz == vec3<u32>(0u))) { return v; }
  return unfold_v(v);
}
fn red_l(i: u32) -> vec3<f32> {
  let v = vec3<f32>(RED[i], RED[i + 1u], RED[i + 2u]);
  // (An angular momentum along the axis is even across z = 0: the image's doubles it.)
  if (cylindrical()) { return vec3<f32>(0.0, select(v.y, 2.0 * v.y, P.sym.y == 1u), 0.0); }
  if (all(P.sym.xyz == vec3<u32>(0u))) { return v; }
  return unfold_l(v);
}

// With implicit pressure (P.ohm.y; src/pressure) the step is drift-kick-drift instead, all of
// it here (gravity/bh_drift.wgsl does not run). The gas was kicked once, by the masses half a
// step along their way (pressure/kick.wgsl), and the reduction summed exactly those kicks
// (gravity/bh_moment.wgsl bh_pull): so the masses go half a step, take the whole step's kick
// from that sum and from one another where they then are, and go the other half. What the gas
// was given and what the masses are given are the same numbers, and their momentum together
// is conserved to round-off, as in the explicit scheme. (No sinks or frames there: src/sim.ts
// implicitUnsupported.)
fn implicit_step() -> bool {
  return P.ohm.y > 0.0;
}

// A mass that moves with the gas (flag 8, PointMass.withGas): it feels every force a parcel of
// the gas feels where it is, pressure, magnetic and viscous forces, gravity and the frame's
// alike, by taking the gas's own response to them. Its velocity changes each step by what the
// gas's velocity where it is changed by since the last step, read where it was then and where
// it is now (gravity/mass_gas.wgsl, MASS_GAS_AT on in RED), so whatever velocity of its own it
// has relative to the gas it keeps: there is no drag. Placed at rest in gas at rest, it stays;
// placed moving with the gas, it is a tracer of it. (Moving relative to the gas, it reads the
// gas's change along its own path, not the parcel's: the two differ by (dv . grad) v.)
// The gas's velocity at the last kick is kept in accp.w, accl.w and cmass.w (flag 16). A mass
// placed with flag 32 has a velocity relative to the gas: its first kick adds the gas's.
// Where there is no gas (the density read is zero) it keeps its velocity.
const MASS_GAS_AT = 321u;  // gravity/mass_sums.ts massGasAt(MAX_MASSES)
fn gas_kick(i: u32) {
  let b = BH.list[i];
  let o = MASS_GAS_AT + 4u * i;
  let rho = RED[o + 3u];
  if (!(rho > 0.0)) { return; }
  var g = vec3<f32>(RED[o], RED[o + 1u], RED[o + 2u]) / rho;
  // (A plane, or a line, has no motion across it.)
  if (P.dims.z == 1u) { g.z = 0.0; }
  if (P.dims.y == 1u) { g.y = 0.0; }
  var flags = u32(b.sink.w);
  var v = b.vel.xyz;
  if ((flags & 32u) != 0u) {
    v += g;
  } else if (LIVE && (flags & 16u) != 0u) {
    v += g - vec3<f32>(b.accp.w, b.accl.w, b.cmass.w);
  }
  flags = (flags | 16u) & ~32u;
  BH.list[i].vel = vec4<f32>(v, b.vel.w);
  // (Changed plainly: no rounding carried.)
  BH.list[i].cvel = vec4<f32>(0.0, 0.0, 0.0, b.cvel.w);
  BH.list[i].accp = vec4<f32>(b.accp.xyz, g.x);
  BH.list[i].accl = vec4<f32>(b.accl.xyz, g.y);
  BH.list[i].cmass = vec4<f32>(b.cmass.xyz, g.z);
  BH.list[i].sink = vec4<f32>(b.sink.xyz, f32(flags));
}

// Cleared for a pipeline that only evaluates the accelerations (a fresh start, or a potential
// solved again in mid-run): no step has been taken, so nothing is accreted and nothing kicked.
override LIVE: bool = true;

@compute @workgroup_size(1)
fn main() {
  let n = mass_count();
  // Accretion: the sink's gas arrives with its momentum. What it brought (mass, momentum, and
  // angular momentum about the mass) is kept for the diagnostics. A step's share is usually
  // far below float32 resolution of the totals, so each is summed with Kahan compensation
  // (as the clock is, hydro/clock.wgsl): added plainly, a binary's G M never grows at all.
  if (LIVE && P.G > 0.0) {
    for (var i = 0u; i < n; i++) {
      let o = 1u + 10u * i;
      let dm = red_s(o + 3u);
      if (dm > 0.0) {
        let b = BH.list[i];
        let dp = red_v(o + 4u);
        let dl = red_l(o + 7u);
        let mass = (b.pos.w - b.cmass.x) / P.G;
        // (M v + dp) / (M + dm), as a change to v so that it too can be compensated
        let dv = (dp - dm * b.vel.xyz) / (mass + dm);
        var gm = kahan1(b.pos.w, b.cmass.x, P.G * dm);
        let acc = kahan1(b.sink.y, b.cmass.y, dm);
        var v = kahan3(b.vel.xyz, b.cvel.xyz, dv);
        // A massless particle keeps count of what it takes, and is otherwise unchanged by it.
        // So does a mass held on its orbit: growing would change the orbit.
        if (mass_massless(b) || mass_on_orbit(b)) { gm = vec2<f32>(b.pos.w, b.cmass.x); }
        // Nor does it move a massless particle, a fixed mass, or one held on its orbit.
        if (mass_massless(b) || mass_fixed(b) || mass_on_orbit(b)) { v = Kahan3(b.vel.xyz, b.cvel.xyz); }
        let p = kahan3(b.accp.xyz, b.cp.xyz, dp);
        let l = kahan3(b.accl.xyz, b.cl.xyz, dl);
        BH.list[i].pos = vec4<f32>(b.pos.xyz, gm.x);
        BH.list[i].vel = vec4<f32>(v.s, b.vel.w);
        BH.list[i].sink = vec4<f32>(b.sink.x, acc.x, b.sink.zw);
        // (The w's are the gas's velocity at a mass that moves with it: gas_kick.)
        BH.list[i].accp = vec4<f32>(p.s, b.accp.w);
        BH.list[i].accl = vec4<f32>(l.s, b.accl.w);
        BH.list[i].cmass = vec4<f32>(gm.y, acc.y, 0.0, b.cmass.w);
        BH.list[i].cvel = vec4<f32>(v.c, 0.0);
        BH.list[i].cp = vec4<f32>(p.c, 0.0);
        BH.list[i].cl = vec4<f32>(l.c, 0.0);
      }
    }
  }

  if (LIVE && implicit_step()) {
    for (var i = 0u; i < n; i++) {
      let b = BH.list[i];
      if (!mass_fixed(b)) { BH.list[i].pos = vec4<f32>(b.pos.xyz + 0.5 * clock.dt * b.vel.xyz, b.pos.w); }
    }
  }

  let m = red_s(0u);
  var abar = vec3<f32>(0.0);
  if (P.bh.y == 1.0 && m > 0.0) {
    for (var i = 0u; i < n; i++) {
      let o = 1u + 10u * i;
      abar += red_v(o) / m;
    }
  } else if (P.bh.y == 2.0) {
    var gm = 0.0;
    for (var i = 0u; i < n; i++) {
      let o = 1u + 10u * i;
      // The gas does not move a mass held on its orbit, nor the center of mass through it.
      if (!mass_on_orbit(BH.list[i])) { abar -= P.G * red_v(o); }
      gm += BH.list[i].pos.w;
    }
    abar /= max(gm, 1e-30);
  }
  BH.frame = vec4<f32>(abar, 0.0);
  for (var i = 0u; i < n; i++) {
    let b = BH.list[i];
    let o = 1u + 10u * i;
    var acc = -abar - P.G * red_v(o) / b.pos.w + light_pull(i);
    // Held on its orbit: the frame's acceleration and the other masses' pull, not the gas's or the particles'.
    if (mass_on_orbit(b)) { acc = -abar; }
    // A rotating frame's centrifugal force.
    if (P.rot.w != 0.0) { acc += rot_accel(b.pos.xyz); }
    for (var j = 0u; j < n; j++) {
      if (j == i) { continue; }
      let other = BH.list[j];
      let d = b.pos.xyz - other.pos.xyz;
      let eps = max(b.vel.w, other.vel.w);
      let r2 = dot(d, d) + eps * eps;
      acc -= other.pos.w * d / (r2 * sqrt(r2));
    }
    BH.list[i].acc = vec4<f32>(acc, b.acc.w);
    if (mass_with_gas(b) && !mass_fixed(b)) {
      // Carried by the gas instead: what gravity and the rest give it is what the gas got.
      gas_kick(i);
    } else if (LIVE && implicit_step()) {
      if (!mass_fixed(b)) { BH.list[i].vel = vec4<f32>(b.vel.xyz + clock.dt * acc, b.vel.w); }
    } else if (LIVE && !mass_fixed(b)) {
      // The second half of the step's Coriolis turn (gravity/bh_drift.wgsl has the first), then
      // the closing half kick.
      var v = BH.list[i].vel.xyz;
      if (rot_on()) { v = rot_turn(v, 0.5 * clock.dt); }
      BH.list[i].vel = vec4<f32>(v + 0.5 * clock.dt * acc, b.vel.w);
    }
  }
  if (LIVE && implicit_step()) {
    // (After every mass's kick: each felt the others at mid-step.)
    for (var i = 0u; i < n; i++) {
      let b = BH.list[i];
      if (!mass_fixed(b)) { BH.list[i].pos = vec4<f32>(b.pos.xyz + 0.5 * clock.dt * b.vel.xyz, b.pos.w); }
    }
  }
  if (LIVE && P.bh.y == 2.0) {
    var p = vec3<f32>(0.0);
    var gm = 0.0;
    // (A mass that moves with the gas is the gas's to move: it is neither counted nor moved.)
    for (var i = 0u; i < n; i++) {
      if (mass_with_gas(BH.list[i])) { continue; }
      p += BH.list[i].pos.w * BH.list[i].vel.xyz;
      gm += BH.list[i].pos.w;
    }
    let vc = p / max(gm, 1e-30);
    for (var i = 0u; i < n; i++) {
      if (mass_fixed(BH.list[i]) || mass_with_gas(BH.list[i])) { continue; }
      BH.list[i].vel = vec4<f32>(BH.list[i].vel.xyz - vc, BH.list[i].vel.w);
    }
  }
  follow_binary();
}

// A rotating frame that follows a binary (Masses.track): it keeps the binary's axis where it
// started, the axis of the quadrupole of its mass in the orbital plane. That is the gas denser
// than a threshold (the stars', FR: gravity/frame_cell.wgsl) and the point masses, about their
// center of mass, with no need to say which gas is which star's:
//   A = I_xx - I_yy, B = 2 I_xy, the axis at psi / 2 with psi = atan2(B, A),
// turning in the frame at w = (A dB/dt - B dA/dt) / (2 (A^2 + B^2)), the I's rates from the
// momenta. Its angle phi from where it started (taken before the first step) and w set the frame's
// angular acceleration, dOmega/dt = 2 k w + k^2 phi, with k = Omega_0 / 2: critically damped, so
// the axis comes back to its place in about a third of an orbit and does not swing past it.
// Turning faster by dOmega, the frame sees every velocity change by -dOmega x x (the Euler force
// over the step): the masses' here, the gas's through ext_accel in the next step.
//
// Released after a merger (track.w 3 to 5, OrbitPart.release): the frame hands over from keeping
// the axis to coming to rest, as the mass stops looking like a binary. How much it does is
//   e = sqrt(A^2 + B^2) / (I_xx + I_yy),
// 1 for two points and 0 for a body symmetric about z (0.90 to 0.94 for the double white dwarf
// of examples/setups until the donor is torn apart, 0.2 to 0.4 for the remnant after). Smoothed
// over half a starting orbit and never let rise again (track2.w), it sets the weight
// W = smoothstep(E_LO, E_HI, e) of the law above against slowing at Omega_0 per starting orbit:
//   dOmega/dt = W (2 k w + k^2 phi) - (1 - W) sign(Omega) Omega_0^2 / 2 pi,
// at rest within an orbit (an exponential approach would take several to get close). The axis
// law is left out once W is under 1e-3: w divides by A^2 + B^2, which then vanishes. When W is
// 0 and the step would take Omega past 0 the frame stops for good (track.w 5): Omega 0, no
// Euler force, an inertial frame from then on.
// While the start-up damping holds the stars (Params.calm, hydro/damping.wgsl), the axis law
// cannot find the orbit: the damping takes away the motion it measures, so the frame stays at
// Omega_0 while the stars' pull on each other changes as they settle on the grid and the donor
// starts to overflow. Held at the wrong Omega, the stars creep in or out, and when the damping
// ends they are let go off their orbit, onto an eccentric one. So while the damping holds them,
// the frame is also steered toward the Omega at which self-gravity holds each star in orbit, as
// the settling's OrbitFinder (problems/settle.ts) finds it before the run: with M, R and F each
// side's mass, center of mass (from the gas's, c) and self-gravity's force on it,
//   Omega^2 = -sum F . R / sum M |R|^2,
// the forces within a side cancelling. For as long as the damping lasts the frame follows it
// closely (BALANCE_TIME): steered at a rate that faded with the damping, it fell behind as the
// pull grew, the stars crept inward for it (pulling harder still), and were let go 0.5% slow
// for their orbit. The stars, damped toward rest in the frame, turn with it. -1: none to take.
const BALANCE_TIME = 0.4;  // in the run's time units: a tenth of a white dwarf binary's orbit and less
fn balance_omega2(c: vec2<f32>) -> f32 {
  if (P.sym.x != 0u || P.sym.y != 0u || P.sym.z != 0u) { return -1.0; }
  var num = 0.0;
  var den = 0.0;
  for (var o = 13; o <= 18; o += 5) {
    let m = FR[o];
    if (!(m > 0.0)) { return -1.0; }
    let r = vec2<f32>(FR[o + 1], FR[o + 2]) / m - c;
    num -= dot(vec2<f32>(FR[o + 3], FR[o + 4]), r);
    den += m * dot(r, r);
  }
  if (!(den > 0.0) || !(num > 0.0)) { return -1.0; }
  return num / den;
}

// How strongly the start-up damping holds the gas at time t, from 1 at the start to 0
// (hydro/damping.wgsl start_damping_rate over its rate).
fn calm_weight(t: f32) -> f32 {
  if (!(P.calm.x > 0.0) || !(t < P.calm.y)) { return 0.0; }
  return 0.5 * (1.0 + cos(3.14159265 * max(t, 0.0) / P.calm.y));
}

const RELEASE_E_HI = 0.7;  // two touching uniform spheres: 0.71; any star more concentrated: more
const RELEASE_E_LO = 0.3;
fn follow_binary() {
  let t = BH.track;
  if (t.w == 0.0) { return; }
  if (t.w >= 5.0) {
    // At rest: the gas has had the last turn's Euler force.
    if (t.y != 0.0 && LIVE) { BH.track = vec4<f32>(0.0, 0.0, t.z, t.w); }
    return;
  }
  let release = t.w >= 3.0;
  let n = mass_count();
  var s0 = FR[0];
  var sx = vec2<f32>(FR[1], FR[2]);
  var sxx = FR[3];
  var syy = FR[4];
  var sxy = FR[5];
  var sp = vec2<f32>(FR[6], FR[7]);
  var sxvx = FR[8];
  var syvy = FR[9];
  var sxv = FR[10];
  if (P.G > 0.0) {
    for (var i = 0u; i < n; i++) {
      let b = BH.list[i];
      if (mass_massless(b)) { continue; }
      let m = b.pos.w / P.G;
      let x = b.pos.xy;
      let p = m * b.vel.xy;
      s0 += m;
      sx += m * x;
      sxx += m * x.x * x.x;
      syy += m * x.y * x.y;
      sxy += m * x.x * x.y;
      sp += p;
      sxvx += x.x * p.x;
      syvy += x.y * p.y;
      sxv += x.x * p.y + x.y * p.x;
    }
  }
  if (!(s0 > 0.0)) { return; }
  let c = sx / s0;
  let v = sp / s0;
  let a = (sxx - s0 * c.x * c.x) - (syy - s0 * c.y * c.y);
  let bq = 2.0 * (sxy - s0 * c.x * c.y);
  let da = 2.0 * (sxvx - s0 * c.x * v.x) - 2.0 * (syvy - s0 * c.y * v.y);
  let db = 2.0 * (sxv - s0 * (c.x * v.y + c.y * v.x));
  let q2 = a * a + bq * bq;
  let trace = (sxx - s0 * c.x * c.x) + (syy - s0 * c.y * c.y);
  if (!(q2 > 0.0) && !(release && trace > 0.0)) { return; }
  let s = BH.track2;
  // How much the mass looks like a binary (released frames only).
  let e = select(0.0, sqrt(q2) / trace, trace > 0.0);
  if (t.w == 1.0 || t.w == 3.0) {
    // Before the first step (the accelerations' evaluation, or the first kick if there was
    // none): the axis it keeps from now on, as (cos psi, sin psi), and e as it starts.
    if (!(q2 > 0.0)) { return; }
    let q = sqrt(q2);
    BH.track2 = vec4<f32>(a / q, bq / q, s.z, select(0.0, e, release));
    BH.track = vec4<f32>(t.xyz, t.w + 1.0);
    return;
  }
  if (n == 0u) {
    // A binary of gas alone is also held at the origin: the frame accelerates with its center of
    // mass (that of the gas the sums count), a uniform acceleration that every pass takes off the
    // gas (gravity/ext.wgsl) and the energy sees in kick form. A body off the axis of a turning
    // frame moves round it, and the numerical errors that move the center of mass grow its
    // distance, until the axis law above swings the frame (a double white dwarf's drifted 0.46 in
    // 230 time units, and Omega swung 12%). In the frame the center obeys
    //   c'' = Omega^2 c_xy - 2 Omega z x c' + dOmega/dt (c_y, -c_x, 0) - a,
    // so a frame acceleration a that holds the centrifugal, Coriolis and Euler terms and adds
    //   k^2 c + 2 k c'   (k = Omega_0 / 2, as the axis law)
    // brings it back to the origin critically damped (on the time 1 / k = 2 / Omega_0, a third
    // of an orbit; most of the way in two of them), without swinging past it. Across the
    // orbital plane only the last term: not in 2D, nor where z is a plane of mirror symmetry.
    let kc = 0.5 * t.z;
    let w = t.x;
    var hold = vec3<f32>(
      (w * w + kc * kc) * c.x + 2.0 * kc * v.x + 2.0 * w * v.y + t.y * c.y,
      (w * w + kc * kc) * c.y + 2.0 * kc * v.y - 2.0 * w * v.x - t.y * c.x,
      0.0,
    );
    if (P.geom.y > 2.5 && P.sym.z == 0u) { hold.z = kc * kc * FR[11] / s0 + 2.0 * kc * FR[12] / s0; }
    BH.frame = vec4<f32>(BH.frame.xyz + hold, 0.0);
  }
  if (!LIVE) { return; }
  let k = 0.5 * t.z;
  var weight = 1.0;
  var ebar = s.w;
  if (release) {
    // e smoothed over half a starting orbit, and never let rise (a negative one: not yet taken,
    // as after a snapshot of a frame that was not released).
    if (ebar < 0.0) { ebar = e; }
    let rate = min(1.0, clock.dt * abs(t.z) / 3.14159265);
    ebar = min(ebar, ebar + (e - ebar) * rate);
    weight = smoothstep(RELEASE_E_LO, RELEASE_E_HI, ebar);
  }
  var wdot = 0.0;
  if (weight > 1e-3 && q2 > 0.0) {
    let w = 0.5 * (a * db - bq * da) / q2;
    let phi = 0.5 * atan2(s.x * bq - s.y * a, s.x * a + s.y * bq);
    wdot = weight * (2.0 * k * w + k * k * phi);
  }
  let held = calm_weight(clock.t);
  if (held > 0.0 && n == 0u) {
    let w2 = balance_omega2(c);
    if (w2 > 0.0) {
      let wb = sign(t.x) * sqrt(w2);
      wdot += (wb - t.x) / BALANCE_TIME;
      // (reported with the diagnostics: src/sim.ts frameOf)
      BH.frame.w = wb;
    }
  }
  // Slowing at Omega_0 per starting orbit: at rest within an orbit of the handover's end.
  let ramp = t.z * t.z / 6.28318531;
  if (release) { wdot -= (1.0 - weight) * sign(t.x) * ramp; }
  var dw = wdot * clock.dt;
  var phase = t.w;
  if (release && weight == 0.0 && abs(t.x) <= ramp * clock.dt) {
    // At rest: Omega to 0 exactly. The gas feels this last turn in the next step; then no more.
    dw = -t.x;
    wdot = select(0.0, dw / clock.dt, clock.dt > 0.0);
    phase = 5.0;
  }
  for (var i = 0u; i < n; i++) {
    let b = BH.list[i];
    // (The gas feels the Euler force in the next step, and a mass that moves with it then.)
    if (mass_fixed(b) || mass_with_gas(b)) { continue; }
    BH.list[i].vel = vec4<f32>(b.vel.xyz + dw * vec3<f32>(b.pos.y, -b.pos.x, 0.0), b.vel.w);
  }
  // Compensated: a step's dw is about float32's resolution of Omega. Added plainly, the frame did
  // not turn as much faster as the gas was told it had (the Euler force), or not at all.
  let om = kahan1(t.x, BH.track3.x, dw);
  BH.track = vec4<f32>(select(om.x, 0.0, phase == 5.0), wdot, t.z, phase);
  BH.track3 = vec4<f32>(select(om.y, 0.0, phase == 5.0), 0.0, 0.0, 0.0);
  if (release) { BH.track2 = vec4<f32>(s.xyz, ebar); }
}
