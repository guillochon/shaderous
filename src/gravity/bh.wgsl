// Point masses: softened gravity on the gas, and a sink around each that takes gas in.
// Requires P. P.bh = (number of masses, 1 if the frame accelerates with the gas or 2 if with
// the masses (gravity/bh_kick.wgsl), 1 if there are any, 1 if there is no Poisson potential to
// add them to).
// Layout matches packMasses() in src/sim.ts.
struct Mass {
  pos: vec4<f32>,     // position relative to the box center; G M in w
  vel: vec4<f32>,     // velocity; softening length in w
  acc: vec4<f32>,     // its acceleration in this frame; sink radius in w
  sink: vec4<f32>,    // x: removal rate at the sink's center, in units of sqrt(G M / r_sink^3)
                      //    (per unit time for a massless particle)
                      // y: gas mass accreted so far
                      // z: the rate in use this step, per unit time (set as the mass drifts, so
                      //    that it does not change when the mass grows in mid-step)
                      // w: flags. 1: a massless particle, whose G M is a token amount that
                      //    pulls on nothing, and which what its sink takes changes neither in
                      //    mass nor in motion. 2: fixed, held where it is. 3: both.
                      //    4: on its orbit: the other point masses move it, the gas does
                      //    not (neither its pull nor what the sink takes), and it does not grow
                      //    8: moves with the gas (gravity/bh_kick.wgsl gas_kick). 16: (with 8)
                      //    the gas's velocity where it was at the last kick is in accp.w,
                      //    accl.w and cmass.w. 32: (with 8) its velocity is still relative to
                      //    the gas: the first kick adds the gas's
  accp: vec4<f32>,    // momentum of the gas accreted so far (xyz)
  accl: vec4<f32>,    // angular momentum of that gas about the mass, in its rest frame (xyz)
  // Kahan compensations (gravity/bh_kick.wgsl): what each step's accretion adds is far below
  // float32 resolution of the totals it goes into (a binary's sinks take some 1e-9 of their mass
  // a step), so the rounding is carried here. The true value is the stored one minus these.
  cmass: vec4<f32>,   // x: for G M, y: for the accreted mass
  cvel: vec4<f32>,    // xyz: for the velocity
  cp: vec4<f32>,      // xyz: for accp
  cl: vec4<f32>,      // xyz: for accl
}
struct Masses {
  // xyz: acceleration of the frame (gravity/bh_kick.wgsl), or zero; w: while the start-up
  // damping holds a followed binary, the Omega that balances its stars' pull (balance_omega2), or 0
  frame: vec4<f32>,
  // A rotating frame that follows a binary (Problem.rotation track; gravity/bh_kick.wgsl): its
  // angular velocity about z now (copied into P.rot.z after every step, src/sim.ts syncScale),
  // the rate it changes at (the Euler force's), the angular velocity it started at, and its
  // phase: 1 before the first step, 2 after; released after a merger, 3 and 4, then 5 at rest.
  track: vec4<f32>,
  // The axis it keeps: (cos, sin) of twice its angle, taken before the first step, the density
  // below which gas is not counted, and (released) how much the mass still looks like a binary,
  // smoothed (negative: not yet taken).
  track2: vec4<f32>,
  // x: the Kahan compensation of the angular velocity (track.x). A step changes it by some 1e-8,
  // about float32's resolution of it. The rest are free.
  track3: vec4<f32>,
  list: array<Mass, 32>,   // MAX_MASSES (src/sim.ts)
}

// (Kahan summation, kahan1 and kahan3, is in hydro/common.wgsl.)

fn mass_count() -> u32 {
  return u32(P.bh.x);
}
fn mass_massless(m: Mass) -> bool {
  return (u32(m.sink.w) & 1u) != 0u;
}
fn mass_fixed(m: Mass) -> bool {
  return (u32(m.sink.w) & 2u) != 0u;
}
fn mass_on_orbit(m: Mass) -> bool {
  return (u32(m.sink.w) & 4u) != 0u;
}
fn mass_with_gas(m: Mass) -> bool {
  return (u32(m.sink.w) & 8u) != 0u;
}

// Center of a uniform-grid cell. A 2D run lies in the plane z = 0, where the masses are.
fn cell_pos(c: vec3<i32>) -> vec3<f32> {
  let x = (vec3<f32>(c) + 0.5) * P.dx + P.org.xyz;
  return vec3<f32>(x.xy, select(x.z, 0.0, P.dims.z == 1u));
}

// Plummer-softened, so a mass may pass through the grid.
fn bh_accel(x: vec3<f32>, m: Mass) -> vec3<f32> {
  let d = x - m.pos.xyz;
  let r2 = dot(d, d) + m.vel.w * m.vel.w;
  return -m.pos.w * d / (r2 * sqrt(r2));
}

// phi(x + d) - phi(x) of one mass, moved on by `ahead`: formed as
// G M (q1 - q0) / (r0 r1 (r0 + r1)), q = r^2 + soft^2, not as the difference of two potentials
// thousands of times larger than it.
fn bh_dphi(m: Mass, x: vec3<f32>, d: vec3<f32>, ahead: f32) -> f32 {
  let r = x - (m.pos.xyz + ahead * m.vel.xyz);
  let q0 = dot(r, r) + m.vel.w * m.vel.w;
  let dq = dot(2.0 * r + d, d);
  let r0 = sqrt(q0);
  let r1 = sqrt(q0 + dq);
  return m.pos.w * dq / (r0 * r1 * (r0 + r1));
}

// A mass's pull on the gas of a cell of size h at x where the balanced reconstruction is on
// (gravity/ext.wgsl ext_accel_wb): the centered difference of the potential's steps as the
// reconstruction takes them (gravity/gfield.wgsl dphi_step), each from its lower cell up. An axis
// the grid does not extend along keeps the pull at x.
fn bh_accel_wb(x: vec3<f32>, m: Mass, h: f32) -> vec3<f32> {
  var g = bh_accel(x, m);
  for (var a = 0; a < 3; a++) {
    if (P.dims[a] == 1u) { continue; }
    var e = vec3<f32>(0.0);
    e[a] = h;
    g[a] = -(bh_dphi(m, x, e, 0.0) + bh_dphi(m, x - e, e, 0.0)) / (2.0 * h);
  }
  return g;
}

// Potential of a mass that has moved on by `ahead` (the half-step extrapolation).
fn bh_phi(x: vec3<f32>, m: Mass, ahead: f32) -> f32 {
  let d = x - (m.pos.xyz + ahead * m.vel.xyz);
  return -m.pos.w / sqrt(dot(d, d) + m.vel.w * m.vel.w);
}

// Fraction of a cell's gas (density rho, at x) that a mass's sink takes in a step of length dt.
// The rate falls smoothly from the center to nothing at the sink radius, and the gas is never
// taken below the density floor. The pass that removes the gas and the reduction that hands it
// to the mass both call this with the same arguments, so nothing is lost between them.
fn sink_fraction(m: Mass, x: vec3<f32>, rho: f32, dt: f32) -> f32 {
  let rs = m.acc.w;
  if (rs <= 0.0 || m.sink.z <= 0.0) { return 0.0; }
  let d = x - m.pos.xyz;
  let q = dot(d, d) / (rs * rs);
  if (q >= 1.0) { return 0.0; }
  let w = (1.0 - q) * (1.0 - q);
  // 1 - exp(-k), which in float32 is 0 for k under 3e-8 and coarsely rounded well above that
  // (a slow sink, or the edge of any sink): the series is used there instead.
  let k = w * m.sink.z * dt;
  let f = select(1.0 - exp(-k), k * (1.0 - k * (0.5 - k / 6.0)), k < 1.0e-3);
  return clamp(min(f, 1.0 - P.rho_floor / rho), 0.0, 1.0);
}
