// Light particles, first half of a kick-drift-kick step (as gravity/bh_drift.wgsl for the point
// masses): half kick with the acceleration stored at the end of the previous step, then drift
// to the end of this one. Runs right after the clock pass sets the step's dt, so a deposit at
// the new positions can go into the solve that follows the gas's update (plans/hybrid-particles.md
// 3.3). It also clears the timestep rates, which the closing kick sets for the next step.
//
// At the box's faces: a periodic face wraps the particle around, a reflecting face mirrors it, and
// an open face takes it out of the run (flagged dead and counted).
#include "hydro/common.wgsl"
#include "particles/common.wgsl"
#include "gravity/rot.wgsl"

@group(0) @binding(1) var<storage, read> clock: Clock;

fn face_kind(a: u32, upper: bool) -> u32 {
  return select(P.bc_lo[a], P.bc_hi[a], upper);
}

@compute @workgroup_size(256)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
  let i = gid.x;
  if (i == 0u) {
    atomicStore(&HEAD[PH_VRATE], 0u);
    atomicStore(&HEAD[PH_ARATE], 0u);
  }
  if (i >= part_count()) { return; }
  let f = part_flags(i);
  if ((f & PF_DEAD) != 0u) { return; }
  let dt = clock.dt;
  var v = VEL[i].xyz + 0.5 * dt * ACC[i].xyz;
  // A rotating frame: the Coriolis force turns the velocity, half a step's share here and the
  // other half before the closing kick (particles/kick.wgsl).
  if (rot_on()) { v = rot_turn(v, 0.5 * dt); }
  // One that moves with the gas goes at the gas's velocity, as the last kick read it.
  if ((f & PF_WITH_GAS) != 0u) { v = VEL[i].xyz; }
  if ((f & PF_FIXED) != 0u) { v = vec3<f32>(0.0); }
  var x = POS[i].xyz + dt * v;
  var dead = false;
  for (var a = 0u; a < part_dims(); a++) {
    let lo = PU.lo[a];
    let hi = PU.hi[a];
    let len = hi - lo;
    if (x[a] < lo) {
      let k = face_kind(a, false);
      if (k == 0u) { x[a] += len; }
      else if (k == 2u) { x[a] = 2.0 * lo - x[a]; v[a] = -v[a]; }
      else { dead = true; }
    } else if (x[a] >= hi) {
      let k = face_kind(a, true);
      if (k == 0u) { x[a] -= len; }
      else if (k == 2u) { x[a] = 2.0 * hi - x[a]; v[a] = -v[a]; }
      else { dead = true; }
    }
  }
  // (A 2D run's particles stay in the plane z = 0.)
  if (part_dims() < 3u) { x.z = 0.0; v.z = 0.0; }
  VEL[i] = vec4<f32>(v, VEL[i].w);
  POS[i] = vec4<f32>(x, POS[i].w);
  if (dead) {
    ACC[i] = vec4<f32>(ACC[i].xyz, bitcast<f32>(f | PF_DEAD));
    atomicAdd(&HEAD[PH_LOST], 1u);
  }
}
