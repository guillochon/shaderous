// Light particles, second half of a kick-drift-kick step: the acceleration where each particle
// now is, from the field of the state the step ends with, and the closing half kick. The
// acceleration is kept for the next step's opening kick (particles/drift.wgsl), and the largest
// |v| / dx and |a| / dx go to the clock, which holds the next step to them (hydro/clock.wgsl).
//
// The acceleration is self-gravity's field, gathered with the cloud-in-cell weights the deposit
// uses (the <pgather> slot: particles/gather_uniform.wgsl or gather_blocks.wgsl), plus the
// uniform field, the point masses and the frame (gravity/ext.wgsl), as the gas sees them.
//
// A tool's tracer that moves with the gas (PF_WITH_GAS) is a tracer of the gas: its velocity is
// the gas's where it is (gas_velocity, of the <pgather> slot), set here, and it has no
// acceleration of its own. So it feels every force a parcel of the gas feels there.
//
// Built with LIVE = false it only sets the accelerations and rates: after a reset or a change to
// the run, before any step.
#include "hydro/common.wgsl"
#include "particles/common.wgsl"
#include "gravity/bh.wgsl"
#include "gravity/ext_bind.wgsl"
#include <pgather>

@group(0) @binding(1) var<storage, read> clock: Clock;

override LIVE: bool = true;

@compute @workgroup_size(256)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
  let i = gid.x;
  if (i >= part_count()) { return; }
  let f = part_flags(i);
  if ((f & PF_DEAD) != 0u) { return; }
  let x = POS[i].xyz;
  var a = P.gext.xyz + ext_accel(x);
  // A particle with mass feels each point mass with the pair's softening, the larger of the mass's
  // own and two finest cells, as the masses feel it (particles/heavy.wgsl): the pair's forces are then
  // equal and opposite. A tracer pulls on nothing and feels the mass as the gas does.
  for (var j = 0u; j < mass_count() && POS[i].w > 0.0; j++) {
    let m = BH.list[j];
    let eps = max(m.vel.w, 2.0 * PU.dxf.x);
    if (eps > m.vel.w) {
      let d = x - m.pos.xyz;
      let r2 = dot(d, d) + eps * eps;
      a += bh_accel(x, m) * -1.0 - m.pos.w * d / (r2 * sqrt(r2));
    }
  }
  if (PU.info.z != 0u) { a += self_accel(x); }
  if (part_dims() < 3u) { a.z = 0.0; }
  var v = VEL[i].xyz;
  if ((f & PF_WITH_GAS) != 0u && (f & PF_FIXED) == 0u) {
    let g = gas_velocity(x);
    if (g.w > 0.0) { v = g.xyz; }
    a = vec3<f32>(0.0);
    if (part_dims() < 3u) { v.z = 0.0; }
    VEL[i] = vec4<f32>(v, VEL[i].w);
  } else if (LIVE) {
    if (rot_on()) { v = rot_turn(v, 0.5 * clock.dt); }
    v += 0.5 * clock.dt * a;
    if ((f & PF_FIXED) != 0u) { v = vec3<f32>(0.0); }
    if (part_dims() < 3u) { v.z = 0.0; }
    VEL[i] = vec4<f32>(v, VEL[i].w);
  }
  ACC[i] = vec4<f32>(a, bitcast<f32>(f));
  if ((f & PF_FIXED) == 0u) {
    let h = gather_dx(x);
    part_rate(PH_VRATE, length(v) / h);
    part_rate(PH_ARATE, length(a) / h);
  }
}
