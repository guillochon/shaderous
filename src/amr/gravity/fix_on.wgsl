// The net force and torque of the gas's gravity on itself, as the last step left them
// (amr/gravity.ts AmrGravity.fix, kept by amr/amr_sim.ts encodeSelfForce): taken off self-gravity's
// field as a uniform acceleration a and a rigid turn's alpha x (x - c). The potential takes a . x.
// (The turn's acceleration has a curl, so no potential: some 1e-4 of the field at most, it is in
// the kicks alone.)
#include "amr/gravity/fix.wgsl"
@group(0) @binding(8) var<storage, read> FIX: Fix;

fn fix_accel(x: vec3<f32>) -> vec3<f32> {
  return FIX.a.xyz + cross(FIX.alpha.xyz, x - FIX.c.xyz);
}
fn fix_phi(x: vec3<f32>) -> f32 {
  return dot(FIX.a.xyz, x);
}
