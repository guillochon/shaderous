// Self-gravity's field at a point of the uniform grid, for the particles (particles/kick.wgsl):
// cloud-in-cell, with the same weights the deposit spreads a particle's mass with
// (particles/cic.wgsl), so a particle feels no force of its own on a uniform grid.
// Requires P and a binding G: the field texture (gravity/field.wgsl).
#include "particles/cic.wgsl"

@group(0) @binding(75) var G: texture_3d<f32>;

fn self_accel(x: vec3<f32>) -> vec3<f32> {
  let cl = cic_cloud(x);
  var g = vec3<f32>(0.0);
  for (var k = 0u; k < cl.count; k++) {
    g += cic_weight(cl, k) * textureLoad(G, cic_cell(cl, k), 0).xyz;
  }
  return g;
}

// The gas's velocity at a point (w: 1, or 0 where there is no gas), cloud-in-cell weighted by
// the gas, for a tracer that moves with it. Binding GU1: the gas's (rho, rho v) as the step left it.
@group(0) @binding(89) var GU1: texture_3d<f32>;
fn gas_velocity(x: vec3<f32>) -> vec4<f32> {
  let cl = cic_cloud(x);
  var s = vec4<f32>(0.0);
  for (var k = 0u; k < cl.count; k++) {
    let u = textureLoad(GU1, cic_cell(cl, k), 0);
    s += cic_weight(cl, k) * vec4<f32>(u.yzw, u.x);
  }
  if (!(s.w > 0.0)) { return vec4<f32>(0.0); }
  return vec4<f32>(s.xyz / s.w, 1.0);
}

fn gather_dx(x: vec3<f32>) -> f32 {
  return P.dx;
}
