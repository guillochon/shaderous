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

fn gather_dx(x: vec3<f32>) -> f32 {
  return P.dx;
}
