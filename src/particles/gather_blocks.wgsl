// Self-gravity's field at a point of the block grid, for the particles (particles/kick.wgsl):
// cloud-in-cell at the particle's own leaf's level, each corner read from the leaf cell that holds
// it (particles/blocks.wgsl). Requires P and a binding G: the field atlas (amr/gravity/field.wgsl).
#include "particles/blocks.wgsl"

@group(0) @binding(75) var G: texture_3d<f32>;

fn self_accel(x: vec3<f32>) -> vec3<f32> {
  let c = blk_cloud(x);
  var g = vec3<f32>(0.0);
  for (var k = 0u; k < c.count; k++) {
    let f = blk_frac(blk_corner(c, k));
    g += blk_weight(c, k) * textureLoad(G, blk_texel(blk_leaf_at(f), f), 0).xyz;
  }
  return g;
}

// The gas's velocity at a point (w: 1, or 0 where there is no gas), cloud-in-cell as the field
// is gathered, weighted by the gas, for a tracer that moves with it. Binding GU1: the gas's
// (rho, rho v) atlas as the step left it.
@group(0) @binding(89) var GU1: texture_3d<f32>;
fn gas_velocity(x: vec3<f32>) -> vec4<f32> {
  let c = blk_cloud(x);
  var s = vec4<f32>(0.0);
  for (var k = 0u; k < c.count; k++) {
    let f = blk_frac(blk_corner(c, k));
    let u = textureLoad(GU1, blk_texel(blk_leaf_at(f), f), 0);
    s += blk_weight(c, k) * vec4<f32>(u.yzw, u.x);
  }
  if (!(s.w > 0.0)) { return vec4<f32>(0.0); }
  return vec4<f32>(s.xyz / s.w, 1.0);
}

fn gather_dx(x: vec3<f32>) -> f32 {
  return blk_dx(blk_leaf_at(blk_frac(x)));
}
