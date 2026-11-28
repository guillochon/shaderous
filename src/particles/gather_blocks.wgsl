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

fn gather_dx(x: vec3<f32>) -> f32 {
  return blk_dx(blk_leaf_at(blk_frac(x)));
}
