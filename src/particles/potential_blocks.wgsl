// Self-gravity's potential at a point of the block grid (particles/reduce.wgsl), cloud-in-cell as
// the gather is (particles/gather_blocks.wgsl), from the solved potential's atlas.
// Requires P and a binding PHI.
#include "particles/blocks.wgsl"

@group(0) @binding(78) var PHI: texture_3d<f32>;

fn self_phi(x: vec3<f32>) -> f32 {
  let c = blk_cloud(x);
  var phi = 0.0;
  for (var k = 0u; k < c.count; k++) {
    let f = blk_frac(blk_corner(c, k));
    phi += blk_weight(c, k) * textureLoad(PHI, blk_texel(blk_leaf_at(f), f), 0).x;
  }
  return phi;
}
