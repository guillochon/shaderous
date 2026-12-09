// The gas's velocity where each point mass is, on the block grid (gravity/mass_gas.wgsl has the
// uniform grid's): cloud-in-cell at the level of the leaf that holds the mass, each corner read
// from the leaf cell that holds it (particles/blocks.wgsl), weighted by its gas.
#include "hydro/common.wgsl"
#include "particles/blocks.wgsl"
#include "gravity/bh.wgsl"

@group(0) @binding(1) var U1: texture_3d<f32>;
@group(0) @binding(2) var<storage, read> BH: Masses;
@group(0) @binding(5) var<storage, read_write> OUT: array<f32>;

override MASS_GAS_AT: u32 = 321u;

@compute @workgroup_size(32)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
  let i = gid.x;
  if (i >= mass_count()) { return; }
  let c = blk_cloud(BH.list[i].pos.xyz);
  var s = vec4<f32>(0.0);
  for (var k = 0u; k < c.count; k++) {
    let f = blk_frac(blk_corner(c, k));
    let u = textureLoad(U1, blk_texel(blk_leaf_at(f), f), 0);
    s += blk_weight(c, k) * vec4<f32>(u.yzw, u.x);
  }
  let o = MASS_GAS_AT + 4u * i;
  OUT[o] = s.x;
  OUT[o + 1u] = s.y;
  OUT[o + 2u] = s.z;
  OUT[o + 3u] = s.w;
}
