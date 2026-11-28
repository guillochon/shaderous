// Sinks on the block grid: the claim word of the leaf cell that holds a point (particles/sink_claim.wgsl),
// one word per cell, BS^3 a slot as the deposit's (particles/deposit_blocks.wgsl), and what the
// pass that takes the gas needs of a cell (particles/sinks_on.wgsl).
// Requires P; includes particles/blocks.wgsl (amr/grid.wgsl, the leaf index).
#include "particles/blocks.wgsl"

fn sk_key(slot: i32, l: vec3<i32>) -> u32 {
  return u32(slot) * u32(BS * BS * BS) + u32((l.z * BS + l.y) * BS + l.x);
}

fn sink_key_at(p: vec3<f32>) -> u32 {
  let f = blk_frac(p);
  let slot = blk_leaf_at(f);
  let ncell = i32(P.amr.y) * (1 << u32(bt(slot, 0u))) * BS;
  var l = clamp(vec3<i32>(f * f32(ncell)) - blk_coord(slot) * BS, vec3<i32>(0), vec3<i32>(BS - 1));
  if (is2d()) { l.z = 0; }
  return sk_key(slot, l);
}

// A leaf at the deepest level the mesh may reach.
fn sk_finest(slot: i32) -> bool {
  return bt(slot, 0u) == i32(P.amr.z);
}
// A neighbor's state can be read: in the block (the updated state's ghosts are not filled yet).
fn sk_in(l: vec3<i32>) -> bool {
  let hi = select(vec3<i32>(BS), vec3<i32>(BS, BS, 1), is2d());
  return all(l >= vec3<i32>(0)) && all(l < hi);
}
// A neighbor's potential can be read: the field pass writes it in two layers of ghosts.
fn sk_phi_in(l: vec3<i32>) -> bool {
  return all(l >= vec3<i32>(-2)) && all(l < vec3<i32>(BS + 2));
}
