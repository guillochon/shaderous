// On the block grid, every leaf near a sink asks for refinement, so a sink and the gas it takes stay
// at the finest level (plans/hybrid-particles.md 3.6, refineParticles): the leaves that hold the
// points of a cube a finest block wide past the accretion radius about each sink get the largest
// indicator (amr/flag.wgsl's FLAGS, an atomic max of the float's bits). Runs after the flag pass.
#include "hydro/common.wgsl"
#include "particles/common.wgsl"
#include "particles/sinks_common.wgsl"
#include "particles/blocks.wgsl"

@group(0) @binding(87) var<storage, read_write> FLAGS: array<atomic<u32>>;

@compute @workgroup_size(64)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
  let s = gid.x;
  if (s >= sink_count()) { return; }
  let i = sink_index(s);
  if (i >= part_count() || (part_flags(i) & PF_DEAD) != 0u) { return; }
  let x0 = POS[i].xyz;
  let r = SP.a.y + f32(BS) * SP.a.w;
  let flat = part_dims() < 3u;
  for (var k = 0u; k < 27u; k++) {
    let o = vec3<f32>(f32(k % 3u) - 1.0, f32((k / 3u) % 3u) - 1.0, f32(k / 9u) - 1.0);
    if (flat && o.z != 0.0) { continue; }
    let slot = blk_leaf_at(blk_frac(x0 + r * o));
    atomicMax(&FLAGS[u32(slot)], bitcast<u32>(1e30));
  }
}
