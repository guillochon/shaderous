// An evolving metric on refined blocks: the electric and magnetic parts of the Weyl tensor of
// every leaf's cells, from the cells with their ghost layers; the arithmetic is gr/z4c_weyl.wgsl.
// The CPU samples them on spheres for the gravitational wave (gr/z4c_holes.ts).
#include "gr/z4c_blocks_cells.wgsl"
#include "gr/z4c_weyl.wgsl"

@group(0) @binding(13) var OUT0: texture_storage_3d<rgba32float, write>;
@group(0) @binding(14) var OUT1: texture_storage_3d<rgba32float, write>;
@group(0) @binding(15) var OUT2: texture_storage_3d<rgba32float, write>;

@compute @workgroup_size(4, 4, 4)
fn main(@builtin(global_invocation_id) gid: vec3u) {
  let c = vec3i(gid) + vec3i(0, 0, mb_layer0() * BS);
  let m = mb_at(c);
  if (m.slot < 0) { return; }
  let w = z4c_weyl(m.ghosted, m.dx);
  textureStore(OUT0, c, w[0]);
  textureStore(OUT1, c, w[1]);
  textureStore(OUT2, c, w[2]);
}
