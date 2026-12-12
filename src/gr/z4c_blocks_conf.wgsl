// An evolving metric on refined blocks: the constraints of every leaf's cells (the Hamiltonian
// one, then the momentum one's three), as a field to look at (gr/z4c_blocks_show.wgsl); the
// arithmetic is gr/z4c_con.wgsl, the same the norms sum.
#include "gr/z4c_blocks_cells.wgsl"
#include "gr/z4c_con.wgsl"

@group(0) @binding(13) var OUT0: texture_storage_3d<rgba32float, write>;

@compute @workgroup_size(4, 4, 4)
fn main(@builtin(global_invocation_id) gid: vec3u) {
  let c = vec3i(gid) + vec3i(0, 0, mb_layer0() * BS);
  let m = mb_at(c);
  if (m.slot < 0) { return; }
  let k = z4c_con(m.ghosted, m.dx);
  textureStore(OUT0, c, k[0]);
}
