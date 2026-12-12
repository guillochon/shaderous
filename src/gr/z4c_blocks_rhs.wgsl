// An evolving metric on refined blocks: the rate of change of every leaf's cells, from the
// cells with their ghost layers (gr/z4c_blocks_fill.wgsl); the arithmetic is gr/z4c_rate.wgsl.
#include "gr/z4c_blocks_cells.wgsl"
#include "gr/z4c_rate.wgsl"
#include "gr/z4c_matter.wgsl"

@group(0) @binding(13) var OUT0: texture_storage_3d<rgba32float, write>;
@group(0) @binding(14) var OUT1: texture_storage_3d<rgba32float, write>;
@group(0) @binding(15) var OUT2: texture_storage_3d<rgba32float, write>;
@group(0) @binding(16) var OUT3: texture_storage_3d<rgba32float, write>;
@group(0) @binding(17) var OUT4: texture_storage_3d<rgba32float, write>;
@group(0) @binding(18) var OUT5: texture_storage_3d<rgba32float, write>;

@compute @workgroup_size(4, 4, 4)
fn main(@builtin(global_invocation_id) gid: vec3u) {
  let c = vec3i(gid) + vec3i(0, 0, mb_layer0() * BS);
  let m = mb_at(c);
  if (m.slot < 0) { return; }
  // The outermost layer of an outgoing edge takes the outgoing-wave condition.
  let n = (ZP.root * BS) << vec3u(u32(m.level));
  let edge = any((ZP.lo == vec3i(2)) & (m.g == vec3i(0))) || any((ZP.hi == vec3i(2)) & (m.g == n - 1));
  var r = z4c_rate(m.ghosted, m.dx, m.pos.x, m.pos.y, m.pos.z, edge);
  // (Gas: its texel is the cell's own, without ghost layers. None in the outgoing-wave condition.)
  if (Z4C_MATTER && !edge) { r = z4c_matter_rate(r, m.ghosted, c); }
  textureStore(OUT0, c, r.t0);
  textureStore(OUT1, c, r.t1);
  textureStore(OUT2, c, r.t2);
  textureStore(OUT3, c, r.t3);
  textureStore(OUT4, c, r.t4);
  textureStore(OUT5, c, r.t5);
}
