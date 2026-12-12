// An evolving metric: the rate of change of every cell's fields (gr/z4c.ts; the arithmetic is
// gr/z4c_rate.wgsl, generated from src/reference/z4c_kernel.ts).
#include "gr/z4c.wgsl"
#include "gr/z4c_rate.wgsl"

@group(0) @binding(13) var OUT0: texture_storage_3d<rgba32float, write>;
@group(0) @binding(14) var OUT1: texture_storage_3d<rgba32float, write>;
@group(0) @binding(15) var OUT2: texture_storage_3d<rgba32float, write>;
@group(0) @binding(16) var OUT3: texture_storage_3d<rgba32float, write>;
@group(0) @binding(17) var OUT4: texture_storage_3d<rgba32float, write>;
@group(0) @binding(18) var OUT5: texture_storage_3d<rgba32float, write>;

@compute @workgroup_size(4, 4, 4)
fn main(@builtin(global_invocation_id) gid: vec3u) {
  let c = vec3i(gid);
  if (any(c >= ZP.n)) { return; }
  let p = z4c_pos(c);
  // The outermost layer of an outgoing edge takes the outgoing-wave condition.
  let edge = any((ZP.lo == vec3i(2)) & (c == vec3i(0))) || any((ZP.hi == vec3i(2)) & (c == ZP.n - 1));
  var r = z4c_rate(c, ZP.dx, p.x, p.y, p.z, edge);
  // (No gas in the outgoing-wave condition: there is none to speak of at the box's edge.)
  if (Z4C_MATTER && !edge) { r = z4c_matter_rate(r, c, c); }
  textureStore(OUT0, c, r.t0);
  textureStore(OUT1, c, r.t1);
  textureStore(OUT2, c, r.t2);
  textureStore(OUT3, c, r.t3);
  textureStore(OUT4, c, r.t4);
  textureStore(OUT5, c, r.t5);
}
