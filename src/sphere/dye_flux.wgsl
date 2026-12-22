// The fluid through each side in a unit of time, and the dye in it: that of the side it comes from.
#include "sphere/common.wgsl"
@group(0) @binding(1) var<storage, read> SLOTS: array<vec2<u32>>;
@group(0) @binding(2) var<storage, read> NORMAL: array<vec4<f32>>;
@group(0) @binding(3) var<storage, read> FLUX: array<vec4<f32>>;
@group(0) @binding(4) var<storage, read> DSIDE: array<f32>;
@group(0) @binding(5) var<storage, read_write> DFLUX: array<vec2<f32>>;

@compute @workgroup_size(256)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
  let e = side_of(gid);
  if (e >= G.sides) { return; }
  let m = FLUX[e].x * NORMAL[e].w;
  let s = SLOTS[e];
  DFLUX[e] = vec2<f32>(m, m * select(DSIDE[s.y], DSIDE[s.x], m >= 0.0));
}
