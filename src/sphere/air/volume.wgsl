// The view in depth, second step: the field at even heights over the cells (sphere/air/lift.wgsl), blended between
// the three cells around each texel of longitude and latitude, and as a place on the color scale (0 to 1), which
// render/air_volume.wgsl marches rays through.
#include "sphere/air/common.wgsl"
struct View { field: u32, logscale: u32, lo: f32, hi: f32 }
@group(0) @binding(1) var<storage, read> LIFT: array<f32>;
@group(0) @binding(2) var<storage, read> NEAR: array<vec4<u32>>;
@group(0) @binding(3) var<uniform> V: View;
@group(0) @binding(4) var OUT: texture_storage_3d<rgba16float, write>;
@compute @workgroup_size(8, 8, 4)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
  let size = textureDimensions(OUT);
  if (any(gid >= size)) { return; }
  let n = NEAR[gid.x + gid.y * size.x];
  let w = unpack2x16unorm(n.w);
  let o = gid.z * A.cells;
  var x = LIFT[o + n.x] * (1.0 - w.x - w.y) + LIFT[o + n.y] * w.x + LIFT[o + n.z] * w.y;
  if (V.logscale != 0u) { x = log(max(x, 1.0e-30)) * 0.4342944819; }
  textureStore(OUT, vec3<i32>(gid), vec4<f32>(clamp((x - V.lo) / max(V.hi - V.lo, 1.0e-20), 0.0, 1.0), 0.0, 0.0, 1.0));
}
