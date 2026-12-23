// The view from space, second step: the columns' clouds and winds (sphere/air/sky.wgsl) on the map of longitude and latitude, blended
// between the three cells around each texel (sphere/air/spread.wgsl).
#include "sphere/air/common.wgsl"
@group(0) @binding(1) var<storage, read> SKY: array<vec4<f32>>;
@group(0) @binding(2) var<storage, read> NEAR: array<vec4<u32>>;
@group(0) @binding(3) var CLOUDS: texture_storage_3d<rgba16float, write>;
@group(0) @binding(4) var WINDS: texture_storage_3d<rgba16float, write>;
@compute @workgroup_size(8, 8)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
  let size = textureDimensions(CLOUDS);
  if (any(gid.xy >= size.xy)) { return; }
  let n = NEAR[gid.x + gid.y * size.x];
  let w = unpack2x16unorm(n.w);
  let s = vec3<f32>(1.0 - w.x - w.y, w);
  let at = vec3<i32>(vec2<i32>(gid.xy), 0);
  textureStore(CLOUDS, at, SKY[2u * n.x] * s.x + SKY[2u * n.y] * s.y + SKY[2u * n.z] * s.z);
  textureStore(WINDS, at, SKY[2u * n.x + 1u] * s.x + SKY[2u * n.y + 1u] * s.y + SKY[2u * n.z + 1u] * s.z);
}
