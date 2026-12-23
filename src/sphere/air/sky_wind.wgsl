// The view from space, third step: the wind that carries the small clouds, averaged over some 500 km around every fifth degree of longitude and
// latitude. (A storm's own turning wind would tear them to threads: speeds count up to 9 m/s.) z: the mean speed, m/s.
struct Find { n: vec4<u32>, tri: array<vec4<f32>, 60>, zoom: vec4<f32> }
@group(0) @binding(0) var<uniform> FIND: Find;
@group(0) @binding(1) var WINDS: texture_3d<f32>;
@group(0) @binding(2) var OUT: texture_storage_2d<rgba16float, write>;
#include "sphere/find.wgsl"
@compute @workgroup_size(8, 8)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
  let size = textureDimensions(OUT);
  if (any(gid.xy >= size)) { return; }
  let lon = 6.28318530718 * ((f32(gid.x) + 0.5) / f32(size.x) - 0.5);
  let lat = 3.14159265359 * ((f32(gid.y) + 0.5) / f32(size.y) - 0.5);
  let p = vec3<f32>(cos(lat) * cos(lon), cos(lat) * sin(lon), sin(lat));
  let e = vec3<f32>(-sin(lon), cos(lon), 0.0);
  let n = cross(p, e);
  let side = vec2<f32>(textureDimensions(WINDS).xy);
  var sum = vec4<f32>(0.0);
  for (var j = -4; j <= 4; j++) {
    for (var i = -4; i <= 4; i++) {
      let at = vec2<f32>(f32(i), f32(j)) * 0.022;
      let w = exp(-dot(at, at) / 0.0035);
      let st = globe_map_place(normalize(p + at.x * e + at.y * n));
      let u = textureLoad(WINDS, vec3<i32>(clamp(vec2<i32>(st * side), vec2<i32>(0), vec2<i32>(side) - 1), 0), 0);
      let cap = min(1.0, 9.0 / max(u.z, 1.0e-3));
      sum += w * vec4<f32>(u.xy * cap * cap, u.z, 1.0);
    }
  }
  textureStore(OUT, vec2<i32>(gid.xy), vec4<f32>(sum.xyz / sum.w, 0.0));
}
