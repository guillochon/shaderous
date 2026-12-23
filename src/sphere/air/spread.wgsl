// The view in depth: the three cells around each texel of its map of longitude and latitude, and their weights, once a run.
#include "sphere/air/common.wgsl"
struct Find { n: vec4<u32>, tri: array<vec4<f32>, 60>, zoom: vec4<f32> }
@group(0) @binding(1) var<uniform> FIND: Find;
@group(0) @binding(2) var OUT: texture_storage_3d<rgba16float, write>;
@group(0) @binding(3) var<storage, read_write> NEAR: array<vec4<u32>>;
#include "sphere/find.wgsl"
@compute @workgroup_size(8, 8)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
  let size = textureDimensions(OUT);
  if (any(gid.xy >= size.xy)) { return; }
  let st = (vec2<f32>(gid.xy) + 0.5) / vec2<f32>(size.xy);
  let lon = 6.28318530718 * (st.x - 0.5);
  let lat = 3.14159265359 * (st.y - 0.5);
  let q = globe_zoomed(vec3<f32>(cos(lat) * cos(lon), cos(lat) * sin(lon), sin(lat)));
  let f = globe_find(q);
  // Where the direction meets the triangle, as shares of its corners.
  let u = f.b - f.a;
  let v = f.c - f.a;
  let n = cross(u, v);
  let on = q * (dot(f.a, n) / dot(q, n)) - f.a;
  let w = clamp(vec2<f32>(dot(cross(on, v), n), dot(cross(u, on), n)) / dot(n, n), vec2<f32>(0.0), vec2<f32>(1.0));
  NEAR[gid.x + gid.y * size.x] = vec4<u32>(globe_cell(f.d, f.ia), globe_cell(f.d, f.ib), globe_cell(f.d, f.ic), pack2x16unorm(w));
}
