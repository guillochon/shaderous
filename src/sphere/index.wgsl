// The cell under each texel of the map of longitude and latitude, once a run.
#include "sphere/common.wgsl"
struct Find { n: vec4<u32>, tri: array<vec4<f32>, 60>, zoom: vec4<f32> }
@group(0) @binding(1) var<uniform> FIND: Find;
@group(0) @binding(2) var<storage, read_write> INDEX: array<u32>;
#include "sphere/find.wgsl"

@compute @workgroup_size(8, 8)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
  if (any(gid.xy >= G.map.xy)) { return; }
  let st = (vec2<f32>(gid.xy) + 0.5) / vec2<f32>(G.map.xy);
  let lon = 6.28318530718 * (st.x - 0.5);
  let lat = 3.14159265359 * (st.y - 0.5);
  let q = globe_zoomed(vec3<f32>(cos(lat) * cos(lon), cos(lat) * sin(lon), sin(lat)));
  let f = globe_find(q);
  let s = vec3<f32>(dot(q, f.a), dot(q, f.b), dot(q, f.c));
  var p = f.ia;
  if (s.y > s.x && s.y >= s.z) { p = f.ib; } else if (s.z > s.x) { p = f.ic; }
  INDEX[gid.x + gid.y * G.map.x] = globe_cell(f.d, p);
}
