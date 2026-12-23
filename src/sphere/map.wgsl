// The state on the map of longitude and latitude, as the page reads a 2D grid's: (h, h times the
// wind east, h times the wind north, 0) and (the height of the surface, potential energy, h times the dye, 0), and in the third the
// vorticity, potential vorticity and divergence, and 1, which tells the display pass what it is.
#include "sphere/common.wgsl"
@group(0) @binding(1) var<storage, read> U: array<vec4<f32>>;
@group(0) @binding(2) var<storage, read> INDEX: array<u32>;
@group(0) @binding(3) var<storage, read> GEOM: array<vec4<f32>>;
@group(0) @binding(4) var<storage, read> NBR: array<u32>;
@group(0) @binding(5) var<storage, read> GRAD: array<f32>;
@group(0) @binding(6) var M1: texture_storage_3d<rgba32float, write>;
@group(0) @binding(7) var M2: texture_storage_3d<rgba32float, write>;
@group(0) @binding(8) var M3: texture_storage_3d<rgba32float, write>;
@group(0) @binding(9) var<storage, read> DYE: array<f32>; // (one value alone where the layer carries none)
#include "sphere/slopes.wgsl"

@compute @workgroup_size(8, 8)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
  if (any(gid.xy >= G.map.xy)) { return; }
  let c = INDEX[gid.x + gid.y * G.map.x];
  let u = U[c];
  let r = GEOM[c].xyz;
  // (East and north at the cell's own center; at a pole, along the texel's meridian.)
  let lon = 6.28318530718 * ((f32(gid.x) + 0.5) / f32(G.map.x) - 0.5);
  var e = vec3<f32>(-r.y, r.x, 0.0);
  if (dot(e, e) < 1.0e-8) { e = vec3<f32>(-sin(lon), cos(lon), 0.0); }
  e = normalize(e);
  let north = cross(r, e);
  let q = curl_div(c);
  let eint = 0.5 * G.g * u.x * u.x;
  var bed = 0.0;
  if (GROUND) { bed = bitcast<f32>(NBR[6u * G.cells + c]); }
  var dye = 0.0;
  if (arrayLength(&DYE) >= G.cells) { dye = DYE[c]; }
  textureStore(M1, vec3<i32>(vec2<i32>(gid.xy), 0), vec4<f32>(u.x, dot(u.yzw, e), dot(u.yzw, north), 0.0));
  textureStore(M2, vec3<i32>(vec2<i32>(gid.xy), 0), vec4<f32>(u.x + bed, eint, u.x * dye, 0.0));
  textureStore(M3, vec3<i32>(vec2<i32>(gid.xy), 0), vec4<f32>(q.x, (q.x + 2.0 * G.omega * r.z) / u.x, q.y, 1.0));
}
