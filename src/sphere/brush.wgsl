// An edit by hand: depth added or taken away, a storm in balance with the Coriolis force
// (src/sphere/forcing.ts stormAt), or dye.
#include "sphere/common.wgsl"
struct Brush {
  at: vec4<f32>,   // the center on the unit sphere, and the radius (a storm: the distance of its strongest wind)
  kind: u32,       // 0 depth, 1 a storm, 2 dye
  amount: f32,     // depth added at the center, the storm's wind, or the dye there
  softness: f32,
  at_rest: u32,    // depth: the fluid added brings no momentum
}
@group(0) @binding(1) var<uniform> B: Brush;
@group(0) @binding(2) var<storage, read> GEOM: array<vec4<f32>>;
@group(0) @binding(3) var<storage, read_write> U: array<vec4<f32>>;
@group(0) @binding(4) var<storage, read_write> DYE: array<f32>;

@compute @workgroup_size(256)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
  let c = cell_of(gid);
  if (c >= G.cells) { return; }
  let r = GEOM[c].xyz;
  let x = cross(B.at.xyz, r);
  let s = length(x);
  let d = atan2(s, dot(B.at.xyz, r)) / B.at.w;
  let u = U[c];
  if (B.kind == 1u) {
    if (d > 6.0) { return; }
    let e = exp(0.5 * (1.0 - d * d));
    let w = B.amount;
    let f = 2.0 * G.omega * B.at.z;
    let h = max(u.x - (f * w * B.at.w * G.radius * e + 0.5 * w * w * e * e) / G.g, 0.05 * u.x);
    let k = select(w * e / B.at.w, w * d * e / max(s, 1.0e-9), s > 1.0e-6);
    var v = u.yzw / u.x + k * x;
    v -= dot(v, r) * r;
    U[c] = vec4<f32>(h, h * v);
    return;
  }
  if (d >= 1.0) { return; }
  let edge = 1.0 - clamp(B.softness, 0.0, 1.0);
  let weight = 1.0 - smoothstep(edge, 1.0 + 1.0e-6, d);
  if (B.kind == 0u) {
    let h = max(u.x + B.amount * weight, 0.05 * u.x);
    // (Fluid taken away goes with its momentum, whatever is asked of the fluid added.)
    U[c] = vec4<f32>(h, u.yzw * select(h / u.x, 1.0, B.at_rest == 1u && h > u.x));
  } else {
    DYE[c] = clamp(DYE[c] + B.amount * weight, 0.0, 1.0);
  }
}
