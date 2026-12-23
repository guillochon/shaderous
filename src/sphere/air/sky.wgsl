// The view from space (render/earth.wgsl), first step: what its clouds are made of, a column of air at a time. SKY holds the relative
// humidity of its high, middle and low air (each a mean over the mass) and the root of the rain (mm a day), then the wind near the
// ground, east and north, in radians a day, and its speed in m/s.
#include "sphere/air/common.wgsl"
override SPEED: f32 = 1.0;       // a meter a second in the code's units
override RATIO: f32 = 0.622;     // the air's gas constant over the vapor's
@group(0) @binding(1) var<storage, read> U: array<vec4<f32>>;
@group(0) @binding(2) var<storage, read> HEAT: array<f32>;
@group(0) @binding(3) var<storage, read> VAPOR: array<f32>;
@group(0) @binding(4) var<storage, read> PS: array<f32>;
@group(0) @binding(5) var<storage, read> CELL: array<Cell>;
@group(0) @binding(6) var<storage, read_write> SKY: array<vec4<f32>>;

@compute @workgroup_size(128)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
  let c = gid.x + gid.y * 65535u * 128u;
  if (c >= A.cells) { return; }
  var top = 0.0;
  var damp = vec3<f32>(0.0);
  var mass = vec3<f32>(0.0);
  for (var k = 0u; k < A.layers; k++) {
    let i = k * A.cells + c;
    let d = U[i].x;
    let p = top + 0.5 * d; // (in 1000 hPa)
    top += d;
    let q = VAPOR[i];
    let T = HEAT[i] * pow(p, A.kappa) / A.cp / (1.0 + 0.608 * q);
    let most = RATIO * 0.0061078 / p * exp(-2.5e6 / 461.5 * (1.0 / T - 1.0 / 273.16));
    let at = vec3<f32>(select(0.0, d, p > 0.12 && p <= 0.42), select(0.0, d, p > 0.42 && p <= 0.7), select(0.0, d, p > 0.7 && p < 0.93));
    damp += at * q / most;
    mass += at;
  }
  let u = U[(A.layers - 1u) * A.cells + c];
  let v = u.yzw / u.x;
  let r = CELL[c].geom.xyz;
  let e = vec3<f32>(-r.y, r.x, 0.0) / max(length(r.xy), 1.0e-6);
  SKY[2u * c] = vec4<f32>(damp / max(mass, vec3<f32>(1.0e-6)), sqrt(max(PS[A.cells + c], 0.0)));
  SKY[2u * c + 1u] = vec4<f32>(dot(v, e), dot(v, cross(r, e)), length(v) / SPEED, 0.0);
}
