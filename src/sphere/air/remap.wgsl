// The air handed across the standard surfaces (src/reference/atmosphere.ts remap and handed): what lies between a
// layer's surface and the standard one goes to the neighbor, by parabolas through the layers.
#include "sphere/air/common.wgsl"
@group(0) @binding(1) var<storage, read> U: array<vec4<f32>>;
@group(0) @binding(2) var<storage, read> HEAT: array<f32>;
@group(0) @binding(3) var<storage, read> SHIFT: array<vec2<f32>>;
@group(0) @binding(4) var<storage, read_write> OUT: array<vec4<f32>>;
@group(0) @binding(5) var<storage, read_write> OUT_HEAT: array<f32>;

// The wind and the heat.
fn layer(c: u32, k: i32) -> Layer {
  let q = u32(clamp(k, 0, i32(A.layers) - 1)) * A.cells + c;
  let u = U[q];
  return Layer(vec4<f32>(u.yzw / u.x, HEAT[q]), u.x);
}
#include "sphere/air/parabola.wgsl"

@compute @workgroup_size(256)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
  let q = item(gid);
  if (q >= A.cells * A.layers) { return; }
  let c = q % A.cells;
  let k = i32(q / A.cells);
  let s0 = SHIFT[q].x;
  var s1 = 0.0;
  if (k < i32(A.layers) - 1) { s1 = SHIFT[q + A.cells].x; }
  let u = U[q];
  let f = handed(c, k + 1, s1) - handed(c, k, s0);
  let d = u.x + s1 - s0;
  // (As a change, so that a column on its surfaces stays as it is.)
  OUT[q] = vec4<f32>(d, u.yzw + f.xyz);
  OUT_HEAT[q] = HEAT[q] + (f.w - HEAT[q] * (s1 - s0)) / d;
}
