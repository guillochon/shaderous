// The cloud and the falling drops handed across the standard surfaces with the air (remap.wgsl).
#include "sphere/air/common.wgsl"
@group(0) @binding(1) var<storage, read> U: array<vec4<f32>>;
@group(0) @binding(2) var<storage, read> DROPS: array<vec2<f32>>;
@group(0) @binding(3) var<storage, read> SHIFT: array<vec2<f32>>;
@group(0) @binding(4) var<storage, read_write> OUT: array<vec2<f32>>;

fn layer(c: u32, k: i32) -> Layer {
  let q = u32(clamp(k, 0, i32(A.layers) - 1)) * A.cells + c;
  return Layer(vec4<f32>(DROPS[q], 0.0, 0.0), U[q].x);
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
  let f = handed(c, k + 1, s1).xy - handed(c, k, s0).xy;
  OUT[q] = DROPS[q] + (f - DROPS[q] * (s1 - s0)) / (U[q].x + s1 - s0);
}
