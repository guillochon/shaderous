// How far below each layer's top surface the standard one lies (in pressure), from departures from the standard column.
#include "sphere/air/common.wgsl"
@group(0) @binding(1) var<storage, read> U: array<vec4<f32>>;
@group(0) @binding(2) var<storage, read> STD: array<Std>;
@group(0) @binding(3) var<storage, read_write> SHIFT: array<vec2<f32>>;

@compute @workgroup_size(256)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
  let c = item(gid);
  if (c >= A.cells) { return; }
  var p = 0.0;
  for (var k = 0u; k < A.layers; k++) { p += U[k * A.cells + c].x - STD[k].d; }
  var above = 0.0;
  SHIFT[c] = vec2<f32>(0.0);
  for (var k = 1u; k < A.layers; k++) {
    let q = k * A.cells + c;
    above += U[q - A.cells].x - STD[k - 1u].d;
    SHIFT[q] = vec2<f32>(STD[k - 1u].p * p - above, 0.0);
  }
}
