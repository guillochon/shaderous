// The state after the hand-over, back where the step left it.
#include "sphere/air/common.wgsl"
@group(0) @binding(1) var<storage, read> U: array<vec4<f32>>;
@group(0) @binding(2) var<storage, read> HEAT: array<f32>;
@group(0) @binding(3) var<storage, read_write> OUT: array<vec4<f32>>;
@group(0) @binding(4) var<storage, read_write> OUT_HEAT: array<f32>;
@compute @workgroup_size(256)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
  let q = item(gid);
  if (q >= A.cells * A.layers) { return; }
  OUT[q] = U[q];
  OUT_HEAT[q] = HEAT[q];
}
