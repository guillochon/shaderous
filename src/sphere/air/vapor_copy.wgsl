// The vapor after the hand-over, back where the step left it.
#include "sphere/air/common.wgsl"
@group(0) @binding(1) var<storage, read> VAPOR: array<f32>;
@group(0) @binding(2) var<storage, read_write> OUT: array<f32>;
@compute @workgroup_size(256)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
  let q = item(gid);
  if (q < A.cells * A.layers) { OUT[q] = VAPOR[q]; }
}
