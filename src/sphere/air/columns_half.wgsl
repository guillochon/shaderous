// The columns' sums half a step on.
#include "sphere/air/common.wgsl"
@group(0) @binding(1) var<storage, read> HALF: array<vec2<f32>>;
fn mass_heat(q: u32) -> vec2<f32> { return HALF[q]; }
#include "sphere/air/columns.wgsl"
