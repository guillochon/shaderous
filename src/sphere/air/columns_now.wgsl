// The columns' sums of the state.
#include "sphere/air/common.wgsl"
@group(0) @binding(1) var<storage, read> U: array<vec4<f32>>;
@group(0) @binding(2) var<storage, read> HEAT: array<f32>;
fn mass_heat(q: u32) -> vec2<f32> { return vec2<f32>(U[q].x, HEAT[q]); }
#include "sphere/air/columns.wgsl"
