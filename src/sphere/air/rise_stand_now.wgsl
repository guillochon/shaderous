// The vertical motion's part of the state's columns.
#include "sphere/air/common.wgsl"
@group(0) @binding(1) var<storage, read> U: array<vec4<f32>>;
@group(0) @binding(2) var<storage, read> HEAT: array<f32>;
const NOW = true;
fn mass_heat(q: u32) -> vec2<f32> { return vec2<f32>(U[q].x, HEAT[q]); }
fn rise_zeta(q: u32) -> f32 { return RISE[q].y; }
#include "sphere/air/rise_stand.wgsl"
