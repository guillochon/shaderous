// The vertical motion's part of the columns half a step on.
#include "sphere/air/common.wgsl"
@group(0) @binding(1) var<storage, read> HALF: array<vec2<f32>>;
const NOW = false;
fn mass_heat(q: u32) -> vec2<f32> { return HALF[q]; }
fn load(q: u32) -> f32 { return 0.0; }
fn rise_zeta(q: u32) -> f32 { return RISE[q].w; }
#include "sphere/air/rise_stand.wgsl"
