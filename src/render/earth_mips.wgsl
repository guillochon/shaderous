// The Earth's land and sea floor as textures (render/earth_ground.ts): r the height (m), g 1 on land and 0 at sea, and smaller and
// smaller copies of both, so that a place far away takes the mean of what a pixel covers.
@group(0) @binding(0) var CODE: texture_2d<i32>;
@group(0) @binding(1) var FROM: texture_2d<f32>;
@group(0) @binding(2) var S: sampler;
struct VOut { @builtin(position) pos: vec4<f32>, @location(0) uv: vec2<f32> }
@vertex
fn vs(@builtin(vertex_index) i: u32) -> VOut {
  let p = vec2<f32>(f32((i << 1u) & 2u), f32(i & 2u));
  return VOut(vec4<f32>(2.0 * p - 1.0, 0.0, 1.0), vec2<f32>(p.x, 1.0 - p.y));
}
@fragment
fn first(v: VOut) -> @location(0) vec4<f32> {
  let c = f32(textureLoad(CODE, vec2<i32>(v.pos.xy), 0).x);
  return vec4<f32>(select(50.0, 20.0, c > 0.0) * c, select(0.0, 1.0, c > 0.0), 0.0, 1.0);
}
@fragment
fn half(v: VOut) -> @location(0) vec4<f32> { return textureSampleLevel(FROM, S, v.uv, 0.0); }
