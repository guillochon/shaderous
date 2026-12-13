// The <rays> slot of the ray-marcher (render/raymarch.wgsl) for the picture whose rays are
// straight lines through the box: no lensed march is compiled.
const LENSED = false;
fn fs_lensed(in: VOut) -> vec4<f32> { return vec4<f32>(0.0); }
