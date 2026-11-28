// The particles' density at a cell of the uniform grid, from their deposit (particles/deposit_uniform.wgsl),
// for the passes that make the Poisson source and the boundary's multipoles (gravity/rhs.wgsl,
// gravity/multipole.wgsl: the <prho> slot). Requires P.
#include "particles/dep_common.wgsl"

struct PartDep {
  lo: vec4<f32>,
  hi: vec4<f32>,
  info: vec4<u32>,
  dxf: vec4<f32>,
  dep: vec4<f32>,   // (fixed-point units per unit density, its inverse, the reference density, 0)
}
@group(0) @binding(74) var<uniform> PD: PartDep;
@group(0) @binding(80) var<storage, read> DEPR: array<u32>;

fn particle_rho(c: vec3<i32>) -> f32 {
  let i = dep_index(c);
  return (f32(DEPR[2u * i + 1u]) * 4294967296.0 + f32(DEPR[2u * i])) * PD.dep.y;
}
