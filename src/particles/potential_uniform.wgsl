// Self-gravity's potential at a point of the uniform grid, cloud-in-cell (particles/reduce.wgsl),
// from the solved potential the gas's diagnostics read too (hydro/diagnostics.wgsl).
// Requires P and a binding PHI.
#include "particles/cic.wgsl"

@group(0) @binding(78) var PHI: texture_3d<f32>;

fn self_phi(x: vec3<f32>) -> f32 {
  let cl = cic_cloud(x);
  var phi = 0.0;
  for (var k = 0u; k < cl.count; k++) {
    phi += cic_weight(cl, k) * textureLoad(PHI, cic_cell(cl, k), 0).x;
  }
  return phi;
}
