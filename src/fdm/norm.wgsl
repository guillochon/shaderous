// Reduction source (gpu/reduce.wgsl): the norm of the wavefunction, the sum of |psi|^2 over
// the cells (fdm/fdm_run.ts keeps it at its starting value).
#include "fdm/common.wgsl"

@group(0) @binding(1) var<storage, read> PSI: array<vec2<f32>>;

fn red_cell(c: vec3<i32>) -> Red {
  let z = PSI[u32(c.x) + F.n * (u32(c.y) + F.n * u32(c.z))];
  var r: Red;
  r[0] = dot(z, z);
  return r;
}
