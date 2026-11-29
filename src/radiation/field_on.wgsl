// With a magnetic field (mhd/): the field's energy B^2 / 2 of cell c, from the faces at the
// start of the commit, which the radiation does not change. The total energy holds it, so the
// commit's dual-energy synchronization takes it off with the kinetic energy
// (radiation/commit.wgsl). Requires P.
@group(0) @binding(9) var BF: texture_3d<f32>;
#include "mhd/bcell.wgsl"
fn rad_eb(c: vec3<i32>) -> f32 {
  let b = bcell(c);
  return 0.5 * dot(b, b);
}
