// Gravity field atlas, written once per step after the Poisson solve, for every block:
//   xyz = self-gravity's acceleration, from the new potential (interior cells)
//   w   = self-gravity's potential extrapolated half a step ahead, for the update's
//         time-centered energy source (interior cells and the first ghost layer) and the
//         well-balanced pressure reconstruction (both ghost layers)
// The point masses and the frame are not in it: each pass adds them itself (gravity/ext.wgsl).
// Self-gravity's net force and torque on the gas, which the adaptive mesh does not keep at zero,
// are taken off as a uniform acceleration a, with a . x put on the potential so that what the
// energy and the balanced reconstruction difference is the field the kicks use, and as a rigid
// turn's acceleration, which has no potential (<fix>, amr/amr_sim.ts encodeSelfForce).
// With per-block timesteps the half step is the block's own, and the pass runs over the
// blocks about to start a step.
#include "hydro/common.wgsl"
#include "amr/grid.wgsl"
#include "amr/list.wgsl"
#include <bins>
#include "amr/blk_dt.wgsl"

@group(0) @binding(1) var PHI: texture_3d<f32>;
@group(0) @binding(2) var PHI_OLD: texture_3d<f32>;
@group(0) @binding(3) var GOUT: texture_storage_3d<rgba32float, write>;
@group(0) @binding(5) var<storage, read> clock: Clock;

fn phi(c: vec3<i32>) -> f32 {
  return textureLoad(PHI, c, 0).x;
}

#include <half>
#include <fix>

@compute @workgroup_size(8, 8, 4)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
  let inv = inv_padded(gid, 2);
  if (!inv.ok) { return; }
  let l = inv.l;
  let out = vec3<i32>(l < vec3<i32>(0)) + vec3<i32>(l >= vec3<i32>(BS));
  let nout = out.x + out.y + out.z;
  if (nout > 1) { return; }
  let c = atl(blk_origin(inv.slot), l);
  var g = vec3<f32>(0.0);
  let self_gravity = has_potential();
  if (nout == 0 && self_gravity) {
    // (With comoving coordinates, the proper cell size: the field is the proper acceleration.)
    let h = cell_dx(blk_dx(inv.slot), clock.a1);
    if (is2d()) {
      // (The texel along z is another block's.)
      g = -vec3<f32>(
        phi(c + vec3<i32>(1, 0, 0)) - phi(c - vec3<i32>(1, 0, 0)),
        phi(c + vec3<i32>(0, 1, 0)) - phi(c - vec3<i32>(0, 1, 0)),
        0.0,
      ) * (0.5 / h);
    } else {
      g = -vec3<f32>(
        phi(c + vec3<i32>(1, 0, 0)) - phi(c - vec3<i32>(1, 0, 0)),
        phi(c + vec3<i32>(0, 1, 0)) - phi(c - vec3<i32>(0, 1, 0)),
        phi(c + vec3<i32>(0, 0, 1)) - phi(c - vec3<i32>(0, 0, 1)),
      ) * (0.5 / h);
    }
  }
  var ph = 0.0;
  if (self_gravity) {
    let x = blk_pos(inv.slot, l);
    if (nout == 0) { g -= fix_accel(x); }
    ph = phi_half(c, inv.slot) + fix_phi(x);
  }
  textureStore(GOUT, c, vec4<f32>(g, ph));
}
