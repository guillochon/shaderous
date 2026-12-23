// Self-gravity's net force and torque on the gas (amr/amr_sim.ts encodeSelfForce), a reduction
// over the leaf cells, g the field atlas's self-gravity as the field pass left it (with the
// rigid motion's acceleration already taken off it, amr/gravity/fix_on.wgsl). Positions x are
// relative to the box's center.
//   0 m   1-3 m g   4-6 m x   7-9 m x cross g   10-12 m x^2, y^2, z^2   13-15 m xy, xz, yz
#include "hydro/common.wgsl"
#include "amr/grid.wgsl"

@group(0) @binding(1) var U1: texture_3d<f32>;
@group(0) @binding(4) var G: texture_3d<f32>;

fn red_cell(c: vec3<i32>) -> Red {
  var r = red_identity();
  let slot = c.x / BS;
  if (!blk_leaf(slot)) { return r; }
  let l = vec3<i32>(c.x % BS, c.y, c.z);
  let dx = blk_dx(slot);
  let a = atl(blk_origin(slot), l);
  // (A solid cell carries a negative density: it is not gas.)
  let m = max(textureLoad(U1, a, 0).x, 0.0) * dx * dx * dx;
  let g = textureLoad(G, a, 0).xyz;
  let x = blk_pos(slot, l);
  let t = m * cross(x, g);
  r[0] = m;
  r[1] = m * g.x;
  r[2] = m * g.y;
  r[3] = m * g.z;
  r[4] = m * x.x;
  r[5] = m * x.y;
  r[6] = m * x.z;
  r[7] = t.x;
  r[8] = t.y;
  r[9] = t.z;
  r[10] = m * x.x * x.x;
  r[11] = m * x.y * x.y;
  r[12] = m * x.z * x.z;
  r[13] = m * x.x * x.y;
  r[14] = m * x.x * x.z;
  r[15] = m * x.y * x.z;
  return r;
}
