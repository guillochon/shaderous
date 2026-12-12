// An evolving metric: what the reduction sums over the grid (gpu/reduce.wgsl; gr/z4c.ts). The
// squares of the eight constraints (gr/z4c_con.wgsl, generated from the reference kernel) and
// the cells counted, leaving out cells nearer the origin than ZP.rmin; and over every cell the
// least lapse and the greatest size of any field, which is not finite once the run has failed.
#include "gr/z4c.wgsl"
#include "gr/z4c_con.wgsl"

fn red_cell(c: vec3i) -> Red {
  var r: Red;
  var k = z4c_con(c, ZP.dx);
  if (Z4C_MATTER) { k = z4c_matter_con(k, c); }
  let inside = z4c_radius(c) < ZP.rmin;
  let a = select(k[0] * k[0], vec4f(0.0), inside);
  let b = select(k[1] * k[1], vec4f(0.0), inside);
  r[0] = a.x;
  r[1] = a.y;
  r[2] = a.z;
  r[3] = a.w;
  r[4] = b.x;
  r[5] = b.y;
  r[6] = b.z;
  r[7] = b.w;
  r[8] = select(1.0, 0.0, inside);
  let u4 = textureLoad(IN4, c, 0);
  r[9] = u4.z;
  let m = max(max(abs(textureLoad(IN0, c, 0)), abs(textureLoad(IN1, c, 0))), max(max(abs(textureLoad(IN2, c, 0)), abs(textureLoad(IN3, c, 0))), max(abs(u4), abs(textureLoad(IN5, c, 0)))));
  r[10] = max(max(m.x, m.y), max(m.z, m.w));
  return r;
}
