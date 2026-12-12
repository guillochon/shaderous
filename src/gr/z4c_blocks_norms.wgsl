// An evolving metric on refined blocks: what the reduction sums over the leaves' cells
// (gpu/reduce.wgsl; gr/z4c_blocks.ts). The squares of the eight constraints times the cell's
// volume, and the volume counted, leaving out cells nearer the origin than ZP.rmin; and over
// every cell the least lapse and the greatest size of any field.
#include "gr/z4c_blocks_cells.wgsl"
#include "gr/z4c_con.wgsl"
#include "gr/z4c_matter.wgsl"

fn red_cell(c: vec3i) -> Red {
  var r: Red;
  r[0] = 0.0;
  r[1] = 0.0;
  r[2] = 0.0;
  r[3] = 0.0;
  r[4] = 0.0;
  r[5] = 0.0;
  r[6] = 0.0;
  r[7] = 0.0;
  r[8] = 0.0;
  r[9] = 3.0e38;
  r[10] = 0.0;
  // (The reduction runs over the layers of slots the ghosted textures hold.)
  let ct = c + vec3i(0, 0, mb_layer0() * BS);
  let m = mb_at(ct);
  if (m.slot < 0) { return r; }
  var k = z4c_con(m.ghosted, m.dx);
  if (Z4C_MATTER) { k = z4c_matter_con(k, ct); }
  let inside = sqrt(dot(m.pos, m.pos)) < ZP.rmin;
  let vol = m.dx * m.dx * m.dx;
  let a = select(k[0] * k[0] * vol, vec4f(0.0), inside);
  let b = select(k[1] * k[1] * vol, vec4f(0.0), inside);
  r[0] = a.x;
  r[1] = a.y;
  r[2] = a.z;
  r[3] = a.w;
  r[4] = b.x;
  r[5] = b.y;
  r[6] = b.z;
  r[7] = b.w;
  r[8] = select(vol, 0.0, inside);
  let q = m.ghosted;
  let u4 = textureLoad(IN4, q, 0);
  r[9] = u4.z;
  let big = max(max(abs(textureLoad(IN0, q, 0)), abs(textureLoad(IN1, q, 0))), max(max(abs(textureLoad(IN2, q, 0)), abs(textureLoad(IN3, q, 0))), max(abs(u4), abs(textureLoad(IN5, q, 0)))));
  r[10] = max(max(big.x, big.y), max(big.z, big.w));
  return r;
}
