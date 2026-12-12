// An evolving metric on refined blocks: a ghost cell under a coarser leaf, in two steps.
//
// Such a cell is the quintic through 6^3 coarse cells (gr/z4c_blocks.wgsl mb_value), and
// formed directly it costs 216 cells read, as much as the right side of the equations for a
// cell. But a leaf's ghost cells beyond one face share the six coarse cells along that face's
// normal: the stencil there is the six on the far side of the leaf, whatever the cell. So
// gr/z4c_blocks_prolong.wgsl first sums those six, for each face, each of its two layers of
// ghost cells and each column of coarse cells the face's ghost cells can reach, into a
// scratch texture; a ghost cell is then the 6 x 6 sum over columns (gr/z4c_blocks_finish.wgsl).
//
// The scratch (which starts at the atlas layer mb_layer0() of slots) holds, for a leaf, 12 sheets of (BS / 2 + 12)^2 columns: sheet 2 (2 a + high) + up for
// the face of axis a (high: the upper one) and the layer whose cells are the upper halves of
// their coarse cells (up) or the lower; a column by the coarse cell's coordinates along the
// other two axes, from six below the leaf's first. A column that would need a coarse value
// which is itself interpolated (the coarse cell lies under finer leaves) is marked instead,
// and a ghost cell that reaches a marked column is formed the direct way (mb_value).
const PRW = BS / 2 + 12;
const PRD = 12;
const PR_MARK = 3.0e38;

@group(0) @binding(26) var PR0: texture_3d<f32>;

/** The other two axes of axis a, in order. */
fn mb_pro_e1(a: i32) -> vec3i { return vec3i(i32(a != 0), i32(a == 0), 0); }
fn mb_pro_e2(a: i32) -> vec3i { return vec3i(0, i32(a == 2), i32(a != 2)); }
fn mb_pro_dot(v: vec3i, e: vec3i) -> i32 { return v.x * e.x + v.y * e.y + v.z * e.z; }

struct MbPro {
  ok: bool,
  // The scratch texel of the first column, and the weights along the two axes.
  at: vec3i,
  w1: MbW6,
  w2: MbW6,
}

/**
 * For ghost cell l of the leaf in `slot` (g its cell on the leaf's level, src where the box's
 * edges fold it, away as gr/z4c_blocks_fill.wgsl has it), a cell under a coarser leaf: where
 * its 6 x 6 columns are in the scratch. Not ok where no axis has the cell beside the leaf, or
 * the columns fall outside the sheet (neither is met; the direct way then).
 */
fn mb_pro_plan(slot: i32, leaf: vec4i, g: vec3i, src: Z4cSrc, away: vec3i) -> MbPro {
  var p: MbPro;
  p.ok = false;
  // (A cell a half turn carried back is formed the direct way: its columns are another leaf's.)
  if (all(away == vec3i(0)) || src.turn > 0.5) { return p; }
  let a = select(select(2, 1, away.y != 0), 0, away.x != 0);
  let ea = vec3i(i32(a == 0), i32(a == 1), i32(a == 2));
  let e1 = mb_pro_e1(a);
  let e2 = mb_pro_e2(a);
  // A periodic edge's wrap is undone: the stencil is the same cells either way, and their
  // coordinates then stay beside the leaf's.
  let n = (ZP.root * BS) << vec3u(u32(leaf.x));
  let wrapped = ((g < vec3i(0)) & (ZP.lo == vec3i(0))) | ((g >= n) & (ZP.hi == vec3i(0)));
  let h = select(src.q, g, wrapped);
  let c = h >> vec3u(1u);
  let up = h & vec3i(1);
  let s1 = mb_stencil(leaf.x - 1, c, e1, mb_pro_dot(up, e1), mb_pro_dot(away, e1));
  let s2 = mb_stencil(leaf.x - 1, c, e2, mb_pro_dot(up, e2), mb_pro_dot(away, e2));
  let first = (leaf.yzw * BS) / 2 - vec3i(6);
  let u = mb_pro_dot(c - first, e1) + s1.start;
  let v = mb_pro_dot(c - first, e2) + s2.start;
  if (u < 0 || v < 0 || u + 5 >= PRW || v + 5 >= PRW) { return p; }
  let sheet = 2 * (2 * a + i32(mb_pro_dot(away, ea) > 0)) + mb_pro_dot(up, ea);
  p.at = (mb_slot_origin(slot) - vec3i(0, 0, mb_layer0())) * vec3i(PRW, PRW, PRD) + vec3i(u, v, sheet);
  p.w1 = s1.w;
  p.w2 = s2.w;
  p.ok = true;
  return p;
}

/** Whether none of the plan's columns is marked. */
fn mb_pro_whole(p: MbPro) -> bool {
  var whole = true;
  for (var k = 0; k < 6; k++) {
    for (var j = 0; j < 6; j++) {
      if (textureLoad(PR0, p.at + vec3i(j, k, 0), 0).x > 1.0e38) { whole = false; }
    }
  }
  return whole;
}
