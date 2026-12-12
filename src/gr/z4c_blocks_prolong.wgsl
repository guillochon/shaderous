// An evolving metric on refined blocks: the first step of a ghost cell under a coarser leaf
// (gr/z4c_blocks_pro.wgsl). For each leaf being filled, each face with a coarser leaf across
// it or across one of its edges or corners, each of the two layers and each column: the six
// coarse cells along the face's normal, summed with the layer's weights.
#include "gr/z4c_blocks.wgsl"
#include <metric_span>

const PRW = BS / 2 + 12;
const PRD = 12;
const PR_MARK = 3.0e38;

@group(0) @binding(13) var OUT0: texture_storage_3d<rgba32float, write>;
@group(0) @binding(14) var OUT1: texture_storage_3d<rgba32float, write>;
@group(0) @binding(15) var OUT2: texture_storage_3d<rgba32float, write>;
@group(0) @binding(16) var OUT3: texture_storage_3d<rgba32float, write>;
@group(0) @binding(17) var OUT4: texture_storage_3d<rgba32float, write>;
@group(0) @binding(18) var OUT5: texture_storage_3d<rgba32float, write>;

@compute @workgroup_size(4, 4, 4)
fn main(@builtin(global_invocation_id) gid: vec3u) {
  let size = vec3i(PRW, PRW, PRD);
  let c = vec3i(gid) + vec3i(0, 0, mb_layer0() * PRD);
  let s = c / size;
  if (s.x >= ZP.atlas || s.y >= ZP.atlas) { return; }
  let slot = s.x + ZP.atlas * (s.y + ZP.atlas * s.z);
  if (slot >= ZP.count) { return; }
  let leaf = LEAF[slot];
  let level = leaf.x;
  if (level == 0 || !mb_stepped(level)) { return; }
  let r = c - s * size;
  let face = r.z / 2;
  let up = r.z & 1;
  let a = face / 2;
  let high = (face & 1) == 1;
  let ea = vec3i(i32(a == 0), i32(a == 1), i32(a == 2));
  let e1 = vec3i(i32(a != 0), i32(a == 0), 0);
  let e2 = vec3i(0, i32(a == 2), i32(a != 2));
  let n = (ZP.root * BS) << vec3u(u32(level));
  let base = leaf.yzw * BS;
  // The layer's cells along the normal: not past a mirror or an outgoing edge (those ghost
  // cells are folded back into the box, and are not beside the leaf along this axis).
  let ga = base + ea * select(-2 + up, BS + up, high);
  if (any((ga < vec3i(0)) & (ZP.lo != vec3i(0))) || any((ga >= n) & (ZP.hi != vec3i(0)))) { return; }
  // A coarser leaf across the face, or across one of its edges or corners?
  var need = false;
  for (var d2 = -1; d2 <= 1; d2++) {
    for (var d1 = -1; d1 <= 1; d1++) {
      let o1 = select(select(BS / 2, -1, d1 < 0), BS, d1 > 0);
      let o2 = select(select(BS / 2, -1, d2 < 0), BS, d2 > 0);
      let src = mb_src(level, base + ea * select(-1, BS, high) + e1 * o1 + e2 * o2);
      let f = mb_find(level, src.q / BS);
      if (f.x < 0 && f.y < level) { need = true; }
    }
  }
  if (!need) { return; }
  // The six coarse cells on the far side of the leaf, and the layer's weights (mb_stencil's).
  let b = select(5, 0, high);
  let w = mb_w6(f32(b) + select(-0.25, 0.25, up == 1));
  let first = base / 2 - vec3i(6);
  let q0 = ea * ((ga.x * ea.x + ga.y * ea.y + ga.z * ea.z) >> 1u) - ea * b + e1 * (first.x * e1.x + first.y * e1.y + first.z * e1.z + r.x) + e2 * (first.x * e2.x + first.y * e2.y + first.z * e2.z + r.y);
  var sum = mb_zero();
  var whole = true;
  for (var i = 0; i < 6; i++) {
    // (As mb_value reads a coarse cell: the box's edges folded in; a leaf of that level or a
    // coarser one's cell standing in. Under finer leaves the value would be interpolated: marked.)
    let sc = mb_src(level - 1, q0 + ea * i);
    let f = mb_find(level - 1, sc.q / BS);
    if (f.x >= 0) {
      whole = false;
    } else {
      let d = u32(level - 1 - f.y);
      sum = mb_add(sum, mb_scale(mb_ghost(mb_direct(-1 - f.x, (sc.q >> vec3u(d)) % BS), sc), mb_w6_at(w, i)));
    }
  }
  if (!whole) { sum.t0.x = PR_MARK; }
  textureStore(OUT0, vec3i(gid), sum.t0);
  textureStore(OUT1, vec3i(gid), sum.t1);
  textureStore(OUT2, vec3i(gid), sum.t2);
  textureStore(OUT3, vec3i(gid), sum.t3);
  textureStore(OUT4, vec3i(gid), sum.t4);
  textureStore(OUT5, vec3i(gid), sum.t5);
}
