// An evolving metric on refined blocks: every leaf's cells with their ghost layers, from the
// state (gr/z4c_blocks.wgsl says how a ghost is found). With GHOSTS = 0 the same pass carries
// the state to a new mesh: each cell of each new leaf (DEST) is read from the old mesh, copied,
// averaged or interpolated as the old leaf over it is of the same level, finer or coarser.
#include "gr/z4c_blocks.wgsl"
#include "gr/z4c_blocks_pro.wgsl"

override GHOSTS: i32 = 2;
// 0: a ghost cell under a coarser leaf formed here, the direct way (to compare with).
override TWO_STEP: i32 = 1;

// The leaves written: the mesh's own, or the new mesh's.
@group(0) @binding(9) var<storage, read> DEST: array<vec4i>;
@group(0) @binding(13) var OUT0: texture_storage_3d<rgba32float, write>;
@group(0) @binding(14) var OUT1: texture_storage_3d<rgba32float, write>;
@group(0) @binding(15) var OUT2: texture_storage_3d<rgba32float, write>;
@group(0) @binding(16) var OUT3: texture_storage_3d<rgba32float, write>;
@group(0) @binding(17) var OUT4: texture_storage_3d<rgba32float, write>;
@group(0) @binding(18) var OUT5: texture_storage_3d<rgba32float, write>;

@compute @workgroup_size(4, 4, 4)
fn main(@builtin(global_invocation_id) gid: vec3u) {
  let w = BS + 2 * GHOSTS;
  let c = vec3i(gid);
  let s = c / w;
  if (s.x >= ZP.atlas || s.y >= ZP.atlas) { return; }
  let slot = s.x + ZP.atlas * (s.y + ZP.atlas * s.z);
  if (slot >= ZP.dest_count) { return; }
  let leaf = DEST[slot];
  let l = c - s * w - GHOSTS;
  let g = leaf.yzw * BS + l;
  var v: Z4cSet;
  if (GHOSTS > 0 && all(l >= vec3i(0)) && all(l < vec3i(BS))) {
    v = mb_direct(slot, l);
  } else {
    let src = mb_src(leaf.x, g);
    // Which side of the leaf a ghost cell lies on, along each axis (0: within its span, or
    // folded back by a mirror or an outgoing edge), for the interpolation from a coarser leaf.
    let n = (ZP.root * BS) << vec3u(u32(leaf.x));
    var away = vec3i(l >= vec3i(BS)) - vec3i(l < vec3i(0));
    away = select(away, vec3i(0), ((g < vec3i(0)) & (ZP.lo != vec3i(0))) | ((g >= n) & (ZP.hi != vec3i(0))));
    if (GHOSTS > 0 && TWO_STEP > 0 && leaf.x > 0) {
      // Under a coarser leaf: left to gr/z4c_blocks_finish.wgsl where its columns are whole.
      let f = mb_find(leaf.x, src.q / BS);
      if (f.x < 0 && f.y < leaf.x) {
        let p = mb_pro_plan(slot, leaf, g, src, away);
        if (p.ok && mb_pro_whole(p)) { return; }
      }
    }
    v = mb_ghost(mb_value(leaf.x, src.q, away), src);
  }
  textureStore(OUT0, c, v.t0);
  textureStore(OUT1, c, v.t1);
  textureStore(OUT2, c, v.t2);
  textureStore(OUT3, c, v.t3);
  textureStore(OUT4, c, v.t4);
  textureStore(OUT5, c, v.t5);
}
