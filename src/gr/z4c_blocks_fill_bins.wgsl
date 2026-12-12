// An evolving metric on refined blocks, per-block timesteps (gr/z4c_blocks.ts stepBins): the
// cells with their ghost layers of the leaves being stepped (the levels of MB.mask), as
// gr/z4c_blocks_fill.wgsl fills every leaf's. A ghost cell under a leaf that is not being
// stepped is read from that leaf's state brought to this stage's time (the slot
// <metric_source> with bins: W). The pass starts at the atlas layer MB.layer0 of slots.
#include "gr/z4c_blocks.wgsl"
#include "gr/z4c_blocks_pro.wgsl"

// 0: a ghost cell under a coarser leaf formed here, the direct way (to compare with).
override TWO_STEP: i32 = 1;

@group(0) @binding(13) var OUT0: texture_storage_3d<rgba32float, write>;
@group(0) @binding(14) var OUT1: texture_storage_3d<rgba32float, write>;
@group(0) @binding(15) var OUT2: texture_storage_3d<rgba32float, write>;
@group(0) @binding(16) var OUT3: texture_storage_3d<rgba32float, write>;
@group(0) @binding(17) var OUT4: texture_storage_3d<rgba32float, write>;
@group(0) @binding(18) var OUT5: texture_storage_3d<rgba32float, write>;

@compute @workgroup_size(4, 4, 4)
fn main(@builtin(global_invocation_id) gid: vec3u) {
  let c = vec3i(gid) + vec3i(0, 0, MB.layer0 * PADW);
  let s = c / PADW;
  if (s.x >= ZP.atlas || s.y >= ZP.atlas) { return; }
  let slot = s.x + ZP.atlas * (s.y + ZP.atlas * s.z);
  if (slot >= ZP.count) { return; }
  let leaf = LEAF[slot];
  if (((MB.mask >> u32(leaf.x)) & 1u) == 0u) { return; }
  let l = c - s * PADW - NGH;
  let g = leaf.yzw * BS + l;
  var v: Z4cSet;
  if (all(l >= vec3i(0)) && all(l < vec3i(BS))) {
    v = mb_direct(slot, l);
  } else {
    let src = mb_src(leaf.x, g);
    let n = (ZP.root * BS) << vec3u(u32(leaf.x));
    var away = vec3i(l >= vec3i(BS)) - vec3i(l < vec3i(0));
    away = select(away, vec3i(0), ((g < vec3i(0)) & (ZP.lo != vec3i(0))) | ((g >= n) & (ZP.hi != vec3i(0))));
    if (TWO_STEP > 0 && leaf.x > 0) {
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
