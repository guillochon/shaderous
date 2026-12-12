// An evolving metric on refined blocks: the second step of a ghost cell under a coarser leaf
// (gr/z4c_blocks_pro.wgsl): the 6 x 6 sum over the columns gr/z4c_blocks_prolong.wgsl formed.
// Writes those ghost cells only, after gr/z4c_blocks_fill.wgsl has written every other texel
// (and the ghost cells that reach a marked column).
#include "gr/z4c_blocks.wgsl"
#include <metric_span>
#include "gr/z4c_blocks_pro.wgsl"

@group(0) @binding(27) var PR1: texture_3d<f32>;
@group(0) @binding(28) var PR2: texture_3d<f32>;
@group(0) @binding(29) var PR3: texture_3d<f32>;
@group(0) @binding(30) var PR4: texture_3d<f32>;
@group(0) @binding(31) var PR5: texture_3d<f32>;
@group(0) @binding(13) var OUT0: texture_storage_3d<rgba32float, write>;
@group(0) @binding(14) var OUT1: texture_storage_3d<rgba32float, write>;
@group(0) @binding(15) var OUT2: texture_storage_3d<rgba32float, write>;
@group(0) @binding(16) var OUT3: texture_storage_3d<rgba32float, write>;
@group(0) @binding(17) var OUT4: texture_storage_3d<rgba32float, write>;
@group(0) @binding(18) var OUT5: texture_storage_3d<rgba32float, write>;

@compute @workgroup_size(4, 4, 4)
fn main(@builtin(global_invocation_id) gid: vec3u) {
  let c = vec3i(gid) + vec3i(0, 0, mb_layer0() * PADW);
  let s = c / PADW;
  if (s.x >= ZP.atlas || s.y >= ZP.atlas) { return; }
  let slot = s.x + ZP.atlas * (s.y + ZP.atlas * s.z);
  if (slot >= ZP.count) { return; }
  let leaf = LEAF[slot];
  if (leaf.x == 0 || !mb_stepped(leaf.x)) { return; }
  let l = c - s * PADW - NGH;
  if (all(l >= vec3i(0)) && all(l < vec3i(BS))) { return; }
  let g = leaf.yzw * BS + l;
  let src = mb_src(leaf.x, g);
  let f = mb_find(leaf.x, src.q / BS);
  if (f.x >= 0 || f.y >= leaf.x) { return; }
  let n = (ZP.root * BS) << vec3u(u32(leaf.x));
  var away = vec3i(l >= vec3i(BS)) - vec3i(l < vec3i(0));
  away = select(away, vec3i(0), ((g < vec3i(0)) & (ZP.lo != vec3i(0))) | ((g >= n) & (ZP.hi != vec3i(0))));
  let p = mb_pro_plan(slot, leaf, g, src, away);
  if (!p.ok) { return; }
  var sum = mb_zero();
  var whole = true;
  for (var k = 0; k < 6; k++) {
    let wk = mb_w6_at(p.w2, k);
    for (var j = 0; j < 6; j++) {
      let at = p.at + vec3i(j, k, 0);
      let t0 = textureLoad(PR0, at, 0);
      if (t0.x > 1.0e38) { whole = false; }
      sum = mb_add(sum, mb_scale(Z4cSet(t0, textureLoad(PR1, at, 0), textureLoad(PR2, at, 0), textureLoad(PR3, at, 0), textureLoad(PR4, at, 0), textureLoad(PR5, at, 0)), mb_w6_at(p.w1, j) * wk));
    }
  }
  if (!whole) { return; }
  let v = mb_ghost(sum, src);
  textureStore(OUT0, c, v.t0);
  textureStore(OUT1, c, v.t1);
  textureStore(OUT2, c, v.t2);
  textureStore(OUT3, c, v.t3);
  textureStore(OUT4, c, v.t4);
  textureStore(OUT5, c, v.t5);
}
