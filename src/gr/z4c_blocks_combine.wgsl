// An evolving metric on refined blocks, per-block timesteps (gr/z4c_blocks.ts stepBins):
// out = ca a + cb b for every field of the cells of some levels' leaves (MB.mask), followed
// where asked by the algebraic constraints. The sums of a level's Runge-Kutta step, and of
// bringing a level's state to the time of another's stage.
#include "gr/z4c_blocks_cells.wgsl"
#include "gr/z4c_enforce.wgsl"
#include <metric_bins_control>

@group(0) @binding(20) var B0: texture_3d<f32>;
@group(0) @binding(21) var B1: texture_3d<f32>;
@group(0) @binding(22) var B2: texture_3d<f32>;
@group(0) @binding(23) var B3: texture_3d<f32>;
@group(0) @binding(24) var B4: texture_3d<f32>;
@group(0) @binding(25) var B5: texture_3d<f32>;
@group(0) @binding(13) var OUT0: texture_storage_3d<rgba32float, write>;
@group(0) @binding(14) var OUT1: texture_storage_3d<rgba32float, write>;
@group(0) @binding(15) var OUT2: texture_storage_3d<rgba32float, write>;
@group(0) @binding(16) var OUT3: texture_storage_3d<rgba32float, write>;
@group(0) @binding(17) var OUT4: texture_storage_3d<rgba32float, write>;
@group(0) @binding(18) var OUT5: texture_storage_3d<rgba32float, write>;

@compute @workgroup_size(4, 4, 4)
fn main(@builtin(global_invocation_id) gid: vec3u) {
  let c = vec3i(gid) + vec3i(0, 0, MB.layer0 * BS);
  let m = mb_at(c);
  if (m.slot < 0) { return; }
  if (((MB.mask >> u32(m.level)) & 1u) == 0u) { return; }
  var v = Z4cSet(
    MB.ca * textureLoad(IN0, c, 0) + MB.cb * textureLoad(B0, c, 0),
    MB.ca * textureLoad(IN1, c, 0) + MB.cb * textureLoad(B1, c, 0),
    MB.ca * textureLoad(IN2, c, 0) + MB.cb * textureLoad(B2, c, 0),
    MB.ca * textureLoad(IN3, c, 0) + MB.cb * textureLoad(B3, c, 0),
    MB.ca * textureLoad(IN4, c, 0) + MB.cb * textureLoad(B4, c, 0),
    MB.ca * textureLoad(IN5, c, 0) + MB.cb * textureLoad(B5, c, 0),
  );
  if (MB.enforce == 1u) { v = z4c_enforce(v); }
  textureStore(OUT0, c, v.t0);
  textureStore(OUT1, c, v.t1);
  textureStore(OUT2, c, v.t2);
  textureStore(OUT3, c, v.t3);
  textureStore(OUT4, c, v.t4);
  textureStore(OUT5, c, v.t5);
}
