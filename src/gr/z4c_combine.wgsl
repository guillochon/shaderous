// An evolving metric: out = a + s b for every field, the sums of the Runge-Kutta step
// (gr/z4c.ts), followed where asked by the algebraic constraints (gr/z4c_enforce.wgsl, generated
// from src/reference/z4c_kernel.ts).
#include "gr/z4c.wgsl"
#include "gr/z4c_enforce.wgsl"

@group(0) @binding(7) var B0: texture_3d<f32>;
@group(0) @binding(8) var B1: texture_3d<f32>;
@group(0) @binding(9) var B2: texture_3d<f32>;
@group(0) @binding(10) var B3: texture_3d<f32>;
@group(0) @binding(11) var B4: texture_3d<f32>;
@group(0) @binding(12) var B5: texture_3d<f32>;
@group(0) @binding(13) var OUT0: texture_storage_3d<rgba32float, write>;
@group(0) @binding(14) var OUT1: texture_storage_3d<rgba32float, write>;
@group(0) @binding(15) var OUT2: texture_storage_3d<rgba32float, write>;
@group(0) @binding(16) var OUT3: texture_storage_3d<rgba32float, write>;
@group(0) @binding(17) var OUT4: texture_storage_3d<rgba32float, write>;
@group(0) @binding(18) var OUT5: texture_storage_3d<rgba32float, write>;

struct Z4cSum {
  s: f32,
  enforce: u32,
}
@group(0) @binding(19) var<uniform> ZS: Z4cSum;

@compute @workgroup_size(4, 4, 4)
fn main(@builtin(global_invocation_id) gid: vec3u) {
  let c = vec3i(gid);
  if (any(c >= ZP.n)) { return; }
  var v = Z4cSet(
    textureLoad(IN0, c, 0) + ZS.s * textureLoad(B0, c, 0),
    textureLoad(IN1, c, 0) + ZS.s * textureLoad(B1, c, 0),
    textureLoad(IN2, c, 0) + ZS.s * textureLoad(B2, c, 0),
    textureLoad(IN3, c, 0) + ZS.s * textureLoad(B3, c, 0),
    textureLoad(IN4, c, 0) + ZS.s * textureLoad(B4, c, 0),
    textureLoad(IN5, c, 0) + ZS.s * textureLoad(B5, c, 0),
  );
  if (ZS.enforce == 1u) { v = z4c_enforce(v); }
  textureStore(OUT0, c, v.t0);
  textureStore(OUT1, c, v.t1);
  textureStore(OUT2, c, v.t2);
  textureStore(OUT3, c, v.t3);
  textureStore(OUT4, c, v.t4);
  textureStore(OUT5, c, v.t5);
}
