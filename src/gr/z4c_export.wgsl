// An evolving metric with gas (plans/evolving-metric.md stage 5; gr/coupled.ts): the metric as
// the gas reads it (gr/stored.ts: alpha - 1 and beta^i; gamma_ij - delta_ij, the diagonal and
// the rest), from the fields (IN) and, beside it, how fast each of those changes, from the
// fields' rates (B): the gas's energy at infinity has a source where the metric changes in time.
//   gamma_ij = gamma~_ij / chi,   d_t gamma_ij = d_t gamma~_ij / chi - gamma~_ij d_t chi / chi^2.
#include "gr/z4c.wgsl"

override CHI_MIN: f32 = 1.0e-5;

@group(0) @binding(7) var B0: texture_3d<f32>;
@group(0) @binding(8) var B1: texture_3d<f32>;
@group(0) @binding(11) var B4: texture_3d<f32>;
@group(0) @binding(12) var B5: texture_3d<f32>;
@group(0) @binding(13) var OUT0: texture_storage_3d<rgba32float, write>;
@group(0) @binding(14) var OUT1: texture_storage_3d<rgba32float, write>;
@group(0) @binding(15) var OUT2: texture_storage_3d<rgba32float, write>;
@group(0) @binding(16) var OUT3: texture_storage_3d<rgba32float, write>;
@group(0) @binding(17) var OUT4: texture_storage_3d<rgba32float, write>;
@group(0) @binding(18) var OUT5: texture_storage_3d<rgba32float, write>;

@compute @workgroup_size(4, 4, 4)
fn main(@builtin(global_invocation_id) gid: vec3u) {
  let c = vec3i(gid);
  if (any(c >= ZP.n)) { return; }
  let f0 = textureLoad(IN0, c, 0);
  let f1 = textureLoad(IN1, c, 0);
  let f4 = textureLoad(IN4, c, 0);
  let f5 = textureLoad(IN5, c, 0);
  let r0 = textureLoad(B0, c, 0);
  let r1 = textureLoad(B1, c, 0);
  let r4 = textureLoad(B4, c, 0);
  let r5 = textureLoad(B5, c, 0);
  let chi = max(1.0 + f0.x, CHI_MIN);
  let i = 1.0 / chi;
  // (The departure of gamma_ii from 1 from the departures of gamma~_ii and chi, with nothing to cancel.)
  textureStore(OUT0, c, vec4f(f4.z, f4.w, f5.x, f5.y));
  textureStore(OUT1, c, vec4f((f0.y - f0.x) * i, (f1.x - f0.x) * i, (f1.z - f0.x) * i, 0.0));
  textureStore(OUT2, c, vec4f(f0.z * i, f0.w * i, f1.y * i, 0.0));
  let k = r0.x * i * i;
  textureStore(OUT3, c, vec4f(r4.z, r4.w, r5.x, r5.y));
  textureStore(OUT4, c, vec4f(r0.y * i - (1.0 + f0.y) * k, r1.x * i - (1.0 + f1.x) * k, r1.z * i - (1.0 + f1.z) * k, 0.0));
  textureStore(OUT5, c, vec4f(r0.z * i - f0.z * k, r0.w * i - f0.w * k, r1.y * i - f1.y * k, 0.0));
}
