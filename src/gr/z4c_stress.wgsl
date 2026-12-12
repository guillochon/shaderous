// An evolving metric with gas (plans/evolving-metric.md stage 5; gr/coupled.ts): what the gas
// weighs in the metric's equations, at every cell, from the gas's stored state (hydro/sr.wgsl on
// a stored metric: sqrt(-g) times rho u^t, T^t_i and -T^t_t - rho u^t; the internal energy the
// last recovery found beside them) and the metric's fields of the same cell. As the observers
// of the slicing measure it:
//   the energy density   rho_ADM = rho h W^2 - p      = tau + D,
//   the momentum density S_i     = rho h W^2 v_i      = alpha T^t_i,
//   the stress           S_ij    = S_i S_j / (tau + D + p) + p gamma_ij,
// with D = rho W and tau the normal observer's energy less the rest mass (gr_normal). Only the
// pressure is taken from the recovery; the rest is the conserved state itself.
#include "gr/z4c.wgsl"

override GAMMA: f32 = 2.0;
override CHI_MIN: f32 = 1.0e-5;

@group(0) @binding(7) var U1: texture_3d<f32>;
@group(0) @binding(8) var U2: texture_3d<f32>;
@group(0) @binding(13) var OUT0: texture_storage_3d<rgba32float, write>;
@group(0) @binding(14) var OUT1: texture_storage_3d<rgba32float, write>;
@group(0) @binding(15) var OUT2: texture_storage_3d<rgba32float, write>;

@compute @workgroup_size(4, 4, 4)
fn main(@builtin(global_invocation_id) gid: vec3u) {
  let c = vec3i(gid);
  if (any(c >= ZP.n)) { return; }
  let u1 = textureLoad(U1, c, 0);
  let u2 = textureLoad(U2, c, 0);
  let f0 = textureLoad(IN0, c, 0);
  let f1 = textureLoad(IN1, c, 0);
  let f4 = textureLoad(IN4, c, 0);
  let f5 = textureLoad(IN5, c, 0);
  let chi = max(1.0 + f0.x, CHI_MIN);
  // sqrt(gamma) = chi^(-3/2); sqrt(-g) = alpha sqrt(gamma).
  let root = 1.0 / (chi * sqrt(chi));
  let alpha = 1.0 + f4.z;
  let beta = vec3f(f4.w, f5.x, f5.y);
  let D = u1.x / root;
  let S = u1.yzw / root;
  let tau = (u2.x - f4.z * u1.x + dot(beta, u1.yzw)) / (max(alpha, 1.0e-6) * root);
  let p = (GAMMA - 1.0) * max(u2.y, 0.0);
  let rho = max(tau + D, 0.0);
  let Q = max(rho + p, 1.0e-30);
  var a = vec4f(rho, S);
  var b = vec4f(S.x * S.x, S.x * S.y, S.x * S.z, S.y * S.y) / Q + (p / chi) * vec4f(1.0 + f0.y, f0.z, f0.w, 1.0 + f1.x);
  var d = vec4f(S.y * S.z / Q + (p / chi) * f1.y, S.z * S.z / Q + (p / chi) * (1.0 + f1.z), 0.0, 0.0);
  // (A state that is no gas's, which a failed cell can hold, weighs nothing.)
  if (!(u1.x > 0.0) || !(rho < 1.0e30) || !(dot(S, S) < 1.0e30)) {
    a = vec4f(0.0);
    b = vec4f(0.0);
    d = vec4f(0.0);
  }
  textureStore(OUT0, c, a);
  textureStore(OUT1, c, b);
  textureStore(OUT2, c, d);
}
