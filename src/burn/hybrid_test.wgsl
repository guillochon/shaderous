// Rolls states out through the hybrid burning step (hydro/burn_hybrid.wgsl), for validation
// (burn-hybrid) against the float64 prototype (tools/burn/qse_proto.py hybrid_roll): as the burn
// pass (hydro/burn_net.wgsl) takes a network step, with the run's equation of state (Helmholtz,
// the composition varying) for the temperature, and no burning limiter.
// IN, per state (20 floats): rho (g/cm^3), T (K), step (s), steps, 13 mass fractions, 3 unused.
// OUT, per state (16 floats): the 13 mass fractions after the steps, T (K), and the first step's
// network weight and hand-off weight.
#include "hydro/common.wgsl"
#include <eos>
#include "hydro/burn_net_core.wgsl"
#include <burn_hybrid>

@group(0) @binding(1) var<storage, read> IN: array<f32>;
@group(0) @binding(2) var<storage, read_write> OUT: array<f32>;
// g/cm^3 and kelvin per code unit; code specific energy per erg/g
@group(0) @binding(3) var<uniform> HU: vec4<f32>;

fn moments(X: array<f32, 13>) -> vec4<f32> {
  var u: array<vec4<f32>, COMP_NG>;
  for (var i = 0u; i < 13u; i++) { u[i / 4u][i % 4u] = X[i]; }
  return comp_moments(u);
}

var<private> hb_rho: f32;
var<private> hb_e: f32;
fn hyb_temp(dq: f32, X1: array<f32, 13>) -> f32 {
  comp_use(moments(X1));
  let T = eos_temperature(hb_rho, hb_e + hb_rho * dq * HU.z) * HU.y;
  return select(1e7, clamp(T, 1e7, 3e10), T > 0.0);
}

@compute @workgroup_size(64)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
  g_dx = P.dx;
  let k = gid.x;
  if (k >= arrayLength(&IN) / 20u) { return; }
  let o = k * 20u;
  let rho_cgs = IN[o];
  let dt = IN[o + 2u];
  let steps = u32(IN[o + 3u]);
  var X: array<f32, 13>;
  for (var i = 0u; i < 13u; i++) { X[i] = IN[o + 4u + i]; }
  let rho = rho_cgs / HU.x;
  let lr = log(rho_cgs) / LN10;
  let log_h = log(dt) / LN10;
  comp_use(moments(X));
  var e = eos_eint_from_T(rho, IN[o + 1u] / HU.y);
  var T = IN[o + 1u];
  var w0 = vec2<f32>(0.0);
  for (var s = 0u; s < steps; s++) {
    hb_rho = rho;
    hb_e = e;
    let a = hyb_tables(lr, T, X, dt);
    var nA: array<f32, 13>;
    if (a.wnet > 0.0) { nA = net_step(lr, log(min(T, 3e10)) / LN10, log_h, X); }
    var b = a;
    var nB: array<f32, 13>;
    if (a.wb > 0.0) {
      b = hyb_handoff(lr, a, X);
      if (b.wnet > 0.0) { nB = net_step(lr, log(min(b.TB, 3e10)) / LN10, log(b.hB) / LN10, b.XB); }
    }
    if (s == 0u) { w0 = vec2<f32>(a.wnet, a.wb); }
    let D = hyb_combine(X, a, nA, b, nB);
    var de = 0.0;
    for (var i = 0u; i < 13u; i++) {
      de += NET_Q[i] * D[i];
      X[i] = max(X[i] + D[i], 0.0);
    }
    e += rho * de * 1e18 * HU.z;
    comp_use(moments(X));
    T = eos_temperature(rho, e) * HU.y;
    T = select(1e7, clamp(T, 1e7, 3e10), T > 0.0);
  }
  let r = k * 16u;
  for (var i = 0u; i < 13u; i++) { OUT[r + i] = X[i]; }
  OUT[r + 13u] = T;
  OUT[r + 14u] = w0.x;
  OUT[r + 15u] = w0.y;
}
