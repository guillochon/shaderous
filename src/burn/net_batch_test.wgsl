// The batched network (burn/network.ts netBatchSlot) on a list of states, for the validation's
// checks of it against the one-thread-per-cell network and their timing.
// IN: per state 16 floats, log10 rho, log10 T, log10 dt and the 13 mass fractions. OUT: per
// state the 13 changes.
#include <net_enable>
#include "hydro/burn_net_core.wgsl"
#include <burn_net_batch>

@group(0) @binding(1) var<storage, read> IN: array<f32>;
@group(0) @binding(2) var<storage, read_write> OUT: array<f32>;

@compute @workgroup_size(NB_THREADS)
fn main(@builtin(local_invocation_index) t: u32, @builtin(workgroup_id) wg: vec3<u32>, @builtin(num_workgroups) nw: vec3<u32>) {
  let n = arrayLength(&IN) / 16u;
  let k = (wg.x + wg.y * nw.x) * NB_CELLS + t;
  var X: array<f32, 13>;
  var log_dt = 0.0;
  if (t < NB_CELLS) {
    var f: array<f32, NET_IN>;
    if (k < n) {
      let i0 = k * 16u;
      for (var i = 0u; i < 13u; i++) { X[i] = IN[i0 + 3u + i]; }
      log_dt = IN[i0 + 2u];
      f = net_features(IN[i0], IN[i0 + 1u], log_dt, X);
    }
    for (var i = 0u; i < NET_IN; i++) { nb_put(t, i, f[i]); }
  }
  workgroupBarrier();
  nb_layers(t);
  if (t < NB_CELLS && k < n) {
    var z: array<f32, NET_OUT>;
    for (var j = 0u; j < NET_OUT; j++) { z[j] = nb_get(t, j); }
    let D = net_flow(z, X, log_dt);
    for (var i = 0u; i < 13u; i++) { OUT[k * 13u + i] = D[i]; }
  }
}
