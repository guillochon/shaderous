// The network one thread per state (hydro/burn_net_core.wgsl net_step, as the burn pass runs it),
// on a list of states: the reference the batched network (net_batch_test.wgsl) is checked and
// timed against. IN, OUT as there.
#include "hydro/burn_net_core.wgsl"

@group(0) @binding(1) var<storage, read> IN: array<f32>;
@group(0) @binding(2) var<storage, read_write> OUT: array<f32>;

@compute @workgroup_size(64)
fn main(@builtin(global_invocation_id) gid: vec3<u32>, @builtin(num_workgroups) nw: vec3<u32>) {
  let k = gid.x + gid.y * nw.x * 64u;
  if (k >= arrayLength(&IN) / 16u) { return; }
  let i0 = k * 16u;
  var X: array<f32, 13>;
  for (var i = 0u; i < 13u; i++) { X[i] = IN[i0 + 3u + i]; }
  let D = net_step(IN[i0], IN[i0 + 1u], IN[i0 + 2u], X);
  for (var i = 0u; i < 13u; i++) { OUT[k * 13u + i] = D[i]; }
}
