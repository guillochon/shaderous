// The fastest signal of each workgroup's cells: the wind plus the speed of long waves.
#include "sphere/common.wgsl"
@group(0) @binding(1) var<storage, read> U: array<vec4<f32>>;
@group(0) @binding(2) var<storage, read_write> RATES: array<f32>;
var<workgroup> w: array<f32, 256>;

@compute @workgroup_size(256)
fn main(@builtin(global_invocation_id) gid: vec3<u32>, @builtin(local_invocation_index) l: u32, @builtin(workgroup_id) wid: vec3<u32>) {
  let c = cell_of(gid);
  var s = 0.0;
  if (c < G.cells) {
    let u = U[c];
    s = length(u.yzw) / u.x + sqrt(G.g * u.x);
    // (A state that is not a number stops the clock rather than passing unseen through max().)
    if (!(s < 1.0e30)) { s = 1.0e30; }
  }
  w[l] = s;
  workgroupBarrier();
  for (var h = 128u; h > 0u; h /= 2u) {
    if (l < h) { w[l] = max(w[l], w[l + h]); }
    workgroupBarrier();
  }
  if (l == 0u) { RATES[wid.x + wid.y * (G.row / 256u)] = w[0]; }
}
