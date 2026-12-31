// The sideways mixing of cloud and falling drops along the layers, as mix.wgsl's of vapor.
#include "sphere/air/common.wgsl"
struct Around { nbr: array<u32, 6>, w: array<f32, 6>, slope: array<f32, 6> }
@group(0) @binding(1) var<storage, read> U: array<vec4<f32>>;
@group(0) @binding(2) var<storage, read> DROPS: array<vec2<f32>>;
@group(0) @binding(3) var<storage, read> AROUND: array<Around>;
@group(0) @binding(4) var<storage, read> RATE: array<f32>;
@group(0) @binding(5) var<storage, read_write> OUT: array<vec2<f32>>;

@compute @workgroup_size(256)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
  let i = item(gid);
  if (i >= A.cells * A.layers) { return; }
  let c = i % A.cells;
  let off = i - c;
  let m = U[i].x;
  var d = vec2<f32>(0.0);
  for (var j = 0u; j < 6u; j++) {
    let n = AROUND[c].nbr[j];
    if (n == NONE) { continue; }
    let q = off + n;
    d += AROUND[c].w[j] * 0.25 * (RATE[i] + RATE[q]) * (m + U[q].x) * AROUND[c].slope[j] * (DROPS[q] - DROPS[i]);
  }
  OUT[i] = DROPS[i] + d / m;
}
