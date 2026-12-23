// The sideways mixing of wind, heat and vapor along the layers (src/sphere/moist.ts, mix_rate.wgsl): what a cell gives a neighbor
// the neighbor gets, and across a slope steeper than the layers mix over there is no heat or vapor to give.
#include "sphere/air/common.wgsl"
struct Around { nbr: array<u32, 6>, w: array<f32, 6>, slope: array<f32, 6> }
@group(0) @binding(1) var<storage, read> U: array<vec4<f32>>;
@group(0) @binding(2) var<storage, read> HEAT: array<f32>;
@group(0) @binding(3) var<storage, read> VAPOR: array<f32>;
@group(0) @binding(4) var<storage, read> AROUND: array<Around>;
@group(0) @binding(5) var<storage, read> RATE: array<f32>;
@group(0) @binding(6) var<storage, read_write> OUT: array<vec4<f32>>;
@group(0) @binding(7) var<storage, read_write> OUT_HEAT: array<f32>;
@group(0) @binding(8) var<storage, read_write> OUT_VAPOR: array<f32>;

@compute @workgroup_size(256)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
  let i = item(gid);
  if (i >= A.cells * A.layers) { return; }
  let c = i % A.cells;
  let off = i - c;
  let u = U[i];
  let v = u.yzw / u.x;
  var dv = vec3<f32>(0.0);
  var dh = 0.0;
  var dq = 0.0;
  for (var j = 0u; j < 6u; j++) {
    let m = AROUND[c].nbr[j];
    if (m == NONE) { continue; }
    let q = off + m;
    let o = U[q];
    let f = AROUND[c].w[j] * 0.25 * (RATE[i] + RATE[q]) * (u.x + o.x);
    dv += f * (o.yzw / o.x - v);
    dh += f * AROUND[c].slope[j] * (HEAT[q] - HEAT[i]);
    dq += f * AROUND[c].slope[j] * (VAPOR[q] - VAPOR[i]);
  }
  // (The next step's forces take out what of a neighbor's wind points off the ground here: air/force.wgsl.)
  OUT[i] = vec4<f32>(u.x, u.yzw + dv);
  OUT_HEAT[i] = HEAT[i] + dh / u.x;
  OUT_VAPOR[i] = VAPOR[i] + dq / u.x;
}
