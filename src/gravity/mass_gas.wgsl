// The gas's velocity where each point mass is, for the masses that move with it
// (gravity/bh_kick.wgsl gas_kick): cloud-in-cell over the cells around it on the uniform grid,
// weighted by their gas, (sum w rho v, sum w rho) into OUT from MASS_GAS_AT on, four floats a
// mass. Run after the masses' sums of the same state (gravity/mass_sums.ts).
#include "hydro/common.wgsl"
#include "gravity/bh.wgsl"
#include "particles/cic.wgsl"

@group(0) @binding(1) var U1: texture_3d<f32>;
@group(0) @binding(2) var<storage, read> BH: Masses;
@group(0) @binding(5) var<storage, read_write> OUT: array<f32>;

override MASS_GAS_AT: u32 = 321u;

@compute @workgroup_size(32)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
  let i = gid.x;
  if (i >= mass_count()) { return; }
  let cl = cic_cloud(BH.list[i].pos.xyz);
  var s = vec4<f32>(0.0);
  for (var k = 0u; k < cl.count; k++) {
    let u = textureLoad(U1, cic_cell(cl, k), 0);
    s += cic_weight(cl, k) * vec4<f32>(u.yzw, u.x);
  }
  let o = MASS_GAS_AT + 4u * i;
  OUT[o] = s.x;
  OUT[o + 1u] = s.y;
  OUT[o + 2u] = s.z;
  OUT[o + 3u] = s.w;
}
