// The view's specific entropy and vapor fraction (eos_entropy_si, eos_vapor_fraction) at a list
// of (rho, eint, moment y) states, for validation (validation/aneos.ts).
#include "hydro/common.wgsl"
#include <eos>

@group(0) @binding(1) var<storage, read> IN: array<vec4<f32>>;
@group(0) @binding(2) var<storage, read_write> OUT: array<vec4<f32>>;

@compute @workgroup_size(64)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
  g_dx = P.dx;
  if (gid.x >= arrayLength(&IN)) { return; }
  let rho = IN[gid.x].x;
  let eint = IN[gid.x].y;
  comp_use(vec4<f32>(1.0, IN[gid.x].z, 0.0, 1.0));
  OUT[gid.x] = vec4<f32>(eos_entropy_si(rho, eint), eos_vapor_fraction(rho, eint), 0.0, 0.0);
}
