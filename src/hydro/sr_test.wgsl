// Evaluates the special-relativistic recovery and closed form (hydro/sr.wgsl) on a list of
// stored states, for validation (src/validation/sr.ts sr-recovery). Each state is two entries
// of IN: (D, S) and (tau, e, e0, 0), with e the internal energy for the closed form and e0 the
// recovery's guess. OUT gets the recovery as (rho, u) and (p, floored, 0, 0), then the closed
// form as (rho, u) and (p, 0, 0, 0).
#include "hydro/common.wgsl"

@group(0) @binding(1) var<storage, read> IN: array<vec4<f32>>;
@group(0) @binding(2) var<storage, read_write> OUT: array<vec4<f32>>;

@compute @workgroup_size(64)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
  let i = gid.x;
  if (2u * i + 1u >= arrayLength(&IN)) { return; }
  let a = IN[2u * i];
  let b = IN[2u * i + 1u];
  let r = sr_recover(a.x, a.yzw, b.x, b.z);
  OUT[4u * i] = vec4<f32>(r.rho, r.u);
  OUT[4u * i + 1u] = vec4<f32>(r.p, select(0.0, 1.0, r.floored), 0.0, 0.0);
  let c = sr_prim(a, vec4<f32>(b.x, b.y, 0.0, 0.0));
  OUT[4u * i + 2u] = vec4<f32>(c.rho, c.u);
  OUT[4u * i + 3u] = vec4<f32>(c.p, 0.0, 0.0, 0.0);
}
