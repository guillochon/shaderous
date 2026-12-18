// Diagnostics reduction source for fuzzy dark matter (fdm/fdm_run.ts, fdm/derive.wgsl).
// Channel order matches DIAG_OPS in src/sim.ts, without a gas's density floor, pressure or
// sound speed: U1 = (rho, j) with rho = |psi|^2, U2 = (e_kin, e_grad, phase, 0).
#include "hydro/common.wgsl"

@group(0) @binding(1) var U1: texture_3d<f32>;
@group(0) @binding(2) var U2: texture_3d<f32>;
@group(0) @binding(3) var PHI: texture_3d<f32>;

fn red_cell(c: vec3<i32>) -> Red {
  let u1 = textureLoad(U1, c, 0);
  let u2 = textureLoad(U2, c, 0);
  let dv = P.geom.x;
  let rho = u1.x;
  let speed = length(u1.yzw) / max(rho, 1.0e-30);
  let phi = textureLoad(PHI, c, 0).x;
  let egrav = select(0.0, 0.5 * (rho - P.rho_mean) * phi * dv, P.grav_on != 0u);
  let x = (vec3<f32>(c) + 0.5) * P.dx + P.org.xyz;

  var r0: Red;
  r0[0] = rho * dv;
  r0[1] = u1.y * dv;
  r0[2] = u1.z * dv;
  r0[3] = u1.w * dv;
  r0[4] = max(u2.x - u2.y, 0.0) * dv;
  r0[5] = u2.y * dv;
  r0[6] = egrav;
  r0[7] = 0.0;
  r0[8] = 0.0;
  r0[9] = 0.0;
  r0[10] = rho;
  r0[11] = rho;
  r0[12] = 0.0;
  r0[13] = 0.0;
  r0[14] = u2.z;
  r0[15] = u2.z;
  r0[16] = 0.0;
  r0[17] = 0.0;
  r0[18] = speed;
  r0[19] = speed;
  r0[20] = rho * dv * x.x;
  r0[21] = rho * dv * x.y;
  r0[22] = rho * dv * x.z;
  r0[23] = 0.0;
  r0[24] = 0.0;
  r0[25] = 0.0;
  r0[26] = 0.0;
  r0[27] = 0.0;
  return r0;
}
