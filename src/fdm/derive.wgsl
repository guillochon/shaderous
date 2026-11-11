// The wavefunction seen as a fluid (the Madelung form), written where the display, the
// diagnostics and the query tool read a gas (fdm/fdm_run.ts):
//   U1 = (rho, j), with rho = |psi|^2 and the momentum density j = (hbar / m) Im(psi* grad psi)
//   U2 = (kinetic energy density (hbar / m)^2 |grad psi|^2 / 2, the part of it that is not the
//        flow's, phase of psi, 0)
//   GF = (-grad V, V) and PHI = V
// The flow's kinetic energy is |j|^2 / (2 rho); what is left of the whole, the gradient (or
// "quantum") energy (hbar / m)^2 |grad sqrt(rho)|^2 / 2, takes the place of a gas's internal
// energy. Derivatives are centered differences, periodic.
#include "fdm/common.wgsl"

@group(0) @binding(1) var<storage, read> PSI: array<vec2<f32>>;
@group(0) @binding(2) var<storage, read> AUX: array<vec2<f32>>;
@group(0) @binding(3) var U1: texture_storage_3d<rgba32float, write>;
@group(0) @binding(4) var U2: texture_storage_3d<rgba32float, write>;
@group(0) @binding(5) var GF: texture_storage_3d<rgba32float, write>;
@group(0) @binding(6) var PHI: texture_storage_3d<r32float, write>;

fn at(c: vec3<i32>) -> u32 {
  let m = i32(F.n);
  let w = (c % m + m) % m;
  return u32(w.x) + F.n * (u32(w.y) + F.n * u32(w.z));
}

@compute @workgroup_size(8, 8, 4)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
  if (any(gid >= vec3<u32>(F.n))) { return; }
  let c = vec3<i32>(gid);
  let psi = PSI[at(c)];
  let rho = dot(psi, psi);
  let hm = 1.0 / F.m_hbar;
  let inv2dx = 0.5 / F.dx;
  var j = vec3<f32>(0.0);
  var g = vec3<f32>(0.0);
  var grad2 = 0.0;
  for (var a = 0; a < 3; a++) {
    var e = vec3<i32>(0);
    e[a] = 1;
    let d = (PSI[at(c + e)] - PSI[at(c - e)]) * inv2dx;
    j[a] = hm * (psi.x * d.y - psi.y * d.x);
    grad2 += dot(d, d);
    g[a] = (AUX[at(c + e)].x - AUX[at(c - e)].x) * inv2dx;
  }
  let ekin = 0.5 * hm * hm * grad2;
  // Never negative: |Im(psi* d psi)|^2 <= |psi|^2 |d psi|^2 along each axis.
  let eflow = 0.5 * dot(j, j) / max(rho, 1.0e-30);
  let V = AUX[at(c)].x;
  textureStore(U1, c, vec4<f32>(rho, j));
  textureStore(U2, c, vec4<f32>(ekin, max(ekin - eflow, 0.0), atan2(psi.y, psi.x), 0.0));
  textureStore(GF, c, vec4<f32>(-g, V));
  textureStore(PHI, c, vec4<f32>(V, 0.0, 0.0, 0.0));
}
