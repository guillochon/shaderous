// Species on a uniform grid, first pass: every cell's mass fractions half a step ahead,
// X - dt/2 v . grad X with the cell's velocity and the limited slopes (hydro/species_slopes.wgsl),
// as hydro/predictor.wgsl advances the passive scalar. hydro/species.wgsl builds face values
// from these, so species are reconstructed as the passive scalar is, cross terms included.
#include "hydro/species_common.wgsl"

@group(0) @binding(6) var SH: texture_storage_3d<rgba32float, write>;

@compute @workgroup_size(8, 8, 4)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
  if (any(gid >= P.dims.xyz)) { return; }
  let c = vec3<i32>(gid);
  g_inner = stencil_inside(c, 1);
  let x = load_x(c);
  var xh = x;
  if (!held(c)) {
    let u = textureLoad(U1, c, 0);
    var v = u.yzw / max(u.x, P.rho_floor);
    // (Special relativity: u.yzw is S, not rho v. The velocity is u / W from the closed form.)
    if (SR) {
      let w = sr_prim(u, textureLoad(U2, c, 0));
      v = w.u / sqrt(1.0 + dot(w.u, w.u));
    }
    let h = 0.5 * clock.dt / cell_dx(P.dx, clock.ah);
    // (A spherical run's cells are dx / h long along r and theta: sph_cell. The polar step
    // taken as dx overshot the face values, and clipping them moved mass between species.)
    var hs = vec3<f32>(1.0);
    if (spherical()) {
      let g = sph_cell(c.x, c.y);
      hs = vec3<f32>(g.h, g.hp);
    }
    let flat = P.dims.z == 1u;
    for (var a = 0; a < 3; a++) {
      if (a == 2 && flat) { break; }
      let e = unit(a);
      let s = slopes(load_x(c - e), x, load_x(c + e));
      let ha = h * hs[a];
      for (var g = 0u; g < NG; g++) { xh[g] -= ha * v[a] * s[g]; }
    }
  }
  for (var g = 0u; g < NG; g++) { textureStore(SH, group_at(c, g), xh[g]); }
}
