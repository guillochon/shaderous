// Species on a uniform grid, second pass: move every species' mass rho X_i with the mass
// fluxes the update just recorded (hydro/species_on.wgsl), for all NG groups of four at once.
//
// Each face carries F X_i, with F its mass flux and X_i the upwind cell's mass fraction half
// a step ahead (hydro/species_predict.wgsl) plus half its limited slope toward the face: the
// MUSCL-Hancock reconstruction the passive scalar gets. Each species is limited on its own and
// the slopes then made to sum to zero (hydro/species_slopes.wgsl), so face values sum to one and sum_i rho X_i moves
// exactly as rho does: mass fractions stay in [0, 1] and keep summing to one, and a species
// that is the same everywhere stays so. What rounding leaves is removed by scaling the new
// values to the new density. Solid and fixed cells keep theirs. Where the composition sets the
// equation of state (species/mixture.ts), the cell's moments are written beside them.
#include "hydro/species_common.wgsl"

@group(0) @binding(4) var N1: texture_3d<f32>;   // state after the update
@group(0) @binding(6) var SO: texture_storage_3d<rgba32float, write>;
@group(0) @binding(7) var<storage, read> MF: array<f32>;
@group(0) @binding(8) var SH: texture_3d<f32>;   // X half a step ahead

fn mf_index(c: vec3<i32>, axis: i32) -> u32 {
  let n = vec3<u32>(P.dims.xyz) + 1u;
  let u = vec3<u32>(c);
  return ((u.z * n.y + u.y) * n.x + u.x) * 3u + u32(axis);
}

// With a magnetic field and two ANEOS materials: cell c (of moments k) against its face neighbors
// across `axis` (mhd/face_flux.wgsl mq_blend).
fn across_guard(c: vec3<i32>, axis: i32, k: vec4<f32>) -> f32 {
  var w = 0.0;
  for (var b = 0; b < select(3, 2, P.dims.z == 1u); b++) {
    if (b == axis) { continue; }
    let e = unit(b);
    w = max(w, max(comp_jump(k, comp_moments(load_x(c - e))), comp_jump(k, comp_moments(load_x(c + e)))));
  }
  return w;
}

// Net inflow of every species through the two faces of cell c along one axis, given the
// fractions of the five cells around it at the start of the step, k = -2 .. 2 (index k + 2).
// (R, z) and (r, theta) runs weigh each face's flux by its area over the cell's volume / dx, as
// the hydro does (hydro/flux.wgsl cyl_face, sph_face): the records hold the bare fluxes.
fn axis_inflow(c: vec3<i32>, axis: i32, cells: array<array<vec4<f32>, NG>, 5>, acc: ptr<function, array<vec4<f32>, NG>>) {
  let e = unit(axis);
  // With a magnetic field and two ANEOS materials, the guard of the MHD faces
  // (mhd/face_flux.wgsl mq_blend): a cell whose composition differs from any face neighbor's
  // sends its own fractions through its faces. (Cells 1 to 3 of the five are the upwind ones of
  // the two faces.)
  var guard = vec3<f32>(0.0);
  if (COMP_MATERIALS && SPECIES_MHD) {
    let k0 = comp_moments(cells[0]);
    let k1 = comp_moments(cells[1]);
    let k2 = comp_moments(cells[2]);
    let k3 = comp_moments(cells[3]);
    let k4 = comp_moments(cells[4]);
    guard = vec3<f32>(
      max(max(comp_jump(k1, k0), comp_jump(k1, k2)), across_guard(c - e, axis, k1)),
      max(max(comp_jump(k2, k1), comp_jump(k2, k3)), across_guard(c, axis, k2)),
      max(max(comp_jump(k3, k2), comp_jump(k3, k4)), across_guard(c + e, axis, k3)),
    );
  }
  var fw = vec2<f32>(1.0);
  if (cylindrical() && axis == 0) { fw = cyl_weights(c.x); }
  if (spherical()) {
    let g = sph_cell(c.x, c.y);
    // (3D: the phi faces' weight, docs/numerics.md.)
    if (axis < 2) { fw = select(g.wt, g.wr, axis == 0); } else if (g.wp > 0.0) { fw = vec2<f32>(g.wp); }
  }
  for (var side = 0; side < 2; side++) {
    // Face between cells k = side - 1 and k = side (index side + 1 and side + 2).
    let F = MF[mf_index(c + side * e, axis)];
    let up = select(side + 2, side + 1, F >= 0.0);      // index of the upwind cell
    let toward = select(-0.5, 0.5, F >= 0.0);           // half a slope toward its upper or lower face
    let s = slopes(cells[up - 1], cells[up], cells[up + 1]);
    let m = bc_map(c + (up - 2) * e).c;
    var xf: array<vec4<f32>, NG>;
    for (var g = 0u; g < NG; g++) { xf[g] = textureLoad(SH, group_at(m, g), 0) + toward * s[g]; }
    // Toward first order as far as the hydro is (comp_first_order): the upwind cell as it is.
    if (COMP) {
      var w = comp_first_order(m);
      if (COMP_MATERIALS && SPECIES_MHD) { w = max(w, select(select(guard.z, guard.y, up == 2), guard.x, up == 1)); }
      for (var g = 0u; g < NG; g++) { xf[g] = mix(xf[g], cells[up][g], w); }
    }
    xf = face_fractions(xf);
    let w = select(-F * fw.y, F * fw.x, side == 0);  // inflow through the lower face, outflow through the upper
    for (var g = 0u; g < NG; g++) { (*acc)[g] += w * xf[g]; }
  }
}

@compute @workgroup_size(8, 8, 4)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
  if (any(gid >= P.dims.xyz)) { return; }
  let c = vec3<i32>(gid);
  if (held(c)) {
    var u: array<vec4<f32>, NG>;
    for (var g = 0u; g < NG; g++) {
      u[g] = textureLoad(S, group_at(c, g), 0);
      textureStore(SO, group_at(c, g), u[g]);
    }
    if (COMP) { comp_store(c, comp_moments(u)); }
    return;
  }
  // Every cell of the stencil, two each way along the axes in use.
  g_inner = stencil_inside(c, 2);
  var acc: array<vec4<f32>, NG>;
  let flat = P.dims.z == 1u;
  for (var a = 0; a < 3; a++) {
    if (a == 2 && flat) { break; }
    let e = unit(a);
    var cells: array<array<vec4<f32>, NG>, 5>;
    for (var k = 0; k < 5; k++) { cells[k] = load_x(c + (k - 2) * e); }
    axis_inflow(c, a, cells, &acc);
  }
  let dtdx = clock.dt / cell_dx(P.dx, clock.ah);
  var out: array<vec4<f32>, NG>;
  var sum = 0.0;
  for (var g = 0u; g < NG; g++) {
    out[g] = max(textureLoad(S, group_at(c, g), 0) + dtdx * acc[g], vec4<f32>(0.0));
    sum += dot(out[g], vec4<f32>(1.0));
  }
  let scale = textureLoad(N1, c, 0).x / max(sum, 1e-30);
  for (var g = 0u; g < NG; g++) { textureStore(SO, group_at(c, g), out[g] * scale); }
  if (COMP) { comp_store(c, comp_moments(out)); }
}
