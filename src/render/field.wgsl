// Extracts the displayed quantity from the conserved state, normalized to [0, 1], into a
// filterable rgba16float volume the ray-marcher reads, and records the range of what it draws
// (render/field_value.wgsl). The slice and projection views read the cells themselves
// (plane() and column() below, render/project.wgsl).
#include "hydro/common.wgsl"
#include "gravity/ext_bind.wgsl"
#include <eos>
#include "hydro/pfloor.wgsl"
#include "hydro/prim.wgsl"
#include "render/field_value.wgsl"
#include "render/project.wgsl"

struct View {
  field: u32,      // index into FIELDS (src/problems/types.ts)
  logscale: u32,
  lo: f32,         // range ends, in log10 units when logscale is set
  hi: f32,
  nd: vec4<u32>,   // display volume size (used by the block-grid version); slice and projection map size in w
  cut: vec4<f32>,  // volume view: log10 of the minimum density shown, and 1 (0 in the slice view); slice position in z; 1 with isosurfaces on
  sp: vec4<u32>,   // mass fraction: species, texels along z between groups of four, groups; slice or projection axis in w
  win: vec4<f32>,  // a 1D run's map over a window of the box along x, from x to y (renderer.ts mapWindow); off where y <= x
}

// |x| over the top of the color range (a: for isosurfaces interpolated in the value rather than its log).
fn lin_scaled(x: f32) -> f32 {
  let top = select(log(max(abs(V.hi), 1.0e-30)) * 0.4342944819, V.hi, V.logscale != 0u);
  return abs(x) * exp2(-top * 3.321928095);
}

// Volume view: 1 where the gas is dense enough to be shown, stored in g.
fn shown(rho: f32) -> f32 {
  return select(0.0, 1.0, log(max(rho, 1.0e-30)) * 0.4342944819 >= V.cut.x);
}
@group(0) @binding(1) var<uniform> V: View;
@group(0) @binding(2) var U1: texture_3d<f32>;
@group(0) @binding(3) var U2: texture_3d<f32>;
@group(0) @binding(4) var VOL: texture_storage_3d<rgba16float, write>;
@group(0) @binding(7) var GF: texture_3d<f32>;   // self-gravity's field: acceleration, potential in w
@group(0) @binding(8) var<storage, read_write> RANGE: array<atomic<u32>, 132>;
@group(0) @binding(9) var S: texture_3d<f32>;     // rho X of the species, groups stacked along z
@group(0) @binding(10) var PB: texture_3d<f32>;   // predictor's (p, scalar, shock flag, first order), as of the last step
@group(0) @binding(13) var BF: texture_3d<f32>;   // face-centered magnetic field (mhd/common.wgsl); a placeholder without one
// The magnetic diagnostics' reduction (mhd/mhd.ts, MAG_OPS), as of the frame: [2] is the largest
// |B| anywhere. The divergence is shown over it, as the run's ∇·B diagnostic is, and the plasma
// beta takes at least (1e-4 of it)^2 for B^2: a block the field has not reached holds only
// round-off, whose divergence over its own |B| and whose beta would otherwise set the color range.
// A placeholder without a field.
@group(0) @binding(14) var<storage, read> MAG: array<f32, 4>;
// Burning's heating rate over the last step, per unit volume (burn/burn.ts); one texel of 0 without.
@group(0) @binding(15) var HEAT: texture_3d<f32>;

#include "mhd/common.wgsl"
#include "mhd/mri.wgsl"

// Radiation (radiation/radiation.ts): (E, F) as of the frame; a placeholder texel without.
@group(0) @binding(16) var RAD: texture_3d<f32>;
// A box of more than three dimensions (src/hyper/sim_n.ts): rho times the velocity along w, v, u
// at the cut; a 1-texel placeholder for any other run.
@group(0) @binding(17) var HX: texture_3d<f32>;
#include <opacity>
#include "radiation/common.wgsl"

// The radiation fields, F_RADIATION onward, at cell c of density rho and internal energy eint.
fn radiation_value(f: u32, c: vec3<i32>, rho: f32, eint: f32) -> f32 {
  if (P.rad.w == 0.0) { return 0.0; }
  let R = textureLoad(RAD, c, 0);
  let E = max(R.x, 0.0);
  let tau = kappa_rosseland(rho, eos_temperature(rho, eint)) * rho * P.dx;
  switch (f - F_RADIATION) {
    case 0u { return E; }
    case 1u { return sqrt(sqrt(E / rad_a())); }
    case 2u { return length(R.yzw); }
    case 3u { return select(0.0, length(R.yzw) / (rad_c() * E), E > 0.0); }
    case 4u { return tau; }
    default { return rad_reduction(tau); }
  }
}

// The magnetic fields, F_MAGNETIC onward, at cell c whose gas pressure is p and density rho, at
// x (relative to the box center).
fn magnetic_value(f: u32, c: vec3<i32>, p: f32, rho: f32, x: vec3<f32>) -> f32 {
  let B = bcell(c);
  var b2 = dot(B, B);
  // (Relativity: the strength and beta are of the field in the gas's frame, b^2 of mhd/rel.wgsl;
  // the metric and g_rel_B are the cell's already.)
  if (SR) { b2 = rel_kin(view_prim(textureLoad(U1, c, 0), textureLoad(U2, c, 0)).u, B).b2; }
  switch (f - F_MAGNETIC) {
    case 0u, 1u, 2u { return B[f - F_MAGNETIC]; }
    case 3u { return sqrt(b2); }
    case 4u {
      let floor = 1.0e-4 * MAG[2];
      return 2.0 * p / max(b2, max(floor * floor, 1.0e-30));
    }
    case 6u, 7u { return mri_quality(B, rho, p, x, P.dx)[f - F_MAGNETIC - 6u]; }
    default {
      var div = 0.0;
      for (var a = 0; a < 3; a++) {
        var e = vec3<i32>(0);
        e[a] = 1;
        div += bface(a, c + e) - bface(a, c);
      }
      return abs(div) / max(MAG[2], 1.0e-30);
    }
  }
}

// Velocity and density of a neighboring cell, clamped to the grid.
fn neighbor(c: vec3<i32>) -> vec4<f32> {
  let cc = clamp(c, vec3<i32>(0), vec3<i32>(P.dims.xyz) - 1);
  var u = textureLoad(U1, cc, 0);
  // (A gas stored as its deviation from a reference, hydro/ref_on.wgsl: the whole density.)
  if (REF_DEV) { u.x += ref_at(cc).x; }
  // (Special relativity: v and the proper density.)
  if (SR) {
    if (GR) { gr_at(gr_cell_x(cc)); }
    g_rel_B = bcell(cc);
    let w = view_prim(u, textureLoad(U2, cc, 0));
    return vec4<f32>(w.u / sqrt(1.0 + dot(w.u, w.u)), w.rho);
  }
  let rho = max(u.x, P.rho_floor);
  return vec4<f32>(u.yzw / rho, rho);
}

fn gradients(c: vec3<i32>) -> Grad {
  var d = array<vec4<f32>, 3>(vec4<f32>(0.0), vec4<f32>(0.0), vec4<f32>(0.0));
  let axes = select(3, 2, P.dims.z == 1u);
  for (var a = 0; a < axes; a++) {
    var e = vec3<i32>(0);
    e[a] = 1;
    d[a] = (neighbor(c + e) - neighbor(c - e)) / (2.0 * P.dx);
  }
  // d[a] = derivative along axis a of (vx, vy, vz, rho).
  return Grad(vec3<f32>(d[0].x, d[1].x, d[2].x), vec3<f32>(d[0].y, d[1].y, d[2].y), vec3<f32>(d[0].z, d[1].z, d[2].z), vec3<f32>(d[0].w, d[1].w, d[2].w));
}

// The field at cell c (display voxels are the grid's cells).
fn voxel(c: vec3<i32>) -> Cell {
  g_dx = P.dx;
  var u1 = textureLoad(U1, c, 0);
  var u2 = textureLoad(U2, c, 0);
  // A gas stored as its deviation from a reference (hydro/ref_on.wgsl): the whole state is shown.
  if (REF_DEV) {
    let r = ref_at(c);
    u1.x += r.x;
    u2 = vec4<f32>(u2.x + r.z, u2.y + r.z, u2.zw);
  }
  // (Read only where the texture is the grid's: a placeholder's texel would be any other cell's.)
  let hx = select(vec4<f32>(0.0), textureLoad(HX, c, 0), all(textureDimensions(HX) == P.dims.xyz));
  // (A globe keeps the derivatives of its wind there instead, taken on its own grid, and a 1 in w.)
  // (Air in many layers, sphere/air/map.wgsl: a 2 plus the rain, and the temperature, the level's height and the vapor in U2.)
  let globe = hx.w >= 1.0;
  g_vx = select(hx.xyz / max(u1.x, P.rho_floor), vec3<f32>(0.0), globe);
  var g: Grad;
  if (field_needs_grad(V.field)) { g = gradients(c); }
  // The uniform field's potential, measured from the box center, is not in the texture.
  let pos = (vec3<f32>(c) + 0.5) * P.dx + P.org.xyz;
  let xp = select(pos, vec3<f32>(pos.xy, 0.0), P.dims.z == 1u);
  let phi = textureLoad(GF, c, 0).w + ext_phi(xp) - dot(P.gext.xyz, xp);
  g_acc = P.gext.xyz;
  if (P.grav_on != 0u) { g_acc += textureLoad(GF, c, 0).xyz; }
  comp_use(comp_tex(c));
  if (GR) {
    g_gr_x = gr_cell_x(c);
    gr_at(g_gr_x);
  }
  if (SR) { g_rel_B = bcell(c); }
  var x = field_value(V.field, u1, u2, g, 0.0, phi);
  if (globe) {
    if (V.field == F_VORTICITY) { x = hx.x; }
    if (V.field == F_POTENTIAL_VORTICITY) { x = hx.y; }
    if (V.field == F_DIVERGENCE) { x = hx.z; }
    if (hx.w >= 2.0) {
      if (V.field == 1u) { x = u2.x; }
      if (V.field == F_HUMID) { x = u2.z; }
      if (V.field == F_RAIN) { x = hx.w - 2.0; }
    }
    if (V.field == F_LEVEL_HEIGHT) { x = select(u2.x, u2.y, hx.w >= 2.0); }
  }
  if (V.field == F_MASS_FRACTION) { x = mass_fraction(c); }
  if (V.field == F_NUCLEAR_HEATING) { x = textureLoad(HEAT, c, 0).x; }
  // (With MHD, PB is the half-step state's second texture, and the flag its fourth channel.)
  if (V.field == F_SHOCK) { x = textureLoad(PB, c, 0)[select(2, 3, (P.flags & 32u) != 0u)]; }
  if (V.field >= F_RADIATION && V.field < F_RADIATION + N_RADIATION) { x = radiation_value(V.field, c, max(u1.x, P.rho_floor), u2.y); }
  if (V.field >= F_MAGNETIC && V.field < F_MAGNETIC + N_MAGNETIC) { x = magnetic_value(V.field, c, eos_pressure(max(u1.x, P.rho_floor), u2.y), u1.x, xp); }
  return Cell(x, u1.x, u2.w > 0.5);
}

// The cell of the map's texel `ij` along the map's axes: one texel per cell, or two along a
// mirrored axis halved on a rectangular grid (src/domain.ts gridDims), whose map is still square.
fn map_cell(ij: vec2<i32>, ab: vec2<i32>) -> vec2<i32> {
  let side = i32(V.nd.w);
  return vec2<i32>((ij.x * i32(P.dims[ab.x])) / side, (ij.y * i32(P.dims[ab.y])) / side);
}

// Slice: the cell under texel `ij` of the map (one texel per cell).
fn plane(ij: vec2<i32>, ab: vec2<i32>, axis: i32) -> Plane {
  let depth = f32(P.dims[axis]);
  var c = vec3<i32>(0);
  let mc = map_cell(ij, ab);
  c[ab.x] = mc.x;
  c[ab.y] = mc.y;
  c[axis] = i32(clamp(floor(V.cut.z * depth), 0.0, depth - 1.0));
  return Plane(voxel(c), 1.0);
}

// Projection: the cells along `axis` through cell `ij` of the map (one map texel per cell).
fn column(ij: vec2<i32>, ab: vec2<i32>, axis: i32) -> Column {
  var s = Column(0.0, 0.0, 0.0, false);
  var c = vec3<i32>(0);
  let mc = map_cell(ij, ab);
  c[ab.x] = mc.x;
  c[ab.y] = mc.y;
  for (var k = 0; k < i32(P.dims[axis]); k++) {
    c[axis] = k;
    column_add(&s, voxel(c), P.dx, 1.0);
  }
  return s;
}

// Profile: the cell under a point, in fractions of the box (render/project.wgsl profile).
fn profile_cell(f: vec3<f32>) -> PointCell {
  var c = clamp(vec3<i32>(floor(f * vec3<f32>(P.dims.xyz))), vec3<i32>(0), vec3<i32>(P.dims.xyz) - 1);
  return PointCell(voxel(c), 0.0);
}

@compute @workgroup_size(8, 8, 4)
fn main(@builtin(global_invocation_id) gid: vec3<u32>, @builtin(local_invocation_index) lix: u32) {
  range_begin(lix);
  if (all(gid < P.dims.xyz)) {
    let c = vec3<i32>(gid);
    let q = voxel(c);
    if (!q.solid) { range_add(q.x); }
    // Solid: drawn as a body, not as gas.
    // b: log10 |value|, for the isosurfaces.
    textureStore(VOL, c, vec4<f32>(display_t(q.x, q.solid), select(0.0, shown(q.rho), V.cut.y != 0.0), log10_abs(q.x), lin_scaled(q.x)));
  }
  range_end(lix);
}

// The live stream's pack (stream/pack.wgsl): a uniform grid's blocks are its cells, cut 16 a
// side (io/view.ts blocksOfUniform), all at the finest level, so a sample is a cell.
fn pack_texel(cell: vec3<i32>, level: u32, k: i32) -> vec3<i32> {
  return min(cell, vec3<i32>(P.dims.xyz) - 1);
}
fn pack_bcc(c: vec3<i32>) -> vec3<f32> { return bcell(c); }
fn pack_flat() -> bool { return P.dims.z == 1u; }
fn pack_line() -> bool { return P.dims.y == 1u; }
#include "stream/pack.wgsl"
