// Refinement indicator: for every leaf block, the largest normalized second derivative of
// density or pressure over its cells (Lohner 1987, as in FLASH and PLUTO):
//   chi^2 = sum_d (q+ - 2 q + q-)^2 / sum_d (|q+ - q| + |q - q-| + EPS (|q+| + 2|q| + |q-|))^2
// over the axes d. It is near 1 at a discontinuity and falls as dx / L on a smooth profile of
// scale L, so smooth gradients (a disk, a stratified atmosphere) are not refined everywhere as
// a first difference would refine them. The EPS term keeps small ripples from counting.
// With self-gravity a block is also refined where the Jeans length is short: that indicator is
// scaled so it crosses the refinement threshold when the Jeans length falls below the
// requested number of cells.
// Where a preset asks for it (P.flags bit 4), every block that comes near a point mass is
// refined to the finest level, so its softening and sink are resolved as well as they can be.
// With species, the indicator also takes the jumps in each species' mass fraction between
// neighbors (<flag_species>, species/species.ts), so an interface is refined even where density
// and pressure are smooth across it: two gases in pressure and temperature balance, or an
// interface that has spread over a few coarse cells (which this indicator, built to ignore
// smooth profiles, would then leave coarse for good).
// With burning, it also takes how short the burning length is against the cell (<flag_burn>,
// burn/burn.ts), so a reaction zone is refined wherever it burns fast, smooth or not.
// Gas thinner than P.refine.x (ambient gas around a star, say) does not ask for refinement by
// the indicator: its ripples, relative to its own tiny density, are not worth resolving. Gas
// denser than P.refine.y, where a preset sets it, is refined to the finest level outright.
// About a black hole (general relativity, gr/metric.wgsl) every block that comes within
// GR_REFINE_R of it is refined to the finest level: the plunge inside the innermost stable
// orbit and the horizon. The cells the metric holds (inside the excised sphere, beyond the
// outer one) are no obstacle: their surfaces ask for nothing.
// One value per slot, accumulated with an atomic max on the float's bit pattern (which orders
// the same way as the float for non-negative values). Every gas cell writes at least a tiny
// positive value, so a block that reads exactly 0 lies wholly inside an obstacle.
const GAS_MIN = 1e-30;
const EPS = 0.01;
// (In units of the hole's mass: the innermost stable orbit of a hole without spin.)
const GR_REFINE_R = 6.0;
fn near_hole(slot: i32, l: vec3<i32>) -> bool {
  if (!GR) { return false; }
  var x = blk_pos(slot, l) - P.org.xyz - GR_X0;
  if (is2d()) { x.z = 0.0; }
  if (is1d()) { x.y = 0.0; }
  return length(x) < GR_REFINE_R * GR_M;
}
#include "hydro/common.wgsl"
#include "amr/grid.wgsl"
#include "amr/list.wgsl"
#include "gravity/bh.wgsl"

@group(0) @binding(1) var W1: texture_3d<f32>;
@group(0) @binding(2) var W2: texture_3d<f32>;
@group(0) @binding(3) var<storage, read_write> FLAGS: array<atomic<u32>>;
@group(0) @binding(4) var<storage, read> BH: Masses;

#include <flag_species>
#include <flag_burn>

// The cell lies near a point mass: within twice its softening or sink radius, whichever is
// larger, and at least four of this block's cells.
fn near_mass(slot: i32, l: vec3<i32>) -> bool {
  if ((P.flags & 16u) == 0u) { return false; }
  let x = blk_pos(slot, l);
  for (var i = 0u; i < min(mass_count(), 32u); i++) {
    let m = BH.list[i];
    var d = x - m.pos.xyz;
    if (is2d()) { d.z = 0.0; }
    let r = max(2.0 * max(m.vel.w, m.acc.w), 4.0 * blk_dx(slot));
    if (dot(d, d) < r * r) { return true; }
  }
  return false;
}

// A solid cell with a gas cell beside it.
fn solid_surface(c: vec3<i32>) -> bool {
  var gas = textureLoad(W1, c + vec3<i32>(1, 0, 0), 0).x >= 0.0 || textureLoad(W1, c - vec3<i32>(1, 0, 0), 0).x >= 0.0 ||
            (!is1d() && (textureLoad(W1, c + vec3<i32>(0, 1, 0), 0).x >= 0.0 || textureLoad(W1, c - vec3<i32>(0, 1, 0), 0).x >= 0.0));
  if (!is2d()) {
    gas = gas || textureLoad(W1, c + vec3<i32>(0, 0, 1), 0).x >= 0.0 || textureLoad(W1, c - vec3<i32>(0, 0, 1), 0).x >= 0.0;
  }
  return gas;
}

// Numerator and denominator of the indicator along one axis, for density (xy) and pressure (zw).
fn second(c: vec3<i32>, e: vec3<i32>, r0: f32, p0: f32) -> vec4<f32> {
  let rp = textureLoad(W1, c + e, 0).x;
  let rm = textureLoad(W1, c - e, 0).x;
  let pp = textureLoad(W2, c + e, 0).x;
  let pm = textureLoad(W2, c - e, 0).x;
  let dr = abs(rp - r0) + abs(r0 - rm) + EPS * (abs(rp) + 2.0 * abs(r0) + abs(rm));
  var dp = abs(pp - p0) + abs(p0 - pm) + EPS * (abs(pp) + 2.0 * abs(p0) + abs(pm));
  // A pressure that takes both signs (a liquid's) is near zero where nothing happens, and its
  // round-off there would count as ripples: its scale is rho c^2.
  if (p_signed()) {
    let cs = textureLoad(W2, c, 0).y;
    dp = abs(pp - p0) + abs(p0 - pm) + EPS * 4.0 * r0 * cs * cs;
  }
  return vec4<f32>(rp - 2.0 * r0 + rm, dr, pp - 2.0 * p0 + pm, dp);
}

// The indicator at gas cell c. A negative density marks a solid cell. The surface of an
// obstacle is always refined, so its shape is kept at the finest resolution. Along an axis
// with solid cells on both sides there is no flow to compare.
fn lohner(c: vec3<i32>) -> f32 {
  let r0 = textureLoad(W1, c, 0).x;
  let p0 = textureLoad(W2, c, 0).x;
  var num = vec2<f32>(0.0);
  var den = vec2<f32>(0.0);
  let axes = blk_axes();
  for (var a = 0; a < axes; a++) {
    var e = vec3<i32>(0);
    e[a] = 1;
    let sp = textureLoad(W1, c + e, 0).x < 0.0;
    let sm = textureLoad(W1, c - e, 0).x < 0.0;
    if (sp != sm && !GR) { return 1.0; }
    if (sp || sm) { continue; }
    let s = second(c, e, r0, p0);
    num += vec2<f32>(s.x * s.x, s.z * s.z);
    den += vec2<f32>(s.y * s.y, s.w * s.w);
  }
  let chi = sqrt(num / max(den, vec2<f32>(1e-30)));
  var ind = max(chi.x, chi.y);
  // A liquid's density and pressure are nearly uniform whatever it does: there the same
  // indicator on the velocity's components finds its shear layers and the edges of its
  // vortices (plans/incompressible.md 5.7). Ripples are measured against the largest speed the
  // run started with (P.ohm.z), so that gas at rest, whose velocity is round-off, asks for nothing.
  // The same holds of a gas with implicit pressure (P.ohm.y), which is there for low Mach numbers.
  if ((p_signed() || P.ohm.y > 0.0) && P.ohm.z > 0.0) {
    let v0 = textureLoad(W1, c, 0).yzw;
    var nv = 0.0;
    var dv = 0.0;
    for (var a = 0; a < axes; a++) {
      var e = vec3<i32>(0);
      e[a] = 1;
      let wp = textureLoad(W1, c + e, 0);
      let wm = textureLoad(W1, c - e, 0);
      if (wp.x < 0.0 || wm.x < 0.0) { continue; }
      let s2 = wp.yzw - 2.0 * v0 + wm.yzw;
      // (A velocity has no magnitude of its own to measure a ripple against, as a density has:
      // the floor is the run's speed alone.)
      let d1 = abs(wp.yzw - v0) + abs(v0 - wm.yzw) + EPS * 4.0 * P.ohm.z;
      nv += dot(s2, s2);
      dv += dot(d1, d1);
    }
    ind = max(ind, sqrt(nv / max(dv, 1e-30)));
  }
  return ind;
}

@compute @workgroup_size(8, 8, 4)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
  let inv = inv_interior(gid);
  if (!inv.ok) { return; }
  let c = atl(blk_origin(inv.slot), inv.l);
  // Inside an obstacle there is no flow to resolve: the gas kept there for when it is removed
  // may hold any jumps. Only the surface (seen from the gas cells beside it) asks for refinement.
  if (textureLoad(W1, c, 0).x < 0.0) {
    if (!GR && solid_surface(c)) { atomicMax(&FLAGS[u32(inv.slot)], bitcast<u32>(1.0)); }
    return;
  }
  var ind = max(max(lohner(c), species_indicator(c)), burn_indicator(c, blk_dx(inv.slot)));
  if (textureLoad(W1, c, 0).x < P.refine.x) { ind = 0.0; }
  // Above any threshold the refinement criterion may be given.
  if (near_mass(inv.slot, inv.l) || near_hole(inv.slot, inv.l)) { ind = 1e30; }
  // Gas above the preset's density for it (the stars of a collision) is kept at the finest level.
  if (P.refine.y > 0.0 && textureLoad(W1, c, 0).x > P.refine.y) { ind = 1e30; }
  if (has_potential() && P.geom.w > 0.0) {
    let rho = abs(textureLoad(W1, c, 0).x);
    let cs = textureLoad(W2, c, 0).y;
    let lj = cs * sqrt(3.14159265 / (P.G * rho)) * jeans_comoving();
    ind = max(ind, P.geom.z * P.geom.w * blk_dx(inv.slot) / lj);
  }
  atomicMax(&FLAGS[u32(inv.slot)], bitcast<u32>(max(ind, GAS_MIN)));
}
