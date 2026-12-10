// Primitives for every block, ghosts included, in one pass from the conserved state.
//
// Nothing is filled in place: each texel of W, interior or ghost, is computed from wherever
// its value lives in U. That is the cell itself, a neighboring block's cell, a boundary
// image, the restriction of a finer block, or an interpolation from a coarser one. (WebGPU
// cannot read and write one rgba32float texture in the same pass, so ghost zones cannot be
// copied within a texture.)
//
// The pass also does the first stage of the timestep reduction: each workgroup folds the
// signal rate and acceleration (per cell size) of the leaf cells it covers into shared
// atomics, and writes one record for the later stages of gpu/reduce.wgsl. Both are
// non-negative, so their bit patterns order as integers the way the floats do. Records of
// workgroups beyond the current block list are stale; the driver clears them when the list
// changes.
//
// Where the species set the equation of state (species/mixture.ts), each texel's composition
// moments are gathered from rho X like its state, used for its primitives and stored (KO) for
// the update.
#include "hydro/common.wgsl"
#include "gravity/ext_bind.wgsl"
#include <eos>
#include <limiter>
#include "hydro/pfloor.wgsl"
#include "hydro/prim.wgsl"
#include "hydro/diff_rate.wgsl"
#include "amr/grid.wgsl"
#include "amr/gr.wgsl"
#include "amr/list.wgsl"

@group(0) @binding(1) var U1: texture_3d<f32>;
@group(0) @binding(2) var U2: texture_3d<f32>;
@group(0) @binding(3) var W1: texture_storage_3d<rgba32float, write>;
@group(0) @binding(4) var W2: texture_storage_3d<rgba32float, write>;
@group(0) @binding(5) var G: texture_3d<f32>;
@group(0) @binding(6) var<storage, read_write> RATES: array<f32>;   // (max rate / dx, max |g| / dx) per workgroup

var<workgroup> wg_max: array<atomic<u32>, 2>;

#include "amr/cons.wgsl"
#include <bins>
#include <mid>
#include <comp_src>
#include <ap_acc>
// With radiation, its push on the timestep (amr/rad_rate_on.wgsl).
#include <rad_rate>

// Fine ghost cell l of block `slot`, interpolated from the coarser leaf `cs` beyond the face.
fn from_coarse(slot: i32, l: vec3<i32>, cs: i32) -> Cons {
  let gf = blk_coord(slot) * BS + l;                 // fine global cell index
  let nc = i32(P.amr.y) * BS * (1 << u32(bt(cs, 0u))); // coarse cells across the domain
  var gc = gf >> vec3<u32>(1u);                       // floor(gf / 2)
  gc = ((gc % nc) + nc) % nc;                         // periodic wrap
  var lc = gc - blk_coord(cs) * BS;
  if (is2d()) { lc.z = 0; }
  // The coarse cell (k = 0) and its neighbors along -x, +x, -y, +y, -z, +z, read in one loop
  // with one call of each reader. Compilers inline every call, unrolled loops included (u_at
  // restricts a refined block's cells on the fly): written out per neighbor and per kind of
  // block, these copies were three quarters of the pass's compile time. In 2D the z
  // neighbors are left unread (not ok), which prolong ignores there anyway.
  // A coarser block half way through its step is interpolated from its half-step prediction.
  let mid = mid_block(cs);
  var v: array<MaybeCons, 7>;
  // (The center and its neighbors along the axes there are: x and y in 2D, x alone in 1D.)
  let n = 1 + 2 * blk_axes();
  for (var k = 0; k < n; k++) {
    var at = lc;
    if (k > 0) { at[(k - 1) / 2] += select(-1, 1, (k & 1) == 0); }
    // An interior cell is its own source (u_near of the center is u_at's value exactly).
    // (On a metric a half-step prediction is turned to its state with its own cell's.)
    if (mid) {
      if (GR) { gr_at(gr_blk_x(cs, at)); }
      v[k] = MaybeCons(mid_cons(cs, at), true);
    } else { v[k] = u_near(cs, at); }
  }
  if (GR) { gr_at(gr_blk_x(slot, l)); }
  if (cylindrical()) { g_cyl_ic = f32(gc.x) + 0.5; }
  if (spherical()) { g_sph_pro = sph_centroid(bt(cs, 0u), gc.xy); }
  var u = prolong(v[0].u, v[1], v[2], v[3], v[4], v[5], v[6], gf & vec3<i32>(1));
  // (Special relativity: the coarse cell's own state where the interpolated one recovers outside
  // its neighborhood, amr/cons.wgsl sr_child_ok.)
  if (SR && !sr_child_ok(u, sr_bounds(v[0].u, v[1], v[2], v[3], v[4], v[5], v[6]))) { u = v[0].u; }
  g_cyl_ic = 0.0;
  return u;
}

@compute @workgroup_size(FLAT_WG)
fn main(
  @builtin(local_invocation_index) lix: u32,
  @builtin(workgroup_id) wid: vec3<u32>,
  @builtin(num_workgroups) num_wg: vec3<u32>,
) {
  let inv = inv_flat(wid, lix, NGH);
  if (inv.ok) {
    g_dx = blk_dx(inv.slot);
    let s = ghost_src(inv.slot, inv.l);
    if (s.kind != 2) {
      var u: Cons;
      // (On a metric: that of the cell the state is of, which is the source's own, or for a
      // ghost interpolated from a coarser block the ghost's.)
      if (s.kind == 0) {
        if (GR) { gr_at(gr_blk_x(s.slot, s.l)); }
        if (mid_block(s.slot)) { u = mid_cons(s.slot, s.l); } else { u = u_at(s.slot, s.l); }
      } else {
        if (GR) { gr_at(gr_blk_x(inv.slot, inv.l)); }
        u = from_coarse(inv.slot, inv.l, s.slot);
      }
      let c = atl(blk_origin(inv.slot), inv.l);
      if (COMP) {
        let k = comp_assembled(inv.slot, inv.l, s);
        comp_use(k);
        comp_store(c, k);
      }
      // (A ghost interpolated from a coarser block or restricted from a finer one: under special
      // relativity, its primitives recovered, its averaged internal energy being no recovery.)
      let made = s.kind != 0 || !blk_leaf(s.slot) || mid_block(s.slot);
      var w: Prims;
      if (SR && made) { w = prim_from_made(u.a, u.b); } else { w = prim_from_cons(u.a, u.b); }
      // The primitives have no spare component: a solid cell is marked by a negative density.
      let solid = u.b.w > 0.5;
      w.w1 = vec4<f32>(select(w.w1.x, -w.w1.x, solid), src_velocity(w.w1.yzw, s));

      textureStore(W1, c, w.w1);
      textureStore(W2, c, w.w2);

      let depth = select(BS, 1, is2d());
      // (The cells a metric holds set no step: hydro/rates.wgsl.)
      var gr_skip = false;
      if (GR) { gr_skip = gr_held(gr_blk_x(inv.slot, inv.l)); }
      if (all(inv.l >= vec3<i32>(0)) && all(inv.l < vec3<i32>(BS, BS, depth)) && blk_leaf(inv.slot) && !solid && !gr_skip) {
        // Unsplit scheme: the stable step is set by the sum of the per-axis signal speeds.
        // (With implicit pressure the sound speed only sets a ceiling: hydro/rates.wgsl.)
        let snd = select(1.0, P.ohm.y, P.ohm.y > 0.0);
        // (The radiation's push acts outside the implicit solve: it limits the step at full weight.)
        var cr2 = 0.0;
        if (RAD_RATE) { cr2 = rad_cs2(c, abs(w.w1.x), u.b.y); }
        let signal = sqrt(w.w2.y * w.w2.y * snd * snd + cr2);
        if (RAD_RATE) { w.w2.y = sqrt(w.w2.y * w.w2.y + cr2); }
        var rate = abs(w.w1.y) + abs(w.w1.z) + abs(w.w1.w) + P.geom.y * signal + diff_speed(abs(w.w1.x), w.w2.w) / select(1.0, P.cosmo.w, cosmo_on());
        // (Special relativity: each axis's fastest wave, summed: hydro/sr.wgsl.)
        if (SR) { rate = sr_rate(abs(w.w1.x), w.w1.yzw, w.w2.x); }
        // A spherical run: per axis over its own cell length (hydro/rates.wgsl).
        var geo = 0.0;
        if (cylindrical()) {
          var t = cyl_dt_terms(w.w1.yzw, w.w2.y, blk_pos(inv.slot, inv.l).x / g_dx, g_dx);
          if (SR) { t = sr_cyl_dt_terms(abs(w.w1.x), w.w1.yzw, w.w2.x, blk_pos(inv.slot, inv.l).x / g_dx, g_dx); }
          rate += t.x;
          geo = t.y;
          // Diffusion near the axis (hydro/rates.wgsl).
          rate += diff_speed(abs(w.w1.x), w.w2.w) / select(1.0, P.cosmo.w, cosmo_on()) * 0.5 * g_dx / blk_pos(inv.slot, inv.l).x;
        }
        if (spherical()) {
          let sg = blk_sph(inv.slot, inv.l);
          let h = sph_rate_h(sg);
          rate = (abs(w.w1.y) + w.w2.y) * h.x + (abs(w.w1.z) + w.w2.y) * h.y;
          // (3D: and along phi; docs/numerics.md.)
          if (sg.wp > 0.0) { rate += (abs(w.w1.w) + w.w2.y) * sg.wp; }
          // (Special relativity: hydro/rates.wgsl's, each axis's fastest wave over its own length.)
          var va = w.w1.yzw;
          if (SR) {
            rate = sr_rate_sph(abs(w.w1.x), w.w1.yzw, w.w2.x, h, sg.wp);
            va = w.w1.yzw / sqrt(1.0 + dot(w.w1.yzw, w.w1.yzw));
          }
          geo = sph_accel(sg, va, g_dx);
        }
        // Radiation: at most P.rad2.x sweeps of P.rad2.y dx / (d chat) a step, dx the cell's own
        // (hydro/clock.wgsl has the uniform grid's), as a rate the step's Courant number divides.
        if (RAD_RATE) { rate = max(rate, P.cfl * P.geom.y * P.rad.y / (P.rad2.x * P.rad2.y)); }
        var g = P.gext.xyz;
        if (P.grav_on != 0u) { g += textureLoad(G, c, 0).xyz; }
        g += ext_accel_wb(blk_pos(inv.slot, inv.l), g_dx);
        var acc = length(g);
        // (A metric's pull, as gravity's.)
        if (GR) { acc = gr_accel(gr_blk_x(inv.slot, inv.l)); }
        // Implicit pressure for a gas: the solved pressure's own acceleration, less the field's
        // that balances it in gas at rest, limits the step too (hydro/rates.wgsl has why).
        if (AP_ACC) { acc = max(acc, length(ap_pressure_accel(c, abs(w.w1.x), g_dx) + g)); }
        atomicMax(&wg_max[0], bitcast<u32>(rate / g_dx));
        atomicMax(&wg_max[1], bitcast<u32>((acc + geo) / g_dx));
      }
    }
  }
  workgroupBarrier();
  if (lix == 0u) {
    // Record grid: the workgroups of a block along x, the blocks of the list along y.
    let base = (flat_row(wid) * num_wg.x + wid.x) * 2u;
    RATES[base] = bitcast<f32>(atomicLoad(&wg_max[0]));
    RATES[base + 1u] = bitcast<f32>(atomicLoad(&wg_max[1]));
  }
}
