// Hancock predictor on the block grid: half-step states for every leaf's cells and for the
// first ghost layer. (Nothing reads the predictions of parents: the update and the flux
// matching at refinement boundaries only look at leaves.)
//
// A ghost's half-step state is the prediction of whatever cell it stands for, evaluated from
// that cell's own neighborhood. For a same-level neighbor that is exactly the neighbor's
// own prediction, so the two blocks compute identical fluxes at their shared face. A ghost
// next to a coarser block is predicted in place from this block's interpolated ghosts; the
// transverse slopes are dropped where they would need an edge ghost. Every block predicts
// with its own step, its ghosts included (per-block timesteps, amr/bins_on.wgsl).
#include "hydro/common.wgsl"
#include "gravity/ext_bind.wgsl"
// (The expansion drag of comoving coordinates, gravity/frame_cosmo.wgsl, asks the equation of state.)
#include <eos>
#include <limiter>
#include "amr/grid.wgsl"
#include "amr/gr.wgsl"
#include "amr/list.wgsl"
#include <bins>
#include "amr/blk_dt.wgsl"

@group(0) @binding(1) var<storage, read> clock: Clock;
@group(0) @binding(2) var W1: texture_3d<f32>;
@group(0) @binding(3) var W2: texture_3d<f32>;
@group(0) @binding(4) var G: texture_3d<f32>;
@group(0) @binding(5) var PA: texture_storage_3d<rgba32float, write>;
@group(0) @binding(6) var PB: texture_storage_3d<rgba32float, write>;

#include "hydro/q.wgsl"

fn load_q(c: vec3<i32>) -> Q {
  let w1 = textureLoad(W1, c, 0);
  let w2 = textureLoad(W2, c, 0);
  // A negative density marks a solid cell (amr/assemble.wgsl).
  return Q(vec4<f32>(abs(w1.x), w1.yzw), vec4<f32>(w2.x, w2.z, w2.y, select(0.0, 1.0, w1.x < 0.0)));
}

#include "hydro/predictor.wgsl"
#include <ap_lag>

// Composition moments of a cell, ghosts included (amr/assemble.wgsl stores them).
fn load_comp(c: vec3<i32>) -> vec4<f32> {
  if (!COMP) { return vec4<f32>(0.0); }
  return comp_tex(c);
}

// Acceleration at an interior cell: the uniform field plus self-gravity from the field atlas.
fn grav_at(c: vec3<i32>) -> vec3<f32> {
  var g = P.gext.xyz;
  if (P.grav_on != 0u) { g += textureLoad(G, c, 0).xyz; }
  return g;
}


// For the well-balanced pressure reconstruction (hydro/q.wgsl): the potential difference
// between the adjacent cells l + k e and l + (k + 1) e of block `slot` along an axis, as
// (seen, face), from the field atlas (which holds the potential on two ghost layers) plus the
// uniform field, which is exact. `seen` is what the deviations from balance are measured
// against: beyond a face of the domain the potential is that of the cell the state there is
// taken from, like the state itself. `face` is what takes the pressure from a cell's center
// to its face: the same, except across a reflecting face of the domain, where it is the true
// difference (the atlas's ghost cells there continue the potential in a straight line).
fn dphi_blk(slot: i32, l: vec3<i32>, axis: i32, k: i32) -> vec2<f32> {
  let ra = l[axis] + k;
  let ia = row_src(slot, axis, ra);
  let ib = row_src(slot, axis, ra + 1);
  let o = blk_origin(slot);
  var a = l;
  var b = l;
  a[axis] = ia;
  b[axis] = ib;
  var seen = -P.gext[axis] * f32(ib - ia) * g_dx;
  if (P.grav_on != 0u) { seen += textureLoad(G, atl(o, b), 0).w - textureLoad(G, atl(o, a), 0).w; }
  var e = vec3<f32>(0.0);
  e[axis] = g_dx;
  seen += ext_dphi(blk_pos(slot, a), e * f32(ib - ia), 0.0);
  var face = seen;
  // (A plane of mirror symmetry is no wall: the cell beyond it is the image, as for the state.)
  let wall = (ra == -1 && bt(slot, 6u + u32(2 * axis)) == -3 && !sym_lo(axis)) || (ra == BS - 1 && bt(slot, 7u + u32(2 * axis)) == -3);
  if (wall) {
    a[axis] = ra;
    b[axis] = ra + 1;
    face = -P.gext[axis] * g_dx;
    if (P.grav_on != 0u) { face += textureLoad(G, atl(o, b), 0).w - textureLoad(G, atl(o, a), 0).w; }
    face += ext_dphi(blk_pos(slot, a), e, 0.0);
  }
  return vec2<f32>(seen, face);
}

// Cell l of block `slot` (a ghost, when predicted in place), half a step on.
fn predict_cell(slot: i32, l: vec3<i32>, mask: vec3<f32>, g: vec3<f32>) -> Q {
  let c = atl(blk_origin(slot), l);
  // An axisymmetric run: the cell's radius for the geometric terms (a ghost across the axis
  // has none: the predictor skips them there).
  if (cylindrical()) { g_cyl_r = f32(blk_coord(slot).x * BS + l.x) + 0.5; }
  // A spherical run: the cell's lengths and geometric terms, at its global indices on its level.
  if (spherical()) {
    let sg = blk_sph(slot, l);
    // (3D: the phi length's ratio too; 1 in 2D.)
    g_hr = vec3<f32>(sg.h, sg.hp);
    g_sph_geo = vec2<f32>(sg.ir, sg.cot);
  }
  let q = load_q(c);
  var zm = q;
  var zp = q;
  if (!is2d()) {
    zm = load_q(c + vec3<i32>(0, 0, -1));
    zp = load_q(c + vec3<i32>(0, 0, 1));
  }
  // (A 1D block is its row: nothing beside it along y, whose slope and flux are none.)
  var ym = q;
  var yp = q;
  if (!is1d()) {
    ym = load_q(c + vec3<i32>(0, -1, 0));
    yp = load_q(c + vec3<i32>(0, 1, 0));
  }
  var lo = PhiSteps(vec3<f32>(0.0), vec3<f32>(0.0));
  var hi = lo;
  if (well_balanced()) {
    let nax = blk_axes();
    for (var axis = 0; axis < nax; axis++) {
      // Not along an axis whose slope is dropped: its neighbors would be edge ghosts.
      if (mask[axis] == 0.0) { continue; }
      let below = dphi_blk(slot, l, axis, -1);
      let above = dphi_blk(slot, l, axis, 0);
      lo.seen[axis] = below.x;
      lo.face[axis] = below.y;
      hi.seen[axis] = above.x;
      hi.face[axis] = above.y;
    }
  }
  if (PSPLIT && PSPLIT_LAG) {
    // Implicit pressure: the pressure force of the last solve's pressure, which a liquid's
    // state carries in its internal-energy slot (amr/pressure/correct.wgsl; the assembly fills
    // its ghosts like any other primitive's). Not the pressure of the state's density: at Mach
    // 0.001 that is single-precision noise as large as the flow's own pressure. In the face
    // form of pressure/predict_on.wgsl: rho times the mean of the two faces'
    // (p_far - p) / rho_f, a wall's face being in balance with the uniform field.
    // (A gas with an energy has no spare slot: its solved pressure is carried beside the state,
    // amr/pressure/lag_fill.wgsl. <ap_lag> reads whichever it is.)
    let p0 = ap_lagp(c);
    g_pgrad = vec3<f32>(0.0);
    let nax = blk_axes();
    for (var axis = 0; axis < nax; axis++) {
      var e = vec3<i32>(0);
      e[axis] = 1;
      var f = vec2<f32>(0.0);
      for (var u = 0; u < 2; u++) {
        let sg = select(-1.0, 1.0, u == 1);
        let nb = bt(slot, 6u + u32(2 * axis + u));
        if (l[axis] == select(0, BS - 1, u == 1) && nb <= -2 && bc_wall(u32(-1 - nb))) {
          f[u] = sg * g_dx * P.gext[axis];
        } else {
          let cq = c + select(-e, e, u == 1);
          f[u] = (ap_lagp(cq) - p0) / (0.5 * (q.a.x + abs(textureLoad(W1, cq, 0).x)));
        }
      }
      g_pgrad[axis] = 0.5 * mask[axis] * q.a.x * (f.y - f.x);
    }
  }
  let pr = predictor(
    q,
    load_q(c + vec3<i32>(-1, 0, 0)), load_q(c + vec3<i32>(1, 0, 0)),
    ym, yp,
    zm, zp,
    g, mask, lo, hi,
  );
  if (COMP) {
    // Toward first order where two gases with different gammas meet (comp_jump), looking only
    // along the axes whose neighbors exist.
    let k = load_comp(c);
    var w = 0.0;
    let nax = blk_axes();
    for (var axis = 0; axis < nax; axis++) {
      if (mask[axis] == 0.0) { continue; }
      var e = vec3<i32>(0);
      e[axis] = 1;
      w = max(w, max(comp_jump(k, load_comp(c - e)), comp_jump(k, load_comp(c + e))));
    }
    if (w > 0.0) { return toward_first_order(q, pr, w); }
  }
  return pr;
}

@compute @workgroup_size(FLAT_WG)
fn main(@builtin(workgroup_id) wid: vec3<u32>, @builtin(local_invocation_index) lix: u32) {
  let inv = inv_flat(wid, lix, 1);
  if (!inv.ok) { return; }
  set_proper_dx(blk_dx(inv.slot), clock.ah);
  if (cosmo_on()) { g_a3 = clock.a * clock.a * clock.a; }
  g_dt = blk_dt(inv.slot);
  let s = ghost_src(inv.slot, inv.l);
  if (s.kind == 2) { return; }

  // A neighbor part way through a longer step holds primitives of an earlier time. Its ghost
  // here was filled from its half-step prediction, and is predicted in place, like one next
  // to a coarser block.
  let stale = BINS_ON && s.slot != inv.slot && blk_leaf(s.slot) && !blk_active(s.slot);
  let at_source = s.kind == 0 && !stale;
  // The cell to predict, which axes it may use, and where its acceleration is read. One call
  // of predict_cell for both kinds: compilers inline every call, and two copies of the
  // predictor were over a third of the pass's compile time.
  var slot = s.slot;
  var l = s.l;
  var mask = vec3<f32>(1.0);
  var gpos = atl(blk_origin(s.slot), s.l);
  if (!at_source) {
    slot = inv.slot;
    l = inv.l;
    // Transverse neighbors of a ghost at the rim of the face would be edge ghosts.
    let rim = (inv.l == vec3<i32>(0)) | (inv.l == vec3<i32>(BS - 1));
    mask = select(vec3<f32>(1.0), vec3<f32>(0.0), rim);
    // The field atlas holds no acceleration for ghosts; use the adjacent interior cell's.
    gpos = atl(blk_origin(inv.slot), clamp(inv.l, vec3<i32>(0), vec3<i32>(BS - 1)));
  }
  // The point masses' pull at the cell predicted (gravity/ext.wgsl), which the field atlas leaves out.
  if (is1d()) { mask.y = 0.0; }
  // (On a metric: the place of the cell predicted, for the predictor's own metric and source.)
  if (GR) { g_gr_x = gr_blk_x(slot, l); }
  var pr = predict_cell(slot, l, mask, grav_at(gpos) + ext_accel_wb(blk_pos(slot, l), blk_dx(slot)));
  if (at_source) { pr.a = vec4<f32>(pr.a.x, src_velocity(pr.a.yzw, s)); }
  let c = atl(blk_origin(inv.slot), inv.l);
  textureStore(PA, c, pr.a);
  textureStore(PB, c, pr.b);
}
