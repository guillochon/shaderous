// MHD on the block grid: assembly of one stage's state (docs/numerics.md section 21, Block grid). For
// every leaf, its cells, face ghosts and edge ghosts get their primitives (W1, W2), cell-centered
// field (W3) and faces (FA), from wherever they live: the block itself, a neighbor at the same
// level, the restriction of a finer one, or the prolongation of a coarser one, all found
// through the leaf index (mhd/amr_common.wgsl). The passes that follow read only the block's
// own padded storage.
//
// The region: two layers of ghosts beyond each face, and the edge ghosts where one coordinate
// is up to two cells out and a second one cell out, which the edge fields at the block's edges
// and the fluxes of the ghost rows beside them need. Corner ghosts are never needed.
//
// ASM_STAGE says which (mhd/amr_common.wgsl): the start of each block's step (1) or its
// midpoint (2), with every neighbor read at that time (blended between its stores with time bins).
// With RATES the pass also does the first stage of the timestep reduction, as amr/assemble.wgsl
// does: the signal rate per cell size over each workgroup's leaf cells, with the fastest
// magnetosonic speed, and with radiation its push and its sweeps' limit as there
// (mhd/amr_rad_rate_on.wgsl).
#include "hydro/common.wgsl"
#include <eos>
#include <limiter>
#include "hydro/pfloor.wgsl"
#include "hydro/prim.wgsl"
#include "hydro/diff_rate.wgsl"
#include "amr/grid.wgsl"
#include "amr/gr.wgsl"
#include "amr/list.wgsl"
#include "gravity/ext_bind.wgsl"

@group(0) @binding(1) var U1: texture_3d<f32>;
@group(0) @binding(2) var U2: texture_3d<f32>;
@group(0) @binding(3) var W1: texture_storage_3d<rgba32float, write>;
@group(0) @binding(4) var W2: texture_storage_3d<rgba32float, write>;
@group(0) @binding(5) var W3: texture_storage_3d<rgba32float, write>;
@group(0) @binding(6) var FA: texture_storage_3d<rgba32float, write>;
@group(0) @binding(9) var BF: texture_3d<f32>;
@group(0) @binding(16) var HF: texture_3d<f32>;   // the half-step stores (mhd/amr_common.wgsl's blend)
@group(0) @binding(17) var H1: texture_3d<f32>;
@group(0) @binding(18) var H2: texture_3d<f32>;
@group(0) @binding(28) var IDX: texture_3d<u32>;
@group(0) @binding(19) var G: texture_3d<f32>;   // the gravity field atlas (the timestep's acceleration)
@group(0) @binding(12) var<storage, read_write> RATES: array<f32>;

override RATES_ON: bool = true;

var<workgroup> wg_max: array<atomic<u32>, 2>;

#include "amr/cons.wgsl"
#include <bins>
#include "mhd/amr_common.wgsl"
#include <comp_src>
#include <mhd_rad_rate>

// The composition moments of a texel, where the composition varies (species/mixture.ts), from
// rho X where its state comes from, as cons_at finds it: a leaf's own cell, the sum over the
// child cells of a parent's, or the coarser cell that covers it (taken as it is: piecewise
// constant, as amr/assemble.wgsl's comp_assembled). The flux, update and diagnostics passes read
// them back (binding 27): without them every pressure came from zero moments, NaN from the first
// step (random test seed 10113).
fn comp_held(level: u32, g0: vec3<i32>) -> vec4<f32> {
  let m = map_cell(level, g0);
  let h = holder(level, m.g);
  if (h.rel >= 0) { return comp_moments(comp_rhox(h.slot, local_of(h.slot, m.g))); }
  let nc = i32(P.amr.y) * BS * (1 << u32(bt(h.slot, 0u)));
  var gc = m.g >> vec3<u32>(1u);
  gc = ((gc % nc) + nc) % nc;
  return comp_moments(comp_rhox(h.slot, local_of(h.slot, gc)));
}

@compute @workgroup_size(FLAT_WG)
fn main(
  @builtin(local_invocation_index) lix: u32,
  @builtin(workgroup_id) wid: vec3<u32>,
  @builtin(num_workgroups) num_wg: vec3<u32>,
) {
  if (lix == 0u) {
    atomicStore(&wg_max[0], 0u);
    atomicStore(&wg_max[1], 0u);
  }
  workgroupBarrier();
  let inv = inv_flat(wid, lix, NGH);
  if (inv.ok) {
    let slot = inv.slot;
    let l = inv.l;
    let depth = select(BS, 1, is2d());
    let top = vec3<i32>(BS, BS, depth);
    let below = l < vec3<i32>(0);
    let above = l >= top;
    let out = vec3<i32>(below) + vec3<i32>(above);
    // How far out each coordinate lies.
    let far = max(-l, l - top + 1) * out;
    let count = out.x + out.y + out.z;
    let deep = i32(far.x > 1) + i32(far.y > 1) + i32(far.z > 1);
    if (count <= 1 || (count == 2 && deep <= 1)) {
      g_dx = blk_dx(slot);
      g_recv_bin = blk_bin(slot);
      let level = u32(bt(slot, 0u));
      let g = blk_coord(slot) * BS + l;
      var u: Cons;
      if (count == 0) { u = u_leaf_m(slot, l); } else { u = cons_at(level, g); }
      let c = atl(blk_origin(slot), l);
      if (COMP) {
        var k: vec4<f32>;
        if (count == 0) { k = comp_moments(comp_rhox(slot, l)); } else { k = comp_held(level, g); }
        comp_use(k);
        comp_store(c, k);
      }
      let cf = faces_at(level, g);
      let B = cf.B;
      let f = cf.lo;
      var w: Prims;
      if (SR) {
        // Relativity (mhd/rel.wgsl): the primitives (rho, u = W v, p) of the state with its
        // cell's field. On a metric: that of the cell the state is of (the cell a ghost beyond
        // the domain maps to), a cell the metric holds has the state of its gas without a field
        // (mhd/common.wgsl mhd_prim_field), and a ghost beyond an outflow face lets no gas in by
        // its coordinate velocity (mhd_bc_u there).
        let m = map_cell(level, g);
        var Bp = B * m.bflip;
        if (GR) {
          var xh = (vec3<f32>(m.g) + 0.5) * g_dx - GR_X0;
          if (is2d()) { xh.z = 0.0; }
          gr_at(xh);
          if (gr_held(xh)) { Bp = vec3<f32>(0.0); }
        }
        let r = rel_prim(u.a, u.b, Bp);
        var uu = r.u;
        if (count != 0) {
          uu = bc_velocity(uu, Mapped(vec3<i32>(0), m.flip, m.side, m.bflip, m.vadd));
          if (GR) {
            for (var it = 0; it < 2; it++) {
              let k = gr_kin(uu);
              for (var a = 0; a < 3; a++) {
                if (m.side[a] != 0.0 && k.ui[a] * m.side[a] < 0.0) { uu[a] -= k.ui[a]; }
              }
            }
          }
        }
        w = Prims(vec4<f32>(r.rho, uu), vec4<f32>(r.p, r.cs, u.b.z / max(u.a.x, P.rho_floor), r.e));
      } else {
        w = prim_from_cons(u.a, u.b);
      }
      textureStore(W1, c, w.w1);
      textureStore(W2, c, w.w2);
      // The fourth channel carries the shock flag the half-step state holds in U2.w (stage 2).
      textureStore(W3, c, vec4<f32>(B, u.b.w));
      textureStore(FA, c, vec4<f32>(f, 0.0));
      if (RATES_ON && count == 0) {
        var cs2 = w.w2.y * w.w2.y;
        if (RAD_RATE) { cs2 += rad_cs2(c, w.w1.x, u.b.y); }
        let cf = sqrt(cs2 + dot(B, B) / w.w1.x);
        var rate = abs(w.w1.y) + abs(w.w1.z) + abs(w.w1.w) + P.geom.y * cf + diff_speed(w.w1.x, w.w2.w) / select(1.0, P.cosmo.w, cosmo_on());
        // (Relativity: each axis's fastest wave, summed; the cells a metric holds set no step: mhd/rates.wgsl.)
        if (SR) { rate = rel_rate(w.w1.x, w.w1.yzw, w.w2.x, B); }
        var gr_acc = 0.0;
        if (GR) {
          let xh = gr_blk_x(slot, l);
          if (gr_held(xh)) { rate = 0.0; } else { gr_acc = gr_accel(xh); }
          gr_at(xh);
        }
        // An axisymmetric run: the radial faces' weights, the centrifugal acceleration and
        // diffusion near the axis (amr/assemble.wgsl), with the fast speed for the sound speed.
        // (Not with relativity, whose rate is already the fastest wave's: W1 holds u = W v there
        // and cf is the Newtonian speed, either of which may pass light's; as mhd/rates.wgsl.)
        var geo = 0.0;
        if (cylindrical() && !SR) {
          let rc = blk_pos(slot, l).x / g_dx;
          let ct = cyl_dt_terms(w.w1.yzw, cf, rc, g_dx);
          rate += ct.x + diff_speed(w.w1.x, w.w2.w) / select(1.0, P.cosmo.w, cosmo_on()) * 0.5 / rc;
          geo = ct.y;
        }
        // Radiation: at most P.rad2.x sweeps of P.rad2.y dx / (d chat) a step (amr/assemble.wgsl).
        if (RAD_RATE) { rate = max(rate, P.cfl * P.geom.y * P.rad.y / (P.rad2.x * P.rad2.y)); }
        atomicMax(&wg_max[0], bitcast<u32>(rate / g_dx));
        // The acceleration limits the step too (hydro/clock.wgsl), per cell size.
        var g = P.gext.xyz + ext_accel_wb(blk_pos(slot, l), blk_dx(slot));
        if (P.grav_on != 0u) { g += textureLoad(G, c, 0).xyz; }
        atomicMax(&wg_max[1], bitcast<u32>((length(g) + geo + gr_acc) / g_dx));
      }
    }
  }
  workgroupBarrier();
  if (RATES_ON && lix == 0u) {
    let base = (flat_row(wid) * num_wg.x + wid.x) * 2u;
    RATES[base] = bitcast<f32>(atomicLoad(&wg_max[0]));
    RATES[base + 1u] = bitcast<f32>(atomicLoad(&wg_max[1]));
  }
}
