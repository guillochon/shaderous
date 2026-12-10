// Magnetic diagnostics on the block grid (mhd/diagnostics.wgsl on the uniform grid), over leaf
// cells: magnetic energy, the largest |div B| dx of a cell from its six faces, the largest |B|
// at a cell center, and the largest 1 / beta = B^2 / 2p (the least plasma beta). Every face a
// leaf cell needs is the block's own (texel BS holds its upper faces). Then, with a point mass,
// a disk's stresses and MRI quality factors about it (mhd/mri.wgsl).
#include "hydro/common.wgsl"
#include <eos>
#include "amr/grid.wgsl"
#include "amr/gr.wgsl"

@group(0) @binding(1) var U1: texture_3d<f32>;
@group(0) @binding(2) var U2: texture_3d<f32>;
@group(0) @binding(4) var BF: texture_3d<f32>;
@group(0) @binding(5) var<storage, read> BH: Masses;   // (20 is the reduction's output)

#include "gravity/bh.wgsl"
#include "mhd/mri.wgsl"

fn red_cell(c: vec3<i32>) -> Red {
  var r: Red;
  r[0] = 0.0;
  r[1] = 0.0;
  r[2] = 0.0;
  r[3] = 0.0;
  for (var i = 4; i < 10 + DISK_CHANNELS; i++) { r[i] = 0.0; }
  let slot = c.x / BS;
  if (!blk_leaf(slot)) { return r; }
  let l = vec3<i32>(c.x % BS, c.y, c.z);
  let o = blk_origin(slot);
  let lo = textureLoad(BF, atl(o, l), 0).xyz;
  var hi = lo;
  var div = 0.0;
  // An axisymmetric run (mhd/diagnostics.wgsl): the radial faces weighed by their areas over the
  // cell's, B_R likewise, and the cells rings of volume 2 pi R dx^2 (per unit length: dx^2 in 2D
  // Cartesian).
  let cyl = cylindrical();
  let gr = blk_coord(slot).x * BS + l.x;
  let w = select(vec2<f32>(1.0), cyl_weights(gr), cyl);
  for (var a = 0; a < 3; a++) {
    if (a == 2 && is2d()) { break; }
    var e = vec3<i32>(0);
    e[a] = 1;
    hi[a] = textureLoad(BF, atl(o, l + e), 0)[a];
    if (a == 0) { div += w.y * hi[a] - w.x * lo[a]; } else { div += hi[a] - lo[a]; }
  }
  var B = 0.5 * (lo + hi);
  if (cyl) { B.x = cyl_bcell_r(gr, lo.x, hi.x); }
  let dx = blk_dx(slot);
  var dv = select(dx * dx * dx, dx * dx, is2d());
  if (cyl) { dv = 6.2831853 * (f32(gr) + 0.5) * dx * dx * dx; }
  r[0] = 0.5 * dot(B, B) * dv;
  r[1] = abs(div);
  r[2] = length(B);
  let c0 = atl(o, l);
  let u1 = textureLoad(U1, c0, 0);
  // (The cell's own composition, where it varies: species/mixture.ts.)
  comp_use(comp_tex(c0));
  let p = eos_pressure(max(u1.x, P.rho_floor), textureLoad(U2, c0, 0).y);
  r[3] = 0.5 * dot(B, B) / max(p, 1.0e-30);
  let dk = disk_channels(B, u1.x, u1.yzw, p, blk_pos(slot, l), dx, dv);
  for (var i = 0; i < DISK_CHANNELS; i++) { r[4 + i] = dk[i]; }
  // Relativity and a black hole, as mhd/diagnostics.wgsl has them: the largest Lorentz factor
  // and the floored cells of the gas recovered with its field, and what crosses the horizon,
  // over a shell two of the cells that are there thick.
  if (SR) {
    let u2 = textureLoad(U2, c0, 0);
    let xh = gr_blk_x(slot, l);
    var Bc = B;
    if (GR) {
      gr_at(xh);
      g_gr_blk = true;
      g_gr_h = dx;
      if (gr_held(xh)) { Bc = vec3<f32>(0.0); }
    }
    let w = rel_prim(u1, u2, Bc);
    let W = gr_kin(w.u).W;
    let b2 = rel_kin(w.u, Bc).b2;
    r[6 + DISK_CHANNELS] = W;
    r[7 + DISK_CHANNELS] = select(0.0, 1.0, w.rho <= max(gr_rho_floor(), b2 / REL_SIGMA_MAX) * 1.0001 || w.p <= max(gr_p_floor(), (sr_gamma() - 1.0) * b2 / REL_BSQ_E_MAX) * 1.0001 || W >= SR_W_MAX * 0.999);
    if (GR) {
      let hw = gr_hole_w(gr_radius(xh)) * dv;
      if (hw > 0.0) {
        let wf = rel_prim(u1, u2, B);
        let dr = gr_dr(xh);
        let q = rel_kin(wf.u, B);
        r[4 + DISK_CHANNELS] = -wf.rho * dot(q.k.ui, dr) * hw;
        r[5 + DISK_CHANNELS] = 0.5 * abs(dot(B, dr)) * hw;
        let wt = wf.rho + sr_gamma() / (sr_gamma() - 1.0) * wf.p + q.b2;
        let ur = dot(q.k.ui, dr);
        let br = dot(q.bi, dr);
        r[8 + DISK_CHANNELS] = (wt * ur * (-q.k.en) - br * q.blt) * hw;
        var lu = xh.x * q.k.ul.y - xh.y * q.k.ul.x;
        var lb = xh.x * q.bl.y - xh.y * q.bl.x;
        if (cyl) {
          lu = xh.x * q.k.ul.z;
          lb = xh.x * q.bl.z;
        }
        r[9 + DISK_CHANNELS] = -(wt * ur * lu - br * lb) * hw;
      }
    }
  }
  return r;
}
