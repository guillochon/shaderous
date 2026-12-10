// Magnetic diagnostics reduction source (mhd/mhd.ts, MAG_OPS): magnetic energy, the largest
// |div B| dx of any cell (from its six faces), the largest |B| at a cell center, which
// normalizes the divergence, and the largest 1 / beta = B^2 / 2p (the least plasma beta); then,
// with a point mass, a disk's stresses and MRI quality factors about it (mhd/mri.wgsl).
#include "hydro/common.wgsl"
#include <eos>
#include "hydro/pfloor.wgsl"
#include "hydro/prim.wgsl"

@group(0) @binding(1) var U1: texture_3d<f32>;
@group(0) @binding(2) var U2: texture_3d<f32>;
@group(0) @binding(4) var BF: texture_3d<f32>;
@group(0) @binding(5) var<storage, read> BH: Masses;   // (20 is the reduction's output)

#include "mhd/common.wgsl"
#include "gravity/bh.wgsl"
#include "mhd/mri.wgsl"

fn red_cell(c: vec3<i32>) -> Red {
  let B = bcell(c);
  var div = 0.0;
  // (An axisymmetric run: its radial faces weighed by their areas, and its ring cells' volumes.)
  let w = select(vec2<f32>(1.0), cyl_weights(c.x), cylindrical());
  for (var a = 0; a < 3; a++) {
    var e = vec3<i32>(0);
    e[a] = 1;
    if (a == 0) { div += w.y * bface(a, c + e) - w.x * bface(a, c); }
    else { div += bface(a, c + e) - bface(a, c); }
  }
  let dv = select(P.geom.x, 6.2831853 * (f32(c.x) + 0.5) * P.dx * P.dx * P.dx, cylindrical());
  var r: Red;
  r[0] = 0.5 * dot(B, B) * dv;
  r[1] = abs(div);
  r[2] = length(B);
  let u1 = textureLoad(U1, c, 0);
  // (The cell's own composition, where it varies: species/mixture.ts.)
  comp_use(comp_tex(c));
  let p = eos_pressure(max(u1.x, P.rho_floor), textureLoad(U2, c, 0).y);
  r[3] = 0.5 * dot(B, B) / max(p, 1.0e-30);
  let dk = disk_channels(B, u1.x, u1.yzw, p, cell_pos(c), P.dx, P.geom.x);
  for (var i = 0; i < DISK_CHANNELS; i++) { r[4 + i] = dk[i]; }
  // Around a black hole (gr/metric.wgsl): what crosses the horizon, summed over the shell of
  // cells within GR_HOLE_SHELL cells outside it and divided by its thickness: the rest mass,
  // -rho u^r, and half the absolute magnetic flux, |B^r| / 2 (the flux through one hemisphere of
  // a field that threads the hole).
  // Relativity: the largest Lorentz factor (the normal observer's on a metric) and the cells on
  // a floor or limit of the recovery, of the gas recovered with its field (the gas diagnostics
  // recover it without: hydro/diagnostics.wgsl).
  if (SR) {
    // (With the cell's metric: without it the recovery here was flat space's.)
    if (GR) { gr_at(gr_cell_x(c)); }
    let u2 = textureLoad(U2, c, 0);
    let Bc = mhd_prim_field(c, B);
    let w = rel_prim(u1, u2, Bc);
    let W = gr_kin(w.u).W;
    let b2 = rel_kin(w.u, Bc).b2;
    r[6 + DISK_CHANNELS] = W;
    r[7 + DISK_CHANNELS] = select(0.0, 1.0, w.rho <= max(gr_rho_floor(), b2 / REL_SIGMA_MAX) * 1.0001 || w.p <= max(gr_p_floor(), (sr_gamma() - 1.0) * b2 / REL_BSQ_E_MAX) * 1.0001 || W >= SR_W_MAX * 0.999);
  }
  if (GR) {
    let x = gr_cell_x(c);
    let rr = gr_radius(x);
    let hw = gr_hole_w(rr) * dv;
    if (hw > 0.0) {
      gr_at(x);
      let w = rel_prim(u1, textureLoad(U2, c, 0), B);
      let dr = gr_dr(x);
      r[4 + DISK_CHANNELS] = -w.rho * dot(gr_kin(w.u).ui, dr) * hw;
      r[5 + DISK_CHANNELS] = 0.5 * abs(dot(B, dr)) * hw;
      // The energy and the angular momentum about the spin axis going in: T^r_t and -T^r_phi,
      // T^r_mu = (rho h + b^2) u^r u_mu - b^r b_mu (the pressure's part has no r component).
      let q = rel_kin(w.u, B);
      let wt = w.rho + sr_gamma() / (sr_gamma() - 1.0) * w.p + q.b2;
      let ur = dot(q.k.ui, dr);
      let br = dot(q.bi, dr);
      r[8 + DISK_CHANNELS] = (wt * ur * (-q.k.en) - br * q.blt) * hw;
      // (The momentum about the axis: x S_y - y S_x, or in (R, z) R S_phi.)
      var lu = x.x * q.k.ul.y - x.y * q.k.ul.x;
      var lb = x.x * q.bl.y - x.y * q.bl.x;
      if (cylindrical()) {
        lu = x.x * q.k.ul.z;
        lb = x.x * q.bl.z;
      }
      r[9 + DISK_CHANNELS] = -(wt * ur * lu - br * lb) * hw;
    }
  }
  return r;
}
