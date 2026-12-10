// A fixed Kerr metric in Cartesian Kerr-Schild coordinates, G = c = 1
// (plans/general-relativity.md section 2; its float64 mirror is src/reference/gr_metric.ts):
//   g = eta + 2 H l l,   H = M r^3 / (r^4 + a^2 z^2),   l = (1, (r x + a y) / (r^2 + a^2), (r y - a x) / (r^2 + a^2), z / r),
// the spin along +z. sqrt(-g) = 1, so volumes, areas and the divergence are the grid's own.
// With s = sqrt(1 + 2H): lapse 1 / s, shift 2H l_i / s^2, gamma_ij = delta_ij + 2H l_i l_j,
// gamma^ij = delta_ij - 2H l_i l_j / s^2. Each is flat space plus a term in H formed on its own.
//
// The slot <relativity> (src/sim.ts relativitySlot) sets GR and the hole: GR_M, GR_A, GR_X0 (its
// place, from the grid's lower corner), GR_RX and GR_ROUT (cells inside the first radius or
// beyond the second are held as they are). Without GR every branch on it is compiled out.
//
// The relativistic functions (hydro/sr.wgsl) read the metric of "here" from g_gr_h2 and g_gr_l,
// which a pass sets with gr_at (a cell's center) or gr_face (a face's center, l turned so that
// the face normal is x, as the face's velocities are) before it converts, recovers or forms a
// flux. Requires dot3 (hydro/common.wgsl).

// 2H and the spatial part of l, here.
var<private> g_gr_h2: f32 = 0.0;
var<private> g_gr_l: vec3<f32> = vec3<f32>(1.0, 0.0, 0.0);
// The position (from the hole) of the cell a pass works on, for the predictor (hydro/predictor.wgsl).
var<private> g_gr_x: vec3<f32> = vec3<f32>(0.0);

// The least radius the metric is evaluated at: well inside the held cells, off the ring.
fn gr_rmin() -> f32 { return max(0.25 * GR_RX, 0.05 * GR_M); }

// An axisymmetric (R, z) run (hydro/common.wgsl cylindrical(); plans/general-relativity.md stage
// 5) is the plane y = 0 of these coordinates: there the Cartesian components along (x, y, z) of
// a vector are its components along the unit vectors of (R, phi, z), and a derivative along x or
// z is one along R or z of those components. The run's positions are (R, z, 0) and its vectors
// (R, z, phi): gr_xc takes a position to (x, 0, z), and gr_sw a vector either way. Every
// function below takes and returns the run's own; what axisymmetry adds to the equations (the
// faces' areas, the lever arm of the momentum about the axis, the source T^phi_phi / R of the
// radial one) is the grid's, as in flat space (hydro/update.wgsl, hydro/sr.wgsl sr_cyl_src).
fn gr_xc(x: vec3<f32>) -> vec3<f32> {
  if (cylindrical()) { return vec3<f32>(x.x, 0.0, x.y); }
  return x;
}
fn gr_sw(v: vec3<f32>) -> vec3<f32> {
  if (cylindrical()) { return v.xzy; }
  return v;
}

// The Kerr-Schild radius of x: the positive root of r^4 - (R^2 - a^2) r^2 - a^2 z^2 = 0, in the
// form that does not cancel on either side of R = a.
fn gr_radius(xg: vec3<f32>) -> f32 {
  let x = gr_xc(xg);
  let a2 = GR_A * GR_A;
  let p = dot3(x, x) - a2;
  let q = sqrt(p * p + 4.0 * a2 * x.z * x.z);
  let r2 = select(2.0 * a2 * x.z * x.z / max(q - p, 1.0e-30), 0.5 * (p + q), p >= 0.0);
  return sqrt(max(r2, 0.0));
}

// On refined blocks a pass names the block it works on (amr/gr.wgsl gr_block): the place, from
// the hole, of the lower corner of texel (0, 0, 0) of the lattice its texels lie on, and its
// cells' size. The texels are those the pass addresses its cells by, ghosts included.
var<private> g_gr_blk: bool = false;
var<private> g_gr_o: vec3<f32> = vec3<f32>(0.0);
var<private> g_gr_h: f32 = 1.0;
// (1 along the axes the run has, 0 along the others: it lies in the hole's plane.)
var<private> g_gr_axes: vec3<f32> = vec3<f32>(1.0);
// The size of the cells a pass works on.
fn gr_dx() -> f32 {
  if (g_gr_blk) { return g_gr_h; }
  return P.dx;
}

// The position of the center of cell c of the uniform grid (or of the block's lattice), from
// the hole. (A run in fewer than three dimensions lies in the hole's plane.)
fn gr_cell_x(c: vec3<i32>) -> vec3<f32> {
  if (g_gr_blk) { return ((vec3<f32>(c) + 0.5) * g_gr_h + g_gr_o) * g_gr_axes; }
  var x = (vec3<f32>(c) + 0.5) * P.dx - GR_X0;
  if (P.dims.z == 1u) { x.z = 0.0; }
  if (P.dims.y == 1u) { x.y = 0.0; }
  return x;
}

struct GrHl { h2: f32, l: vec3<f32>, r: f32 }
fn gr_hl(xg: vec3<f32>) -> GrHl {
  let x = gr_xc(xg);
  let a = GR_A;
  let r = max(gr_radius(xg), gr_rmin());
  let ra = r * r + a * a;
  // (r^4 + a^2 z^2 = r^2 (2 r^2 - R^2 + a^2), but the first form is the one that holds where r is held at its least.)
  let h = GR_M * r * r * r / (r * r * r * r + a * a * x.z * x.z);
  var l = vec3<f32>((r * x.x + a * x.y) / ra, (r * x.y - a * x.x) / ra, x.z / r);
  // (A unit vector, exactly where r is the point's own; kept one where r was held.)
  l = l / max(sqrt(dot3(l, l)), 1.0e-30);
  return GrHl(2.0 * h, gr_sw(l), r);
}

// The floors of here (hydro/sr.wgsl, mhd/rel.wgsl). About a hole they fall with radius as the
// thinnest gas of an accretion flow does, the density's as r^-3/2 and the pressure's as r^-5/2
// (Gammie, McKinney & Toth 2003): the run's floors are those at r = M, and one pair of numbers
// then serves the funnel at the horizon and the air at the edge of the box, where a floor
// right for the first would be most of the gas of the second.
var<private> g_gr_fl: f32 = 1.0;
fn gr_rho_floor() -> f32 {
  if (GR) { return P.rho_floor * g_gr_fl; }
  return P.rho_floor;
}
fn gr_p_floor() -> f32 {
  if (GR) { return P.p_floor * pow(g_gr_fl, 5.0 / 3.0); }
  return P.p_floor;
}
fn gr_floor_fall(r: f32) -> f32 { return pow(max(r / GR_M, 1.0), -1.5); }

// The metric of the point x becomes the metric of "here".
fn gr_at(x: vec3<f32>) {
  let m = gr_hl(x);
  g_gr_h2 = m.h2;
  g_gr_l = m.l;
  g_gr_fl = gr_floor_fall(m.r);
}
// And of a face's center, in the frame where the face normal (axis 0, 1, 2) is x.
fn gr_face(x: vec3<f32>, axis: i32) {
  let m = gr_hl(x);
  g_gr_h2 = m.h2;
  g_gr_fl = gr_floor_fall(m.r);
  var l = m.l;
  if (axis == 1) { l = l.yzx; }
  if (axis == 2) { l = l.zxy; }
  g_gr_l = l;
}

// Whether the cell at x is held as it is: inside the excised sphere or beyond the outer one.
fn gr_held(x: vec3<f32>) -> bool {
  let r = gr_radius(x);
  return r < GR_RX || r > GR_ROUT;
}

// Products with the spatial metric of here: gamma_ij a^i b^j, gamma^ij a_i b_j, a_i = gamma_ij a^j, a^i = gamma^ij a_j.
fn gr_dot_low(a: vec3<f32>, b: vec3<f32>) -> f32 { return dot3(a, b) + g_gr_h2 * dot3(g_gr_l, a) * dot3(g_gr_l, b); }
fn gr_dot_up(a: vec3<f32>, b: vec3<f32>) -> f32 { return dot3(a, b) - g_gr_h2 * dot3(g_gr_l, a) * dot3(g_gr_l, b) / (1.0 + g_gr_h2); }
fn gr_lower(a: vec3<f32>) -> vec3<f32> { return a + (g_gr_h2 * dot3(g_gr_l, a)) * g_gr_l; }
fn gr_raise(a: vec3<f32>) -> vec3<f32> { return a - (g_gr_h2 * dot3(g_gr_l, a) / (1.0 + g_gr_h2)) * g_gr_l; }

// What the state, the fluxes and the source need of the velocity u~ here (hydro/sr.wgsl):
// W = sqrt(1 + gamma_ij u~^i u~^j), u^t = W s, u^i = u~^i - 2H W l_i / s, u_i = gamma_ij u~^j,
// -u_t = W / s - 2H (l.u~), and -u_t - 1 without the rest mass cancelling,
// (W - 1) / s - (1 - 1/s) - 2H (l.u~) with W - 1 = u^2 / (W + 1), 1 - 1/s = 2H / (s (s + 1)).
struct GrKin { W: f32, ut: f32, ui: vec3<f32>, ul: vec3<f32>, en: f32, en1: f32 }
fn gr_kin(u: vec3<f32>) -> GrKin {
  let h2 = g_gr_h2;
  let l = g_gr_l;
  let lu = dot3(l, u);
  let u2 = dot3(u, u) + h2 * lu * lu;
  let W = sqrt(1.0 + u2);
  let s = sqrt(1.0 + h2);
  return GrKin(W, W * s, u - (h2 * W / s) * l, u + (h2 * lu) * l, W / s - h2 * lu, u2 / ((W + 1.0) * s) - h2 / (s * (s + 1.0)) - h2 * lu);
}

// The coordinate velocity u^i / u^t of u~, here: what carries a scalar.
fn gr_vcoord(u: vec3<f32>) -> vec3<f32> {
  let k = gr_kin(u);
  return k.ui / k.ut;
}

// The momentum source of the gas (rho, u~, p) in the cell at x, (1/2) T^{mu nu} d_i g_{mu nu}:
//   s_i = d_i H w (u.l)^2 + 2H w (u.l) u^j d_i l_j,   w = rho h,  u.l = u^t + u^j l_j
// (l is null and its spatial part a unit vector, so the pressure's term drops out). Every term
// carries H or its gradient. Leaves the metric of x as that of here.
fn gr_source(x: vec3<f32>, rho: f32, u: vec3<f32>, p: f32, gamma: f32) -> vec3<f32> {
  gr_at(x);
  let k = gr_kin(u);
  let w = rho + gamma / (gamma - 1.0) * p;
  let ul = k.ut + dot3(k.ui, g_gr_l);
  return gr_source_of(x, w * ul * ul, (w * ul) * k.ui);
}
// The same from its two contractions with the stress-energy tensor, for any matter (with a field,
// mhd/rel.wgsl rel_source): s_i = d_i H A + 2H V^j d_i l_j, A = T^{mu nu} l_mu l_nu less the
// pressure's part, which is zero, and V^j = T^{j nu} l_nu likewise. The metric of here is x's.
fn gr_source_of(xg: vec3<f32>, A: f32, Vg: vec3<f32>) -> vec3<f32> {
  let x = gr_xc(xg);
  let V = gr_sw(Vg);
  let a = GR_A;
  let r = max(gr_radius(xg), gr_rmin());
  let l = gr_sw(g_gr_l);
  // Q = 2 r^2 - R^2 + a^2 = sqrt((R^2 - a^2)^2 + 4 a^2 z^2); H = M r / Q; d_i r = (x r, y r, z (r^2 + a^2) / r) / Q.
  let pp = dot3(x, x) - a * a;
  let Q = max(sqrt(pp * pp + 4.0 * a * a * x.z * x.z), 1.0e-30);
  let ra = r * r + a * a;
  let dr = vec3<f32>(x.x * r, x.y * r, x.z * ra / r) / Q;
  let dQ = 4.0 * r * dr - 2.0 * x;
  let dH = GR_M * (dr * Q - r * dQ) / (Q * Q);
  // v^j d_i l_j for v = u^j: d_i l_x = (d_i r x + r e_x + a e_y) / ra - l_x 2 r d_i r / ra, and so on.
  let kk = 2.0 * r * dr / ra;
  let dlx = (dr * x.x + vec3<f32>(r, a, 0.0)) / ra - l.x * kk;
  let dly = (dr * x.y + vec3<f32>(-a, r, 0.0)) / ra - l.y * kk;
  let dlz = vec3<f32>(0.0, 0.0, 1.0 / r) - (x.z / (r * r)) * dr;
  let vdl = V.x * dlx + V.y * dly + V.z * dlz;
  var s = dH * A + g_gr_h2 * vdl;
  // (An (R, z) run: the momentum about the axis has no source, the lever arm carries it.)
  if (cylindrical()) { s.y = 0.0; }
  return gr_sw(s);
}

// The gradient of the Kerr-Schild radius at x, d_i r: a flux through a sphere of constant r is
// the integral of its contraction with a vector over a thin shell, over the shell's thickness
// (the measure of the shell in these coordinates is the Cartesian volume).
fn gr_dr(xg: vec3<f32>) -> vec3<f32> {
  let x = gr_xc(xg);
  let a = GR_A;
  let r = max(gr_radius(xg), gr_rmin());
  let pp = dot3(x, x) - a * a;
  let Q = max(sqrt(pp * pp + 4.0 * a * a * x.z * x.z), 1.0e-30);
  return gr_sw(vec3<f32>(x.x * r, x.y * r, x.z * (r * r + a * a) / r) / Q);
}
// The thickness in cells of the shell just outside the horizon over which the diagnostics sum
// what crosses it (hydro/diagnostics.wgsl, mhd/diagnostics.wgsl).
const GR_HOLE_SHELL = 2.0;
// The horizon's radius, M + sqrt(M^2 - a^2).
fn gr_horizon() -> f32 { return GR_M + sqrt(max(GR_M * GR_M - GR_A * GR_A, 0.0)); }
// The weight of a cell at radius r in that sum, per unit volume: a Hann window across the shell,
// whose integral over r is 1. (Cells counted whole by their centers, the sum is the lattice's
// count of the shell, which in (R, z) was 3% low at 128 cells and falling only as the cell.)
fn gr_hole_w(r: f32) -> f32 {
  let wsh = GR_HOLE_SHELL * gr_dx();
  let s = (r - gr_horizon()) / wsh;
  if (s <= 0.0 || s >= 1.0) { return 0.0; }
  return (1.0 - cos(6.2831853 * s)) / wsh;
}

// The size of the metric's acceleration at x, M / r^2, for the timestep.
fn gr_accel(x: vec3<f32>) -> f32 {
  let r = max(gr_radius(x), gr_rmin());
  return GR_M / (r * r);
}
