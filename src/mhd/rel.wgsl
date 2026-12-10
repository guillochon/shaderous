// Relativistic MHD (plans/general-relativity.md stages 3 and 4; float64 mirror
// src/reference/grmhd.ts): the stored state of gas with a field, its primitives, the recovery,
// and what the HLLE flux needs, c = 1. The stored state is (D, S_i, E) with the proper internal
// energy e beside it, as for relativistic gas without a field (hydro/sr.wgsl), and the field
// B^i on the faces as ever; the velocity of the primitives is u~ = W v. Units: b^2 / 2 is the
// magnetic pressure, as in mhd/common.wgsl.
//
// Everything here is written on the metric of "here" (gr/metric.wgsl: g_gr_h2, g_gr_l), which is
// flat unless a pass of a run with general relativity has set it: with 2H = 0 these are the
// formulas of special relativity.
//
//   b^t = B^i u_i,  b^i = (B^i + b^t u^i) / u^t,  b^2 = (B.B + (b^t)^2) / (u^t)^2
//   D = rho u^t,  S_i = (rho h + b^2) u^t u_i - b^t b_i,
//   E = -T^t_t - D = rho u^t (-u_t - 1) + (e + p + b^2) u^t (-u_t) - (p + b^2 / 2) + b^t b_t
// Included by hydro/common.wgsl after hydro/sr.wgsl and gr/metric.wgsl.

struct RelKin { k: GrKin, bt: f32, bi: vec3<f32>, bl: vec3<f32>, blt: f32, b2: f32 }
fn rel_kin(u: vec3<f32>, B: vec3<f32>) -> RelKin {
  let k = gr_kin(u);
  let h2 = g_gr_h2;
  let l = g_gr_l;
  let bt = dot3(B, k.ul);
  let bi = (B + bt * k.ui) / k.ut;
  // b_i = gamma_ij b^j + beta_i b^t, b_t = g_tt b^t + beta_i b^i (beta_i = 2H l_i, g_tt = -1 + 2H).
  let bl = gr_lower(bi) + (h2 * bt) * l;
  let blt = (h2 * bt - bt) + h2 * dot3(l, bi);
  let b2 = (gr_dot_low(B, B) + bt * bt) / (k.ut * k.ut);
  return RelKin(k, bt, bi, bl, blt, b2);
}

struct RelState { D: f32, S: vec3<f32>, tau: f32 }
fn rel_state_k(rho: f32, p: f32, r: RelKin) -> RelState {
  let g = sr_gamma();
  let k = r.k;
  let hot = p / (g - 1.0) + p + r.b2;
  let D = rho * k.ut;
  return RelState(D, ((rho + hot) * k.ut) * k.ul - r.bt * r.bl, ((D * k.en1 + (hot * k.ut) * k.en) - (p + 0.5 * r.b2)) + r.bt * r.blt);
}
fn rel_state(rho: f32, u: vec3<f32>, p: f32, B: vec3<f32>) -> RelState {
  return rel_state_k(rho, p, rel_kin(u, B));
}

// The flux along the coordinate axis x of the frame the vectors are in: rho u^x, T^x_i,
// -T^x_t - rho u^x, and for the field b^i u^x - b^x u^i (its x component is zero).
struct RelFlux { D: f32, S: vec3<f32>, tau: f32, B: vec3<f32> }
fn rel_flux_k(rho: f32, p: f32, r: RelKin) -> RelFlux {
  let g = sr_gamma();
  let k = r.k;
  let hot = p / (g - 1.0) + p + r.b2;
  let ux = k.ui.x;
  let bx = r.bi.x;
  var S = ((rho + hot) * ux) * k.ul - bx * r.bl;
  S.x += p + 0.5 * r.b2;
  let E = (rho * ux * k.en1 + (hot * ux) * k.en) + bx * r.blt;
  return RelFlux(rho * ux, S, E, r.bi * ux - bx * k.ui);
}

// The fastest speeds along x: sr_speeds' with Gammie et al. (2003)'s bound on the fast speed,
// c^2 = c_s^2 + v_A^2 - c_s^2 v_A^2, v_A^2 = b^2 / (rho h + b^2).
fn rel_speeds_k(rho: f32, u: vec3<f32>, p: f32, r: RelKin) -> vec2<f32> {
  let g = sr_gamma();
  let h2 = g_gr_h2;
  let rhoh = rho + g / (g - 1.0) * p;
  let cs2 = g * p / rhoh;
  let va2 = r.b2 / (rhoh + r.b2);
  let c2 = min(cs2 + va2 - cs2 * va2, 0.999999);
  let W2 = r.k.W * r.k.W;
  let a = c2 / (W2 * (1.0 - c2));
  let vx = u.x / r.k.W;
  let lx = g_gr_l.x;
  let gxx = 1.0 - h2 * lx * lx / (1.0 + h2);
  let root = sqrt(max(a * (gxx * (1.0 + a) - vx * vx), 0.0));
  let kk = 1.0 / ((1.0 + a) * sqrt(1.0 + h2));
  let beta = h2 * lx / (1.0 + h2);
  return vec2<f32>((vx - root) * kk - beta, (vx + root) * kk - beta);
}

// The sum over the run's axes of each axis's fastest wave, for the timestep (as sr_rate).
fn rel_rate(rho: f32, u: vec3<f32>, p: f32, B: vec3<f32>) -> f32 {
  let nd = u32(P.geom.y + 0.5);
  var sum = 0.0;
  for (var a = 0u; a < nd; a++) {
    var uu = u;
    var bb = B;
    let l0 = g_gr_l;
    if (a == 1u) { uu = u.yzx; bb = B.yzx; g_gr_l = l0.yzx; }
    if (a == 2u) { uu = u.zxy; bb = B.zxy; g_gr_l = l0.zxy; }
    let w = rel_speeds_k(rho, uu, p, rel_kin(uu, bb));
    g_gr_l = l0;
    sum += max(abs(w.x), abs(w.y));
  }
  return sum;
}

// The momentum source of the metric for gas with a field in the cell at x (gr/metric.wgsl
// gr_source_of; reference/grmhd.ts source):
//   s_i = d_i H [w (u.l)^2 - (b.l)^2] + 2H [w (u.l) u^j - (b.l) b^j] d_i l_j,  w = rho h + b^2.
// Leaves the metric of x as that of here.
fn rel_source(x: vec3<f32>, rho: f32, u: vec3<f32>, p: f32, B: vec3<f32>) -> vec3<f32> {
  gr_at(x);
  let g = sr_gamma();
  let r = rel_kin(u, B);
  let w = rho + g / (g - 1.0) * p + r.b2;
  let ul = r.k.ut + dot3(r.k.ui, g_gr_l);
  let bl = r.bt + dot3(r.bi, g_gr_l);
  return gr_source_of(x, w * ul * ul - bl * bl, (w * ul) * r.k.ui - bl * r.bi);
}

// What the recoveries start from: the normal observer's state (hydro/sr.wgsl gr_normal) and the
// field B / s, with S.B and B.B.
struct RelNormal { n: GrNormal, B: vec3<f32>, B2: f32, SB: f32 }
fn rel_normal(D: f32, S: vec3<f32>, E: f32, B: vec3<f32>) -> RelNormal {
  let n = gr_normal(D, S, E);
  let s = sqrt(1.0 + g_gr_h2);
  let Bn = B / s;
  return RelNormal(n, Bn, gr_dot_low(Bn, Bn), dot3(S / s, Bn));
}

// Primitives from the stored state, its field and its internal energy: p = (gamma - 1) e, and
// z = rho h W^2 the root of
//   f(z) = z + (B^2 / 2)(1 + v^2) - (S.B)^2 / (2 z^2) - (tau + D + p),
//   v^2 = (S^2 + (2 z + B^2)(S.B)^2 / z^2) / (z + B^2)^2,
// which lies between tau + D + p - B^2 and tau + D + p (f is <= 0 at the first and >= 0 at the
// second) and is the second without a field: hydro/sr.wgsl's closed form. Newton steps kept in
// the bracket. Then v^i = (S^i + (S.B) B^i / z) / (z + B^2).
const REL_PRIM_ITERS = 8;
fn rel_prim(u1: vec4<f32>, u2: vec4<f32>, B: vec3<f32>) -> SrPrim {
  let g = sr_gamma();
  let e = max(u2.y, gr_p_floor() / (g - 1.0));
  let p = (g - 1.0) * e;
  let m = rel_normal(max(u1.x, gr_rho_floor()), u1.yzw, u2.x, B);
  let D = m.n.D;
  let S2 = m.n.sn * m.n.sn;
  let T2 = m.SB * m.SB;
  let Q0 = max(m.n.tau + D + p, D + g * e);
  var hi = Q0;
  var lo = min(max(Q0 - m.B2, D + g * e), hi);
  var z = hi;
  if (m.B2 > 0.0) {
    for (var i = 0; i < REL_PRIM_ITERS; i++) {
      let zb = z + m.B2;
      let v2 = min((S2 + (2.0 * z + m.B2) * T2 / (z * z)) / (zb * zb), 1.0);
      let f = z + 0.5 * m.B2 * (1.0 + v2) - 0.5 * T2 / (z * z) - Q0;
      if (f > 0.0) { hi = z; } else { lo = z; }
      let dv2 = -2.0 * T2 / (z * z * z * zb) - 2.0 * v2 / zb;
      let df = 1.0 + 0.5 * m.B2 * dv2 + T2 / (z * z * z);
      var zn = z - f / df;
      if (!(zn >= lo && zn <= hi)) { zn = 0.5 * (lo + hi); }
      z = zn;
    }
  }
  let zb = z + m.B2;
  let vmax2 = 1.0 - 1.0 / (SR_W_MAX * SR_W_MAX);
  let v = (m.n.up + (m.SB / z) * m.B) / zb;
  let v2 = gr_dot_low(v, v);
  // (A state no gas has, not a number included: gas at rest.)
  if (!(v2 >= 0.0 && v2 < 1.0e30)) { return SrPrim(max(D, gr_rho_floor()), vec3<f32>(0.0), p, sr_cs(max(D, gr_rho_floor()), p), e); }
  let W = 1.0 / sqrt(1.0 - min(v2, vmax2));
  let u = v * (W * select(1.0, sqrt(vmax2 / max(v2, 1.0e-30)), v2 > vmax2));
  let rho = max(D / W, gr_rho_floor());
  return SrPrim(rho, u, p, sr_cs(rho, p), e);
}

// The state of a cell a re-mesh made (mhd/amr_regrid_energy.wgsl): its D and S and its internal
// energy were interpolated or averaged, and its field is new, so its energy is rebuilt from them
// as the Newtonian one is from the kinetic and internal energies and B^2 / 2 (the field's energy
// is not conserved by prolongation, the gas's is). With p = (gamma - 1) e, z = rho h W^2 is
//   z = D W + gamma / (gamma - 1) p W^2,  W from rel_prim's v^2(z),
// by damped fixed-point steps from W = 1; then the state of (D / W, W v, p) with the field.
const REL_MADE_ITERS = 16;
fn rel_made(D0: f32, S: vec3<f32>, e0: f32, B: vec3<f32>) -> RelState {
  let g = sr_gamma();
  let e = max(e0, gr_p_floor() / (g - 1.0));
  let p = (g - 1.0) * e;
  let m = rel_normal(max(D0, gr_rho_floor()), S, 0.0, B);
  let D = m.n.D;
  let S2 = m.n.sn * m.n.sn;
  let T2 = m.SB * m.SB;
  let vmax2 = 1.0 - 1.0 / (SR_W_MAX * SR_W_MAX);
  var W = 1.0;
  var z = D + g / (g - 1.0) * p;
  for (var i = 0; i < REL_MADE_ITERS; i++) {
    z = D * W + g / (g - 1.0) * p * W * W;
    let zb = z + m.B2;
    let v2 = clamp((S2 + (2.0 * z + m.B2) * T2 / (z * z)) / (zb * zb), 0.0, vmax2);
    W = 0.5 * (W + 1.0 / sqrt(1.0 - v2));
  }
  let v = (m.n.up + (m.SB / z) * m.B) / (z + m.B2);
  let v2 = gr_dot_low(v, v);
  var u = vec3<f32>(0.0);
  var Wn = 1.0;
  if (v2 >= 0.0 && v2 < 1.0e30) {
    Wn = 1.0 / sqrt(1.0 - min(v2, vmax2));
    u = v * (Wn * select(1.0, sqrt(vmax2 / max(v2, 1.0e-30)), v2 > vmax2));
  }
  // (rho from the coordinate D, as rel_state's D = rho u^t: u^t = W / sqrt(1 + 2H).)
  let k = rel_kin(u, B);
  return rel_state_k(max(max(D0, gr_rho_floor()) / k.k.ut, gr_rho_floor()), p, k);
}

// The recovery of Kastaun, Kalinani & Ciolfi (2021): mu = 1 / (h W) the root of
//   f(mu) = mu - 1 / (nu + rbar^2 mu)
// in (0, mu_plus], with r = S / D, q = tau / D, b = B / sqrt(D), x = 1 / (1 + mu b^2),
//   rbar^2 = r^2 x^2 + mu x (1 + x)(r.b)^2,  qbar = q - b^2 / 2 - mu^2 x^2 (b^2 r_perp^2) / 2,
// and nu the larger of h / W and (1 + a)(1 + qbar - mu rbar^2) from the state mu gives. Regula
// falsi with the Illinois modification, a fixed number of steps. `floored`: a floor or the
// speed limit was hit, and the caller rebuilds the state from these primitives.
const REL_ITERS = 24;
const REL_SIGMA_MAX = 100.0;
const REL_BSQ_E_MAX = 5000.0;
var<private> k_q: f32;
var<private> k_r2: f32;
var<private> k_b2: f32;
var<private> k_rb2: f32;
var<private> k_perp: f32;
var<private> k_v02: f32;
struct KasState { x: f32, W: f32, eps: f32, f: f32 }
fn kas_rbar2(mu: f32) -> f32 {
  let x = 1.0 / (1.0 + mu * k_b2);
  return k_r2 * x * x + mu * x * (1.0 + x) * k_rb2;
}
fn kas_state(mu: f32) -> KasState {
  let g = sr_gamma();
  let x = 1.0 / (1.0 + mu * k_b2);
  let rbar2 = k_r2 * x * x + mu * x * (1.0 + x) * k_rb2;
  let qbar = k_q - 0.5 * k_b2 - 0.5 * mu * mu * x * x * k_perp;
  let v2 = min(mu * mu * rbar2, k_v02);
  let W = 1.0 / sqrt(1.0 - v2);
  let eps = max(W * (qbar - mu * rbar2) + v2 * W * W / (1.0 + W), 0.0);
  let a = (g - 1.0) * eps / (1.0 + eps);
  let nu = max((1.0 + g * eps) / W, (1.0 + a) * (1.0 + qbar - mu * rbar2));
  return KasState(x, W, eps, mu - 1.0 / (nu + rbar2 * mu));
}
fn rel_recover(D0: f32, S0: vec3<f32>, E0: f32, B0: vec3<f32>) -> SrRecovered {
  let g = sr_gamma();
  let m = rel_normal(D0, S0, E0, B0);
  var floored = false;
  var D = m.n.D;
  if (!(D >= gr_rho_floor())) { D = gr_rho_floor(); floored = true; }
  k_q = m.n.tau / D;
  let r = m.n.sn / D;
  k_r2 = r * r;
  k_b2 = m.B2 / D;
  let rb = m.SB / (D * sqrt(D));
  k_rb2 = rb * rb;
  k_perp = max(k_b2 * k_r2 - k_rb2, 0.0);
  k_v02 = k_r2 / (1.0 + k_r2);
  // mu_plus: where mu sqrt(1 + rbar^2) = 1, the end of the bracket, for fast gas.
  var top = 1.0;
  if (k_r2 >= 1.0) {
    var lo = 0.0;
    var hi = 1.0;
    var fl = -1.0;
    var fh = sqrt(1.0 + kas_rbar2(1.0)) - 1.0;
    var side = 0;
    for (var i = 0; i < REL_ITERS; i++) {
      var mu = (lo * fh - hi * fl) / (fh - fl);
      if (!(mu > lo && mu < hi)) { mu = 0.5 * (lo + hi); }
      let fm = mu * sqrt(1.0 + kas_rbar2(mu)) - 1.0;
      if (fm > 0.0) {
        hi = mu; fh = fm;
        if (side == 1) { fl *= 0.5; }
        side = 1;
      } else {
        lo = mu; fl = fm;
        if (side == -1) { fh *= 0.5; }
        side = -1;
      }
    }
    top = hi;
  }
  var lo = 0.0;
  var hi = min(top * (1.0 + 1.0e-6), 1.0);
  var fl = kas_state(0.0).f;
  var fh = kas_state(hi).f;
  var mu = hi;
  if (fh > 0.0 && fl < 0.0) {
    var side = 0;
    for (var i = 0; i < REL_ITERS; i++) {
      mu = (lo * fh - hi * fl) / (fh - fl);
      if (!(mu > lo && mu < hi)) { mu = 0.5 * (lo + hi); }
      let fm = kas_state(mu).f;
      if (fm > 0.0) {
        hi = mu; fh = fm;
        if (side == 1) { fl *= 0.5; }
        side = 1;
      } else {
        lo = mu; fl = fm;
        if (side == -1) { fh *= 0.5; }
        side = -1;
      }
    }
  } else if (!(fh > 0.0)) {
    mu = hi;
  } else {
    mu = lo;
  }
  let s = kas_state(mu);
  var W = s.W;
  // v^i = mu x (r^i + mu (r.b) b^i), with r^i raised.
  var u = (W * mu * s.x / D) * (m.n.up + (mu * m.SB / D) * m.B);
  let u2 = gr_dot_low(u, u);
  let zmax2 = SR_W_MAX * SR_W_MAX - 1.0;
  if (u2 > zmax2) {
    u = u * sqrt(zmax2 / u2);
    W = SR_W_MAX;
    floored = true;
  }
  // A recovery that found nothing (a state no gas has): gas at rest at the floors.
  if (!(u2 >= 0.0)) {
    u = vec3<f32>(0.0);
    W = 1.0;
    floored = true;
  }
  var rho = max(D / W, gr_rho_floor());
  var p = (g - 1.0) * rho * s.eps;
  // Where the field dominates, the gas is lost to rounding (its energy is the small difference
  // of the total and the field's): the density is kept above b^2 / REL_SIGMA_MAX and the
  // internal energy above b^2 / REL_BSQ_E_MAX, as the codes of this kind do (Gammie et al. 2003;
  // Porth et al. 2019).
  // The gas these limits add comes without momentum: u~ falls by the ratio of the inertia
  // before and after, rho h + b^2 (added moving with the flow, in a fast outflow along the hole's
  // axis it would bring its kinetic energy with it, and the flow runs away).
  let b2 = rel_kin(u, B0).b2;
  let w0 = rho + g / (g - 1.0) * p + b2;
  let rmin = max(gr_rho_floor(), b2 / REL_SIGMA_MAX);
  var raised = false;
  if (!(rho >= rmin)) { rho = rmin; raised = b2 > 0.0; floored = true; }
  let pmin = max(gr_p_floor(), (g - 1.0) * b2 / REL_BSQ_E_MAX);
  if (!(p >= pmin)) { p = pmin; raised = raised || b2 > 0.0; floored = true; }
  if (raised) { u = u * clamp(w0 / (rho + g / (g - 1.0) * p + b2), 0.0, 1.0); }
  return SrRecovered(rho, u, p, p / (g - 1.0), floored);
}

// For the views and the stream, which see a cell's stored state alone: its primitives with the
// field a pass has set for the cell (g_rel_B; zero where there is none, then sr_prim's).
var<private> g_rel_B: vec3<f32>;
fn view_prim(u1: vec4<f32>, u2: vec4<f32>) -> SrPrim {
  if (dot(g_rel_B, g_rel_B) > 0.0) { return rel_prim(u1, u2, g_rel_B); }
  return sr_prim(u1, u2);
}
