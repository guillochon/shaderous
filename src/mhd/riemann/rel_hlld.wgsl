// HLLD flux for relativistic MHD (Mignone, Ugliano & Bodo 2009, "MUB"), in flat space and, through
// the orthonormal frame of the normal observer at the face, on a metric (docs/numerics.md
// sections 30 and 31). Its float64 mirror, with the equations, is reference/rel_hlld.ts. The face
// normal is x, v holds u = W v (mhd/rel.wgsl) and the metric of here is the face's.
//
// Five waves: the two fast waves (HLLE's speeds), two Alfven waves and the contact. The one
// unknown is the total pressure p between the fast waves, the root of f(p), the difference of
// the normal velocities the two sides give the gas at the contact; it is found by secant steps.
// Where no root with the fan's pattern is found the flux is HLLE's. w_hll in [0, 1] blends
// toward HLLE (next to flagged shocks). Requires mhd/riemann/common.wgsl.
//
// On a metric g = eta + 2H l l the frame is hydro/riemann/gr_hllc.wgsl's: the velocities and
// the field go into it by its covectors (the field also divided by sqrt(gamma) = 1 / alpha), the
// flat problem is solved for F' = F - xi U at the face's speed xi there, and
//   F_D = g F'_D,   F_{S_i} = g e^a_i F'_a,   F_E = g (alpha F'_tau - (1 - alpha) F'_D) - beta^i F_{S_i},
//   F_{B^i} = g (e_a^i F'_{B^a} + beta^i B^x' / alpha).
// In flat space the frame is the grid's and xi = 0.

// Secant steps at most; where they stop (a share of p, and of the Alfven waves' separation for
// f); how well a root must hold (shares of the fast waves' spread); the Alfven waves' separation
// below which they and the contact are one wave.
const HD_ITERS: i32 = 10;
const HD_TOL: f32 = 1.0e-6;
const HD_EPS: f32 = 1.0e-4;
const HD_MERGED: f32 = 1.0e-5;

// What a fast wave of speed l carries of the state beside it, R = l U - F and A at no pressure,
// formed from the gas's speed through the wave so that cold, fast gas loses nothing to rounding
// (reference/rel_hlld.ts fastSide).
struct HdSide { l: f32, RD: f32, Rm: vec3<f32>, Rt: f32, RB: vec2<f32>, A0: f32, pt: f32 }
// The state between a fast wave and the Alfven wave behind it.
struct HdA { v: vec3<f32>, B: vec2<f32>, w: f32, D: f32, tau: f32, m: vec3<f32>, vB: f32, K: vec3<f32>, eta: f32, ok: bool }
// The state between the Alfven waves on one side.
struct HdC { v: vec3<f32>, D: f32, tau: f32, m: vec3<f32>, ok: bool }
struct HdRes { f: f32, dK: f32, Bh: vec2<f32>, aL: HdA, aR: HdA }
struct HdSol { p: f32, r: HdRes, ok: bool }

var<private> hd_l: HdSide;
var<private> hd_r: HdSide;
var<private> hd_bx: f32;
var<private> hd_span: f32;

fn hd_side(s: MSide, bx: f32, l: f32) -> HdSide {
  let B = vec3<f32>(bx, s.bt);
  let k = rel_kin(s.v, B);
  let st = rel_state_k(s.rho, s.p, k);
  let W = k.k.W;
  let v = s.v / W;
  let vB = k.bt / W;
  let pt = s.p + 0.5 * k.b2;
  let dl = l - v.x;
  let Rm = dl * st.S + bx * (B / (W * W) + vB * v) - vec3<f32>(pt, 0.0, 0.0);
  let A0 = -dl * dl * (st.tau + st.D + pt) - 2.0 * dl * vB * bx + bx * bx / (W * W) - pt * (1.0 - l * l);
  return HdSide(l, dl * st.D, Rm, dl * st.tau - pt * v.x + vB * bx, dl * B.yz + bx * v.yz, A0, pt);
}

fn hd_a(p: f32, sd: HdSide, sgn: f32) -> HdA {
  let bx = hd_bx;
  let l = sd.l;
  let RE = sd.Rt + sd.RD;
  let A = sd.A0 + p * (1.0 - l * l);
  let G = dot(sd.RB, sd.RB);
  let C = dot(sd.Rm.yz, sd.RB);
  let Q = -A - G + bx * bx * (1.0 - l * l);
  let X = bx * (A * l * bx + C) - (A + G) * (l * p + RE);
  let vx = (bx * (A * bx + l * C) - (A + G) * (p + sd.Rm.x)) / X;
  let vt = (Q * sd.Rm.yz + sd.RB * (C + bx * (l * sd.Rm.x - RE))) / X;
  let dv = l - vx;
  let Bt = (sd.RB - bx * vt) / dv;
  let v = vec3<f32>(vx, vt);
  let w = p + (RE - dot(v, sd.Rm)) / dv;
  let vB = vx * bx + dot(vt, Bt);
  let D = sd.RD / dv;
  let tau = (sd.Rt + p * vx - vB * bx) / dv;
  let m = (tau + D + p) * v - vB * vec3<f32>(bx, Bt);
  let eta = sgn * select(-1.0, 1.0, bx >= 0.0) * sqrt(max(w, 0.0));
  let den = l * p + RE + bx * eta;
  let K = vec3<f32>(sd.Rm.x + p + l * bx * eta, sd.Rm.yz + sd.RB * eta) / den;
  // (Every test fails on a value that is not a number.)
  let ok = w > p && w < 1.0e30 && dot(v, v) < 1.0 && D > 0.0 && D < 1.0e30 && dot(K, K) <= 1.0 && abs(tau) < 1.0e30 && dot(Bt, Bt) < 1.0e30;
  return HdA(v, Bt, w, D, tau, m, vB, K, eta, ok);
}

fn hd_c(p: f32, a: HdA, Bc: vec2<f32>) -> HdC {
  let B = vec3<f32>(hd_bx, Bc);
  let k = (1.0 - dot(a.K, a.K)) / (a.eta - dot(a.K, B));
  let v = a.K - B * k;
  let la = a.K.x;
  let D = a.D * (la - a.v.x) / (la - v.x);
  let vB = dot(v, B);
  let tau = ((la - a.v.x) * a.tau + p * (v.x - a.v.x) - (vB - a.vB) * hd_bx) / (la - v.x);
  let m = (tau + D + p) * v - vB * B;
  return HdC(v, D, tau, m, dot(v, v) < 1.0 && D > 0.0 && D < 1.0e30 && abs(tau) < 1.0e30);
}

fn hd_y(a: HdA, dK: f32, Bh: vec2<f32>) -> f32 {
  return (1.0 - dot(a.K, a.K)) / (a.eta * dK - (a.K.x * dK * hd_bx + dot(a.K.yz, Bh)));
}

// f(p) = dK [1 - Bx (Y_R - Y_L)]: with no normal field, dK.
fn hd_res(p: f32) -> HdRes {
  let bx = hd_bx;
  let aL = hd_a(p, hd_l, -1.0);
  let aR = hd_a(p, hd_r, 1.0);
  let dK = aR.K.x - aL.K.x;
  let Bh = (aR.B * (aR.K.x - aR.v.x) + bx * aR.v.yz) - (aL.B * (aL.K.x - aL.v.x) + bx * aL.v.yz);
  var f = dK;
  if (bx != 0.0) { f = dK * (1.0 - bx * (hd_y(aR, dK, Bh) - hd_y(aL, dK, Bh))); }
  return HdRes(f, dK, Bh, aL, aR);
}

fn hd_merged(r: HdRes) -> bool { return r.dK <= HD_MERGED * hd_span; }

// What a root must have to be the fan's: both outer states physical, the Alfven waves inside the
// fast waves and in order; and not the root where the two Alfven waves coincide, unless the gas
// on the two sides of them moves at one speed (as it does with no normal field).
fn hd_good(r: HdRes) -> bool {
  let eps = HD_EPS * hd_span;
  if (!(r.aL.ok && r.aR.ok && abs(r.f) <= eps)) { return false; }
  if (!(r.aL.K.x >= hd_l.l - eps && r.aR.K.x <= hd_r.l + eps && r.dK >= -eps)) { return false; }
  if (hd_merged(r)) { return abs(r.aR.v.x - r.aL.v.x) <= eps; }
  return abs(r.f) <= HD_EPS * r.dK;
}

// Secant steps on f from two guesses, the better one last.
fn hd_solve(p1: f32, p2: f32) -> HdSol {
  var pa = p1;
  var ra = hd_res(pa);
  var pb = p2;
  var rb = hd_res(pb);
  if (abs(ra.f) < abs(rb.f) || !(abs(rb.f) < 1.0e30)) {
    let tp = pa; pa = pb; pb = tp;
    let tr = ra; ra = rb; rb = tr;
  }
  for (var n = 0; n < HD_ITERS; n++) {
    // (f carries the factor dK: the test is of what multiplies it.)
    if (abs(rb.f) <= HD_TOL * abs(rb.dK)) { break; }
    if (!(abs(rb.f) < 1.0e30)) { return HdSol(pb, rb, false); }
    if (abs(pb - pa) <= HD_TOL * abs(pb)) { break; }
    let dp = -rb.f * (pb - pa) / (rb.f - ra.f);
    if (!(abs(dp) < 1.0e30)) { return HdSol(pb, rb, false); }
    pa = pb;
    ra = rb;
    // (A step past zero pressure goes halfway there instead.)
    pb = max(pb + dp, 0.5 * pb);
    if (!(pb > 0.0)) { return HdSol(pb, rb, false); }
    rb = hd_res(pb);
    // Rounding's floor: a step that no longer brings f down, from a pressure that already
    // holds, is the last, and the pressure before it the answer.
    if (abs(rb.f) >= abs(ra.f) && abs(ra.f) <= HD_EPS * abs(ra.dK)) { pb = pa; rb = ra; break; }
  }
  return HdSol(pb, rb, hd_good(rb));
}

// F' = F - xi U with a state between a fast wave and its Alfven wave at the face:
// (l_K - xi) U_a - R_K, the mass's as D (v^x - xi).
fn hd_fa(sd: HdSide, a: HdA, xi: f32) -> C7 {
  let k = sd.l - xi;
  return C7(vec4<f32>(a.D * (a.v.x - xi), k * a.m - sd.Rm), vec4<f32>(k * a.tau - sd.Rt, k * a.B - sd.RB, 0.0));
}

// The flat problem's F - xi U between two sides whose v and field are the frame's; .a.x the
// mass's and so on as common.wgsl's C7. Returns the speed of what crosses in vs.
var<private> hd_vs: f32;
fn hd_flat(l: MSide, r: MSide, bx: f32, xi: f32, w_hll: f32) -> C7 {
  let Bl = vec3<f32>(bx, l.bt);
  let Br = vec3<f32>(bx, r.bt);
  let kl = rel_kin(l.v, Bl);
  let kr = rel_kin(r.v, Br);
  let wl = rel_speeds_k(l.rho, l.v, l.p, kl);
  let wr = rel_speeds_k(r.rho, r.v, r.p, kr);
  let sl = min(wl.x, wr.x);
  let sr = max(wl.y, wr.y);
  let fl = side_flux(l, bx);
  let fr = side_flux(r, bx);
  let ul = side_cons(l, bx);
  let ur = side_cons(r, bx);
  if (xi <= sl) { hd_vs = l.v.x / kl.k.W; return c7_sub(fl, c7_scale(ul, xi)); }
  if (xi >= sr) { hd_vs = r.v.x / kr.k.W; return c7_sub(fr, c7_scale(ur, xi)); }
  let inv = 1.0 / (sr - sl);
  // The HLL state and HLLE's flux.
  let uh = c7_scale(c7_sub(c7_sub(c7_scale(ur, sr), c7_scale(ul, sl)), c7_sub(fr, fl)), inv);
  let fh = c7_scale(c7_add(c7_sub(c7_scale(fl, sr), c7_scale(fr, sl)), c7_scale(c7_sub(ur, ul), sl * sr)), inv);
  let he = c7_sub(fh, c7_scale(uh, xi));
  let vh = fh.a.x / max(uh.a.x, 1.0e-30);
  hd_vs = vh;
  if (w_hll >= 1.0) { return he; }

  hd_bx = bx;
  hd_span = sr - sl;
  hd_l = hd_side(l, bx, sl);
  hd_r = hd_side(r, bx, sr);
  // First guesses: the mean of the two sides' total pressures (the answer between equal states)
  // and the three-wave solver's (the answer with no normal field; MUB equation 55).
  let pm = 0.5 * (hd_l.pt + hd_r.pt);
  var pc = pm * 1.025;
  {
    let Eh = uh.b.x + uh.a.x;
    let FEh = fh.b.x + fh.a.x;
    let b1 = Eh - fh.a.y;
    let b0 = uh.a.y * FEh - fh.a.y * Eh;
    let disc = b1 * b1 - 4.0 * b0;
    let q = -2.0 * b0 / (b1 + sqrt(max(disc, 0.0)));
    if (disc >= 0.0 && q > 0.0 && abs(q - pm) > 1.0e-3 * pm && q < 1.0e30) { pc = q; }
  }
  var sol = hd_solve(pc, pm);
  if (!sol.ok) {
    // Once more from the total pressure of the HLL state (MUB's guess where the normal field is strong).
    let rec = rel_recover(uh.a.x, uh.a.yzw, uh.b.x, vec3<f32>(bx, uh.b.yz));
    let ph = rec.p + 0.5 * rel_kin(rec.u, vec3<f32>(bx, uh.b.yz)).b2;
    if (ph > 0.0 && ph < 1.0e30 && !rec.floored) { sol = hd_solve(ph * 1.025, ph); }
  }
  if (!sol.ok) { return he; }
  let p = sol.p;
  let aL = sol.r.aL;
  let aR = sol.r.aR;
  let eps = HD_EPS * hd_span;
  var F: C7;
  var vs: f32;
  if (hd_merged(sol.r)) {
    // One wave at the mean of the three: an outer state on either side of it.
    let lc = 0.5 * (aL.K.x + aR.K.x);
    if (xi <= lc) { F = hd_fa(hd_l, aL, xi); } else { F = hd_fa(hd_r, aR, xi); }
    vs = lc;
  } else {
    // (The states between the Alfven waves are checked whichever state the face is in.)
    let Bc = sol.r.Bh / sol.r.dK;
    let cL = hd_c(p, aL, Bc);
    let cR = hd_c(p, aR, Bc);
    let lc0 = 0.5 * (cL.v.x + cR.v.x);
    if (!(cL.ok && cR.ok && lc0 >= aL.K.x - eps && lc0 <= aR.K.x + eps)) { return he; }
    // A contact within rounding of the face's speed is at rest on the grid and carries no mass.
    let w2 = max(kl.k.W * kl.k.W, kr.k.W * kr.k.W);
    let lc = select(lc0, xi, abs(lc0 - xi) < 2.0e-6 * w2);
    if (xi <= aL.K.x) {
      F = hd_fa(hd_l, aL, xi);
      vs = aL.v.x;
    } else if (xi >= aR.K.x) {
      F = hd_fa(hd_r, aR, xi);
      vs = aR.v.x;
    } else {
      // (l_K - l_a) U_a + (l_a - xi) U_c - R_K, the mass's as D_c (v_c - xi).
      var sd = hd_r;
      var a = aR;
      var c = cR;
      if (xi <= lc) { sd = hd_l; a = aL; c = cL; }
      let ka = sd.l - a.K.x;
      let kc = a.K.x - xi;
      F = C7(vec4<f32>(c.D * (lc - xi), ka * a.m + kc * c.m - sd.Rm), vec4<f32>(ka * a.tau + kc * c.tau - sd.Rt, ka * a.B + kc * Bc - sd.RB, 0.0));
      vs = lc;
    }
  }
  if (!(abs(F.a.x) < 1.0e30 && abs(F.b.x) < 1.0e30 && dot(F.a.yzw, F.a.yzw) < 1.0e30 && dot(F.b.yz, F.b.yz) < 1.0e30)) { return he; }
  hd_vs = mix(vs, vh, w_hll);
  return C7(mix(F.a, he.a, w_hll), mix(F.b, he.b, w_hll));
}

fn mhd_riemann(l: MSide, r: MSide, bn: f32, w_hll: f32) -> MFlux {
  // The frame (gr_hllc.wgsl); in flat space the grid's own.
  let h2 = g_gr_h2;
  let L = g_gr_l;
  let s = sqrt(1.0 + h2);
  let g = sqrt(1.0 - h2 * L.x * L.x / (1.0 + h2));
  let xi = h2 * L.x / (s * g);
  let q = sqrt(L.y * L.y + L.z * L.z);
  var m = vec3<f32>(0.0, 1.0, 0.0);
  if (q > 1.0e-6) { m = vec3<f32>(0.0, L.y / q, L.z / q); }
  let kk = vec3<f32>(0.0, -m.z, m.y);
  let ny = sqrt(1.0 + h2 * q * q);
  var a = l;
  var b = r;
  var bx = bn;
  if (h2 != 0.0) {
    a.v = vec3<f32>(l.v.x / g, (dot3(m, l.v) + h2 * q * dot3(L, l.v)) / ny, dot3(kk, l.v));
    b.v = vec3<f32>(r.v.x / g, (dot3(m, r.v) + h2 * q * dot3(L, r.v)) / ny, dot3(kk, r.v));
    let Bl = vec3<f32>(bn, l.bt);
    let Br = vec3<f32>(bn, r.bt);
    bx = bn / (g * s);
    a.bt = vec2<f32>((dot3(m, Bl) + h2 * q * dot3(L, Bl)) / ny, dot3(kk, Bl)) / s;
    b.bt = vec2<f32>((dot3(m, Br) + h2 * q * dot3(L, Br)) / ny, dot3(kk, Br)) / s;
  }
  // The flat problem, with the metric of here set aside for the relativistic functions it uses.
  g_gr_h2 = 0.0;
  let F = hd_flat(a, b, bx, xi, w_hll);
  g_gr_h2 = h2;
  let vs = hd_vs;

  let fD = F.a.x;
  let fS = F.a.yzw;
  var mom = fS;
  var e = F.b.x;
  var bt = F.b.yz;
  if (h2 != 0.0) {
    mom = vec3<f32>(fS.x, 0.0, 0.0) + g * ((fS.y / ny) * (m + (h2 * q) * L) + fS.z * kk);
    e = g * (F.b.x / s - (h2 / (s * (s + 1.0))) * fD) - (h2 / (1.0 + h2)) * dot3(L, mom);
    // e_x^i = gamma^{ix} / g, e_y^i = m^i / ny, e_z^i = k^i; the flux of B^x' is -xi B^x'.
    let fbx = -xi * bx;
    let Bv = g * ((-(h2 * L.x) / ((1.0 + h2) * g) * fbx) * L + (F.b.y / ny) * m + F.b.z * kk + (h2 * bx / s) * L);
    bt = Bv.yz;
  }
  let mass = g * fD;
  let up = mass >= 0.0;
  return MFlux(mass, mom, e, bt, mass * select(r.eint / r.rho, l.eint / l.rho, up), mass * select(r.s, l.s, up), (g / s) * (vs - xi));
}
