// HLLC flux of gas on a metric (general relativity without a field), through the orthonormal
// frame of the normal observer at the face (Pons et al. 1998; White, Stone & Gammie 2016;
// docs/numerics.md section 31; its float64 mirror is reference/grmhd.ts hllcFlux). The face
// normal is x and the metric of here is the face's (gr/metric.wgsl gr_face), g = eta + 2H l l.
//
// With g = sqrt(gamma^xx) and q = |(l_y, l_z)| the frame's covectors are
//   e^x = dx / g,   e^y = (m + 2H q l) / sqrt(1 + 2H q^2),   e^z = k,
// m the unit vector along (0, l_y, l_z) and k = x cross m: the last two span the face, so the
// first is its unit normal. In that frame the gas is special relativity's, u^a = e^a_i u~^i,
// and the face moves at xi = beta^x / (alpha g). The flat problem is solved as
// hydro/riemann/sr_hllc.wgsl solves it, for F' = F - xi U at the speed xi in place of F at
// rest, and
//   F_D = g F'_D,   F_{S_i} = g e^a_i F'_a,   F_E = g (alpha F'_tau - (1 - alpha) F'_D) - beta^i F_{S_i}
// (the last from -T^x_t = -alpha T^x_nu n^nu - beta^i T^x_i, with E = tau + D on both sides).
// A contact within rounding of xi is at rest on the grid and carries no mass. w_hll in [0, 1]
// blends toward HLLE in the same frame, which is the coordinate frame's (sr_hlle.wgsl).

// Special relativity's stored state, flux along x and wave speeds along x (hydro/sr.wgsl, whose
// own are the metric's under GR).
fn fr_state(rho: f32, u: vec3<f32>, p: f32) -> SrState {
  let g = sr_gamma();
  let u2 = dot3(u, u);
  let W = sqrt(1.0 + u2);
  let D = rho * W;
  let e = p / (g - 1.0);
  return SrState(D, (rho + e + p) * W * u, D * u2 / (W + 1.0) + e * W * W + p * u2, e);
}
fn fr_flux(s: SrState, u: vec3<f32>, p: f32) -> SrFlux {
  let vn = u.x / sqrt(1.0 + dot3(u, u));
  return SrFlux(s.D * vn, s.S * vn + vec3<f32>(p, 0.0, 0.0), s.S.x - s.D * vn);
}
fn fr_speeds(rho: f32, u: vec3<f32>, p: f32) -> vec2<f32> {
  let W2 = 1.0 + dot3(u, u);
  let vn = u.x / sqrt(W2);
  let c = sr_cs(rho, p);
  let cs2 = min(c * c, 0.999999);
  let sigma = cs2 / (W2 * (1.0 - cs2));
  let root = sqrt(max(sigma * (1.0 + sigma - vn * vn), 0.0));
  let k = 1.0 / (1.0 + sigma);
  return vec2<f32>((vn - root) * k, (vn + root) * k);
}

fn riemann_flux(l: Side, r: Side, w_hll: f32) -> Flux {
  let h2 = g_gr_h2;
  let L = g_gr_l;
  let s = sqrt(1.0 + h2);
  let g = sqrt(1.0 - h2 * L.x * L.x / (1.0 + h2));
  var xi = h2 * L.x / (s * g);
  let q = sqrt(L.y * L.y + L.z * L.z);
  var m = vec3<f32>(0.0, 1.0, 0.0);
  if (q > 1.0e-6) { m = vec3<f32>(0.0, L.y / q, L.z / q); }
  let kk = vec3<f32>(0.0, -m.z, m.y);
  let ny = sqrt(1.0 + h2 * q * q);
  var va = vec3<f32>(l.v.x / g, (dot3(m, l.v) + h2 * q * dot3(L, l.v)) / ny, dot3(kk, l.v));
  var vb = vec3<f32>(r.v.x / g, (dot3(m, r.v) + h2 * q * dot3(L, r.v)) / ny, dot3(kk, r.v));
  // A stored metric (gr/metric.wgsl): the same frame from any metric. Its legs along the face
  // are d_y over its length and what of d_z is orthogonal to it; the third is dx over
  // sqrt(gamma^xx), in which the face moves at beta^x / (alpha sqrt(gamma^xx)).
  var sG = 0.0;
  var sy = 1.0;
  var sz = 1.0;
  var syz = 0.0;
  if (GR_STORED) {
    sG = sqrt(g_m_ud.x);
    sy = sqrt(g_m_gd.y);
    syz = g_m_go.z / g_m_gd.y;
    sz = sqrt(max(g_m_gd.z - g_m_go.z * syz, 1.0e-30));
    xi = g_m_b.x / (g_m_al * sG);
    let la = gr_lower(l.v);
    let lb = gr_lower(r.v);
    va = vec3<f32>(l.v.x / sG, la.y / sy, (la.z - syz * la.y) / sz);
    vb = vec3<f32>(r.v.x / sG, lb.y / sy, (lb.z - syz * lb.y) / sz);
  }

  let wl = fr_speeds(l.rho, va, l.p);
  let wr = fr_speeds(r.rho, vb, r.p);
  let sl = min(wl.x, wr.x);
  let sr = max(wl.y, wr.y);
  let ul = fr_state(l.rho, va, l.p);
  let ur = fr_state(r.rho, vb, r.p);
  let fl = fr_flux(ul, va, l.p);
  let fr = fr_flux(ur, vb, r.p);
  let vnl = va.x / sqrt(1.0 + dot3(va, va));
  let vnr = vb.x / sqrt(1.0 + dot3(vb, vb));

  // F - xi U of the flat problem, and the speed of what crosses the face.
  var fD: f32;
  var fS: vec3<f32>;
  var fT: f32;
  var vs: f32;
  if (xi <= sl) {
    fD = fl.D - xi * ul.D; fS = fl.S - xi * ul.S; fT = fl.tau - xi * ul.tau; vs = vnl;
  } else if (xi >= sr) {
    fD = fr.D - xi * ur.D; fS = fr.S - xi * ur.S; fT = fr.tau - xi * ur.tau; vs = vnr;
  } else {
    let inv = 1.0 / (sr - sl);
    // The HLL state, and HLLE's F - xi U.
    let uD = (sr * ur.D - sl * ul.D - (fr.D - fl.D)) * inv;
    let uS = (sr * ur.S - sl * ul.S - (fr.S - fl.S)) * inv;
    let uT = (sr * ur.tau - sl * ul.tau - (fr.tau - fl.tau)) * inv;
    let hm = (sr * fl.D - sl * fr.D + sl * sr * (ur.D - ul.D)) * inv - xi * uD;
    let hp = (sr * fl.S - sl * fr.S + sl * sr * (ur.S - ul.S)) * inv - xi * uS;
    let he = (sr * fl.tau - sl * fr.tau + sl * sr * (ur.tau - ul.tau)) * inv - xi * uT;
    // The contact (sr_hllc.wgsl), at rest on the grid when within rounding of xi.
    let eL = ul.tau + ul.D;
    let eR = ur.tau + ur.D;
    let feL = fl.tau + fl.D;
    let feR = fr.tau + fr.D;
    let E = uT + uD;
    let FE = (sr * feL - sl * feR + sl * sr * (eR - eL)) * inv;
    let mo = uS.x;
    let Fm = (sr * fl.S.x - sl * fr.S.x + sl * sr * (ur.S.x - ul.S.x)) * inv;
    let b = E + Fm;
    let ls_raw = 2.0 * mo / (b + sqrt(max(b * b - 4.0 * FE * mo, 0.0)));
    let w2 = max(1.0 + dot3(va, va), 1.0 + dot3(vb, vb));
    let ls = select(ls_raw, xi, abs(ls_raw - xi) < 2e-6 * w2);
    let ps = Fm - FE * ls;
    var cm: f32;
    var cp: vec3<f32>;
    var ce: f32;
    if (ls >= xi) {
      let k = (ls - vnl) / (sl - ls);
      let dD = ul.D * k;
      let dS = ul.S * k + vec3<f32>((ps - l.p) / (sl - ls), 0.0, 0.0);
      let dE = eL * k + (ps * ls - l.p * vnl) / (sl - ls);
      cm = fl.D - xi * ul.D + (sl - xi) * dD;
      cp = fl.S - xi * ul.S + (sl - xi) * dS;
      ce = fl.tau - xi * ul.tau + (sl - xi) * (dE - dD);
    } else {
      let k = (ls - vnr) / (sr - ls);
      let dD = ur.D * k;
      let dS = ur.S * k + vec3<f32>((ps - r.p) / (sr - ls), 0.0, 0.0);
      let dE = eR * k + (ps * ls - r.p * vnr) / (sr - ls);
      cm = fr.D - xi * ur.D + (sr - xi) * dD;
      cp = fr.S - xi * ur.S + (sr - xi) * dS;
      ce = fr.tau - xi * ur.tau + (sr - xi) * (dE - dD);
    }
    fD = mix(cm, hm, w_hll);
    fS = mix(cp, hp, w_hll);
    fT = mix(ce, he, w_hll);
    vs = ls;
  }

  var out: Flux;
  out.m = g * fD;
  out.mom = vec3<f32>(fS.x, 0.0, 0.0) + g * ((fS.y / ny) * (m + (h2 * q) * L) + fS.z * kk);
  out.e = g * (fT / s - (h2 / (s * (s + 1.0))) * fD) - (h2 / (1.0 + h2)) * dot3(L, out.mom);
  // The coordinate velocity of what crosses the face: alpha g (v - xi).
  out.vn = (g / s) * (vs - xi);
  if (GR_STORED) {
    // Back: the covariant momentum's legs are (dx / sqrt(gamma^xx), gamma_iy / |d_y|, (gamma_iz - (gamma_yz / gamma_yy) gamma_iy) / |e_z|),
    // every flux times sqrt(-g) sqrt(gamma^xx), and the energy alpha tau - (1 - alpha) D - beta^i S_i.
    let k = g_m_sg * sG;
    let gy = vec3<f32>(g_m_go.x, g_m_gd.y, g_m_go.z);
    let gz = vec3<f32>(g_m_go.y, g_m_go.z, g_m_gd.z);
    out.m = k * fD;
    out.mom = k * (vec3<f32>(fS.x / sG, 0.0, 0.0) + (fS.y / sy) * gy + (fS.z / sz) * (gz - syz * gy));
    out.e = k * (g_m_al * fT + g_m_a1 * fD) - dot3(g_m_b, out.mom);
    out.vn = g_m_al * sG * (vs - xi);
  }
  out.ei = out.m * select(sr_entropy(r.rho, r.p), sr_entropy(l.rho, l.p), out.m >= 0.0);
  out.s = out.m * select(r.s, l.s, out.m >= 0.0);
  out.d = vec4<f32>(0.0);
  return out;
}
