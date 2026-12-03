// Special-relativistic HLLC flux (Mignone & Bodo 2005, MNRAS 364, 126; docs/numerics.md section 29),
// in the frame where x is the face normal, blended toward HLLE by w_hll in [0, 1] as the
// Newtonian HLLC is (hydro/riemann/hllc.wgsl): the shock flag of the cells on either side. Each
// side's `v` holds u = W v; its stored state and wave speeds are formed here (hydro/sr.wgsl).
// Its float64 mirror is reference/sr.ts hllcFlux.
//
// With E = tau + D and m the normal momentum, the contact speed solves
// F_E^hll l^2 - (E^hll + F_m^hll) l + m^hll = 0, its smaller root taken as 2 m / (b + sqrt(b^2 - 4 F_E m))
// (b = E + F_m), which holds as F_E^hll goes to 0, and p* = F_m^hll - F_E^hll l*. The star state's
// differences from the outer state are formed with k = (l* - v_n) / (S - l*), so that nothing
// large cancels: a contact at rest carries no mass to the bit.
fn riemann_flux(l: Side, r: Side, w_hll: f32) -> Flux {
  let n = vec3<f32>(1.0, 0.0, 0.0);
  let wl = sr_speeds(l.rho, l.v, l.p, n);
  let wr = sr_speeds(r.rho, r.v, r.p, n);
  let sl = min(wl.x, wr.x);
  let sr = max(wl.y, wr.y);
  let fl = sr_flux(l.rho, l.v, l.p, n);
  let fr = sr_flux(r.rho, r.v, r.p, n);

  var out: Flux;
  if (sl >= 0.0) {
    out.m = fl.D; out.mom = fl.S; out.e = fl.tau; out.vn = l.v.x / sqrt(1.0 + dot3(l.v, l.v));
  } else if (sr <= 0.0) {
    out.m = fr.D; out.mom = fr.S; out.e = fr.tau; out.vn = r.v.x / sqrt(1.0 + dot3(r.v, r.v));
  } else {
    let ul = sr_state(l.rho, l.v, l.p);
    let ur = sr_state(r.rho, r.v, r.p);
    let inv = 1.0 / (sr - sl);
    // HLLE
    let hm = (sr * fl.D - sl * fr.D + sl * sr * (ur.D - ul.D)) * inv;
    let hp = (sr * fl.S - sl * fr.S + sl * sr * (ur.S - ul.S)) * inv;
    let he = (sr * fl.tau - sl * fr.tau + sl * sr * (ur.tau - ul.tau)) * inv;
    // The HLL state and flux of E and of the normal momentum.
    let eL = ul.tau + ul.D;
    let eR = ur.tau + ur.D;
    let feL = fl.tau + fl.D;
    let feR = fr.tau + fr.D;
    let E = (sr * eR - sl * eL - (feR - feL)) * inv;
    let FE = (sr * feL - sl * feR + sl * sr * (eR - eL)) * inv;
    let m = (sr * ur.S.x - sl * ul.S.x - (fr.S.x - fl.S.x)) * inv;
    let Fm = (sr * fl.S.x - sl * fr.S.x + sl * sr * (ur.S.x - ul.S.x)) * inv;
    let b = E + Fm;
    // A contact slower than the stored state's rounding resolves is at rest (reference/sr.ts
    // SR_CONTACT_SNAP): across a strongly sheared contact the rounding noise in ls grows into a pressure error.
    let ls_raw = 2.0 * m / (b + sqrt(max(b * b - 4.0 * FE * m, 0.0)));
    let w2 = max(1.0 + dot3(l.v, l.v), 1.0 + dot3(r.v, r.v));
    let ls = select(ls_raw, 0.0, abs(ls_raw) < 2e-6 * w2);
    let ps = Fm - FE * ls;
    // The star state on the side the contact leaves the face on.
    var cm: f32;
    var cp: vec3<f32>;
    var ce: f32;
    if (ls >= 0.0) {
      let vn = l.v.x / sqrt(1.0 + dot3(l.v, l.v));
      let k = (ls - vn) / (sl - ls);
      let dD = ul.D * k;
      let dS = ul.S * k + vec3<f32>((ps - l.p) / (sl - ls), 0.0, 0.0);
      let dE = eL * k + (ps * ls - l.p * vn) / (sl - ls);
      cm = fl.D + sl * dD;
      cp = fl.S + sl * dS;
      ce = fl.tau + sl * (dE - dD);
    } else {
      let vn = r.v.x / sqrt(1.0 + dot3(r.v, r.v));
      let k = (ls - vn) / (sr - ls);
      let dD = ur.D * k;
      let dS = ur.S * k + vec3<f32>((ps - r.p) / (sr - ls), 0.0, 0.0);
      let dE = eR * k + (ps * ls - r.p * vn) / (sr - ls);
      cm = fr.D + sr * dD;
      cp = fr.S + sr * dS;
      ce = fr.tau + sr * (dE - dD);
    }
    out.m = mix(cm, hm, w_hll);
    out.mom = mix(cp, hp, w_hll);
    out.e = mix(ce, he, w_hll);
    out.vn = ls;
  }
  // The entropy (stage 3) and the passive scalar ride on the flux of D, upwinded.
  out.ei = out.m * select(sr_entropy(r.rho, r.p), sr_entropy(l.rho, l.p), out.m >= 0.0);
  out.s = out.m * select(r.s, l.s, out.m >= 0.0);
  out.d = vec4<f32>(0.0);
  return out;
}
