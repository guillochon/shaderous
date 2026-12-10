// Special-relativistic HLLE flux (Schneider et al. 1993; docs/numerics.md section 29), in the
// frame where x is the face normal. Each side's `v` holds u = W v; its sound speed, enthalpy and
// stored state are formed here (hydro/sr.wgsl), so `cs` and `eint` of the Side are not read.
// m, mom and e are the fluxes of D, S and tau; vn the normal velocity of the HLL state, for the
// passes that read a face's velocity, ei the flux of D sigma (stage 3). w_hll is ignored: HLLE
// has no contact to blend away.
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
    // (On a metric: the coordinate velocity, the flux of D over D.)
    if (GR) { out.vn = fl.D / max(sr_state(l.rho, l.v, l.p).D, 1.0e-30); }
  } else if (sr <= 0.0) {
    out.m = fr.D; out.mom = fr.S; out.e = fr.tau; out.vn = r.v.x / sqrt(1.0 + dot3(r.v, r.v));
    if (GR) { out.vn = fr.D / max(sr_state(r.rho, r.v, r.p).D, 1.0e-30); }
  } else {
    let ul = sr_state(l.rho, l.v, l.p);
    let ur = sr_state(r.rho, r.v, r.p);
    let inv = 1.0 / (sr - sl);
    out.m = (sr * fl.D - sl * fr.D + sl * sr * (ur.D - ul.D)) * inv;
    out.mom = (sr * fl.S - sl * fr.S + sl * sr * (ur.S - ul.S)) * inv;
    out.e = (sr * fl.tau - sl * fr.tau + sl * sr * (ur.tau - ul.tau)) * inv;
    // The HLL state's D, and its normal velocity as the flux of D over it.
    let dh = (sr * ur.D - sl * ul.D - (fr.D - fl.D)) * inv;
    out.vn = out.m / max(dh, 1.0e-30);
  }
  // The entropy per unit rest mass, carried with D from the upwind side (stage 3, hydro/sr.wgsl).
  out.ei = out.m * select(sr_entropy(r.rho, r.p), sr_entropy(l.rho, l.p), out.m >= 0.0);
  out.s = out.m * select(r.s, l.s, out.m >= 0.0);
  out.d = vec4<f32>(0.0);
  return out;
}
