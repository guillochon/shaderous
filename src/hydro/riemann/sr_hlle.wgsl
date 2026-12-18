// Special-relativistic HLLE flux (Schneider et al. 1993; docs/numerics.md section 29), in the
// frame where x is the face normal. Each side's `v` holds u = W v; its sound speed, enthalpy and
// stored state are formed here (hydro/sr.wgsl), so `cs` and `eint` of the Side are not read.
// m, mom and e are the fluxes of D, S and tau; vn the normal velocity of the HLL state, for the
// passes that read a face's velocity, ei the flux of D sigma (stage 3). w_hll is ignored: HLLE
// has no contact to blend away.
//
// A face and its mirror image must round alike: the image swaps the two sides (and the signs of
// the odd components), so the face's arithmetic must be the same for either side. WGSL lets a
// compiler fuse and reassociate (15.7.5), and Dawn compiles Metal shaders in relaxed math mode:
// two inlined copies of the same function, one per side, need not compile alike, and a fused or
// regrouped sum takes one side's product exactly and the other's rounded. So each side's speeds,
// flux and state come from one call site in a loop the compiler keeps (its bound is opaque), and
// the sums that weigh the two sides pass their terms through opaque() (hydro/common.wgsl). Without
// these the 2D blast lost its mirror symmetry by 5e-5 of the density by t = 0.15 (sr-blast-2d,
// Chrome 159 on an Apple M4 Pro).

// sR a - sL b + c: each product rounded on its own, and their difference whole before c is added.
fn sr_hll_terms(a: f32, b: f32, c: f32) -> f32 { return opaque(opaque(a) - opaque(b)) + c; }
fn sr_hll_terms3(a: vec3<f32>, b: vec3<f32>, c: vec3<f32>) -> vec3<f32> { return opaque3(opaque3(a) - opaque3(b)) + c; }

fn riemann_flux(l: Side, r: Side, w_hll: f32) -> Flux {
  let n = vec3<f32>(1.0, 0.0, 0.0);
  var wl: vec2<f32>;
  var wr: vec2<f32>;
  var fl: SrFlux;
  var fr: SrFlux;
  var ul: SrState;
  var ur: SrState;
  var vl: f32;
  var vr: f32;
  for (var k = 0; k < select(2, 0, P.dims.x == 0u); k++) {
    var s = l;
    if (k == 1) { s = r; }
    let w = sr_speeds(s.rho, s.v, s.p, n);
    let f = sr_flux(s.rho, s.v, s.p, n);
    let u = sr_state(s.rho, s.v, s.p);
    // The side's normal velocity (on a metric the coordinate one, the flux of D over D).
    var v = s.v.x / sqrt(1.0 + dot3(s.v, s.v));
    if (GR) { v = f.D / max(u.D, 1.0e-30); }
    if (k == 0) { wl = w; fl = f; ul = u; vl = v; } else { wr = w; fr = f; ur = u; vr = v; }
  }
  let sl = min(wl.x, wr.x);
  let sr = max(wl.y, wr.y);

  var out: Flux;
  if (sl >= 0.0) {
    out.m = fl.D; out.mom = fl.S; out.e = fl.tau; out.vn = vl;
  } else if (sr <= 0.0) {
    out.m = fr.D; out.mom = fr.S; out.e = fr.tau; out.vn = vr;
  } else {
    let inv = 1.0 / (sr - sl);
    // (sL sR whole: regrouped as sL (sR dU), it too would round the mirror image differently.)
    let ss = opaque(sl * sr);
    out.m = sr_hll_terms(sr * fl.D, sl * fr.D, ss * (ur.D - ul.D)) * inv;
    out.mom = sr_hll_terms3(sr * fl.S, sl * fr.S, ss * (ur.S - ul.S)) * inv;
    out.e = sr_hll_terms(sr * fl.tau, sl * fr.tau, ss * (ur.tau - ul.tau)) * inv;
    // The HLL state's D, and its normal velocity as the flux of D over it.
    let dh = sr_hll_terms(sr * ur.D, sl * ul.D, -(fr.D - fl.D)) * inv;
    out.vn = out.m / max(dh, 1.0e-30);
  }
  // The entropy per unit rest mass, carried with D from the upwind side (stage 3, hydro/sr.wgsl).
  out.ei = out.m * select(sr_entropy(r.rho, r.p), sr_entropy(l.rho, l.p), out.m >= 0.0);
  out.s = out.m * select(r.s, l.s, out.m >= 0.0);
  out.d = vec4<f32>(0.0);
  return out;
}
