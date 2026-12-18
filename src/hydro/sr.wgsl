// Special-relativistic hydrodynamics for an ideal gas, c = 1 (docs/numerics.md section 29;
// its float64 mirror is src/reference/sr.ts, and the two are kept step for step alike).
// Compiled into every hydro shader; SR (the <relativity> slot, hydro/common.wgsl) says whether a
// run uses it.
//
// Stored state:  U1 = (D, S),  U2 = (tau, e, D s, solid flag), with D = rho W, S = rho h W^2 v,
// tau = rho h W^2 - p - D (no rest mass, so slow gas keeps its pressure in f32) and e = rho eps,
// the proper internal energy density the last recovery found.
// Primitives:    Q.a = (rho, u) with u = W v (well conditioned at any speed; v is not).
// Requires P.
//
// General relativity (GR, gr/metric.wgsl; docs/numerics.md section 31): on a fixed
// Kerr-Schild metric the same slots hold D = rho u^t, S_i = T^t_i and E = -T^t_t - D (the energy
// at infinity less the rest mass, which has no source), and the velocity is u~, the four-velocity
// projected into the frame of the observer at rest in the slicing. Each function below reads
// the metric of "here" (g_gr_h2, g_gr_l), which its caller sets first; on the flat metric they
// are the functions of special relativity, and with GR off every branch is compiled out.

// Largest Lorentz factor a recovery gives (the f32 limit measured in stage 1).
const SR_W_MAX: f32 = 50.0;
// Safeguarded Newton steps of the recovery, started from the closed-form guess.
const SR_ITERS: i32 = 8;

fn sr_gamma() -> f32 { return P.eos.x; }

// Sound speed of an ideal gas, c_s^2 = gamma p / (rho h), from rho and p.
fn sr_cs(rho: f32, p: f32) -> f32 {
  let g = sr_gamma();
  let rhoh = rho + g / (g - 1.0) * p;
  return sqrt(max(g * p / rhoh, 0.0));
}

struct SrState { D: f32, S: vec3<f32>, tau: f32, e: f32 }

// The stored state of (rho, u, p). tau term by term, with no rest mass to cancel:
// tau = D u^2 / (W + 1) + e W^2 + p u^2.
fn sr_state(rho: f32, u: vec3<f32>, p: f32) -> SrState {
  let g = sr_gamma();
  if (GR) {
    // E = rho u^t (-u_t - 1) + (e + p) u^t (-u_t) - p, with no rest mass to cancel.
    let k = gr_kin(u);
    let D = rho * k.ut;
    let e = p / (g - 1.0);
    // (A stored metric: times sqrt(-g), gr/metric.wgsl. The internal energy beside it is the gas's own.)
    if (GR_STORED) { return SrState(g_m_sg * D, (g_m_sg * (rho + e + p) * k.ut) * k.ul, g_m_sg * (D * k.en1 + (e + p) * k.ut * k.en - p), e); }
    return SrState(D, ((rho + e + p) * k.ut) * k.ul, D * k.en1 + (e + p) * k.ut * k.en - p, e);
  }
  let u2 = dot3(u, u);
  let W = sqrt(1.0 + u2);
  let D = rho * W;
  let e = p / (g - 1.0);
  let rhoh = rho + e + p;
  return SrState(D, rhoh * W * u, D * u2 / (W + 1.0) + e * W * W + p * u2, e);
}

// The normal observer's state of the stored one, here: D_n = D / s = rho W, S_i / s, and
// tau_n = E + (1 - 1/s) D + beta^i S_i, from which the recovery is special relativity's with
// gamma^ij in |S|^2 and the velocity along gamma^ij S_j. `up` is that raised momentum, `sn` its length.
struct GrNormal { D: f32, up: vec3<f32>, sn: f32, tau: f32 }
fn gr_normal(D: f32, S: vec3<f32>, E: f32) -> GrNormal {
  if (GR_STORED) {
    // Over sqrt(-g), then: D_n = alpha D, S_n = alpha S, tau_n = E + (1 - alpha) D + beta^i S_i.
    let i = 1.0 / g_m_sg;
    let Sm = (g_m_al * i) * S;
    return GrNormal(g_m_al * i * D, gr_raise(Sm), sqrt(max(gr_dot_up(Sm, Sm), 0.0)), i * (E - g_m_a1 * D + dot3(g_m_b, S)));
  }
  let h2 = g_gr_h2;
  let s = sqrt(1.0 + h2);
  let Sn = S / s;
  let tau = E + (h2 / (s * (s + 1.0))) * D + h2 * dot3(g_gr_l, S) / (1.0 + h2);
  return GrNormal(D / s, gr_raise(Sn), sqrt(max(gr_dot_up(Sn, Sn), 0.0)), tau);
}

// Primitives in closed form from the stored state and its internal energy (2.3): with
// p = (gamma - 1) e and Q = tau + D + p = rho h W^2, (Q - |S|)(Q + |S|) = (rho h W)^2.
struct SrPrim { rho: f32, u: vec3<f32>, p: f32, cs: f32, e: f32 }
fn sr_prim(u1: vec4<f32>, u2: vec4<f32>) -> SrPrim {
  let g = sr_gamma();
  var D = max(u1.x, gr_rho_floor());
  if (GR_STORED) { D = max(u1.x, gr_rho_floor() * g_m_sg / g_m_al); }
  let e = max(u2.y, gr_p_floor() / (g - 1.0));
  let p = (g - 1.0) * e;
  if (GR) {
    // The same in the normal observer's frame: Q = tau_n + D_n + p = rho h W^2, |S_n| by gamma^ij.
    let n = gr_normal(D, u1.yzw, u2.x);
    let Qn = n.tau + n.D + p;
    let zm = sqrt(SR_W_MAX * SR_W_MAX - 1.0);
    let dn = max(sqrt(max((Qn - n.sn) * (Qn + n.sn), 0.0)), max(n.sn / zm, 1.0e-30));
    let un = n.up / dn;
    let Wn = sqrt(1.0 + gr_dot_low(un, un));
    let rn = max(n.D / Wn, gr_rho_floor());
    return SrPrim(rn, un, p, sr_cs(rn, p), e);
  }
  let Q = u2.x + D + p;
  let s = len3(u1.yzw);
  // (No faster than the speed limit: a state with |S| at or above Q, which no gas has but an
  // interpolation can make, would otherwise come out at |u| of 1e15. The cap holds |u| <= z_max.)
  let zmax = sqrt(SR_W_MAX * SR_W_MAX - 1.0);
  let den = max(sqrt(max((Q - s) * (Q + s), 0.0)), max(s / zmax, 1.0e-30));
  let u = u1.yzw / den;
  let W = sqrt(1.0 + dot3(u, u));
  let rho = max(D / W, gr_rho_floor());
  return SrPrim(rho, u, p, sr_cs(rho, p), e);
}

// Flux of (D, S, tau) along unit axis n, at the state (rho, u, p): D v_n, S v_n + p n, S_n - D v_n.
struct SrFlux { D: f32, S: vec3<f32>, tau: f32 }
fn sr_flux(rho: f32, u: vec3<f32>, p: f32, n: vec3<f32>) -> SrFlux {
  if (GR) {
    // Along the coordinate axis n: rho u^n, T^n_i, -T^n_t - rho u^n.
    let g = sr_gamma();
    let k = gr_kin(u);
    let un = dot3(k.ui, n);
    let hot = g / (g - 1.0) * p;
    if (GR_STORED) { return SrFlux(g_m_sg * rho * un, g_m_sg * (((rho + hot) * un) * k.ul + p * n), g_m_sg * (rho * un * k.en1 + hot * un * k.en)); }
    return SrFlux(rho * un, ((rho + hot) * un) * k.ul + p * n, rho * un * k.en1 + hot * un * k.en);
  }
  let s = sr_state(rho, u, p);
  let W = sqrt(1.0 + dot3(u, u));
  let vn = dot3(u, n) / W;
  return SrFlux(s.D * vn, s.S * vn + p * n, dot3(s.S, n) - s.D * vn);
}

// Wave speeds along unit axis n (2.5), with sigma = c_s^2 / (W^2 (1 - c_s^2)):
// lambda = (v_n -+ sqrt(sigma (1 + sigma - v_n^2))) / (1 + sigma). No 1 - v^2 is formed.
fn sr_speeds(rho: f32, u: vec3<f32>, p: f32, n: vec3<f32>) -> vec2<f32> {
  if (GR) {
    // In the normal observer's frame lambda' = (v^n -+ sqrt(a (gamma^nn (1 + a) - v^n v^n))) / (1 + a),
    // a = c_s^2 / (W^2 (1 - c_s^2)); along the coordinate axis, lambda = lambda' / s - beta^n.
    let h2 = g_gr_h2;
    let ln = dot3(g_gr_l, n);
    let W2g = 1.0 + gr_dot_low(u, u);
    let vg = dot3(u, n) / sqrt(W2g);
    let cg = sr_cs(rho, p);
    let c2 = min(cg * cg, 0.999999);
    let a = c2 / (W2g * (1.0 - c2));
    if (GR_STORED) {
      // alpha (v^n -+ root) / (1 + a) - beta^n, the root with gamma^nn.
      let rs = sqrt(max(a * (gr_dot_up(n, n) * (1.0 + a) - vg * vg), 0.0));
      let ks = g_m_al / (1.0 + a);
      let bn = dot3(g_m_b, n);
      return vec2<f32>((vg - rs) * ks - bn, (vg + rs) * ks - bn);
    }
    let gnn = 1.0 - h2 * ln * ln / (1.0 + h2);
    let rt = sqrt(max(a * (gnn * (1.0 + a) - vg * vg), 0.0));
    let kg = 1.0 / ((1.0 + a) * sqrt(1.0 + h2));
    let beta = h2 * ln / (1.0 + h2);
    return vec2<f32>((vg - rt) * kg - beta, (vg + rt) * kg - beta);
  }
  let W2 = 1.0 + dot3(u, u);
  let vn = dot3(u, n) / sqrt(W2);
  let c = sr_cs(rho, p);
  let cs2 = min(c * c, 0.999999);
  let sigma = cs2 / (W2 * (1.0 - cs2));
  let root = sqrt(max(sigma * (1.0 + sigma - vn * vn), 0.0));
  let k = 1.0 / (1.0 + sigma);
  return vec2<f32>((vn - root) * k, (vn + root) * k);
}

// The sum over the run's axes of each axis's fastest wave: the timestep's signal rate per dx.
fn sr_rate(rho: f32, u: vec3<f32>, p: f32) -> f32 {
  // (The run's axes, P.geom.y: the block grid's P.dims are not its cells.)
  let nd = u32(P.geom.y + 0.5);
  let ax = sr_speeds(rho, u, p, vec3<f32>(1.0, 0.0, 0.0));
  var r = vec3<f32>(max(abs(ax.x), abs(ax.y)), 0.0, 0.0);
  if (nd > 1u) {
    let ay = sr_speeds(rho, u, p, vec3<f32>(0.0, 1.0, 0.0));
    r.y = max(abs(ay.x), abs(ay.y));
  }
  if (nd > 2u) {
    let az = sr_speeds(rho, u, p, vec3<f32>(0.0, 0.0, 1.0));
    r.z = max(abs(az.x), abs(az.y));
  }
  // Summed smallest first, so that the same flow along any axis has the same step to the bit
  // (unlike the Newtonian rate, the axes across the flow carry the sound speed, not zero).
  let lo = min(min(r.x, r.y), r.z);
  let hi = max(max(r.x, r.y), r.z);
  let mid = max(min(r.x, r.y), min(max(r.x, r.y), r.z));
  return (lo + mid) + hi;
}

struct SrRecovered { rho: f32, u: vec3<f32>, p: f32, e: f32, floored: bool }

// z(v) = v / sqrt(1 - v^2).
fn sr_zv(v: f32) -> f32 { return v / sqrt(max(1.0 - v * v, 1.0e-30)); }

struct SrRoot { z: f32, W: f32, eps: f32, capped: bool }

// The root of sr_recover for (D, |S|, tau) in the normal observer's frame, D above its floor:
// z = W v, W, eps, and whether the speed limit held it.
fn sr_root(D: f32, sn: f32, tau: f32, e0: f32) -> SrRoot {
  let g = sr_gamma();
  let q = tau / D;
  let r = sn / D;
  let zmax = sqrt(SR_W_MAX * SR_W_MAX - 1.0);
  let k = r / (1.0 + q);
  // (Widened a little: cold gas has its root at z(k) itself.)
  var lo = min(sr_zv(0.5 * k) * (1.0 - 1.0e-6), zmax);
  var hi = select(zmax, min(sr_zv(k) * (1.0 + 1.0e-6), zmax), k < 1.0);
  var z: f32;
  var W: f32;
  var eps: f32;
  var capped = false;
  // The speed limit: the root beyond z_max. Held at W_max, the caller rebuilding its state from
  // these primitives, with the lesser of two heats: the one that keeps its tau (|S| reduced to
  // match: eps (1 + gamma z^2) = W q - z^2 W / (1 + W)) and the internal energy it had before
  // (e0), so that the limit only ever takes energy away. With tau's alone, as this first did,
  // the kinetic energy above the limit became heat: in the emptied center of a 2D blast, where
  // the gas runs into the limit, hot spots that went off as small blasts. With e0's alone, gas
  // that had been slower and hotter took its heat to W = 50, where tau holds e W^2: pressures of
  // 1e17.
  let Wm = SR_W_MAX;
  let em = max(Wm * q - zmax * r + zmax * zmax / (1.0 + Wm), 0.0);
  if (hi >= zmax && zmax - r / (1.0 + g * em) < 0.0) {
    z = zmax;
    W = Wm;
    let etau = max((Wm * q - zmax * zmax * Wm / (1.0 + Wm)) / (1.0 + g * zmax * zmax), 0.0);
    eps = min(etau, max(e0, 0.0) / max(D / Wm, gr_rho_floor()));
    capped = true;
  } else {
    // Start: the closed form with the internal energy from before.
    let pg = (g - 1.0) * max(e0, 0.0);
    let Q = tau + D + pg;
    let zg = sn / sqrt(max((Q - sn) * (Q + sn), 1.0e-30));
    z = select(select(0.5 * (lo + hi), sqrt(lo * hi), lo > 0.0), zg, zg > lo && zg < hi);
    for (var i = 0; i < SR_ITERS; i++) {
      let Wi = sqrt(1.0 + z * z);
      let ei = max(Wi * q - z * r + z * z / (1.0 + Wi), 0.0);
      let h = 1.0 + g * ei;
      let f = z - r / h;
      if (f > 0.0) { hi = z; } else { lo = z; }
      // f' = 1 + r h' / h^2, h' = gamma (q z / W - r + d/dz[z^2 / (1 + W)]).
      var de = q * z / Wi - r + (2.0 * z * (1.0 + Wi) - z * z * z / Wi) / ((1.0 + Wi) * (1.0 + Wi));
      if (ei <= 0.0) { de = 0.0; }
      var zn = z - f / (1.0 + r * g * de / (h * h));
      if (!(zn >= lo && zn <= hi)) { zn = select(0.5 * (lo + hi), sqrt(lo * hi), lo > 0.0); }
      z = zn;
    }
    W = sqrt(1.0 + z * z);
    eps = max(W * q - z * r + z * z / (1.0 + W), 0.0);
  }
  return SrRoot(z, W, eps, capped);
}

// Recovery from (D, S, tau) alone (2.4; Galeazzi et al. 2013, appendix C). Unknown z = W v; with
// q = tau / D, r = |S| / D: W = sqrt(1 + z^2), eps = W q - z r + z^2 / (1 + W), h = 1 + gamma eps,
// f(z) = z - r / h. The root lies in [z(k/2), z(k)], k = r / (1 + q), capped at the speed limit;
// `e0` (the cell's internal energy before) gives the start, z from the closed form.
fn sr_recover(D0: f32, S0: vec3<f32>, tau0: f32, e0: f32) -> SrRecovered {
  let g = sr_gamma();
  var floored = false;
  var D = D0;
  var tau = tau0;
  // (The momentum the velocity lies along, and its length. General relativity: the normal
  // observer's state, with gamma^ij, gr_normal.)
  var S = S0;
  var sn = len3(S0);
  if (GR) {
    let n = gr_normal(D0, S0, tau0);
    D = n.D;
    tau = n.tau;
    S = n.up;
    sn = n.sn;
  }
  if (!(D >= gr_rho_floor())) { D = gr_rho_floor(); floored = true; }
  let tmin = gr_p_floor() / (g - 1.0);
  if (!(tau >= tmin)) { tau = tmin; floored = true; }
  var s = sr_root(D, sn, tau, e0);
  // The density's floor is the rest frame's: where D / W falls below it, the gas is given rest
  // mass at rest to the normal observers (D to floor W; S and tau as they were: mass at rest
  // adds as much to E as to D) and its speed solved again, slower for the weight. Taking the
  // speed first and the floor's density at it, as this did, multiplied the momentum by
  // floor W / D: a cell held at the floor beside the horizon gained momentum each step until it
  // reached the speed limit, and its energy (W^2 times the floor's) blew a torus apart
  // (gr-rz-floors, floors 3e-7 at r = M).
  if (D < gr_rho_floor() * s.W) {
    D = gr_rho_floor() * s.W;
    floored = true;
    s = sr_root(D, sn, tau, e0);
  }
  if (s.capped) { floored = true; }
  let W = s.W;
  let z = s.z;
  let eps = s.eps;
  let rho = max(D / W, gr_rho_floor());
  var p = (g - 1.0) * rho * eps;
  if (!(p >= gr_p_floor())) { p = gr_p_floor(); floored = true; }
  let u = select(vec3<f32>(0.0), S * (z / sn), sn > 0.0);
  return SrRecovered(rho, u, p, p / (g - 1.0), floored);
}

// Stage 3 (docs/numerics.md section 29): cold fast gas. The recovered eps carries an error near
// 1.5e-7 u^2 in single precision (stage 1's table); where eps < SR_ETA u^2, and the cell is not at
// a shock, the pressure comes from the entropy sigma = p / rho^gamma instead, which the fluxes
// carry with D (Flux.ei, hydro/riemann/sr_hlle.wgsl).
const SR_ETA: f32 = 1.0e-3;

fn sr_entropy(rho: f32, p: f32) -> f32 { return p / pow(max(rho, 1.0e-30), sr_gamma()); }

// Whether a recovery's heat is below what single precision resolves.
fn sr_cold(r: SrRecovered) -> bool {
  if (GR) { return r.floored || r.e < SR_ETA * r.rho * gr_dot_low(r.u, r.u); }
  return r.floored || r.e < SR_ETA * r.rho * dot3(r.u, r.u);
}

// Recovery from (D, S) and the entropy: the closure p = sigma rho^gamma in place of eps(z).
// f(z) = z - r / h, h = 1 + gamma / (gamma - 1) sigma rho^(gamma - 1), rho = D / W: h falls as z
// grows and h >= 1, so the root is in [r / h(W = 1), r]. `z0` is a start inside it if it is.
fn sr_recover_entropy(D0: f32, S0: vec3<f32>, sigma: f32, z0: f32) -> SrRecovered {
  let g = sr_gamma();
  let k = g / (g - 1.0);
  var Dn = D0;
  var S = S0;
  var sn = len3(S0);
  if (GR) {
    let n = gr_normal(D0, S0, 0.0);
    Dn = n.D;
    S = n.up;
    sn = n.sn;
  }
  var D = max(Dn, gr_rho_floor());
  // (Capped at the speed limit, as sr_recover is: a root beyond z_max is held there, the state
  // then rebuilt from the primitives by the caller. Without the cap, emptied gas at the center of
  // a blast reached W = 75.)
  let zmax = sqrt(SR_W_MAX * SR_W_MAX - 1.0);
  var z = 0.0;
  var W = 1.0;
  var added = false;
  // (Twice where D / W falls below the floor: the floor's mass added at rest, as sr_recover adds it.)
  for (var round = 0; round < 2; round++) {
    let r = sn / D;
    var lo = min(r / (1.0 + k * sigma * pow(D, g - 1.0)), zmax);
    var hi = min(r, zmax);
    z = select(0.5 * (lo + hi), z0, z0 > lo && z0 < hi);
    for (var i = 0; i < SR_ITERS; i++) {
      let Wi = sqrt(1.0 + z * z);
      let rho = D / Wi;
      let h = 1.0 + k * sigma * pow(rho, g - 1.0);
      let f = z - r / h;
      if (f > 0.0) { hi = z; } else { lo = z; }
      let dh = -g * sigma * pow(rho, g - 2.0) * D * z / (Wi * Wi * Wi);
      var zn = z - f / (1.0 + r * dh / (h * h));
      if (!(zn >= lo && zn <= hi)) { zn = 0.5 * (lo + hi); }
      z = zn;
    }
    W = sqrt(1.0 + z * z);
    if (round == 1 || D >= gr_rho_floor() * W) { break; }
    D = gr_rho_floor() * W;
    added = true;
  }
  let rho = max(D / W, gr_rho_floor());
  let p = max(sigma * pow(rho, g), gr_p_floor());
  let u = select(vec3<f32>(0.0), S * (z / sn), sn > 0.0);
  return SrRecovered(rho, u, p, p / (g - 1.0), added || z >= zmax * 0.9999);
}

// Stage 4 (docs/numerics.md section 29): a state the block grid made by interpolation or
// averaging (a ghost cell from a coarser or finer block, a cell a re-mesh wrote) has an internal
// energy that is not the recovery of its (D, S, tau): the average of e is not the e of the
// average. Its primitives come from the recovery instead, started from that e; where the gas is
// too cold for the energy to hold its heat (sr_cold), from the closed form with that e, as the
// interpolated entropy would have it.
fn sr_prim_made(u1: vec4<f32>, u2: vec4<f32>) -> SrPrim {
  let r = sr_recover(u1.x, u1.yzw, u2.x, u2.y);
  if (sr_cold(r)) { return sr_prim(u1, u2); }
  return SrPrim(r.rho, r.u, r.p, sr_cs(r.rho, r.p), r.e);
}

// A spherical (r, theta) run's rate (docs/numerics.md section 29): along r and
// along theta, each axis's fastest wave over that axis's own length (h: dx over it,
// hydro/common.wgsl sph_rate_h); none along the azimuth.
// An axisymmetric (R, z) run: hydro/common.wgsl cyl_dt_terms with the radial axis's fastest
// wave in place of |v_R| + c_s, and the azimuthal speed v_phi = u_phi / W.
fn sr_cyl_dt_terms(rho: f32, u: vec3<f32>, p: f32, rc: f32, dx: f32) -> vec2<f32> {
  let wr = 1.0 + 0.5 / rc;
  let a = sr_speeds(rho, u, p, vec3<f32>(1.0, 0.0, 0.0));
  let vp = u.z / sqrt(1.0 + dot3(u, u));
  return vec2<f32>(max(abs(a.x), abs(a.y)) * (wr - 1.0), vp * vp / (rc * dx) * wr);
}
// The radial momentum's geometric source in (R, z): (p + S_phi v_phi) / R, R in cells (rc), from
// the half step's primitives (rho, u, p). The half step's own pressure, not the faces' (the face
// pressure of a relativistic flux is not mom - m v_n): where it is uniform the faces carry exactly
// it, and their weighed difference p / R cancels this to rounding.
fn sr_cyl_src(rho: f32, u: vec3<f32>, p: f32, rc: f32) -> f32 {
  let st = sr_state(rho, u, p);
  var vp = u.z / sqrt(1.0 + dot3(u, u));
  // (On a metric, of here: T^phi_phi = p + S_phi u^phi / u^t, with the momentum's lower index.)
  if (GR) { vp = gr_vcoord(u).z; }
  return (p + st.S.z * vp) / rc;
}
fn sr_rate_sph(rho: f32, u: vec3<f32>, p: f32, h: vec2<f32>, hp: f32) -> f32 {
  let ar = sr_speeds(rho, u, p, vec3<f32>(1.0, 0.0, 0.0));
  let at = sr_speeds(rho, u, p, vec3<f32>(0.0, 1.0, 0.0));
  var rate = max(abs(ar.x), abs(ar.y)) * h.x + max(abs(at.x), abs(at.y)) * h.y;
  // (3D: and along phi, over the phi length hp; docs/numerics.md.)
  if (hp > 0.0) {
    let ap = sr_speeds(rho, u, p, vec3<f32>(0.0, 0.0, 1.0));
    rate += max(abs(ap.x), abs(ap.y)) * hp;
  }
  return rate;
}
