// Special-relativistic hydrodynamics for an ideal gas, c = 1 (plans/special-relativity.md 2.1 to
// 2.5; its float64 mirror is src/reference/sr.ts, and the two are kept step for step alike).
// Compiled into every hydro shader; SR (the <relativity> slot, hydro/common.wgsl) says whether a
// run uses it.
//
// Stored state:  U1 = (D, S),  U2 = (tau, e, D s, solid flag), with D = rho W, S = rho h W^2 v,
// tau = rho h W^2 - p - D (no rest mass, so slow gas keeps its pressure in f32) and e = rho eps,
// the proper internal energy density the last recovery found.
// Primitives:    Q.a = (rho, u) with u = W v (well conditioned at any speed; v is not).
// Requires P.

// Sums over a vector's components that give the same bits whatever order the components come
// in: the products sorted before they are added, so that a face along y, whose components the
// solver sees permuted, rounds as the same face along x does. (WGSL lets a compiler fuse a
// multiply into the add after it, and dot() and length() of permuted vectors then differ in the
// last bit; at the meeting point of a 2D Riemann problem that difference grew to 5% of the
// density across the diagonal.) Min and max between the products keep them from being fused.
fn sr_sum3(p: vec3<f32>) -> f32 {
  let lo = min(min(p.x, p.y), p.z);
  let hi = max(max(p.x, p.y), p.z);
  let mid = max(min(p.x, p.y), min(max(p.x, p.y), p.z));
  return (lo + mid) + hi;
}
fn sr_dot(a: vec3<f32>, b: vec3<f32>) -> f32 { return sr_sum3(a * b); }
fn sr_len(a: vec3<f32>) -> f32 { return sqrt(sr_sum3(a * a)); }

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
  let u2 = sr_dot(u, u);
  let W = sqrt(1.0 + u2);
  let D = rho * W;
  let e = p / (g - 1.0);
  let rhoh = rho + e + p;
  return SrState(D, rhoh * W * u, D * u2 / (W + 1.0) + e * W * W + p * u2, e);
}

// Primitives in closed form from the stored state and its internal energy (2.3): with
// p = (gamma - 1) e and Q = tau + D + p = rho h W^2, (Q - |S|)(Q + |S|) = (rho h W)^2.
struct SrPrim { rho: f32, u: vec3<f32>, p: f32, cs: f32, e: f32 }
fn sr_prim(u1: vec4<f32>, u2: vec4<f32>) -> SrPrim {
  let g = sr_gamma();
  let D = max(u1.x, P.rho_floor);
  let e = max(u2.y, P.p_floor / (g - 1.0));
  let p = (g - 1.0) * e;
  let Q = u2.x + D + p;
  let s = sr_len(u1.yzw);
  // (No faster than the speed limit: a state with |S| at or above Q, which no gas has but an
  // interpolation can make, would otherwise come out at |u| of 1e15. The cap holds |u| <= z_max.)
  let zmax = sqrt(SR_W_MAX * SR_W_MAX - 1.0);
  let den = max(sqrt(max((Q - s) * (Q + s), 0.0)), max(s / zmax, 1.0e-30));
  let u = u1.yzw / den;
  let W = sqrt(1.0 + sr_dot(u, u));
  let rho = max(D / W, P.rho_floor);
  return SrPrim(rho, u, p, sr_cs(rho, p), e);
}

// Lorentz factor of a cell, from its stored state (the closed form).
fn sr_lorentz(u1: vec4<f32>, u2: vec4<f32>) -> f32 {
  let w = sr_prim(u1, u2);
  return sqrt(1.0 + sr_dot(w.u, w.u));
}

// Flux of (D, S, tau) along unit axis n, at the state (rho, u, p): D v_n, S v_n + p n, S_n - D v_n.
struct SrFlux { D: f32, S: vec3<f32>, tau: f32 }
fn sr_flux(rho: f32, u: vec3<f32>, p: f32, n: vec3<f32>) -> SrFlux {
  let s = sr_state(rho, u, p);
  let W = sqrt(1.0 + sr_dot(u, u));
  let vn = sr_dot(u, n) / W;
  return SrFlux(s.D * vn, s.S * vn + p * n, sr_dot(s.S, n) - s.D * vn);
}

// Wave speeds along unit axis n (2.5), with sigma = c_s^2 / (W^2 (1 - c_s^2)):
// lambda = (v_n -+ sqrt(sigma (1 + sigma - v_n^2))) / (1 + sigma). No 1 - v^2 is formed.
fn sr_speeds(rho: f32, u: vec3<f32>, p: f32, n: vec3<f32>) -> vec2<f32> {
  let W2 = 1.0 + sr_dot(u, u);
  let vn = sr_dot(u, n) / sqrt(W2);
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

// Recovery from (D, S, tau) alone (2.4; Galeazzi et al. 2013, appendix C). Unknown z = W v; with
// q = tau / D, r = |S| / D: W = sqrt(1 + z^2), eps = W q - z r + z^2 / (1 + W), h = 1 + gamma eps,
// f(z) = z - r / h. The root lies in [z(k/2), z(k)], k = r / (1 + q), capped at the speed limit;
// `e0` (the cell's internal energy before) gives the start, z from the closed form.
fn sr_recover(D0: f32, S: vec3<f32>, tau0: f32, e0: f32) -> SrRecovered {
  let g = sr_gamma();
  var floored = false;
  var D = D0;
  if (!(D >= P.rho_floor)) { D = P.rho_floor; floored = true; }
  var tau = tau0;
  let tmin = P.p_floor / (g - 1.0);
  if (!(tau >= tmin)) { tau = tmin; floored = true; }
  let q = tau / D;
  let sn = sr_len(S);
  let r = sn / D;
  let zmax = sqrt(SR_W_MAX * SR_W_MAX - 1.0);
  let k = r / (1.0 + q);
  // (Widened a little: cold gas has its root at z(k) itself.)
  var lo = min(sr_zv(0.5 * k) * (1.0 - 1.0e-6), zmax);
  var hi = select(zmax, min(sr_zv(k) * (1.0 + 1.0e-6), zmax), k < 1.0);
  var z: f32;
  var W: f32;
  var eps: f32;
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
    eps = min(etau, max(e0, 0.0) / max(D / Wm, P.rho_floor));
    floored = true;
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
  let rho = max(D / W, P.rho_floor);
  var p = (g - 1.0) * rho * eps;
  if (!(p >= P.p_floor)) { p = P.p_floor; floored = true; }
  let u = select(vec3<f32>(0.0), S * (z / sn), sn > 0.0);
  return SrRecovered(rho, u, p, p / (g - 1.0), floored);
}

// Stage 3 (plans/special-relativity.md 7): cold fast gas. The recovered eps carries an error near
// 1.5e-7 u^2 in single precision (stage 1's table); where eps < SR_ETA u^2, and the cell is not at
// a shock, the pressure comes from the entropy sigma = p / rho^gamma instead, which the fluxes
// carry with D (Flux.ei, hydro/riemann/sr_hlle.wgsl).
const SR_ETA: f32 = 1.0e-3;

fn sr_entropy(rho: f32, p: f32) -> f32 { return p / pow(max(rho, 1.0e-30), sr_gamma()); }

// Whether a recovery's heat is below what single precision resolves.
fn sr_cold(r: SrRecovered) -> bool {
  return r.floored || r.e < SR_ETA * r.rho * sr_dot(r.u, r.u);
}

// Recovery from (D, S) and the entropy: the closure p = sigma rho^gamma in place of eps(z).
// f(z) = z - r / h, h = 1 + gamma / (gamma - 1) sigma rho^(gamma - 1), rho = D / W: h falls as z
// grows and h >= 1, so the root is in [r / h(W = 1), r]. `z0` is a start inside it if it is.
fn sr_recover_entropy(D0: f32, S: vec3<f32>, sigma: f32, z0: f32) -> SrRecovered {
  let g = sr_gamma();
  let k = g / (g - 1.0);
  let D = max(D0, P.rho_floor);
  let sn = sr_len(S);
  let r = sn / D;
  // (Capped at the speed limit, as sr_recover is: a root beyond z_max is held there, the state
  // then rebuilt from the primitives by the caller. Without the cap, emptied gas at the center of
  // a blast reached W = 75.)
  let zmax = sqrt(SR_W_MAX * SR_W_MAX - 1.0);
  var lo = min(r / (1.0 + k * sigma * pow(D, g - 1.0)), zmax);
  var hi = min(r, zmax);
  var z = select(0.5 * (lo + hi), z0, z0 > lo && z0 < hi);
  for (var i = 0; i < SR_ITERS; i++) {
    let W = sqrt(1.0 + z * z);
    let rho = D / W;
    let h = 1.0 + k * sigma * pow(rho, g - 1.0);
    let f = z - r / h;
    if (f > 0.0) { hi = z; } else { lo = z; }
    let dh = -g * sigma * pow(rho, g - 2.0) * D * z / (W * W * W);
    var zn = z - f / (1.0 + r * dh / (h * h));
    if (!(zn >= lo && zn <= hi)) { zn = 0.5 * (lo + hi); }
    z = zn;
  }
  let W = sqrt(1.0 + z * z);
  let rho = max(D / W, P.rho_floor);
  let p = max(sigma * pow(rho, g), P.p_floor);
  let u = select(vec3<f32>(0.0), S * (z / sn), sn > 0.0);
  return SrRecovered(rho, u, p, p / (g - 1.0), z >= zmax * 0.9999);
}

// Stage 4 (plans/special-relativity.md 8): a state the block grid made by interpolation or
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

// A spherical (r, theta) run's rate (plans/special-relativity.md, "Spherical runs"): along r and
// along theta, each axis's fastest wave over that axis's own length (h: dx over it,
// hydro/common.wgsl sph_rate_h); none along the azimuth.
// An axisymmetric (R, z) run: hydro/common.wgsl cyl_dt_terms with the radial axis's fastest
// wave in place of |v_R| + c_s, and the azimuthal speed v_phi = u_phi / W.
fn sr_cyl_dt_terms(rho: f32, u: vec3<f32>, p: f32, rc: f32, dx: f32) -> vec2<f32> {
  let wr = 1.0 + 0.5 / rc;
  let a = sr_speeds(rho, u, p, vec3<f32>(1.0, 0.0, 0.0));
  let vp = u.z / sqrt(1.0 + sr_dot(u, u));
  return vec2<f32>(max(abs(a.x), abs(a.y)) * (wr - 1.0), vp * vp / (rc * dx) * wr);
}
// The radial momentum's geometric source in (R, z): (p + S_phi v_phi) / R, R in cells (rc), from
// the half step's primitives (rho, u, p). The half step's own pressure, not the faces' (the face
// pressure of a relativistic flux is not mom - m v_n): where it is uniform the faces carry exactly
// it, and their weighed difference p / R cancels this to rounding.
fn sr_cyl_src(rho: f32, u: vec3<f32>, p: f32, rc: f32) -> f32 {
  let st = sr_state(rho, u, p);
  let vp = u.z / sqrt(1.0 + sr_dot(u, u));
  return (p + st.S.z * vp) / rc;
}
fn sr_rate_sph(rho: f32, u: vec3<f32>, p: f32, h: vec2<f32>, hp: f32) -> f32 {
  let ar = sr_speeds(rho, u, p, vec3<f32>(1.0, 0.0, 0.0));
  let at = sr_speeds(rho, u, p, vec3<f32>(0.0, 1.0, 0.0));
  var rate = max(abs(ar.x), abs(ar.y)) * h.x + max(abs(at.x), abs(at.y)) * h.y;
  // (3D: and along phi, over the phi length hp; plans/spherical-3d.md.)
  if (hp > 0.0) {
    let ap = sr_speeds(rho, u, p, vec3<f32>(0.0, 0.0, 1.0));
    rate += max(abs(ap.x), abs(ap.y)) * hp;
  }
  return rate;
}
