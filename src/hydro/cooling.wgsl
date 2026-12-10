// Optically thin cooling and heating, applied to a cell's internal energy at the end of its
// update, at fixed density. Requires P, the equation of state, <cooling> and hydro/advance.wgsl
// (NewState). Float64 mirror: integrateCooling() in src/cooling/cooling.ts.
//
// The rate can be stiff: where the cooling time is far below the timestep an explicit step
// would overshoot. So the step is split into up to COOL_SUBSTEPS second-order (Heun) substeps,
// none changing the energy by more than a tenth. If the rate changes sign across a substep, the
// gas reaches thermal balance within it: the energy goes to the balance point instead (by the
// secant through the two rates, refined by the substeps that are left). A cell whose cooling
// time is so short that the substeps do not cover the step stops there, having lost at most
// 70% of its energy, and carries on in the next step; the timestep is never shortened for
// cooling.
const COOL_SUBSTEPS = 12;

// Comoving coordinates (src/cosmo.ts): the state's densities are comoving, a^3 times the proper
// ones (cosmo_a3, hydro/common.wgsl), and a cooling function's rate is per unit proper volume at
// the proper density: the comoving rate is a^3 times it. The temperature comes from the
// equation of state, whose comoving wrappers (src/eos/eos.ts) convert likewise.
fn cool_edot(rho: f32, eint: f32) -> f32 {
  let T = eos_temperature(rho, eint);
  let s = cosmo_a3();
  if (s == 1.0) { return cool_rate(rho, T); }
  return s * cool_rate(rho / s, T);
}

fn apply_cooling(st: NewState, dt: f32) -> NewState {
  if (!COOLING || !EOS_HAS_ENERGY) { return st; }
  if (SR) { return sr_cooling(st, dt); }
  let e0 = st.u2.y;
  let e = cool_integrate(st.u1.x, e0, dt);
  if (!(e == e)) { return st; }
  return NewState(st.u1, vec4<f32>(st.u2.x + (e - e0), e, st.u2.zw));
}

// Special relativity (docs/numerics.md section 29): the gas cools in its own frame, its
// proper internal energy e at fixed proper density over the proper time dt / W, losing dq = e' - e
// per unit proper volume. Radiated isotropically there, the loss takes 4-momentum dq u^mu per unit
// proper volume, of which the lab frame's (whose volume is 1 / W of it) holds W dq u^mu: tau gains
// W^2 dq and S gains W u dq, D none. The primitives then come from the recovery, started from e'.
// On a metric (the cell's, which the caller has made that of here: gr/metric.wgsl) the proper
// time is dt / u^t and a unit of coordinate volume and time is one of proper volume and time
// (sqrt(-g) = 1), so the stored state T^t_mu gains u^t u_mu dq: S_i gains u^t u_i dq and
// E = -T^t_t - D gains u^t (-u_t) dq.
fn sr_cooling(st: NewState, dt: f32) -> NewState {
  let w = sr_prim(st.u1, st.u2);
  var W = sqrt(1.0 + dot(w.u, w.u));
  var ul = w.u;
  var en = W;
  if (GR) {
    let k = gr_kin(w.u);
    W = k.ut;
    ul = k.ul;
    en = k.en;
  }
  let e1 = cool_integrate(w.rho, w.e, dt / W);
  if (!(e1 == e1)) { return st; }
  let dq = e1 - w.e;
  if (dq == 0.0) { return st; }
  let S = st.u1.yzw + W * ul * dq;
  let tau = st.u2.x + W * en * dq;
  let r = sr_recover(st.u1.x, S, tau, e1);
  // Cold fast gas (eps below SR_ETA u^2, as the update's entropy path has it): its heat is a
  // difference of tau and |S| far below their rounding, and recovered from them it came out at
  // the pressure floor (fast ejecta of sr-jet-breakout-cooling at T = 1e-13, under a cooling
  // floor of 1e-3). It keeps its velocity and takes the cooled e; the momentum this leaves out,
  // of order e / rho of S's change, is below what the state resolves anyway.
  if (r.floored || e1 < SR_ETA * w.rho * dot(w.u, w.u)) {
    // (The cooled state at the cell's own velocity.)
    let s = sr_state(w.rho, w.u, (sr_gamma() - 1.0) * e1);
    return NewState(vec4<f32>(s.D, s.S), vec4<f32>(s.tau, e1, st.u2.zw));
  }
  return NewState(vec4<f32>(st.u1.x, S), vec4<f32>(tau, r.e, st.u2.zw));
}

// The internal energy (per unit volume) of gas at density rho after cooling for dt.
fn cool_integrate(rho: f32, e0: f32, dt: f32) -> f32 {
  // Never below the pressure floor, nor (by cooling) below the temperature floor.
  let emin = eos_eint_from_p(rho, P.p_floor);
  let efloor = max(emin, eos_eint_from_T(rho, P.cool.w));
  var e = e0;
  var left = dt;
  for (var i = 0; i < COOL_SUBSTEPS; i++) {
    if (left <= 0.0) { break; }
    let k1 = cool_edot(rho, e);
    if (k1 == 0.0) { break; }
    let h = min(left, 0.1 * e / abs(k1));
    let e1 = max(e + h * k1, emin);
    let k2 = cool_edot(rho, e1);
    if (k1 * k2 < 0.0) {
      e += (e1 - e) * k1 / (k1 - k2);
      continue;
    }
    var en = e + 0.5 * h * (k1 + k2);
    if (en < e) { en = max(en, min(e, efloor)); }
    e = max(en, emin);
    left -= h;
  }
  return e;
}
