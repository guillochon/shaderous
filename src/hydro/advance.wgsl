// The conservative update of one cell from its net face fluxes, with the first gravity half
// kick, dual-energy synchronization and the tenuous-gas limits.
// Requires P, hydro/flux.wgsl (Net), hydro/dual_energy.wgsl, hydro/fluff.wgsl, g_dx and g_dt set.
#include <refdev>
struct NewState { u1: vec4<f32>, u2: vec4<f32> }

// A gas stored as its deviation from a reference (hydro/ref_on.wgsl): the cell's reference,
// which the update sets before advance. The fluxes are of the whole gas, and the reference does
// not change, so the deviations take them as they are; the half kick, (rho - rho_ref) g, and the
// half-step pressure's deviation come in as they are too.
var<private> g_aref: vec4<f32> = vec4<f32>(0.0);
fn advance_dev(u1: vec4<f32>, u2: vec4<f32>, net: Net, dw: f32, p_half: f32, kick: vec3<f32>, ekick: f32) -> NewState {
  let r = g_aref;
  let dtdx = g_dt / g_dx;
  var rd = u1.x + dtdx * net.m;
  let rho = max(rd + r.x, P.rho_floor);
  if (rd + r.x < P.rho_floor) { rd = rho - r.x; }
  let mom = u1.yzw + kick + dtdx * net.mom;
  let Ed = u2.x + ekick + dtdx * (net.e + dw);
  let pdv = max(p_half + r.y, P.p_floor) * net.vn;
  let eid = u2.y + dtdx * (net.ei + pdv);
  let sc = u2.z + dtdx * net.s;
  let en = dual_energy_dev(rho, 0.5 * dot3(mom, mom) / rho, Ed, eid, r.z);
  return NewState(vec4<f32>(rd, mom), vec4<f32>(en.x, en.y, sc, 0.0));
}

/**
 * The update of one cell (6.5): the conservative step of (D, S, tau) and the scalar, then the
 * recovery, its e stored. A cell held by a floor or the speed limit stores the state its
 * primitives give.
 */
// Stage 3: the cell's entropy and shock flag at the start of the step, which the update sets
// before advance (hydro/update.wgsl).
var<private> g_sr_sigma: f32 = 0.0;
var<private> g_sr_shock: f32 = 0.0;
// (On a metric, gr/metric.wgsl: that of the cell's center is the metric of here, which the
// update's source leaves so.)
fn sr_advance(u1: vec4<f32>, u2: vec4<f32>, dm: f32, dmom: vec3<f32>, de: f32, ds: f32, dsig: f32) -> NewState {
  let D = u1.x + dm;
  var S = u1.yzw + dmom;
  let tau = u2.x + de;
  let sc = u2.z + ds;
  // With a metric that evolves (a star, gr/coupled.ts): no gas has more momentum than
  // |S|^2 = tau (tau + 2 D) (its energy without heat, as the slices' observers count them).
  // A thin cell beside a dense one can be handed more by the errors of the dense one's
  // fluxes, and the recovery below, where the gas is cold, takes its speed from the momentum
  // alone and rebuilds tau to match: at the speed limit that is 49 D of energy made from
  // nothing, which the next step spreads (a star's air at 0.5 c went to a momentum of 1e3 D
  // in two steps, and the star with it). The momentum is cut to what the energy has. (The
  // margins: tau of slow cold gas is known to 3e-8 D in float32, a speed of 3e-4.)
  if (GR_EVOLVING) {
    let n = gr_normal(max(D, gr_rho_floor()), S, tau);
    let q = max(n.tau, 0.0) / max(n.D, 1.0e-30);
    let rmax = sqrt(q * (q + 2.0));
    let rr = n.sn / max(n.D, 1.0e-30);
    if (rr > 1.01 * rmax + 1.0e-3) { S *= rmax / rr; }
  }
  var r = sr_recover(D, S, tau, u2.y);
  // Cold fast gas away from shocks: the pressure from the entropy carried with D. tau is then
  // rebuilt from the primitives, and the energy is not conserved in this cell.
  // At a shock too, where the gas is cold and the recovery leaves it with less entropy than it
  // carried in: a shock only raises the entropy, so that heat was lost to the energy's errors,
  // which in gas at Mach 20 and more are as large as its heat. (Radiative shocks in
  // sr-jet-breakout-cooling: dense shocked gas cooled to its floor at u ~ 1 fell to T = 1e-13,
  // 1e10 under the floor, and hit the pressure floor; with this, none does.)
  let sig = max((u1.x * g_sr_sigma + dsig) / max(D, P.rho_floor), 0.0);
  if (sr_cold(r) && (g_sr_shock < 0.5 || r.p < sig * pow(max(r.rho, 1.0e-30), sr_gamma()))) {
    r = sr_recover_entropy(D, S, sig, len3(r.u));
    let s = sr_state(r.rho, r.u, r.p);
    return NewState(vec4<f32>(s.D, s.S), vec4<f32>(s.tau, r.e, sc, 0.0));
  }
  if (r.floored) {
    let s = sr_state(r.rho, r.u, r.p);
    // (The scalar keeps its value per unit rest mass.)
    let sv = sc / max(D, P.rho_floor);
    return NewState(vec4<f32>(s.D, s.S), vec4<f32>(s.tau, r.e, sv * s.D, 0.0));
  }
  return NewState(vec4<f32>(D, S), vec4<f32>(tau, r.e, sc, 0.0));
}

// `dw` is the flux-form gravitational work per unit dt/dx; `kick` the momentum of the half
// kick and `ekick` its kinetic energy (with the flux form, only the point masses' and the
// frame's share: gravity/ext.wgsl);
// `p_half` the cell's half-step pressure.
fn advance(u1: vec4<f32>, u2: vec4<f32>, net: Net, dw: f32, p_half: f32, kick: vec3<f32>, ekick: f32) -> NewState {
  if (REF_DEV) { return advance_dev(u1, u2, net, dw, p_half, kick, ekick); }
  let dtdx = g_dt / g_dx;
  // Special relativity: no kicks, no p dV, no dual energy or tenuous-gas limits (the recovery's
  // floors and speed limit take their place).
  if (SR) { return sr_advance(u1, u2, dtdx * net.m, dtdx * net.mom, dtdx * net.e, dtdx * net.s, dtdx * net.ei); }
  let rho = max(u1.x + dtdx * net.m, P.rho_floor);
  let mom = u1.yzw + kick + dtdx * net.mom;
  let E = u2.x + ekick + dtdx * (net.e + dw);
  // Internal energy: advection plus -p div(v), with the half-step pressure and face velocities.
  // (With implicit pressure the work is the correction's: pressure/correct_gas.wgsl.)
  let pdv = select(max(p_half, P.p_floor) * net.vn, 0.0, PSPLIT);
  let eint = u2.y + dtdx * (net.ei + pdv);
  let sc = u2.z + dtdx * net.s;

  g_kphi = swirl_ke(rho, mom);
  var en = dual_energy(rho, 0.5 * dot3(mom, mom) / rho, E, eint);
  // A cell the Jeans floor holds up: the floor is a pressure for the dynamics, not heat. Its
  // pressure does work in the fluxes and in p dV, many times the gas's own heat where the floor is
  // far above it, so an expanding cell lost all its heat in a few steps (to the pressure floor:
  // galaxy-ism's cold disk read 1e-15 in places) and a compressing one gained the floor's work.
  // There the heat follows its own adiabat, e ~ rho^gamma (gamma from the sound speed), and the
  // total is rebuilt from it.
  if (EOS_HAS_ENERGY && P.jeans_floor > 0.0) {
    let rho0 = max(u1.x, P.rho_floor);
    let e0 = max(u2.y, eos_eint_from_p(rho0, P.p_floor));
    let pth = eos_pressure(rho0, e0);
    // (Only where the gas has an adiabat of that form: a positive pressure and heat, and an
    // exponent cs^2 rho / p like a gas's (gamma). Condensed matter near zero pressure (an ANEOS
    // planet's surface, random test seed 32092) has a huge or negative one, and e ~ rho^k went to
    // infinity and NaN in a step; there the energy is updated as any cell's.)
    if (pth > 0.0 && e0 > 0.0 && jeans_pressure(rho0) > pth) {
      let cs = eos_sound_speed(rho0, pth);
      let k = cs * cs * rho0 / pth;
      if (k > 0.0 && k < 10.0) {
        let ei = e0 * pow(rho / rho0, k);
        en = vec2<f32>(0.5 * dot3(mom, mom) / rho + ei, ei);
      }
    }
  }
  var mout = mom;
  let tame = tame_fluff(rho, mom, en.y);
  if (tame.changed) {
    mout = tame.mom;
    en = vec2<f32>(tamed_total(0.5 * dot3(mout, mout) / rho, en.x - 0.5 * dot3(mom, mom) / rho, tame.eint), tame.eint);
  }
  return NewState(vec4<f32>(rho, mout), vec4<f32>(en.x, en.y, sc, 0.0));
}
