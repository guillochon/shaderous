// Ideal gas plus radiation pressure in local thermodynamic equilibrium:
//   p     = R rho T + a T^4 / 3
//   e_int = R rho T / (gamma - 1) + a T^4
// P.eos = (gamma, unused, R, a). Temperature comes from a fixed-count Newton iteration. Where
// the composition varies (species/mixture.ts compSlot), R is scaled by the cell's g_comp.x and gamma is the
// cell's (eos_gamma).
const EOS_HAS_ENERGY = true;
// Where E - KE cannot be trusted, rebuild E from the advected e_int (hydro/dual_energy.wgsl).
const EOS_KEEP_TOTAL = false;

#include "eos/quartic.wgsl"

// The gas's adiabatic index, and gamma - 1. Where the composition varies (species/mixture.ts compSlot) they are
// the cell's: 1 + x / w from its particles x and heat capacity w (species/mixture.ts).
fn eos_gamma() -> f32 {
  if (COMP) { return 1.0 + g_comp.x / g_comp.w; }
  return P.eos.x;
}
fn eos_gm1() -> f32 {
  if (COMP) { return g_comp.x / g_comp.w; }
  return P.eos.x - 1.0;
}

fn eos_R() -> f32 {
  if (COMP) { return P.eos.z * g_comp.x; }
  return P.eos.z;
}

fn eos_pressure(rho: f32, eint: f32) -> f32 {
  let T = eos_quartic(P.eos.w, eos_R() * rho / eos_gm1(), eint);
  let T2 = T * T;
  return eos_R() * rho * T + P.eos.w * T2 * T2 / 3.0;
}
fn eos_sound_speed(rho: f32, p: f32) -> f32 {
  let T = eos_quartic(P.eos.w / 3.0, eos_R() * rho, p);
  let beta = clamp(eos_R() * rho * T / p, 0.0, 1.0);   // gas pressure fraction
  return sqrt(eos_gamma1_gas_rad(beta, eos_gamma()) * p / rho);
}
fn eos_eint_from_p(rho: f32, p: f32) -> f32 {
  let T = eos_quartic(P.eos.w / 3.0, eos_R() * rho, p);
  let T2 = T * T;
  return eos_R() * rho * T / eos_gm1() + P.eos.w * T2 * T2;
}
fn eos_temperature(rho: f32, eint: f32) -> f32 {
  return eos_quartic(P.eos.w, eos_R() * rho / eos_gm1(), eint);
}
fn eos_eint_from_T(rho: f32, T: f32) -> f32 {
  let T2 = T * T;
  return eos_R() * rho * T / eos_gm1() + P.eos.w * T2 * T2;
}

// Least e_int the dual-energy switch accepts (hydro/dual_energy.wgsl): that of the pressure floor.
fn eos_eint_floor(rho: f32) -> f32 {
  return eos_eint_from_p(rho, P.p_floor);
}

// A face state's sound speed and internal energy density (hydro/flux.wgsl): here simply the two
// functions above; a module whose inversions are costly (eos/helmholtz.wgsl) shares the work.
fn eos_face(rho: f32, p: f32) -> vec2<f32> {
  return vec2<f32>(eos_sound_speed(rho, p), eos_eint_from_p(rho, p));
}
// A cell's pressure and sound speed from its internal energy density (hydro/prim.wgsl).
fn eos_prim(rho: f32, eint: f32) -> vec2<f32> {
  let p = eos_pressure(rho, eint);
  return vec2<f32>(p, eos_sound_speed(rho, p));
}

// The view's specific entropy (J/(kg K)) and vapor fraction exist for ANEOS materials alone (eos/aneos.wgsl).
fn eos_entropy_si(rho: f32, eint: f32) -> f32 { return 0.0; }
fn eos_vapor_fraction(rho: f32, eint: f32) -> f32 { return 0.0; }
