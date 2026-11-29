// Dust (opacity/opacity.ts): P.kap = (kappa0, T0, Tcap, scattering). kappa = kappa0 (T / T0)^2,
// the ice-grain branch of Bell & Lin (1994), held at its value at Tcap above it (where the ice
// evaporates), for both the absorption and the total; scattering adds to the total.
fn dust_kappa(T: f32) -> f32 {
  let t = clamp(T, 0.0, P.kap.z) / P.kap.y;
  return P.kap.x * t * t;
}
fn kappa_planck(rho: f32, T: f32) -> f32 {
  return dust_kappa(T);
}
fn kappa_rosseland(rho: f32, T: f32) -> f32 {
  return dust_kappa(T) + P.kap.w;
}
