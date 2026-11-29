// Optically thin cooling and heating of a galaxy's interstellar medium, from cold neutral gas to
// hot coronal gas (plans/hybrid-particles.md G6.1; float64 mirror: src/cooling/cooling.ts):
//   de/dt = Gamma n (1 - n L(T_K)),   L = Lambda / Gamma,   Gamma = 2e-26 erg/s (photoelectric heating)
// with n the hydrogen density in cm^-3 and Lambda(T_K) in erg cm^3 / s:
//   below 8000 K  Koyama & Inutsuka (2002), as the interstellar module (cooling/ism.wgsl) has it;
//   above         the lesser of that and Rosen & Bregman's (1995) power laws for collisional
//                 cooling: 4.624e-36 T^2.867 to 1e5 K, 1.78e-18 T^-0.65 to 4e7 K, 3.2217e-27 T^0.5
//                 (bremsstrahlung) above; the two cross near 9000 K, where Koyama & Inutsuka's
//                 Lyman-alpha exponential would otherwise climb without bound.
// P.cool = (Gamma in code units per unit n, kelvin per code unit of temperature, n per code unit of
// density, temperature floor in code units). One mean molecular weight throughout (the setup's
// composition): hot gas's temperature in kelvin is then overstated by its ratio to the ionized one.
const COOLING = true;

fn gal_lambda(tk: f32) -> f32 {
  let ki = 1.0e7 * exp(-118400.0 / (tk + 1000.0)) + 0.014 * sqrt(tk) * exp(-92.0 / tk);
  if (tk <= 8000.0) { return ki; }
  var rb: f32;
  if (tk <= 1.0e5) { rb = 2.312e-10 * pow(tk, 2.867); }
  else if (tk <= 4.0e7) { rb = 8.9e7 * pow(tk, -0.65); }
  else { rb = 0.161085 * sqrt(tk); }
  return min(ki, rb);
}

fn cool_rate(rho: f32, T: f32) -> f32 {
  let n = rho * P.cool.z;
  var lam = 0.0;
  if (T > P.cool.w && T > 0.0) { lam = gal_lambda(T * P.cool.y); }
  return P.cool.x * n * (1.0 - n * lam);
}
