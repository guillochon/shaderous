// Root of A T^4 + B T = C for A >= 0, B > 0, C >= 0: the temperature of gas plus radiation.
// The start is the smaller of the two one-term solutions, which is an upper bound on the root;
// Newton then descends monotonically. Mirrored by quartic() in src/eos/eos.ts.
//
// Solved for u = A^(1/4) T, the root of u^4 + (B / A^(1/4)) u = C, and T = u / A^(1/4): the same
// iteration in exact arithmetic, but the terms stay in float32's normal range. Taken in T, T^4
// and C / A fall below it (1.2e-38) where a is large in code units and T small, as in a
// cosmological box (a = 1.5e35, T ~ 1e-10, where radiation already outweighs the gas): the GPU
// lost them to subnormals, a temperature between 3e-11 and 4e-10 came back up to 2000 times too
// high and its pressure up to 1e13 times, and the Zel'dovich pancake's center blew up (#24).
fn eos_quartic(A: f32, B: f32, C: f32) -> f32 {
  if (A <= 0.0) { return C / B; }
  let q = sqrt(sqrt(A));
  let b = B / q;
  var u = min(C / b, sqrt(sqrt(C)));
  for (var i = 0; i < 8; i++) {
    let u3 = u * u * u;
    u = (3.0 * u3 * u + C) / (4.0 * u3 + b);
  }
  return u / q;
}

// A T^4, formed as (A^(1/4) T)^4 so that no factor leaves float32's normal range (eos_quartic).
fn eos_rad4(A: f32, T: f32) -> f32 {
  let u = sqrt(sqrt(A)) * T;
  let u2 = u * u;
  return u2 * u2;
}

// Adiabatic index Gamma_1 of ideal gas plus radiation, from the gas share beta of the pressure
// (gamma is the gas's own). Between gamma (no radiation) and 4/3 (radiation only).
fn eos_gamma1_gas_rad(beta: f32, gamma: f32) -> f32 {
  let g1 = gamma - 1.0;
  let k = 4.0 - 3.0 * beta;
  return beta + k * k * g1 / (beta + 12.0 * g1 * (1.0 - beta));
}
