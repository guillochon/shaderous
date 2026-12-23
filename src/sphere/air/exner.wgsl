// Pi = p^kappa, its mean over the mass of a layer of d under the pressure p.
fn mean_exner(p: f32, d: f32) -> f32 {
  let x = d / p;
  // (A thin layer far down: from the middle, whose error goes as x^2, where the difference of two powers loses digits.)
  if (p > 0.0 && x < 0.02) {
    let y = x / (1.0 + 0.5 * x);
    return pow(p + 0.5 * d, A.kappa) * (1.0 + A.kappa * (A.kappa - 1.0) * y * y / 24.0);
  }
  let a = select(0.0, pow(max(p, 1.0e-30), A.kappa + 1.0), p > 0.0);
  return (pow(p + d, A.kappa + 1.0) - a) / ((A.kappa + 1.0) * d);
}
