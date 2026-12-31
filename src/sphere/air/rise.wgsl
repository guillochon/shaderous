// The vertical motion of the air that is not in hydrostatic balance (src/reference/rise.ts is the same on the CPU): what its
// passes share. At the top surface of each layer: the speed up, w; zeta, the surface's potential less the one in balance; the acceleration
// g dp'/dpi, less g (and less the weight of cloud and drops, times what the solve then takes off); and the potential, less the standard column's (or, after the solve, zeta within the step).
const RISE_NEW = 0.6;
// (1 + x)^a - 1, which keeps the digits of a small x.
fn grow(x: f32, a: f32) -> f32 {
  if (abs(x) > 0.3) { return pow(max(1.0 + x, 0.01), a) - 1.0; }
  let s = x / (2.0 + x);
  let q = s * s;
  let y = a * 2.0 * s * (1.0 + q * (1.0 / 3.0 + q * (0.2 + q * (1.0 / 7.0 + q / 9.0))));
  return y * (1.0 + y * (0.5 + y * (1.0 / 6.0 + y * (1.0 / 24.0 + y / 120.0))));
}
