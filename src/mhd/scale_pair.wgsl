// Comoving coordinates (docs/numerics.md section 22): the field the state holds is b = B_c / sqrt(a)
// with B_c = a^2 B, the field whose magnetic pressure b^2 / 2 is a comoving pressure like the
// gas's. The expansion drag, split around the step as the gas's is (gravity/frame_cosmo.wgsl),
// takes b as a^(-1/2) and b^2 / 2 in the total energy as 1/a: over an interval from a_from to
// a_to every face is multiplied by r = sqrt(a_from / a_to) and a cell's E gains
// (b^2 / 2)(r^2 - 1). Every face by the same factor, so the divergence stays what it was if the
// product is exact: the pair (b, c) is multiplied error-free (Dekker's product, through opaque()
// as two_sum is: fma() may be a rounded multiply and add).
fn split_f32(a: f32) -> vec2<f32> {
  let c = opaque(4097.0 * a);
  let hi = opaque(c - opaque(c - a));
  return vec2<f32>(hi, opaque(a - hi));
}
fn two_prod(a: f32, b: f32) -> vec2<f32> {
  let p = opaque(a * b);
  let sa = split_f32(a);
  let sb = split_f32(b);
  let e1 = opaque(opaque(sa.x * sb.x) - p);
  let e2 = opaque(e1 + opaque(sa.x * sb.y));
  let e3 = opaque(e2 + opaque(sa.y * sb.x));
  return vec2<f32>(p, opaque(e3 + opaque(sa.y * sb.y)));
}
fn scale_pair(b: f32, c: f32, r: f32) -> vec2<f32> {
  let pr = two_prod(b, r);
  let lo = pr.y + c * r;
  let hi = opaque(pr.x + lo);
  return vec2<f32>(hi, lo - opaque(hi - pr.x));
}
// The drag's factors on the field: from the start of the step to its middle (both stages), and from
// the middle to the end (stage 2, after the update). 1 without expansion.
fn cosmo_b_open() -> f32 {
  return select(1.0, sqrt(clock.a / clock.ah), cosmo_on());
}
fn cosmo_b_close() -> f32 {
  return select(1.0, sqrt(clock.ah / clock.a1), cosmo_on());
}
