// What a surface that moves by s hands across it of what `layer(cell, number)` gives, by parabolas through the layers
// (src/reference/atmosphere.ts handed).
const ZERO = vec4<f32>(0.0);
struct Layer { v: vec4<f32>, d: f32 } // what is handed on, a unit of mass; the mass
// The slope of layer b (number k) from its neighbors, limited.
fn bend(a: Layer, b: Layer, c: Layer, k: i32) -> vec4<f32> {
  if (k <= 0 || k >= i32(A.layers) - 1) { return ZERO; }
  let l = b.v - a.v;
  let r = c.v - b.v;
  let m = (b.d / (a.d + b.d + c.d)) * (((2.0 * a.d + b.d) / (c.d + b.d)) * r + ((b.d + 2.0 * c.d) / (a.d + b.d)) * l);
  return select(ZERO, sign(m) * min(abs(m), 2.0 * min(abs(l), abs(r))), l * r > ZERO);
}
// The value at the surface between layers b (number k) and c.
fn surface(a: Layer, b: Layer, c: Layer, d: Layer, sb: vec4<f32>, sc: vec4<f32>, k: i32) -> vec4<f32> {
  let dv = c.v - b.v;
  let t = b.d / (b.d + c.d);
  if (k < 1 || k > i32(A.layers) - 3) { return b.v + t * dv; }
  let x = (a.d + b.d) / (2.0 * b.d + c.d);
  let y = (d.d + c.d) / (2.0 * c.d + b.d);
  return b.v + t * dv + (2.0 * c.d * t * (x - y) * dv - b.d * x * sc + c.d * y * sb) / (a.d + b.d + c.d + d.d);
}
fn handed(c: u32, i: i32, s: f32) -> vec4<f32> {
  if (s == 0.0) { return ZERO; }
  let K = i32(A.layers);
  let j = select(i - 1, i, s > 0.0);
  let a = layer(c, j - 2);
  let b = layer(c, j - 1);
  let m = layer(c, j);
  let d = layer(c, j + 1);
  let e = layer(c, j + 2);
  let sb = bend(a, b, m, j - 1);
  let sm = bend(b, m, d, j);
  let sd = bend(m, d, e, j + 1);
  var l: vec4<f32>;
  var r: vec4<f32>;
  if (j > 0) { l = surface(a, b, m, d, sb, sm, j - 1); }
  if (j < K - 1) { r = surface(b, m, d, e, sm, sd, j); }
  // (The outermost layers are straight from their one inner surface.)
  if (j == 0) { l = 2.0 * m.v - r; }
  if (j == K - 1) { r = 2.0 * m.v - l; }
  let turn = (r - m.v) * (m.v - l) <= ZERO;
  let D = r - l;
  let C = 6.0 * (m.v - 0.5 * (l + r));
  let l1 = select(l, 3.0 * m.v - 2.0 * r, D * C > D * D);
  let r1 = select(r, 3.0 * m.v - 2.0 * l, D * C < -D * D);
  l = select(l1, m.v, turn);
  r = select(r1, m.v, turn);
  let q = 6.0 * (m.v - 0.5 * (l + r));
  let x = min(abs(s) / m.d, 1.0);
  let y = 1.0 - (2.0 / 3.0) * x;
  return s * select(r - 0.5 * x * (r - l - q * y), l + 0.5 * x * (r - l + q * y), s > 0.0);
}
