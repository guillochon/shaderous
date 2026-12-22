// The cell a direction lies in (src/sphere/grid.ts globeCellAt): the icosahedron's triangle, then which of its four
// children, log2 n times. Requires FIND: { n: vec4<u32>, tri: array<vec4<f32>, 60> }, the 20
// triangles' corners, two triangles to a diamond.
struct Found {
  a: vec3<f32>,
  b: vec3<f32>,
  c: vec3<f32>,
  // The corners' places in the diamond d.
  ia: vec2<i32>,
  ib: vec2<i32>,
  ic: vec2<i32>,
  d: i32,
}

fn globe_find(q: vec3<f32>) -> Found {
  var best = -1.0e30;
  var t = 0u;
  for (var i = 0u; i < 20u; i++) {
    let s = dot(q, FIND.tri[3u * i].xyz + FIND.tri[3u * i + 1u].xyz + FIND.tri[3u * i + 2u].xyz);
    if (s > best) {
      best = s;
      t = i;
    }
  }
  let n = i32(FIND.n.x);
  var f = Found(FIND.tri[3u * t].xyz, FIND.tri[3u * t + 1u].xyz, FIND.tri[3u * t + 2u].xyz, vec2<i32>(0), vec2<i32>(n, 0), vec2<i32>(0, n), i32(t / 2u));
  if ((t & 1u) != 0u) {
    f.ia = vec2<i32>(n, n);
    f.ib = vec2<i32>(0, n);
    f.ic = vec2<i32>(n, 0);
  }
  for (var h = n; h > 1; h /= 2) {
    let ab = normalize(f.a + f.b);
    let bc = normalize(f.b + f.c);
    let ca = normalize(f.c + f.a);
    let iab = (f.ia + f.ib) / 2;
    let ibc = (f.ib + f.ic) / 2;
    let ica = (f.ic + f.ia) / 2;
    if (dot(cross(ab, ca), q) > 0.0) {
      f.b = ab; f.c = ca; f.ib = iab; f.ic = ica;
    } else if (dot(cross(bc, ab), q) > 0.0) {
      f.a = ab; f.c = bc; f.ia = iab; f.ic = ibc;
    } else if (dot(cross(ca, bc), q) > 0.0) {
      f.a = ca; f.b = bc; f.ia = ica; f.ib = ibc;
    } else {
      f.a = ab; f.b = bc; f.c = ca; f.ia = iab; f.ib = ibc; f.ic = ica;
    }
  }
  return f;
}

fn globe_own(n: i32, d: i32, i: i32, j: i32) -> u32 { return u32(d * n * n + (i - 1) * n + j); }
// The cell of a diamond's point (src/sphere/grid.ts globeCell).
fn globe_cell(d: i32, p: vec2<i32>) -> u32 {
  let n = i32(FIND.n.x);
  if (p.x >= 1 && p.y < n) { return globe_own(n, d, p.x, p.y); }
  let k = d % 5;
  let e = (k + 1) % 5;
  let pole = u32(10 * n * n);
  if (d < 5) {
    if (p.x == 0) {
      if (p.y == 0) { return pole; }
      return globe_own(n, e, p.y, 0);
    }
    return globe_own(n, 5 + k, p.x, 0);
  }
  if (p.x == 0) {
    if (p.y < n) { return globe_own(n, e, n, p.y); }
    return globe_own(n, 5 + e, n, 0);
  }
  if (p.x < n) { return globe_own(n, 5 + e, n, p.x); }
  return pole + 1u;
}
