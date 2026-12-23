// The cell a direction lies in (src/sphere/grid.ts globeCellAt): the icosahedron's triangle, then which of its four
// children, log2 n times. Requires FIND: { n: vec4<u32>, tri: array<vec4<f32>, 60>, zoom: vec4<f32> }, the 20
// triangles' corners, two triangles to a diamond, and zoom: vec4<f32>, the place that the grid's cells crowd around and
// how many times (1: an even grid).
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

// A point of the even grid drawn toward FIND.zoom's place, and back (src/sphere/grid.ts GlobeZoom).
fn globe_scaled(q: vec3<f32>, F: f32) -> vec3<f32> {
  let C = FIND.zoom.xyz;
  let m = dot(q, C);
  return normalize((1.0 - F + (1.0 + F) * m) * C + 2.0 * sqrt(F) * (q - m * C));
}
fn globe_zoomed(q: vec3<f32>) -> vec3<f32> {
  if (FIND.zoom.w <= 1.0) { return q; }
  return globe_scaled(q, 1.0 / (FIND.zoom.w * FIND.zoom.w));
}
fn globe_unzoomed(q: vec3<f32>) -> vec3<f32> {
  if (FIND.zoom.w <= 1.0) { return q; }
  return globe_scaled(q, FIND.zoom.w * FIND.zoom.w);
}
// How many times smaller the cells at a place are than the even grid's.
fn globe_zoom_at(p: vec3<f32>) -> f32 {
  if (FIND.zoom.w <= 1.0) { return 1.0; }
  let F = FIND.zoom.w * FIND.zoom.w;
  return 2.0 * FIND.zoom.w / (1.0 + F + (1.0 - F) * dot(p, FIND.zoom.xyz));
}
// The place of a point on the page's map, in fractions of it: longitude and latitude on the even grid.
fn globe_map_place(p: vec3<f32>) -> vec2<f32> {
  let q = globe_unzoomed(p);
  return vec2<f32>(atan2(q.y, q.x) / 6.28318530718 + 0.5, asin(clamp(q.z, -1.0, 1.0)) / 3.14159265359 + 0.5);
}

fn globe_find(place: vec3<f32>) -> Found {
  let q = globe_unzoomed(place);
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
  f.a = globe_zoomed(f.a);
  f.b = globe_zoomed(f.b);
  f.c = globe_zoomed(f.c);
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
