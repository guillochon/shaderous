// The speed up and zeta on the standard surfaces, from which the layers' have drifted, by cubics held between the two values
// around each (src/reference/rise.ts handOver). Each column in place, from the top.
#include "sphere/air/common.wgsl"
@group(0) @binding(1) var<storage, read> U: array<vec4<f32>>;
@group(0) @binding(2) var<storage, read> SHIFT: array<vec2<f32>>;
@group(0) @binding(3) var<storage, read_write> RISE: array<vec4<f32>>;

fn at(c: u32, k: u32) -> vec2<f32> {
  if (k >= A.layers) { return vec2<f32>(0.0); }
  return RISE[k * A.cells + c].xy;
}
fn mass(c: u32, k: u32) -> f32 { return U[min(k, A.layers - 1u) * A.cells + c].x; }

@compute @workgroup_size(256)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
  let c = item(gid);
  if (c >= A.cells) { return; }
  let K = A.layers;
  // The old values at points i - 2 to i + 2, and the masses between them.
  var a = vec2<f32>(0.0);
  var b = at(c, 0u);
  var m = at(c, 1u);
  var n = at(c, 2u);
  var da = 0.0;
  var db = mass(c, 0u);
  var dm = mass(c, 1u);
  for (var i = 1u; i < K; i++) {
    let o = at(c, i + 2u);
    let dn = mass(c, i + 1u);
    let q = i * A.cells + c;
    let s = SHIFT[q].x;
    if (s != 0.0) {
      let down = s > 0.0;
      // Between points j and j + 1, y below the first.
      let j = select(i - 1u, i, down);
      let y = select(s + db, s, down);
      let l = select(b, m, down);
      let r = select(m, n, down);
      let x0 = -select(da, db, down);
      let x2 = select(db, dm, down);
      var v = l + (r - l) * (y / x2);
      if (j >= 1u && j <= K - 2u) {
        let x3 = x2 + select(dm, dn, down);
        let before = select(a, b, down);
        let after = select(n, o, down);
        v = before * (y * (y - x2) * (y - x3) / (x0 * (x0 - x2) * (x0 - x3)))
          + l * ((y - x0) * (y - x2) * (y - x3) / (-x0 * x2 * x3))
          + r * ((y - x0) * y * (y - x3) / ((x2 - x0) * x2 * (x2 - x3)))
          + after * ((y - x0) * y * (y - x2) / ((x3 - x0) * x3 * (x3 - x2)));
        v = clamp(v, min(l, r), max(l, r));
      }
      RISE[q] = vec4<f32>(v, RISE[q].zw);
    }
    a = b;
    b = m;
    m = n;
    n = o;
    da = db;
    db = dm;
    dm = dn;
  }
}
