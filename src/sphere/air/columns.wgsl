// The sums along each column (src/reference/atmosphere.ts columns): each layer's potential and Pi, less those
// of the standard column. Everything is a departure from that column, so that single precision keeps the
// small differences between neighbors that drive the wind. Needs mass_heat(q).
@group(0) @binding(3) var<storage, read> GROUND: array<f32>;
@group(0) @binding(4) var<storage, read> STD: array<Std>;
@group(0) @binding(5) var<storage, read_write> PHI: array<vec2<f32>>; // potential, Pi
@group(0) @binding(7) var<storage, read_write> TOPS: array<f32>;      // where the air may speed up and down: the potential of each layer's top
@group(0) @binding(6) var<storage, read_write> PS: array<f32>;        // the ground's pressure, less 1

// (1 + x)^kappa - 1, by series, which keeps the digits of a small x.
fn power(x: f32) -> f32 {
  if (abs(x) > 0.3) { return pow(1.0 + x, A.kappa) - 1.0; }
  let s = x / (2.0 + x);
  let q = s * s;
  let y = A.kappa * 2.0 * s * (1.0 + q * (1.0 / 3.0 + q * (0.2 + q * (1.0 / 7.0 + q / 9.0))));
  return y * (1.0 + y * (0.5 + y * (1.0 / 6.0 + y * (1.0 / 24.0 + y / 120.0))));
}

@compute @workgroup_size(256)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
  let c = item(gid);
  if (c >= A.cells) { return; }
  // Down: the pressure and Pi at each layer's bottom, and Pi's mean in it.
  var p0 = 0.0;
  var e0 = 0.0;
  var ps0 = 0.0;
  var es0 = 0.0;
  for (var k = 0u; k < A.layers; k++) {
    let q = k * A.cells + c;
    let s = STD[k];
    let d = mass_heat(q).x;
    let dd = d - s.d;
    let p1 = p0 + dd;
    let e1 = s.e * power(p1 / s.p);
    let top = ps0 * e0 + p0 * es0 + p0 * e0;
    let low = s.p * e1 + p1 * s.e + p1 * e1;
    PHI[q] = vec2<f32>(e1, (low - top - dd * (A.kappa + 1.0) * s.pi) / ((A.kappa + 1.0) * d));
    p0 = p1;
    e0 = e1;
    ps0 = s.p;
    es0 = s.e;
  }
  PS[c] = p0;
  // Up: the potential.
  var f = GROUND[c];
  for (var j = A.layers; j > 0u; j--) {
    let k = j - 1u;
    let q = k * A.cells + c;
    let s = STD[k];
    let h = mass_heat(q).y;
    let x = PHI[q];
    var above = vec2<f32>(0.0);
    if (k > 0u) { above = vec2<f32>(PHI[q - A.cells].x, STD[k - 1u].e); }
    let dh = h - s.h;
    PHI[q] = vec2<f32>(f + dh * (s.e - s.pi) + h * (x.x - x.y), x.y);
    f += dh * (s.e - above.y) + h * (x.x - above.x);
    if (VERTICAL) { TOPS[q] = f; }
  }
}
