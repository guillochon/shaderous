// What the vertical motion adds to the layers' potential and Pi, and each layer's dp'/dpi (src/reference/rise.ts stand). Needs
// mass_heat(q), rise_zeta(q), load(q), the share of cloud and drops in the air, and NOW: whether the state is the step's start.
#include "sphere/air/rise.wgsl"
@group(0) @binding(3) var<storage, read> TOPS: array<f32>;
@group(0) @binding(4) var<storage, read> STD: array<Std>;
@group(0) @binding(5) var<storage, read_write> PHI: array<vec2<f32>>; // and what lean.wgsl reads after the layers' own
@group(0) @binding(6) var<storage, read_write> RISE: array<vec4<f32>>;

fn put(first: u32, q: u32, x: f32) {
  let i = first + (q >> 1u);
  if ((q & 1u) == 0u) { PHI[i].x = x; } else { PHI[i].y = x; }
}

@compute @workgroup_size(256)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
  let c = item(gid);
  if (c >= A.cells) { return; }
  let gamma = 1.0 / (1.0 - A.kappa);
  var p = 0.0; // the pressure at the layer's bottom, less the standard column's
  var e = 0.0;
  var above = 0.0;
  var d0 = 0.0;
  var a0 = 0.0;
  var l0 = 0.0;
  let n = A.cells * A.layers;
  for (var k = 0u; k < A.layers; k++) {
    let q = k * A.cells + c;
    let s = STD[k];
    let m = mass_heat(q);
    p += m.x - s.d;
    let e1 = s.e * (1.0 + grow(p / s.p, A.kappa));
    let x = PHI[q];
    let mid = s.pi + x.y;
    let z = rise_zeta(q);
    var low = 0.0;
    if (k + 1u < A.layers) { low = rise_zeta(q + A.cells); }
    let r = (z - low) / (m.y * (e1 - e));
    let more = pow(mid, 1.0 / A.kappa) * grow(r, -gamma);
    let a = (more - above) / (0.5 * (d0 + m.x));
    // (The share of the upper surface: src/reference/rise.ts upper.)
    let share = A.kappa * gamma * mid * (1.0 - pow(mid / e1, 1.0 / A.kappa - 1.0)) / (e1 - e);
    PHI[q] = x + vec2<f32>(low + share * (z - low), mid * grow(r, -A.kappa * gamma));
    if (NOW) {
      let u = RISE[q];
      // What the layers carry weighs on the surface between them. The solve takes this share of the old acceleration, and all of that weight.
      let l = m.x * load(q);
      RISE[q] = vec4<f32>(u.xy, a - (l0 + l) / (d0 + m.x) / (1.0 - RISE_NEW), TOPS[q] + z);
      l0 = l;
      var w = u.x;
      if (k + 1u < A.layers) { w += RISE[q + A.cells].x; }
      put(n + ((n + 1u) >> 1u), q, 0.5 * w);
    }
    if (k > 0u) { put(n, q - A.cells, 0.5 * (a0 + a)); }
    above = more;
    d0 = m.x;
    a0 = a;
    e = e1;
  }
  put(n, n - A.cells + c, a0);
}
