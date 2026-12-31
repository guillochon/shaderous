// Each column's vertical motion a step on (src/reference/rise.ts solve): a layer thicker than in balance pushes the surfaces around it
// less than the air's weight does. Sound crosses a layer in less than a step, so the new speeds are solved for together.
#include "sphere/air/common.wgsl"
#include "sphere/air/rise.wgsl"
@group(0) @binding(1) var<storage, read> U: array<vec4<f32>>;
@group(0) @binding(2) var<storage, read> HEAT: array<f32>;
@group(0) @binding(3) var<storage, read> TOPS: array<f32>;
@group(0) @binding(4) var<storage, read> STD: array<Std>;
@group(0) @binding(5) var<storage, read> PHI: array<vec2<f32>>;
@group(0) @binding(6) var<storage, read_write> RISE: array<vec4<f32>>;
@group(0) @binding(7) var<storage, read> CLOCK: array<f32>;
@group(0) @binding(8) var<storage, read_write> MOVED: array<vec4<f32>>;

// The carried speed of layer k's top, and zeta there were nothing else to act on it.
fn carried(c: u32, k: u32, t: f32) -> vec2<f32> {
  if (k >= A.layers) { return vec2<f32>(0.0); }
  let q = k * A.cells + c;
  var m = U[q].x;
  var x = MOVED[q].xy;
  if (k > 0u) {
    m += U[q - A.cells].x;
    x += MOVED[q - A.cells].zw;
  }
  let s = RISE[q].xw + 2.0 * x / m;
  return vec2<f32>(s.x, s.y - TOPS[q] + t * s.x);
}

@compute @workgroup_size(256)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
  let c = item(gid);
  if (c >= A.cells) { return; }
  let t = CLOCK[0] * A.rise;
  // (A held step changes nothing, to the bit.)
  if (t == 0.0) { return; }
  let gamma = 1.0 / (1.0 - A.kappa);
  var p = 0.0;
  var e = 0.0;
  var P0 = 0.0;
  var S0 = 0.0;
  var d0 = 0.0;
  var up = 0.0;
  var v = 0.0;
  var here = carried(c, 0u, t);
  for (var k = 0u; k < A.layers; k++) {
    let q = k * A.cells + c;
    let s = STD[k];
    let d = U[q].x;
    let low = carried(c, k + 1u, t);
    p += d - s.d;
    let e1 = s.e * (1.0 + grow(p / s.p, A.kappa));
    let thick = HEAT[q] * (e1 - e);
    let x = max((here.y - low.y) / thick, -0.8);
    let base = pow(s.pi + PHI[q].y, 1.0 / A.kappa);
    let P = base * grow(x, -gamma);
    let S = -gamma * (base + P) * t * RISE_NEW / (thick * (1.0 + x)); // dP for a change of w across the layer
    let r = t * RISE_NEW / (0.5 * (d0 + d));
    let f = r * (P - P0) + (1.0 - RISE_NEW) * t * RISE[q].z;
    let den = 1.0 - r * (S + S0) - r * S0 * up;
    v = (f - r * S0 * v) / den;
    up = r * S / den;
    // (What came to the surface below stays for its turn.)
    RISE[q] = vec4<f32>(here.x, RISE[q].y, v, here.y);
    MOVED[q].x = up;
    here = low;
    e = e1;
    P0 = P;
    S0 = S;
    d0 = d;
  }
  var dw = 0.0;
  for (var j = A.layers; j > 0u; j--) {
    let q = (j - 1u) * A.cells + c;
    let x = RISE[q];
    dw = x.z - MOVED[q].x * dw;
    let z = x.w + t * RISE_NEW * dw;
    RISE[q] = vec4<f32>(x.x + dw, z, 0.0, mix(x.y, z, RISE_NEW));
  }
}
