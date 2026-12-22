// The dye that the layer carries, a share of its fluid: at each cell's sides, half a step on, as
// the depth and the wind are (predict.wgsl), held within the neighbors' range.
#include "sphere/common.wgsl"
@group(0) @binding(1) var<storage, read> U: array<vec4<f32>>;
@group(0) @binding(2) var<storage, read> CLOCK: array<f32>;
@group(0) @binding(3) var<storage, read> NBR: array<u32>;
@group(0) @binding(4) var<storage, read> GRAD: array<f32>;
@group(0) @binding(5) var<storage, read> FACE: array<f32>;
@group(0) @binding(6) var<storage, read> DYE: array<f32>;
@group(0) @binding(7) var<storage, read_write> DSIDE: array<f32>; // 6 a cell

@compute @workgroup_size(256)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
  let c = cell_of(gid);
  if (c >= G.cells) { return; }
  let q = DYE[c];
  var s = vec3<f32>(0.0);
  var lo = 0.0;
  var hi = 0.0;
  var a = vec3<f32>(0.0);
  var b = vec3<f32>(0.0);
  for (var k = 0u; k < 6u; k++) {
    let nb = NBR[6u * c + k];
    if (nb == NONE) { continue; }
    let d = DYE[nb] - q;
    lo = min(lo, d);
    hi = max(hi, d);
    let i = 18u * c + 3u * k;
    s += d * vec3<f32>(GRAD[i], GRAD[i + 1u], GRAD[i + 2u]);
    let f = 36u * c + k;
    a += d * vec3<f32>(FACE[f], FACE[f + 6u], FACE[f + 12u]);
    b += d * vec3<f32>(FACE[f + 18u], FACE[f + 24u], FACE[f + 30u]);
  }
  let top = max(max(max(a.x, a.y), a.z), max(max(b.x, b.y), b.z));
  let low = min(min(min(a.x, a.y), a.z), min(min(b.x, b.y), b.z));
  var phi = 1.0;
  if (top > hi) { phi = min(phi, hi / max(top, 1.0e-30)); }
  if (low < lo) { phi = min(phi, lo / min(low, -1.0e-30)); }
  let u = U[c];
  let base = q - 0.5 * CLOCK[0] * phi * dot(u.yzw / u.x, s) / G.radius;
  let o = 6u * c;
  let l3 = vec3<f32>(q + lo);
  let h3 = vec3<f32>(q + hi);
  a = clamp(vec3<f32>(base) + phi * a, l3, h3);
  b = clamp(vec3<f32>(base) + phi * b, l3, h3);
  DSIDE[o] = a.x;
  DSIDE[o + 1u] = a.y;
  DSIDE[o + 2u] = a.z;
  DSIDE[o + 3u] = b.x;
  DSIDE[o + 4u] = b.y;
  DSIDE[o + 5u] = b.z;
}
