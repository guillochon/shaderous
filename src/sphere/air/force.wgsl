// The pressure force half a step on, and the Coriolis force at the mean of the old and new momenta
// (src/reference/atmosphere.ts force).
#include "sphere/air/common.wgsl"
@group(0) @binding(1) var<storage, read> U: array<vec4<f32>>;     // before the step
@group(0) @binding(2) var<storage, read> HALF: array<vec2<f32>>;
@group(0) @binding(3) var<storage, read> PHI: array<vec2<f32>>;
@group(0) @binding(4) var<storage, read> CLOCK: array<f32>;
@group(0) @binding(5) var<storage, read> CELL: array<Cell>;
@group(0) @binding(6) var<storage, read_write> OUT: array<vec4<f32>>;
#include "sphere/air/lean.wgsl"

@compute @workgroup_size(256)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
  let q = item(gid);
  if (q >= A.cells * A.layers) { return; }
  let dt = CLOCK[0];
  // (A held step changes nothing, to the bit.)
  if (dt == 0.0) { return; }
  let c = q % A.cells;
  let off = q - c;
  let x = HALF[q];
  let f0 = PHI[q];
  var g = vec3<f32>(0.0);
  var lean0 = 0.0;
  if (VERTICAL) { lean0 = lean(q); }
  for (var k = 0u; k < 6u; k++) {
    let n = CELL[c].nbr[k];
    if (n == NONE) { continue; }
    let f = PHI[off + n] - f0;
    var push = f.x + 0.5 * (x.y + HALF[off + n].y) * f.y;
    if (VERTICAL) { push += 0.5 * (lean0 + lean(off + n)) * f.x; }
    g += push * vec3<f32>(CELL[c].grad[3u * k], CELL[c].grad[3u * k + 1u], CELL[c].grad[3u * k + 2u]);
  }
  let r = CELL[c].geom.xyz;
  let f = A.omega * r.z * dt;
  let next = OUT[q];
  var b = next.yzw - (dt / A.radius) * x.x * g - f * cross(r, U[q].yzw);
  b -= dot(b, r) * r;
  OUT[q] = vec4<f32>(next.x, (b - f * cross(r, b)) / (1.0 + f * f));
}
