// The step (src/reference/shallow.ts update): the fluxes through a cell's sides, with the pressure
// as differences from the cell's own, and the Coriolis force at the mean of the old and new momenta.
#include "sphere/common.wgsl"
@group(0) @binding(1) var<storage, read> U: array<vec4<f32>>;
@group(0) @binding(2) var<storage, read> CLOCK: array<f32>;
@group(0) @binding(3) var<storage, read> GEOM: array<vec4<f32>>;
@group(0) @binding(4) var<storage, read> CELL_SIDE: array<u32>;     // 2 e, plus 1 where the normal points in
@group(0) @binding(5) var<storage, read> NORMAL: array<vec4<f32>>;
@group(0) @binding(6) var<storage, read> FLUX: array<vec4<f32>>;
@group(0) @binding(7) var<storage, read_write> OUT: array<vec4<f32>>;

@compute @workgroup_size(256)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
  let c = cell_of(gid);
  if (c >= G.cells) { return; }
  let u = U[c];
  let dt = CLOCK[0];
  // (A held step changes nothing, to the bit.)
  if (dt == 0.0) {
    OUT[c] = u;
    return;
  }
  let pc = press(u.x);
  var sum = vec4<f32>(0.0);
  for (var k = 0u; k < 6u; k++) {
    let j = CELL_SIDE[6u * c + k];
    if (j == NONE) { continue; }
    let n = NORMAL[j >> 1u];
    let s = select(n.w, -n.w, (j & 1u) != 0u);
    sum += s * (FLUX[j >> 1u] - vec4<f32>(0.0, pc * n.xyz));
  }
  let geom = GEOM[c];
  let r = geom.xyz;
  let w = -dt * geom.w / G.radius;
  let k = G.omega * r.z * dt;
  var b = u.yzw + w * sum.yzw - k * cross(r, u.yzw);
  b -= dot(b, r) * r;
  OUT[c] = vec4<f32>(u.x + w * sum.x, (b - k * cross(r, b)) / (1.0 + k * k));
}
