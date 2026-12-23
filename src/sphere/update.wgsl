// The step (src/reference/shallow.ts update): the fluxes through a cell's sides, with the pressure
// as differences from the cell's own, and the Coriolis force, the heating and the drag at the mean of
// the old and new states. Fluid that heating adds brings no momentum, and fluid that cooling takes
// away goes with its own (Showman & Polvani 2011). Random eddies are a kick at the step's end.
#include "sphere/common.wgsl"
#include "sphere/forcing.wgsl"
@group(0) @binding(1) var<storage, read> U: array<vec4<f32>>;
@group(0) @binding(2) var<storage, read> CLOCK: array<f32>;
@group(0) @binding(3) var<storage, read> GEOM: array<vec4<f32>>;
@group(0) @binding(4) var<storage, read> CELL_SIDE: array<u32>;     // 2 e, plus 1 where the normal points in
@group(0) @binding(5) var<storage, read> NORMAL: array<vec4<f32>>;
@group(0) @binding(6) var<storage, read> FLUX: array<vec4<f32>>;
@group(0) @binding(7) var<storage, read_write> OUT: array<vec4<f32>>;

@group(0) @binding(8) var<storage, read> NBR: array<u32>;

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
  var bed = 0.0;
  if (GROUND) { bed = bitcast<f32>(NBR[6u * G.cells + c]); }
  var sum = vec4<f32>(0.0);
  for (var k = 0u; k < 6u; k++) {
    let j = CELL_SIDE[6u * c + k];
    if (j == NONE) { continue; }
    let n = NORMAL[j >> 1u];
    let s = select(n.w, -n.w, (j & 1u) != 0u);
    // The ground's push, from the depth that still fluid with the cell's surface would have at the side: it is then the
    // difference of the pressures there, and still fluid stays still.
    var p = pc;
    if (GROUND) { p = press(u.x - 0.5 * (bitcast<f32>(NBR[6u * G.cells + NBR[6u * c + k]]) - bed)); }
    sum += s * (FLUX[j >> 1u] - vec4<f32>(0.0, p * n.xyz));
  }
  let geom = GEOM[c];
  let r = geom.xyz;
  let w = -dt * geom.w / G.radius;
  let k = G.omega * r.z * dt;
  let q = 0.5 * dt * G.heat.x;
  var goal = u.x;
  if (q > 0.0) { goal = heating_goal(r, CLOCK[1] + 0.5 * dt, u.x, bed); }
  let next = (u.x + w * sum.x + q * (2.0 * goal - u.x)) / (1.0 + q);
  let h = max(next, max(0.05 * u.x, 1.0e-4));
  let m = 0.5 * dt * G.heat.w + q * max(0.0, 1.0 - goal / u.x);
  let a = 1.0 + m;
  var b = (1.0 - m) * u.yzw + w * sum.yzw - k * cross(r, u.yzw) + dt * u.x * deep_push(r);
  b -= dot(b, r) * r;
  var p = (a * b - k * cross(r, b)) / (a * a + k * k);
  // (A cell that would run dry keeps the wind it had: leastDepth in forcing.ts.)
  if (next < h) { p = h * u.yzw / u.x; }
  if (G.stir.x > 0.0) {
    p += h * sqrt(2.0 * G.stir.x * dt) * eddies(r, u32(CLOCK[3]));
    p -= dot(p, r) * r;
  }
  OUT[c] = vec4<f32>(h, p);
}
