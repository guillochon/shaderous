// Each cell's depth and velocity at its sides, half a step on (src/reference/shallow.ts predict):
// quadratics fitted to the neighbors (src/sphere/fit.ts), held within their range, and the
// equations' own rates of change from the fitted slopes.
#include "sphere/common.wgsl"
#include "sphere/forcing.wgsl"
@group(0) @binding(1) var<storage, read> U: array<vec4<f32>>;
@group(0) @binding(2) var<storage, read> CLOCK: array<f32>;
@group(0) @binding(3) var<storage, read> GEOM: array<vec4<f32>>;   // centroid, 1 / area
@group(0) @binding(4) var<storage, read> NBR: array<u32>;
@group(0) @binding(5) var<storage, read> GRAD: array<f32>;         // 18 a cell
@group(0) @binding(6) var<storage, read> FACE: array<f32>;         // 36 a cell
@group(0) @binding(7) var<storage, read_write> SIDE: array<vec4<f32>>; // 6 a cell
@group(0) @binding(8) var<storage, read_write> SLOPE: array<vec4<f32>>; // 3 a cell: (h, v)'s along x, y, z
override LIMIT: bool = true;

@compute @workgroup_size(256)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
  let c = cell_of(gid);
  if (c >= G.cells) { return; }
  let u = U[c];
  let q = vec4<f32>(u.x, u.yzw / u.x);
  // The slopes: s[a] is the derivative of (h, v) along axis a.
  var sx = vec4<f32>(0.0);
  var sy = vec4<f32>(0.0);
  var sz = vec4<f32>(0.0);
  var lo = vec4<f32>(0.0);
  var hi = vec4<f32>(0.0);
  // The values at the six sides, less the cell's own.
  var w0 = vec4<f32>(0.0);
  var w1 = vec4<f32>(0.0);
  var w2 = vec4<f32>(0.0);
  var w3 = vec4<f32>(0.0);
  var w4 = vec4<f32>(0.0);
  var w5 = vec4<f32>(0.0);
  for (var k = 0u; k < 6u; k++) {
    let b = NBR[6u * c + k];
    if (b == NONE) { continue; }
    let ub = U[b];
    let d = vec4<f32>(ub.x, ub.yzw / ub.x) - q;
    lo = min(lo, d);
    hi = max(hi, d);
    let i = 18u * c + 3u * k;
    sx += GRAD[i] * d;
    sy += GRAD[i + 1u] * d;
    sz += GRAD[i + 2u] * d;
    let f = 36u * c + k;
    w0 += FACE[f] * d;
    w1 += FACE[f + 6u] * d;
    w2 += FACE[f + 12u] * d;
    w3 += FACE[f + 18u] * d;
    w4 += FACE[f + 24u] * d;
    w5 += FACE[f + 30u] * d;
  }
  let ratio_hi = hi.x;
  let ratio_lo = lo.x;
  var phi = vec4<f32>(1.0);
  if (LIMIT) {
    // (An overshoot of 1% of the depth, or of the wave speed, is let be: smooth flow is not touched,
    // and rounding does not switch the limiter on and off.)
    let slack = 0.01 * vec4<f32>(q.x, vec3<f32>(sqrt(G.g * q.x)));
    hi += slack;
    lo -= slack;
    let top = max(max(max(w0, w1), max(w2, w3)), max(w4, w5));
    let low = min(min(min(w0, w1), min(w2, w3)), min(w4, w5));
    let tiny = vec4<f32>(1.0e-30);
    phi = min(phi, select(vec4<f32>(1.0), hi / max(top, tiny), top > hi));
    phi = min(phi, select(vec4<f32>(1.0), lo / min(low, -tiny), low < lo));
  }
  // (A neighbor more than twice as deep, or less than half: from there to a ratio of four the fit gives
  // way to the cell's own mean.)
  var keep = 1.0;
  if (LIMIT) { keep = 1.0 - smoothstep(2.0, 4.0, max(1.0 + ratio_hi / q.x, q.x / (q.x + ratio_lo))); }
  phi *= keep;
  let a1 = 1.0 / G.radius;
  sx *= a1;
  sy *= a1;
  sz *= a1;
  let r = GEOM[c].xyz;
  let v = q.yzw;
  let along = v.x * sx + v.y * sy + v.z * sz;
  let div = sx.y + sy.z + sz.w;
  let grad_h = vec3<f32>(sx.x, sy.x, sz.x);
  let half_dt = 0.5 * CLOCK[0];
  var dh = -half_dt * (along.x + q.x * div);
  var dv = -half_dt * (along.yzw + G.g * grad_h + 2.0 * G.omega * r.z * cross(r, v));
  // The heating, the drag and the deep wind's push (update.wgsl).
  var slow = G.heat.w;
  if (G.heat.x > 0.0) {
    let add = G.heat.x * (heating_goal(r, CLOCK[1], q.x) - q.x);
    dh += half_dt * add;
    slow += max(add, 0.0) / q.x;
  }
  dv += half_dt * (deep_push(r) - slow * v);
  dv -= dot(dv, r) * r;
  let base = q + keep * vec4<f32>(dh, dv);
  // (A depth stays above a tenth of the cell's own.)
  let least = vec4<f32>(0.1 * q.x, vec3<f32>(-1.0e30));
  SLOPE[3u * c] = phi * sx;
  SLOPE[3u * c + 1u] = phi * sy;
  SLOPE[3u * c + 2u] = phi * sz;
  let s = 6u * c;
  SIDE[s] = max(base + phi * w0, least);
  SIDE[s + 1u] = max(base + phi * w1, least);
  SIDE[s + 2u] = max(base + phi * w2, least);
  SIDE[s + 3u] = max(base + phi * w3, least);
  SIDE[s + 4u] = max(base + phi * w4, least);
  SIDE[s + 5u] = max(base + phi * w5, least);
}
