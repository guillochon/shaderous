// The run's totals, 256 cells to an invocation: mass, kinetic and potential energy, angular momentum
// about the axis, enstrophy, the sum of the squared Froude number; then the largest of -h, h, the wind, the
// Froude number, and of plus and minus the wind east, the wind north, the vorticity, the divergence and the potential vorticity.
#include "sphere/common.wgsl"
@group(0) @binding(1) var<storage, read> U: array<vec4<f32>>;
@group(0) @binding(3) var<storage, read> GEOM: array<vec4<f32>>;
@group(0) @binding(4) var<storage, read> NBR: array<u32>;
@group(0) @binding(5) var<storage, read> GRAD: array<f32>;
@group(0) @binding(6) var<storage, read_write> DIAG: array<f32>;
#include "sphere/slopes.wgsl"
const REC = 20u;

@compute @workgroup_size(16)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
  let first = gid.x * 256u;
  if (first >= G.cells) { return; }
  var s0 = vec4<f32>(0.0);
  var s1 = vec2<f32>(0.0);
  var m0 = vec4<f32>(-1.0e30);
  var m1 = vec4<f32>(-1.0e30);
  var m2 = vec4<f32>(-1.0e30);
  var m3 = vec2<f32>(-1.0e30);
  for (var c = first; c < min(first + 256u, G.cells); c++) {
    let u = U[c];
    let r = GEOM[c].xyz;
    let a = G.radius * G.radius / GEOM[c].w;
    let v = u.yzw / u.x;
    let q = curl_div(c);
    let abs_vort = q.x + 2.0 * G.omega * r.z;
    let axis = r.x * u.z - r.y * u.y;
    var bed = 0.0;
    if (GROUND) { bed = bitcast<f32>(NBR[6u * G.cells + c]); }
    let speed = length(v);
    let fr = speed / sqrt(G.g * u.x);
    s0 += a * vec4<f32>(u.x, 0.5 * dot(u.yzw, v), G.g * u.x * (0.5 * u.x + bed), G.radius * (axis + u.x * G.omega * G.radius * dot(r.xy, r.xy)));
    s1 += a * vec2<f32>(0.5 * abs_vort * abs_vort / u.x, fr * fr);
    let rc = max(length(r.xy), 1.0e-6);
    let east = axis / (rc * u.x);
    let north = v.z / rc;
    let pv = abs_vort / u.x;
    m0 = max(m0, vec4<f32>(-u.x, u.x, speed, fr));
    m1 = max(m1, vec4<f32>(-east, east, -north, north));
    m2 = max(m2, vec4<f32>(-q.x, q.x, -q.y, q.y));
    m3 = max(m3, vec2<f32>(-pv, pv));
  }
  let o = REC * gid.x;
  DIAG[o] = s0.x; DIAG[o + 1u] = s0.y; DIAG[o + 2u] = s0.z; DIAG[o + 3u] = s0.w;
  DIAG[o + 4u] = s1.x; DIAG[o + 5u] = s1.y;
  DIAG[o + 6u] = m0.x; DIAG[o + 7u] = m0.y; DIAG[o + 8u] = m0.z; DIAG[o + 9u] = m0.w;
  DIAG[o + 10u] = m1.x; DIAG[o + 11u] = m1.y; DIAG[o + 12u] = m1.z; DIAG[o + 13u] = m1.w;
  DIAG[o + 14u] = m2.x; DIAG[o + 15u] = m2.y; DIAG[o + 16u] = m2.z; DIAG[o + 17u] = m2.w;
  DIAG[o + 18u] = m3.x; DIAG[o + 19u] = m3.y;
}
