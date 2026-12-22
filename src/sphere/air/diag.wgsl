// The run's totals, 1024 cells of one layer to an invocation: mass, energy of motion, and of heat and height,
// angular momentum about the axis, half the square of the absolute vorticity, the sum of the squared
// Mach number; then the largest of minus and plus the ground's pressure (less 1), the wind, the Mach number,
// minus and plus the temperature, and the vorticity.
#include "sphere/air/common.wgsl"
@group(0) @binding(1) var<storage, read> U: array<vec4<f32>>;
@group(0) @binding(2) var<storage, read> HEAT: array<f32>;
@group(0) @binding(3) var<storage, read> PHI: array<vec2<f32>>;
@group(0) @binding(4) var<storage, read> STD: array<Std>;
@group(0) @binding(5) var<storage, read> CELL: array<Cell>;
@group(0) @binding(6) var<storage, read> PS: array<f32>;
@group(0) @binding(7) var<storage, read_write> DIAG: array<f32>;
@group(0) @binding(8) var<storage, read> GROUND: array<f32>;
#include "sphere/air/curl.wgsl"
const REC = 14u;
const SPAN = 1024u;

@compute @workgroup_size(16)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
  let per = (A.cells + SPAN - 1u) / SPAN;
  if (gid.x >= per * A.layers) { return; }
  let first = (gid.x % per) * SPAN;
  let layer = gid.x / per;
  let off = layer * A.cells;
  var s0 = vec4<f32>(0.0);
  var s1 = vec2<f32>(0.0);
  var m0 = vec4<f32>(-1.0e30);
  var m1 = vec4<f32>(-1.0e30);
  for (var c = first; c < min(first + SPAN, A.cells); c++) {
    let q = off + c;
    let u = U[q];
    let g = CELL[c].geom;
    let r = g.xyz;
    let a = A.radius * A.radius / g.w;
    let v = u.yzw / u.x;
    let heat = HEAT[q] * (STD[layer].pi + PHI[q].y);
    let z = curl_div(c, q).x;
    let abs_vort = z + 2.0 * A.omega * r.z;
    let speed = length(v);
    let mach = speed / sqrt(A.kappa * heat / max(1.0 - A.kappa, A.kappa));
    s0 += a * vec4<f32>(u.x, 0.5 * dot(u.yzw, v), u.x * (heat + GROUND[c]), A.radius * (r.x * u.z - r.y * u.y + u.x * A.omega * A.radius * dot(r.xy, r.xy)));
    s1 += a * u.x * vec2<f32>(0.5 * abs_vort * abs_vort, mach * mach);
    m0 = max(m0, vec4<f32>(-PS[c], PS[c], speed, mach));
    m1 = max(m1, vec4<f32>(-heat / A.cp, heat / A.cp, -z, z));
  }
  let o = REC * gid.x;
  DIAG[o] = s0.x; DIAG[o + 1u] = s0.y; DIAG[o + 2u] = s0.z; DIAG[o + 3u] = s0.w;
  DIAG[o + 4u] = s1.x; DIAG[o + 5u] = s1.y;
  DIAG[o + 6u] = m0.x; DIAG[o + 7u] = m0.y; DIAG[o + 8u] = m0.z; DIAG[o + 9u] = m0.w;
  DIAG[o + 10u] = m1.x; DIAG[o + 11u] = m1.y; DIAG[o + 12u] = m1.z; DIAG[o + 13u] = m1.w;
}
