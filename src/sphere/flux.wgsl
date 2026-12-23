// The Riemann problem on each side (src/reference/shallow.ts fluxes): HLLC, the jump in the normal
// velocity scaled by the Froude number, so that slow flow is not damped at the speed of its waves.
#include "sphere/common.wgsl"
@group(0) @binding(1) var<storage, read> SIDE: array<vec4<f32>>;
@group(0) @binding(2) var<storage, read> SLOTS: array<vec2<u32>>;   // where in SIDE a side's two states are
@group(0) @binding(3) var<storage, read> NORMAL: array<vec4<f32>>;  // normal, length
@group(0) @binding(4) var<storage, read> MID: array<vec4<f32>>;
@group(0) @binding(5) var<storage, read_write> FLUX: array<vec4<f32>>;
@group(0) @binding(6) var<storage, read> SLOPE: array<vec4<f32>>;

// (Fluid nearly at rest keeps this much of the damping: with none, ripples as small as the cells grew over uneven
// ground, e-folding in 4 days.)
const LEAST_DAMPING: f32 = 0.01;

@compute @workgroup_size(256)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
  let e = side_of(gid);
  if (e >= G.sides) { return; }
  let L = SIDE[SLOTS[e].x];
  let R = SIDE[SLOTS[e].y];
  let n = NORMAL[e].xyz;
  let m = MID[e].xyz;
  var ul = dot(L.yzw, n);
  var ur = dot(R.yzw, n);
  let tl = L.yzw - ul * n - dot(L.yzw, m) * m;
  let tr = R.yzw - ur * n - dot(R.yzw, m) * m;
  let cl = sqrt(G.g * L.x);
  let cr = sqrt(G.g * R.x);
  let z = min(1.0, max(LEAST_DAMPING, max(sqrt(ul * ul + dot(tl, tl)) / cl, sqrt(ur * ur + dot(tr, tr)) / cr)));
  let mean = 0.5 * (ul + ur);
  let jump = 0.5 * z * (ur - ul);
  ul = mean - jump;
  ur = mean + jump;
  let pl = press(L.x);
  let pr = press(R.x);
  let sl = min(ul - cl, ur - cr);
  let sr = max(ul + cl, ur + cr);
  let ml = L.x * (sl - ul);
  let mr = R.x * (sr - ur);
  let sm = (pr - pl + ml * ul - mr * ur) / (ml - mr);
  let left = sm >= 0.0;
  let h = select(R.x, L.x, left);
  let u = select(ur, ul, left);
  let p = select(pr, pl, left);
  let t = select(tr, tl, left);
  // The outer wave on that side, still if it moves away from the other side (supercritical flow).
  let s = select(max(sr, 0.0), min(sl, 0.0), left);
  let hs = select(h, h * (s - u) / (s - sm), s != 0.0);
  let fh = h * u + s * (hs - h);
  let fn_ = h * u * u + p + s * (hs * sm - h * u);
  // The flux is that of the side's mean values; its own mean along the side has the products of the
  // values' slopes as well (what a flux at two points of the side would give).
  let along = cross(m, n) * (0.5 * NORMAL[e].w * G.radius / sqrt(12.0));
  let a = 3u * (SLOTS[e].x / 6u);
  let b = 3u * (SLOTS[e].y / 6u);
  let d = along.x * (SLOPE[a] + SLOPE[b]) + along.y * (SLOPE[a + 1u] + SLOPE[b + 1u]) + along.z * (SLOPE[a + 2u] + SLOPE[b + 2u]);
  let mv = 0.5 * (L + R);
  let dn = dot(d.yzw, n);
  let extra = vec4<f32>(d.x * dn, 0.5 * G.g * d.x * d.x * n + mv.x * dn * d.yzw + d.x * (dot(mv.yzw, n) * d.yzw + dn * mv.yzw));
  FLUX[e] = vec4<f32>(fh, fn_ * n + fh * t) + extra;
}
