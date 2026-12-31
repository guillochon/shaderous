// The fluxes through the sides of one group of layers, times their lengths (src/reference/atmosphere.ts
// fluxes). The wind at a side is the mean of the two cells' less a term in the jump of what pushes the
// layer; mass, momentum and heat are the upwind cell's.
#include "sphere/air/common.wgsl"
@group(0) @binding(1) var<storage, read> SIDE: array<f32>;
@group(0) @binding(2) var<storage, read> SLOPE: array<f32>;
@group(0) @binding(3) var<storage, read> SIDES: array<Side>;
@group(0) @binding(4) var<storage, read> PHI: array<vec2<f32>>;
@group(0) @binding(5) var<storage, read> HEAT: array<f32>;
@group(0) @binding(6) var<storage, read_write> FLUX: array<f32>; // 5 a side

#include "sphere/air/lean.wgsl"
fn at(o: u32) -> vec4<f32> { return vec4<f32>(SIDE[o], SIDE[o + 1u], SIDE[o + 2u], SIDE[o + 3u]); }
fn slope(o: u32) -> vec4<f32> { return vec4<f32>(SLOPE[o], SLOPE[o + 1u], SLOPE[o + 2u], SLOPE[o + 3u]); }

@compute @workgroup_size(256)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
  let i = item(gid);
  if (i >= A.sides * A.count) { return; }
  let e = i % A.sides;
  let k = i / A.sides;
  let s = SIDES[e];
  let L = 6u * (6u * A.cells * k + s.a);
  let R = 6u * (6u * A.cells * k + s.b);
  let n = s.normal.xyz;
  let m = s.mid;
  let l = at(L);
  let r = at(R);
  let qa = (A.first + k) * A.cells + s.a / 6u;
  let qb = (A.first + k) * A.cells + s.b / 6u;
  let f = PHI[qb] - PHI[qa];
  var push = f.x + 0.5 * (HEAT[qa] + HEAT[qb]) * f.y + (SIDE[R + 5u] - SIDE[L + 5u]);
  if (VERTICAL) { push += 0.5 * (lean(qa) + lean(qb)) * f.x; }
  let un = 0.5 * (dot(l.yzw, n) + dot(r.yzw, n)) - 0.5 * push / A.wave;
  let left = un >= 0.0;
  let up = select(r, l, left);
  let heat = select(SIDE[R + 4u], SIDE[L + 4u], left);
  let v = up.yzw - dot(up.yzw, m) * m;
  // The mean along the side of the products of two slopes, which the values at its middle lack.
  let t = cross(m, n) * (0.5 * s.normal.w * A.radius / sqrt(12.0));
  let a = 15u * (A.cells * k + s.a / 6u);
  let b = 15u * (A.cells * k + s.b / 6u);
  let d = t.x * (slope(a) + slope(b)) + t.y * (slope(a + 5u) + slope(b + 5u)) + t.z * (slope(a + 10u) + slope(b + 10u));
  let dh = t.x * (SLOPE[a + 4u] + SLOPE[b + 4u]) + t.y * (SLOPE[a + 9u] + SLOPE[b + 9u]) + t.z * (SLOPE[a + 14u] + SLOPE[b + 14u]);
  let dn = dot(d.yzw, n);
  let more = d.x * un + 0.5 * (l.x + r.x) * dn;
  let F = up.x * un + d.x * dn;
  let mv = s.normal.w * (F * v + more * d.yzw);
  let o = 5u * i;
  FLUX[o] = s.normal.w * F;
  FLUX[o + 1u] = mv.x;
  FLUX[o + 2u] = mv.y;
  FLUX[o + 3u] = mv.z;
  FLUX[o + 4u] = s.normal.w * (F * heat + more * dh);
}
