// An evolving metric with gas (plans/evolving-metric.md stage 5): the gas's terms in the rates
// and the constraints, added to the generated arithmetic's. For the uniform grid (gr/z4c.wgsl)
// and for refined blocks (gr/z4c_blocks_cells.wgsl), after their textures IN0 .. IN5 and ZP.
//
// What gas weighs in the metric's equations (the slot: gpu/shaders.ts matterSlot; filled by
// gr/z4c_stress.wgsl or gr/z4c_blocks_stress.wgsl): Z4C_MATTER, and z4c_t(c) = (rho_ADM, S_i),
// (S_xx, S_xy, S_xz, S_yy), (S_yz, S_zz) of the cell at texel c.
#include <metric_matter>

// The conformal metric of cell c (xx, yy, zz | xy, xz, yz) and its inverse, the cofactors: its
// determinant is 1.
struct Z4cInv { gd: vec3f, go: vec3f, ud: vec3f, uo: vec3f }
fn z4c_inv(c: vec3i) -> Z4cInv {
  let f0 = textureLoad(IN0, c, 0);
  let f1 = textureLoad(IN1, c, 0);
  let d = vec3f(1.0 + f0.y, 1.0 + f1.x, 1.0 + f1.z);
  let o = vec3f(f0.z, f0.w, f1.y);
  return Z4cInv(d, o,
    vec3f(d.y * d.z - o.z * o.z, d.x * d.z - o.y * o.y, d.x * d.y - o.x * o.x),
    vec3f(o.y * o.z - o.x * d.z, o.x * o.z - o.y * d.y, o.x * o.y - o.z * d.x));
}
fn z4c_raise(m: Z4cInv, v: vec3f) -> vec3f {
  return m.ud * v + vec3f(m.uo.x * v.y + m.uo.y * v.z, m.uo.x * v.x + m.uo.z * v.z, m.uo.y * v.x + m.uo.z * v.y);
}

// Gas in the rates of the cell whose fields are at texel c and whose gas is at texel ct (G = c = 1):
//   d_t K^       += 4 pi alpha (S + rho)
//   d_t Theta    += -8 pi alpha rho
//   d_t A~_ij    += -8 pi alpha (chi S_ij - gamma~_ij S / 3)
//   d_t Gamma~^i += -16 pi alpha gamma~^ij S_j
// with S = gamma^ij S_ij = chi gamma~^ij S_ij.
fn z4c_matter_rate(r: Z4cSet, c: vec3i, ct: vec3i) -> Z4cSet {
  let t = z4c_t(ct);
  let m = z4c_inv(c);
  let chi = 1.0 + textureLoad(IN0, c, 0).x;
  let pa = 3.14159265358979 * (1.0 + textureLoad(IN4, c, 0).z);
  let sd = vec3f(t.b.x, t.b.w, t.c.y);
  let so = vec3f(t.b.y, t.b.z, t.c.x);
  let tr = chi * (dot(m.ud, sd) + 2.0 * dot(m.uo, so));
  let ad = -8.0 * pa * (chi * sd - m.gd * (tr / 3.0));
  let ao = -8.0 * pa * (chi * so - m.go * (tr / 3.0));
  let gm = -16.0 * pa * z4c_raise(m, t.a.yzw);
  var o = r;
  o.t1.w += 4.0 * pa * (tr + t.a.x);
  o.t2 += vec4f(ad.x, ao.x, ao.y, ad.y);
  o.t3 += vec4f(ao.z, ad.z, -8.0 * pa * t.a.x * ZP.z4, gm.x);
  o.t4 += vec4f(gm.y, gm.z, 0.0, 0.0);
  return o;
}
// And in the constraints: H = ... - 16 pi rho, M_i = ... - 8 pi S_i.
fn z4c_matter_con(k: array<vec4f, 2>, ct: vec3i) -> array<vec4f, 2> {
  let t = z4c_t(ct);
  var o = k;
  o[0] -= 3.14159265358979 * vec4f(16.0 * t.a.x, 8.0 * t.a.yzw);
  return o;
}
