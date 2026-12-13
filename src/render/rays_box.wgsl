// The <rays> slot of the ray-marcher (render/raymarch.wgsl) for the lensed view of a run whose
// metric is stored or evolves (plans/lensed-view.md stages 3 and 4; docs/numerics.md section
// 31): light's paths through the metric as a lens box holds it (render/lens_box.ts), which
// covers the view's box. Light is followed as in render/rays_kerr.wgsl,
//
//   dx^i/dt = alpha gamma^ij p_j / |p| - beta^i,
//   dp_i/dt = -|p| d_i alpha + p_j d_i beta^j - (alpha / 2|p|) p_j p_k d_i gamma^jk,
//
// with alpha - 1, beta^i and gamma^ij - delta^ij and the gradient of each read from one
// texture: ten boxes of n^3 texels stacked along z, a quantity each, a texel its value and
// its gradient per cell, read with the sampler's linear filter (src/reference/lensing.ts
// latticeSlice is the float64 mirror).
//
// Outside the box the metric is taken as one mass's at the box's middle, in isotropic
// coordinates (psi = 1 + M / 2r, alpha = (1 - M / 2r) / psi, gamma_ij = psi^4 delta_ij, no
// shift), the mass the one that gives the lapse the box has at the middles of its faces:
//
//   dx/dt = alpha p / (psi^2 |p|),   dp/dt = -|p| (M x / r^3) (1 / psi^4 + alpha / psi^3),
//
// with |p| the flat size of p here. So a ray is bent on its way to the box and after it, and
// the metric is continuous at the faces as far as one mass's is what the run has there.
// Requires what render/rays_march.wgsl does.
const LENSED = true;
#include "render/rays_march.wgsl"
@group(0) @binding(11) var LENS: texture_3d<f32>;
// About each of up to two holes the run tracks, a finer box laid out the same (the second's
// ten quantities after the first's along z): its middle in the view's box and half its side
// (0: none), and its cells along a side. A point inside one is read from it.
struct FineBoxes {
  a: vec4<f32>,
  b: vec4<f32>,
  n: vec4<f32>,
}
@group(0) @binding(12) var FINE: texture_3d<f32>;
@group(0) @binding(13) var<uniform> FB: FineBoxes;
// The metric's blocks where they are not the gas's (Simulation.blockBoxes): over the view's
// box, a cell a finest block of the metric, 0 for none and otherwise 1 + log2 of the cells
// its block spans.
@group(0) @binding(14) var MSPAN: texture_3d<u32>;

fn metric_cover(d: vec2<f32>, r: vec2<f32>, cell: f32, w: f32, smin: f32, smax: f32) -> f32 {
  let dd = dot(d, d);
  if (dd < 1.0e-12) { return 0.0; }
  let s = dot(r, d) / dd;
  if (s < smin || s >= smax) { return 0.0; }
  return clamp(1.25 - length(r - clamp(s, 0.0, 1.0) * d) * cell / w, 0.0, 1.0);
}

// How near the segment from a to b passes to an edge of the metric's block at `at`, as a
// line's cover: as render/volume_atlas.wgsl vol_edge_seg, for those blocks.
fn metric_edge_seg(a: vec3<f32>, b: vec3<f32>, at: vec3<f32>, w: f32, smin: f32, smax: f32) -> f32 {
  let n = vec3<f32>(textureDimensions(MSPAN));
  // (At both ends: a piece that crosses the outside of these blocks draws the edges there.)
  let va = textureLoad(MSPAN, vec3<i32>(clamp(floor((a + 0.5) * n), vec3<f32>(0.0), n - 1.0)), 0).r;
  let vb = textureLoad(MSPAN, vec3<i32>(clamp(floor((b + 0.5) * n), vec3<f32>(0.0), n - 1.0)), 0).r;
  let v = select(min(va, vb), max(va, vb), va == 0u || vb == 0u);
  if (v == 0u) { return 0.0; }
  // In blocks of that size, from the box's low corner.
  let span = f32(1u << (v - 1u));
  let la = (a + 0.5) * n / span;
  let lb = (b + 0.5) * n / span;
  let c = round(0.5 * (la + lb));
  let d = lb - la;
  let r = c - la;
  let cell = span / n.x;
  return max(metric_cover(d.xy, r.xy, cell, w, smin, smax), max(metric_cover(d.yz, r.yz, cell, w, smin, smax), metric_cover(d.zx, r.zx, cell, w, smin, smax)));
}

// The longest step: in cells of the lens box inside it (of the finer box a point lies in),
// and as a share of the distance from its middle outside.
const RAY_CELLS = 4.0;
const RAY_FAR = 0.3;
// A ray is on the sky beyond this distance from the box's middle, in box lengths, going out.
const RAY_SKY = 30.0;
// A ray ends where the lapse is below this (inside a hole of an evolved metric, where the
// lapse has collapsed), or where light all but stands still (followed backward it stalls at a
// horizon and never crosses).
const RAY_LAPSE = 0.3;
const RAY_STALL = 0.05;

struct BoxRate {
  dx: vec3<f32>,
  dp: vec3<f32>,
  lapse: f32,
  cell: f32,   // the side of a cell of the box read, in the view's lengths
}

// Quantity q of the lens box at u (the box is [0, 1]^3): its value and its gradient per cell.
fn lens_q(u: vec3<f32>, q: f32) -> vec4<f32> {
  return textureSampleLevel(LENS, S, vec3<f32>(u.xy, (q + u.z) * 0.1), 0.0);
}
// ... and of a box read at u: `which` 0 the lens box, 1 and 2 the finer ones.
fn lens_w(u: vec3<f32>, q: f32, which: i32) -> vec4<f32> {
  if (which == 0) { return lens_q(u, q); }
  return textureSampleLevel(FINE, S, vec3<f32>(u.xy, (f32(which - 1) * 10.0 + q + u.z) * 0.05), 0.0);
}
// Where x lies in a finer box (its middle and half side in f), or outside [0, 1]^3.
fn fine_at(x: vec3<f32>, f: vec4<f32>) -> vec3<f32> {
  if (f.w <= 0.0) { return vec3<f32>(-1.0); }
  return (x - f.xyz) / (2.0 * f.w) + 0.5;
}

// The mass the far field is one mass's with (in box lengths): from the lapse at the middles of
// the box's faces, half a box from its middle.
fn lens_mass() -> f32 {
  let n = f32(textureDimensions(LENS).x);
  let e = 0.5 / n;
  let a = (lens_q(vec3<f32>(e, 0.5, 0.5), 0.0).x + lens_q(vec3<f32>(1.0 - e, 0.5, 0.5), 0.0).x
    + lens_q(vec3<f32>(0.5, e, 0.5), 0.0).x + lens_q(vec3<f32>(0.5, 1.0 - e, 0.5), 0.0).x
    + lens_q(vec3<f32>(0.5, 0.5, e), 0.0).x + lens_q(vec3<f32>(0.5, 0.5, 1.0 - e), 0.0).x) / 6.0;
  // alpha = (1 - m) / (1 + m), m = M / 2r, at r = 0.5 - e.
  return max(-a / (2.0 + a), 0.0) * 2.0 * (0.5 - e);
}

// The rates of the position x (in the view's box, its middle the origin) and the momentum p
// of light; M: the far field's mass.
fn box_rate(x: vec3<f32>, p: vec3<f32>, M: f32) -> BoxRate {
  if (any(abs(x) > vec3<f32>(0.5))) {
    let r = length(x);
    let hm = 0.5 * M / r;
    let psi = 1.0 + hm;
    let al = (1.0 - hm) / psi;
    let pf = length(p);
    let i2 = 1.0 / (psi * psi);
    return BoxRate(al * i2 * p / pf, -pf * (M / (r * r * r)) * (i2 * i2 + al * i2 / psi) * x, al, 0.0);
  }
  var n = f32(textureDimensions(LENS).x);
  var u = x + 0.5;
  var cell = 1.0 / n;
  var which = 0;
  // (A finer box is read where all eight texels about the point are its own.)
  let e = 0.5 / FB.n.x;
  let ua = fine_at(x, FB.a);
  let ub = fine_at(x, FB.b);
  if (all(ua > vec3<f32>(e)) && all(ua < vec3<f32>(1.0 - e))) {
    which = 1;
    u = ua;
    cell = 2.0 * FB.a.w / FB.n.x;
  } else if (all(ub > vec3<f32>(e)) && all(ub < vec3<f32>(1.0 - e))) {
    which = 2;
    u = ub;
    cell = 2.0 * FB.b.w / FB.n.x;
  } else {
    // (Kept half a texel inside its own box along z, where the next quantity's begins.)
    u.z = clamp(u.z, 0.5 / n, 1.0 - 0.5 / n);
  }
  n = 1.0 / cell;
  let a = lens_w(u, 0.0, which);
  let bx = lens_w(u, 1.0, which);
  let by = lens_w(u, 2.0, which);
  let bz = lens_w(u, 3.0, which);
  let gxx = lens_w(u, 4.0, which);
  let gyy = lens_w(u, 5.0, which);
  let gzz = lens_w(u, 6.0, which);
  let gxy = lens_w(u, 7.0, which);
  let gxz = lens_w(u, 8.0, which);
  let gyz = lens_w(u, 9.0, which);
  let al = 1.0 + a.x;
  // gamma^ij p_j, and |p|.
  let pu = p + vec3<f32>(
    gxx.x * p.x + gxy.x * p.y + gxz.x * p.z,
    gxy.x * p.x + gyy.x * p.y + gyz.x * p.z,
    gxz.x * p.x + gyz.x * p.y + gzz.x * p.z,
  );
  let pn = sqrt(max(dot(p, pu), 1.0e-30));
  let pb = p.x * bx.yzw + p.y * by.yzw + p.z * bz.yzw;
  let pg = p.x * p.x * gxx.yzw + p.y * p.y * gyy.yzw + p.z * p.z * gzz.yzw
    + 2.0 * (p.x * p.y * gxy.yzw + p.x * p.z * gxz.yzw + p.y * p.z * gyz.yzw);
  // (The gradients are per cell: n cells to the view's box.)
  return BoxRate(al * pu / pn - vec3<f32>(bx.x, by.x, bz.x), n * (-pn * a.yzw + pb - 0.5 * al / pn * pg), al, cell);
}

// The lensed picture: fog along light's path, black where it ends in a hole, the sky where it
// leaves.
fn fs_lensed(in: VOut) -> vec4<f32> {
  let rd = normalize(C.fwd.xyz + in.uv.x * C.p.y * C.p.x * C.right.xyz + in.uv.y * C.p.x * C.up.xyz);
  var m = RayMarch(vec3<f32>(0.0), 0.0, -1.0, 0, 0.0, false);
  let n = f32(textureDimensions(LENS).x);
  let M = lens_mass();
  var x = C.eye.xyz;
  // The eye's pixel direction is taken as p in the flat frame: right to M / r at the eye.
  var p = -rd;
  var end = 0;      // 1: on the sky, 2: in a hole
  let jitter = hash(in.pos.xy);
  var k = box_rate(x, p, M);
  var dir = rd;
  var turned = 0.0;
  for (var i = 0; i < RAY_STEPS; i++) {
    // The longest step: a few cells inside the box; outside, a share of the distance from its
    // middle, and no further than just into the box where the ray is about to enter it.
    var lim = RAY_CELLS * k.cell;
    if (any(abs(x) > vec3<f32>(0.5))) {
      lim = RAY_FAR * length(x);
      let inv = 1.0 / dir;
      let ta = (vec3<f32>(-0.5) - x) * inv;
      let tb = (vec3<f32>(0.5) - x) * inv;
      let tlo = min(ta, tb);
      let thi = max(ta, tb);
      let t0 = max(tlo.x, max(tlo.y, tlo.z));
      let t1 = min(thi.x, min(thi.y, thi.z));
      if (t1 > max(t0, 0.0)) {
        lim = min(lim, max(t0, 0.0) + 0.5 / n);
      } else if (M == 0.0) {
        // (Flat space and no box ahead: the ray is on the sky.)
        end = 1;
        break;
      }
    }
    let dt = -min(RAY_TURN * length(p) / max(length(k.dp), 1.0e-30), lim / max(length(k.dx), 1.0e-30));
    turned += abs(dt) * length(k.dp) / length(p);
    let k2 = box_rate(x + 0.5 * dt * k.dx, p + 0.5 * dt * k.dp, M);
    let k3 = box_rate(x + 0.5 * dt * k2.dx, p + 0.5 * dt * k2.dp, M);
    let k4 = box_rate(x + dt * k3.dx, p + dt * k3.dp, M);
    let x1 = x + (dt / 6.0) * (k.dx + 2.0 * k2.dx + 2.0 * k3.dx + k4.dx);
    let p1 = normalize(p + (dt / 6.0) * (k.dp + 2.0 * k2.dp + 2.0 * k3.dp + k4.dp));
    ray_chord(x, x1, jitter, &m);
    if (m.alpha > 0.995) { break; }
    x = x1;
    p = p1;
    k = box_rate(x, p, M);
    dir = -normalize(k.dx);
    if (k.lapse < RAY_LAPSE || length(k.dx) < RAY_STALL) { end = 2; break; }
    if (length(x) > RAY_SKY && dot(x, dir) > 0.0) { end = 1; break; }
  }
  // (A ray that ends in a hole, or runs out of steps circling one, adds nothing: black.)
  if (end == 1) { m.col += (1.0 - m.alpha) * sky_color(dir, turned); }
  return ray_done(m);
}
