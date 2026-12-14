// The <rays> slot of the ray-marcher (render/raymarch.wgsl) for the lensed view of gas on the
// fixed Kerr metric (plans/lensed-view.md; docs/numerics.md section 31): the picture's rays are
// the paths light takes. Light in 3+1 form, the coordinate time its parameter and the covariant
// momentum p_i the unknown beside the position (src/reference/lensing.ts is the float64 mirror,
// kerrRayRate):
//
//   dx^i/dt = alpha gamma^ij p_j / |p| - beta^i,
//   dp_i/dt = -|p| d_i alpha + p_j d_i beta^j - (alpha / 2|p|) p_j p_k d_i gamma^jk,
//
// which on Kerr-Schild, with h = 2H, s^2 = 1 + h, q = h / s^2, lp = l.p and w_i = p_j d_i l_j, is
//
//   |p|^2 = p.p - q lp^2,   dx/dt = (p - q lp l) / (s |p|) - q l,
//   dp_i/dt = d_i h [ |p| / (2 s^3) + lp / s^4 + lp^2 / (2 s^5 |p|) ] + q w_i (1 + lp / (s |p|)).
//
// The light cone is built in (no energy is solved for) and the size of p does not matter: it is
// set to 1 after each step. A ray is followed backward from the eye, by fourth-order steps as
// long as the turn of p (RAY_TURN) and the distance from the hole (RAY_FAR) allow, and the gas
// is sampled along the chord of each step, as the straight march samples its ray. Lengths are
// the view's (its box is [-0.5, 0.5]^3): the hole's place, mass and spin come in them, in C.gh
// and C.gl (renderer.ts lensOf). Requires render/camera.wgsl, the <volume> slot, and hash and
// edge (render/raymarch.wgsl).
const LENSED = true;
#include "render/rays_march.wgsl"
// (The most p may turn in a step, RAY_TURN, and the most steps, RAY_STEPS: render/rays_march.wgsl.)
// The longest step as a share of the distance from the hole.
const RAY_FAR = 0.3;
// A ray ends in the hole inside this many horizon radii. (Followed backward it never crosses
// the horizon: it stalls just outside.)
const RAY_STOP = 1.03;
// ... and on the sky beyond this distance from the hole, in box lengths, going out.
const RAY_SKY = 30.0;
struct RayRate {
  dx: vec3<f32>,
  dp: vec3<f32>,
  r: f32,   // the Kerr-Schild radius
}

// The rates of the position x (from the hole) and the momentum p of light.
fn ray_rate(x: vec3<f32>, p: vec3<f32>) -> RayRate {
  let M = C.gh.w;
  let a = C.gl.x;
  let a2 = a * a;
  // Q = sqrt((R^2 - a^2)^2 + 4 a^2 z^2) = 2 r^2 - R^2 + a^2; H = M r / Q (gr/metric.wgsl).
  let pp = dot(x, x) - a2;
  let Q = max(sqrt(pp * pp + 4.0 * a2 * x.z * x.z), 1.0e-30);
  let r2 = select(2.0 * a2 * x.z * x.z / max(Q - pp, 1.0e-30), 0.5 * (pp + Q), pp >= 0.0);
  let r = max(sqrt(max(r2, 0.0)), 0.05 * M);
  let ra = r * r + a2;
  let h = 2.0 * M * r / Q;
  let l = vec3<f32>((r * x.x + a * x.y) / ra, (r * x.y - a * x.x) / ra, x.z / r);
  let dr = vec3<f32>(x.x * r, x.y * r, x.z * ra / r) / Q;
  let dQ = 4.0 * r * dr - 2.0 * x;
  let dh = 2.0 * M * (dr * Q - r * dQ) / (Q * Q);
  // w_i = p_j d_i l_j.
  let kk = 2.0 * r * dr / ra;
  let dlx = (dr * x.x + vec3<f32>(r, a, 0.0)) / ra - l.x * kk;
  let dly = (dr * x.y + vec3<f32>(-a, r, 0.0)) / ra - l.y * kk;
  let dlz = vec3<f32>(0.0, 0.0, 1.0 / r) - (x.z / (r * r)) * dr;
  let w = p.x * dlx + p.y * dly + p.z * dlz;
  let s2 = 1.0 + h;
  let s = sqrt(s2);
  let q = h / s2;
  let lp = dot(l, p);
  let n = sqrt(max(dot(p, p) - q * lp * lp, 1.0e-30));
  let ka = n / (2.0 * s * s2) + lp / (s2 * s2) + lp * lp / (2.0 * s * s2 * s2 * n);
  let kb = q * (1.0 + lp / (s * n));
  return RayRate((p - q * lp * l) / (s * n) - q * l, dh * ka + kb * w, r);
}

// (A fixed hole has no mesh of the metric to outline: render/rays_box.wgsl.)
fn metric_edge_seg(a: vec3<f32>, b: vec3<f32>, at: vec3<f32>, w: f32, smin: f32, smax: f32) -> f32 {
  return 0.0;
}

// The lensed picture: fog along light's path, black where it ends in the hole, the sky where it
// leaves; with the blocks of an adaptive mesh outlined (C.r.x), their edges where the path
// meets them, behind the fog in front. (Isosurfaces, tubes and the tool's ball are not drawn:
// plans/lensed-view.md stage 5.)
fn fs_lensed(in: VOut) -> vec4<f32> {
  let rd = normalize(C.fwd.xyz + in.uv.x * C.p.y * C.p.x * C.right.xyz + in.uv.y * C.p.x * C.up.xyz);
  let hole = C.gh.xyz;
  let M = C.gh.w;
  let rh = M + sqrt(max(M * M - C.gl.x * C.gl.x, 0.0));
  // The eye's pixel direction is taken as p in the flat frame: right to M / r at the eye.
  var x = C.eye.xyz;
  var p = -rd;
  var m = RayMarch(vec3<f32>(0.0), 0.0, -1.0, 0, 0.0, false, iso_start());
  var end = 0;      // 1: on the sky, 2: in the hole
  let jitter = hash(in.pos.xy);
  var k = ray_rate(x - hole, p);
  var dir = rd;
  var turned = 0.0;
  for (var i = 0; i < RAY_STEPS; i++) {
    let dt = -min(RAY_TURN * length(p) / max(length(k.dp), 1.0e-30), RAY_FAR * length(x - hole) / max(length(k.dx), 1.0e-30));
    turned += abs(dt) * length(k.dp) / length(p);
    let k2 = ray_rate(x + 0.5 * dt * k.dx - hole, p + 0.5 * dt * k.dp);
    let k3 = ray_rate(x + 0.5 * dt * k2.dx - hole, p + 0.5 * dt * k2.dp);
    let k4 = ray_rate(x + dt * k3.dx - hole, p + dt * k3.dp);
    let x1 = x + (dt / 6.0) * (k.dx + 2.0 * k2.dx + 2.0 * k3.dx + k4.dx);
    let p1 = normalize(p + (dt / 6.0) * (k.dp + 2.0 * k2.dp + 2.0 * k3.dp + k4.dp));
    ray_chord(x, x1, jitter, &m);
    if (m.alpha > 0.995) { break; }
    x = x1;
    p = p1;
    k = ray_rate(x - hole, p);
    dir = -normalize(k.dx);
    if (k.r < RAY_STOP * rh) { end = 2; break; }
    if (length(x - hole) > RAY_SKY && dot(x - hole, dir) > 0.0) { end = 1; break; }
  }
  // (A ray that ends in the hole, or runs out of steps circling it, adds nothing: black.)
  if (end == 1) { m.col += (1.0 - m.alpha) * sky_color(dir, turned); }
  return ray_done(m);
}
