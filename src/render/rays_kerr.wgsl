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
// The most p may turn in a step, |dp| / |p|, and the longest step as a share of the distance
// from the hole. (With these the shadow's edge is within 0.001 M of its place and a ray that
// passes at 100 M within 5e-5 radians of its direction: tests/unit/lensing.test.ts.)
const RAY_TURN = 0.1;
const RAY_FAR = 0.3;
// A ray ends in the hole inside this many horizon radii. (Followed backward it never crosses
// the horizon: it stalls just outside.)
const RAY_STOP = 1.03;
// ... and on the sky beyond this distance from the hole, in box lengths, going out.
const RAY_SKY = 30.0;
// The most steps: a ray that circles the hole takes some 140, any other far fewer.
const RAY_STEPS = 256;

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

// The sky in the direction d (a unit vector; z is up, the hole's spin), which a ray that leaves
// shows (C.gl.y): the background; lines of latitude and longitude 15 degrees apart, each
// quadrant of each hemisphere its own tint, so that an image turned or mirrored by the hole
// reads as one; or stars. `turned`: how far the ray turned on its way, in radians: past a
// turn and a half about the hole the images are packed closer than pixels, and the lines and
// stars fade out of them rather than speckle.
fn sky_color(d: vec3<f32>, turned: f32) -> vec3<f32> {
  let bg = C.bg.rgb;
  if (C.gl.y == 0.0) { return bg; }
  let light = dot(bg, vec3<f32>(1.0)) > 1.5;
  let lat = asin(clamp(d.z, -1.0, 1.0));
  let lon = atan2(d.y, d.x);
  // (A line or a star no thinner than a pixel and a half.)
  let px = 1.5 * C.o.y;
  let fine = 1.0 - smoothstep(3.0, 4.7, turned);
  if (C.gl.y == 1.0) {
    let quad = min(floor((lon + 3.14159265) / 1.57079633), 3.0);
    let tint = 0.5 + 0.5 * cos(6.2831853 * (quad / 4.0 + vec3<f32>(0.0, 0.33, 0.67)));
    let north = d.z >= 0.0;
    var base = tint * select(0.09, 0.2, north) + 0.02;
    if (light) { base = mix(vec3<f32>(1.0), tint, select(0.4, 0.2, north)); }
    let st = 0.261799388;
    let w = max(0.0022, px);
    let dlat = abs(lat / st - round(lat / st)) * st;
    let dlon = abs(lon / st - round(lon / st)) * st * cos(lat);
    let g = 1.0 - smoothstep(0.5 * w, w, min(dlat, dlon));
    return mix(base, select(vec3<f32>(0.55, 0.6, 0.7), vec3<f32>(0.3, 0.33, 0.4), light), 0.7 * g * fine);
  }
  // Stars: cells of equal area (longitude by sin latitude), under half of them with a star.
  let cells = vec2<f32>(192.0, 96.0);
  let u = vec2<f32>(lon / 6.2831853 + 0.5, 0.5 * d.z + 0.5) * cells;
  let cell = floor(u);
  let ra = hash(cell + vec2<f32>(3.1, 7.7));
  if (ra > 0.4) { return bg; }
  let us = (cell + 0.15 + 0.7 * vec2<f32>(hash(cell), hash(cell + vec2<f32>(17.3, 41.9)))) / cells;
  let z = 2.0 * us.y - 1.0;
  let ls = (us.x - 0.5) * 6.2831853;
  let ds = vec3<f32>(sqrt(max(1.0 - z * z, 0.0)) * vec2<f32>(cos(ls), sin(ls)), z);
  let size = max(0.003, px);
  let b = (1.0 - smoothstep(0.5 * size, size, length(d - ds))) * (0.35 + 0.65 * ra / 0.4) * fine;
  return mix(bg, select(vec3<f32>(1.0, 0.97, 0.9), vec3<f32>(0.1, 0.1, 0.15), light), b);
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
  var col = vec3<f32>(0.0);
  var alpha = 0.0;
  // How far into the next chord its first sample lies; negative while the ray is outside the
  // box (the first sample after it enters is placed a random part of a step in, against banding).
  var owed = -1.0;
  var count = 0;
  var line = 0.0;   // the box's outline, where the ray enters or leaves at an edge
  var end = 0;      // 1: on the sky, 2: in the hole
  let jitter = hash(in.pos.xy);
  let ew = 0.004;
  let blocks = C.r.x != 0.0;
  var on_edge = false;   // the last sample lay on a block's edge (a line is drawn once where it is entered)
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
    // The gas along the chord from x to x1, where it lies in the box.
    let len = length(x1 - x);
    let d = (x1 - x) / max(len, 1.0e-30);
    let inv = 1.0 / d;
    let ta = (vec3<f32>(-0.5) - x) * inv;
    let tb = (vec3<f32>(0.5) - x) * inv;
    let tlo = min(ta, tb);
    let thi = max(ta, tb);
    let t0 = max(max(tlo.x, max(tlo.y, tlo.z)), 0.0);
    let t1 = min(min(thi.x, min(thi.y, thi.z)), len);
    if (t1 > t0) {
      var t = t0 + owed;
      if (owed < 0.0 || t0 > 0.0) {
        line = max(line, edge(x + d * t0, ew) * (1.0 - alpha) * step(1.0e-6, t0));
        t = t0 + jitter * vol_step(vol_look(x + d * t0));
      }
      for (; t < t1 && count < VOL_MAX_SAMPLES; count++) {
        let look = vol_look(x + d * t);
        let s = look.s;
        let ds = vol_step(look);
        if (blocks) {
          // (As wide as a pixel and a half there, and no thinner than the samples catch: a step either side.)
          let q = x + d * t;
          let e = vol_edge(q, max(1.5 * C.o.y * length(q - C.eye.xyz), ds)) > 0.5;
          if (e && !on_edge) {
            col += (1.0 - alpha) * 0.3 * vec3<f32>(0.75, 0.8, 0.9);
            alpha += (1.0 - alpha) * 0.3;
          }
          on_edge = e;
        }
        if (s.r < -0.5) {
          // The surface of an obstacle: opaque.
          col += (1.0 - alpha) * SOLID * 0.85;
          alpha = 1.0;
          break;
        }
        if (C.sc.w != 0.0) {
          let tf = textureSampleLevel(TF, S, vec2<f32>(s.r, 0.5), 0.0);
          let a = (1.0 - exp(-tf.a * C.p.z * ds)) * s.g;
          col += (1.0 - alpha) * a * tf.rgb;
          alpha += (1.0 - alpha) * a;
        }
        if (alpha > 0.995) { break; }
        t += ds;
      }
      if (t1 < len) {
        line = max(line, edge(x + d * t1, ew) * (1.0 - alpha));
        owed = -1.0;
      } else {
        owed = max(t - len, 0.0);
      }
    } else {
      owed = -1.0;
    }
    if (alpha > 0.995) { break; }
    x = x1;
    p = p1;
    k = ray_rate(x - hole, p);
    dir = -normalize(k.dx);
    if (k.r < RAY_STOP * rh) { end = 2; break; }
    if (length(x - hole) > RAY_SKY && dot(x - hole, dir) > 0.0) { end = 1; break; }
  }
  // (A ray that ends in the hole, or runs out of steps circling it, adds nothing: black.)
  if (end == 1) { col += (1.0 - alpha) * sky_color(dir, turned); }
  let ink = select(vec3<f32>(0.45, 0.5, 0.6), vec3<f32>(0.35, 0.38, 0.45), dot(C.bg.rgb, vec3<f32>(1.0)) > 1.5);
  col = mix(col, ink, 0.6 * line * C.bg.w);
  return vec4<f32>(col, 1.0);
}
