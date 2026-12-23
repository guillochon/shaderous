// A planet's air in many layers seen in depth (src/sphere/air_volume.ts): rays marched through the shell of air
// over the globe, its height stretched so that it can be seen (C.gh.x is how thick the shell is then, in the view's
// box, where the globe's radius is 0.5). The ground is opaque. The gas is drawn as fog, as surfaces of equal value
// (contours), or both, as in the volume view (render/raymarch.wgsl). A field of either sign is as
// opaque as it is far from zero (C.gh.y: zero's place on the color scale; under 0 for a field of one sign).
#include "render/camera.wgsl"
@group(0) @binding(4) var AIR: texture_3d<f32>;
@group(0) @binding(5) var WRAP: sampler;   // repeats in longitude
struct Find {
  n: vec4<u32>,
  tri: array<vec4<f32>, 60>,
  zoom: vec4<f32>,
}
@group(0) @binding(6) var<uniform> FIND: Find;
@group(0) @binding(7) var WIND: texture_3d<f32>;
@group(0) @binding(8) var GROUND: texture_2d<f32>;
#include "sphere/find.wgsl"
#include "render/globe_look.wgsl"

const PI = 3.14159265358979;
const R = 0.5;
const MOST = 320;

fn air_at(p: vec3<f32>) -> f32 {
  let l = length(p);
  return textureSampleLevel(AIR, WRAP, vec3<f32>(globe_map_place(p / l), (l - R) / C.gh.x), 0.0).r;
}

// The contour levels are evenly spaced on the color scale here, or for a field of either sign to both sides of zero
// (in the other views they are even in log |value|, which puts most surfaces of a wind or a vorticity in calm air).
// Which levels a value lies between, counted from the least |value|: 0 below the first, negative below zero.
fn band(x: f32) -> f32 {
  let z = C.gh.y;
  if (z < 0.0) { return min(floor(x * (C.k.x + 1.0)), C.k.x); }
  let k = min(floor(abs(x - z) / max(z, 1.0 - z) * (C.k.x + 1.0)), C.k.x);
  return select(k, -k, x < z);
}
// The place of level k on the color scale, 0 to 1.
fn band_at(k: f32) -> f32 {
  let z = C.gh.y;
  return select(z + max(z, 1.0 - z) * k / (C.k.x + 1.0), k / (C.k.x + 1.0), z < 0.0);
}

fn ruled(a: f32, w: f32) -> f32 {
  let step = PI / 6.0;
  let d = abs(a / step - round(a / step)) * step;
  return 1.0 - smoothstep(0.5, 1.3, d / max(w, 1.0e-6));
}

@fragment
fn fs(in: VOut) -> @location(0) vec4<f32> {
  let ro = C.eye.xyz;
  let rd = normalize(C.fwd.xyz + in.uv.x * C.p.y * C.p.x * C.right.xyz + in.uv.y * C.p.x * C.up.xyz);
  let b = dot(ro, rd);
  let q = length(ro - b * rd);
  let pixel = max(-b, 1.0e-3) * C.o.y;
  let hits = b < 0.0 && dot(ro, ro) > R * R;
  let cover = select(0.0, clamp((R - q) / pixel + 0.5, 0.0, 1.0), hits);
  let tg = -b - sqrt(max(R * R - q * q, 0.0));
  let g = normalize(ro + tg * rd);
  // (Before any return: derivatives need every pixel.)
  let gx = dpdx(g);
  let gy = dpdy(g);
  // The ground: plain, with its graticule, darker toward the edge.
  let pale = dot(C.bg.rgb, vec3<f32>(1.0)) > 1.5;
  var ground = C.bg.rgb;
  if (cover > 0.0) {
    let facing = clamp(-dot(g, rd), 0.0, 1.0);
    let rc = max(sqrt(max(1.0 - g.z * g.z, 0.0)), 1.0e-4);
    let e = vec3<f32>(-g.y, g.x, 0.0) / rc;
    let n = cross(g, e);
    let lat = asin(clamp(g.z, -1.0, 1.0));
    let line = max(ruled(lat, length(vec2<f32>(dot(n, gx), dot(n, gy)))), ruled(atan2(g.y, g.x), length(vec2<f32>(dot(e, gx), dot(e, gy))) / rc) * step(abs(lat), 1.4));
    ground = select(vec3<f32>(0.13, 0.155, 0.2), vec3<f32>(0.78, 0.8, 0.83), pale);
    if (C.gh.z > 0.0) { ground = relieved(ground, g, C.up.xyz - C.right.xyz, max(length(gx), length(gy))); }
    ground = mix(ground, select(vec3<f32>(0.75), vec3<f32>(0.3), pale), 0.35 * line * C.bg.w * smoothstep(0.05, 0.3, facing));
    ground *= (0.45 + 0.55 * sqrt(facing)) * daylight(g);
  }
  let behind = mix(C.bg.rgb, ground, cover);
  let top = R + C.gh.x;
  if (q >= top) { return vec4<f32>(behind, 1.0); }
  let half_ = sqrt(top * top - q * q);
  let t0 = max(-b - half_, 0.0);
  // (At the ground's edge, which covers part of the pixel, the ray goes on behind it.)
  let edge = cover > 0.0 && cover < 1.0;
  let t1 = select(-b + half_, tg, cover >= 1.0);
  if (t1 <= t0) { return vec4<f32>(behind, 1.0); }

  // Steps short against both the shell and the map's texels, longer only along the longest rays.
  let steps = clamp(ceil((t1 - t0) / clamp(C.gh.x / 80.0, 0.0004, 0.003)), 1.0, f32(MOST));
  let ds = (t1 - t0) / steps;
  // The fog's opacity is that of the whole height of the air: stretching it does not thicken it.
  let dense = 0.06 * C.p.z / C.gh.x;
  let jitter = fract(52.9829189 * fract(dot(in.pos.xy, vec2<f32>(0.06711056, 0.00583715))));
  let light = normalize(0.5 * C.up.xyz - 0.35 * C.right.xyz - C.fwd.xyz);
  var col = vec3<f32>(0.0);
  var alpha = 0.0;
  var t = t0 + jitter * ds;
  var was = air_at(ro + rd * t0);
  var tw = t0;
  var met = !edge;
  for (var i = 0; i < i32(steps); i++) {
    if (!met && t > -b) {
      met = true;
      col += (1.0 - alpha) * cover * ground;
      alpha += (1.0 - alpha) * cover;
    }
    let x = air_at(ro + rd * t);
    if (C.k.x > 0.0) {
      let s0 = band(was);
      let s1 = band(x);
      if (s0 != s1) {
        let s = select(s1, s0, abs(s0) > abs(s1));
        let at = band_at(s);
        let h = ro + rd * mix(tw, t, clamp((at - was) / select(x - was, 1.0e-9, x == was), 0.0, 1.0));
        let up = normalize(h);
        let east = normalize(cross(vec3<f32>(0.0, 0.0, 1.0), up) + vec3<f32>(1.0e-6, 0.0, 0.0));
        let north = cross(up, east);
        // Its slope, over a texel or two of the map and of the height.
        let w = 0.012 / globe_zoom_at(up);
        let wz = 0.05 * C.gh.x;
        let grad = east * (air_at(h + w * east) - air_at(h - w * east)) / w + north * (air_at(h + w * north) - air_at(h - w * north)) / w
          + up * (air_at(up * min(length(h) + wz, top)) - air_at(up * max(length(h) - wz, R))) / wz;
        let nn = grad / max(length(grad), 1.0e-9);
        let lit = 0.35 + 0.65 * abs(dot(nn, light)) + 0.2 * pow(abs(dot(nn, normalize(light - rd))), 24.0);
        let lit_ = lit * daylight(up);
        let a = C.fwd.w * (1.0 - alpha) * select(1.0, 0.5, C.k.w > 0.0 && C.k.w != abs(s));
        col += a * lit_ * textureSampleLevel(TF, S, vec2<f32>(at, 0.5), 0.0).rgb;
        alpha += a;
      }
    }
    if (C.sc.w != 0.0) {
      let c = textureSampleLevel(TF, S, vec2<f32>(x, 0.5), 0.0);
      let z = C.gh.y;
      let op = select(c.a, textureSampleLevel(TF, S, vec2<f32>(abs(x - z) / max(max(z, 1.0 - z), 1.0e-6), 0.5), 0.0).a, z >= 0.0);
      let a = (1.0 - alpha) * (1.0 - exp(-op * dense * ds));
      col += a * daylight(normalize(ro + rd * t)) * c.rgb;
      alpha += a;
    }
    if (alpha > 0.995) { break; }
    was = x;
    tw = t;
    t += ds;
  }
  return vec4<f32>(col + (1.0 - alpha) * select(behind, C.bg.rgb, edge), 1.0);
}
