// A layer of fluid on a planet (Problem.globe), drawn as a globe: the sphere in the middle of the
// view's box, as wide as the box, under the same camera as the volume view. Each pixel finds the
// grid's own cell under it (sphere/find.wgsl), and takes its value from the map of longitude and
// latitude that the slice pass wrote, at the cell's center: the cells show as they are, hexagons
// of one color each, and no pole shows in the picture.
#include "render/camera.wgsl"
@group(0) @binding(4) var MAP: texture_2d<f32>;
struct Find {
  n: vec4<u32>,
  tri: array<vec4<f32>, 60>,
}
@group(0) @binding(5) var<uniform> FIND: Find;
@group(0) @binding(6) var WIND: texture_3d<f32>;    // (the depth, or the pressure at the ground, times (1, the wind east, north))
@group(0) @binding(7) var GROUND: texture_2d<f32>;
#include "sphere/find.wgsl"
#include "render/cell_lines.wgsl"
#include "render/globe_look.wgsl"

const PI = 3.14159265358979;

fn map_at(p: vec3<f32>) -> vec4<f32> {
  let side = vec2<f32>(textureDimensions(MAP));
  let st = vec2<f32>(atan2(p.y, p.x) / (2.0 * PI) + 0.5, asin(clamp(p.z, -1.0, 1.0)) / PI + 0.5);
  return textureLoad(MAP, clamp(vec2<i32>(floor(st * side)), vec2<i32>(0), vec2<i32>(side) - 1), 0);
}

// How strongly a pixel lies on a line at the multiples of 30 degrees of an angle a that changes by w from pixel to pixel.
fn ruled(a: f32, w: f32) -> f32 {
  let step = PI / 6.0;
  let d = abs(a / step - round(a / step)) * step;
  return 1.0 - smoothstep(0.5, 1.3, d / max(w, 1.0e-6));
}

// What the contours are drawn of, at a cell's texel: log10 |value|, or on a linear scale the value.
fn contoured(m: vec4<f32>) -> f32 {
  if (C.sc.x != 0.0) { return m.b; }
  let a = pow(10.0, m.b);
  return select(a, -a, m.r < -C.sc.y / max(C.sc.z - C.sc.y, 1.0e-20));
}

@fragment
fn fs(in: VOut) -> @location(0) vec4<f32> {
  let ro = C.eye.xyz;
  let rd = normalize(C.fwd.xyz + in.uv.x * C.p.y * C.p.x * C.right.xyz + in.uv.y * C.p.x * C.up.xyz);
  const R = 0.5;
  let b = dot(ro, rd);
  // The ray's nearest point to the center, and how far inside the disk it passes, in pixels.
  let near = ro - b * rd;
  let q = length(near);
  let pixel = max(-b, 1.0e-3) * C.o.y;
  let cover = clamp((R - q) / pixel + 0.5, 0.0, 1.0);
  let t = -b - sqrt(max(R * R - q * q, 0.0));
  let p = normalize(ro + t * rd);
  // (Before any return: derivatives need every pixel.)
  let px_ = dpdx(p);
  let py_ = dpdy(p);
  if (cover <= 0.0 || b >= 0.0 || dot(ro, ro) <= R * R) { return vec4<f32>(C.bg.rgb, 1.0); }
  let f = globe_find(p);
  let d = vec3<f32>(dot(p, f.a), dot(p, f.b), dot(p, f.c));
  // The nearest of the triangle's three cells.
  let near_a = d.x >= d.y && d.x >= d.z;
  let near_b = !near_a && d.y >= d.z;
  let own = select(select(f.c, f.b, near_b), f.a, near_a);
  let ma = map_at(f.a);
  let mb = map_at(f.b);
  let mc = map_at(f.c);
  let m = select(select(mc, mb, near_b), ma, near_a);
  var col = textureSampleLevel(TF, S, vec2<f32>(m.r, 0.5), 0.0).rgb;
  let facing = clamp(-dot(p, rd), 0.0, 1.0);
  if (C.gh.z > 0.0) { col *= relief(p, C.up.xyz - C.right.xyz); }
  // The cells' sides, with the other two of the three.
  if (C.r.x >= 2.0) {
    let o1 = select(f.a, f.b, near_a);
    let o2 = select(f.c, f.b, !near_a && !near_b);
    // (None at the disk's edge, where the next pixel may miss the globe.)
    col = cell_inked(col, max(globe_line(p, px_, py_, own, o1), globe_line(p, px_, py_, own, o2)) * smoothstep(0.1, 0.25, facing));
  }
  // Contours: of the value blended between the three cells' centers (its log10 on a logarithmic
  // scale; a field of either sign by the value itself, whose log runs off where it crosses zero).
  if (C.k.x > 0.0) {
    let v0 = f.b - f.a;
    let v1 = f.c - f.a;
    let nn = cross(v0, v1);
    let on = p * (dot(f.a, nn) / dot(p, nn));
    let wb = dot(cross(on - f.a, v1), nn) / dot(nn, nn);
    let wc = dot(cross(v0, on - f.a), nn) / dot(nn, nn);
    let x = vec3<f32>(contoured(ma), contoured(mb), contoured(mc));
    let v = x.x + wb * (x.y - x.x) + wc * (x.z - x.x);
    let flat_ = C.sc.x == 0.0;
    let lg = select(v, log(max(abs(v), 1.0e-30)) * 0.4342944819, flat_);
    // Its slope along the ground, level spacings per pixel.
    let k = (C.k.x + 1.0) / max(C.k.z - C.k.y, 1.0e-6);
    let grad = ((x.y - x.x) * cross(v1, nn) + (x.z - x.x) * cross(nn, v0)) / dot(nn, nn);
    let per = select(1.0, 0.4342944819 / max(abs(v), 1.0e-30), flat_);
    let fw = max(length(grad) * per * k * pixel / R, 1.0e-6);
    let level = (lg - C.k.y) * k;
    let kl = round(level);
    let px = abs(level - kl) / fw;
    let neg = flat_ && v < 0.0;
    let a = select(0.0, (1.0 - smoothstep(0.5, 1.25, px)) * (1.0 - smoothstep(0.2, 0.4, fw)), kl >= 1.0 && kl <= C.k.x);
    let lc = level_color(kl, neg);
    let ink = select(vec3<f32>(0.95), vec3<f32>(0.05), dot(lc, vec3<f32>(0.299, 0.587, 0.114)) > 0.5);
    col = mix(col, ink, 0.85 * a);
  }
  // The graticule, every 30 degrees; the meridians stop short of the poles.
  let lat = asin(clamp(p.z, -1.0, 1.0));
  let rc = max(sqrt(max(1.0 - p.z * p.z, 0.0)), 1.0e-4);
  let e = vec3<f32>(-p.y, p.x, 0.0) / rc;
  let n = cross(p, e);
  let grid = max(ruled(lat, length(vec2<f32>(dot(n, px_), dot(n, py_)))), ruled(atan2(p.y, p.x), length(vec2<f32>(dot(e, px_), dot(e, py_))) / rc) * step(abs(lat), 1.4));
  col = mix(col, vec3<f32>(0.85), 0.22 * grid * C.bg.w * smoothstep(0.05, 0.3, facing));
  col *= daylight(p);
  if (C.gl.w > 0.0) { col = arrowed(col, globe_arrow(p, pixel / R) * smoothstep(0.1, 0.3, facing)); }
  // Darker toward the edge, so that the disk reads as a ball.
  col *= 0.55 + 0.45 * sqrt(facing);
  return vec4<f32>(mix(C.bg.rgb, col, cover), 1.0);
}
