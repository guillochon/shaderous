// A planet as it looks from space (renderer.ts spaceView): land and sea in the colors of their height and depth, white clouds where the
// air is damp, the rain over them, and the haze of the air at the horizon. The camera is the globe's (render/globe.wgsl).
//
// The run knows how damp the air of a cell is, not its clouds: a cell is tens of kilometers wide. Clouds are drawn where the relative
// humidity of the high, middle or low air is high, and small ones are noise that thickens with the low air's and drifts with the wind.
#include "render/camera.wgsl"
@group(0) @binding(4) var GLOBE: texture_2d<f32>;   // height (m), and the share of land
struct Find {
  n: vec4<u32>,
  tri: array<vec4<f32>, 60>,
  zoom: vec4<f32>,
}
@group(0) @binding(5) var<uniform> FIND: Find;
@group(0) @binding(6) var WIND: texture_3d<f32>;
@group(0) @binding(7) var GROUND: texture_2d<f32>;
@group(0) @binding(8) var REP: sampler;
@group(0) @binding(9) var SKY: texture_3d<f32>;     // sphere/air/sky_map.wgsl
@group(0) @binding(10) var CARRY: texture_2d<f32>;  // sphere/air/sky_wind.wgsl
@group(0) @binding(11) var NOISE: texture_3d<f32>;
@group(0) @binding(12) var FINE: texture_2d<f32>;   // GLOBE's, finer, 100 to 40 degrees west and 5 to 50 north
#include "sphere/find.wgsl"
#include "render/cell_lines.wgsl"
#include "render/globe_look.wgsl"
// C.gh here: the time (days), the planet's radius (km), and 1 where there are clouds.

const PI = 3.14159265358979;
fn ss(a: f32, b: f32, v: f32) -> f32 { return smoothstep(a, b, v); }

// A cubic B-spline through a texture's texels, by four looks between them: it shows none of their edges.
struct Spline { lo: vec2<f32>, hi: vec2<f32>, w: vec2<f32> }
fn spline(uv: vec2<f32>, size: vec2<f32>) -> Spline {
  let x = uv * size - 0.5;
  let i = floor(x);
  let f = x - i;
  let g = 1.0 - f;
  let w0 = g * g * g / 6.0;
  let w1 = (4.0 + 3.0 * f * f * (f - 2.0)) / 6.0;
  let w3 = f * f * f / 6.0;
  let w2 = 1.0 - w0 - w1 - w3;
  // (Longitude goes around; latitude ends at the poles.)
  let a = (i - 0.5 + w1 / (w0 + w1)) / size;
  let b = (i + 1.5 + w3 / (w2 + w3)) / size;
  let end = 0.5 / size.y;
  return Spline(vec2<f32>(a.x, clamp(a.y, end, 1.0 - end)), vec2<f32>(b.x, clamp(b.y, end, 1.0 - end)), w2 + w3);
}
fn sky_at(p: vec3<f32>) -> vec4<f32> {
  let s = spline(globe_map_place(p), vec2<f32>(textureDimensions(SKY).xy));
  let low = mix(textureSampleLevel(SKY, REP, vec3<f32>(s.lo, 0.5), 0.0), textureSampleLevel(SKY, REP, vec3<f32>(s.hi.x, s.lo.y, 0.5), 0.0), s.w.x);
  let high = mix(textureSampleLevel(SKY, REP, vec3<f32>(s.lo.x, s.hi.y, 0.5), 0.0), textureSampleLevel(SKY, REP, vec3<f32>(s.hi, 0.5), 0.0), s.w.x);
  return mix(low, high, s.w.y);
}
// At level `lod` of its smaller copies: smooth where a texel is wider than a pixel.
fn ground_tex(t: texture_2d<f32>, uv: vec2<f32>, lod: f32) -> vec2<f32> {
  if (lod >= 1.0) { return textureSampleLevel(t, REP, uv, lod).xy; }
  let s = spline(uv, vec2<f32>(textureDimensions(t)));
  let near = mix(mix(textureSampleLevel(t, REP, s.lo, 0.0).xy, textureSampleLevel(t, REP, vec2<f32>(s.hi.x, s.lo.y), 0.0).xy, s.w.x), mix(textureSampleLevel(t, REP, vec2<f32>(s.lo.x, s.hi.y), 0.0).xy, textureSampleLevel(t, REP, s.hi, 0.0).xy, s.w.x), s.w.y);
  return mix(near, textureSampleLevel(t, REP, uv, 1.0).xy, max(lod, 0.0));
}
// The ground's height (m) and the share of land around a point, over some `wide` radians.
fn ground_at(p: vec3<f32>, wide: f32) -> vec2<f32> {
  if (textureDimensions(GLOBE).x == 1u) { return vec2<f32>(-4000.0, 0.0); }
  let lon = degrees(atan2(p.y, p.x));
  let lat = degrees(asin(clamp(p.z, -1.0, 1.0)));
  let arc = degrees(wide);
  var share = 0.0;
  if (textureDimensions(FINE).x > 1u) { share = ss(-99.8, -97.8, lon) * ss(-40.2, -42.7, lon) * ss(5.2, 7.0, lat) * ss(49.8, 48.0, lat); }
  var g = vec2<f32>(0.0);
  if (share < 1.0) { g = ground_tex(GLOBE, vec2<f32>((lon + 180.0) / 360.0 + 0.5 / 2160.0, (6.0 * (lat + 90.0) + 0.5) / 1081.0), log2(6.0 * arc)); }
  if (share > 0.0) { g = mix(g, ground_tex(FINE, (60.0 * vec2<f32>(lon + 100.0, lat - 5.0) + 0.5) / vec2<f32>(3601.0, 2701.0), log2(60.0 * arc)), share); }
  return g;
}

// (Ramps as chains of blends: an array indexed on the way would go to slow memory.)
fn sea_color(h: f32) -> vec3<f32> {
  var c = mix(vec3<f32>(0.024, 0.071, 0.173), vec3<f32>(0.031, 0.102, 0.235), ramp(-7000.0, -5000.0, h));
  c = mix(c, vec3<f32>(0.043, 0.149, 0.314), ramp(-5000.0, -3000.0, h));
  c = mix(c, vec3<f32>(0.063, 0.227, 0.408), ramp(-3000.0, -1000.0, h));
  c = mix(c, vec3<f32>(0.110, 0.361, 0.518), ramp(-1000.0, -200.0, h));
  c = mix(c, vec3<f32>(0.188, 0.502, 0.596), ramp(-200.0, -40.0, h));
  return mix(c, vec3<f32>(0.290, 0.596, 0.643), ramp(-40.0, 0.0, h));
}
// Green lowlands, brown and gray mountains; bare sand in the dry belts, and ice toward the poles and high up.
fn land_color(h: f32, p: vec3<f32>) -> vec3<f32> {
  var c = mix(vec3<f32>(0.290, 0.376, 0.227), vec3<f32>(0.314, 0.400, 0.235), ramp(0.0, 150.0, h));
  c = mix(c, vec3<f32>(0.408, 0.439, 0.275), ramp(150.0, 500.0, h));
  c = mix(c, vec3<f32>(0.494, 0.455, 0.322), ramp(500.0, 1200.0, h));
  c = mix(c, vec3<f32>(0.557, 0.494, 0.392), ramp(1200.0, 2500.0, h));
  c = mix(c, vec3<f32>(0.745, 0.714, 0.667), ramp(2500.0, 4000.0, h));
  let lat = degrees(asin(clamp(p.z, -1.0, 1.0)));
  let lon = degrees(atan2(p.y, p.x));
  let sahara = ss(13.0, 19.0, lat) * ss(37.0, 31.0, lat) * ss(-19.0, -15.0, lon) * ss(75.0, 55.0, lon);
  let outback = ss(-34.0, -29.0, lat) * ss(-16.0, -21.0, lat) * ss(112.0, 117.0, lon) * ss(148.0, 141.0, lon);
  c = mix(c, vec3<f32>(0.70, 0.59, 0.42), 0.85 * max(sahara, 0.8 * outback));
  let greenland = ss(-74.0, -66.0, lon) * ss(-10.0, -20.0, lon) * ss(59.0, 63.0, lat) * ss(100.0, 900.0, h);
  let ice = max(max(ss(-61.0, -65.0, lat), ss(76.0, 82.0, lat)), max(greenland, ss(5600.0 - 60.0 * abs(lat), 6600.0 - 60.0 * abs(lat), h)));
  return mix(c, vec3<f32>(0.90, 0.93, 0.96), 0.92 * ice);
}
fn ramp(a: f32, b: f32, v: f32) -> f32 { return clamp((v - a) / (b - a), 0.0, 1.0); }
fn rain_color(dbz: f32) -> vec3<f32> {
  var c = mix(vec3<f32>(0.235, 0.588, 0.431), vec3<f32>(0.141, 0.690, 0.329), ramp(14.0, 22.0, dbz));
  c = mix(c, vec3<f32>(0.471, 0.808, 0.235), ramp(22.0, 30.0, dbz));
  c = mix(c, vec3<f32>(0.957, 0.886, 0.235), ramp(30.0, 36.0, dbz));
  c = mix(c, vec3<f32>(0.973, 0.588, 0.141), ramp(36.0, 42.0, dbz));
  c = mix(c, vec3<f32>(0.910, 0.212, 0.157), ramp(42.0, 48.0, dbz));
  c = mix(c, vec3<f32>(0.769, 0.094, 0.282), ramp(48.0, 54.0, dbz));
  return mix(c, vec3<f32>(0.871, 0.361, 0.839), ramp(54.0, 60.0, dbz));
}

// Noise of patches some `size` km wide and, each `fall` times as strong, ones down to a sixteenth of that or a pixel (`km`): about 1 in size.
fn patches(at: vec3<f32>, size: f32, fall: f32, km: f32) -> f32 {
  var p = at / (size * 16.0);
  var a = 1.0;
  var sum = 0.0;
  var all = 0.0;
  var wide = size;
  for (var o = 0; o < 5; o++) {
    let keep = ss(1.5, 5.0, wide / km);
    all += a * a;
    if (keep > 0.0) { sum += keep * a * (textureSampleLevel(NOISE, REP, p, 0.0).x - 0.5); }
    // (Turned from one to the next, so that the cube's repeats do not line up.)
    p = 2.03 * vec3<f32>(0.8 * p.x - 0.6 * p.y, 0.48 * p.x + 0.64 * p.y - 0.6 * p.z, 0.36 * p.x + 0.48 * p.y + 0.8 * p.z) + 0.37;
    a *= fall;
    wide *= 0.4926;
  }
  return NOISE_UNIT * sum / sqrt(all);
}
// One over the noise's own standard deviation (tests/unit/earth_view.test.ts).
const NOISE_UNIT = 10.5;
// The same, carried by the wind `u` (radians a day along the ground): two copies half a life apart, each faded out before the wind has stretched it.
fn carried(p: vec3<f32>, u: vec3<f32>, life: f32, size: f32, fall: f32, km: f32, seed: f32) -> f32 {
  var sum = 0.0;
  var all = 0.0;
  for (var j = 0; j < 2; j++) {
    let x = C.gh.x / life + 0.5 * f32(j);
    let age = fract(x) - 0.5;
    let w = 1.0 - 2.0 * abs(age);
    let turn = (floor(x) - 64.0 * floor(x / 64.0)) * 311.0 + 5000.0 * f32(j) + seed;
    if (w > 0.01) { sum += w * patches(C.gh.y * (p - u * (age * life)) + vec3<f32>(turn, 0.7 * turn, 0.3 * turn), size, fall, km); }
    all += w * w;
  }
  return sum / sqrt(all);
}

// Clouds over a point: how much of the ground each deck hides, and how high they pile up (`top`).
struct Clouds { all: f32, deck: f32, top: f32, dbz: f32 }
fn clouds_at(p: vec3<f32>, km: f32) -> Clouds {
  let s = sky_at(p);
  let c = spline(vec2<f32>(atan2(p.y, p.x) / (2.0 * PI) + 0.5, asin(clamp(p.z, -1.0, 1.0)) / PI + 0.5), vec2<f32>(textureDimensions(CARRY)));
  let w = mix(mix(textureSampleLevel(CARRY, REP, c.lo, 0.0), textureSampleLevel(CARRY, REP, vec2<f32>(c.hi.x, c.lo.y), 0.0), c.w.x), mix(textureSampleLevel(CARRY, REP, vec2<f32>(c.lo.x, c.hi.y), 0.0), textureSampleLevel(CARRY, REP, c.hi, 0.0), c.w.x), c.w.y);
  // (In a storm the texture fades out: only the wind far around it carries it.)
  let quiet = 1.0 - ss(11.0, 19.0, w.z);
  let e = globe_east(p);
  let u = w.x * e + w.y * cross(p, e);
  let big = quiet * carried(p, u, 0.9, 150.0, 0.71, km, 77.0);
  let thin = quiet * carried(p, u, 0.9, 110.0, 0.54, km, 400.0);
  let mm = max(s.w, 0.0) * max(s.w, 0.0) / 24.0;
  let dbz = 10.0 * log2(200.0 * pow(max(mm, 1.0e-3), 1.6)) * 0.30103;
  let core = ss(20.0, 38.0, dbz);
  let a1 = 0.90 * ss(0.36, 0.95, s.x + 0.055 * thin);
  let a2 = 0.82 * ss(0.44, 0.95, s.y + 0.06 * big) * (0.30 + 0.70 * ss(0.42, 0.78, s.x));
  // Fair-weather cumulus: puffs over the share of the sky that the damp of the lowest 3 km gives.
  let part = 0.75 * ss(0.46, 0.86, s.z + 0.05 * big);
  var a3 = 0.0;
  if (part > 0.02) { a3 = 0.94 * ss(-0.2, 2.9, quiet * carried(p, u, 0.5, 34.0, 0.62, km, 0.0) + 0.75 * big + (part - 0.66) * 3.6) * ss(0.02, 0.2, part); }
  let open = (1.0 - a1) * (1.0 - a2);
  let deck = 1.0 - open * (1.0 - core);
  let all = 1.0 - open * (1.0 - a3) * (1.0 - 0.95 * core);
  let puffs = a3 * (0.25 + 0.75 * quiet) * (1.0 - 0.6 * deck);
  return Clouds(1.0 - (1.0 - all) * (1.0 - 0.75 * ss(0.35, 0.8, deck)), deck, 0.38 * puffs * (1.0 - deck) + 6.0 * a2 + 12.0 * a1 * s.x + 4.0 * core, dbz);
}

@fragment
fn fs(in: VOut) -> @location(0) vec4<f32> {
  let ro = C.eye.xyz;
  let rd = normalize(C.fwd.xyz + in.uv.x * C.p.y * C.p.x * C.right.xyz + in.uv.y * C.p.x * C.up.xyz);
  const R = 0.5;
  let b = dot(ro, rd);
  let q = length(ro - b * rd);
  let pixel = max(-b, 1.0e-3) * C.o.y;
  let cover = clamp((R - q) / pixel + 0.5, 0.0, 1.0);
  let t = -b - sqrt(max(R * R - q * q, 0.0));
  let p = normalize(ro + t * rd);
  let px_ = dpdx(p);
  let py_ = dpdy(p);
  // Beyond the planet: the glow of its air against the dark.
  let air = vec3<f32>(0.36, 0.60, 0.98);
  let over = max(q / R - 1.0, 0.0);
  var sky = air * (0.62 * exp(-over / 0.012) + 0.10 * exp(-over / 0.05)) + vec3<f32>(0.008, 0.012, 0.024);
  if (C.bg.r > 0.5 || b >= 0.0) { sky = C.bg.rgb; }
  if (cover <= 0.0 || b >= 0.0 || dot(ro, ro) <= R * R) { return vec4<f32>(sky, 1.0); }
  let facing = clamp(-dot(p, rd), 0.0, 1.0);
  // A pixel's width on the ground (radians); more where it is seen aslant.
  let wide = t * C.o.y / R / max(sqrt(facing), 0.15);
  let km = wide * C.gh.y;
  // The light comes from the picture's upper left.
  let side = C.up.xyz - C.right.xyz;
  let from_ = normalize(side - dot(side, p) * p + 1.0e-6 * globe_east(p));

  let g = ground_at(p, wide);
  var col = vec3<f32>(0.0);
  {
    let e = globe_east(p);
    let n = cross(p, e);
    // The slope, over a pixel or a kilometer; and how fast land turns to sea, for a coast one pixel wide.
    let d = max(wide, 1.0 / C.gh.y);
    let ge = ground_at(normalize(p + d * e), wide);
    let gn = ground_at(normalize(p + d * n), wide);
    let land = g.y > 0.5;
    let up = select(vec2<f32>(ge.x, gn.x) - g.x, max(vec2<f32>(ge.x, gn.x), vec2<f32>(0.0)) - max(g.x, 0.0), land) / (1000.0 * C.gh.y * d);
    let steep = select(6.0, 13.0, land) * (up.x * e + up.y * n);
    let lit = (0.72 - 0.78 * dot(steep, from_)) / sqrt(1.0 + dot(steep, steep)) / 0.72;
    let edge = max(length(vec2<f32>(ge.y, gn.y) - g.y) * wide / d, 1.0e-4);
    let m = clamp((g.y - 0.5) / edge + 0.5, 0.0, 1.0);
    let sea = sea_color(min(g.x, -1.0)) * (0.55 + 0.45 * clamp(lit, 0.4, 1.6));
    col = mix(sea, land_color(max(g.x, 1.0), p) * clamp(lit, 0.45, 1.6), m);
  }
  if (C.gh.z > 0.0) {
    let k = clouds_at(p, km);
    // Toward the light: what stands there shades this place, and a cloud that rises away from it is bright.
    let away = max(14.0, km);
    let o = clouds_at(normalize(p + (away / C.gh.y) * from_), km);
    let bump = clamp(1.0 + 5.1 * (k.top - o.top) / away, 0.84, 1.08);
    let sh = 1.0 + (bump - 1.0) * (1.0 - 0.65 * k.deck);
    col *= 1.0 - 0.35 * o.all * (1.0 - k.all);
    col = mix(col, vec3<f32>(0.985, 0.99, 1.0) * sh * (0.95 + 0.04 * k.all), k.all);
    col = mix(col, rain_color(k.dbz) * (0.55 + 0.45 * sh), 0.34 * ss(20.0, 38.0, k.dbz));
  }
  if (C.r.x >= 2.0) {
    let f = globe_find(p);
    let d = vec3<f32>(dot(p, f.a), dot(p, f.b), dot(p, f.c));
    let near_a = d.x >= d.y && d.x >= d.z;
    let near_b = !near_a && d.y >= d.z;
    let own = select(select(f.c, f.b, near_b), f.a, near_a);
    let o1 = select(f.a, f.b, near_a);
    let o2 = select(f.c, f.b, !near_a && !near_b);
    col = cell_inked(col, max(globe_line(p, px_, py_, own, o1), globe_line(p, px_, py_, own, o2)) * smoothstep(0.1, 0.25, facing));
  }
  // Less light toward the horizon, and more air in front.
  let haze = 0.62 * pow(1.0 - facing, 3.2);
  col = (col * (0.60 + 0.40 * sqrt(facing)) * (1.0 - haze) + air * haze) * daylight(p);
  if (C.gl.w > 0.0) { col = arrowed(col, globe_arrow(p, pixel / R) * smoothstep(0.1, 0.3, facing)); }
  return vec4<f32>(mix(sky, clamp(col, vec3<f32>(0.0), vec3<f32>(1.0)), cover), 1.0);
}
