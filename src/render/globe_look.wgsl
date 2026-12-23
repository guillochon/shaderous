// What a planet's views draw over their colors (ViewState.arrows, relief, night): shared by the globe, its flat map and the air in
// depth. C.gh.z is how steep the relief is drawn (0 for none) and C.gh.w what it is of (the height of a shore, for the ground: 0 for the layer's own surface);
// C.gl.xy is the direction of the star over the equator, C.gl.z 1 to darken the night, and C.gl.w the wind of the longest arrow (0 for none).
fn globe_texel(p: vec3<f32>, side: vec2<f32>) -> vec2<i32> {
  return clamp(vec2<i32>(floor(globe_map_place(p) * side)), vec2<i32>(0), vec2<i32>(side) - 1);
}
fn globe_east(p: vec3<f32>) -> vec3<f32> {
  return select(vec3<f32>(0.0, 1.0, 0.0), normalize(vec3<f32>(-p.y, p.x, 0.0)), dot(p.xy, p.xy) > 1.0e-10);
}

fn cell_height(p: vec3<f32>) -> f32 {
  if (C.gh.w > 0.0) { return textureLoad(GROUND, globe_texel(p, vec2<f32>(textureDimensions(GROUND))), 0).x; }
  return textureLoad(WIND, vec3<i32>(globe_texel(p, vec2<f32>(textureDimensions(WIND).xy)), 0), 0).x;
}
// The height at a point, straight between the three cells around it.
fn globe_height(p: vec3<f32>) -> f32 {
  let f = globe_find(p);
  let v0 = f.b - f.a;
  let v1 = f.c - f.a;
  let nn = cross(v0, v1);
  let on = p * (dot(f.a, nn) / dot(p, nn)) - f.a;
  let wb = dot(cross(on, v1), nn) / dot(nn, nn);
  let wc = dot(cross(v0, on), nn) / dot(nn, nn);
  return (1.0 - wb - wc) * cell_height(f.a) + wb * cell_height(f.b) + wc * cell_height(f.c);
}
// A color as the ground at p is lit, 1 where it is level, by a light from the direction `from_` over the horizon, with the shore drawn in
// where the ground crosses its height. The slope is taken across two cells, so that no cell shows as a facet. `pixel`: radians of one.
fn relieved(col: vec3<f32>, p: vec3<f32>, from_: vec3<f32>, pixel: f32) -> vec3<f32> {
  let d = 1.107 / f32(FIND.n.x) / globe_zoom_at(p);
  let e = d * globe_east(p);
  let n = cross(p, e);
  let slope = (e * (globe_height(normalize(p + e)) - globe_height(normalize(p - e))) + n * (globe_height(normalize(p + n)) - globe_height(normalize(p - n)))) / (2.0 * d * d);
  let g = slope * C.gh.z;
  let side = from_ - dot(from_, p) * p;
  let light = normalize(0.75 * p + 0.66 * side / max(length(side), 1.0e-6));
  let lit = col * clamp(dot(normalize(p - g), light) / dot(p, light), 0.25, 1.35);
  if (C.gh.w <= 0.0) { return lit; }
  let away = abs(globe_height(p) - C.gh.w) / max(length(slope) * pixel, 1.0e-20);
  return mix(lit, vec3<f32>(select(0.85, 0.1, dot(lit, vec3<f32>(0.299, 0.587, 0.114)) > 0.55)), 0.75 * (1.0 - smoothstep(0.4, 1.4, away)));
}

// The share of its light that a place keeps, by how high the star stands there: a third in the night, with a narrow dusk.
fn daylight(p: vec3<f32>) -> f32 {
  return select(1.0, mix(0.3, 1.0, smoothstep(-0.1, 0.1, dot(p.xy, C.gl.xy))), C.gl.z > 0.0);
}

fn segment(p: vec2<f32>, a: vec2<f32>, b: vec2<f32>) -> f32 {
  let ab = b - a;
  return length(p - a - ab * clamp(dot(p - a, ab) / dot(ab, ab), 0.0, 1.0));
}
// An arrow centered on 0 along x, `long` pixels from end to end: x how much of its line a pixel holds, y of the dark edge around it.
fn arrow(p: vec2<f32>, long: f32) -> vec2<f32> {
  if (long < 7.0) { return vec2<f32>(0.0); }
  let tip = vec2<f32>(0.5 * long, 0.0);
  let head = clamp(0.35 * long, 4.0, 9.0);
  let q = vec2<f32>(p.x, abs(p.y));
  let d = min(segment(p, -tip, tip), segment(q, tip, tip + head * vec2<f32>(-0.85, 0.5)));
  return vec2<f32>(1.0 - smoothstep(0.5, 1.3, d), 1.0 - smoothstep(1.4, 2.8, d));
}
// The spacing of the arrows (radians) at `pixel` radians a pixel: a power of two of 30 degrees, 36 to 72 pixels.
fn arrow_gap(pixel: f32) -> f32 { return 0.52359877560 * exp2(min(ceil(log2(36.0 * pixel / 0.52359877560)), 0.0)); }
// The wind east and north at a place, and the share of the gap that its arrow fills: as the root of the speed, so that a gentle wind shows too.
fn arrow_wind(lon: f32, lat: f32) -> vec3<f32> {
  let side = vec2<f32>(textureDimensions(WIND).xy);
  let u = textureLoad(WIND, vec3<i32>(globe_texel(vec3<f32>(cos(lat) * cos(lon), cos(lat) * sin(lon), sin(lat)), side), 0), 0);
  let v = u.yz / u.x;
  return vec3<f32>(v, 0.9 * sqrt(min(length(v) / C.gl.w, 1.0)));
}
// The arrow nearest to a point of the globe. No arrow reaches past half the gap, so there is only one to draw.
fn globe_arrow(p: vec3<f32>, pixel: f32) -> vec2<f32> {
  let gap = arrow_gap(pixel);
  let row = floor(asin(clamp(p.z, -1.0, 1.0)) / gap);
  let lat = (row + 0.5) * gap;
  if (abs(lat) > 1.5707) { return vec2<f32>(0.0); }
  let many = max(round(6.28318530718 * cos(lat) / gap), 3.0);
  let shift = 0.5 * (row - 2.0 * floor(0.5 * row));
  let lon = (round(atan2(p.y, p.x) * many / 6.28318530718 - shift) + shift) * 6.28318530718 / many;
  let w = arrow_wind(lon, lat);
  let a = vec3<f32>(cos(lat) * cos(lon), cos(lat) * sin(lon), sin(lat));
  let e = vec3<f32>(-sin(lon), cos(lon), 0.0);
  let along = normalize(w.x * e + w.y * cross(a, e) + vec3<f32>(1.0e-12));
  let d = p - a;
  return arrow(vec2<f32>(dot(d, along), dot(d, cross(a, along))) / pixel, w.z * gap / pixel);
}
// The same on the flat map, at longitude and latitude `at`.
fn map_arrow(at: vec2<f32>, pixel: f32) -> vec2<f32> {
  let gap = arrow_gap(pixel);
  let row = floor(at.y / gap);
  let shift = 0.5 * (row - 2.0 * floor(0.5 * row));
  let a = vec2<f32>((floor(at.x / gap - shift) + 0.5 + shift) * gap, (row + 0.5) * gap);
  let w = arrow_wind(a.x, a.y);
  let along = normalize(vec2<f32>(w.x / cos(a.y), w.y) + vec2<f32>(1.0e-12, 0.0));
  let d = (at - a) / pixel;
  return arrow(vec2<f32>(dot(d, along), along.x * d.y - along.y * d.x), w.z * gap / pixel);
}
fn arrowed(col: vec3<f32>, a: vec2<f32>) -> vec3<f32> { return mix(mix(col, vec3<f32>(0.05), 0.55 * a.y), vec3<f32>(0.97), a.x); }
