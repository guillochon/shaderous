// Shared by the ray-marcher and the slice view: camera block and a fullscreen triangle.
struct Cam {
  // The slice view at zoom 1, in units of its width: eye.w how far its middle sits left of
  // the canvas's middle, right.w and up.w half the canvas's width and height.
  eye: vec4<f32>,
  right: vec4<f32>,
  up: vec4<f32>,
  fwd: vec4<f32>,   // w: volume view, opacity of the isosurfaces
  p: vec4<f32>,   // tan(fov / 2), aspect, opacity scale, samples across the box
  q: vec4<f32>,   // slice axis, slice position in [0, 1), cells per side, cells along z
  r: vec4<f32>,   // 1 to outline the blocks of an adaptive mesh, slice zoom, slice view center in [0, 1]^2
  k: vec4<f32>,   // contours (isosurfaces in the volume view): how many (0 for none), log10 of the range they divide, the one highlighted (0 for none)
  sc: vec4<f32>,  // the color scale: 1 if logarithmic, its ends (in log10 when logarithmic); w: volume view, 1 to draw the gas as fog
  bg: vec4<f32>,  // the background color; w: volume view, 1 to outline the box
  mir: vec4<f32>, // 1 along the axes drawn with their mirror images (renderer.ts mirrorShown)
  o: vec4<f32>,   // x: volume view, 1 for isosurfaces of the trilinear log field (exact), 0 of the value smoothed by a cubic B-spline; y: a pixel's height over its distance
  tb: vec4<f32>,  // volume view: the ball of the tool in hand (center in the view's box, [-0.5, 0.5]^3; radius, 0 for none): the contour levels are drawn on its surface
  cy: vec4<f32>,  // an (R, z) run (renderer.ts cylCam): x 1 for the slice mirrored across the axis, 2 for the volume revolved about it, 3 for a globe's map of longitude and latitude (half as tall as wide); y 1 for a field odd across the axis
  gh: vec4<f32>,  // volume view, lensed (render/rays_kerr.wgsl; renderer.ts lensOf): the hole's place in the view's box, and its mass in the box's units
  gl: vec4<f32>,  // ... its spin (a, in the box's units), the sky (0 none, 1 a grid, 2 stars), 1 where the rays are light's paths. On a planet both are render/globe_look.wgsl's
}

// The mirrored slice of an (R, z) run (C.cy.x == 1): the point sd of the view's square (R from
// -R_max to R_max, z the middle half of its height) as fractions of the computed half-plane, and
// z: 1 on the grid at R >= 0, -1 on it at R < 0, 0 off it. renderer.ts axisFold() on the CPU.
fn cyl_fold(sd: vec2<f32>) -> vec3<f32> {
  let st = vec2<f32>(abs(2.0 * sd.x - 1.0), 2.0 * sd.y - 0.5);
  let on = sd.x >= 0.0 && sd.x < 1.0 && st.y >= 0.0 && st.y < 1.0;
  return vec3<f32>(clamp(st, vec2<f32>(0.0), vec2<f32>(0.9999999)), select(0.0, select(1.0, -1.0, sd.x < 0.5), on));
}

// A point of the view's box [-0.5, 0.5]^3 as a point of the computed box: folded back across the
// planes of symmetry where the mirror images are shown (the view's box is then the whole).
fn mirror_fold(p: vec3<f32>) -> vec3<f32> {
  return select(p, 2.0 * abs(p) - 0.5, C.mir.xyz != vec3<f32>(0.0));
}
@group(0) @binding(0) var<uniform> C: Cam;
@group(0) @binding(1) var VOL: texture_3d<f32>;
@group(0) @binding(2) var TF: texture_2d<f32>;
@group(0) @binding(3) var S: sampler;

struct VOut {
  @builtin(position) pos: vec4<f32>,
  @location(0) uv: vec2<f32>,    // [-1, 1], y up
}

@vertex
fn vs(@builtin(vertex_index) i: u32) -> VOut {
  let p = vec2<f32>(f32((i << 1u) & 2u), f32(i & 2u)) * 2.0 - 1.0;
  return VOut(vec4<f32>(p, 0.0, 1.0), p);
}


// The color of contour level k (counted from 1): C.k.x levels evenly spaced in log10 |value| from
// C.k.y to C.k.z, the ends left out. `neg`: the level of a field of either sign taken below zero.
fn level_color(k: f32, neg: bool) -> vec3<f32> {
  return textureSampleLevel(TF, S, vec2<f32>(level_at(k, neg), 0.5), 0.0).rgb;
}
// Where contour level k lies on the color scale, 0 to 1.
fn level_at(k: f32, neg: bool) -> f32 {
  let lg = C.k.y + k * (C.k.z - C.k.y) / (C.k.x + 1.0);
  var x = select(pow(10.0, lg), -pow(10.0, lg), neg);
  if (C.sc.x != 0.0) { x = lg; }
  return clamp((x - C.sc.y) / max(C.sc.z - C.sc.y, 1.0e-20), 0.0, 1.0);
}
// Obstacles: the field volume holds -1 in solid cells.
const SOLID = vec3<f32>(0.34, 0.37, 0.43);
