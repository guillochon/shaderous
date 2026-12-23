// Slice and projection views: the 2D map the slice or projection pass made (render/project.wgsl),
// one screen texel block per cell of the finest level (no interpolation), for comparing against
// reference plots.
#include "render/camera.wgsl"

// r: the value as the transfer function reads it (-1 for a solid); b: log10 |value|; a: the side
// of the cell, in texels.
@group(0) @binding(4) var MAP: texture_2d<f32>;
// A globe's lookup of the cell at a point (zeros for any other run).
struct Find {
  n: vec4<u32>,
  tri: array<vec4<f32>, 60>,
  zoom: vec4<f32>,
}
@group(0) @binding(5) var<uniform> FIND: Find;
// Cells along a block's side (amr/grid.wgsl BS).
const BLOCK = 16.0;
@group(0) @binding(6) var WIND: texture_3d<f32>;
@group(0) @binding(7) var GROUND: texture_2d<f32>;
#include "sphere/find.wgsl"
#include "render/cell_lines.wgsl"
#include "render/globe_look.wgsl"

// A contour line at a pixel: how strongly the pixel lies on it, and the ink it is drawn in.
struct Line {
  a: f32,
  ink: vec3<f32>,
}

// The contour under the pointer (Renderer.hoverLevel): drawn wider, in a color of its own.
const HOVER_INK = vec3<f32>(0.2, 0.9, 1.0);

// The ink of the line at level k: dark if the level's own color is light, light if it is dark,
// so a line keeps one ink along its whole length (choosing by the cell under each pixel flips
// it from cell to cell where the colors sit near the threshold). `neg`: the line is where the
// value is minus the level (a contour of |value| in a field of either sign).
fn ink(k: f32, neg: bool) -> vec3<f32> {
  let col = level_color(k, neg);
  return select(vec3<f32>(0.95), vec3<f32>(0.05), dot(col, vec3<f32>(0.299, 0.587, 0.114)) > 0.5);
}

// How strongly a pixel lies on a contour line: C.k.x levels, evenly spaced in log10 |value| from
// C.k.y to C.k.z, the end levels left out (so n lines fall inside the range). log10 |value| is
// smoothed over the 4 x 4 nearest cell centers with a cubic B-spline, whose slope is continuous
// across cell edges (bilinear interpolation bends every contour at each edge, scalloping it) and
// which never overshoots (so no ghost lines beside a shock); it may move a line by a fraction of
// a cell and smooth away bumps one cell wide. The cells are those of the grid, not the map's
// texels: on an adaptive mesh a coarse cell covers many texels of one value (the map's a holds
// its side), and the spline reads the centers of the cells the size of the one under the pixel,
// so a line may kink slightly where the level changes. The line is about a pixel wide at any
// zoom. Lines are left out within two cells of a solid, and fade where levels crowd within a few
// pixels. Called in uniform control flow (it takes derivatives). Renderer.contourAt() mirrors it.
fn bspline(t: f32) -> vec4<f32> {
  let s = 1.0 - t;
  return vec4<f32>(s * s * s, 3.0 * t * t * t - 6.0 * t * t + 4.0, -3.0 * t * t * t + 3.0 * t * t + 3.0 * t + 1.0, t * t * t) / 6.0;
}

fn contour(st: vec2<f32>, flip: bool) -> Line {
  // (Texels along each of the map's axes: a rectangular grid's map is not square, gridDims.)
  let side = vec2<i32>(textureDimensions(MAP));
  let top = side - 1;
  // The side of the cell under the pixel, in texels.
  let cell = max(textureLoad(MAP, clamp(vec2<i32>(floor(st * vec2<f32>(side))), vec2<i32>(0), top), 0).a, 1.0);
  // Position in cells of that size, from the first cell's center.
  let g = st * vec2<f32>(side) / cell - 0.5;
  let i0 = floor(g);
  let fr = g - i0;
  let wx = bspline(fr.x);
  let wy = bspline(fr.y);
  var lg = 0.0;
  var t = 0.0;     // the color scale's value, smoothed the same way
  var low = 0.0;   // the least r of the 16: below -0.5 if any is solid
  for (var j = 0; j < 4; j++) {
    for (var i = 0; i < 4; i++) {
      // The texel at the center of cell (i0 + (i - 1, j - 1)).
      var at = vec2<i32>(floor((i0 + vec2<f32>(f32(i - 1), f32(j - 1)) + 0.5) * cell));
      // (Around a globe.)
      if (C.cy.x == 3.0) { at.x = (at.x + side.x) % side.x; }
      let m = textureLoad(MAP, clamp(at, vec2<i32>(0), top), 0);
      lg += wx[i] * wy[j] * m.b;
      t += wx[i] * wy[j] * m.r;
      low = min(low, m.r);
    }
  }
  // In units of the spacing between levels: level k lies at f = k.
  let f = (lg - C.k.y) / max(C.k.z - C.k.y, 1.0e-6) * (C.k.x + 1.0);
  let fw = fwidth(f);
  let k = round(f);
  let px = abs(f - k) / max(fw, 1.0e-6);   // pixels to the nearest level
  let gas = low > -0.5;
  let on = gas && C.k.x > 0.0 && k >= 1.0 && k <= C.k.x;
  // Which side of zero (on a linear scale, where the field may take either sign).
  let zero = -C.sc.y / max(C.sc.z - C.sc.y, 1.0e-20);
  // (flip: across the axis of an (R, z) run, where the field shown changes sign.)
  let neg = C.sc.x == 0.0 && ((t < zero) != flip);
  let hot = k == C.k.w;
  let width = select(vec2<f32>(0.5, 1.25), vec2<f32>(1.0, 2.0), hot);
  let crowd = select(1.0 - smoothstep(0.2, 0.4, fw), 1.0, hot);
  let alpha = select(0.0, (1.0 - smoothstep(width.x, width.y, px)) * crowd, on);
  return Line(select(alpha, alpha / 0.85, hot), select(ink(k, neg), HOVER_INK, hot));
}

// The map's two axes: the grid axes in the plane of the slice (a 2D run's x and y).
fn map_axes() -> vec2<i32> {
  let axis = i32(C.q.x);
  if (C.q.w <= 1.0 || axis == 2) { return vec2<i32>(0, 1); }
  return select(vec2<i32>(1, 2), vec2<i32>(0, 2), axis == 1);
}

// A spherical run (C.mir.w: r_min / r_max, negative on a logarithmic grid): the point sd of the
// view's square as (R, z) = (r sin theta, r cos theta), R from 0 to 2 r_max and z from -r_max to
// r_max, and so the map's fractions (r's cell fraction, theta / pi) under it; z: 1 on the grid,
// 0 off it (inside r_min, beyond r_max, or R < 0). src/spherical.ts sphFromView() on the CPU.
// A 3D run's slice across theta (the (r, phi) half-disk, docs/numerics.md) adds 2 to
// |C.mir.w|: its angle from the top is pi/2 - phi, the map's fraction along phi flipped.
fn sph_code(sd: vec2<f32>) -> vec3<f32> {
  let p = vec2<f32>(2.0 * sd.x, 2.0 * sd.y - 1.0);
  let rho = length(p);
  let flip = abs(C.mir.w) > 1.5;
  let f = select(abs(C.mir.w), abs(C.mir.w) - 2.0, flip);
  let fx = select((rho - f) / (1.0 - f), log(max(rho, 1.0e-30) / f) / log(1.0 / f), C.mir.w < 0.0);
  var fy = atan2(p.x, p.y) / 3.14159265358979;
  if (flip) { fy = 1.0 - fy; }
  let on = p.x >= 0.0 && rho >= f && rho < 1.0;
  return vec3<f32>(clamp(vec2<f32>(fx, fy), vec2<f32>(0.0), vec2<f32>(0.9999999)), select(0.0, 1.0, on));
}

// The value -x on the color scale, for a texel holding x as display_t() put it (t, clamped to
// [0, 1]) with log10 |x| (b). A field of either sign is on a linear scale. Between the ends t
// itself gives x; at an end |x| says which side of zero x lies on.
fn flipped_t(t: f32, b: f32) -> f32 {
  let w = max(C.sc.z - C.sc.y, 1.0e-20);
  if (t > 0.0 && t < 1.0) { return clamp(-2.0 * C.sc.y / w - t, 0.0, 1.0); }
  let a = pow(10.0, b);
  // x at or below the low end: -x is |x| (or, both small, below the low end too); at or above the top, -|x|.
  return clamp((select(-a, a, t <= 0.0) - C.sc.y) / w, 0.0, 1.0);
}

@fragment
fn fs(in: VOut) -> @location(0) vec4<f32> {
  // The square laid out by the app (sliceLayout), in units of its width from its middle.
  let st0 = vec2<f32>(in.uv.x * C.right.w + C.eye.w, in.uv.y * C.up.w);
  // Zoom and pan: C.r.zw is the point of the slice at the middle of that square.
  let sd = st0 / C.r.y + C.r.zw;
  // With mirror images shown the square is the whole configuration: folded back onto the map.
  let ax = map_axes();
  let fold = vec2<bool>(C.mir[ax.x] != 0.0, C.mir[ax.y] != 0.0);
  var st = select(sd, abs(2.0 * sd - 1.0), fold);
  var off = any(sd < vec2<f32>(0.0)) || any(sd >= vec2<f32>(1.0));
  // A spherical run: the square is the meridional half-plane, the map its (r, theta) grid.
  if (C.mir.w != 0.0) {
    let s = sph_code(sd);
    st = s.xy;
    off = s.z == 0.0;
  }
  // An (R, z) run mirrored across the axis: the square is the whole meridional plane.
  var flip = false;
  if (C.cy.x == 1.0) {
    let f = cyl_fold(sd);
    st = f.xy;
    off = f.z == 0.0;
    flip = f.z < 0.0 && C.cy.y != 0.0;
  }
  // A map of a globe: twice as wide as it is tall, in the middle of the square.
  if (C.cy.x == 3.0) {
    st = vec2<f32>(sd.x, 2.0 * sd.y - 0.5);
    off = any(st < vec2<f32>(0.0)) || any(st >= vec2<f32>(1.0));
  }
  // The pixel's place in the grid, in cells of the finest level: one to a texel, but where a 1D
  // run's map shows a window of them, and along an axis of half the cells (flags 4 and 8: a mirrored
  // one, whose cells are two texels wide).
  let dims = vec2<f32>(textureDimensions(MAP));
  let flags = u32(C.r.x);
  let line1d = dims.y == 1.0;
  let place = st * vec2<f32>(select(dims.x * select(1.0, 0.5, (flags & 4u) != 0u), C.q.z, line1d), dims.y * select(1.0, 0.5, (flags & 8u) != 0u));
  let dx = dpdx(place);
  let dy = dpdy(place);
  // (A globe's map: the point of the sphere.)
  const PI = 3.14159265358979;
  let ground = vec2<f32>(2.0 * PI * (st.x - 0.5), PI * (st.y - 0.5));
  let p = vec3<f32>(cos(ground.y) * cos(ground.x), cos(ground.y) * sin(ground.x), sin(ground.y));
  let px = dpdx(p);
  let py = dpdy(p);
  let tall = abs(dpdy(ground.y));
  // (Where its cells crowd around a place, the map is of the even grid.)
  if (C.cy.x == 3.0 && FIND.zoom.w > 1.0) { st = clamp(globe_map_place(p), vec2<f32>(0.0), vec2<f32>(0.9999999)); }
  // A 1D run's map over a window of its grid along x (renderer.ts mapWindow): st in that window.
  if (C.o.w > C.o.z) { st.x = (st.x - C.o.z) / (C.o.w - C.o.z); }
  let line = contour(st, flip);
  if (off) { return vec4<f32>(C.bg.rgb, 1.0); }
  var m = textureLoad(MAP, vec2<i32>(floor(st * dims)), 0);
  var edge = 0.0;
  var block = 0.0;
  if ((flags & 3u) != 0u) {
    if (C.cy.x == 3.0) {
      // The hexagon under the pixel, its value whole, and its sides with its two nearest neighbors.
      let f = globe_find(p);
      let d = vec3<f32>(dot(p, f.a), dot(p, f.b), dot(p, f.c));
      let near_a = d.x >= d.y && d.x >= d.z;
      let near_b = !near_a && d.y >= d.z;
      let own = select(select(f.c, f.b, near_b), f.a, near_a);
      let o1 = select(f.a, f.b, near_a);
      let o2 = select(f.c, f.b, !near_a && !near_b);
      edge = max(globe_line(p, px, py, own, o1), globe_line(p, px, py, own, o2));
      m = textureLoad(MAP, globe_texel(own, dims), 0);
    } else {
      // The sides of the cell under the pixel, a power of two of the finest on an adaptive mesh,
      // and of its block of BLOCK cells a side.
      let window = select(1.0, C.o.w - C.o.z, C.o.w > C.o.z);
      let cell = exp2(max(round(log2(max(m.a * select(1.0, window * C.q.z / dims.x, line1d), 1.0e-6))), 0.0));
      let slope = max(vec2<f32>(length(vec2<f32>(dx.x, dy.x)), length(vec2<f32>(dx.y, dy.y))), vec2<f32>(1.0e-12));
      if ((flags & 2u) != 0u) {
        let away = abs(place - round(place / cell) * cell) / slope;
        edge = max(cell_line(away.x, cell / slope.x), select(cell_line(away.y, cell / slope.y), 0.0, line1d));
      }
      if ((flags & 1u) != 0u) {
        let side = BLOCK * cell;
        let away = abs(place - round(place / side) * side) / slope;
        block = max(block_line(away.x, side / slope.x), select(block_line(away.y, side / slope.y), 0.0, line1d));
      }
    }
  }
  var t = m.r;
  if (flip && t >= 0.0) { t = flipped_t(t, m.b); }
  var col = textureSampleLevel(TF, S, vec2<f32>(t, 0.5), 0.0).rgb;
  if (m.r < -0.5) { col = SOLID; }
  if (C.cy.x == 3.0) {
    if (C.gh.z > 0.0) {
      let e = globe_east(p);
      col = relieved(col, p, cross(p, e) - e, tall);
    }
    col *= daylight(p);
  }
  // The cells' sides, then the outlines of an adaptive mesh's blocks: thicker and stronger.
  col = inked(col, max(0.45 * edge * (1.0 - block), 0.8 * block));
  col = mix(col, line.ink, 0.85 * line.a);
  if (C.cy.x == 3.0 && C.gl.w > 0.0) { col = arrowed(col, map_arrow(ground, tall)); }
  return vec4<f32>(col, 1.0);
}
