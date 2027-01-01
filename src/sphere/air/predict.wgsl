// Each cell's values at its sides, half a step on, for one group of layers (src/reference/atmosphere.ts
// predict): mass, wind, heat, and what pushes the layer, less the cell's own.
#include "sphere/air/common.wgsl"
@group(0) @binding(1) var<storage, read> U: array<vec4<f32>>;
@group(0) @binding(2) var<storage, read> HEAT: array<f32>;
@group(0) @binding(3) var<storage, read> PHI: array<vec2<f32>>;
@group(0) @binding(4) var<storage, read> CLOCK: array<f32>;
@group(0) @binding(5) var<storage, read> CELL: array<Cell>;
@group(0) @binding(6) var<storage, read_write> SIDE: array<f32>;   // six a side of each cell (common.wgsl by_side)
@group(0) @binding(7) var<storage, read_write> SLOPE: array<f32>;  // 15 a cell: (mass, wind) and heat along x, y, z
@group(0) @binding(8) var<storage, read_write> HALF: array<vec2<f32>>;
// (Where a pass may bind enough buffers, the vapor's own values at the sides: src/sphere/air_run.ts VAPOR_TOO.)
#include <vapor_bindings>
#include "sphere/air/lean.wgsl"

@compute @workgroup_size(256)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
  let i = item(gid);
  if (i >= A.cells * A.count) { return; }
  let c = i % A.cells;
  let off = (A.first + i / A.cells) * A.cells;
  let q = off + c;
  let u = U[q];
  let now = vec4<f32>(u.x, u.yzw / u.x);
  let h = HEAT[q];
  let f0 = PHI[q];
  var lean0 = 0.0;
  if (VERTICAL) { lean0 = lean(q); }
  var sx = vec4<f32>(0.0);
  var sy = vec4<f32>(0.0);
  var sz = vec4<f32>(0.0);
  var tx = vec2<f32>(0.0); // heat, push
  var ty = vec2<f32>(0.0);
  var tz = vec2<f32>(0.0);
  var lo = vec4<f32>(0.0);
  var hi = vec4<f32>(0.0);
  var lo_h = 0.0;
  var hi_h = 0.0;
  var w0 = vec4<f32>(0.0);
  var w1 = vec4<f32>(0.0);
  var w2 = vec4<f32>(0.0);
  var w3 = vec4<f32>(0.0);
  var w4 = vec4<f32>(0.0);
  var w5 = vec4<f32>(0.0);
  var y0 = vec2<f32>(0.0);
  var y1 = vec2<f32>(0.0);
  var y2 = vec2<f32>(0.0);
  var y3 = vec2<f32>(0.0);
  var y4 = vec2<f32>(0.0);
  var y5 = vec2<f32>(0.0);
  #include <vapor_start>
  for (var k = 0u; k < 6u; k++) {
    let n = CELL[c].nbr[k];
    if (n == NONE) { continue; }
    let b = off + n;
    let ub = U[b];
    let d = vec4<f32>(ub.x, ub.yzw / ub.x) - now;
    let hb = HEAT[b];
    let fb = PHI[b] - f0;
    // (The heat between the two cells: with one cell's alone, air at rest over a slope would move.)
    var g = vec2<f32>(hb - h, fb.x + 0.5 * (h + hb) * fb.y);
    if (VERTICAL) { g.y += 0.5 * (lean0 + lean(b)) * fb.x; }
    lo = min(lo, d);
    hi = max(hi, d);
    lo_h = min(lo_h, g.x);
    hi_h = max(hi_h, g.x);
    let gx = CELL[c].grad[3u * k];
    let gy = CELL[c].grad[3u * k + 1u];
    let gz = CELL[c].grad[3u * k + 2u];
    sx += gx * d;
    sy += gy * d;
    sz += gz * d;
    tx += gx * g;
    ty += gy * g;
    tz += gz * g;
    let a0 = CELL[c].face[k];
    let a1 = CELL[c].face[6u + k];
    let a2 = CELL[c].face[12u + k];
    let a3 = CELL[c].face[18u + k];
    let a4 = CELL[c].face[24u + k];
    let a5 = CELL[c].face[30u + k];
    w0 += a0 * d;
    w1 += a1 * d;
    w2 += a2 * d;
    w3 += a3 * d;
    w4 += a4 * d;
    w5 += a5 * d;
    y0 += a0 * g;
    y1 += a1 * g;
    y2 += a2 * g;
    y3 += a3 * g;
    y4 += a4 * g;
    y5 += a5 * g;
    #include <vapor_neighbor>
  }
  // The limiter (sphere/predict.wgsl), with its slack.
  let slack = vec4<f32>(0.01 * now.x, vec3<f32>(0.01 * A.wave));
  hi += slack;
  lo -= slack;
  hi_h += 0.001 * h;
  lo_h -= 0.001 * h;
  let tiny = vec4<f32>(1.0e-30);
  let top = max(max(max(w0, w1), max(w2, w3)), max(w4, w5));
  let low = min(min(min(w0, w1), min(w2, w3)), min(w4, w5));
  var l = min(vec4<f32>(1.0), select(vec4<f32>(1.0), hi / max(top, tiny), top > hi));
  l = min(l, select(vec4<f32>(1.0), lo / min(low, -tiny), low < lo));
  let top_h = max(max(max(y0.x, y1.x), max(y2.x, y3.x)), max(y4.x, y5.x));
  let low_h = min(min(min(y0.x, y1.x), min(y2.x, y3.x)), min(y4.x, y5.x));
  var lh = 1.0;
  if (top_h > hi_h) { lh = hi_h / top_h; }
  if (low_h < lo_h) { lh = min(lh, lo_h / low_h); }

  let r1 = 1.0 / A.radius;
  sx *= r1;
  sy *= r1;
  sz *= r1;
  tx *= r1;
  ty *= r1;
  tz *= r1;
  let r = CELL[c].geom.xyz;
  let v = now.yzw;
  let along = v.x * sx + v.y * sy + v.z * sz;
  let half_dt = 0.5 * CLOCK[0];
  let dm = -half_dt * (along.x + now.x * (sx.y + sy.z + sz.w));
  var dv = -half_dt * (along.yzw + vec3<f32>(tx.y, ty.y, tz.y) + 2.0 * A.omega * r.z * cross(r, v));
  dv -= dot(dv, r) * r;
  let dh = -half_dt * (v.x * tx.x + v.y * ty.x + v.z * tz.x);
  HALF[q] = vec2<f32>(max(now.x + dm, 0.1 * now.x), h + dh);
  let o = 15u * i;
  let mx = l * sx;
  let my = l * sy;
  let mz = l * sz;
  SLOPE[o] = mx.x; SLOPE[o + 1u] = mx.y; SLOPE[o + 2u] = mx.z; SLOPE[o + 3u] = mx.w; SLOPE[o + 4u] = lh * tx.x;
  SLOPE[o + 5u] = my.x; SLOPE[o + 6u] = my.y; SLOPE[o + 7u] = my.z; SLOPE[o + 8u] = my.w; SLOPE[o + 9u] = lh * ty.x;
  SLOPE[o + 10u] = mz.x; SLOPE[o + 11u] = mz.y; SLOPE[o + 12u] = mz.z; SLOPE[o + 13u] = mz.w; SLOPE[o + 14u] = lh * tz.x;
  let j = i / A.cells;
  let base = now + vec4<f32>(dm, dv);
  let hh = h + dh;
  let least = 0.1 * now.x;
  put(j, CELL[c].side[0], base + l * w0, hh + lh * y0.x, y0.y, least);
  put(j, CELL[c].side[1], base + l * w1, hh + lh * y1.x, y1.y, least);
  put(j, CELL[c].side[2], base + l * w2, hh + lh * y2.x, y2.y, least);
  put(j, CELL[c].side[3], base + l * w3, hh + lh * y3.x, y3.y, least);
  put(j, CELL[c].side[4], base + l * w4, hh + lh * y4.x, y4.y, least);
  put(j, CELL[c].side[5], base + l * w5, hh + lh * y5.x, y5.y, least);
  #include <vapor_end>
}

fn put(j: u32, slot: u32, x: vec4<f32>, h: f32, push: f32, least: f32) {
  if (slot == NONE) { return; }
  let o = 6u * by_side(j, slot);
  SIDE[o] = max(x.x, least);
  SIDE[o + 1u] = x.y;
  SIDE[o + 2u] = x.z;
  SIDE[o + 3u] = x.w;
  SIDE[o + 4u] = h;
  SIDE[o + 5u] = push;
}
