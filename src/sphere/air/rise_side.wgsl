// The speed up and the potential of the surfaces between the layers at their cells' sides, half a step on, less the cell's own
// (src/reference/rise.ts carry): the tops of the layers in hand, and of the one below them. The top of the first is there already,
// from the layers before. A surface keeps its place, its number modulo SURFACES, from one group of layers to the next.
#include "sphere/air/common.wgsl"
@group(0) @binding(1) var<storage, read> U: array<vec4<f32>>;
@group(0) @binding(2) var<storage, read> RISE: array<vec4<f32>>;
@group(0) @binding(3) var<storage, read> CLOCK: array<f32>;
@group(0) @binding(4) var<storage, read> CELL: array<Cell>;
@group(0) @binding(5) var<storage, read_write> RSIDE: array<vec2<f32>>; // one a side of each cell (common.wgsl by_side), of each surface in hand

@compute @workgroup_size(256)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
  let i = item(gid);
  let c = i % A.cells;
  let had = select(0u, 1u, A.first > 0u);
  let k = A.first + had + i / A.cells;
  if (i >= A.cells * (A.count + 1u - had) || k >= A.layers) { return; }
  let off = k * A.cells;
  // The surface's wind: the mean of the air on both sides of it.
  let u = U[off + c] + U[select(off - A.cells, off, k == 0u) + c];
  let v = u.yzw / u.x;
  let here = RISE[off + c].xw;
  var lo = 0.0;
  var hi = 0.0;
  var along = vec2<f32>(0.0);
  var a = vec3<f32>(0.0);
  var b = vec3<f32>(0.0);
  var x = vec3<f32>(0.0);
  var y = vec3<f32>(0.0);
  for (var j = 0u; j < 6u; j++) {
    let n = CELL[c].nbr[j];
    if (n == NONE) { continue; }
    let d = RISE[off + n].xw - here;
    lo = min(lo, d.x);
    hi = max(hi, d.x);
    along += dot(v, vec3<f32>(CELL[c].grad[3u * j], CELL[c].grad[3u * j + 1u], CELL[c].grad[3u * j + 2u])) * d;
    let f = vec3<f32>(CELL[c].face[j], CELL[c].face[j + 6u], CELL[c].face[j + 12u]);
    let g = vec3<f32>(CELL[c].face[j + 18u], CELL[c].face[j + 24u], CELL[c].face[j + 30u]);
    a += d.x * f;
    b += d.x * g;
    x += d.y * f;
    y += d.y * g;
  }
  let top = max(max(max(a.x, a.y), a.z), max(max(b.x, b.y), b.z));
  let low = min(min(min(a.x, a.y), a.z), min(min(b.x, b.y), b.z));
  var l = 1.0;
  if (top > hi) { l = hi / max(top, 1.0e-30); }
  if (low < lo) { l = min(l, lo / min(low, -1.0e-30)); }
  let back = -0.5 * CLOCK[0] / A.radius * along;
  a = clamp(l * (a + back.x), vec3<f32>(lo), vec3<f32>(hi));
  b = clamp(l * (b + back.x), vec3<f32>(lo), vec3<f32>(hi));
  // (The surface rises too in that half step, there at another speed than in the cell's middle.)
  let t = 0.5 * CLOCK[0] * A.rise;
  x += back.y + t * a;
  y += back.y + t * b;
  put(k % SURFACES, CELL[c].side[0], vec2<f32>(a.x, x.x));
  put(k % SURFACES, CELL[c].side[1], vec2<f32>(a.y, x.y));
  put(k % SURFACES, CELL[c].side[2], vec2<f32>(a.z, x.z));
  put(k % SURFACES, CELL[c].side[3], vec2<f32>(b.x, y.x));
  put(k % SURFACES, CELL[c].side[4], vec2<f32>(b.y, y.y));
  put(k % SURFACES, CELL[c].side[5], vec2<f32>(b.z, y.z));
}

fn put(j: u32, slot: u32, x: vec2<f32>) {
  if (slot != NONE) { RSIDE[by_side(j, slot)] = x; }
}
