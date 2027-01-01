// The cloud and the falling drops of the layers in hand at their cells' sides, half a step on, each held within its neighbors' range (as vapor_side.wgsl).
#include "sphere/air/common.wgsl"
@group(0) @binding(1) var<storage, read> U: array<vec4<f32>>;
@group(0) @binding(2) var<storage, read> DROPS: array<vec2<f32>>;
@group(0) @binding(3) var<storage, read> CLOCK: array<f32>;
@group(0) @binding(4) var<storage, read> CELL: array<Cell>;
@group(0) @binding(5) var<storage, read_write> DSIDE: array<vec2<f32>>; // one a side of each cell (common.wgsl by_side), of each layer in hand

@compute @workgroup_size(256)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
  let j = item(gid);
  if (j >= A.cells * A.count) { return; }
  let c = j % A.cells;
  let off = (A.first + j / A.cells) * A.cells;
  let q = DROPS[off + c];
  let u = U[off + c];
  let wind = u.yzw / u.x;
  var along = vec2<f32>(0.0);
  var lo = vec2<f32>(0.0);
  var hi = vec2<f32>(0.0);
  var a: array<vec2<f32>, 6>;
  for (var k = 0u; k < 6u; k++) {
    let nb = CELL[c].nbr[k];
    if (nb == NONE) { continue; }
    let d = DROPS[off + nb] - q;
    lo = min(lo, d);
    hi = max(hi, d);
    along += d * dot(wind, vec3<f32>(CELL[c].grad[3u * k], CELL[c].grad[3u * k + 1u], CELL[c].grad[3u * k + 2u]));
    a[0] += d * CELL[c].face[k];
    a[1] += d * CELL[c].face[k + 6u];
    a[2] += d * CELL[c].face[k + 12u];
    a[3] += d * CELL[c].face[k + 18u];
    a[4] += d * CELL[c].face[k + 24u];
    a[5] += d * CELL[c].face[k + 30u];
  }
  let top = max(max(max(a[0], a[1]), max(a[2], a[3])), max(a[4], a[5]));
  let low = min(min(min(a[0], a[1]), min(a[2], a[3])), min(a[4], a[5]));
  let one = vec2<f32>(1.0);
  let phi = min(select(one, hi / max(top, vec2<f32>(1.0e-30)), top > hi), select(one, lo / min(low, vec2<f32>(-1.0e-30)), low < lo));
  let base = q - 0.5 * CLOCK[0] * phi * along / A.radius;
  put(j / A.cells, CELL[c].side[0], clamp(base + phi * a[0], q + lo, q + hi));
  put(j / A.cells, CELL[c].side[1], clamp(base + phi * a[1], q + lo, q + hi));
  put(j / A.cells, CELL[c].side[2], clamp(base + phi * a[2], q + lo, q + hi));
  put(j / A.cells, CELL[c].side[3], clamp(base + phi * a[3], q + lo, q + hi));
  put(j / A.cells, CELL[c].side[4], clamp(base + phi * a[4], q + lo, q + hi));
  put(j / A.cells, CELL[c].side[5], clamp(base + phi * a[5], q + lo, q + hi));
}

fn put(j: u32, slot: u32, x: vec2<f32>) {
  if (slot != NONE) { DSIDE[by_side(j, slot)] = x; }
}
