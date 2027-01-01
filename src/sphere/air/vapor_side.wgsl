// The vapor of the layers in hand at their cells' sides, half a step on, held within the neighbors' range (as sphere/dye_side.wgsl).
#include "sphere/air/common.wgsl"
@group(0) @binding(1) var<storage, read> U: array<vec4<f32>>;
@group(0) @binding(2) var<storage, read> VAPOR: array<f32>;
@group(0) @binding(3) var<storage, read> CLOCK: array<f32>;
@group(0) @binding(4) var<storage, read> CELL: array<Cell>;
@group(0) @binding(5) var<storage, read_write> VSIDE: array<f32>; // one a side of each cell (common.wgsl by_side), of each layer in hand

@compute @workgroup_size(256)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
  let j = item(gid);
  if (j >= A.cells * A.count) { return; }
  let c = j % A.cells;
  let off = (A.first + j / A.cells) * A.cells;
  let q = VAPOR[off + c];
  var s = vec3<f32>(0.0);
  var lo = 0.0;
  var hi = 0.0;
  var a = vec3<f32>(0.0);
  var b = vec3<f32>(0.0);
  for (var k = 0u; k < 6u; k++) {
    let nb = CELL[c].nbr[k];
    if (nb == NONE) { continue; }
    let d = VAPOR[off + nb] - q;
    lo = min(lo, d);
    hi = max(hi, d);
    s += d * vec3<f32>(CELL[c].grad[3u * k], CELL[c].grad[3u * k + 1u], CELL[c].grad[3u * k + 2u]);
    a += d * vec3<f32>(CELL[c].face[k], CELL[c].face[k + 6u], CELL[c].face[k + 12u]);
    b += d * vec3<f32>(CELL[c].face[k + 18u], CELL[c].face[k + 24u], CELL[c].face[k + 30u]);
  }
  let top = max(max(max(a.x, a.y), a.z), max(max(b.x, b.y), b.z));
  let low = min(min(min(a.x, a.y), a.z), min(min(b.x, b.y), b.z));
  var phi = 1.0;
  if (top > hi) { phi = min(phi, hi / max(top, 1.0e-30)); }
  if (low < lo) { phi = min(phi, lo / min(low, -1.0e-30)); }
  let u = U[off + c];
  let base = q - 0.5 * CLOCK[0] * phi * dot(u.yzw / u.x, s) / A.radius;
  let l3 = vec3<f32>(q + lo);
  let h3 = vec3<f32>(q + hi);
  a = clamp(vec3<f32>(base) + phi * a, l3, h3);
  b = clamp(vec3<f32>(base) + phi * b, l3, h3);
  put(j / A.cells, CELL[c].side[0], a.x);
  put(j / A.cells, CELL[c].side[1], a.y);
  put(j / A.cells, CELL[c].side[2], a.z);
  put(j / A.cells, CELL[c].side[3], b.x);
  put(j / A.cells, CELL[c].side[4], b.y);
  put(j / A.cells, CELL[c].side[5], b.z);
}

fn put(j: u32, slot: u32, x: f32) {
  if (slot != NONE) { VSIDE[by_side(j, slot)] = x; }
}
