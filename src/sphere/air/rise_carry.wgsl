// What the wind of the layers in hand brings to the surfaces above and below each: half of the layer's mass flux carries each surface's
// speed up and potential (src/reference/rise.ts carry). As changes from the cell's own, times the mass around the surface.
#include "sphere/air/common.wgsl"
@group(0) @binding(1) var<storage, read> RISE: array<vec4<f32>>;
@group(0) @binding(2) var<storage, read> CLOCK: array<f32>;
@group(0) @binding(3) var<storage, read> CELL: array<Cell>;
@group(0) @binding(4) var<storage, read> SIDES: array<Side>;
@group(0) @binding(5) var<storage, read> FLUX: array<f32>;
@group(0) @binding(6) var<storage, read> RSIDE: array<vec2<f32>>;
@group(0) @binding(7) var<storage, read_write> MOVED: array<vec4<f32>>; // to the surface above, and to that below

@compute @workgroup_size(256)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
  let i = item(gid);
  if (i >= A.cells * A.count) { return; }
  let c = i % A.cells;
  let k = i / A.cells;
  let q = (A.first + k) * A.cells + c;
  let deep = A.first + k + 1u < A.layers;
  let up = RISE[q].xw;
  var low = vec2<f32>(0.0);
  if (deep) { low = RISE[q + A.cells].xw; }
  var s = vec4<f32>(0.0);
  for (var j = 0u; j < 6u; j++) {
    let n = CELL[c].side[j];
    if (n == NONE) { continue; }
    let e = n >> 1u;
    let f = FLUX[5u * (A.sides * k + e)];
    // (The change at the side is from the cell it lies in.)
    let from_a = f >= 0.0;
    let slot = select(SIDES[e].b, SIDES[e].a, from_a);
    let o = 6u * A.cells * k + slot;
    let there = (A.first + k) * A.cells + slot / 6u;
    let g = 0.5 * select(f, -f, (n & 1u) != 0u);
    s += vec4<f32>(g * (RSIDE[o] + (RISE[there].xw - up)), 0.0, 0.0);
    if (deep) { s += vec4<f32>(0.0, 0.0, g * (RSIDE[o + 6u * A.cells] + (RISE[there + A.cells].xw - low))); }
  }
  MOVED[q] = -CLOCK[0] * CELL[c].geom.w / A.radius * s;
}
