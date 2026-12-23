// The vapor of the layers in hand after a step: what the air's own mass took through the sides, of the side it came from.
#include "sphere/air/common.wgsl"
@group(0) @binding(1) var<storage, read> U: array<vec4<f32>>;
@group(0) @binding(2) var<storage, read> VAPOR: array<f32>;
@group(0) @binding(3) var<storage, read> CLOCK: array<f32>;
@group(0) @binding(4) var<storage, read> CELL: array<Cell>;
@group(0) @binding(5) var<storage, read> SIDES: array<Side>;
@group(0) @binding(6) var<storage, read> FLUX: array<f32>;
@group(0) @binding(7) var<storage, read> VSIDE: array<f32>;
@group(0) @binding(8) var<storage, read_write> OUT: array<f32>;

@compute @workgroup_size(256)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
  let i = item(gid);
  if (i >= A.cells * A.count) { return; }
  let c = i % A.cells;
  let l = i / A.cells;
  let at = (A.first + l) * A.cells + c;
  let q = VAPOR[at];
  // As changes from the cell's own share, so that even vapor stays even.
  var m = 0.0;
  var d = 0.0;
  for (var k = 0u; k < 6u; k++) {
    let j = CELL[c].side[k];
    if (j == NONE) { continue; }
    let e = j >> 1u;
    let f = FLUX[5u * (l * A.sides + e)];
    let v = VSIDE[6u * l * A.cells + select(SIDES[e].b, SIDES[e].a, f >= 0.0)];
    let s = select(f, -f, (j & 1u) != 0u);
    m += s;
    d += s * (v - q);
  }
  let w = -CLOCK[0] * CELL[c].geom.w / A.radius;
  let h = U[at].x;
  OUT[at] = q + w * d / max(h + w * m, 0.05 * h);
}
