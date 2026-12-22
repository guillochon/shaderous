// The dye after a step, from what went through the cell's sides. (Fluid that heating adds takes the
// dye of the cell it comes up in, so heating leaves the share as it is.)
#include "sphere/common.wgsl"
@group(0) @binding(1) var<storage, read> U: array<vec4<f32>>;
@group(0) @binding(2) var<storage, read> CLOCK: array<f32>;
@group(0) @binding(3) var<storage, read> GEOM: array<vec4<f32>>;
@group(0) @binding(4) var<storage, read> CELL_SIDE: array<u32>;
@group(0) @binding(5) var<storage, read> DFLUX: array<vec2<f32>>;
@group(0) @binding(6) var<storage, read> DYE: array<f32>;
@group(0) @binding(7) var<storage, read_write> OUT: array<f32>;

@compute @workgroup_size(256)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
  let c = cell_of(gid);
  if (c >= G.cells) { return; }
  let q = DYE[c];
  // As changes from the cell's own share, so that an even dye stays even.
  var m = 0.0;
  var d = 0.0;
  for (var k = 0u; k < 6u; k++) {
    let j = CELL_SIDE[6u * c + k];
    if (j == NONE) { continue; }
    let f = DFLUX[j >> 1u];
    let s = select(1.0, -1.0, (j & 1u) != 0u);
    m += s * f.x;
    d += s * (f.y - q * f.x);
  }
  let w = -CLOCK[0] * GEOM[c].w / G.radius;
  let h = U[c].x;
  OUT[c] = q + w * d / max(h + w * m, 0.05 * h);
}
