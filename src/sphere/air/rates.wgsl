// The fastest signal of each workgroup's cells: the wind plus the speed of waves that move the whole column, less where the cell is larger
// than the grid's smallest, so that every cell sets the step by its own size.
#include "sphere/air/common.wgsl"
@group(0) @binding(1) var<storage, read> U: array<vec4<f32>>;
@group(0) @binding(2) var<storage, read> HEAT: array<f32>;
@group(0) @binding(3) var<storage, read> PHI: array<vec2<f32>>;
@group(0) @binding(4) var<storage, read> STD: array<Std>;
@group(0) @binding(5) var<storage, read_write> RATES: array<f32>;
@group(0) @binding(6) var<storage, read> CELL: array<Cell>;
var<workgroup> w: array<f32, 256>;

@compute @workgroup_size(256)
fn main(@builtin(global_invocation_id) gid: vec3<u32>, @builtin(local_invocation_index) l: u32, @builtin(workgroup_id) wid: vec3<u32>) {
  let q = item(gid);
  var s = 0.0;
  if (q < A.cells * A.layers) {
    let u = U[q];
    s = CELL[q % A.cells].near * (length(u.yzw) / u.x + sqrt(max(A.kappa * HEAT[q] * (STD[q / A.cells].pi + PHI[q].y), 0.0) / max(1.0 - A.kappa, A.kappa)));
    // (A state that is not a number stops the clock rather than passing unseen through max().)
    if (!(s < 1.0e30)) { s = 1.0e30; }
  }
  w[l] = s;
  workgroupBarrier();
  for (var h = 128u; h > 0u; h /= 2u) {
    if (l < h) { w[l] = max(w[l], w[l + h]); }
    workgroupBarrier();
  }
  if (l == 0u) { RATES[wid.x + wid.y * (A.row / 256u)] = w[0]; }
}
