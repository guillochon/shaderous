// Refinement on the radiation energy (mesh.refineRad; docs/numerics.md section 24): Lohner's
// normalized second derivative of E, as amr/flag.wgsl measures density and pressure, folded into
// the same per-slot maximum after that pass. So a radiation front refines where the gas,
// transparent and smooth, asks for nothing, and radiation uniform behind a front does not.
// The sweeps spread a streaming front over several cells (a standard deviation of some four
// coarse cells by the time it has crossed a quarter of a 128-cell box), which Lohner's one-cell
// stencil already reads as resolved (0.45 to 0.53, against the threshold's 0.8). So E's indicator
// is twice Lohner's taken across two cells (RA has two layers of ghosts), at most 1: an error-
// function front reads above 0.8 up to a standard deviation of about 10 cells, and a Gaussian
// pulse up to a width of about 12; radiation smooth over 30 cells or more reads below 0.2 and
// merges. Cells whose E is below RF.floor ask for nothing: the floor
// a run's empty space starts at, whose relative ripples are not worth resolving, as the gas's
// density threshold (P.refine.x) does for thin gas. The gas's own thresholds do not apply here.
// Reads the radiation with ghosts that amr/rad_assemble.wgsl has just built from the current state.
const EPS = 0.01;
#include "hydro/common.wgsl"
#include "amr/grid.wgsl"
#include "amr/list.wgsl"

@group(0) @binding(1) var RA: texture_3d<f32>;
struct RadFlag { floor: f32, pad0: f32, pad1: f32, pad2: f32 }
@group(0) @binding(2) var<uniform> RF: RadFlag;
@group(0) @binding(3) var<storage, read_write> FLAGS: array<atomic<u32>>;

@compute @workgroup_size(8, 8, 4)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
  let inv = inv_interior(gid);
  if (!inv.ok) { return; }
  let c = atl(blk_origin(inv.slot), inv.l);
  let e0 = textureLoad(RA, c, 0).x;
  if (!(e0 > RF.floor)) { return; }
  var num = 0.0;
  var den = 0.0;
  let axes = blk_axes();
  for (var a = 0; a < axes; a++) {
    var e = vec3<i32>(0);
    e[a] = 2;
    let ep = textureLoad(RA, c + e, 0).x;
    let em = textureLoad(RA, c - e, 0).x;
    let d = abs(ep - e0) + abs(e0 - em) + EPS * (abs(ep) + 2.0 * abs(e0) + abs(em));
    num += (ep - 2.0 * e0 + em) * (ep - 2.0 * e0 + em);
    den += d * d;
  }
  let ind = min(2.0 * sqrt(num / max(den, 1e-30)), 1.0);
  atomicMax(&FLAGS[u32(inv.slot)], bitcast<u32>(ind));
}
