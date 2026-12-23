// Mass, momentum and heat after the fluxes, for one group of layers (src/reference/atmosphere.ts carry).
#include "sphere/air/common.wgsl"
@group(0) @binding(1) var<storage, read> U: array<vec4<f32>>;
@group(0) @binding(2) var<storage, read> HEAT: array<f32>;
@group(0) @binding(3) var<storage, read> CLOCK: array<f32>;
@group(0) @binding(4) var<storage, read> CELL: array<Cell>;
@group(0) @binding(5) var<storage, read> FLUX: array<f32>;
@group(0) @binding(6) var<storage, read_write> OUT: array<vec4<f32>>;
@group(0) @binding(7) var<storage, read_write> OUT_HEAT: array<f32>;
// (Where a pass may bind enough buffers, the vapor too: src/sphere/air_run.ts VAPOR_TOO.)
#include <vapor_bindings>

@compute @workgroup_size(256)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
  let i = item(gid);
  if (i >= A.cells * A.count) { return; }
  let c = i % A.cells;
  let k = i / A.cells;
  let q = (A.first + k) * A.cells + c;
  var s = vec4<f32>(0.0);
  var sh = 0.0;
  let h = HEAT[q];
  #include <vapor_start>
  for (var j = 0u; j < 6u; j++) {
    let e = CELL[c].side[j];
    if (e == NONE) { continue; }
    let o = 5u * (A.sides * k + (e >> 1u));
    let w = select(1.0, -1.0, (e & 1u) != 0u);
    let f = vec4<f32>(FLUX[o], FLUX[o + 1u], FLUX[o + 2u], FLUX[o + 3u]);
    s += w * f;
    #include <vapor_neighbor>
    // (The change from the cell's own heat, so that even heat stays even.)
    sh += w * (FLUX[o + 4u] - h * f.x);
  }
  let w = -CLOCK[0] * CELL[c].geom.w / A.radius;
  let u = U[q];
  let d = max(u.x + w * s.x, 0.05 * u.x);
  OUT[q] = vec4<f32>(d, u.yzw + w * s.yzw);
  OUT_HEAT[q] = h + w * sh / d;
  #include <vapor_end>
}
