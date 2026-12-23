// The mean over longitude of each layer, in bands of latitude: the wind east, the temperature (K), the
// potential (as height in km) and the potential temperature (K). ORDER lists the cells band by band after the bands' first places in it.
#include "sphere/air/common.wgsl"
@group(0) @binding(1) var<storage, read> U: array<vec4<f32>>;
@group(0) @binding(2) var<storage, read> HEAT: array<f32>;
@group(0) @binding(3) var<storage, read> PHI: array<vec2<f32>>;
@group(0) @binding(4) var<storage, read> STD: array<Std>;
@group(0) @binding(5) var<storage, read> CELL: array<Cell>;
@group(0) @binding(6) var<storage, read> ORDER: array<u32>;
@group(0) @binding(7) var<storage, read_write> MEAN: array<vec4<f32>>;
@group(0) @binding(8) var<storage, read> VAPOR: array<f32>;

@compute @workgroup_size(8, 4)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
  if (gid.x >= A.bands || gid.y >= A.layers) { return; }
  let off = gid.y * A.cells;
  var s = vec4<f32>(0.0);
  var w = 0.0;
  for (var i = ORDER[gid.x]; i < ORDER[gid.x + 1u]; i++) {
    let c = ORDER[A.bands + 1u + i];
    let q = off + c;
    let u = U[q];
    let g = CELL[c].geom;
    let a = 1.0 / g.w;
    var dry = 1.0;
    if (MOIST) { dry = 1.0 / wet(VAPOR[q]); }
    let east = (g.x * u.z - g.y * u.y) / (u.x * max(length(g.xy), 1.0e-6));
    s += a * vec4<f32>(east, dry * HEAT[q] * (STD[gid.y].pi + PHI[q].y) / A.cp, (PHI[q].x + STD[gid.y].phi) / A.gravity, dry * HEAT[q] / A.cp);
    w += a;
  }
  MEAN[gid.x + gid.y * A.bands] = s / max(w, 1.0e-30);
}
