// The view in depth (src/sphere/air_volume.ts), first step: the field shown at even heights over every cell, from the
// ground to the top of the view (A.level.z, as a potential; A.level.w of them), and its range for the colors.
#include "sphere/air/common.wgsl"
struct View { field: u32, logscale: u32, lo: f32, hi: f32 }
@group(0) @binding(1) var<storage, read> U: array<vec4<f32>>;
@group(0) @binding(2) var<storage, read> HEAT: array<f32>;
@group(0) @binding(3) var<storage, read> PHI: array<vec2<f32>>;
@group(0) @binding(4) var<storage, read> STD: array<Std>;
@group(0) @binding(5) var<storage, read> CELL: array<Cell>;
@group(0) @binding(6) var<storage, read_write> LIFT: array<f32>;
@group(0) @binding(7) var<uniform> V: View;
@group(0) @binding(8) var<storage, read_write> RANGE: array<atomic<u32>, 132>;
@group(0) @binding(9) var<storage, read> VAPOR: array<f32>;
#include "sphere/air/curl.wgsl"
#include "sphere/air/lean.wgsl"
#include "render/range.wgsl"

// Field V.field (src/problems/types.ts AIR_FIELDS) in layer k over cell c, whose middle is at pressure p.
fn layer_value(c: u32, k: u32, p: f32, ps: f32) -> f32 {
  let q = k * A.cells + c;
  let r = CELL[c].geom.xyz;
  let v = U[q].yzw / U[q].x;
  switch (V.field) {
    case 0u { return ps; }
    case 1u {
      let T = HEAT[q] * (STD[k].pi + PHI[q].y) / A.cp;
      if (MOIST) { return T / wet(VAPOR[q]); }
      return T;
    }
    case 4u { return length(v); }
    case 5u { return (r.x * v.y - r.y * v.x) / max(length(r.xy), 1.0e-6); }
    case 6u { return v.z / max(length(r.xy), 1.0e-6); }
    case 7u {
      if (VERTICAL) { return climb(q); }
      return 0.0;
    }
    case 11u { return curl_div(c, q).x; }
    case 12u { return curl_div(c, q).y; }
    case 54u {
      // (Ertel's, as sphere/air/map.wgsl.)
      let a = select(k - 1u, 0u, k == 0u);
      let b = min(k + 1u, A.layers - 1u);
      var dp = 0.0;
      for (var i = a; i <= b; i++) { dp += U[i * A.cells + c].x * select(1.0, 0.5, i == a || i == b); }
      return (curl_div(c, q).x + 2.0 * A.omega * r.z) * (HEAT[a * A.cells + c] - HEAT[b * A.cells + c]) / dp * A.pvu;
    }
    case 55u { return p; }
    case 56u {
      if (MOIST) { return 1000.0 * VAPOR[q]; }
      return 0.0;
    }
    default { return 0.0; }
  }
}

@compute @workgroup_size(128)
fn main(@builtin(global_invocation_id) gid: vec3<u32>, @builtin(local_invocation_index) lix: u32) {
  range_begin(lix);
  let c = gid.x;
  if (c < A.cells) {
    var ps = 0.0;
    for (var k = 0u; k < A.layers; k++) { ps += U[k * A.cells + c].x; }
    // Down the column, layer by layer: (the potential at a layer's middle, the value there), and the layer's above.
    let nz = u32(A.level.w);
    var k = 0u;
    var top = U[c].x;
    var here = vec2<f32>(PHI[c].x + STD[0].phi, layer_value(c, 0u, 0.5 * top, ps));
    var last = here;
    for (var i = 0u; i < nz; i++) {
      let j = nz - 1u - i;
      let z = (f32(j) + 0.5) / f32(nz) * A.level.z;
      while (here.x > z && k + 1u < A.layers) {
        k++;
        last = here;
        let q = k * A.cells + c;
        here = vec2<f32>(PHI[q].x + STD[k].phi, layer_value(c, k, top + 0.5 * U[q].x, ps));
        top += U[q].x;
      }
      let x = mix(here.y, last.y, clamp((z - here.x) / max(last.x - here.x, 1.0e-20), 0.0, 1.0));
      LIFT[c + j * A.cells] = x;
      range_add(x);
    }
  }
  range_end(lix);
}
