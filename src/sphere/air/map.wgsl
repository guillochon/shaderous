// The air at one pressure or height, on the map of longitude and latitude (sphere/map.wgsl's layout): (the
// ground's pressure, times the wind east, north and (where the air may speed up and down) up); (temperature in K, height in km or pressure, vapor in g/kg, 0);
// and the vorticity, potential vorticity and divergence, and a 2, which tells the display pass what it is, plus the rain in mm a day.
#include "sphere/air/common.wgsl"
@group(0) @binding(1) var<storage, read> U: array<vec4<f32>>;
@group(0) @binding(2) var<storage, read> HEAT: array<f32>;
@group(0) @binding(3) var<storage, read> PHI: array<vec2<f32>>;
@group(0) @binding(4) var<storage, read> STD: array<Std>;
@group(0) @binding(5) var<storage, read> CELL: array<Cell>;
@group(0) @binding(6) var<storage, read> INDEX: array<u32>;
@group(0) @binding(7) var<storage, read> PS: array<f32>;
@group(0) @binding(8) var M1: texture_storage_3d<rgba32float, write>;
@group(0) @binding(9) var M2: texture_storage_3d<rgba32float, write>;
@group(0) @binding(10) var M3: texture_storage_3d<rgba32float, write>;
@group(0) @binding(11) var<storage, read> VAPOR: array<f32>;
#include "sphere/air/curl.wgsl"
#include "sphere/air/lean.wgsl"

@compute @workgroup_size(8, 8)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
  if (any(gid.xy >= A.map.xy)) { return; }
  let c = INDEX[gid.x + gid.y * A.map.x];
  // The two layers whose middles lie on either side of the level, and how far down between them it is.
  let high = A.level.x == 1.0;
  var top = 0.0;
  var last = vec2<f32>(0.0); // ln p and the potential at the middle of the layer above
  var k1 = 0u;
  var w = 0.0;
  var here = vec2<f32>(0.0);
  for (var k = 0u; k < A.layers; k++) {
    let q = k * A.cells + c;
    let d = U[q].x;
    let x = vec2<f32>(log(top + 0.5 * d), PHI[q].x + STD[k].phi);
    top += d;
    k1 = k;
    w = 1.0;
    here = x;
    let past = select(x.x >= log(A.level.y), x.y <= A.level.y, high);
    if (past) {
      if (k > 0u) {
        w = clamp(select((log(A.level.y) - last.x) / (x.x - last.x), (last.y - A.level.y) / max(last.y - x.y, 1.0e-20), high), 0.0, 1.0);
        here = mix(last, x, w);
      }
      break;
    }
    last = x;
  }
  let k0 = select(k1 - 1u, 0u, k1 == 0u);
  let q0 = k0 * A.cells + c;
  let q1 = k1 * A.cells + c;
  let v = mix(U[q0].yzw / U[q0].x, U[q1].yzw / U[q1].x, w);
  var vapor = 0.0;
  var rain = 0.0;
  if (MOIST) {
    vapor = mix(VAPOR[q0], VAPOR[q1], w);
    rain = PS[A.cells + c];
  }
  let temp = mix(HEAT[q0] * (STD[k0].pi + PHI[q0].y), HEAT[q1] * (STD[k1].pi + PHI[q1].y), w) / A.cp / wet(vapor);
  let cd = mix(curl_div(c, q0), curl_div(c, q1), w);
  let r = CELL[c].geom.xyz;
  // Ertel's: the absolute vorticity times how fast the potential temperature rises as the pressure falls.
  // (Between the layers above and below the pair's own, one apart at the ends.)
  let ka = select(k0 - 1u, 0u, k0 == 0u);
  let kb = min(k1 + 1u, A.layers - 1u);
  var dp = 0.0;
  for (var k = ka; k <= kb; k++) { dp += U[k * A.cells + c].x * select(1.0, 0.5, k == ka || k == kb); }
  let pv = (cd.x + 2.0 * A.omega * r.z) * (HEAT[ka * A.cells + c] - HEAT[kb * A.cells + c]) / dp * A.pvu;
  // (East and north at the cell's own center; at a pole, along the texel's meridian.)
  let lon = 6.28318530718 * ((f32(gid.x) + 0.5) / f32(A.map.x) - 0.5);
  var e = vec3<f32>(-r.y, r.x, 0.0);
  if (dot(e, e) < 1.0e-8) { e = vec3<f32>(-sin(lon), cos(lon), 0.0); }
  e = normalize(e);
  let ps = 1.0 + PS[c];
  let at = vec3<i32>(vec2<i32>(gid.xy), 0);
  var up = 0.0;
  if (VERTICAL) { up = mix(climb(q0), climb(q1), w); }
  textureStore(M1, at, vec4<f32>(ps, ps * dot(v, e), ps * dot(v, cross(r, e)), ps * up));
  textureStore(M2, at, vec4<f32>(temp, select(here.y / A.gravity, exp(here.x), high), 1000.0 * vapor, 0.0));
  textureStore(M3, at, vec4<f32>(cd.x, pv, cd.y, 2.0 + rain));
}
