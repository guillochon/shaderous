// How far sideways turbulence mixes the air of each layer in a step (Smagorinsky 1963; src/sphere/moist.ts sidewaysRate): the square
// of a length times the rate at which the wind is deformed, on the unit sphere, and no more than keeps the mixing stable.
#include "sphere/air/common.wgsl"
struct Around { nbr: array<u32, 6>, w: array<f32, 6>, slope: array<f32, 6> }
struct Moist { a: vec4<f32>, b: vec4<f32>, c: vec4<f32>, length2: f32, _p0: f32, _p1: f32, _p2: f32 }
@group(0) @binding(1) var<storage, read> U: array<vec4<f32>>;
@group(0) @binding(2) var<storage, read> CLOCK: array<f32>;
@group(0) @binding(3) var<storage, read> AROUND: array<Around>;
@group(0) @binding(4) var<storage, read> CELL: array<Cell>;
@group(0) @binding(5) var<storage, read_write> RATE: array<f32>;
@group(0) @binding(6) var<uniform> M: Moist;

@compute @workgroup_size(256)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
  let i = item(gid);
  if (i >= A.cells * A.layers) { return; }
  let c = i % A.cells;
  let off = i - c;
  let r = CELL[c].geom.xyz;
  let v = U[i].yzw / U[i].x;
  // The wind's gradient, one row for each of its components.
  var a = vec3<f32>(0.0);
  var b = vec3<f32>(0.0);
  var d = vec3<f32>(0.0);
  var most = 0.0;
  for (var j = 0u; j < 6u; j++) {
    let m = AROUND[c].nbr[j];
    if (m == NONE) { continue; }
    most += AROUND[c].w[j];
    let x = CELL[c].grad[3u * j];
    let g = vec3<f32>(x, CELL[c].grad[3u * j + 1u], CELL[c].grad[3u * j + 2u]);
    let u = U[off + m];
    let t = u.yzw / u.x - v;
    a += t.x * g;
    b += t.y * g;
    d += t.z * g;
  }
  let turn = dot(r, vec3<f32>(d.y - b.z, a.z - d.x, b.x - a.y));
  let open = a.x + b.y + d.z;
  let bend = sqrt(max(0.0, 2.0 * (dot(a, a) + dot(b, b) + dot(d, d)) - turn * turn - open * open));
  RATE[i] = min(M.length2 * bend / A.radius * CLOCK[0], 0.5 / most);
}
