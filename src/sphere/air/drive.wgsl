// What drives the air (src/sphere/drive.ts driveColumn and mixColumn), a column at a time: heating toward the
// temperature a star would set, drag near the ground, and the mixing of layers that lie top-heavy.
#include "sphere/air/common.wgsl"
struct Drive {
  pattern: u32,  // 0 even, 1 the square of the latitude's sine, 2 a star that stands still, 3 one that goes around
  least: f32,    // the least temperature asked for, K
  rate: f32,     // how fast the air follows, a day
  ground: f32,   // and near the ground at the equator
  drag: f32,     // the drag's rate at the ground
  depth: f32,    // the share of the ground's pressure above which neither is felt
}
@group(0) @binding(1) var<storage, read_write> U: array<vec4<f32>>;
@group(0) @binding(2) var<storage, read_write> HEAT: array<f32>;
@group(0) @binding(3) var<storage, read> CLOCK: array<f32>;
@group(0) @binding(4) var<storage, read> CELL: array<Cell>;
@group(0) @binding(5) var<storage, read> TABLE: array<vec2<f32>>;
@group(0) @binding(6) var<uniform> D: Drive;
#include "sphere/air/exner.wgsl"

// The temperature asked for at Pi, where the pattern is s.
fn goal(e: f32, s: f32) -> f32 {
  let n = arrayLength(&TABLE);
  let f = clamp(e / 1.1 * f32(n - 1u), 0.0, f32(n) - 1.001);
  let i = u32(f);
  let t = mix(TABLE[i], TABLE[i + 1u], f - f32(i));
  return max(D.least, t.x + t.y * s);
}

@compute @workgroup_size(256)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
  let c = item(gid);
  let dt = CLOCK[0];
  // (A held step changes nothing, to the bit.)
  if (c >= A.cells || dt == 0.0) { return; }
  let N = A.cells;
  let K = A.layers;
  let r = CELL[c].geom.xyz;
  var ps = 0.0;
  for (var k = 0u; k < K; k++) { ps += U[k * N + c].x; }
  var s = 0.0;
  switch (D.pattern) {
    case 1u: { s = r.z * r.z; }
    case 2u: { s = r.x; }
    case 3u: {
      let a = A.omega * CLOCK[1];
      s = r.x * cos(a) - r.y * sin(a);
    }
    default: {}
  }
  let cos2 = 1.0 - r.z * r.z;
  var p = 0.0;
  for (var k = 0u; k < K; k++) {
    let q = k * N + c;
    let u = U[q];
    let e = mean_exner(p, u.x);
    let near = max(0.0, ((p + 0.5 * u.x) / ps - D.depth) / (1.0 - D.depth));
    let w = dt * (D.rate + (D.ground - D.rate) * near * cos2 * cos2);
    HEAT[q] += w / (1.0 + w) * (goal(e, s) * A.cp / e - HEAT[q]);
    U[q] = vec4<f32>(u.x, u.yzw / (1.0 + dt * D.drag * near));
    p += u.x;
  }
  // Top-heavy layers, from the top: each run of them, and the neighbors that the mix would leave top-heavy, to one heat.
  p = 0.0;
  for (var k = 0u; k + 1u < K; k++) {
    let d0 = U[k * N + c].x;
    if (HEAT[k * N + c] >= HEAT[(k + 1u) * N + c]) {
      p += d0;
      continue;
    }
    var a = k;
    var b = k + 1u;
    var top = p;           // the pressure at the block's top
    var low = p + d0;      // and at its last layer's bottom
    var weight = d0 * mean_exner(p, d0);
    var sum = weight * HEAT[k * N + c];
    // (Take in the layer below, then grow either way until it is stable.)
    var next = b;
    var up = false;
    loop {
      let q = next * N + c;
      let d = U[q].x;
      let e = d * mean_exner(select(low, top - d, up), d);
      weight += e;
      sum += e * HEAT[q];
      if (up) { top -= d; } else { low += d; }
      if (b + 1u < K && sum < weight * HEAT[(b + 1u) * N + c]) {
        b++;
        next = b;
        up = false;
        continue;
      }
      if (a > 0u && HEAT[(a - 1u) * N + c] * weight < sum) {
        a--;
        next = a;
        up = true;
        continue;
      }
      break;
    }
    for (var j = a; j <= b; j++) { HEAT[j * N + c] = sum / weight; }
    // (On from the block's last layer, whose top is here.)
    p = low - U[b * N + c].x;
    k = b - 1u;
  }
}
