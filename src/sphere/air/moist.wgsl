// Water in the air (src/sphere/moist.ts moistColumn), a column at a time: rain and the heat it frees, evaporation and friction at the
// ground, and the mixing of the lowest air. HEAT is cp times the virtual potential temperature.
#include "sphere/air/common.wgsl"
struct Moist {
  sea: f32, poles: f32, width: f32, exchange: f32,
  friction: f32, speed: f32, R: f32, cp: f32,
  g: f32, shore: f32, days: f32, deep: f32,  // deep: the least depth whose turbulence mixes the lowest air, m
  length2: f32,                              // (mix_rate.wgsl)
  mapped: f32,                               // 1 where GROUND holds, after the heights, the sea's temperature under each cell, 0 on land
  rough: f32, _p2: f32,                      // rough: the drag coefficient of land, or 0 where it is the sea's
}
@group(0) @binding(1) var<storage, read_write> U: array<vec4<f32>>;
@group(0) @binding(2) var<storage, read_write> HEAT: array<f32>;
@group(0) @binding(3) var<storage, read_write> VAPOR: array<f32>;
@group(0) @binding(4) var<storage, read> CLOCK: array<f32>;
@group(0) @binding(5) var<storage, read> CELL: array<Cell>;
@group(0) @binding(6) var<storage, read_write> PS: array<f32>;       // the ground's pressure, then the rain (mm a day) over every cell
@group(0) @binding(7) var<storage, read_write> SCRATCH: array<vec2<f32>>;
@group(0) @binding(8) var<storage, read> GROUND: array<f32>;
@group(0) @binding(9) var<uniform> M: Moist;
#include "sphere/air/exner.wgsl"
const LATENT = 2.5e6;
const RV = 461.5;
const LIGHTER = 0.608;

fn saturation(p: f32, T: f32) -> f32 {
  return M.R / RV * 610.78 / p * exp(-LATENT / RV * (1.0 / T - 1.0 / 273.16));
}
// How strongly the air on both sides of a surface at p mixes, over the exchange with the ground: T the mean virtual
// temperature there, gap the pressure between the two layers' middles, k the wind, height and time.
fn joined(p: f32, T: f32, gap: f32, k: f32) -> f32 {
  let x = max(85000.0 - p, 0.0) / 10000.0;
  let r = M.g * p / (M.R * T);
  return exp(-x * x) * k * r * r / gap;
}

@compute @workgroup_size(256)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
  let c = item(gid);
  let dt = CLOCK[0];
  // (A held step changes nothing, to the bit.)
  if (c >= A.cells || dt == 0.0) { return; }
  let N = A.cells;
  let K = A.layers;
  let s = 86400.0 * dt;
  // Rain. From here HEAT holds the temperature, and SCRATCH.x Pi, until the way back up.
  var p = 0.0;
  var rain = 0.0;
  for (var k = 0u; k < K; k++) {
    let i = k * N + c;
    let d = U[i].x;
    let e = mean_exner(p, d);
    var q = VAPOR[i];
    var T = HEAT[i] * e / A.cp / (1.0 + LIGHTER * q);
    let most = saturation(1.0e5 * (p + 0.5 * d), T);
    if (q > most) {
      let x = (q - most) / (1.0 + LATENT / M.cp * LATENT * most / (RV * T * T));
      T += LATENT / M.cp * x;
      q -= x;
      rain += x * d * 1.0e5 / M.g;
    }
    VAPOR[i] = q;
    HEAT[i] = T;
    SCRATCH[i].x = e;
    p += d;
  }
  PS[N + c] += (rain / dt - PS[N + c]) * min(1.0, dt / M.days);
  // The lowest layer and the ground.
  let b = (K - 1u) * N + c;
  let low = U[b];
  let za = 0.5 * M.R / M.g * HEAT[b] * (1.0 + LIGHTER * VAPOR[b]) * log(p / (p - low.x));
  let wind = length(low.yzw) / low.x / M.speed;
  let mapped = M.mapped > 0.5;
  let wet = select(GROUND[c] <= M.shore * A.gravity * 0.001, GROUND[select(c, N + c, mapped)] > 0.0, mapped);
  let drag = M.friction * select(select(2.0e-3, 7.0e-4 + 6.5e-5 * wind, wind < 20.0), M.rough, !wet && M.rough > 0.0);
  U[b] = vec4<f32>(low.x, low.yzw / (1.0 + drag * wind * s / za));
  if (wet) {
    let w = M.exchange * wind * s / za;
    var sea = M.sea;
    if (mapped) {
      sea = GROUND[N + c];
    } else if (M.width > 0.0) {
      let y = asin(clamp(CELL[c].geom.z, -1.0, 1.0)) / M.width;
      sea = M.poles + (M.sea - M.poles) * exp(-0.5 * y * y);
    }
    HEAT[b] = (HEAT[b] + w * sea) / (1.0 + w);
    VAPOR[b] = (VAPOR[b] + w * saturation(1.0e5 * p, sea)) / (1.0 + w);
  }
  // The mixing between neighbors, at the step's end: down the column, and back up. U holds the wind meanwhile, HEAT the potential temperature.
  let strength = wind * max(za, M.deep) * s;
  var up = 0.0;
  var e1 = 0.0;
  var e2 = 0.0;
  var v0 = vec3<f32>(0.0);
  var h0 = 0.0;
  var q0 = 0.0;
  p = 0.0;
  var T = HEAT[c];
  var q = VAPOR[c];
  for (var k = 0u; k < K; k++) {
    let i = k * N + c;
    let u = U[i];
    let d = 1.0e5 * u.x;
    let e = SCRATCH[i].x;
    p += u.x;
    var down = 0.0;
    var T1 = 0.0;
    var q1 = 0.0;
    if (k + 1u < K) {
      T1 = HEAT[i + N];
      q1 = VAPOR[i + N];
      down = joined(1.0e5 * p, 0.5 * (T * (1.0 + LIGHTER * q) + T1 * (1.0 + LIGHTER * q1)), 0.5e5 * (u.x + U[i + N].x), strength);
    }
    let n1 = d + drag * (down + up * (1.0 - e1));
    let n2 = d + M.exchange * (down + up * (1.0 - e2));
    v0 = (d * u.yzw / u.x + drag * up * v0) / n1;
    h0 = (d * T / e + M.exchange * up * h0) / n2;
    q0 = (d * q + M.exchange * up * q0) / n2;
    U[i] = vec4<f32>(u.x, v0);
    HEAT[i] = h0;
    VAPOR[i] = q0;
    e1 = drag * down / n1;
    e2 = M.exchange * down / n2;
    SCRATCH[i] = vec2<f32>(e1, e2);
    up = down;
    T = T1;
    q = q1;
  }
  v0 = vec3<f32>(0.0);
  h0 = 0.0;
  q0 = 0.0;
  for (var j = 0u; j < K; j++) {
    let i = (K - 1u - j) * N + c;
    let f = SCRATCH[i];
    let u = U[i];
    v0 = u.yzw + f.x * v0;
    h0 = HEAT[i] + f.y * h0;
    q0 = VAPOR[i] + f.y * q0;
    U[i] = vec4<f32>(u.x, u.x * v0);
    HEAT[i] = A.cp * h0 * (1.0 + LIGHTER * q0);
    VAPOR[i] = q0;
  }
}
