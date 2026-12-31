// Clouds and falling rain (src/sphere/drops.ts dropsColumn), a column at a time from the top: cloud to drops, their fall, and what
// condenses and evaporates, with its heat. (Their weight slows the air's rise in rise_stand.wgsl.)
#include "sphere/air/common.wgsl"
#include "sphere/air/water.wgsl"
@group(0) @binding(1) var<storage, read> U: array<vec4<f32>>;
@group(0) @binding(2) var<storage, read_write> HEAT: array<f32>;
@group(0) @binding(3) var<storage, read_write> VAPOR: array<f32>;
@group(0) @binding(4) var<storage, read_write> DROPS: array<vec2<f32>>; // cloud, and what falls
@group(0) @binding(5) var<storage, read> CLOCK: array<f32>;
@group(0) @binding(6) var<storage, read_write> PS: array<f32>;          // the ground's pressure, then the rain (mm a day) over every cell
@group(0) @binding(7) var<uniform> M: Moist;
#include "sphere/air/exner.wgsl"
const MELT = 3.34e5;

@compute @workgroup_size(256)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
  let c = item(gid);
  let dt = CLOCK[0];
  // (A held step changes nothing, to the bit.)
  if (c >= A.cells || dt == 0.0) { return; }
  let N = A.cells;
  let s = 86400.0 * dt;
  var p = 0.0;
  var falling = 0.0; // what the layer above lets fall in the step, as a mass in the layers' unit
  for (var k = 0u; k < A.layers; k++) {
    let i = k * N + c;
    let d = U[i].x;
    let e = mean_exner(p, d);
    let pm = 1.0e5 * (p + 0.5 * d);
    p += d;
    var v = VAPOR[i];
    var cloud = max(DROPS[i].x, 0.0);
    var drop = max(DROPS[i].y, 0.0);
    var T = HEAT[i] * e / A.cp / (1.0 + LIGHTER * v);
    let rho = pm / (M.R * T * (1.0 + LIGHTER * v));
    let thin = sqrt(1.2 / rho);
    let wet = clamp((T - 253.16) / 20.0, 0.0, 1.0);   // the cloud's share of water, the rest ice
    let rain = clamp((T - 271.16) / 4.0, 0.0, 1.0);   // the drops' share of rain, the rest snow
    // Cloud to drops: droplets that have grown large enough to fall, and those that the drops sweep up (at the step's end).
    if (cloud > 0.0) {
      let grown = 1.0e-3 * (max(wet * cloud - 1.0e-3, 0.0) + exp(0.025 * min(T - 273.16, 0.0)) * max((1.0 - wet) * cloud - 1.0e-4, 0.0));
      var sweep = 0.0;
      if (drop > 0.0) { sweep = rain * 2.2 * pow(drop, 0.875) + (1.0 - rain) * 1.486 * pow(rho * drop, 0.8125) * thin * (wet + 0.1 * (1.0 - wet)); }
      let x = cloud - max(0.0, cloud - s * grown) / (1.0 + s * sweep);
      cloud -= x;
      drop += x;
    }
    drop += falling / d;
    // The fall, with the drops that are left at the step's end: at no length of step does more fall than there is.
    falling = 0.0;
    if (drop > 0.0) {
      let x = rho * drop;
      let part = s * thin * (rain * 36.34 * pow(1.0e-3 * x, 0.1364) + (1.0 - rain) * 1.836 * pow(x, 0.0625)) * rho * M.g / (1.0e5 * d);
      falling = drop * d * part / (1.0 + part);
      drop /= 1.0 + part;
    }
    // Vapor to cloud and back, and the drops' evaporation where no cloud is left.
    let most = saturation(pm, T) * (wet + (1.0 - wet) * exp(-MELT / RV * (1.0 / T - 1.0 / 273.16)));
    let slope = 1.0 + LATENT / M.cp * (LATENT + (1.0 - wet) * MELT) * most / (RV * T * T);
    let over = (v - most) / slope;
    var gone = 0.0;
    if (drop > 0.0 && -over > cloud) {
      let dry = 1.0 - v / most;
      let x = rho * drop;
      let y = 1.0e-3 * x;
      let r = (1.6 + 124.9 * pow(y, 0.2046)) * pow(y, 0.525) * dry / (2.55e8 / (pm * most) + 5.4e5) / (1.0e-3 * rho);
      // Snow: flakes of all sizes, each losing vapor by diffusion and the more the faster it falls.
      let l2 = sqrt(x / 9.425e8);
      let L = LATENT + MELT;
      let hold = L / (0.024 * T) * (L / (RV * T) - 1.0) + RV * T / (2.2 * most / 0.622);
      let f = 1.885e7 * dry / (rho * hold) * (0.65 * l2 + 0.44 * sqrt(4.84 * rho / 1.717e-5) * 1.457 * pow(l2, 1.3125));
      gone = min(min(s * (rain * r + (1.0 - rain) * f), -over - cloud), drop);
    }
    let n = max(over, -cloud);
    v += gone - n;
    T += LATENT / M.cp * (n - gone);
    cloud += n;
    drop -= gone;
    VAPOR[i] = v;
    DROPS[i] = vec2<f32>(cloud, drop);
    HEAT[i] = A.cp * T * (1.0 + LIGHTER * v) / e;
  }
  PS[N + c] += (falling * 1.0e5 / M.g / dt - PS[N + c]) * min(1.0, dt / M.days);
}
