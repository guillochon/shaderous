// What the passes of water in the air know of it (src/sphere/moist.ts moistUniform), and how much vapor air holds.
struct Moist {
  sea: f32, poles: f32, width: f32, exchange: f32,
  friction: f32, speed: f32, R: f32, cp: f32,
  g: f32, shore: f32, days: f32, deep: f32,  // deep: the least depth whose turbulence mixes the lowest air, m
  length2: f32,                              // (mix_rate.wgsl)
  mapped: f32,                               // 1 where GROUND holds, after the heights, the sea's temperature under each cell, 0 on land
  rough: f32,                                // the drag coefficient of land, or 0 where it is the sea's
  cooling: f32,                              // K a day, by radiation
}
const LATENT = 2.5e6;
const RV = 461.5;
const LIGHTER = 0.608;
// The largest share of vapor over water, at a pressure (Pa) and temperature (K).
fn saturation(p: f32, T: f32) -> f32 {
  return M.R / RV * 610.78 / p * exp(-LATENT / RV * (1.0 / T - 1.0 / 273.16));
}
