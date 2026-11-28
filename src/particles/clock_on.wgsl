// The clock's limit from the light particles (hydro/clock.wgsl): no particle crosses more than
// the CFL number of its cell in a step, nor gains more than that from its acceleration
// (|a| dt^2 < C dx). The rates are per unit of each particle's own cell size, set by the closing
// kick of the step before (particles/kick.wgsl), so the same limit serves a block grid.
@group(0) @binding(4) var<storage, read> PRATE: array<u32>;

fn particle_dt(dt0: f32) -> f32 {
  var dt = dt0;
  let v = bitcast<f32>(PRATE[4]);
  let a = bitcast<f32>(PRATE[5]);
  if (v > 0.0) { dt = min(dt, P.cfl / v); }
  if (a > 0.0) { dt = min(dt, P.cfl * sqrt(1.0 / a)); }
  return dt;
}
