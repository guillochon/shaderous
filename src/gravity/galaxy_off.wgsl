// The galaxy slot's stub for a run with no galaxy (sim.ts hydroSlots; gravity/ext.wgsl): the
// potential's forms are not in the shader at all, where compiling them would cost the pass its
// share of a cold compile (the galaxy's halo, disk, bulge and spiral are about a sixth of the
// AMR update once the compiler has inlined its calls). gravity/galaxy.wgsl is the real one.
fn gal_on() -> bool { return false; }
fn gal_accel(x: vec3<f32>) -> vec3<f32> { return vec3<f32>(0.0); }
fn gal_accel_wb(x: vec3<f32>, h: f32) -> vec3<f32> { return vec3<f32>(0.0); }
fn gal_dphi(x: vec3<f32>, dx: vec3<f32>) -> f32 { return 0.0; }
fn gal_phi(x: vec3<f32>) -> f32 { return 0.0; }
