// The light particles' part of self-gravity's net force on the block grid (amr/gravity/self_force.wgsl):
// their sum of m g in the field just written (xyz) and their mass (w), from their sums
// (particles/reduce.wgsl, channels 9-11 and 1), reduced just before.
@group(0) @binding(2) var<storage, read> PSUMS: array<f32>;

fn particle_mg() -> vec4<f32> {
  return vec4<f32>(PSUMS[9], PSUMS[10], PSUMS[11], PSUMS[1]);
}
