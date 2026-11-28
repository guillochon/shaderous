// The particles' density at a leaf cell of the block grid, from their deposit (particles/deposit_blocks.wgsl),
// for the passes that make the Poisson source and the boundary's multipoles (amr/gravity/rhs.wgsl,
// amr/multipole.wgsl: the <prhob> slot). Requires P and amr/grid.wgsl (BS).

struct PartDepB {
  lo: vec4<f32>,
  hi: vec4<f32>,
  info: vec4<u32>,
  dxf: vec4<f32>,
  dep: vec4<f32>,   // (fixed-point units per unit density, its inverse, the reference density, 0)
}
@group(0) @binding(74) var<uniform> PDB: PartDepB;
@group(0) @binding(80) var<storage, read> DEPB: array<u32>;

fn particle_rho_blk(slot: i32, l: vec3<i32>) -> f32 {
  let i = u32(slot) * u32(BS * BS * BS) + u32((l.z * BS + l.y) * BS + l.x);
  return (f32(DEPB[2u * i + 1u]) * 4294967296.0 + f32(DEPB[2u * i])) * PDB.dep.y;
}
