// Without a magnetic field: none of the total energy is the field's (radiation/commit.wgsl, and
// amr/rad_commit.wgsl by block slot and cell).
fn rad_eb(c: vec3<i32>) -> f32 {
  return 0.0;
}
fn rad_eb_blk(slot: i32, l: vec3<i32>) -> f32 {
  return 0.0;
}
