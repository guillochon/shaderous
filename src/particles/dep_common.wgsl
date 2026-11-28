// The uniform grid's deposit sums: two words per cell, in x-fastest order (particles/deposit_uniform.wgsl).
fn dep_index(c: vec3<i32>) -> u32 {
  return (u32(c.z) * P.dims.y + u32(c.y)) * P.dims.x + u32(c.x);
}
