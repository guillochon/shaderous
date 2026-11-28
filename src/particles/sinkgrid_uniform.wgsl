// Sinks on the uniform grid: the claim word of the cell that holds a point (particles/sink_claim.wgsl),
// and what the pass that takes the gas needs of a cell (particles/sinks_on.wgsl). Requires P.

fn sink_key_at(p: vec3<f32>) -> u32 {
  let n = vec3<i32>(P.dims.xyz);
  var c = clamp(vec3<i32>(floor((p - P.org.xyz) / P.dx)), vec3<i32>(0), n - 1);
  if (P.dims.z == 1u) { c.z = 0; }
  return (u32(c.z) * P.dims.y + u32(c.y)) * P.dims.x + u32(c.x);
}

// The claim word of cell l (the uniform grid's cell index; `slot` is unused).
fn sk_key(slot: i32, l: vec3<i32>) -> u32 {
  return (u32(l.z) * P.dims.y + u32(l.y)) * P.dims.x + u32(l.x);
}
// Every cell is at the finest level.
fn sk_finest(slot: i32) -> bool {
  return true;
}
// A neighbor's state and field can be read: it is on the grid.
fn sk_in(l: vec3<i32>) -> bool {
  return all(l >= vec3<i32>(0)) && all(l < vec3<i32>(P.dims.xyz));
}
fn sk_phi_in(l: vec3<i32>) -> bool {
  return sk_in(l);
}
