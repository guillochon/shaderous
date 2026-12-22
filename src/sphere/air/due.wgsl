// Whether this step hands the air across the standard surfaces: every so many steps that the clock counts, so
// that a held step (of no length: a movie's frame) does not move the turn. Writes the dispatches.
#include "sphere/air/common.wgsl"
@group(0) @binding(1) var<storage, read> CLOCK: array<f32>;
@group(0) @binding(2) var<storage, read_write> ARGS: array<u32>;
fn groups(n: u32) -> vec3<u32> {
  let g = (n + 255u) / 256u;
  let x = A.row / 256u;
  return vec3<u32>(min(g, x), (g + x - 1u) / x, 1u);
}
@compute @workgroup_size(1)
fn main() {
  let due = CLOCK[0] > 0.0 && (u32(CLOCK[3]) + 1u) % A.every == 0u;
  let a = select(vec3<u32>(0u), groups(A.cells), due);
  let b = select(vec3<u32>(0u), groups(A.cells * A.layers), due);
  ARGS[0] = a.x; ARGS[1] = a.y; ARGS[2] = a.z;
  ARGS[3] = b.x; ARGS[4] = b.y; ARGS[5] = b.z;
}
