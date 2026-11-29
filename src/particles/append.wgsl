// One particle appended on the GPU (a tool's tracer: src/particles/particles.ts addTool), into the
// next free slot as the head counts them. Sinks are made on the GPU (particles/sink_finalize.wgsl),
// so the CPU does not know how many slots are in use: writing the head from the CPU put a tracer
// over the first sink and cleared the sinks' count. Here the slot is taken from the head itself,
// the rest of the head is left as it is, the id is the head's next, and the slot (or 0xffffffff
// with the set full) is written to SLOT for the CPU to read back. The particle passes' dispatch
// grows to cover it.
#include "hydro/common.wgsl"
#include "particles/common.wgsl"

struct Appended {
  pos: vec4<f32>,     // position from the box center, mass
  vel: vec4<f32>,     // velocity
  flags: vec4<u32>,   // flags, 0, 0, 0
}

@group(0) @binding(86) var<storage, read_write> ARGS: array<u32, 4>;
@group(0) @binding(87) var<uniform> ADD: Appended;
@group(0) @binding(88) var<storage, read_write> SLOT: array<u32, 4>;

@compute @workgroup_size(1)
fn main() {
  let idx = atomicLoad(&HEAD[PH_COUNT]);
  if (idx >= PU.info.y) {
    SLOT[0] = 0xffffffffu;
    return;
  }
  atomicStore(&HEAD[PH_COUNT], idx + 1u);
  let id = atomicAdd(&HEAD[PH_NEXT_ID], 1u);
  POS[idx] = ADD.pos;
  VEL[idx] = vec4<f32>(ADD.vel.xyz, bitcast<f32>(id));
  ACC[idx] = vec4<f32>(0.0, 0.0, 0.0, bitcast<f32>(ADD.flags.x));
  SLOT[0] = idx;
  ARGS[0] = (idx + 1u + 255u) / 256u;
  ARGS[1] = 1u;
  ARGS[2] = 1u;
}
