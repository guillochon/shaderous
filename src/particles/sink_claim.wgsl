// Each cell within a sink's accretion radius, claimed for the nearest sink (plans/hybrid-particles.md 3.8):
// a workgroup per sink walks the finest level's cells in the cube about it, and each within the
// radius takes the atomic minimum of (distance, sink) into its claim word (particles/sinks_common.wgsl),
// so the nearest sink wins whatever order the workgroups run in, and ties go to the lower index.
// A cell of a coarser level is reached at several of the finest lattice's points and keeps the
// nearest. Runs after the field is solved and before the pass that takes the gas
// (particles/sinks_on.wgsl in the second kick).
#include "hydro/common.wgsl"
#include "particles/common.wgsl"
#include "particles/sinks_common.wgsl"
#include <psinkgrid>

@compute @workgroup_size(64)
fn main(@builtin(local_invocation_index) li: u32, @builtin(workgroup_id) wg: vec3<u32>) {
  let s = wg.x;
  if (s >= sink_count()) { return; }
  let i = sink_index(s);
  if (i >= part_count() || (part_flags(i) & PF_DEAD) != 0u) { return; }
  let x0 = POS[i].xyz;
  // The sink as the second kick sees it, for its bound test (particles/sinks_on.wgsl).
  if (li == 0u) { info_set(s, POS[i], vec4<f32>(VEL[i].xyz, 0.0)); }
  let h = SP.a.w;
  let r = SP.a.y;
  let R = i32(ceil(r / h));
  let side = 2 * R + 1;
  let flat = part_dims() < 3u;
  let total = u32(side * side * select(side, 1, flat));
  // The finest cell holding the sink, from the domain's corner.
  let base = vec3<i32>(floor((x0 - PU.lo.xyz) / h));
  for (var k = li; k < total; k += 64u) {
    let ki = i32(k);
    var o = vec3<i32>(ki % side, (ki / side) % side, ki / (side * side)) - vec3<i32>(R);
    if (flat) { o.z = 0; }
    var p = (vec3<f32>(base + o) + 0.5) * h + PU.lo.xyz;
    if (flat) { p.z = 0.0; }
    if (any(p < PU.lo.xyz) || any(p.xy >= PU.hi.xy) || (!flat && p.z >= PU.hi.z)) { continue; }
    let d = length(p - x0);
    if (d > r) { continue; }
    let q = u32(min(d / r, 0.999999) * 1048575.0);
    atomicMin(&SB[claim_word(sink_key_at(p))], (q << 12u) | s);
  }
}

// Every claim word set to none: once, when the run starts (afterwards the pass that takes the gas
// resets each word it reads).
@compute @workgroup_size(256)
fn fill(@builtin(global_invocation_id) gid: vec3<u32>) {
  let i = gid.x + gid.y * 65535u * 256u;
  if (claim_base() + i < arrayLength(&SB)) { atomicStore(&SB[claim_base() + i], SINK_NONE); }
}
