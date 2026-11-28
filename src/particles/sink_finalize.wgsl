// After the second kick, which takes the gas (particles/sinks_on.wgsl): each sink's particle given
// what it took, mass and momentum, and the sums cleared. A sink the kick made this step gets its
// particle here, at the cell where it was made, with the mass and momentum it took. Then (`args`)
// the particle passes' dispatch for the slots now in use (a buffer of its own: particles/particles.ts).
#include "hydro/common.wgsl"
#include "particles/common.wgsl"
#include "particles/sinks_common.wgsl"

@group(0) @binding(86) var<storage, read_write> ARGS: array<u32, 4>;

@compute @workgroup_size(64)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
  let s = gid.x;
  if (s >= sink_count()) { return; }
  let o = s * SACC_WORDS;
  let dm = sacc_read(o) / SP.b.x;
  let dp = vec3<f32>(sacc_read(o + 2u) - sacc_read(o + 4u), sacc_read(o + 6u) - sacc_read(o + 8u), sacc_read(o + 10u) - sacc_read(o + 12u)) / SP.b.y;
  for (var k = 0u; k < 14u; k++) { atomicStore(&SB[sacc_base() + o + k], 0u); }
  let vs = info_vs(s);
  if (vs.w > 0.5) {
    // Made this step: its particle, if there is room (else the sink is dropped, and the gas it took
    // with it: the count of sinks says so against the particles').
    let pm = info_pm(s);
    let idx = atomicAdd(&HEAD[PH_COUNT_S], 1u);
    if (idx >= SP.c.y || !(dm > 0.0)) {
      atomicStore(&SB[s], SINK_NONE);
      info_set(s, vec4<f32>(pm.xyz, 0.0), vec4<f32>(0.0));
      return;
    }
    let id = atomicAdd(&HEAD[PH_NEXT_ID_S], 1u);
    let v = dp / dm;
    POS[idx] = vec4<f32>(pm.xyz, dm);
    VEL[idx] = vec4<f32>(v, bitcast<f32>(id));
    ACC[idx] = vec4<f32>(0.0, 0.0, 0.0, bitcast<f32>(PF_SINK));
    atomicStore(&SB[s], idx);
    info_set(s, vec4<f32>(pm.xyz, dm), vec4<f32>(v, 0.0));
    return;
  }
  let i = sink_index(s);
  if (i >= part_count() || (part_flags(i) & PF_DEAD) != 0u || !(dm > 0.0)) { return; }
  let m = POS[i].w;
  let mn = m + dm;
  VEL[i] = vec4<f32>((m * VEL[i].xyz + dp) / mn, VEL[i].w);
  POS[i] = vec4<f32>(POS[i].xyz, mn);
}

@compute @workgroup_size(1)
fn args() {
  let n = part_count();
  ARGS[0] = (n + 255u) / 256u;
  ARGS[1] = 1u;
  ARGS[2] = 1u;
}
