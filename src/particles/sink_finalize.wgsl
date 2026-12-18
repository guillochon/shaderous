// After the second kick, which takes the gas (particles/sinks_on.wgsl): each sink's particle given
// what it took, mass and momentum, and the sums cleared (main). Its acceleration, which the next
// opening kick uses (particles/drift.wgsl), becomes the mass-weighted mean of its own and the
// gas's where it was taken (particles/sinks_on.wgsl has why). Then (args, one thread) the
// candidates the kick found are made into sinks, in the order of their cells' keys so that a run is
// the same every time: each a particle at its cell, with the mass and momentum it took there; and
// the particle passes' dispatch set for the slots now in use (a buffer of its own: particles/particles.ts).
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
  let df = vec3<f32>(sacc_read(o + 14u) - sacc_read(o + 16u), sacc_read(o + 18u) - sacc_read(o + 20u), sacc_read(o + 22u) - sacc_read(o + 24u)) / SP.b.y;
  for (var k = 0u; k < 26u; k++) { atomicStore(&SB[sacc_base() + o + k], 0u); }
  let i = sink_index(s);
  if (i >= part_count() || (part_flags(i) & PF_DEAD) != 0u || !(dm > 0.0)) { return; }
  let m = POS[i].w;
  let mn = m + dm;
  VEL[i] = vec4<f32>((m * VEL[i].xyz + dp) / mn, VEL[i].w);
  POS[i] = vec4<f32>(POS[i].xyz, mn);
  ACC[i] = vec4<f32>((m * ACC[i].xyz + df) / mn, ACC[i].w);
}

// The stars the kick recorded (particles/sinks_on.wgsl sk_star), one thread each, made into
// particles in the slots after those in use (their order is the threads', which changes nothing a
// particle does). A star with no room is lost, its gas already taken.
@compute @workgroup_size(64)
fn stars(@builtin(global_invocation_id) gid: vec3<u32>) {
  let s = gid.x;
  if (s >= min(atomicLoad(&HEAD[PH_STARS]), STAR_MAX)) { return; }
  let idx = atomicAdd(&HEAD[PH_COUNT_S], 1u);
  if (idx >= SP.c.y) {
    atomicSub(&HEAD[PH_COUNT_S], 1u);
    return;
  }
  let id = atomicAdd(&HEAD[PH_NEXT_ID_S], 1u);
  let o = star_base() + s * STAR_WORDS;
  let w = array<f32, 7>(
    bitcast<f32>(atomicLoad(&SB[o])), bitcast<f32>(atomicLoad(&SB[o + 1u])), bitcast<f32>(atomicLoad(&SB[o + 2u])),
    bitcast<f32>(atomicLoad(&SB[o + 3u])), bitcast<f32>(atomicLoad(&SB[o + 4u])), bitcast<f32>(atomicLoad(&SB[o + 5u])), bitcast<f32>(atomicLoad(&SB[o + 6u])));
  let m = w[3];
  POS[idx] = vec4<f32>(w[0], w[1], w[2], m);
  VEL[idx] = vec4<f32>(vec3<f32>(w[4], w[5], w[6]) / max(m, 1e-30), bitcast<f32>(id));
  // (With delayed supernovae, the time it formed above the flags: particles/common.wgsl PF_TICK_SHIFT.)
  // (Its acceleration the gas's where it formed, for the next opening kick.)
  let ga = vec3<f32>(bitcast<f32>(atomicLoad(&SB[o + 8u])), bitcast<f32>(atomicLoad(&SB[o + 9u])), bitcast<f32>(atomicLoad(&SB[o + 10u])));
  ACC[idx] = vec4<f32>(ga, bitcast<f32>(PF_STAR | (atomicLoad(&SB[o + 7u]) << PF_TICK_SHIFT)));
}

fn cand_f(k: u32, w: u32) -> f32 {
  return bitcast<f32>(atomicLoad(&SB[cand_base() + k * CAND_WORDS + w]));
}

@compute @workgroup_size(1)
fn args() {
  let n = min(atomicLoad(&HEAD[PH_CAND]), CAND_MAX);
  // Selection by key: each round makes the candidate with the least key not yet made.
  var last = 0u;
  var first = true;
  for (var r = 0u; r < n; r++) {
    var best = CAND_MAX;
    var key = 0xffffffffu;
    for (var k = 0u; k < n; k++) {
      let kk = atomicLoad(&SB[cand_base() + k * CAND_WORDS]);
      if ((first || kk > last) && kk <= key) { key = kk; best = k; }
    }
    if (best == CAND_MAX) { break; }
    last = key;
    first = false;
    let sn = atomicLoad(&HEAD[PH_SINKS]);
    let idx = atomicLoad(&HEAD[PH_COUNT_S]);
    let dm = cand_f(best, 4u);
    // No room for its sink or its particle: the gas it took is lost (the counts say so).
    if (sn >= SP.c.x || idx >= SP.c.y || !(dm > 0.0)) { continue; }
    atomicStore(&HEAD[PH_SINKS], sn + 1u);
    atomicStore(&HEAD[PH_COUNT_S], idx + 1u);
    let id = atomicAdd(&HEAD[PH_NEXT_ID_S], 1u);
    let x = vec3<f32>(cand_f(best, 1u), cand_f(best, 2u), cand_f(best, 3u));
    let v = vec3<f32>(cand_f(best, 5u), cand_f(best, 6u), cand_f(best, 7u)) / dm;
    POS[idx] = vec4<f32>(x, dm);
    VEL[idx] = vec4<f32>(v, bitcast<f32>(id));
    ACC[idx] = vec4<f32>(cand_f(best, 8u), cand_f(best, 9u), cand_f(best, 10u), bitcast<f32>(PF_SINK));
    atomicStore(&SB[sn], idx);
    info_set(sn, vec4<f32>(x, dm), vec4<f32>(v, 0.0));
  }
  atomicStore(&HEAD[PH_CAND], 0u);
  // The stars made this step (stars, run before this), counted, and their list cleared.
  atomicAdd(&HEAD[PH_STARS_MADE], min(atomicLoad(&HEAD[PH_STARS]), STAR_MAX));
  atomicStore(&HEAD[PH_STARS], 0u);
  let np = part_count();
  ARGS[0] = (np + 255u) / 256u;
  ARGS[1] = 1u;
  ARGS[2] = 1u;
}
