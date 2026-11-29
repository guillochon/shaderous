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

@group(0) @binding(1) var<storage, read> clock: Clock;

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

// Every claim word set to none, and every supernova word to zero: once, when the run starts
// (afterwards the pass that takes the gas resets each word it reads).
@compute @workgroup_size(256)
fn fill(@builtin(global_invocation_id) gid: vec3<u32>) {
  let i = gid.x + gid.y * 65535u * 256u;
  let sn = SP.c.w > 0u && i >= SP.c.w;
  if (claim_base() + i < arrayLength(&SB)) { atomicStore(&SB[claim_base() + i], select(SINK_NONE, 0u, sn)); }
}

// Delayed supernovae (SP.e.w > 0): each star adds the energy its supernovae release in this step,
// an even rate from SP.e.z to SP.e.w after its birth, to the word of the cell it is in, which the
// second kick turns into heat (particles/sinks_on.wgsl). A star past the window is flagged done.
// With a return (SP.f.x), the star gives that share of its mass to the gas at the same rate, its
// ejecta and winds: the star loses what the cell's mass word gains (the same rounded units, so the
// two sums agree), and the gas the energy lands in is never only what was there. (The share is
// taken of the star's mass now, not at birth: the whole window returns 1 - exp(-SP.f.x) of it.)
// Its birth is in its flags, in ticks of the window (sn_tick, modulo 2^24, 16 windows): its age
// is the difference, read as signed so a birth a tick ahead of the clock is an age of zero.
@compute @workgroup_size(256)
fn sn(@builtin(global_invocation_id) gid: vec3<u32>) {
  let i = gid.x;
  if (i >= part_count() || !(SP.e.w > 0.0)) { return; }
  let f = part_flags(i);
  if ((f & PF_STAR) == 0u || (f & (PF_DEAD | PF_SN_DONE)) != 0u) { return; }
  let tick = SP.e.w / 1048576.0;
  let d = (sn_tick(clock.t) - (f >> PF_TICK_SHIFT)) & 0xffffffu;
  let age = select(f32(d) * tick, 0.0, d >= 0x800000u);
  let a1 = age + clock.dt;
  if (age > SP.e.w) {
    ACC[i].w = bitcast<f32>(f | PF_SN_DONE);
    return;
  }
  let share = max(0.0, min(a1, SP.e.w) - max(age, SP.e.z)) / max(SP.e.w - SP.e.z, 1e-30);
  if (!(share > 0.0)) { return; }
  let key = sink_key_at(POS[i].xyz);
  let units = u32(round(share * POS[i].w / SP.d.w * 1048576.0));
  if (units > 0u) { atomicAdd(&SB[sn_word(key)], units); }
  if (SP.f.x > 0.0) {
    let mu = u32(round(SP.f.x * share * POS[i].w / sn_munit()));
    if (mu > 0u) {
      atomicAdd(&SB[sn_mass_word(key)], mu);
      POS[i].w = max(POS[i].w - f32(mu) * sn_munit(), 0.0);
    }
  }
}
