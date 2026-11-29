// Sinks in the second gravity kick (the <psink> slot of gravity/correct.wgsl and amr/correct.wgsl),
// before the kick, as the point masses' sinks take their gas (gravity/sink.wgsl):
//
// - A cell claimed by a sink (particles/sink_claim.wgsl) gives it the gas above the threshold
//   density, with that gas's momentum and its share of the energy, if the gas is bound to the
//   sink: its kinetic energy relative to the sink below the sink's pull at that distance (the
//   simplest form of the bound test of Federrath et al. 2010, ApJ 713, 269).
// - A cell claimed by none, at the finest level, above the threshold, at a minimum of the
//   potential among its face neighbors, and with converging flow makes a new sink: a particle at
//   its center, moving with its gas, which takes the gas above the threshold (Federrath et al.'s
//   creation checks less their Jeans and bound tests). Two cells that
//   pass in one step make two sinks; no merging (plans/hybrid-particles.md non-goals).
//
// With an accretion luminosity (SP.c.z, f_acc / R_*), gas of mass dm that a sink of mass M takes
// releases f_acc G M dm / R_* as heat in the gas the cell keeps (the gas then radiates it in the
// step's radiation sweeps): the light of the protostar the sink stands for, released where its
// gas came from, as Offner et al. (2009, ApJ 703, 131) release it about the sink.
//
// What a sink takes is summed in fixed point (sink_give) and handed to its particle after the pass
// (particles/sink_finalize.wgsl), so mass and momentum are conserved to that rounding whatever
// order the cells run in. A sink made here is only recorded (its copy, particles/sinks_common.wgsl):
// its particle is made after the pass, which keeps the particles' buffers out of this one. The
// claim word is read and reset here, cell by cell.
// The threshold is the density at which the Jeans length is four finest cells, unless the
// setup gives one (src/particles/sinks.ts). Requires the host's N1 (the updated state) and G
// (the field; w the potential), and <psinkgrid>.
#include "particles/common.wgsl"
#include "particles/sinks_common.wgsl"
#include <psinkgrid>

struct SinkLeft {
  u1: vec4<f32>,
  u2: vec4<f32>,
}

fn sk_vel(c: vec3<i32>) -> vec3<f32> {
  let w = textureLoad(N1, c, 0);
  return w.yzw / max(w.x, 1e-30);
}

// The cell at texel c (leaf `slot`, cell l of it; on the uniform grid slot is -1 and l is c), at x,
// of size h, in a step of dt: what is left of its state (u2's E without the field's energy).
fn light_sinks(u1: vec4<f32>, u2: vec4<f32>, c: vec3<i32>, slot: i32, l: vec3<i32>, x: vec3<f32>, h: f32, dt: f32) -> SinkLeft {
  let claim = atomicExchange(&SB[claim_word(sk_key(slot, l))], SINK_NONE);
  var out = SinkLeft(u1, u2);
  if (!(dt > 0.0)) { return out; }
  let rho = u1.x;
  let thr = SP.a.x;
  if (!(rho > thr)) { return out; }
  let excess = rho - thr;
  let flat = SP.b.w < 3.0;
  let vol = h * h * select(h, 1.0, flat);
  var take = 0.0;
  var s = SINK_NONE;
  if (claim != SINK_NONE) {
    s = claim & 0xfffu;
    let pm = info_pm(s);
    let m = pm.w;
    let dv = u1.yzw / rho - info_vs(s).xyz;
    let d = max(length(x - pm.xyz), 0.5 * h);
    if (m <= 0.0 || 0.5 * dot(dv, dv) < SP.a.z * m / d) { take = excess; }
  } else if (SP.b.z > 0.0 && sk_finest(slot)) {
    let phi0 = textureLoad(G, c, 0).w;
    var minimum = true;
    var div = 0.0;
    let axes = select(3, 2, flat);
    for (var a = 0; a < axes; a++) {
      var e = vec3<i32>(0);
      e[a] = 1;
      if (sk_phi_in(l + e) && textureLoad(G, c + e, 0).w <= phi0) { minimum = false; }
      if (sk_phi_in(l - e) && textureLoad(G, c - e, 0).w < phi0) { minimum = false; }
      // (A cell at the edge of its block has its state's neighbor on one side alone: one-sided there.)
      let up = sk_in(l + e);
      let down = sk_in(l - e);
      if (up && down) { div += (sk_vel(c + e)[a] - sk_vel(c - e)[a]) / (2.0 * h); }
      else if (up) { div += (sk_vel(c + e)[a] - sk_vel(c)[a]) / h; }
      else if (down) { div += (sk_vel(c)[a] - sk_vel(c - e)[a]) / h; }
    }
    if (minimum && div < 0.0) {
      // A candidate: made into a sink after the kick (particles/sink_finalize.wgsl), with what it takes here.
      let k = atomicAdd(&HEAD[PH_CAND], 1u);
      if (k < CAND_MAX) {
        let o = cand_base() + k * CAND_WORDS;
        let dm = excess * vol;
        let dp = u1.yzw * (excess / rho) * vol;
        atomicStore(&SB[o], sk_key(slot, l));
        atomicStore(&SB[o + 1u], bitcast<u32>(x.x));
        atomicStore(&SB[o + 2u], bitcast<u32>(x.y));
        atomicStore(&SB[o + 3u], bitcast<u32>(x.z));
        atomicStore(&SB[o + 4u], bitcast<u32>(dm));
        atomicStore(&SB[o + 5u], bitcast<u32>(dp.x));
        atomicStore(&SB[o + 6u], bitcast<u32>(dp.y));
        atomicStore(&SB[o + 7u], bitcast<u32>(dp.z));
        let f = thr / rho;
        out.u1 = vec4<f32>(u1.x * f, u1.yzw * f);
        out.u2 = vec4<f32>(u2.x * f, u2.y * f, u2.z * f, u2.w);
      }
      return out;
    }
  }
  if (take > 0.0 && s != SINK_NONE) {
    let f = (rho - take) / rho;
    sink_give(s, take * vol, u1.yzw * (take / rho) * vol);
    out.u1 = vec4<f32>(u1.x * f, u1.yzw * f);
    // The accretion energy per unit volume, G M (take) f_acc / R_*, as heat.
    let heat = SP.a.z * max(info_pm(s).w, 0.0) * take * bitcast<f32>(SP.c.z);
    out.u2 = vec4<f32>(u2.x * f + heat, u2.y * f + heat, u2.z * f, u2.w);
  }
  return out;
}
