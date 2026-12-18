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
// Stars by the Schmidt law (SP.d; plans/hybrid-particles.md 3.7's stochastic rule and G6.2): where
// no sink takes the gas, a cell denser than SP.d.x, no hotter than SP.d.y and converging makes a
// star particle of mass m = min(SP.d.w, half the cell's gas) with the probability
// eps_ff (dt / t_ff) (rho V / m) that gives the mean rate rho_* = eps_ff rho / t_ff, from a hash of
// the cell's key and the step count (the same run makes the same stars). The star takes its mass
// and its share of the momentum and energy, and is made after the pass (particles/sink_finalize.wgsl
// stars). Its supernovae, SP.e.x per unit mass formed, are released as heat, stochastically (Dalla
// Vecchia & Schaye 2012, MNRAS 426, 140): the cell is raised by SP.e.y in temperature with the
// probability that gives the mean energy (all of it when that is more than the jump), since heat
// spread evenly at this resolution radiates away before it does work. Without a delay (SP.e.w = 0)
// they go off at once, in the gas the cell keeps; with one, at an even rate from SP.e.z to SP.e.w
// after the star's birth, wherever it then is: each step the stars add their share to their cells'
// words (particles/sink_claim.wgsl sn), which this pass turns into heat.
//
// With an accretion luminosity (SP.c.z, f_acc / R_*), gas of mass dm that a sink of mass M takes
// releases f_acc G M dm / R_* as heat in the gas the cell keeps (the gas then radiates it in the
// step's radiation sweeps): the light of the protostar the sink stands for, released where its
// gas came from, as Offner et al. (2009, ApJ 703, 131) release it about the sink.
//
// The gas a sink or a star takes leaves before the kick, but with the momentum the kick would have
// given it (ga, the acceleration the closing half kick gives the cell's gas, from its caller): the
// particles had their closing kick before this pass (src/sim.ts, amr/amr_sim.ts), in the field of
// the gas they now take too, so that gas's own half of each pair's pull goes with it. And its pull
// in the next opening kick, which reuses this field: the particle's acceleration becomes the
// mass-weighted mean of its own and that of the gas it took (particles/sink_finalize.wgsl), not
// its own alone. Without either, the pull of the gas a sink took went to the sink alone: a sink off
// the center of a collapsing core gained momentum that nothing lost, 6e-2 of the mass times the
// sound speed by t = 3 on blocks in sink-collapse.
//
// What a sink takes is summed in fixed point (sink_give) and handed to its particle after the pass
// (particles/sink_finalize.wgsl), so mass and momentum are conserved to that rounding whatever
// order the cells run in. A sink made here is only recorded (its copy, particles/sinks_common.wgsl):
// its particle is made after the pass, which keeps the particles' buffers out of this one. The
// claim word is read and reset here, cell by cell.
// The threshold is the density at which the Jeans length is four finest cells, unless the
// setup gives one (src/sim.ts sinkThreshold). Requires the host's N1 (the updated state) and G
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

// The divergence of the velocity at cell c (l of its block), one-sided at a block's edge.
fn sk_div(c: vec3<i32>, l: vec3<i32>, h: f32, axes: i32) -> f32 {
  var div = 0.0;
  for (var a = 0; a < axes; a++) {
    var e = vec3<i32>(0);
    e[a] = 1;
    let up = sk_in(l + e);
    let down = sk_in(l - e);
    if (up && down) { div += (sk_vel(c + e)[a] - sk_vel(c - e)[a]) / (2.0 * h); }
    else if (up) { div += (sk_vel(c + e)[a] - sk_vel(c)[a]) / h; }
    else if (down) { div += (sk_vel(c)[a] - sk_vel(c - e)[a]) / h; }
  }
  return div;
}

// A uniform number in [0, 1) from two words (a PCG hash).
fn sk_rand(a: u32, b: u32) -> f32 {
  var h = a * 747796405u + b * 2891336453u + 2891336453u;
  h = ((h >> ((h >> 28u) + 4u)) ^ h) * 277803737u;
  h = (h >> 22u) ^ h;
  return f32(h >> 8u) / 16777216.0;
}

// A star by the Schmidt law in the cell, and its supernovae's heat (above): what is left of its state.
fn sk_star(u1: vec4<f32>, u2: vec4<f32>, c: vec3<i32>, slot: i32, l: vec3<i32>, x: vec3<f32>, h: f32, dt: f32, ga: vec3<f32>) -> SinkLeft {
  var out = SinkLeft(u1, u2);
  let rho = u1.x;
  if (!(SP.d.x > 0.0) || !(rho > SP.d.x)) { return out; }
  if (eos_temperature(rho, u2.y) > SP.d.y) { return out; }
  let flat = SP.b.w < 3.0;
  if (sk_div(c, l, h, select(3, 2, flat)) >= 0.0) { return out; }
  let vol = h * h * select(h, 1.0, flat);
  let cellMass = rho * vol;
  let m = min(SP.d.w, 0.5 * cellMass);
  let tff = sqrt(3.0 * 3.14159265 / (32.0 * SP.a.z * rho));
  let p = SP.d.z * (dt / tff) * (cellMass / m);
  let key = sk_key(slot, l);
  let steps = u32(clock.steps);
  if (sk_rand(key, steps) >= p) { return out; }
  let k = atomicAdd(&HEAD[PH_STARS], 1u);
  if (k >= STAR_MAX) { return out; }
  let o = star_base() + k * STAR_WORDS;
  let mom = (u1.yzw + 0.5 * dt * u1.x * ga) * (m / rho);
  atomicStore(&SB[o], bitcast<u32>(x.x));
  atomicStore(&SB[o + 1u], bitcast<u32>(x.y));
  atomicStore(&SB[o + 2u], bitcast<u32>(x.z));
  atomicStore(&SB[o + 3u], bitcast<u32>(m));
  atomicStore(&SB[o + 4u], bitcast<u32>(mom.x));
  atomicStore(&SB[o + 5u], bitcast<u32>(mom.y));
  atomicStore(&SB[o + 6u], bitcast<u32>(mom.z));
  for (var a = 0u; a < 3u; a++) { atomicStore(&SB[o + 8u + a], bitcast<u32>(ga[a])); }
  let f = 1.0 - m / cellMass;
  out.u1 = vec4<f32>(u1.x * f, u1.yzw * f);
  out.u2 = vec4<f32>(u2.x * f, u2.y * f, u2.z * f, u2.w);
  // With delayed supernovae, the time it formed (the step's end), in the window's ticks
  // (particles/sink_finalize.wgsl puts it in the particle's flags).
  atomicStore(&SB[o + 7u], select(0u, sn_tick(clock.t + dt), SP.e.w > 0.0));
  // Supernovae at birth: released now, in the gas the cell keeps.
  if (!(SP.e.w > 0.0)) { out.u2 = sk_heat(out.u1, out.u2, SP.e.x * m / vol, key, steps); }
  return out;
}

// Supernova energy esn (per unit volume) as heat in the cell, stochastically: the cell is raised by
// SP.e.y in temperature with the probability that gives the mean energy (all of it when that is
// more than the jump).
fn sk_heat(u1: vec4<f32>, u2: vec4<f32>, esn: f32, key: u32, steps: u32) -> vec4<f32> {
  if (!(esn > 0.0)) { return u2; }
  let rn = u1.x;
  let e0 = u2.y;
  let jump = eos_eint_from_T(rn, eos_temperature(rn, e0) + SP.e.y) - e0;
  var heat = 0.0;
  if (!(jump > 0.0) || esn >= jump) { heat = esn; }
  else if (sk_rand(key ^ 0x9e3779b9u, steps) < esn / jump) { heat = jump; }
  return vec4<f32>(u2.x + heat, u2.y + heat, u2.zw);
}

// The cell at texel c (leaf `slot`, cell l of it; on the uniform grid slot is -1 and l is c), at x,
// of size h, in a step of dt: what is left of its state (u2's E without the field's energy).
fn light_sinks(u1: vec4<f32>, u2: vec4<f32>, c: vec3<i32>, slot: i32, l: vec3<i32>, x: vec3<f32>, h: f32, dt: f32, ga: vec3<f32>) -> SinkLeft {
  var out = sinks_take(u1, u2, c, slot, l, x, h, dt, ga);
  // Delayed supernovae: the mass the cell's stars returned this step and the energy they released
  // (particles/sink_claim.wgsl sn). The mass comes first, at the cell's own velocity (its gas's
  // velocity and heat per unit volume unchanged: the returned gas starts cold), so the energy heats
  // what was there and the ejecta together; it is what caps the temperature where the energy
  // lands in near-empty gas, at about the ejecta's own (SP.e.x / SP.f.x per unit mass).
  if (SP.c.w > 0u) {
    let key = sk_key(slot, l);
    let vol = h * h * select(h, 1.0, SP.b.w < 3.0);
    if (SP.f.x > 0.0) {
      let mu = atomicExchange(&SB[sn_mass_word(key)], 0u);
      if (mu > 0u) {
        let dr = f32(mu) * sn_munit() / vol;
        let r0 = out.u1.x;
        let v = out.u1.yzw / max(r0, 1e-30);
        out.u1 = vec4<f32>(r0 + dr, out.u1.yzw + dr * v);
        // (Its kinetic energy into the total, and its share of the passive scalar.)
        out.u2 = vec4<f32>(out.u2.x + 0.5 * dr * dot(v, v), out.u2.y, out.u2.z * (1.0 + dr / max(r0, 1e-30)), out.u2.w);
      }
    }
    let units = atomicExchange(&SB[sn_word(key)], 0u);
    if (units > 0u) {
      out.u2 = sk_heat(out.u1, out.u2, f32(units) * sn_unit() / vol, key, u32(clock.steps));
    }
  }
  return out;
}

// What the sinks take and make, and the stars made, in the cell (above).
fn sinks_take(u1: vec4<f32>, u2: vec4<f32>, c: vec3<i32>, slot: i32, l: vec3<i32>, x: vec3<f32>, h: f32, dt: f32, ga: vec3<f32>) -> SinkLeft {
  let claim = atomicExchange(&SB[claim_word(sk_key(slot, l))], SINK_NONE);
  var out = SinkLeft(u1, u2);
  if (!(dt > 0.0)) { return out; }
  let rho = u1.x;
  let thr = SP.a.x;
  // Below the sinks' threshold (or without sinks): a star by the Schmidt law, if any.
  if (!(rho > thr)) { return sk_star(u1, u2, c, slot, l, x, h, dt, ga); }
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
    let axes = select(3, 2, flat);
    for (var a = 0; a < axes; a++) {
      var e = vec3<i32>(0);
      e[a] = 1;
      if (sk_phi_in(l + e) && textureLoad(G, c + e, 0).w <= phi0) { minimum = false; }
      if (sk_phi_in(l - e) && textureLoad(G, c - e, 0).w < phi0) { minimum = false; }
    }
    // (A cell at the edge of its block has its state's neighbor on one side alone: one-sided there.)
    let div = sk_div(c, l, h, axes);
    if (minimum && div < 0.0) {
      // (The sinks' own test of converging flow, as sk_div finds it.)
      // A candidate: made into a sink after the kick (particles/sink_finalize.wgsl), with what it takes here.
      let k = atomicAdd(&HEAD[PH_CAND], 1u);
      if (k < CAND_MAX) {
        let o = cand_base() + k * CAND_WORDS;
        let dm = excess * vol;
        let dp = (u1.yzw + 0.5 * dt * u1.x * ga) * (excess / rho) * vol;
        atomicStore(&SB[o], sk_key(slot, l));
        atomicStore(&SB[o + 1u], bitcast<u32>(x.x));
        atomicStore(&SB[o + 2u], bitcast<u32>(x.y));
        atomicStore(&SB[o + 3u], bitcast<u32>(x.z));
        atomicStore(&SB[o + 4u], bitcast<u32>(dm));
        atomicStore(&SB[o + 5u], bitcast<u32>(dp.x));
        atomicStore(&SB[o + 6u], bitcast<u32>(dp.y));
        atomicStore(&SB[o + 7u], bitcast<u32>(dp.z));
        for (var a = 0u; a < 3u; a++) { atomicStore(&SB[o + 8u + a], bitcast<u32>(ga[a])); }
        let f = thr / rho;
        out.u1 = vec4<f32>(u1.x * f, u1.yzw * f);
        out.u2 = vec4<f32>(u2.x * f, u2.y * f, u2.z * f, u2.w);
      }
      return out;
    }
  }
  if (claim == SINK_NONE) { return sk_star(u1, u2, c, slot, l, x, h, dt, ga); }
  if (take > 0.0 && s != SINK_NONE) {
    let f = (rho - take) / rho;
    sink_give(s, take * vol, (u1.yzw + 0.5 * dt * u1.x * ga) * (take / rho) * vol, ga);
    out.u1 = vec4<f32>(u1.x * f, u1.yzw * f);
    // The accretion energy per unit volume, G M (take) f_acc / R_*, as heat.
    let heat = SP.a.z * max(info_pm(s).w, 0.0) * take * bitcast<f32>(SP.c.z);
    out.u2 = vec4<f32>(u2.x * f + heat, u2.y * f + heat, u2.z * f, u2.w);
  }
  return out;
}
