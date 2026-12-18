// Sink particles (plans/hybrid-particles.md 3.7 and 3.8): light particles flagged PF_SINK that are
// made where gas collapses past what the finest level resolves, and keep taking the gas around
// them. What the sink passes share is one buffer of words, SB, so that the second kick, which takes
// the gas, binds no more than it (the head and SB) of the eight storage buffers WebGPU allows a
// pass by default (the block grid's kick binds four of its own). In order:
//   the sink list, SP.c.x words: the particle index of each sink, in the order they were made
//          (HEAD[PH_SINKS] of them)
//   the sums, SACC_WORDS words a sink: what each sink takes in a step, before its particle is given
//          it: 64-bit fixed-point sums (low, high) of the mass, of each momentum component's
//          positive and negative parts, and likewise of the mass times the acceleration the gas
//          had where it was taken (particles/sink_finalize.wgsl)
//   the sinks as the kick sees them, INFO_WORDS words a sink (f32 bits): position, mass, velocity,
//          and 1 for a sink made this step whose particle is still to be made, else 0. Written by
//          the claim pass for every sink, and by the kick for a sink it makes.
//   the candidates, CAND_MAX of CAND_WORDS words: the sinks the kick would make this step, each a
//          cell's key, its position, the mass and momentum it takes and the gas's acceleration
//          there (f32 bits), HEAD[PH_CAND]
//          of them. They are made into sinks after the kick, in the order of their keys, by one
//          thread (particles/sink_finalize.wgsl args), so a sink's slot and its particle's place do
//          not depend on the order the cells ran in, and a run is the same every time.
//   the stars, STAR_MAX of STAR_WORDS words: the star particles the kick makes this step by the
//          Schmidt law (particles/sinks_on.wgsl), each its position, mass, momentum, the time it
//          formed and the gas's acceleration there (f32 bits),
//          HEAD[PH_STARS] of them, made into particles after it (particles/sink_finalize.wgsl stars)
//   the claims, one word a cell: the nearest sink within its accretion radius (particles/sink_claim.wgsl),
//          as (distance in 2^-20 of the accretion radius << 12) | sink; SINK_NONE for none. The kick
//          resets each cell's word as it reads it.
//   with delayed supernovae (SP.e.w > 0), the supernova energy, one word a cell (SP.c.w cells): the
//          energy the stars in the cell release this step (particles/sink_claim.wgsl sn), in fixed
//          point, 2^-20 of the supernovae of a star of mass SP.d.w a unit (sn_unit), so the sum does
//          not depend on the order the stars run in. The kick heats the cell by it and resets it.
//   then the mass they return with it (SP.f.x of a star's mass over the window), one word a cell,
//          2^-20 of a star of mass SP.d.w a unit (sn_munit); the kick adds it to the cell's gas.
// Requires P and HEAD (particles/common.wgsl).

const PH_COUNT_S = 3u;
const PH_NEXT_ID_S = 7u;
const PH_SINKS = 8u;
const SINK_NONE = 0xffffffffu;
const SINK_MAX = 4096u;        // 12 bits of the claim word
const SACC_WORDS = 28u;
const INFO_WORDS = 8u;
const PH_CAND = 9u;
const CAND_MAX = 64u;
const CAND_WORDS = 12u;
const PH_STARS = 10u;       // stars recorded this step
const PH_STARS_MADE = 11u;  // stars made since the run started
const STAR_MAX = 8192u;
const STAR_WORDS = 12u;

struct SinkParams {
  a: vec4<f32>,   // (threshold density, accretion radius, G, finest cell size)
  b: vec4<f32>,   // (fixed-point units per unit mass, per unit momentum, 1 to make sinks, dimensions)
  c: vec4<u32>,   // (most sinks, particle capacity, f_acc / R_* as f32 bits (0: no accretion luminosity), cells with delayed supernovae (else 0))
  d: vec4<f32>,   // stars by the Schmidt law: (least density, most temperature, efficiency per free-fall time, a star's mass); zeros without
  e: vec4<f32>,   // their supernovae: (energy per unit mass formed, the temperature a heated cell is raised by, the delay after which they begin and at which they end (0: all at once, at the star's birth))
  f: vec4<f32>,   // (the share of a star's mass its delayed supernovae and winds return to the gas over the window, 0, 0, 0)
}

@group(0) @binding(82) var<storage, read_write> SB: array<atomic<u32>>;
@group(0) @binding(85) var<uniform> SP: SinkParams;

// Where the sums, the sinks' copies and the claims start among SB's words.
fn sacc_base() -> u32 {
  return SP.c.x;
}
fn info_base() -> u32 {
  return SP.c.x * (1u + SACC_WORDS);
}
fn cand_base() -> u32 {
  return SP.c.x * (1u + SACC_WORDS + INFO_WORDS);
}
fn star_base() -> u32 {
  return cand_base() + CAND_MAX * CAND_WORDS;
}
fn claim_base() -> u32 {
  return star_base() + STAR_MAX * STAR_WORDS;
}
fn sink_index(s: u32) -> u32 {
  return atomicLoad(&SB[s]);
}
fn claim_word(key: u32) -> u32 {
  return claim_base() + key;
}
// The supernova energy's word for a cell (with delayed supernovae).
fn sn_word(key: u32) -> u32 {
  return claim_base() + SP.c.w + key;
}
// The mass returned with them, in a cell's word after the energy's.
fn sn_mass_word(key: u32) -> u32 {
  return claim_base() + 2u * SP.c.w + key;
}
fn sn_munit() -> f32 {
  return SP.d.w / 1048576.0;
}
// The energy one unit of it stands for: 2^-20 of the supernovae of a star of the stars' mass.
fn sn_unit() -> f32 {
  return SP.d.w * SP.e.x / 1048576.0;
}
// A time in ticks of the supernova window (1/2^20 of its end), modulo 2^24.
fn sn_tick(t: f32) -> u32 {
  return u32(floor(t / (SP.e.w / 1048576.0))) & 0xffffffu;
}

fn sink_count() -> u32 {
  return min(atomicLoad(&HEAD[PH_SINKS]), SP.c.x);
}

// A sink's copy: position and mass, velocity and state.
fn info_set(s: u32, pm: vec4<f32>, vs: vec4<f32>) {
  let o = info_base() + s * INFO_WORDS;
  for (var k = 0u; k < 4u; k++) {
    atomicStore(&SB[o + k], bitcast<u32>(pm[k]));
    atomicStore(&SB[o + 4u + k], bitcast<u32>(vs[k]));
  }
}
fn info_pm(s: u32) -> vec4<f32> {
  let o = info_base() + s * INFO_WORDS;
  return vec4<f32>(bitcast<f32>(atomicLoad(&SB[o])), bitcast<f32>(atomicLoad(&SB[o + 1u])), bitcast<f32>(atomicLoad(&SB[o + 2u])), bitcast<f32>(atomicLoad(&SB[o + 3u])));
}
fn info_vs(s: u32) -> vec4<f32> {
  let o = info_base() + s * INFO_WORDS + 4u;
  return vec4<f32>(bitcast<f32>(atomicLoad(&SB[o])), bitcast<f32>(atomicLoad(&SB[o + 1u])), bitcast<f32>(atomicLoad(&SB[o + 2u])), bitcast<f32>(atomicLoad(&SB[o + 3u])));
}

// Add v (fixed-point units, at least 0) to the pair of words at w, carrying from the low into the high.
fn sacc_add(w: u32, v: f32) {
  if (!(v > 0.0)) { return; }
  let hi = floor(v / 4294967296.0);
  let lo = u32(min(v - hi * 4294967296.0, 4294967295.0));
  let old = atomicAdd(&SB[sacc_base() + w], lo);
  var carry = u32(hi);
  if (old > 0xffffffffu - lo) { carry += 1u; }
  if (carry != 0u) { atomicAdd(&SB[sacc_base() + w + 1u], carry); }
}

// What a sink takes from a cell: mass dm with momentum dp, where the gas's acceleration was ga
// (summed as dm ga, in the momentum's units).
fn sink_give(s: u32, dm: f32, dp: vec3<f32>, ga: vec3<f32>) {
  let o = s * SACC_WORDS;
  sacc_add(o, dm * SP.b.x);
  for (var a = 0u; a < 3u; a++) {
    let q = dp[a] * SP.b.y;
    if (q > 0.0) { sacc_add(o + 2u + 4u * a, q); } else { sacc_add(o + 4u + 4u * a, -q); }
    let r = dm * ga[a] * SP.b.y;
    if (r > 0.0) { sacc_add(o + 14u + 4u * a, r); } else { sacc_add(o + 16u + 4u * a, -r); }
  }
}

// A pair of words read back as a float.
fn sacc_read(w: u32) -> f32 {
  return f32(atomicLoad(&SB[sacc_base() + w + 1u])) * 4294967296.0 + f32(atomicLoad(&SB[sacc_base() + w]));
}
