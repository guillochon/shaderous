// Light particles (plans/hybrid-particles.md part 1): thousands to millions of points that live
// on the mesh. They feel gravity by reading the field where they are (particles/kick.wgsl) and,
// once they have mass, pull on the gas through the Poisson solve (particles/deposit_uniform.wgsl, deposit_blocks.wgsl).
// Requires P (hydro/common.wgsl). Layout matches src/particles/particles.ts.
//
// Structure of arrays, one entry per slot, `count` slots in use (dead ones among them):
//   POS: position relative to the box center (xyz), mass in w (0: a tracer, which pulls on nothing)
//   VEL: velocity (xyz), id in w (bits)
//   ACC: acceleration at the end of the last step (xyz), flags in w (bits)

const PF_DEAD = 1u;     // left the box (or removed): skipped by every pass until compacted
const PF_FIXED = 2u;    // held where it is
const PF_SINK = 4u;     // accretes gas (particles/sinks_on.wgsl)
const PF_TOOL = 8u;     // placed by a tool, drawn with a marker of its own
const PF_GONE = 16u;    // (with PF_DEAD) removed by a tool, not lost through a face
const PF_WITH_GAS = 64u; // (a tool's tracer) moves with the gas, at its velocity (particles/kick.wgsl)
const PF_STAR = 32u;    // a star made from the gas by the Schmidt law (particles/sinks_on.wgsl): it takes no gas
const PF_SN_DONE = 64u; // a star whose supernovae are all released (particles/sink_claim.wgsl sn)
// A star's flags word also holds, above its low 8 bits, the time it formed with delayed supernovae:
// in ticks of 1/2^20 of the supernova window's end (SP.e.w), modulo 2^24 (particles/sinks_common.wgsl).
const PF_TICK_SHIFT = 8u;

// HEAD words (atomics; the first three are unused: the dispatch counts are a buffer of their own).
const PH_COUNT = 3u;    // slots in use
const PH_VRATE = 4u;    // max |v| / dx over the live particles, f32 bits (for the clock)
const PH_ARATE = 5u;    // max |a| / dx, f32 bits
const PH_LOST = 6u;     // particles that have left the box
const PH_NEXT_ID = 7u;  // the id the next particle made gets
const PH_WORDS = 16u;

struct PartParams {
  lo: vec4<f32>,     // the domain's lower corner relative to the box center (xyz)
  hi: vec4<f32>,     // its upper corner
  info: vec4<u32>,   // (dimensions 2 or 3, capacity, 1 if self-gravity's field is to be read, 0)
  dxf: vec4<f32>,    // (the finest cell size, 0, 0, 0)
  dep: vec4<f32>,    // the deposit's fixed point (particles/deposit_uniform.wgsl): (units per unit density, its inverse, the reference density, 0)
}

@group(0) @binding(70) var<storage, read_write> POS: array<vec4<f32>>;
@group(0) @binding(71) var<storage, read_write> VEL: array<vec4<f32>>;
@group(0) @binding(72) var<storage, read_write> ACC: array<vec4<f32>>;
@group(0) @binding(73) var<storage, read_write> HEAD: array<atomic<u32>, 16>;
@group(0) @binding(74) var<uniform> PU: PartParams;

// (Sinks made on the GPU may take the count past the capacity, which then makes no more: never past it.)
fn part_count() -> u32 {
  return min(atomicLoad(&HEAD[PH_COUNT]), PU.info.y);
}
fn part_flags(i: u32) -> u32 {
  return bitcast<u32>(ACC[i].w);
}
fn part_dims() -> u32 {
  return PU.info.x;
}

// The largest of the rates (non-negative floats compare as their bits).
fn part_rate(word: u32, r: f32) {
  if (r > 0.0) { atomicMax(&HEAD[word], bitcast<u32>(r)); }
}
