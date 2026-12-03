// After the bins of a cycle are set (amr/bins_relax.wgsl, which allows every bin up to the most
// the run was built for): the slowest bin a leaf asked for (ARGS[62], copied as the cycle ends),
// and every bin cut to the cycle's own length, 2^KCYC substeps.
//
// The clock's dt is set once a cycle and holds for all of it, so the fastest blocks take as
// many steps at it as the cycle has substeps, with no new look at their signal speed. A cycle
// as long as the slowest block's step needs and no longer keeps that to as few as it can be;
// a cycle of the most bins (2^KMAX) when the leaves took no more than bins 0 and 1 took eight
// times as many steps at one dt as it needed, and a field near vacuum blew up within a cycle.
// The host takes KCYC from what the cycle BIN_ASK_LAG before this one asked (AmrSim.takeAsk).
// Cutting every bin to the same ceiling keeps neighbors within one bin of each other.
#include "hydro/common.wgsl"
#include "amr/grid.wgsl"
#include "amr/list.wgsl"

@group(0) @binding(1) var<storage, read_write> BIN: array<u32>;
@group(0) @binding(2) var<storage, read_write> ARGS: array<atomic<u32>>;
@group(0) @binding(3) var<storage, read> clock: Clock;

override KCYC: u32 = 3u;

@compute @workgroup_size(64)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
  let i = gid.x;
  if (i >= LIST[0]) { return; }
  let slot = i32(LIST[1u + i]);
  let k = BIN[1u + u32(slot)];
  // (Not a cycle the clock holds, dt = 0: it is taken back, and asks for nothing.)
  if (blk_leaf(slot) && clock.dt > 0.0) { atomicMax(&ARGS[62], k); }
  BIN[1u + u32(slot)] = min(k, KCYC);
}
