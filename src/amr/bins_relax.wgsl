// One relaxation sweep of the bins toward the rules the stepping relies on:
//   - face neighbors are at most one bin apart, so a slower block's faster neighbor starts
//     steps only at its start and at its midpoint;
//   - a block is never slower than a coarser neighbor, so the finer side is the one whose
//     fluxes are used at a refinement boundary, as with a single timestep;
//   - a parent's bin is the fastest of its children's, which stands for them toward a
//     coarser neighbor.
// The first sweep (DILATE) instead brings every block down to its fastest neighbor's bin: a
// block next to fast gas may be reached by it before the cycle ends, and steps as if it had.
#include "hydro/common.wgsl"
#include "amr/grid.wgsl"
#include "amr/list.wgsl"

@group(0) @binding(1) var<storage, read> KIN: array<u32>;
@group(0) @binding(2) var<storage, read_write> KOUT: array<u32>;
@group(0) @binding(28) var IDX: texture_3d<u32>;

#include "amr/bins_edges.wgsl"

override KMAX: u32 = 3u;
override DILATE: bool = false;

@compute @workgroup_size(64)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
  let i = gid.x;
  if (i >= LIST[0]) { return; }
  let slot = i32(LIST[1u + i]);
  var k = KIN[1u + u32(slot)];
  if (!blk_leaf(slot)) {
    k = KMAX;
    for (var ch = 0u; ch < 8u; ch++) {
      let c = bt(slot, 12u + ch);
      // (The first sweep reads leaves alone. With a field the first guess is written for the
      // leaves only (amr/bins_init.wgsl over the leaf list), so a parent's bin is still the last
      // cycle's there: read, the fastest block anywhere under a parent brought the coarse leaves
      // beside that parent down to its bin, and they every finer leaf beside them, level by
      // level, until a torus on three levels of refinement whose leaves asked for bins 1 to 3 stepped all at 0.)
      if (c >= 0 && (!DILATE || blk_leaf(c))) { k = min(k, KIN[1u + u32(c)]); }
    }
  } else {
    let nf = select(6u, 4u, is2d());
    for (var f = 0u; f < nf; f++) {
      let nb = bt(slot, 6u + f);
      if (nb >= 0 && nb != slot) {
        if (!DILATE || blk_leaf(nb)) { k = min(k, KIN[1u + u32(nb)] + select(1u, 0u, DILATE)); }
      } else if (nb == -1) {
        k = min(k, KIN[1u + u32(bt(slot, 20u + f))]);
      }
    }
    if (EDGES) {
      // The same rules for blocks that share only an edge or vertex.
      var diag: array<i32, 24>;
      let nd = diag_leaves(slot, &diag);
      let level = bt(slot, 0u);
      for (var i = 0; i < nd; i++) {
        let q = diag[i];
        if (bt(q, 0u) < level) {
          k = min(k, KIN[1u + u32(q)]);
        } else {
          k = min(k, KIN[1u + u32(q)] + select(1u, 0u, DILATE));
        }
      }
    }
  }
  KOUT[1u + u32(slot)] = k;
}
