// The particles' mass on the block grid, for the Poisson source (plans/hybrid-particles.md 3.3):
// each corner of a particle's cloud (particles/blocks.wgsl) adds its share of the mass, as a
// density, to the leaf cell that holds it, whatever that cell's level (a share in a coarser cell
// is a smaller density over a larger volume: the mass is the same). The sums are 64-bit fixed
// point per leaf cell, as on the uniform grid (particles/deposit_uniform.wgsl): two words a cell,
// BS^3 cells a slot, so the same bits whatever order the particles land in. The source pass reads
// them back (particles/rho_blocks.wgsl).
#include "hydro/common.wgsl"
#include "particles/common.wgsl"
#include "particles/blocks.wgsl"

@group(0) @binding(80) var<storage, read_write> DEP: array<atomic<u32>>;

fn dep_add(i: u32, v: f32) {
  if (!(v > 0.0)) { return; }
  let hi = floor(v / 4294967296.0);
  let lo = u32(min(v - hi * 4294967296.0, 4294967295.0));
  let old = atomicAdd(&DEP[2u * i], lo);
  var carry = u32(hi);
  if (old > 0xffffffffu - lo) { carry += 1u; }
  if (carry != 0u) { atomicAdd(&DEP[2u * i + 1u], carry); }
}

// The cell of leaf `slot` that holds the point at fractions f: its index among the deposit's sums.
fn blk_dep_index(slot: i32, f: vec3<f32>) -> u32 {
  let ncell = i32(P.amr.y) * (1 << u32(bt(slot, 0u))) * BS;
  var l = clamp(vec3<i32>(f * f32(ncell)) - blk_coord(slot) * BS, vec3<i32>(0), vec3<i32>(BS - 1));
  if (is2d()) { l.z = 0; }
  return u32(slot) * u32(BS * BS * BS) + u32((l.z * BS + l.y) * BS + l.x);
}

@compute @workgroup_size(256)
fn clear(@builtin(global_invocation_id) gid: vec3<u32>) {
  let i = gid.x + gid.y * 65535u * 256u;
  if (i < arrayLength(&DEP)) { atomicStore(&DEP[i], 0u); }
}

@compute @workgroup_size(256)
fn deposit(@builtin(global_invocation_id) gid: vec3<u32>) {
  let i = gid.x;
  if (i >= part_count()) { return; }
  let f = part_flags(i);
  let p = POS[i];
  if ((f & PF_DEAD) != 0u || p.w <= 0.0) { return; }
  let c = blk_cloud(p.xyz);
  for (var k = 0u; k < c.count; k++) {
    let fr = blk_frac(blk_corner(c, k));
    let slot = blk_leaf_at(fr);
    let h = blk_dx(slot);
    let vol = h * h * select(h, 1.0, is2d());
    dep_add(blk_dep_index(slot, fr), blk_weight(c, k) * p.w / vol * PU.dep.x);
  }
}
