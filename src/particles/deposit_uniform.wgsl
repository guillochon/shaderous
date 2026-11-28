// The particles' mass on the uniform grid, for the Poisson source (plans/hybrid-particles.md 3.3):
// each particle's mass spread over the cells of its cloud with the gather's weights
// (particles/cic.wgsl), as a density, into a 64-bit fixed-point sum per cell. Integer addition is
// exact and does not depend on order, so the deposit is the same bits whatever order the
// particles land in (debris/debris.wgsl keeps its totals the same way). The source pass reads it
// back as a density (particles/rho_uniform.wgsl).
//
// Fixed point: PU.dep.x units per unit density, so that a density of PU.dep.z (the run's
// reference, the heaviest particle's whole mass in one finest cell) is 2^31 units. One cell then
// holds 2^32 times that before its sum overflows, and resolves 2^-31 of it.
#include "hydro/common.wgsl"
#include "particles/common.wgsl"
#include "particles/cic.wgsl"
#include "particles/dep_common.wgsl"

@group(0) @binding(80) var<storage, read_write> DEP: array<atomic<u32>>;

// Add v (fixed-point units, at least 0) to cell i's two words, carrying from the low into the high.
fn dep_add(i: u32, v: f32) {
  if (!(v > 0.0)) { return; }
  let hi = floor(v / 4294967296.0);
  let lo = u32(min(v - hi * 4294967296.0, 4294967295.0));
  let old = atomicAdd(&DEP[2u * i], lo);
  var carry = u32(hi);
  if (old > 0xffffffffu - lo) { carry += 1u; }
  if (carry != 0u) { atomicAdd(&DEP[2u * i + 1u], carry); }
}

@compute @workgroup_size(256)
fn clear(@builtin(global_invocation_id) gid: vec3<u32>) {
  let n = 2u * P.dims.x * P.dims.y * P.dims.z;
  let i = gid.x + gid.y * 65535u * 256u;
  if (i < n) { atomicStore(&DEP[i], 0u); }
}

@compute @workgroup_size(256)
fn deposit(@builtin(global_invocation_id) gid: vec3<u32>) {
  let i = gid.x;
  if (i >= part_count()) { return; }
  let f = part_flags(i);
  let p = POS[i];
  if ((f & PF_DEAD) != 0u || p.w <= 0.0) { return; }
  let cl = cic_cloud(p.xyz);
  // The particle's whole mass as a density in one cell, in fixed-point units.
  let q = p.w / (P.dx * P.dx * select(P.dx, 1.0, P.dims.z == 1u)) * PU.dep.x;
  for (var k = 0u; k < cl.count; k++) {
    dep_add(dep_index(cic_cell(cl, k)), cic_weight(cl, k) * q);
  }
}
