// The point masses' pull from the light particles (plans/hybrid-particles.md 3.4): a direct sum,
// one workgroup per point mass, its threads striding over the particles with mass. Each pair is
// softened by the larger of the point mass's softening and two of the finest cells (the size of
// a particle's cloud), and particles/kick.wgsl gives the particle the same pull back, so the pair's
// forces are equal and opposite. Runs where the point masses and the particles both are at the
// step's end, before the masses' closing kick reads the result (gravity/bh_kick.wgsl light_pull).
#include "hydro/common.wgsl"
#include "particles/common.wgsl"
#include "gravity/bh.wgsl"

@group(0) @binding(20) var<storage, read> BH: Masses;
@group(0) @binding(81) var<storage, read_write> LP: array<vec4<f32>, 32>;

var<workgroup> acc: array<vec3<f32>, 256>;

// The softening of the pull between point mass m and a particle.
fn pair_soft(m: Mass) -> f32 {
  return max(m.vel.w, 2.0 * PU.dxf.x);
}

@compute @workgroup_size(256)
fn main(@builtin(local_invocation_index) l: u32, @builtin(workgroup_id) wg: vec3<u32>) {
  let i = wg.x;
  if (i >= mass_count()) { return; }
  let b = BH.list[i];
  let eps = pair_soft(b);
  var a = vec3<f32>(0.0);
  let n = part_count();
  for (var j = l; j < n; j += 256u) {
    let p = POS[j];
    if (p.w <= 0.0 || (part_flags(j) & PF_DEAD) != 0u) { continue; }
    let d = p.xyz - b.pos.xyz;
    let r2 = dot(d, d) + eps * eps;
    a += p.w * d / (r2 * sqrt(r2));
  }
  acc[l] = a;
  workgroupBarrier();
  for (var s = 128u; s > 0u; s >>= 1u) {
    if (l < s) { acc[l] += acc[l + s]; }
    workgroupBarrier();
  }
  if (l == 0u) { LP[i] = vec4<f32>(P.G * acc[0], 0.0); }
}
