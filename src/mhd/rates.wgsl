// First stage of the timestep reduction for MHD on a uniform grid: hydro/rates.wgsl with the
// fastest magnetosonic speed, sqrt(c_s^2 + B^2 / rho), in place of the sound speed, and the
// acceleration as there. With radiation, its push in gas it is trapped in adds to c_s^2 as in
// hydro/rates.wgsl (radiation/rate_on.wgsl).
#include "hydro/common.wgsl"
#include "gravity/ext_bind.wgsl"
#include <eos>
#include "hydro/pfloor.wgsl"
#include "hydro/prim.wgsl"
#include "hydro/diff_rate.wgsl"
#include <rad_rate>

@group(0) @binding(1) var U1: texture_3d<f32>;
@group(0) @binding(2) var U2: texture_3d<f32>;
@group(0) @binding(4) var BF: texture_3d<f32>;
@group(0) @binding(5) var G: texture_3d<f32>;
@group(0) @binding(6) var<storage, read_write> RATES: array<f32>;   // (max rate, max |g|) per block

#include "mhd/common.wgsl"
#include "gravity/gfield.wgsl"

var<workgroup> wg_max: array<atomic<u32>, 8>;

@compute @workgroup_size(8, 8, 4)
fn main(@builtin(global_invocation_id) gid: vec3<u32>, @builtin(local_invocation_id) lid: vec3<u32>) {
  let blk = 2u * ((lid.x >> 2u) + 2u * (lid.y >> 2u));
  if (all(gid < P.dims.xyz)) {
    set_proper_dx(P.dx, P.cosmo.w);
    let c = vec3<i32>(gid);
    comp_use(comp_tex(c));
    let u2 = textureLoad(U2, c, 0);
    let w = mhd_prim(textureLoad(U1, c, 0), u2, mhd_prim_field(c, bcell(c)));
    var cs = w.w2.y;
    if (RAD_RATE) { cs = sqrt(cs * cs + rad_cs2(c, w.w1.x, u2.y)); }
    let cf = fast_max(w.w1.x, cs, bcell(c));
    var rate = abs(w.w1.y) + abs(w.w1.z) + abs(w.w1.w) + P.geom.y * cf + diff_speed(w.w1.x, w.w2.w);
    // Diffusion near the axis of an axisymmetric run (hydro/rates.wgsl).
    if (cylindrical()) { rate += diff_speed(w.w1.x, w.w2.w) * 0.5 / (f32(c.x) + 0.5); }
    // Relativity (mhd/rel.wgsl): each axis's fastest wave, summed.
    if (SR) { rate = rel_rate(w.w1.x, w.w1.yzw, w.w2.x, bcell(c)); }
    // (A held cell of a run on a metric sets no step: gr/metric.wgsl.)
    if (GR) { if (gr_held(gr_cell_x(c))) { rate = 0.0; } }
    atomicMax(&wg_max[blk], bitcast<u32>(rate));
    atomicMax(&wg_max[blk + 1u], bitcast<u32>(length(g_load(c))));
  }
  workgroupBarrier();
  let nout = (P.dims.xyz + 3u) / 4u;
  let o = gid / 4u;
  if (all((lid & vec3<u32>(3u)) == vec3<u32>(0u)) && all(o < nout)) {
    let base = ((o.z * nout.y + o.y) * nout.x + o.x) * 2u;
    RATES[base] = bitcast<f32>(atomicLoad(&wg_max[blk]));
    RATES[base + 1u] = bitcast<f32>(atomicLoad(&wg_max[blk + 1u]));
  }
}
