// First stage of the timestep reduction on a uniform grid.
//
// The step size needs the largest signal rate and acceleration on the grid. This pass reads
// the conserved state once and writes nothing but one record per block of 4^3 cells: a
// workgroup spans 2 x 2 x 1 such blocks, its invocations fold their values into shared
// atomics, and one invocation per block writes the record the later stages of
// gpu/reduce.wgsl expect. Both values are non-negative, so comparing their bit patterns as
// integers orders them as floats.
#include "hydro/common.wgsl"
#include "hydro/moving_flags.wgsl"
#include "gravity/ext_bind.wgsl"
#include <eos>
#include "hydro/pfloor.wgsl"
#include "hydro/prim.wgsl"
#include "hydro/diff_rate.wgsl"
#include <rad_rate>

@group(0) @binding(1) var U1: texture_3d<f32>;
@group(0) @binding(2) var U2: texture_3d<f32>;
@group(0) @binding(5) var G: texture_3d<f32>;
@group(0) @binding(6) var<storage, read_write> RATES: array<f32>;   // (max rate, max |g|) per block

#include "gravity/gfield.wgsl"
// Implicit pressure: the last solve's pressure, whose gradient limits the step as gravity's
// acceleration does (below). Off, pp_gradient is zero.
#include <psplit_grad>
// Stored primitives (hydro/prim_store_on.wgsl): this pass converts every cell anyway, and keeps
// the result for load_q in the predictor and the update. Off, prim_store does nothing.
#include <prim_store>

var<workgroup> wg_max: array<atomic<u32>, 8>;

@compute @workgroup_size(8, 8, 4)
fn main(@builtin(global_invocation_id) gid: vec3<u32>, @builtin(local_invocation_id) lid: vec3<u32>) {
  let blk = 2u * ((lid.x >> 2u) + 2u * (lid.y >> 2u));
  if (all(gid < P.dims.xyz)) {
    set_proper_dx(P.dx, P.cosmo.w);
    let c = vec3<i32>(gid);
    let u2 = textureLoad(U2, c, 0);
    comp_use(comp_tex(c));
    var w: Prims;
    // (A gas stored as its deviation from a reference: only the velocity and sound speed are read below.)
    if (REF_DEV) {
      let r = ref_at(c);
      w = prim_dev(textureLoad(U1, c, 0), u2, r);
      w.w1.x += r.x;
    }
    else {
      if (GR) { gr_at(gr_cell_x(c)); }
      w = prim_from_cons(textureLoad(U1, c, 0), u2);
    }
    // (As load_q in hydro/recon.wgsl returns it, before the radiation's share below.)
    prim_store(c, w.w1, vec4<f32>(w.w2.x, w.w2.z, w.w2.y, u2.w));
    // Unsplit scheme: the stable step is set by the sum of the per-axis signal speeds.
    // (With implicit pressure the sound speed only sets a ceiling: P.ohm.y is one over the
    // acoustic steps a step may span, 0 for the explicit scheme. src/sim.ts packParams.)
    let snd = select(1.0, P.ohm.y, P.ohm.y > 0.0);
    // With radiation, its push in gas it is trapped in (radiation/rate_on.wgsl): it acts in the
    // sweeps, outside the implicit solve, so it limits the step whichever scheme the gas has.
    // (Scaled by the ceiling like the sound speed, trapped radiation's push ran away: rad-implicit.)
    var cr2 = 0.0;
    if (RAD_RATE) { cr2 = rad_cs2(c, w.w1.x, u2.y); }
    let signal = sqrt(w.w2.y * w.w2.y * snd * snd + cr2);
    if (RAD_RATE) { w.w2.y = sqrt(w.w2.y * w.w2.y + cr2); }
    var rate = abs(w.w1.y) + abs(w.w1.z) + abs(w.w1.w) + P.geom.y * signal + diff_speed(w.w1.x, w.w2.w);
    // Special relativity: the sum over the axes of each one's fastest wave (hydro/sr.wgsl),
    // never more than the number of dimensions.
    if (SR) { rate = sr_rate(w.w1.x, w.w1.yzw, w.w2.x); }
    // A spherical run: per axis over its own cell length (none along the azimuth).
    var acc = length(g_load(c));
    // A metric's pull, as gravity's; and the cells it holds set no step.
    var gr_skip = false;
    if (GR) {
      acc = gr_accel(gr_cell_x(c));
      gr_skip = gr_held(gr_cell_x(c));
    }
    // With implicit pressure the sound speed does not limit the step, and gas at rest with a
    // pressure jump (a shock tube's start) would have no limit at all: the pressure's own
    // acceleration, less the field's that balances it in a column at rest, is one.
    acc = max(acc, length(pp_gradient(c) / (P.dx * w.w1.x) - g_load(c) * select(0.0, 1.0, P.ohm.y > 0.0)) * select(0.0, 1.0, P.ohm.y > 0.0));
    if (cylindrical()) {
      var t = cyl_dt_terms(w.w1.yzw, w.w2.y, f32(c.x) + 0.5, g_dx);
      if (SR) { t = sr_cyl_dt_terms(w.w1.x, w.w1.yzw, w.w2.x, f32(c.x) + 0.5, g_dx); }
      rate += t.x;
      acc += t.y;
      // Diffusion near the axis: the hoop terms (v_phi / R^2 and the like) and the radial
      // faces' weights make a cell there diffuse up to twice as fast as a Cartesian one.
      rate += diff_speed(w.w1.x, w.w2.w) * 0.5 / (f32(c.x) + 0.5);
    }
    if (spherical()) {
      let sg = sph_cell(c.x, c.y);
      let h = sph_rate_h(sg);
      rate = (abs(w.w1.y) + w.w2.y) * h.x + (abs(w.w1.z) + w.w2.y) * h.y;
      // (3D: and along phi, over its own length; docs/numerics.md.)
      if (sg.wp > 0.0) { rate += (abs(w.w1.w) + w.w2.y) * sg.wp; }
      // (Special relativity: each axis's fastest wave over its own length, and the geometric
      // acceleration of v = u / W.)
      var va = w.w1.yzw;
      if (SR) {
        rate = sr_rate_sph(w.w1.x, w.w1.yzw, w.w2.x, h, sg.wp);
        va = w.w1.yzw / sqrt(1.0 + dot(w.w1.yzw, w.w1.yzw));
      }
      acc += sph_accel(sg, va, g_dx);
    }
    // Solid cells hold no gas to keep stable; a moving body's cells count, with their body's
    // velocity in their momentum, so that the body crosses at most the Courant fraction of a cell.
    if ((u2.w <= 0.5 || (MOVING && moving_mark(u2.w))) && !gr_skip) {
      atomicMax(&wg_max[blk], bitcast<u32>(rate));
      atomicMax(&wg_max[blk + 1u], bitcast<u32>(acc));
    }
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
