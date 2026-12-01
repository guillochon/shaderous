// Nuclear burning by the trained network, batched: hydro/burn_net.wgsl's pass with the network
// evaluated a workgroup of cells at a time (burn/network.ts netBatchSlot: the cells' activations
// in workgroup memory, one thread per neuron), not one thread per cell. Everything else is that
// pass's: read on the same grid, the same conditions to burn, the same split into network steps,
// the temperature from the equation of state before each, the burning limiter, the heating rate
// and the copy of cells that do not burn. Read burn_net.wgsl for those.
//
// A workgroup covers a tile of 8 x NB_TILE_Y x 1 texels in the layout the one-thread-per-cell
// pass covers with tiles of 8 x 4 x 2 (dispatched with NB_TILE_Y and z scaled to match:
// NetBurnPass.encode), so on the block atlas <burn_grid> maps it to cells unchanged. Its first
// NB_CELLS threads are its cells; all NB_THREADS of them evaluate the network. Every thread
// reaches every barrier: network step k runs for the workgroup while any of its cells still
// burns, and a workgroup none of whose cells burns skips the network altogether.
//
// Each network step is the hybrid's (<burn_hybrid>, as in burn_net.wgsl): the tables first, cell
// by cell; then the network for the cells whose step it has a share of (none needing it: no
// evaluation); then, where the oxygen stage ended within the step with time left, a second
// evaluation from the stage's end, for the workgroup only if one of its cells needs it.
#include <net_enable>
#include "hydro/common.wgsl"
#include <eos>
#include <species_n>
#include "hydro/burn_net_core.wgsl"
#include <burn_net_batch>
#include <burn_grid>
#include <burn_hybrid>

struct NetBurn {
  a: vec4<f32>,   // g/cm^3, kelvin, seconds per code unit; code specific energy per erg/g
  b: vec4<f32>,   // coolest T (K), least density (g/cm^3) that burn; longest network step (s); hottest T given (K)
  c: vec4<u32>,   // texels along z from one group of four species to the next, burn in shocks (1), most network steps per hydro step
  d: vec4<f32>,   // burning limiter f (0: none)
}

@group(0) @binding(1) var<storage, read> clock: Clock;
@group(0) @binding(2) var U1: texture_3d<f32>;
@group(0) @binding(3) var U2: texture_3d<f32>;
@group(0) @binding(4) var PB: texture_3d<f32>;
@group(0) @binding(5) var S: texture_3d<f32>;
@group(0) @binding(6) var O1: texture_storage_3d<rgba32float, write>;
@group(0) @binding(7) var O2: texture_storage_3d<rgba32float, write>;
@group(0) @binding(8) var SO: texture_storage_3d<rgba32float, write>;
@group(0) @binding(9) var<uniform> NB: NetBurn;
#include <burn_heat>

const NB_TILE_Y: u32 = NB_CELLS / 8u;

// Whether any of the workgroup's cells takes the current network step; whether any needs the
// network from its state; and from the oxygen stage's end (the hybrid's hand-off).
var<workgroup> nb_alive: u32;
var<workgroup> nb_any: u32;
var<workgroup> nb_anyb: u32;

fn grouped(rho: f32, X: array<f32, 13>) -> array<vec4<f32>, NG> {
  var u: array<vec4<f32>, NG>;
  for (var i = 0u; i < 13u; i++) { u[i / 4u][i % 4u] = rho * X[i]; }
  return u;
}

// The hybrid's temperature after a change of composition (burn_net.wgsl's hyb_temp).
var<private> hb_rho: f32;
var<private> hb_e: f32;
fn hyb_temp(dq: f32, X1: array<f32, 13>) -> f32 {
  if (COMP) { comp_use(comp_moments(grouped(1.0, X1))); }
  let T = eos_temperature(hb_rho, hb_e + hb_rho * dq * NB.a.w) * NB.a.y;
  return select(1e7, clamp(T, 1e7, 3e10), T > 0.0);
}

@compute @workgroup_size(NB_THREADS)
fn main(@builtin(local_invocation_index) t: u32, @builtin(workgroup_id) wg: vec3<u32>) {
  let mine = t < NB_CELLS;
  let gid = vec3<u32>(wg.x * 8u + t % 8u, wg.y * NB_TILE_Y + (t / 8u) % NB_TILE_Y, wg.z);
  let at = burn_texel(gid);
  let ok = mine && at.ok;
  let c = at.c;
  let stride = i32(NB.c.x);
  var u1 = vec4<f32>(0.0);
  var u2 = vec4<f32>(0.0);
  var x: array<vec4<f32>, NG>;
  var sum = 0.0;
  if (ok) {
    u1 = textureLoad(U1, c, 0);
    u2 = textureLoad(U2, c, 0);
    for (var g = 0u; g < NG; g++) {
      x[g] = textureLoad(S, c + species_group(i32(g), stride), 0);
      sum += dot(max(x[g], vec4<f32>(0.0)), vec4<f32>(1.0));
    }
  }
  let rho = u1.x;
  let shocked = ok && NB.c.y == 0u && textureLoad(PB, c, 0).z > 0.5;
  let held = abs(u2.w) > 0.5;
  let rho_cgs = rho * NB.a.x;
  var alive = ok && rho > 0.0 && sum > 0.0 && rho_cgs >= NB.b.y && !shocked && !held && EOS_HAS_ENERGY;
  var X: array<f32, 13>;
  if (alive) {
    for (var i = 0u; i < 13u; i++) { X[i] = max(x[i / 4u][i % 4u], 0.0) / sum; }
  }
  let e0 = u2.y;
  var e = e0;
  var dX: array<f32, 13>;
  let dt_s = clock.dt * NB.a.z;
  let steps = clamp(u32(ceil(dt_s / NB.b.z)), 1u, NB.c.z);
  let h = dt_s / f32(steps);
  let log_rho = log(max(rho_cgs, 1e-30)) / LN10;
  let log_h = log(h) / LN10;
  var burned = false;
  // NB.c.z, the most steps, is uniform; each cell takes its own `steps` of them.
  for (var k = 0u; k < NB.c.z; k++) {
    if (k == 0u && t == 0u) {
      nb_alive = 0u;
      nb_any = 0u;
      nb_anyb = 0u;
    }
    workgroupBarrier();
    var Xc: array<f32, 13>;
    var f: array<f32, NET_IN>;
    var a: HybPart;
    var b: HybPart;
    alive = alive && k < steps;
    if (alive) {
      for (var i = 0u; i < 13u; i++) { Xc[i] = max(X[i] + dX[i], 0.0); }
      if (COMP) { comp_use(comp_moments(grouped(1.0, Xc))); }
      let T = eos_temperature(rho, e) * NB.a.y;
      alive = T >= NB.b.x;
      if (alive) {
        nb_alive = 1u;
        hb_rho = rho;
        hb_e = e;
        a = hyb_tables(log_rho, T, Xc, h);
        if (a.wb > 0.0) {
          b = hyb_handoff(log_rho, a, Xc);
          if (b.wnet > 0.0) { nb_anyb = 1u; }
        }
        if (COMP && HYB_ON) { comp_use(comp_moments(grouped(1.0, Xc))); }
        if (a.wnet > 0.0) {
          f = net_features(log_rho, log(min(T, NB.b.w)) / LN10, log_h, Xc);
          nb_any = 1u;
        }
      }
    }
    if (mine) { for (var i = 0u; i < NET_IN; i++) { nb_put(t, i, f[i]); } }
    // (also the barrier before the layers read the inputs)
    if (workgroupUniformLoad(&nb_alive) == 0u) { break; }
    var nA: array<f32, 13>;
    if (workgroupUniformLoad(&nb_any) != 0u) {
      nb_layers(t);
      if (alive && a.wnet > 0.0) {
        var z: array<f32, NET_OUT>;
        for (var j = 0u; j < NET_OUT; j++) { z[j] = nb_get(t, j); }
        nA = net_flow(z, Xc, log_h);
      }
    }
    // The network again from the oxygen stage's end, for the cells that need it.
    var nB: array<f32, 13>;
    if (workgroupUniformLoad(&nb_anyb) != 0u) {
      var fb: array<f32, NET_IN>;
      let use_b = alive && a.wb > 0.0 && b.wnet > 0.0;
      if (use_b) { fb = net_features(log_rho, log(min(b.TB, NB.b.w)) / LN10, log(b.hB) / LN10, b.XB); }
      if (mine) { for (var i = 0u; i < NET_IN; i++) { nb_put(t, i, fb[i]); } }
      workgroupBarrier();
      nb_layers(t);
      if (use_b) {
        var z: array<f32, NET_OUT>;
        for (var j = 0u; j < NET_OUT; j++) { z[j] = nb_get(t, j); }
        nB = net_flow(z, b.XB, log(b.hB) / LN10);
      }
    }
    if (alive) {
      var D = hyb_combine(Xc, a, nA, b, nB);
      var de = 0.0;
      for (var i = 0u; i < 13u; i++) { de += NET_Q[i] * D[i]; }
      var dei = rho * de * 1e18 * NB.a.w;
      if (!(abs(dei) < 3e38)) {
        alive = false;
      } else {
        if (NB.d.x > 0.0) {
          let cs = eos_sound_speed(rho, eos_pressure(rho, e));
          let cap = NB.d.x * e * (clock.dt / f32(steps)) * cs / burn_cell_dx(c);
          if (abs(dei) > cap && cap >= 0.0) {
            let s = cap / abs(dei);
            for (var i = 0u; i < 13u; i++) { D[i] *= s; }
            dei *= s;
          }
        }
        for (var i = 0u; i < 13u; i++) { dX[i] += D[i]; }
        e += dei;
        burned = true;
      }
    }
    // The next step's inputs overwrite what the outputs were read from; and the flags are reset.
    workgroupBarrier();
    if (t == 0u) {
      nb_alive = 0u;
      nb_any = 0u;
      nb_anyb = 0u;
    }
  }
  if (!ok) { return; }
  var heat = 0.0;
  if (burned) {
    for (var i = 0u; i < 13u; i++) {
      let g = i / 4u;
      let j = i % 4u;
      x[g][j] = max(x[g][j] + rho * dX[i], 0.0);
    }
    if (clock.dt > 0.0) { heat = (e - e0) / clock.dt; }
    u2 = vec4<f32>(u2.x + (e - e0), e, u2.zw);
  }
  store_heat(c, heat);
  textureStore(O1, c, u1);
  textureStore(O2, c, u2);
  for (var g = 0u; g < NG; g++) { textureStore(SO, c + species_group(i32(g), stride), x[g]); }
  if (COMP) { comp_store(c, comp_moments(x)); }
}
