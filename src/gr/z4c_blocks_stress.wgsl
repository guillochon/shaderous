// An evolving metric on refined blocks, with gas on the gas's own blocks (plans/evolving-metric.md
// stage 5; gr/coupled.ts): what the gas weighs in the metric's equations at every cell of every
// leaf of the metric's tree, as gr/z4c_stress.wgsl forms it on the uniform grid.
//
// The two trees share the box and their root blocks, not their leaves. The gas's conserved
// state at a metric cell's center is read from the gas's leaf over it (the gas's leaf index and
// block table, amr/grid.wgsl): that cell itself where the two are of one level; where the gas's
// leaf is coarser, its cell and its slopes along each axis (differences within the leaf, so no
// ghost cell is read); where it is finer, the mean of the cells that make up the metric's.
// The textures bound as IN are the state's own (16^3 texels a leaf).
#include "gr/z4c_blocks_cells.wgsl"

override GAMMA: f32 = 2.0;
override CHI_MIN: f32 = 1.0e-5;

// The gas's blocks (amr/tree.ts): 16 cells a side, 20 texels with their ghost layers.
const GBS = 16;
const GPAD = 20;
const GNG = 2;
struct GasMesh {
  atlas: i32,   // slots along a side of the gas's atlas
  roots: i32,   // root blocks along a side
  levels: i32,  // its finest level
  deep: i32,    // (the metric's finest level: gr/z4c_blocks_export.wgsl)
}
@group(0) @binding(9) var<uniform> GM: GasMesh;
@group(0) @binding(10) var U1: texture_3d<f32>;
@group(0) @binding(11) var U2: texture_3d<f32>;
@group(0) @binding(12) var<storage, read> GBT: array<i32>;
@group(0) @binding(19) var GIDX: texture_3d<u32>;
@group(0) @binding(13) var OUT0: texture_storage_3d<rgba32float, write>;
@group(0) @binding(14) var OUT1: texture_storage_3d<rgba32float, write>;
@group(0) @binding(15) var OUT2: texture_storage_3d<rgba32float, write>;

struct Gas { u1: vec4f, u2: vec4f }
fn gas_origin(slot: i32) -> vec3i {
  return vec3i(slot % GM.atlas, (slot / GM.atlas) % GM.atlas, slot / (GM.atlas * GM.atlas)) * GPAD + GNG;
}
fn gas_cell(o: vec3i, l: vec3i) -> Gas {
  let c = o + clamp(l, vec3i(0), vec3i(GBS - 1));
  return Gas(textureLoad(U1, c, 0), textureLoad(U2, c, 0));
}
fn gas_add(a: Gas, b: Gas, w: f32) -> Gas { return Gas(a.u1 + w * b.u1, a.u2 + w * b.u2); }

// The gas at the center of cell g of the metric's level `level`.
fn gas_at(level: i32, g: vec3i) -> Gas {
  // The gas's finest block over the point, and through the index its leaf.
  let pf = (vec3f(g) + 0.5) * exp2(f32(GM.levels - level));
  let nb = GM.roots << u32(GM.levels);
  let fb = clamp(vec3i(floor(pf)) / GBS, vec3i(0), vec3i(nb - 1));
  let slot = i32(textureLoad(GIDX, fb, 0).x);
  let gl = GBT[slot * 32];
  let gc = vec3i(GBT[slot * 32 + 1], GBT[slot * 32 + 2], GBT[slot * 32 + 3]);
  let o = gas_origin(slot);
  // The point in the leaf's cells (a cell's center at its index + 0.5).
  let x = (vec3f(g) + 0.5) * exp2(f32(gl - level)) - vec3f(gc * GBS);
  let l = vec3i(floor(x));
  if (gl == level) { return gas_cell(o, l); }
  if (gl < level) {
    var u = gas_cell(o, l);
    let d = x - vec3f(l) - 0.5;
    for (var a = 0; a < 3; a++) {
      var e = vec3i(0);
      e[a] = 1;
      let lo = max(l[a] - 1, 0);
      let hi = min(l[a] + 1, GBS - 1);
      let up = gas_cell(o, l - e * (l[a] - hi));
      let dn = gas_cell(o, l - e * (l[a] - lo));
      u = gas_add(u, gas_add(up, dn, -1.0), d[a] / f32(hi - lo));
    }
    return u;
  }
  // Finer: the 2^3 cells over the metric's (the 4^3 two levels down; deeper, those about its center).
  let n = min(1 << u32(gl - level), 4);
  let l0 = vec3i(floor(x - 0.5 * f32(n) + 0.5));
  var sum = Gas(vec4f(0.0), vec4f(0.0));
  for (var k = 0; k < n; k++) {
    for (var j = 0; j < n; j++) {
      for (var i = 0; i < n; i++) {
        sum = gas_add(sum, gas_cell(o, l0 + vec3i(i, j, k)), 1.0);
      }
    }
  }
  let w = 1.0 / f32(n * n * n);
  return Gas(sum.u1 * w, sum.u2 * w);
}

@compute @workgroup_size(4, 4, 4)
fn main(@builtin(global_invocation_id) gid: vec3u) {
  let c = vec3i(gid);
  let m = mb_at(c);
  if (m.slot < 0) { return; }
  let gas = gas_at(m.level, m.g);
  let u1 = gas.u1;
  let u2 = gas.u2;
  let f0 = textureLoad(IN0, c, 0);
  let f1 = textureLoad(IN1, c, 0);
  let f4 = textureLoad(IN4, c, 0);
  let f5 = textureLoad(IN5, c, 0);
  let chi = max(1.0 + f0.x, CHI_MIN);
  // sqrt(gamma) = chi^(-3/2); sqrt(-g) = alpha sqrt(gamma).
  let root = 1.0 / (chi * sqrt(chi));
  let alpha = 1.0 + f4.z;
  let beta = vec3f(f4.w, f5.x, f5.y);
  let D = u1.x / root;
  let S = u1.yzw / root;
  let tau = (u2.x - f4.z * u1.x + dot(beta, u1.yzw)) / (max(alpha, 1.0e-6) * root);
  let p = (GAMMA - 1.0) * max(u2.y, 0.0);
  let rho = max(tau + D, 0.0);
  // A gas's momentum density is at most its energy density and pressure together (it moves
  // slower than light): S_i S_j / (rho + p) is then at most |S|. Thin gas does not keep to that
  // in float32, where tau + D can cancel to nothing with the momentum left over, and one such
  // cell of the air about a star then weighed as much as the star's own (momentum of 1e-12
  // squared over a pressure of 1e-20). So the divisor is no less than |S| (its length in the
  // conformally flat part of the metric, which is all that thin gas far from a star needs).
  let Q = max(max(rho + p, sqrt(chi * dot(S, S))), 1.0e-30);
  var a = vec4f(rho, S);
  var b = vec4f(S.x * S.x, S.x * S.y, S.x * S.z, S.y * S.y) / Q + (p / chi) * vec4f(1.0 + f0.y, f0.z, f0.w, 1.0 + f1.x);
  var d = vec4f(S.y * S.z / Q + (p / chi) * f1.y, S.z * S.z / Q + (p / chi) * (1.0 + f1.z), 0.0, 0.0);
  // (A state that is no gas's, which a failed cell can hold, weighs nothing.)
  if (!(u1.x > 0.0) || !(rho < 1.0e30) || !(dot(S, S) < 1.0e30)) {
    a = vec4f(0.0);
    b = vec4f(0.0);
    d = vec4f(0.0);
  }
  textureStore(OUT0, c, a);
  textureStore(OUT1, c, b);
  textureStore(OUT2, c, d);
}
