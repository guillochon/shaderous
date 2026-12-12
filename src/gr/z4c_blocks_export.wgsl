// An evolving metric on refined blocks, with gas on the gas's own blocks (plans/evolving-metric.md
// stage 5; gr/coupled.ts): the metric as the gas reads it (gr/stored.ts: alpha - 1 and beta^i;
// gamma_ij - delta_ij, the diagonal and the rest) and how fast each changes, as
// gr/z4c_export.wgsl writes them on the uniform grid, at every texel of the gas's atlas: the
// cells of each of its blocks and their two ghost layers (amr/grid.wgsl).
//
// A texel's place is found from the gas's block table, and the metric's fields there from the
// finest leaf of the metric's tree over it, by the cubic through the four cells nearest it
// along each axis that lie in that leaf (as gr/z4c_blocks_probe.wgsl): the cell itself where
// the two trees are of one level there, which is most places. A texel past the box's edge
// takes the nearest place inside.
// IN: the state (16^3 texels a leaf); B: its rate of change, laid out the same.
#include "gr/z4c_blocks.wgsl"

override CHI_MIN: f32 = 1.0e-5;

const GBS = 16;
const GPAD = 20;
const GNG = 2;
struct GasMesh {
  atlas: i32,   // slots along a side of the gas's atlas
  roots: i32,   // root blocks along a side
  levels: i32,  // the gas's finest level
  deep: i32,    // the metric's finest level
}
@group(0) @binding(9) var B0: texture_3d<f32>;
@group(0) @binding(10) var B1: texture_3d<f32>;
@group(0) @binding(11) var B4: texture_3d<f32>;
@group(0) @binding(12) var B5: texture_3d<f32>;
@group(0) @binding(13) var OUT0: texture_storage_3d<rgba32float, write>;
@group(0) @binding(14) var OUT1: texture_storage_3d<rgba32float, write>;
@group(0) @binding(15) var OUT2: texture_storage_3d<rgba32float, write>;
@group(0) @binding(16) var OUT3: texture_storage_3d<rgba32float, write>;
@group(0) @binding(17) var OUT4: texture_storage_3d<rgba32float, write>;
@group(0) @binding(18) var OUT5: texture_storage_3d<rgba32float, write>;
@group(0) @binding(19) var<uniform> GM: GasMesh;
@group(0) @binding(20) var<storage, read> GBT: array<i32>;

// The cubic through cells i0 .. i0 + 3 at x (in cells, a cell's center at its index + 0.5).
fn ex_weights(x: f32, i0: i32) -> vec4f {
  let s = x - 0.5 - f32(i0);
  return vec4f(
    -(s - 1.0) * (s - 2.0) * (s - 3.0) / 6.0,
    s * (s - 2.0) * (s - 3.0) / 2.0,
    -s * (s - 1.0) * (s - 3.0) / 2.0,
    s * (s - 1.0) * (s - 2.0) / 6.0,
  );
}

// (chi and gamma~ xx xy xz | gamma~ yy yz zz | alpha, beta x | beta y, beta z; then their rates.)
struct Ex { f0: vec4f, f1: vec4f, f4: vec4f, f5: vec4f, r0: vec4f, r1: vec4f, r4: vec4f, r5: vec4f }
fn ex_read(c: vec3i) -> Ex {
  return Ex(textureLoad(IN0, c, 0), textureLoad(IN1, c, 0), textureLoad(IN4, c, 0), textureLoad(IN5, c, 0), textureLoad(B0, c, 0), textureLoad(B1, c, 0), textureLoad(B4, c, 0), textureLoad(B5, c, 0));
}
fn ex_add(a: Ex, b: Ex, w: f32) -> Ex {
  return Ex(a.f0 + w * b.f0, a.f1 + w * b.f1, a.f4 + w * b.f4, a.f5 + w * b.f5, a.r0 + w * b.r0, a.r1 + w * b.r1, a.r4 + w * b.r4, a.r5 + w * b.r5);
}

@compute @workgroup_size(4, 4, 4)
fn main(@builtin(global_invocation_id) gid: vec3u) {
  let t = vec3i(gid);
  let s = t / GPAD;
  if (any(s >= vec3i(GM.atlas))) { return; }
  let slot = s.x + GM.atlas * (s.y + GM.atlas * s.z);
  if (u32(slot) * 32u + 31u >= arrayLength(&GBT)) { return; }
  // (A block in use, a leaf or not: the gas forms its coarser blocks' primitives too.)
  if ((GBT[slot * 32 + 4] & 1) == 0) { return; }
  let gl = GBT[slot * 32];
  let g = vec3i(GBT[slot * 32 + 1], GBT[slot * 32 + 2], GBT[slot * 32 + 3]) * GBS + t - s * GPAD - GNG;
  // The point in cells of the metric's finest level, held inside the box.
  let n = vec3f((ZP.root * BS) << vec3u(u32(GM.deep)));
  let pd = clamp((vec3f(g) + 0.5) * exp2(f32(GM.deep - gl)), vec3f(0.25), n - 0.25);
  let nb = ZP.root << vec3u(u32(GM.deep));
  let f = mb_find(GM.deep, clamp(vec3i(floor(pd)) / BS, vec3i(0), nb - 1));
  if (f.x >= 0) { return; }
  let ms = -1 - f.x;
  let leaf = LEAF[ms];
  let x = pd * exp2(f32(leaf.x - GM.deep)) - vec3f(leaf.yzw * BS);
  let o = mb_slot_origin(ms) * BS;
  var v: Ex;
  let h = x - 0.5;
  if (all(h == floor(h)) && all(h >= vec3f(0.0)) && all(h <= vec3f(f32(BS - 1)))) {
    v = ex_read(o + vec3i(h));
  } else {
    let i0 = clamp(vec3i(floor(h)) - 1, vec3i(0), vec3i(BS - 4));
    let wx = ex_weights(x.x, i0.x);
    let wy = ex_weights(x.y, i0.y);
    let wz = ex_weights(x.z, i0.z);
    v = Ex(vec4f(0.0), vec4f(0.0), vec4f(0.0), vec4f(0.0), vec4f(0.0), vec4f(0.0), vec4f(0.0), vec4f(0.0));
    for (var c = 0; c < 4; c++) {
      for (var b = 0; b < 4; b++) {
        for (var a = 0; a < 4; a++) {
          v = ex_add(v, ex_read(o + i0 + vec3i(a, b, c)), wx[a] * wy[b] * wz[c]);
        }
      }
    }
  }
  let chi = max(1.0 + v.f0.x, CHI_MIN);
  let i = 1.0 / chi;
  textureStore(OUT0, t, vec4f(v.f4.z, v.f4.w, v.f5.x, v.f5.y));
  textureStore(OUT1, t, vec4f((v.f0.y - v.f0.x) * i, (v.f1.x - v.f0.x) * i, (v.f1.z - v.f0.x) * i, 0.0));
  textureStore(OUT2, t, vec4f(v.f0.z * i, v.f0.w * i, v.f1.y * i, 0.0));
  let k = v.r0.x * i * i;
  textureStore(OUT3, t, vec4f(v.r4.z, v.r4.w, v.r5.x, v.r5.y));
  textureStore(OUT4, t, vec4f(v.r0.y * i - (1.0 + v.f0.y) * k, v.r1.x * i - (1.0 + v.f1.x) * k, v.r1.z * i - (1.0 + v.f1.z) * k, 0.0));
  textureStore(OUT5, t, vec4f(v.r0.z * i - v.f0.z * k, v.r0.w * i - v.f0.w * k, v.r1.y * i - v.f1.y * k, 0.0));
}
