// An evolving metric on refined blocks: what the passes that work on cells with their ghost
// layers share (the rates, the constraints). The six textures bound here are the ghosted ones
// (20^3 texels a leaf, gr/z4c_blocks_fill.wgsl), and the generated arithmetic (gr/z4c_rate.wgsl,
// gr/z4c_con.wgsl) reads its neighbours from them directly: nothing is left to fold.
// BS, the cells along a block's side, and PADW = BS + 4 (the slot <metric_block>, gr/z4c_blocks.ts).
#include <metric_block>
// mb_layer0(): the atlas layer of slots the ghosted textures start at (the slot <metric_span>, gpu/shaders.ts).
#include <metric_span>
const NGH = 2;

struct Z4cSet { t0: vec4f, t1: vec4f, t2: vec4f, t3: vec4f, t4: vec4f, t5: vec4f }

// (As gr/z4c_blocks.wgsl.)
struct Z4cBlocks {
  root: vec3i,
  count: i32,
  lo: vec3i,
  atlas: i32,
  hi: vec3i,
  dest_count: i32,
  origin: vec3f,
  dx0: f32,
  sigma: f32,
  kappa1: f32,
  kappa2: f32,
  eta: f32,
  z4: f32,
  slicing: f32,
  shift: f32,
  rmin: f32,
  win: i32,
}
@group(0) @binding(0) var<uniform> ZP: Z4cBlocks;
@group(0) @binding(1) var IN0: texture_3d<f32>;
@group(0) @binding(2) var IN1: texture_3d<f32>;
@group(0) @binding(3) var IN2: texture_3d<f32>;
@group(0) @binding(4) var IN3: texture_3d<f32>;
@group(0) @binding(5) var IN4: texture_3d<f32>;
@group(0) @binding(6) var IN5: texture_3d<f32>;
@group(0) @binding(7) var<storage, read> LEAF: array<vec4i>;

struct Z4cSrc { q: vec3i }
fn z4c_src(c: vec3i) -> Z4cSrc { return Z4cSrc(c); }
fn z4c_tex0(s: Z4cSrc) -> vec4f { return textureLoad(IN0, s.q, 0); }
fn z4c_tex1(s: Z4cSrc) -> vec4f { return textureLoad(IN1, s.q, 0); }
fn z4c_tex2(s: Z4cSrc) -> vec4f { return textureLoad(IN2, s.q, 0); }
fn z4c_tex3(s: Z4cSrc) -> vec4f { return textureLoad(IN3, s.q, 0); }
fn z4c_tex4(s: Z4cSrc) -> vec4f { return textureLoad(IN4, s.q, 0); }
fn z4c_tex5(s: Z4cSrc) -> vec4f { return textureLoad(IN5, s.q, 0); }

/** A cell of the state's atlas (16^3 texels a leaf): its leaf's slot (-1 past the last) and where it is. */
struct MbCell {
  slot: i32,
  level: i32,
  g: vec3i,      // its global index on its level
  ghosted: vec3i, // its texel in the ghosted textures (which start at the layer mb_layer0() of slots)
  dx: f32,
  pos: vec3f,
}

fn mb_at(c: vec3i) -> MbCell {
  var m: MbCell;
  let s = c / BS;
  m.slot = s.x + ZP.atlas * (s.y + ZP.atlas * s.z);
  if (s.x >= ZP.atlas || s.y >= ZP.atlas || m.slot >= ZP.count) {
    m.slot = -1;
    return m;
  }
  let leaf = LEAF[m.slot];
  let l = c - s * BS;
  m.level = leaf.x;
  m.g = leaf.yzw * BS + l;
  m.ghosted = (s - vec3i(0, 0, mb_layer0())) * PADW + l + NGH;
  m.dx = ZP.dx0 / f32(1u << u32(leaf.x));
  m.pos = ZP.origin + (vec3f(m.g) + 0.5) * m.dx;
  return m;
}
