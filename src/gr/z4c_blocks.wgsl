// An evolving metric on refined blocks (plans/evolving-metric.md stage 3; gr/z4c_blocks.ts):
// the mesh, and the value of the fields at any cell of any level.
//
// The mesh is a tree of blocks of 16^3 cells; a block of level L has cells of dx0 / 2^L.
// Leaves are numbered (their slot) and sit side by side in the atlas, ATLAS slots along x and
// y: 16^3 texels each in the state's textures, 20^3 (two ghost layers a face) in the textures
// the rates are formed from. A cell is named by its level and its global index on that level.
//
// Ghost cells are computed as they are loaded, as the gas's are: from the leaf that covers
// them if it is of the same level; the mean of the eight cells that cover them if that leaf
// is one level finer; by cubic interpolation, fourth-order accurate and without limiting, if
// it is one level coarser. The tree keeps every pair of blocks that touch, at a face, an edge
// or a corner, within one level of each other, which is what lets this be written without
// recursion. Past the box's edges a cell is folded back by the edge's rule first, as on the
// uniform grid (gr/z4c.wgsl).

const BS = 16;
const NGH = 2;
const PADW = 20;

struct Z4cSet { t0: vec4f, t1: vec4f, t2: vec4f, t3: vec4f, t4: vec4f, t5: vec4f }

struct Z4cBlocks {
  root: vec3i,     // root blocks along each axis
  count: i32,      // leaves
  lo: vec3i,       // each low face: 0 periodic, 1 a mirror, 2 outgoing waves
  atlas: i32,      // slots along x and along y of the atlas
  hi: vec3i,
  dest_count: i32, // the leaves written (a re-mesh writes the new mesh's from the old one's)
  origin: vec3f,
  dx0: f32,        // the root level's cell
  sigma: f32,
  kappa1: f32,
  kappa2: f32,
  eta: f32,
  z4: f32,
  slicing: f32,
  shift: f32,
  rmin: f32,
}
@group(0) @binding(0) var<uniform> ZP: Z4cBlocks;
// The state: 16^3 texels a leaf.
@group(0) @binding(1) var IN0: texture_3d<f32>;
@group(0) @binding(2) var IN1: texture_3d<f32>;
@group(0) @binding(3) var IN2: texture_3d<f32>;
@group(0) @binding(4) var IN3: texture_3d<f32>;
@group(0) @binding(5) var IN4: texture_3d<f32>;
@group(0) @binding(6) var IN5: texture_3d<f32>;
// Each leaf: its level and its block coordinates on that level.
@group(0) @binding(7) var<storage, read> LEAF: array<vec4i>;
// The tree: an entry for each root block, then eight for each split block. An entry below zero
// is the leaf of slot -1 - entry; one above is the split block whose children start at
// root count + 8 * entry.
@group(0) @binding(8) var<storage, read> NODES: array<i32>;

#include "gr/z4c_par.wgsl"

fn mb_slot_origin(slot: i32) -> vec3i {
  return vec3i(slot % ZP.atlas, (slot / ZP.atlas) % ZP.atlas, slot / (ZP.atlas * ZP.atlas));
}

fn mb_dx(level: i32) -> f32 {
  return ZP.dx0 / f32(1u << u32(level));
}

fn mb_pos(level: i32, g: vec3i) -> vec3f {
  return ZP.origin + (vec3f(g) + 0.5) * mb_dx(level);
}

fn mb_radius(level: i32, g: vec3i) -> f32 {
  let p = mb_pos(level, g);
  return sqrt(p.x * p.x + p.y * p.y + p.z * p.z);
}

fn mb_add(a: Z4cSet, b: Z4cSet) -> Z4cSet {
  return Z4cSet(a.t0 + b.t0, a.t1 + b.t1, a.t2 + b.t2, a.t3 + b.t3, a.t4 + b.t4, a.t5 + b.t5);
}

fn mb_scale(a: Z4cSet, s: f32) -> Z4cSet {
  return Z4cSet(a.t0 * s, a.t1 * s, a.t2 * s, a.t3 * s, a.t4 * s, a.t5 * s);
}

fn mb_zero() -> Z4cSet {
  return Z4cSet(vec4f(0.0), vec4f(0.0), vec4f(0.0), vec4f(0.0), vec4f(0.0), vec4f(0.0));
}

/** Cell l (0 to 15 along each axis) of the leaf in `slot`. */
fn mb_direct(slot: i32, l: vec3i) -> Z4cSet {
  let c = mb_slot_origin(slot) * BS + l;
  return Z4cSet(textureLoad(IN0, c, 0), textureLoad(IN1, c, 0), textureLoad(IN2, c, 0), textureLoad(IN3, c, 0), textureLoad(IN4, c, 0), textureLoad(IN5, c, 0));
}

/**
 * What covers block b of `level`: (entry, level found). A leaf (entry below zero) of that level
 * or a coarser one; or, at `level` itself, a split block (entry zero or above) whose leaves are finer.
 */
fn mb_find(level: i32, b: vec3i) -> vec2i {
  let r = b >> vec3u(u32(level));
  let roots = ZP.root.x * ZP.root.y * ZP.root.z;
  var e = NODES[(r.z * ZP.root.y + r.y) * ZP.root.x + r.x];
  var at = 0;
  loop {
    if (e < 0 || at >= level) { break; }
    at += 1;
    let bit = (b >> vec3u(u32(level - at))) & vec3i(1);
    e = NODES[roots + 8 * e + bit.x + 2 * bit.y + 4 * bit.z];
  }
  return vec2i(e, at);
}

/** Cell g of `level`, inside the box, where the leaf over it is of that level or one finer. */
fn mb_cell(level: i32, g: vec3i) -> Z4cSet {
  let f = mb_find(level, g >> vec3u(4u));
  if (f.x < 0) {
    // (A leaf coarser than asked is not met where the tree is balanced; its cell stands in.)
    let d = u32(level - f.y);
    return mb_direct(-1 - f.x, (g >> vec3u(d)) & vec3i(BS - 1));
  }
  let roots = ZP.root.x * ZP.root.y * ZP.root.z;
  var sum = mb_zero();
  for (var o = 0; o < 8; o++) {
    let h = 2 * g + vec3i(o & 1, (o >> 1) & 1, o >> 2);
    let bit = (h >> vec3u(4u)) & vec3i(1);
    let e = NODES[roots + 8 * f.x + bit.x + 2 * bit.y + 4 * bit.z];
    // (Finer still is not met either; such a cell is left out of the mean's sum.)
    if (e < 0) { sum = mb_add(sum, mb_direct(-1 - e, h & vec3i(BS - 1))); }
  }
  return mb_scale(sum, 0.125);
}

/** Where a cell is read from, and what the value read is multiplied by for each axis folded (as gr/z4c.wgsl). */
struct Z4cSrc {
  q: vec3i,
  fall: vec3f,
  mirror: vec3f,
}

fn mb_fold(i: i32, n: i32, lo: i32, hi: i32) -> vec2i {
  if (i >= 0 && i < n) { return vec2i(i, 0); }
  let kind = select(hi, lo, i < 0);
  if (kind == 0) { return vec2i(((i % n) + n) % n, 0); }
  if (kind == 1) { return vec2i(select(2 * n - 1 - i, -1 - i, i < 0), 1); }
  return vec2i(select(n - 1, 0, i < 0), 2);
}

fn mb_src(level: i32, c: vec3i) -> Z4cSrc {
  let n = (ZP.root * BS) << vec3u(u32(level));
  var q = c;
  var fall = vec3f(1.0);
  var mirror = vec3f(0.0);
  let fz = mb_fold(q.z, n.z, ZP.lo.z, ZP.hi.z);
  if (fz.y == 2) {
    let rg = mb_radius(level, q);
    q.z = fz.x;
    fall.z = mb_radius(level, q) / rg;
  }
  q.z = fz.x;
  mirror.z = f32(fz.y == 1);
  let fy = mb_fold(q.y, n.y, ZP.lo.y, ZP.hi.y);
  if (fy.y == 2) {
    let rg = mb_radius(level, q);
    q.y = fy.x;
    fall.y = mb_radius(level, q) / rg;
  }
  q.y = fy.x;
  mirror.y = f32(fy.y == 1);
  let fx = mb_fold(q.x, n.x, ZP.lo.x, ZP.hi.x);
  if (fx.y == 2) {
    let rg = mb_radius(level, q);
    q.x = fx.x;
    fall.x = mb_radius(level, q) / rg;
  }
  q.x = fx.x;
  mirror.x = f32(fx.y == 1);
  return Z4cSrc(q, fall, mirror);
}

fn mb_ghost1(v: vec4f, s: Z4cSrc, par: mat3x4f) -> vec4f {
  let a = v * select(vec4f(s.fall.x), par[0], s.mirror.x > 0.5);
  let b = a * select(vec4f(s.fall.y), par[1], s.mirror.y > 0.5);
  return b * select(vec4f(s.fall.z), par[2], s.mirror.z > 0.5);
}

fn mb_ghost(v: Z4cSet, s: Z4cSrc) -> Z4cSet {
  return Z4cSet(mb_ghost1(v.t0, s, Z4C_PAR0), mb_ghost1(v.t1, s, Z4C_PAR1), mb_ghost1(v.t2, s, Z4C_PAR2), mb_ghost1(v.t3, s, Z4C_PAR3), mb_ghost1(v.t4, s, Z4C_PAR4), mb_ghost1(v.t5, s, Z4C_PAR5));
}

/** Cell g of `level`, anywhere (the box's edges folded in), where the leaf over it is of that level or one finer. */
fn mb_read(level: i32, g: vec3i) -> Z4cSet {
  let s = mb_src(level, g);
  return mb_ghost(mb_cell(level, s.q), s);
}

// The cubic through four cell centers, at a quarter of a cell past the second: a fine cell's
// center among the coarse ones.
const MB_W = vec4f(-0.0546875, 0.8203125, 0.2734375, -0.0390625);

/** Cell g of `level`, inside the box, whatever covers it: the same level, one finer, or one coarser. */
fn mb_value(level: i32, g: vec3i) -> Z4cSet {
  let f = mb_find(level, g >> vec3u(4u));
  if (f.x >= 0 || f.y == level || level == 0) { return mb_cell(level, g); }
  // One level coarser: the coarse cell over g and three more along each axis, on the side g lies.
  let up = g & vec3i(1);
  let base = (g >> vec3u(1u)) - vec3i(2) + up;
  var sum = mb_zero();
  for (var k = 0; k < 4; k++) {
    let wz = MB_W[select(3 - k, k, up.z == 1)];
    for (var j = 0; j < 4; j++) {
      let wy = MB_W[select(3 - j, j, up.y == 1)];
      for (var i = 0; i < 4; i++) {
        let wx = MB_W[select(3 - i, i, up.x == 1)];
        sum = mb_add(sum, mb_scale(mb_read(level - 1, base + vec3i(i, j, k)), wx * wy * wz));
      }
    }
  }
  return sum;
}
