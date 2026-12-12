// An evolving metric on refined blocks (plans/evolving-metric.md stage 3; gr/z4c_blocks.ts):
// the mesh, and the value of the fields at any cell of any level.
//
// The mesh is a tree of blocks of 16^3 cells; a block of level L has cells of dx0 / 2^L.
// Leaves are numbered (their slot) and sit side by side in the atlas, ATLAS slots along x and
// y: 16^3 texels each in the state's textures, 20^3 (two ghost layers a face) in the textures
// the rates are formed from. A cell is named by its level and its global index on that level.
//
// Ghost cells are computed as they are loaded, as the gas's are: from the leaf that covers
// them if it is of the same level; the quintic through the 6^3 finer cells about them if that
// leaf is one level finer; by the quintic through 6^3 coarser cells, without limiting, if
// it is one level coarser. The tree keeps every pair of blocks that touch, at a face, an edge
// or a corner, within one level of each other, which is what lets this be written without
// recursion. Past the box's edges a cell is folded back by the edge's rule first, as on the
// uniform grid (gr/z4c.wgsl).

// BS, the cells along a block's side, and PADW = BS + 4 (the slot <metric_block>, gr/z4c_blocks.ts).
#include <metric_block>
const NGH = 2;

struct Z4cSet { t0: vec4f, t1: vec4f, t2: vec4f, t3: vec4f, t4: vec4f, t5: vec4f }

struct Z4cBlocks {
  root: vec3i,     // root blocks along each axis
  count: i32,      // leaves
  lo: vec3i,       // each low face: 0 periodic, 1 a mirror, 2 outgoing waves, 3 a half turn (x or y)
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
  // The atlas layer of slots at which the textures with ghost layers start: they hold a few
  // layers of slots at a time (gr/z4c_blocks.ts).
  win: i32,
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

// mb_direct(slot, l): cell l (0 to 15 along each axis) of the leaf in `slot`. From the state;
// or, with per-block timesteps, from the state if the leaf is being stepped and from its
// values brought to the stage's time if it is not (the slot <metric_source>, gpu/shaders.ts).
#include <metric_source>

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

/** The slot of the leaf of `level` itself that holds cell h of that level, or -1 (past the box, or covered by a leaf of another level). */
fn mb_leaf_of(level: i32, h: vec3i) -> i32 {
  let n = (ZP.root * BS) << vec3u(u32(level));
  if (any(h < vec3i(0)) || any(h >= n)) { return -1; }
  let f = mb_find(level, h / BS);
  if (f.x < 0 && f.y == level) { return -1 - f.x; }
  return -1;
}

// The quintic through the centers of cells 0 to 5, at x (in cells from the first): its weights.
struct MbW6 { a: vec3f, b: vec3f }
fn mb_w6(x: f32) -> MbW6 {
  let d0 = x;
  let d1 = x - 1.0;
  let d2 = x - 2.0;
  let d3 = x - 3.0;
  let d4 = x - 4.0;
  let d5 = x - 5.0;
  return MbW6(
    vec3f(-d1 * d2 * d3 * d4 * d5 / 120.0, d0 * d2 * d3 * d4 * d5 / 24.0, -d0 * d1 * d3 * d4 * d5 / 12.0),
    vec3f(d0 * d1 * d2 * d4 * d5 / 12.0, -d0 * d1 * d2 * d3 * d5 / 24.0, d0 * d1 * d2 * d3 * d4 / 120.0),
  );
}
fn mb_w6_at(w: MbW6, i: i32) -> f32 {
  if (i < 3) { return w.a[i]; }
  return w.b[i - 3];
}

/** Cell g of `level`, inside the box, where the leaf over it is of that level or one finer. */
fn mb_cell(level: i32, g: vec3i) -> Z4cSet {
  let f = mb_find(level, g / BS);
  if (f.x < 0) {
    // (A leaf coarser than asked is not met where the tree is balanced; its cell stands in.)
    let d = u32(level - f.y);
    return mb_direct(-1 - f.x, (g >> vec3u(d)) % BS);
  }
  // One level finer. The coarse cell's center lies between the fine cells' centers: the quintic
  // through six of them along each axis, three on each side where those are cells of that
  // level, and the six on one side where they are not (the fine leaves end there, or the box
  // does). One order above the scheme's fourth, as its second derivatives need (they divide the
  // error of a ghost cell by the square of the cell's size); the mean of the eight cells that
  // cover it would be second order (it is the cell's average; the fields are values at centers).
  let h0 = 2 * g;
  var sh = vec3i(-2);
  var at = vec3f(2.5);
  if (mb_leaf_of(level + 1, h0 - vec3i(1, 0, 0)) < 0) { sh.x = 0; at.x = 0.5; } else if (mb_leaf_of(level + 1, h0 + vec3i(2, 0, 0)) < 0) { sh.x = -4; at.x = 4.5; }
  if (mb_leaf_of(level + 1, h0 - vec3i(0, 1, 0)) < 0) { sh.y = 0; at.y = 0.5; } else if (mb_leaf_of(level + 1, h0 + vec3i(0, 2, 0)) < 0) { sh.y = -4; at.y = 4.5; }
  if (mb_leaf_of(level + 1, h0 - vec3i(0, 0, 1)) < 0) { sh.z = 0; at.z = 0.5; } else if (mb_leaf_of(level + 1, h0 + vec3i(0, 0, 2)) < 0) { sh.z = -4; at.z = 4.5; }
  let wx = mb_w6(at.x);
  let wy = mb_w6(at.y);
  let wz = mb_w6(at.z);
  var fit = mb_zero();
  var whole = true;
  var block = vec3i(-1);
  var slot = -1;
  for (var k = 0; k < 6; k++) {
    let wk = mb_w6_at(wz, k);
    for (var j = 0; j < 6; j++) {
      let wjk = mb_w6_at(wy, j) * wk;
      for (var i = 0; i < 6; i++) {
        let h = h0 + sh + vec3i(i, j, k);
        let b = h / BS;
        if (any(b != block)) {
          block = b;
          slot = mb_leaf_of(level + 1, h);
        }
        if (slot < 0) { whole = false; } else { fit = mb_add(fit, mb_scale(mb_direct(slot, h % BS), mb_w6_at(wx, i) * wjk)); }
      }
    }
  }
  if (whole) { return fit; }
  // (A corner where the fine leaves do not fill the stencil: the mean of the eight cells.)
  let roots = ZP.root.x * ZP.root.y * ZP.root.z;
  var sum = mb_zero();
  for (var o = 0; o < 8; o++) {
    let h = 2 * g + vec3i(o & 1, (o >> 1) & 1, o >> 2);
    let bit = (h / BS) & vec3i(1);
    let e = NODES[roots + 8 * f.x + bit.x + 2 * bit.y + 4 * bit.z];
    // (Finer still is not met either; such a cell is left out of the mean's sum.)
    if (e < 0) { sum = mb_add(sum, mb_direct(-1 - e, h % BS)); }
  }
  return mb_scale(sum, 0.125);
}

/** Where a cell is read from, and what the value read is multiplied by for each axis folded (as gr/z4c.wgsl). */
struct Z4cSrc {
  q: vec3i,
  fall: vec3f,
  mirror: vec3f,
  // 1 where the cell was carried back by a half turn.
  turn: f32,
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
  // A low face of x or y that is a half turn: the space past it is the box turned by half a
  // turn about the line parallel to z through the middle of that face, (x, y) -> (-x, -y)
  // from that line. Two equal holes orbiting about it are then one hole in half the space.
  // The cell is carried back first (which may put it past another face: folded next).
  var turn = 0.0;
  if (ZP.lo.y == 3 && q.y < 0) {
    q = vec3i(n.x - 1 - q.x, -1 - q.y, q.z);
    turn = 1.0;
  } else if (ZP.lo.x == 3 && q.x < 0) {
    q = vec3i(-1 - q.x, n.y - 1 - q.y, q.z);
    turn = 1.0;
  }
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
  return Z4cSrc(q, fall, mirror, turn);
}

fn mb_ghost1(v: vec4f, s: Z4cSrc, par: mat3x4f) -> vec4f {
  let a = v * select(vec4f(s.fall.x), par[0], s.mirror.x > 0.5);
  let b = a * select(vec4f(s.fall.y), par[1], s.mirror.y > 0.5);
  // (Half a turn about z is a mirror in x and one in y.)
  let t = b * select(vec4f(1.0), par[0] * par[1], s.turn > 0.5);
  return t * select(vec4f(s.fall.z), par[2], s.mirror.z > 0.5);
}

fn mb_ghost(v: Z4cSet, s: Z4cSrc) -> Z4cSet {
  return Z4cSet(mb_ghost1(v.t0, s, Z4C_PAR0), mb_ghost1(v.t1, s, Z4C_PAR1), mb_ghost1(v.t2, s, Z4C_PAR2), mb_ghost1(v.t3, s, Z4C_PAR3), mb_ghost1(v.t4, s, Z4C_PAR4), mb_ghost1(v.t5, s, Z4C_PAR5));
}

/**
 * Which side of its leaf a ghost cell lies on along each axis (l: its cell in the leaf, from
 * -2; g: on the leaf's level), for the interpolation from a coarser leaf: 0 within the leaf's
 * span, or where a mirror, an outgoing edge or a half turn carried the cell back into the box.
 * A half turn reverses the side along the other axis of its plane.
 */
fn mb_away(level: i32, l: vec3i, g: vec3i, src: Z4cSrc) -> vec3i {
  let n = (ZP.root * BS) << vec3u(u32(level));
  var away = vec3i(l >= vec3i(BS)) - vec3i(l < vec3i(0));
  away = select(away, vec3i(0), ((g < vec3i(0)) & (ZP.lo != vec3i(0))) | ((g >= n) & (ZP.hi != vec3i(0))));
  if (src.turn > 0.5) { away = vec3i(-away.x, -away.y, away.z); }
  return away;
}

/** Cell g of `level`, anywhere (the box's edges folded in), where the leaf over it is of that level or one finer. */
fn mb_read(level: i32, g: vec3i) -> Z4cSet {
  let s = mb_src(level, g);
  return mb_ghost(mb_cell(level, s.q), s);
}

/** Whether cell g of `level` (anywhere; the box's edges folded in) lies under leaves finer than that level. */
fn mb_under_finer(level: i32, g: vec3i) -> bool {
  let s = mb_src(level, g);
  return mb_find(level, s.q / BS).x >= 0;
}

// Along one axis (unit vector e), for a fine cell whose coarse cell is c and which lies in its
// upper half (up = 1) or its lower: where the six coarse cells of the quintic start, from c, and
// their weights. The six about the fine cell (three on each side), unless some of those lie
// under finer leaves, whose values are themselves interpolated, each from 6^3 cells: then the
// six nearest on the side that has them. (`away`: -1 or 1 for a ghost cell below or above the
// leaf it is a ghost of, along this axis.)
struct MbStencil { start: i32, w: MbW6 }
fn mb_stencil(level: i32, c: vec3i, e: vec3i, up: i32, away: i32) -> MbStencil {
  // A ghost cell beside its own leaf along this axis: the six on the far side of the leaf, so
  // that no cell of the stencil, on this axis or off it, lies under that leaf.
  if (away != 0) {
    let b = select(0, 5, away < 0);
    return MbStencil(-b, mb_w6(f32(b) + select(-0.25, 0.25, up == 1)));
  }
  // (c itself is the fine cell's own coarse cell and is never under finer leaves.)
  var below = 0;
  for (var q = 1; q <= 3 - up; q++) {
    if (mb_under_finer(level, c - q * e)) { break; }
    below = q;
  }
  var above = 0;
  for (var q = 1; q <= 2 + up; q++) {
    if (mb_under_finer(level, c + q * e)) { break; }
    above = q;
  }
  // (Short above: the rest below. Short below: as many as there are, the rest above.)
  if (above < 2 + up) { below = 5 - above; }
  return MbStencil(-below, mb_w6(f32(below) + select(-0.25, 0.25, up == 1)));
}

/** Cell g of `level`, inside the box, whatever covers it: the same level, one finer, or one coarser. */
fn mb_value(level: i32, g: vec3i, away: vec3i) -> Z4cSet {
  let f = mb_find(level, g / BS);
  if (f.x >= 0 || f.y == level || level == 0) { return mb_cell(level, g); }
  // One level coarser: the quintic through six coarse cells along each axis.
  let up = g & vec3i(1);
  let c = g >> vec3u(1u);
  let sx = mb_stencil(level - 1, c, vec3i(1, 0, 0), up.x, away.x);
  let sy = mb_stencil(level - 1, c, vec3i(0, 1, 0), up.y, away.y);
  let sz = mb_stencil(level - 1, c, vec3i(0, 0, 1), up.z, away.z);
  let base = c + vec3i(sx.start, sy.start, sz.start);
  var sum = mb_zero();
  // (Most of the cells are a coarse leaf's own, inside the box: the leaf is looked up once a block.)
  let n = (ZP.root * BS) << vec3u(u32(level - 1));
  var block = vec3i(-1);
  var slot = -1;
  for (var k = 0; k < 6; k++) {
    let wk = mb_w6_at(sz.w, k);
    for (var j = 0; j < 6; j++) {
      let wjk = mb_w6_at(sy.w, j) * wk;
      for (var i = 0; i < 6; i++) {
        let q = base + vec3i(i, j, k);
        var own = false;
        if (all(q >= vec3i(0)) && all(q < n)) {
          let b = q / BS;
          if (any(b != block)) {
            block = b;
            let cf = mb_find(level - 1, b);
            slot = select(-1, -1 - cf.x, cf.x < 0 && cf.y == level - 1);
          }
          own = slot >= 0;
        }
        var v: Z4cSet;
        if (own) { v = mb_direct(slot, q % BS); } else { v = mb_read(level - 1, q); }
        sum = mb_add(sum, mb_scale(v, mb_w6_at(sx.w, i) * wjk));
      }
    }
  }
  return sum;
}
