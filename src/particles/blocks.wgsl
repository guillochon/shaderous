// Particles on the block grid: which leaf cell holds a point, and the cloud-in-cell corners of a
// particle at its own leaf's level (particles/gather_blocks.wgsl, deposit_blocks.wgsl).
//
// The cloud is the particle's cube at the size of its leaf's cells: its eight corners are the
// centers of that level's lattice around it, as on the uniform grid (particles/cic.wgsl). Each
// corner's value is the leaf cell that holds the corner's center, found through the leaf index
// (IDX), whatever its level: so a cloud may straddle blocks and levels without ghost cells,
// whose edges and corners the block grid never fills. Where all eight corners are in the
// particle's own block, gather and deposit use the same cells and weights and the particle
// feels no force of its own; beside a change of level it may feel a small one (plans/hybrid-particles.md 3.3).
// Requires P; declares BT (amr/grid.wgsl) and IDX.
#include "amr/grid.wgsl"

@group(0) @binding(79) var PIDX: texture_3d<u32>;

// A point relative to the box center, as a fraction of the domain along each axis, kept inside it:
// wrapped along a periodic axis, else held to the edge.
fn blk_frac(x: vec3<f32>) -> vec3<f32> {
  var f = (x - P.org.xyz) / P.box;
  for (var a = 0; a < 3; a++) {
    if (P.bc_lo[a] == 0u) { f[a] = f[a] - floor(f[a]); }
    else { f[a] = clamp(f[a], 0.0, 0.99999994); }
  }
  if (is2d()) { f.z = 0.0; }
  return f;
}

// The leaf that holds a point (given as fractions of the domain).
fn blk_leaf_at(f: vec3<f32>) -> i32 {
  let m = i32(P.amr.y << P.amr.z);
  var b = clamp(vec3<i32>(f * f32(m)), vec3<i32>(0), vec3<i32>(m - 1));
  if (is2d()) { b.z = 0; }
  return i32(textureLoad(PIDX, idx_texel(b), 0).x);
}

// The cell of leaf `slot` that holds the point at fractions f, as an atlas texel.
fn blk_texel(slot: i32, f: vec3<f32>) -> vec3<i32> {
  let ncell = i32(P.amr.y) * (1 << u32(bt(slot, 0u))) * BS;
  var l = clamp(vec3<i32>(f * f32(ncell)) - blk_coord(slot) * BS, vec3<i32>(0), vec3<i32>(BS - 1));
  if (is2d()) { l.z = 0; }
  return atl(blk_origin(slot), l);
}

// A particle's cloud: its leaf's cell size, the lattice cell just below it along every axis
// (in cells of that size from the domain's corner), and how far it is toward the next.
struct BCloud {
  h: f32,
  base: vec3<f32>,
  f: vec3<f32>,
  count: u32,
}

fn blk_cloud(x: vec3<f32>) -> BCloud {
  let slot = blk_leaf_at(blk_frac(x));
  var c: BCloud;
  c.h = blk_dx(slot);
  let s = (x - P.org.xyz) / c.h - 0.5;
  c.base = floor(s);
  c.f = s - c.base;
  c.count = 8u;
  if (is2d()) {
    c.base.z = 0.0;
    c.f.z = 0.0;
    c.count = 4u;
  }
  return c;
}

// Corner k's center, relative to the box center (corner offsets from k's bits, as cic.wgsl).
fn blk_corner(c: BCloud, k: u32) -> vec3<f32> {
  let o = vec3<f32>(f32(k & 1u), f32((k >> 1u) & 1u), f32((k >> 2u) & 1u));
  var p = (c.base + o + 0.5) * c.h + P.org.xyz;
  if (is2d()) { p.z = 0.0; }
  return p;
}

fn blk_weight(c: BCloud, k: u32) -> f32 {
  let wx = select(1.0 - c.f.x, c.f.x, (k & 1u) != 0u);
  let wy = select(1.0 - c.f.y, c.f.y, (k & 2u) != 0u);
  let wz = select(1.0 - c.f.z, c.f.z, (k & 4u) != 0u);
  return wx * wy * wz;
}
