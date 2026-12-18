// Volume lookup for the ray-marcher and the depth pick (the <volume> slot) on a 3D adaptive
// mesh: the leaf blocks at their own resolution, rather than a volume resampled at one.
//
// The display pass (amr/field.wgsl, `atlas`) writes each leaf block's display values into an
// atlas laid out like the state's (amr/grid.wgsl), with one layer of border cells all round
// that hold whatever leaf lies there, at any level. A sample finds the leaf under it through
// the leaf index (one texel per block of the finest level) and the block table, and reads the
// atlas with hardware trilinear filtering: within a block it blends cell centers, and at its
// faces with the border, so the image is continuous across blocks. Memory goes with the cells
// the mesh has, not with the finest resolution cubed.
//
// The ray moves on by a fraction of the cell it is in, so fine regions are sampled finely and
// the coarse rest of the box cheaply. Requires render/camera.wgsl.
struct Look {
  s: vec4<f32>,   // the display atlas's texel, filtered
  cell: f32,      // size of the leaf cell there, in units of the box side
}

struct Atlas {
  a: vec4<u32>,    // (atlas slots per side, root blocks per side, finest level, the mask of
                   //   halved axes of a rectangular grid: src/domain.ts gridDims)
  size: vec4<f32>, // atlas texels along x, y, z
}
@group(0) @binding(7) var IDX: texture_3d<u32>;   // leaf slot per block of the finest level
@group(0) @binding(8) var<uniform> A: Atlas;
@group(0) @binding(30) var<storage, read> BT: array<i32>;

// As in amr/grid.wgsl and src/amr/tree.ts.
const ABS = 16;
const APAD = 20;
const ANG = 2;
const ABT_STRIDE = 32u;

// The leaf block under a point: where its cells lie in the atlas, and their size.
struct Block {
  origin: vec3<f32>,   // the atlas texel of its cell 0, less half a texel
  lo: vec3<f32>,       // its first cell, in cells of its level from the box's corner
  ncell: f32,          // cells of its level across the tree's cube
  cell: f32,           // size of its cell, in units of the box side
}

// A point of the box [-0.5, 0.5]^3 as a fraction of the tree's cube.
fn vol_frac(p0: vec3<f32>) -> vec3<f32> {
  // (Mirror images shown: the view's box is the whole configuration, its cells half as wide.)
  let p = mirror_fold(p0);
  let frac = clamp(p + 0.5, vec3<f32>(0.0), vec3<f32>(0.9999999));
  // A rectangular grid's computed box is half the tree's cube along its halved axes.
  let hm = A.a.w;
  return frac * select(vec3<f32>(1.0), vec3<f32>(0.5), vec3<bool>((hm & 1u) != 0u, (hm & 2u) != 0u, (hm & 4u) != 0u));
}

fn vol_block(frac: vec3<f32>) -> Block {
  let m = f32(A.a.y << A.a.z);
  let slot = i32(textureLoad(IDX, vec3<i32>(frac * m), 0).x);
  let b = u32(slot) * ABT_STRIDE;
  let level = u32(BT[b]);
  let coord = vec3<f32>(f32(BT[b + 1u]), f32(BT[b + 2u]), f32(BT[b + 3u]));
  let ncell = f32((A.a.y << level) * u32(ABS));
  let n = i32(A.a.x);
  let origin = vec3<f32>(vec3<i32>(slot % n, (slot / n) % n, slot / (n * n)) * APAD + ANG);
  return Block(origin, coord * f32(ABS), ncell, select(1.0, 0.5, C.mir.x != 0.0) / ncell);
}

// The atlas at fraction `frac` of the cube, in block k, whose cells hold it.
fn vol_read(k: Block, frac: vec3<f32>) -> vec4<f32> {
  // Within the block, in cells: cell i spans [i, i + 1), so its center falls on its texel's.
  let local = frac * k.ncell - k.lo;
  return textureSampleLevel(VOL, S, (k.origin + local) / A.size.xyz, 0.0);
}

// At p, in the box [-0.5, 0.5]^3.
fn vol_look(p: vec3<f32>) -> Look {
  let frac = vol_frac(p);
  let k = vol_block(frac);
  return Look(vol_read(k, frac), k.cell);
}

// 1 where p lies within w (in units of the box side) of an edge of its leaf block: the blocks'
// outline as a march draws it (render/rays_kerr.wgsl), where lines drawn straight would be wrong.
fn vol_edge(p: vec3<f32>, w: f32) -> f32 {
  let frac = vol_frac(p);
  let k = vol_block(frac);
  let local = frac * k.ncell - k.lo;
  let near = step(min(local, f32(ABS) - local) * k.cell, vec3<f32>(w));
  return step(1.5, near.x + near.y + near.z);
}

// The cover of a line through the point r (from the segment's start, in cells) by the segment
// d, both in the plane across the line (1 on the line, 0 from w away): 0 unless the point of
// the segment's line nearest it lies at a part s of the segment in [smin, smax), and then by
// the segment's own nearest point.
fn edge_cover(d: vec2<f32>, r: vec2<f32>, cell: f32, w: f32, smin: f32, smax: f32) -> f32 {
  let dd = dot(d, d);
  if (dd < 1.0e-12) { return 0.0; }
  let s = dot(r, d) / dd;
  if (s < smin || s >= smax) { return 0.0; }
  return clamp(1.25 - length(r - clamp(s, 0.0, 1.0) * d) * cell / w, 0.0, 1.0);
}

// How near the segment from a to b (both in the box) passes to an edge of the leaf block at
// `at`, as a line's cover (w in units of the box side): the blocks' outline as a lensed march
// draws it, a piece of the path at a time. An edge counts only in the piece that holds the
// point of the path nearest it (smin 0, smax 1), so a line is drawn once however the samples
// fall, as thin as w says; a piece that starts or ends on a face of the box, or after a piece
// that drew nothing, takes what lies before or past it too (smin below 0, smax above 1).
fn vol_edge_seg(a: vec3<f32>, b: vec3<f32>, at: vec3<f32>, w: f32, smin: f32, smax: f32) -> f32 {
  let k = vol_block(vol_frac(at));
  // In cells of the block, from its low corner.
  let la = vol_frac(a) * k.ncell - k.lo;
  let lb = vol_frac(b) * k.ncell - k.lo;
  // The block's corner nearest the middle: its three edges there.
  let c = round(0.5 * (la + lb) / f32(ABS)) * f32(ABS);
  let d = lb - la;
  let r = c - la;
  // Along z, x and y: the segment in the plane across the edge.
  return max(
    edge_cover(d.xy, r.xy, k.cell, w, smin, smax),
    max(edge_cover(d.yz, r.yz, k.cell, w, smin, smax), edge_cover(d.zx, r.zx, k.cell, w, smin, smax)),
  );
}

// Lookups near one another (a smoothing kernel's taps): the leaf found once, at p, and reused
// for every tap inside it; a tap past its faces finds its own (vol_look), so either way each
// reads what vol_look would.
struct Near {
  k: Block,
  cell: f32,
}

fn vol_near(p: vec3<f32>) -> Near {
  let k = vol_block(vol_frac(p));
  return Near(k, k.cell);
}

fn vol_tap(n: Near, q: vec3<f32>) -> vec4<f32> {
  let frac = vol_frac(q);
  let local = frac * n.k.ncell - n.k.lo;
  if (all(local >= vec3<f32>(0.0)) && all(local < vec3<f32>(f32(ABS)))) { return vol_read(n.k, frac); }
  return vol_look(q).s;
}

// How far the ray moves past a sample: two thirds of the cell it is in (as the uniform view
// takes 1.5 samples per cell), but no less than the finest step the uniform view would take.
fn vol_step(l: Look) -> f32 {
  return max(l.cell / 1.5, 1.0 / 1536.0);
}

// Most samples along a ray: the box crossed diagonally at the finest step, and some to spare.
const VOL_MAX_SAMPLES = 4096;
