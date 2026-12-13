// An evolving metric on refined blocks, for a lensed view (render/lens_box.ts, plans/lensed-view.md
// stage 4): the metric as light's paths need it at the centers of the cells of a uniform box,
// alpha - 1 and beta^i; gamma^xx - 1, gamma^yy - 1, gamma^zz - 1; gamma^xy, gamma^xz,
// gamma^yz (the inverse of the spatial metric, chi times the conformal one's). As
// gr/z4c_blocks_show.wgsl, the box may reach past the metric's mirrors and its half turn, a
// point there read at its image and its vectors and tensors turned back; at each point the
// finest leaf over it is found and its cells interpolated linearly. Past the metric's own
// box: flat space.
#include "gr/z4c_blocks.wgsl"

struct Show {
  lo: vec3f,    // the center of the box's first cell
  cell: f32,
  n: vec3i,
  deep: i32,    // the mesh's deepest level
}
@group(0) @binding(19) var<uniform> SH: Show;
@group(0) @binding(13) var OUT0: texture_storage_3d<rgba32float, write>;
@group(0) @binding(14) var OUT1: texture_storage_3d<rgba32float, write>;
@group(0) @binding(15) var OUT2: texture_storage_3d<rgba32float, write>;

override CHI_MIN: f32 = 1.0e-5;

@compute @workgroup_size(4, 4, 4)
fn main(@builtin(global_invocation_id) gid: vec3u) {
  let c = vec3i(gid);
  if (any(c >= SH.n)) { return; }
  let at = SH.lo + vec3f(c) * SH.cell;
  // Into the metric's box: the half turn first, then the mirrors (as gr/z4c_blocks_show.wgsl).
  let size = vec3f(ZP.root * BS) * ZP.dx0;
  let hi = ZP.origin + size;
  var p = at;
  var sign = vec3f(1.0);
  if (ZP.lo.y == 3 && p.y < ZP.origin.y) {
    p = vec3f(ZP.origin.x + hi.x - p.x, 2.0 * ZP.origin.y - p.y, p.z);
    sign = vec3f(-1.0, -1.0, 1.0);
  } else if (ZP.lo.x == 3 && p.x < ZP.origin.x) {
    p = vec3f(2.0 * ZP.origin.x - p.x, ZP.origin.y + hi.y - p.y, p.z);
    sign = vec3f(-1.0, -1.0, 1.0);
  }
  let below = (p < ZP.origin) & (ZP.lo == vec3i(1));
  let above = (p > hi) & (ZP.hi == vec3i(1));
  p = select(select(p, 2.0 * hi - p, above), 2.0 * ZP.origin - p, below);
  sign = select(sign, -sign, below | above);
  var o0 = vec4f(0.0);
  var o1 = vec4f(0.0);
  var o2 = vec4f(0.0);
  if (all(p >= ZP.origin) && all(p <= hi)) {
    let nb = ZP.root << vec3u(u32(SH.deep));
    let b = clamp(vec3i(floor((p - ZP.origin) / (mb_dx(SH.deep) * f32(BS)))), vec3i(0), nb - 1);
    let f = mb_find(SH.deep, b);
    if (f.x < 0) {
      let slot = -1 - f.x;
      let leaf = LEAF[slot];
      let x = (p - ZP.origin) / mb_dx(leaf.x) - vec3f(leaf.yzw * BS) - 0.5;
      let i0 = clamp(vec3i(floor(x)), vec3i(0), vec3i(BS - 2));
      // (Within half a cell of the leaf's faces: its outermost cells' line carried on.)
      let w = x - vec3f(i0);
      var v = mb_zero();
      for (var q = 0; q < 8; q++) {
        let e = vec3i(q & 1, (q >> 1) & 1, q >> 2);
        let wt = mix(1.0 - w.x, w.x, f32(e.x)) * mix(1.0 - w.y, w.y, f32(e.y)) * mix(1.0 - w.z, w.z, f32(e.z));
        v = mb_add(v, mb_scale(mb_direct(slot, i0 + e), wt));
      }
      // (chi and the conformal metric xx xy xz | yy yz zz, as departures; alpha, beta x | beta y, beta z.)
      let chi = max(1.0 + v.t0.x, CHI_MIN);
      let d = 1.0 + vec3f(v.t0.y, v.t1.x, v.t1.z);
      let o = vec3f(v.t0.z, v.t0.w, v.t1.y) * vec3f(sign.x * sign.y, sign.x * sign.z, sign.y * sign.z);
      let cxx = d.y * d.z - o.z * o.z;
      let cxy = o.y * o.z - o.x * d.z;
      let cxz = o.x * o.z - o.y * d.y;
      let cyy = d.x * d.z - o.y * o.y;
      let cyz = o.x * o.y - d.x * o.z;
      let czz = d.x * d.y - o.x * o.x;
      let i = chi / max(d.x * cxx + o.x * cxy + o.y * cxz, 1.0e-20);
      o0 = vec4f(v.t4.z, vec3f(v.t4.w, v.t5.x, v.t5.y) * sign);
      o1 = vec4f(cxx * i - 1.0, cyy * i - 1.0, czz * i - 1.0, 0.0);
      o2 = vec4f(cxy * i, cxz * i, cyz * i, 0.0);
    }
  }
  textureStore(OUT0, c, o0);
  textureStore(OUT1, c, o1);
  textureStore(OUT2, c, o2);
}
