// An evolving metric on refined blocks, to look at (gr/metric_run.ts): the fields at the
// centers of the cells of a uniform box, which the page draws as it draws gas (the box's two
// textures are a uniform run's state; render/field_value.wgsl names what each channel holds).
// The box may reach past the metric's mirrors and its half turn: a point there is read at its
// image, so the whole of space is shown where half or a quarter of it is evolved.
//
// At each point the finest leaf over it is found and its cells interpolated linearly (within
// the leaf). Written: (lapse, chi, K, Hamiltonian constraint) and (r Re psi4, r Im psi4, the
// size of the shift, nothing), with psi4 from the Weyl tensor in the flat frame of
// the sphere about the origin through the point, which is what it is far away.
#include "gr/z4c_blocks.wgsl"

struct Show {
  lo: vec3f,    // the center of the box's first cell
  cell: f32,
  n: vec3i,
  deep: i32,    // the mesh's deepest level
  derived: i32, // whether the Weyl tensor and the constraints were formed
}
@group(0) @binding(19) var<uniform> SH: Show;
// The Weyl tensor (electric xx, xy, xz, yy | yz, zz, magnetic xx, xy | xz, yy, yz, zz) and the
// constraints (H, M_i) on the leaves' cells.
@group(0) @binding(20) var D0: texture_3d<f32>;
@group(0) @binding(21) var D1: texture_3d<f32>;
@group(0) @binding(22) var D2: texture_3d<f32>;
@group(0) @binding(23) var D3: texture_3d<f32>;
@group(0) @binding(13) var OUT0: texture_storage_3d<rgba32float, write>;
@group(0) @binding(14) var OUT1: texture_storage_3d<rgba32float, write>;

// Where the fields are in the state's textures (texture, channel): reference/z4c_kernel.ts.
override F_CHI: i32 = 0;
override F_KH: i32 = 0;
override F_TH: i32 = 0;
override F_AL: i32 = 0;
override F_BX: i32 = 0;

fn show_field(v: Z4cSet, f: i32) -> f32 {
  let t = f >> 2u;
  var x = v.t0;
  if (t == 1) { x = v.t1; } else if (t == 2) { x = v.t2; } else if (t == 3) { x = v.t3; } else if (t == 4) { x = v.t4; } else if (t == 5) { x = v.t5; }
  let k = f & 3;
  return select(select(x.x, x.y, k == 1), select(x.z, x.w, k == 3), k >= 2);
}

// A symmetric tensor, d = (xx, yy, zz) and o = (xy, xz, yz), on two vectors.
fn show_on(d: vec3f, o: vec3f, a: vec3f, b: vec3f) -> f32 {
  return dot(d, a * b) + o.x * (a.x * b.y + a.y * b.x) + o.y * (a.x * b.z + a.z * b.x) + o.z * (a.y * b.z + a.z * b.y);
}

@compute @workgroup_size(4, 4, 4)
fn main(@builtin(global_invocation_id) gid: vec3u) {
  let c = vec3i(gid);
  if (any(c >= SH.n)) { return; }
  let at = SH.lo + vec3f(c) * SH.cell;
  // Into the metric's box: the half turn first, then the mirrors (as gr/z4c_holes.ts fold).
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
  var o0 = vec4f(1.0, 1.0, 0.0, 0.0);
  var o1 = vec4f(0.0);
  if (all(p >= ZP.origin) && all(p <= hi)) {
    let nb = ZP.root << vec3u(u32(SH.deep));
    let b = clamp(vec3i(floor((p - ZP.origin) / (mb_dx(SH.deep) * f32(BS)))), vec3i(0), nb - 1);
    let f = mb_find(SH.deep, b);
    if (f.x < 0) {
      let slot = -1 - f.x;
      let leaf = LEAF[slot];
      let x = (p - ZP.origin) / mb_dx(leaf.x) - vec3f(leaf.yzw * BS) - 0.5;
      let i0 = clamp(vec3i(floor(x)), vec3i(0), vec3i(BS - 2));
      let w = clamp(x - vec3f(i0), vec3f(0.0), vec3f(1.0));
      var v = mb_zero();
      var d0 = vec4f(0.0);
      var d1 = vec4f(0.0);
      var d2 = vec4f(0.0);
      var d3 = vec4f(0.0);
      let base = mb_slot_origin(slot) * BS;
      for (var q = 0; q < 8; q++) {
        let e = vec3i(q & 1, (q >> 1) & 1, q >> 2);
        let wt = mix(1.0 - w.x, w.x, f32(e.x)) * mix(1.0 - w.y, w.y, f32(e.y)) * mix(1.0 - w.z, w.z, f32(e.z));
        v = mb_add(v, mb_scale(mb_direct(slot, i0 + e), wt));
        if (SH.derived != 0) {
          let t = base + i0 + e;
          d0 += wt * textureLoad(D0, t, 0);
          d1 += wt * textureLoad(D1, t, 0);
          d2 += wt * textureLoad(D2, t, 0);
          d3 += wt * textureLoad(D3, t, 0);
        }
      }
      let beta = vec3f(show_field(v, F_BX), show_field(v, F_BX + 1), show_field(v, F_BX + 2));
      o0 = vec4f(1.0 + show_field(v, F_AL), 1.0 + show_field(v, F_CHI), show_field(v, F_KH) + 2.0 * show_field(v, F_TH), d3.x);
      // psi4 = (E_ij - i B_ij) mbar^i mbar^j, mbar = (e_theta - i e_phi) / sqrt(2): the tensors
      // as they are at the image, turned back (the magnetic part also changes sign in a mirror).
      let flip = sign.x * sign.y * sign.z;
      let so = vec3f(sign.x * sign.y, sign.x * sign.z, sign.y * sign.z);
      let Ed = vec3f(d0.x, d0.w, d1.y);
      let Eo = vec3f(d0.y, d0.z, d1.x) * so;
      let Bd = vec3f(d1.z, d2.y, d2.w) * flip;
      let Bo = vec3f(d1.w, d2.x, d2.z) * so * flip;
      let r = length(at);
      let rho = max(length(at.xy), 1.0e-6 * max(r, 1.0e-6));
      let ct = at.z / max(r, 1.0e-6);
      let st = rho / max(r, 1.0e-6);
      let cp = at.x / rho;
      let sp = at.y / rho;
      let et = vec3f(ct * cp, ct * sp, -st);
      let ep = vec3f(-sp, cp, 0.0);
      let re = 0.5 * (show_on(Ed, Eo, et, et) - show_on(Ed, Eo, ep, ep)) - show_on(Bd, Bo, et, ep);
      let im = -show_on(Ed, Eo, et, ep) - 0.5 * (show_on(Bd, Bo, et, et) - show_on(Bd, Bo, ep, ep));
      // (The fourth channel of the second texture marks a solid cell to the display: left 0.)
      o1 = vec4f(r * re, r * im, length(beta), 0.0);
    }
  }
  textureStore(OUT0, c, o0);
  textureStore(OUT1, c, o1);
}
