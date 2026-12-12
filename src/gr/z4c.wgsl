// An evolving metric on a uniform grid (plans/evolving-metric.md stage 2; gr/z4c.ts): what the
// passes share. The 22 fields of Z4c, stored as departures from flat space, sit in six
// rgba32float textures, four fields a texture in the order of src/reference/z4c_kernel.ts
// (chi, gamma~ xx xy xz | yy yz zz, K^ | A~ xx xy xz yy | yz zz, Theta, Gamma~x | Gamma~y
// Gamma~z, alpha, beta x | beta y, beta z). The arithmetic of a cell is generated from that
// kernel (gr/z4c_rate.wgsl, z4c_con.wgsl, z4c_enforce.wgsl); this file reads the neighbours.
//
// The textures hold no ghost cells: a read past the box's edge is folded back by the edge's
// rule, in the order the reference fills its ghost layers (x, then y, then z, each over the
// layers already filled), so that edges and corners agree with it.

struct Z4cSet { t0: vec4f, t1: vec4f, t2: vec4f, t3: vec4f, t4: vec4f, t5: vec4f }

struct Z4cParams {
  n: vec3i,        // cells
  dx: f32,
  lo: vec3i,       // each low face: 0 periodic, 1 a mirror, 2 outgoing waves
  sigma: f32,      // Kreiss-Oliger dissipation
  hi: vec3i,       // each high face
  kappa1: f32,
  origin: vec3f,   // the coordinates of the box's low corner
  kappa2: f32,
  eta: f32,        // the shift's damping
  z4: f32,         // 1: Z4c. 0: BSSN
  slicing: f32,    // 0 held, 1 harmonic, 2 "1+log"
  shift: f32,      // 0 held, 1 the Gamma driver
  rmin: f32,       // the norms leave out cells nearer the origin than this
}
@group(0) @binding(0) var<uniform> ZP: Z4cParams;
@group(0) @binding(1) var IN0: texture_3d<f32>;
@group(0) @binding(2) var IN1: texture_3d<f32>;
@group(0) @binding(3) var IN2: texture_3d<f32>;
@group(0) @binding(4) var IN3: texture_3d<f32>;
@group(0) @binding(5) var IN4: texture_3d<f32>;
@group(0) @binding(6) var IN5: texture_3d<f32>;

#include "gr/z4c_par.wgsl"


fn z4c_pos(q: vec3i) -> vec3f {
  return ZP.origin + (vec3f(q) + 0.5) * ZP.dx;
}

fn z4c_radius(q: vec3i) -> f32 {
  let p = z4c_pos(q);
  return sqrt(p.x * p.x + p.y * p.y + p.z * p.z);
}

/** Where a cell is read from, and what the value read is multiplied by for each axis folded. */
struct Z4cSrc {
  q: vec3i,
  fall: vec3f,    // outgoing edge: the nearest cell's value falls as 1/r
  mirror: vec3f,  // 1 where the axis was mirrored: the field's parity applies
}

// One axis: the index read for index i, and the rule used (0 none or periodic, 1 mirror, 2 outgoing).
fn z4c_fold(i: i32, n: i32, lo: i32, hi: i32) -> vec2i {
  if (i >= 0 && i < n) { return vec2i(i, 0); }
  let kind = select(hi, lo, i < 0);
  if (kind == 0) { return vec2i(((i % n) + n) % n, 0); }
  if (kind == 1) { return vec2i(select(2 * n - 1 - i, -1 - i, i < 0), 1); }
  return vec2i(select(n - 1, 0, i < 0), 2);
}

fn z4c_src(c: vec3i) -> Z4cSrc {
  var q = c;
  var fall = vec3f(1.0);
  var mirror = vec3f(0.0);
  // z was filled last, from cells whose x and y may themselves be ghosts; so it is folded first.
  let fz = z4c_fold(q.z, ZP.n.z, ZP.lo.z, ZP.hi.z);
  if (fz.y == 2) {
    let rg = z4c_radius(q);
    q.z = fz.x;
    fall.z = z4c_radius(q) / rg;
  }
  q.z = fz.x;
  mirror.z = f32(fz.y == 1);
  let fy = z4c_fold(q.y, ZP.n.y, ZP.lo.y, ZP.hi.y);
  if (fy.y == 2) {
    let rg = z4c_radius(q);
    q.y = fy.x;
    fall.y = z4c_radius(q) / rg;
  }
  q.y = fy.x;
  mirror.y = f32(fy.y == 1);
  let fx = z4c_fold(q.x, ZP.n.x, ZP.lo.x, ZP.hi.x);
  if (fx.y == 2) {
    let rg = z4c_radius(q);
    q.x = fx.x;
    fall.x = z4c_radius(q) / rg;
  }
  q.x = fx.x;
  mirror.x = f32(fx.y == 1);
  return Z4cSrc(q, fall, mirror);
}

// The factors are applied in the order the ghost layers were filled: x, y, z.
fn z4c_ghost(v: vec4f, s: Z4cSrc, par: mat3x4f) -> vec4f {
  let a = v * select(vec4f(s.fall.x), par[0], s.mirror.x > 0.5);
  let b = a * select(vec4f(s.fall.y), par[1], s.mirror.y > 0.5);
  return b * select(vec4f(s.fall.z), par[2], s.mirror.z > 0.5);
}

fn z4c_tex0(s: Z4cSrc) -> vec4f { return z4c_ghost(textureLoad(IN0, s.q, 0), s, Z4C_PAR0); }
fn z4c_tex1(s: Z4cSrc) -> vec4f { return z4c_ghost(textureLoad(IN1, s.q, 0), s, Z4C_PAR1); }
fn z4c_tex2(s: Z4cSrc) -> vec4f { return z4c_ghost(textureLoad(IN2, s.q, 0), s, Z4C_PAR2); }
fn z4c_tex3(s: Z4cSrc) -> vec4f { return z4c_ghost(textureLoad(IN3, s.q, 0), s, Z4C_PAR3); }
fn z4c_tex4(s: Z4cSrc) -> vec4f { return z4c_ghost(textureLoad(IN4, s.q, 0), s, Z4C_PAR4); }
fn z4c_tex5(s: Z4cSrc) -> vec4f { return z4c_ghost(textureLoad(IN5, s.q, 0), s, Z4C_PAR5); }

#include "gr/z4c_matter.wgsl"
