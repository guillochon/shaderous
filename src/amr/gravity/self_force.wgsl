// Self-gravity's net force and torque on the gas, kept off its field (amr/amr_sim.ts
// encodeSelfForce). An isolated body's gravity gives it neither. From the sums over the leaf cells
// of the field just written (amr/self_force.wgsl) come what is left of the net force per unit mass
// and of the angular acceleration the net torque about the center of mass c would give the gas if it
// were rigid (its moment of inertia times that is the torque). Both are added to the acceleration
//   a + alpha x (x - c)
// the field pass takes off (FIX, amr/gravity/fix_on.wgsl). The field held g less that, so a and
// alpha become the whole of this step's, which the next step's field takes off. Along a plane of
// mirror symmetry the image's pull is real and stays: MASK holds the axes kept free of a net
// force, and TMASK those kept free of a net torque about them (every mirror normal to them).
override MASK: u32 = 7u;
override TMASK: u32 = 7u;
#include "amr/gravity/fix.wgsl"

@group(0) @binding(0) var<storage, read> S: array<f32>;
@group(0) @binding(1) var<storage, read_write> FIX: Fix;
// Light particles of mass (particles/self_force_on.wgsl): their mass and the force of the same field
// on them, so that what is taken off is the net force on gas and particles together. None without.
#include <pself>

fn bits(m: u32) -> vec3<bool> {
  return vec3<bool>((m & 1u) != 0u, (m & 2u) != 0u, (m & 4u) != 0u);
}

// The angular acceleration of the torque t on a body of second moments d (xx, yy, zz) and o (xy, xz,
// yz) about its center of mass. A thread of cells has next to no moment of inertia about its own
// line: a thousandth of the trace is added to every axis, which leaves the solution finite there
// and the rest a thousandth short, made up over the steps that follow (what is left is added on).
fn spin_up(t: vec3<f32>, d: vec3<f32>, o: vec3<f32>) -> vec3<f32> {
  let tr = d.x + d.y + d.z;
  if (!(tr > 0.0)) { return vec3<f32>(0.0); }
  let e = 1.001;
  let j = vec3<f32>(e - d.x / tr, e - d.y / tr, e - d.z / tr);
  let q = -o / tr;
  let b = t / tr;
  if (TMASK != 7u) { return select(vec3<f32>(0.0), b / j, bits(TMASK)); }
  let m = mat3x3<f32>(vec3<f32>(j.x, q.x, q.y), vec3<f32>(q.x, j.y, q.z), vec3<f32>(q.y, q.z, j.z));
  // Cramer's rule: the matrix is symmetric.
  let r0 = cross(m[1], m[2]);
  return vec3<f32>(dot(b, r0), dot(m[0], cross(b, m[2])), dot(m[0], cross(m[1], b))) / dot(m[0], r0);
}

@compute @workgroup_size(1)
fn main() {
  let pm = particle_mg();
  let m = S[0] + pm.w;
  if (!(m > 0.0)) { return; }
  let f = vec3<f32>(S[1], S[2], S[3]);
  FIX.a = vec4<f32>(select(vec3<f32>(0.0), FIX.a.xyz + (f + pm.xyz) / m, bits(MASK)), 0.0);
  // (Particles of mass take torque from the gas: the gas's own is then not zero, and stays.)
  if (pm.w > 0.0) {
    FIX.alpha = vec4<f32>(0.0);
    return;
  }
  let c = vec3<f32>(S[4], S[5], S[6]) / m;
  let t = vec3<f32>(S[7], S[8], S[9]) - cross(c, f);
  let d = vec3<f32>(S[10], S[11], S[12]) - m * c * c;
  let o = vec3<f32>(S[13], S[14], S[15]) - m * vec3<f32>(c.x * c.y, c.x * c.z, c.y * c.z);
  FIX.alpha = vec4<f32>(FIX.alpha.xyz + spin_up(t, d, o), 0.0);
  FIX.c = vec4<f32>(c, 0.0);
}
