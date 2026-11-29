// Totals of the light particles for the diagnostics (src/particles/particles.ts), in two stages:
// `partial` sums a stride of the particles per workgroup (RED_GROUPS of them) into PARTS, and
// `total` sums the partials into OUT. Channels (PART_SUMS):
//   0 live particles, 1 their mass, 2-4 their momentum, 5 their kinetic energy,
//   6 the particles that have left, 7 their mass, 8 half the live particles' potential energy in
//   self-gravity's field, sum of m phi / 2 (needs the field: particles/potential_*.wgsl),
//   9-11 the force of self-gravity's field on them, sum of m g (amr/gravity/self_force.wgsl takes
//   the net force of self-gravity on gas and particles together off the field),
//   12 the live sinks (PF_SINK) and stars (PF_STAR), 13 their mass, 14 the sum of their masses squared (whose rate of
//   change is twice the sum of M Mdot, for the accretion luminosity), 15 the largest sink's mass
#include "hydro/common.wgsl"
#include "particles/common.wgsl"
#include <ppotential>
#include <pgather>

const RED_GROUPS = 256u;
const SUMS = 16u;

@group(0) @binding(76) var<storage, read_write> PARTS: array<f32>;
@group(0) @binding(77) var<storage, read_write> OUT: array<f32>;

var<workgroup> wa: array<vec4<f32>, 256>;
var<workgroup> wb: array<vec4<f32>, 256>;
var<workgroup> wc: array<f32, 256>;
var<workgroup> wd: array<vec3<f32>, 256>;
var<workgroup> we: array<vec2<f32>, 256>;
var<workgroup> wf: array<vec2<f32>, 256>;   // (sum of m^2, largest m) of the sinks

fn fold(l: u32) {
  for (var s = 128u; s > 0u; s >>= 1u) {
    if (l < s) {
      wa[l] += wa[l + s];
      wb[l] += wb[l + s];
      wc[l] += wc[l + s];
      wd[l] += wd[l + s];
      we[l] += we[l + s];
      wf[l] = vec2<f32>(wf[l].x + wf[l + s].x, max(wf[l].y, wf[l + s].y));
    }
    workgroupBarrier();
  }
}

@compute @workgroup_size(256)
fn partial(@builtin(local_invocation_index) l: u32, @builtin(workgroup_id) wg: vec3<u32>) {
  var a = vec4<f32>(0.0);   // live, mass, px, py
  var b = vec4<f32>(0.0);   // pz, ke, lost, lost mass
  var c = 0.0;              // m phi / 2
  var e = vec3<f32>(0.0);   // m g
  var sk = vec2<f32>(0.0);  // sinks, their mass
  var sq = vec2<f32>(0.0);  // sinks' sum of m^2, largest m
  let n = part_count();
  for (var i = wg.x * 256u + l; i < n; i += RED_GROUPS * 256u) {
    let p = POS[i];
    let f = part_flags(i);
    if ((f & PF_DEAD) != 0u) {
      // (Removed by a tool: not lost.)
      if ((f & PF_GONE) == 0u) { b += vec4<f32>(0.0, 0.0, 1.0, p.w); }
      continue;
    }
    let v = VEL[i].xyz;
    let m = p.w;
    if ((f & (PF_SINK | PF_STAR)) != 0u) {
      sk += vec2<f32>(1.0, m);
      sq = vec2<f32>(sq.x + m * m, max(sq.y, m));
    }
    a += vec4<f32>(1.0, m, m * v.x, m * v.y);
    b += vec4<f32>(m * v.z, 0.5 * m * dot(v, v), 0.0, 0.0);
    if (m != 0.0 && PU.info.z != 0u) {
      c += 0.5 * m * self_phi(p.xyz);
      e += m * self_accel(p.xyz);
    }
  }
  wa[l] = a;
  wb[l] = b;
  wc[l] = c;
  wd[l] = e;
  we[l] = sk;
  wf[l] = sq;
  workgroupBarrier();
  fold(l);
  if (l == 0u) {
    let o = wg.x * SUMS;
    PARTS[o] = wa[0].x; PARTS[o + 1u] = wa[0].y; PARTS[o + 2u] = wa[0].z; PARTS[o + 3u] = wa[0].w;
    PARTS[o + 4u] = wb[0].x; PARTS[o + 5u] = wb[0].y; PARTS[o + 6u] = wb[0].z; PARTS[o + 7u] = wb[0].w;
    PARTS[o + 8u] = wc[0];
    PARTS[o + 9u] = wd[0].x; PARTS[o + 10u] = wd[0].y; PARTS[o + 11u] = wd[0].z;
    PARTS[o + 12u] = we[0].x; PARTS[o + 13u] = we[0].y;
    PARTS[o + 14u] = wf[0].x; PARTS[o + 15u] = wf[0].y;
  }
}

@compute @workgroup_size(256)
fn total(@builtin(local_invocation_index) l: u32) {
  let o = l * SUMS;
  wa[l] = vec4<f32>(PARTS[o], PARTS[o + 1u], PARTS[o + 2u], PARTS[o + 3u]);
  wb[l] = vec4<f32>(PARTS[o + 4u], PARTS[o + 5u], PARTS[o + 6u], PARTS[o + 7u]);
  wc[l] = PARTS[o + 8u];
  wd[l] = vec3<f32>(PARTS[o + 9u], PARTS[o + 10u], PARTS[o + 11u]);
  we[l] = vec2<f32>(PARTS[o + 12u], PARTS[o + 13u]);
  wf[l] = vec2<f32>(PARTS[o + 14u], PARTS[o + 15u]);
  workgroupBarrier();
  fold(l);
  if (l == 0u) {
    OUT[0] = wa[0].x; OUT[1] = wa[0].y; OUT[2] = wa[0].z; OUT[3] = wa[0].w;
    OUT[4] = wb[0].x; OUT[5] = wb[0].y; OUT[6] = wb[0].z; OUT[7] = wb[0].w;
    OUT[8] = wc[0];
    OUT[9] = wd[0].x; OUT[10] = wd[0].y; OUT[11] = wd[0].z;
    OUT[12] = we[0].x; OUT[13] = we[0].y;
    OUT[14] = wf[0].x; OUT[15] = wf[0].y;
    // The words after the sums: the head as it is (count, rates, lost, next id), for the readout.
    for (var k = 0u; k < 8u; k++) { OUT[SUMS + k] = bitcast<f32>(atomicLoad(&HEAD[k])); }
  }
}
