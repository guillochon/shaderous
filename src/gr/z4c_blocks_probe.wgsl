// An evolving metric on refined blocks: the six textures bound (16^3 texels a leaf) at given
// points, for the CPU (a hole's shift, the wave on a sphere). At each point the finest leaf
// over it is found and its cells interpolated by a cubic along each axis, through the four
// cells nearest the point that lie inside the leaf: no ghost cells are needed, so the
// textures may hold anything defined on the leaves, whatever its parity in a mirror.
#include "gr/z4c_blocks.wgsl"

// A point (x, y, z) and the deepest level of the mesh.
@group(0) @binding(9) var<storage, read> POINTS: array<vec4f>;
// Six vec4 a point.
@group(0) @binding(10) var<storage, read_write> PROBED: array<vec4f>;

// The cubic through cells i0 .. i0 + 3 at x (in cells, a cell's center at its index + 0.5).
fn probe_weights(x: f32, i0: i32) -> vec4f {
  let s = x - 0.5 - f32(i0);
  return vec4f(
    -(s - 1.0) * (s - 2.0) * (s - 3.0) / 6.0,
    s * (s - 2.0) * (s - 3.0) / 2.0,
    -s * (s - 1.0) * (s - 3.0) / 2.0,
    s * (s - 1.0) * (s - 2.0) / 6.0,
  );
}

@compute @workgroup_size(64)
fn main(@builtin(global_invocation_id) gid: vec3u) {
  let i = gid.x;
  if (i >= arrayLength(&POINTS)) { return; }
  let p = POINTS[i];
  let deep = i32(p.w);
  let nb = ZP.root << vec3u(u32(deep));
  // The block of the deepest level over the point, and from it the leaf.
  let b = clamp(vec3i(floor((p.xyz - ZP.origin) / (mb_dx(deep) * f32(BS)))), vec3i(0), nb - 1);
  let f = mb_find(deep, b);
  var sum = mb_zero();
  if (f.x < 0) {
    let slot = -1 - f.x;
    let leaf = LEAF[slot];
    let x = (p.xyz - ZP.origin) / mb_dx(leaf.x) - vec3f(leaf.yzw * BS);
    let i0 = clamp(vec3i(floor(x - 0.5)) - 1, vec3i(0), vec3i(BS - 4));
    let wx = probe_weights(x.x, i0.x);
    let wy = probe_weights(x.y, i0.y);
    let wz = probe_weights(x.z, i0.z);
    for (var c = 0; c < 4; c++) {
      for (var b2 = 0; b2 < 4; b2++) {
        for (var a = 0; a < 4; a++) {
          sum = mb_add(sum, mb_scale(mb_direct(slot, i0 + vec3i(a, b2, c)), wx[a] * wy[b2] * wz[c]));
        }
      }
    }
  }
  PROBED[6u * i] = sum.t0;
  PROBED[6u * i + 1u] = sum.t1;
  PROBED[6u * i + 2u] = sum.t2;
  PROBED[6u * i + 3u] = sum.t3;
  PROBED[6u * i + 4u] = sum.t4;
  PROBED[6u * i + 5u] = sum.t5;
}
