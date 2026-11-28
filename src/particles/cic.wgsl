// Cloud-in-cell weights on the uniform grid: a particle at x is a cube of one cell's side, shared
// among the (up to) eight cell centers around it by trilinear weights. Corner k (0 to 7 in 3D,
// 0 to 3 in 2D) is offset (k & 1, k >> 1 & 1, k >> 2 & 1) from the base cell. The corners are
// worked out from k, not held in arrays: a function's array indexed at run time goes to local
// memory, which is slow everywhere and reset the driver under Firefox.
// Along a periodic axis the cells wrap around; along any other the cells past the edge are the
// edge's own. Requires P.

struct Cloud {
  base: vec3<i32>,   // the cell whose center is just below the point along every axis
  f: vec3<f32>,      // how far the point is from that center toward the next, in cells
  count: u32,        // corners: 8 in 3D, 4 in 2D
}

fn cic_cloud(x: vec3<f32>) -> Cloud {
  let s = (x - P.org.xyz) / P.dx - 0.5;
  let b = floor(s);
  var cl: Cloud;
  cl.base = vec3<i32>(b);
  cl.f = s - b;
  cl.count = 8u;
  if (P.dims.z == 1u) {
    cl.base.z = 0;
    cl.f.z = 0.0;
    cl.count = 4u;
  }
  return cl;
}

fn cic_cell(cl: Cloud, k: u32) -> vec3<i32> {
  var c = cl.base + vec3<i32>(i32(k & 1u), i32((k >> 1u) & 1u), i32((k >> 2u) & 1u));
  let n = vec3<i32>(P.dims.xyz);
  for (var a = 0; a < 3; a++) {
    if (P.bc_lo[a] == 0u) { c[a] = (c[a] + n[a]) % n[a]; }
    else { c[a] = clamp(c[a], 0, n[a] - 1); }
  }
  return c;
}

fn cic_weight(cl: Cloud, k: u32) -> f32 {
  let wx = select(1.0 - cl.f.x, cl.f.x, (k & 1u) != 0u);
  let wy = select(1.0 - cl.f.y, cl.f.y, (k & 2u) != 0u);
  let wz = select(1.0 - cl.f.z, cl.f.z, (k & 4u) != 0u);
  return wx * wy * wz;
}
