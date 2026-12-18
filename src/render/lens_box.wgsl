// The lens box of a lensed view (render/lens_box.ts; render/rays_box.wgsl reads it): the metric
// over the view's box as light's paths need it. Two passes.
//
// `values`: from a stored metric's three textures (gr/stored.ts: alpha - 1 and beta^i; the
// diagonal of gamma_ij - delta_ij; the rest of gamma_ij) at the cells of a uniform grid, each
// cell of the box the mean of STRIDE^3 of them (with MIRROR the grid is the octant above
// three planes of symmetry and the box holds its images too: a cell below a plane is its
// image above it, the shift's component along the axis and the metric's mixed components
// changing sign), to the same three with the metric inverted:
// alpha - 1 and beta^i; gamma^xx - 1, gamma^yy - 1, gamma^zz - 1; gamma^xy, gamma^xz, gamma^yz.
// (A metric on blocks writes these itself: gr/z4c_blocks_lens.wgsl.)
//
// `gradients`: from those to the one texture the rays sample, ten boxes stacked along z, a
// quantity each (in the order above), a texel its value and its gradient per cell by central
// differences (one-sided at the box's faces).
@group(0) @binding(0) var S0: texture_3d<f32>;
@group(0) @binding(1) var S1: texture_3d<f32>;
@group(0) @binding(2) var S2: texture_3d<f32>;
@group(0) @binding(3) var M0: texture_storage_3d<rgba32float, write>;
@group(0) @binding(4) var M1: texture_storage_3d<rgba32float, write>;
@group(0) @binding(5) var M2: texture_storage_3d<rgba32float, write>;
@group(0) @binding(6) var V0: texture_3d<f32>;
@group(0) @binding(7) var V1: texture_3d<f32>;
@group(0) @binding(8) var V2: texture_3d<f32>;
@group(0) @binding(9) var OUT: texture_storage_3d<rgba16float, write>;

override STRIDE: i32 = 1;
override MIRROR: bool = false;
// `gradients`: the quantities written are these many boxes along z into the texture (the
// second of two finer boxes: 10).
override OFFSET: i32 = 0;

@compute @workgroup_size(4, 4, 4)
fn values(@builtin(global_invocation_id) gid: vec3u) {
  let c = vec3i(gid);
  let n = vec3i(textureDimensions(M0));
  if (any(c >= n)) { return; }
  var a = vec4f(0.0);
  var d = vec3f(0.0);
  var o = vec3f(0.0);
  for (var k = 0; k < STRIDE; k++) {
    for (var j = 0; j < STRIDE; j++) {
      for (var i = 0; i < STRIDE; i++) {
        var s = c * STRIDE + vec3i(i, j, k);
        var sg = vec3f(1.0);
        if (MIRROR) {
          s -= vec3i(textureDimensions(S0));
          sg = select(vec3f(1.0), vec3f(-1.0), s < vec3i(0));
          s = select(s, -1 - s, s < vec3i(0));
        }
        let b = textureLoad(S0, s, 0);
        a += vec4f(b.x, b.yzw * sg);
        d += textureLoad(S1, s, 0).xyz;
        o += textureLoad(S2, s, 0).xyz * vec3f(sg.x * sg.y, sg.x * sg.z, sg.y * sg.z);
      }
    }
  }
  let w = 1.0 / f32(STRIDE * STRIDE * STRIDE);
  a *= w;
  d = 1.0 + d * w;
  o *= w;
  // The inverse of (d.x o.x o.y | o.x d.y o.z | o.y o.z d.z), by its cofactors.
  let cxx = d.y * d.z - o.z * o.z;
  let cxy = o.y * o.z - o.x * d.z;
  let cxz = o.x * o.z - o.y * d.y;
  let cyy = d.x * d.z - o.y * o.y;
  let cyz = o.x * o.y - d.x * o.z;
  let czz = d.x * d.y - o.x * o.x;
  let det = d.x * cxx + o.x * cxy + o.y * cxz;
  let i = 1.0 / max(det, 1.0e-20);
  textureStore(M0, c, a);
  textureStore(M1, c, vec4f(cxx * i - 1.0, cyy * i - 1.0, czz * i - 1.0, 0.0));
  textureStore(M2, c, vec4f(cxy * i, cxz * i, cyz * i, 0.0));
}

// Quantity q at cell c (held inside the box).
fn lens_value(q: i32, c: vec3i, n: vec3i) -> f32 {
  let s = clamp(c, vec3i(0), n - 1);
  if (q < 4) {
    let v = textureLoad(V0, s, 0);
    return select(select(v.x, v.y, q == 1), select(v.z, v.w, q == 3), q >= 2);
  }
  if (q < 7) {
    let v = textureLoad(V1, s, 0);
    return select(select(v.x, v.y, q == 5), v.z, q == 6);
  }
  let v = textureLoad(V2, s, 0);
  return select(select(v.x, v.y, q == 8), v.z, q == 9);
}

@compute @workgroup_size(4, 4, 4)
fn gradients(@builtin(global_invocation_id) gid: vec3u) {
  let n = vec3i(textureDimensions(V0));
  let t = vec3i(gid);
  if (any(t.xy >= n.xy) || t.z >= 10 * n.z) { return; }
  let q = t.z / n.z;
  let c = vec3i(t.xy, t.z - q * n.z);
  // (Between cells held inside the box: one cell apart at a face, two elsewhere.)
  let span = vec3f(min(c + 1, n - 1) - max(c - 1, vec3i(0)));
  let g = vec3f(
    lens_value(q, c + vec3i(1, 0, 0), n) - lens_value(q, c - vec3i(1, 0, 0), n),
    lens_value(q, c + vec3i(0, 1, 0), n) - lens_value(q, c - vec3i(0, 1, 0), n),
    lens_value(q, c + vec3i(0, 0, 1), n) - lens_value(q, c - vec3i(0, 0, 1), n),
  ) / max(span, vec3f(1.0));
  textureStore(OUT, t + vec3i(0, 0, OFFSET * n.z), vec4f(lens_value(q, c, n), g));
}
