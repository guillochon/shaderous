// With a magnetic field on the block grid: the field's energy B^2 / 2 of leaf cell l of block
// `slot`, from its faces (every face a leaf cell needs is the block's own: mhd/amr_diagnostics.wgsl),
// for the radiation's commit (amr/rad_commit.wgsl; radiation/field_on.wgsl has why). Requires P
// and amr/grid.wgsl.
@group(0) @binding(9) var BF: texture_3d<f32>;
fn rad_eb(c: vec3<i32>) -> f32 {
  return 0.0;
}
fn rad_eb_blk(slot: i32, l: vec3<i32>) -> f32 {
  let o = blk_origin(slot);
  let lo = textureLoad(BF, atl(o, l), 0).xyz;
  var hi = lo;
  for (var a = 0; a < 3; a++) {
    if (a == 2 && is2d()) { break; }
    var e = vec3<i32>(0);
    e[a] = 1;
    hi[a] = textureLoad(BF, atl(o, l + e), 0)[a];
  }
  let B = 0.5 * (lo + hi);
  return 0.5 * dot(B, B);
}
