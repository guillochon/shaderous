// General relativity on refined blocks (gr/metric.wgsl; docs/numerics.md section 31): a pass
// names the block whose cells it addresses, and the metric's position of a texel,
// gr_cell_x(c), is then that of the block's lattice, ghosts included.
// Requires amr/grid.wgsl and the relativity slot.

// The place of cell l of block `slot`, from the hole.
fn gr_blk_x0(slot: i32, l: vec3<i32>) -> vec3<f32> {
  var x = blk_pos(slot, l) - P.org.xyz - GR_X0;
  if (is2d()) { x.z = 0.0; }
  if (is1d()) { x.y = 0.0; }
  return x;
}

// From here on the pass's texels are those of block `slot`, whose cell l is texel `t0 + l`.
fn gr_block_at(slot: i32, t0: vec3<i32>) {
  if (!GR) { return; }
  g_gr_h = blk_dx(slot);
  g_gr_o = gr_blk_x0(slot, vec3<i32>(0)) - (vec3<f32>(t0) + 0.5) * g_gr_h;
  // (A run in fewer than three dimensions lies in the hole's plane.)
  g_gr_axes = vec3<f32>(1.0, select(1.0, 0.0, is1d()), select(1.0, 0.0, is2d() || is1d()));
  g_gr_blk = true;
  // (A stored metric: the block's cells and their ghost layers, which a stencil stays within.)
  if (GR_STORED) {
    g_st_lo = t0 - vec3<i32>(NGH);
    g_st_n = vec3<i32>(PADW);
  }
}
// (The state's atlas: amr/grid.wgsl atl.)
fn gr_block(slot: i32) { gr_block_at(slot, atl(blk_origin(slot), vec3<i32>(0))); }

// The place of cell l of block `slot`, from the hole. With a stored metric this names the
// block too: its fields are read from the block's own texels of the state's atlas, and a pass
// that goes by places alone would not find them.
fn gr_blk_x(slot: i32, l: vec3<i32>) -> vec3<f32> {
  if (GR_STORED) { gr_block(slot); }
  return gr_blk_x0(slot, l);
}
