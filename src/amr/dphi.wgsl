// For the well-balanced pressure reconstruction (hydro/q.wgsl): the potential difference
// between the adjacent cells l + k e and l + (k + 1) e of block `slot` along an axis, as
// (seen, face), from the field atlas (which holds the potential on two ghost layers) plus the
// uniform field, which is exact. `seen` is what the deviations from balance are measured
// against: beyond a face of the domain the potential is that of the cell the state there is
// taken from, like the state itself. `face` is what takes the pressure from a cell's center
// to its face: the same, except across a reflecting face of the domain, where it is the true
// difference (the atlas's ghost cells there continue the potential in a straight line).
fn dphi_blk(slot: i32, l: vec3<i32>, axis: i32, k: i32) -> vec2<f32> {
  let ra = l[axis] + k;
  let ia = row_src(slot, axis, ra);
  let ib = row_src(slot, axis, ra + 1);
  let o = blk_origin(slot);
  var a = l;
  var b = l;
  a[axis] = ia;
  b[axis] = ib;
  var seen = -P.gext[axis] * f32(ib - ia) * g_dx;
  if (P.grav_on != 0u) { seen += textureLoad(G, atl(o, b), 0).w - textureLoad(G, atl(o, a), 0).w; }
  var e = vec3<f32>(0.0);
  e[axis] = g_dx;
  seen += ext_dphi(blk_pos(slot, a), e * f32(ib - ia), 0.0);
  var face = seen;
  // (A plane of mirror symmetry is no wall: the cell beyond it is the image, as for the state.)
  let wall = (ra == -1 && bt(slot, 6u + u32(2 * axis)) == -3 && !sym_lo(axis)) || (ra == BS - 1 && bt(slot, 7u + u32(2 * axis)) == -3);
  if (wall) {
    a[axis] = ra;
    b[axis] = ra + 1;
    face = -P.gext[axis] * g_dx;
    if (P.grav_on != 0u) { face += textureLoad(G, atl(o, b), 0).w - textureLoad(G, atl(o, a), 0).w; }
    face += ext_dphi(blk_pos(slot, a), e, 0.0);
  }
  return vec2<f32>(seen, face);
}
