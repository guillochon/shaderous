// The vorticity (about the vertical) and divergence of a cell's layer. Requires U and CELL.
fn curl_div(c: u32, q: u32) -> vec2<f32> {
  let v = U[q].yzw / U[q].x;
  var sx = vec3<f32>(0.0);
  var sy = vec3<f32>(0.0);
  var sz = vec3<f32>(0.0);
  for (var k = 0u; k < 6u; k++) {
    let n = CELL[c].nbr[k];
    if (n == NONE) { continue; }
    let u = U[q - c + n];
    let d = u.yzw / u.x - v;
    sx += CELL[c].grad[3u * k] * d;
    sy += CELL[c].grad[3u * k + 1u] * d;
    sz += CELL[c].grad[3u * k + 2u] * d;
  }
  let curl = vec3<f32>(sy.z - sz.y, sz.x - sx.z, sx.y - sy.x);
  return vec2<f32>(dot(curl, CELL[c].geom.xyz), sx.x + sy.y + sz.z) / A.radius;
}
