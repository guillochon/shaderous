// The vorticity (about the vertical) and divergence of a cell, from the fitted slopes. Requires U,
// NBR, GRAD and GEOM.
fn curl_div(c: u32) -> vec2<f32> {
  let u = U[c];
  let v = u.yzw / u.x;
  var sx = vec3<f32>(0.0);
  var sy = vec3<f32>(0.0);
  var sz = vec3<f32>(0.0);
  for (var k = 0u; k < 6u; k++) {
    let b = NBR[6u * c + k];
    if (b == NONE) { continue; }
    let d = U[b].yzw / U[b].x - v;
    let i = 18u * c + 3u * k;
    sx += GRAD[i] * d;
    sy += GRAD[i + 1u] * d;
    sz += GRAD[i + 2u] * d;
  }
  let curl = vec3<f32>(sy.z - sz.y, sz.x - sx.z, sx.y - sy.x);
  return vec2<f32>(dot(curl, GEOM[c].xyz), sx.x + sy.y + sz.z) / G.radius;
}
