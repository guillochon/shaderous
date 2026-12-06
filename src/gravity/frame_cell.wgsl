// What one cell contributes to the sums a rotating frame that follows a binary keeps its axis by
// (gravity/bh_kick.wgsl follow_binary, src/sim.ts FRAME_SUMS): of gas denser than the frame's
// threshold (Masses.track2.z), its mass m and
//   0 m   1 m x   2 m y   3 m x^2   4 m y^2   5 m x y   6 m v_x   7 m v_y
//   8 m x v_x   9 m y v_y   10 m (x v_y + y v_x)
// in the orbital plane (x, y relative to the box center, velocities in the frame), and across it
//   11 m z   12 m v_z
// for holding the center of mass, and, for the orbit's Omega while the start-up damping holds
// the stars (bh_kick.wgsl balance_omega2), on each side of the line through the origin across
// the binary's axis (Masses.track2.xy: cos and sin of twice its angle), the mass, its first
// moments and self-gravity's force on it (g, per unit mass) in the orbital plane:
//   13 m   14 m x   15 m y   16 m g_x   17 m g_y     (the side the axis points to)
//   18 m   19 m x   20 m y   21 m g_x   22 m g_y     (the other)
// Requires gravity/bh.wgsl, a binding BH: Masses, and Red (gpu/reduce.wgsl) with 23 channels.
fn frame_cell(u1: vec4<f32>, vol: f32, x: vec3<f32>, g: vec3<f32>) -> Red {
  var r = red_identity();
  if (!(u1.x > BH.track2.z)) { return r; }
  let m = u1.x * vol;
  let p = u1.yz * vol;
  r[0] = m;
  r[1] = m * x.x;
  r[2] = m * x.y;
  r[3] = m * x.x * x.x;
  r[4] = m * x.y * x.y;
  r[5] = m * x.x * x.y;
  r[6] = p.x;
  r[7] = p.y;
  r[8] = x.x * p.x;
  r[9] = x.y * p.y;
  r[10] = x.x * p.y + x.y * p.x;
  r[11] = m * x.z;
  r[12] = u1.w * vol;
  // The axis (before the first step has taken it, along x, where the stars are placed).
  let q = BH.track2.xy;
  var ax = vec2<f32>(1.0, 0.0);
  if (dot(q, q) > 0.0) {
    let psi = 0.5 * atan2(q.y, q.x);
    ax = vec2<f32>(cos(psi), sin(psi));
  }
  let o = select(18, 13, dot(x.xy, ax) >= 0.0);
  r[o] = m;
  r[o + 1] = m * x.x;
  r[o + 2] = m * x.y;
  r[o + 3] = m * g.x;
  r[o + 4] = m * g.y;
  return r;
}
