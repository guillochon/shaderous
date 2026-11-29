// A galaxy's static potential (plans/hybrid-particles.md G4; src/gravity/galaxy.ts is the float64
// mirror): a logarithmic dark halo, a Miyamoto-Nagai stellar disk and a Hernquist bulge, about the
// box's center, in the plane z = 0. Added to the point masses' pull by gravity/ext.wgsl, with the
// same three forms: the acceleration, the potential's difference between two nearby points, and
// the potential. P.gal:
//   [0] (v0^2, Rc^2, 1 / q^2, 1 if there is a galaxy)   halo: Phi = v0^2 / 2 ln(Rc^2 + R^2 + z^2 / q^2)
//   [1] (G M, a, b, the spiral's scale height zs)        disk: Phi = -G M / sqrt(R^2 + (a + sqrt(z^2 + b^2))^2)
//   [2] (G M, a, the spiral's ramp time, its inner radius) bulge: Phi = -G M / (r + a)
//   [3] (A0, m, cot i, t)                                the spiral (A0 = 0: none), and the run's time,
//                                                        copied in from the clock after every step
// The spiral (Roberts 1969's logarithmic arms) is static: the run is in the frame turning with its
// pattern (physics.rotation), where m arms of pitch angle i are
//   Phi_sp = f(t) A0 T(R) S(z) cos(m (phi - cot i ln R)),  T = R^2 / (R^2 + Rin^2),  S = 1 / cosh(z / zs),
// whose radial pull at the arms is A0 m cot i T / R: A0 = eps vc(r0)^2 tan i / m makes it eps of a
// flat curve's (src/gravity/galaxy.ts packGalaxy). f ramps from 0 to 1 over the ramp time (a smooth
// step), so that the gas is not shocked by arms appearing at once. Its difference is the plain
// one: it is a few percent of the potential, whose float32 rounding is far below its own changes.
// The difference is formed without subtracting two large numbers: between neighboring cells it is
// a thousandth of the potential, and float32's rounding of each would be a tenth of it. Each
// component's is a difference of a quadratic form q, computed from the displacement itself:
//   halo   v0^2 atanh(u), u = (q1 - q0) / (q1 + q0), q = Rc^2 + R^2 + z^2 / q^2
//   disk   G M (q1 - q0) / (r0 r1 (r0 + r1)), q = R^2 + (a + s)^2, s = sqrt(z^2 + b^2) (a Plummer
//          potential in q: gravity/bh.wgsl's form), with s1 - s0 = (z1^2 - z0^2) / (s1 + s0)
//   bulge  G M (r1 - r0) / ((r0 + a)(r1 + a)), r1 - r0 = (q1 - q0) / (r0 + r1), q = r^2
// Requires P.

fn gal_on() -> bool {
  return P.gal[0].w != 0.0;
}

// The spiral's strength now: A0 times the ramp's smooth step.
fn gal_sp_amp() -> f32 {
  let a = P.gal[3].x;
  if (a == 0.0) { return 0.0; }
  let tr = P.gal[2].z;
  if (!(tr > 0.0)) { return a; }
  let s = clamp(P.gal[3].w / tr, 0.0, 1.0);
  return a * s * s * (3.0 - 2.0 * s);
}

// The spiral's potential at x.
fn gal_sp_phi(x: vec3<f32>) -> f32 {
  let a = gal_sp_amp();
  if (a == 0.0) { return 0.0; }
  let R2 = x.x * x.x + x.y * x.y;
  if (R2 <= 0.0) { return 0.0; }
  let rin2 = P.gal[2].w * P.gal[2].w;
  let psi = P.gal[3].y * (atan2(x.y, x.x) - 0.5 * P.gal[3].z * log(R2));
  let zs = P.gal[1].w;
  let S = select(1.0, 1.0 / cosh(x.z / zs), zs > 0.0);
  return a * R2 / (R2 + rin2) * S * cos(psi);
}

// Its pull at x: minus the gradient, in cylindrical parts turned into Cartesian.
fn gal_sp_accel(x: vec3<f32>) -> vec3<f32> {
  let a = gal_sp_amp();
  if (a == 0.0) { return vec3<f32>(0.0); }
  let R2 = x.x * x.x + x.y * x.y;
  if (R2 <= 0.0) { return vec3<f32>(0.0); }
  let R = sqrt(R2);
  let rin2 = P.gal[2].w * P.gal[2].w;
  let m = P.gal[3].y;
  let k = P.gal[3].z;
  let psi = m * (atan2(x.y, x.x) - k * log(R));
  let zs = P.gal[1].w;
  var S = 1.0;
  var dS = 0.0;
  if (zs > 0.0) {
    let ch = cosh(x.z / zs);
    S = 1.0 / ch;
    dS = -tanh(x.z / zs) / (zs * ch);
  }
  let T = R2 / (R2 + rin2);
  let dT = 2.0 * R * rin2 / ((R2 + rin2) * (R2 + rin2));
  let c = cos(psi);
  let s = sin(psi);
  // dPhi/dR, (1/R) dPhi/dphi, dPhi/dz
  let dR = a * S * (dT * c + T * s * m * k / R);
  let dp = -a * S * T * m * s / R;
  let dz = a * T * c * dS;
  let cx = x.x / R;
  let sy = x.y / R;
  return -vec3<f32>(dR * cx - dp * sy, dR * sy + dp * cx, dz);
}

// The pull of the three at x (from the box's center), and the spiral's.
fn gal_accel(x: vec3<f32>) -> vec3<f32> {
  var g = gal_sp_accel(x);
  let h = P.gal[0];
  if (h.x > 0.0) {
    let q = h.y + x.x * x.x + x.y * x.y + x.z * x.z * h.z;
    g -= h.x * vec3<f32>(x.x, x.y, x.z * h.z) / q;
  }
  let d = P.gal[1];
  if (d.x > 0.0) {
    let s = sqrt(x.z * x.z + d.z * d.z);
    let w = d.y + s;
    let q = x.x * x.x + x.y * x.y + w * w;
    g -= d.x * vec3<f32>(x.x, x.y, x.z * w / s) / (q * sqrt(q));
  }
  let b = P.gal[2];
  if (b.x > 0.0) {
    let r = length(x);
    if (r > 0.0) { g -= b.x * x / (r * (r + b.y) * (r + b.y)); }
  }
  return g;
}

// Phi(x + dx) - Phi(x).
fn gal_dphi(x: vec3<f32>, dx: vec3<f32>) -> f32 {
  let y = x + dx;
  var s = select(0.0, gal_sp_phi(y) - gal_sp_phi(x), P.gal[3].x != 0.0);
  // R^2 and z^2 differences from the displacement: (x + d)^2 - x^2 = d (2 x + d).
  let dR2 = dx.x * (2.0 * x.x + dx.x) + dx.y * (2.0 * x.y + dx.y);
  let dz2 = dx.z * (2.0 * x.z + dx.z);
  let h = P.gal[0];
  if (h.x > 0.0) {
    let q0 = h.y + x.x * x.x + x.y * x.y + x.z * x.z * h.z;
    let dq = dR2 + dz2 * h.z;
    let u = dq / (2.0 * q0 + dq);
    // atanh(u): its series where u is small (neighboring cells), else the logarithm.
    var at: f32;
    if (abs(u) < 0.05) {
      let u2 = u * u;
      at = u * (1.0 + u2 * (1.0 / 3.0 + u2 * (0.2 + u2 / 7.0)));
    } else {
      at = 0.5 * log((1.0 + u) / (1.0 - u));
    }
    s += h.x * at;
  }
  let d = P.gal[1];
  if (d.x > 0.0) {
    let s0 = sqrt(x.z * x.z + d.z * d.z);
    let s1 = sqrt(y.z * y.z + d.z * d.z);
    let ds = dz2 / (s0 + s1);
    let w0 = d.y + s0;
    let w1 = d.y + s1;
    let q0 = x.x * x.x + x.y * x.y + w0 * w0;
    let q1 = y.x * y.x + y.y * y.y + w1 * w1;
    let dq = dR2 + ds * (w0 + w1);
    let r0 = sqrt(q0);
    let r1 = sqrt(q1);
    s += d.x * dq / (r0 * r1 * (r0 + r1));
  }
  let b = P.gal[2];
  if (b.x > 0.0) {
    let r0 = length(x);
    let r1 = length(y);
    let dq = dR2 + dz2;
    let dr = select(r1 - r0, dq / (r0 + r1), r0 + r1 > 0.0);
    s += b.x * dr / ((r0 + b.y) * (r1 + b.y));
  }
  return s;
}

// Phi(x), for the display and the potential energy.
fn gal_phi(x: vec3<f32>) -> f32 {
  var phi = gal_sp_phi(x);
  let h = P.gal[0];
  if (h.x > 0.0) { phi += 0.5 * h.x * log(h.y + x.x * x.x + x.y * x.y + x.z * x.z * h.z); }
  let d = P.gal[1];
  if (d.x > 0.0) {
    let w = d.y + sqrt(x.z * x.z + d.z * d.z);
    phi -= d.x / sqrt(x.x * x.x + x.y * x.y + w * w);
  }
  let b = P.gal[2];
  if (b.x > 0.0) { phi -= b.x / (length(x) + b.y); }
  return phi;
}

// The pull as the centered difference of the potential over a cell of size h, for the
// well-balanced reconstruction (gravity/ext.wgsl ext_accel_wb has why).
fn gal_accel_wb(x: vec3<f32>, h: f32) -> vec3<f32> {
  var g = vec3<f32>(0.0);
  for (var a = 0; a < 3; a++) {
    var e = vec3<f32>(0.0);
    e[a] = 0.5 * h;
    g[a] = -(gal_dphi(x - e, 2.0 * e)) / h;
  }
  return g;
}
