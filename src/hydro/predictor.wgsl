// Hancock predictor for one cell: advances its primitives half a step using its limited
// slopes, and records the two per-cell decisions the update needs. Returns
//   a = (rho, vx, vy, vz) at the half step
//   b = (p, scalar at the half step, shock flag, first-order flag)
// `mask` multiplies the slopes per axis; it is 1 except where a neighbor along that axis is
// unavailable (ghost cells at the edge of a block next to a coarser one).
// `lo` and `hi` are the potential differences from the lower neighbor to the cell and from the
// cell to the upper neighbor, for the well-balanced pressure slopes (hydro/q.wgsl): zero
// when that is off.
// Requires P, hydro/q.wgsl, and g_dx and g_dt set.
#include <frame>
// The implicit-pressure step (plans/incompressible.md 4.3): <psplit> sets PSPLIT. With it the
// half step is that of advection alone, the acoustic terms (the pressure gradient in the
// velocity, rho c^2 div v in the pressure) left to the solve, and the velocity takes the
// gradient of the last solve's pressure in their place: g_pgrad, the difference across the cell
// along each axis, set by the pass (hydro/predict.wgsl). Without that gradient the faces'
// velocities are off by half a step of the pressure force, first order in time (4.2.1).
// Time-centered (PSPLIT_CENTER, pressure/theta.wgsl): where the step resolves sound, the half
// step's pressure takes the compression too, weighted by 2 (1 - theta) with theta the cell's
// (1 where theta is 1/2, none where sound is not resolved). The advected energy flux then sees
// the pressure half way through the step: in the float64 prototype a smooth wave's error in the
// step fell from first order to second.
#include <psplit>
#include "pressure/theta.wgsl"
var<private> g_pgrad: vec3<f32>;
#include <refdev>
// A gas stored as its deviation from a reference (hydro/ref_on.wgsl): the reference density's
// difference across the cell along each axis, which the pass sets with g_qs (hydro/q.wgsl), the
// cell's reference density and pressure. The half step advects the reference's gradients too,
// and its gravity acts on the deviation of the density alone, the reference being balanced.
var<private> g_rds: vec3<f32> = vec3<f32>(0.0);
// And the references of its lower and upper neighbors along each axis, as (density, pressure),
// for the density reconstructed along the adiabat (hydro/q.wgsl g_ql, g_qr).
// (Components per axis, not arrays: a private array indexed at run time goes to local memory.)
var<private> g_rlo_rho: vec3<f32> = vec3<f32>(0.0);
var<private> g_rlo_p: vec3<f32> = vec3<f32>(0.0);
var<private> g_rhi_rho: vec3<f32> = vec3<f32>(0.0);
var<private> g_rhi_p: vec3<f32> = vec3<f32>(0.0);

// The half-step state `pr` of cell q moved toward first order by weight w: at w = 1 the cell as
// it is with no slopes, as the positivity check below makes it.
fn toward_first_order(q: Q, pr: Q, w: f32) -> Q {
  return Q(mix(pr.a, q.a, w), vec4<f32>(mix(pr.b.xy, q.b.xy, w), pr.b.z, max(pr.b.w, w)));
}

// Special relativity (docs/numerics.md section 29): the half step in conserved form,
// U - dt/(2 dx) sum_d [F_d(W + s_d/2) - F_d(W - s_d/2)] from the limited slopes s_d of the
// primitives (rho, u, p), then one recovery (hydro/sr.wgsl), started from the cell's own
// internal energy. No Jacobian, which in u couples every velocity component to the pressure. A
// half step whose recovery had to floor or limit the speed is first order. The passive scalar
// is advected along v = u / W.
//
// A cell and its mirror image must round alike, and the image swaps the two faces. WGSL lets a
// compiler fuse and reassociate (15.7.5), and Dawn compiles Metal shaders in relaxed math mode:
// two inlined copies of sr_flux need not compile alike, a product may be fused into the
// difference (fma(a, b, -c d)), and the three axes' differences may be regrouped across their
// faces ((a - b) + (c - d) as (a + c) - (b + d)). So both faces' fluxes come from one call site
// in a loop the compiler keeps (its bound is opaque), and the difference passes through opaque()
// on both sides (hydro/common.wgsl). Without these, the 2D blast (sr-blast-2d) lost its mirror
// symmetry by 5e-5 of the density by t = 0.15 (Chrome 159 on an Apple M4 Pro).
fn sr_half(q: Q, s: Q, n: vec3<f32>) -> SrFlux {
  var fp: SrFlux;
  var fm: SrFlux;
  for (var k = 0; k < select(2, 0, P.dims.x == 0u); k++) {
    let h = select(-0.5, 0.5, k == 0);
    // (On a metric each face state's flux takes the metric of its own face: the difference then
    // holds the metric's gradient, which the source balances. g_gr_x is the cell's center.)
    if (GR) { gr_at(g_gr_x + (h * g_dx) * n); }
    let f = sr_flux(q.a.x + h * s.a.x, q.a.yzw + h * s.a.yzw, q.b.x + h * s.b.x, n);
    if (k == 0) { fp = f; } else { fm = f; }
  }
  return SrFlux(
    opaque(opaque(fp.D) - opaque(fm.D)),
    opaque3(opaque3(fp.S) - opaque3(fm.S)),
    opaque(opaque(fp.tau) - opaque(fm.tau)),
  );
}
fn sr_scale(f: SrFlux, k: f32) -> SrFlux { return SrFlux(f.D * k, f.S * k, f.tau * k); }
// The entropy's difference across the cell along one axis, from the faces' density and pressure.
fn sr_dsigma(q: Q, s: Q) -> f32 {
  return sr_entropy(q.a.x + 0.5 * s.a.x, q.b.x + 0.5 * s.b.x) - sr_entropy(q.a.x - 0.5 * s.a.x, q.b.x - 0.5 * s.b.x);
}
fn sr_predictor(q: Q, sx: Q, sy: Q, sz: Q, shock: f32, fall: f32, big: f32) -> Q {
  let h = 0.5 * g_dt / g_dx;
  if (GR) { gr_at(g_gr_x); }
  let s0 = sr_state(q.a.x, q.a.yzw, q.b.x);
  // (A spherical run: each axis's difference over its own cell length, g_hr; 1 elsewhere.)
  let dx = sr_scale(sr_half(q, sx, vec3<f32>(1.0, 0.0, 0.0)), g_hr.x);
  let dy = sr_scale(sr_half(q, sy, vec3<f32>(0.0, 1.0, 0.0)), g_hr.y);
  let dz = sr_scale(sr_half(q, sz, vec3<f32>(0.0, 0.0, 1.0)), g_hr.z);
  var Dh = s0.D - h * (dx.D + dy.D + dz.D);
  var Sh = s0.S - h * (dx.S + dy.S + dz.S);
  var Th = s0.tau - h * (dx.tau + dy.tau + dz.tau);
  var v = q.a.yzw / sqrt(1.0 + dot3(q.a.yzw, q.a.yzw));
  // A metric: half a step of its momentum source (the energy has none unless the metric changes in time), and the coordinate
  // velocity for what the flow carries. The metric of the cell's center is here again after it.
  if (GR) {
    Sh += (0.5 * g_dt) * gr_source(g_gr_x, q.a.x, q.a.yzw, q.b.x, sr_gamma());
    Th += (0.5 * g_dt) * gr_source_e(g_gr_x, q.a.x, q.a.yzw, q.b.x, sr_gamma());
    v = gr_vcoord(q.a.yzw);
  }
  // A spherical run: the divergence's geometric terms, with k = dt/2 times the cell's average of
  // 1/r and ct = cot(theta). For a density q with flux G, (2 G_r + ct G_theta) / r; for the
  // momenta, also the curvature of S v: S_r loses S_theta v_theta + S_phi v_phi, S_theta gains
  // ct S_phi v_phi (the pressure's own terms are in the flux differences above).
  if (spherical()) {
    let k = 0.5 * g_dt / g_dx * g_sph_geo.x;
    let ct = g_sph_geo.y;
    let dg = 2.0 * v.x + ct * v.y;
    Dh -= k * s0.D * dg;
    Th -= k * (2.0 * (s0.S.x - s0.D * v.x) + ct * (s0.S.y - s0.D * v.y));
    Sh -= k * vec3<f32>(
      s0.S.x * dg - (s0.S.y * v.y + s0.S.z * v.z),
      s0.S.y * (dg + v.x) - ct * s0.S.z * v.z,
      s0.S.z * (dg + v.x + ct * v.y),
    );
  }
  // An axisymmetric (R, z) run, with (x, y, z) = (R, z, phi) and k = dt/2 over the cell's
  // radius: the divergence's F_R / R for each density, and for the momenta also the curvature
  // of S v: S_R loses S_phi v_phi, and S_phi (whose conserved form is R S_phi) gains its flux
  // a second time.
  if (g_cyl_r > 0.0) {
    let k = 0.5 * g_dt / (g_cyl_r * g_dx);
    Dh -= k * s0.D * v.x;
    // (On a metric the energy's radial flux is not S_R - D v_R: the flux function's, here.)
    var ft = s0.S.x - s0.D * v.x;
    if (GR) { ft = sr_flux(q.a.x, q.a.yzw, q.b.x, vec3<f32>(1.0, 0.0, 0.0)).tau; }
    Th -= k * ft;
    Sh -= k * vec3<f32>(s0.S.x * v.x - s0.S.z * v.z, s0.S.y * v.x, 2.0 * s0.S.z * v.x);
  }
  var r = sr_recover(Dh, Sh, Th, s0.e);
  // Stage 3: cold fast gas away from shocks takes its half step's pressure from the entropy,
  // carried half a step along v with its differences across the cell's faces.
  if (shock < 0.5 && sr_cold(r)) {
    let ds = vec3<f32>(sr_dsigma(q, sx), sr_dsigma(q, sy), sr_dsigma(q, sz)) * g_hr;
    let sig = max(sr_entropy(q.a.x, q.b.x) - h * dot3(v, ds), 0.0);
    r = sr_recover_entropy(Dh, Sh, sig, len3(r.u));
  }
  let a = vec4<f32>(r.rho, r.u);
  let b = vec2<f32>(r.p, q.b.y - h * dot3(v, vec3<f32>(sx.b.y, sy.b.y, sz.b.y)));
  // Positivity of the face states, as below; and a recovery that floored.
  if (r.floored || !(a.x + fall > 0.0 && b.x - 0.5 * big > 0.0)) {
    return Q(q.a, vec4<f32>(q.b.xy, shock, 1.0));
  }
  return Q(a, vec4<f32>(b, shock, 0.0));
}

fn predictor(q: Q, xm0: Q, xp0: Q, ym0: Q, yp0: Q, zm0: Q, zp0: Q, g: vec3<f32>, mask: vec3<f32>, lo: PhiSteps, hi: PhiSteps) -> Q {
  var dl = lo.seen;
  var dr = hi.seen;
  var m = array<Q, 3>(xm0, ym0, zm0);
  var p = array<Q, 3>(xp0, yp0, zp0);
  // Per axis, in one loop: compilers inline every call, so the edge differences (two limited
  // slopes each) written out for each axis were compiled three times over; this takes 5-15%
  // off the predict passes' compile time, for no change in step time. (The neighbors' loads
  // are left written out where they are made: in a loop they are issued one after another,
  // and passes bound by memory traffic were 3-10% slower.)
  // Face-to-face difference across the cell along each axis (the mean of its two edge
  // increments), which drives the half-step evolution; and for the positivity check below, the
  // density's largest fall from the cell to a face, and the larger pressure increment.
  // (The density is checked face by face, signed. Taken symmetrically, as the pressure is, a
  // face that rises steeply counted as one that falls as much: in a column at 0.6 cells per
  // scale height, the density along the adiabat puts the face below a cell at 2.0 times its
  // density, a twice-increment of 2.05, and every cell went first order, losing the balanced
  // pressure increments; the column, at rest within 1e-4 of the sound speed with the plain
  // density, rose at Mach 5. The pressure's increments are those of the balance, alike up and
  // down.)
  var s: array<Q, 3>;
  var big = 0.0;
  var fall = 0.0;
  for (var a = 0; a < 3; a++) {
    if (has_solids()) {
      // A solid neighbor is a wall: the cell sees its own image there.
      // (The potential is mirrored with it: no difference across the wall.)
      if (q_solid(m[a])) { m[a] = q_mirror(q, a); dl[a] = 0.0; }
      if (q_solid(p[a])) { p[a] = q_mirror(q, a); dr[a] = 0.0; }
    }
    if (REF_DEV) {
      g_ql = vec2<f32>(g_rlo_rho[a], g_rlo_p[a]);
      g_qr = vec2<f32>(g_rhi_rho[a], g_rhi_p[a]);
    }
    let u = edge_up(m[a], q, p[a], dl[a], dr[a], hi.face[a]);
    var sa = u;
    // (The positivity check takes the whole increments: the deviation's and the reference's.)
    var ru = vec2<f32>(0.0);
    var rd = vec2<f32>(0.0);
    if (REF_DEV) {
      ru = vec2<f32>(g_rds[a], -g_qs.x * hi.face[a]);
      rd = vec2<f32>(g_rds[a], -g_qs.x * lo.face[a]);
    }
    big = max(big, abs(u.b.x + ru.y));
    if (LIMITER_SYMMETRIC) {
      fall = min(fall, -0.5 * abs(u.a.x + ru.x));
    } else {
      let d = edge_dn(m[a], q, p[a], dl[a], dr[a], lo.face[a]);
      sa = Q(0.5 * (u.a + d.a), 0.5 * (u.b + d.b));
      big = max(big, abs(d.b.x + rd.y));
      fall = min(fall, min(0.5 * (u.a.x + ru.x), -0.5 * (d.a.x + rd.x)));
    }
    s[a] = Q(sa.a * mask[a], sa.b * mask[a]);
  }
  // A spherical run: per unit dx, its cells being g_hr[a] times shorter along each axis.
  // (Special relativity takes the slopes as they are, across the cell, for its face states,
  // and scales their flux differences instead: sr_predictor.)
  let su = s;
  if (spherical()) {
    for (var a = 0; a < 3; a++) { s[a] = Q(s[a].a * g_hr[a], s[a].b * g_hr[a]); }
  }
  let xm = m[0];
  let xp = p[0];
  let ym = m[1];
  let yp = p[1];
  let zm = m[2];
  let zp = p[2];
  let sx = s[0];
  let sy = s[1];
  let sz = s[2];

  // Shock detector: converging flow with a large relative pressure jump.
  let conv = (xp.a.y - xm.a.y) + (yp.a.z - ym.a.z) + (zp.a.w - zm.a.w);
  // Measured against hydrostatic balance (hydro/q.wgsl): a steep atmosphere at rest is not a
  // shock, however much its pressure changes across two cells. (hs is zero without gravity.)
  let hs = 0.5 * vec3<f32>(
    (xm.a.x + q.a.x) * dl.x + (q.a.x + xp.a.x) * dr.x,
    (ym.a.x + q.a.x) * dl.y + (q.a.x + yp.a.x) * dr.y,
    (zm.a.x + q.a.x) * dl.z + (q.a.x + zp.a.x) * dr.z,
  );
  // (A gas stored as its deviation from a reference: the jump in the deviation, against the
  // whole pressure, the cell's reference standing in for its neighbors'.)
  let pq = g_qs.y;
  var jump = max(
    abs(xp.b.x - xm.b.x + hs.x) / (min(xp.b.x, xm.b.x) + pq),
    max(abs(yp.b.x - ym.b.x + hs.y) / (min(yp.b.x, ym.b.x) + pq), abs(zp.b.x - zm.b.x + hs.z) / (min(zp.b.x, zm.b.x) + pq)),
  );
  // A pressure that takes both signs is no scale for its own jump: rho c^2 is.
  if (p_signed()) {
    jump = max(abs(xp.b.x - xm.b.x), max(abs(yp.b.x - ym.b.x), abs(zp.b.x - zm.b.x))) / (q.a.x * q.b.z * q.b.z);
  }
  let shock = select(0.0, 1.0, conv < 0.0 && jump > P.shock_thresh);
  if (SR) { return sr_predictor(q, su[0], su[1], su[2], shock, fall, big); }

  // Predictor in primitive form, plus half a gravity kick.
  let h = 0.5 * g_dt / g_dx;
  let rho = q.a.x + g_qs.x;
  let v = q.a.yzw;
  let cs = q.b.z;
  let dv = sx.a.y + sy.a.z + sz.a.w;
  var da = v.x * sx.a + v.y * sy.a + v.z * sz.a;
  var db = v.x * sx.b + v.y * sy.b + v.z * sz.b;
  // A gas stored as its deviation from a reference: the reference's own gradients are advected
  // too (its pressure's, along the balance, as the reconstruction has it).
  if (REF_DEV) {
    da.x += dot3(v, g_rds * mask);
    db.x -= g_qs.x * 0.5 * dot3(v, (hi.face + lo.face) * mask);
  }
  var gradp = vec3<f32>(sx.b.x, sy.b.x, sz.b.x);
  var acoustic = 1.0;
  if (PSPLIT) {
    if (PSPLIT_LAG) { gradp = g_pgrad; }
    acoustic = select(0.0, 2.0 * (1.0 - ps_theta(cs, g_dt, g_dx)), PSPLIT_CENTER);
  }
  // A non-inertial frame's velocity-dependent forces join the half kick (and, with comoving
  // coordinates, the expansion's cooling the half step's pressure).
  var gf = g;
  // (On the deviation of the density alone, for a gas stored as its deviation from a reference.)
  if (REF_DEV) { gf = g * (q.a.x / rho); }
  var dp = 0.0;
  if (FRAME_ON) {
    let fr = frame_predict(v, rho, q.b.x);
    gf += fr.xyz;
    dp = fr.w;
  }

  var a = vec4<f32>(
    rho - h * (da.x + rho * dv),
    v - h * (da.yzw + gradp / rho) + 0.5 * g_dt * gf,
  );
  // (A gas stored as its deviation: the density's deviation, half a step on.)
  if (REF_DEV) { a.x = q.a.x - h * (da.x + rho * dv); }
  var b = vec2<f32>(q.b.x - h * (db.x + acoustic * rho * cs * cs * dv), q.b.y - h * db.y);
  if (FRAME_ON) { b.x += 0.5 * g_dt * dp; }
  // An axisymmetric run: the geometric terms of the half step, at the cell's radius.
  if (g_cyl_r > 0.0) {
    let k = 0.5 * g_dt / (g_cyl_r * g_dx);
    a.x -= k * rho * v.x;
    a.y += k * v.z * v.z;
    a.w -= k * v.x * v.z;
    b.x -= k * rho * cs * cs * v.x;
  }

  // A spherical run: the geometric terms of the half step, at the cell's r and theta.
  if (spherical()) {
    let k = 0.5 * g_dt / g_dx * g_sph_geo.x;
    let ct = g_sph_geo.y;
    let dg = 2.0 * v.x + ct * v.y;
    a.x -= k * rho * dg;
    a.y += k * (v.y * v.y + v.z * v.z);
    a.z += k * (ct * v.z * v.z - v.x * v.y);
    a.w -= k * (v.x * v.z + ct * v.y * v.z);
    b.x -= k * rho * cs * cs * dg;
  }

  // Positivity: if any face state would be non-positive, this cell is first order this step
  // (unpredicted state, and the update zeroes its slopes).
  // (Of the whole density and pressure, for a gas stored as its deviation from a reference.)
  let rmin = a.x + g_qs.x + fall;
  let pmin = b.x + g_qs.y - 0.5 * big;
  var first_order = 0.0;
  if (!(rmin > 0.0 && (pmin > 0.0 || p_signed()))) {
    a = q.a;
    b = q.b.xy;
    first_order = 1.0;
  }
  return Q(a, vec4<f32>(b, shock, first_order));
}
