// Diagnostics reduction source. Channel order must match DIAG in src/sim.ts.
#include "hydro/common.wgsl"
#include <eos>
#include "gravity/rot.wgsl"
#include "hydro/cut_flags.wgsl"
#include <refdev>

@group(0) @binding(1) var U1: texture_3d<f32>;
@group(0) @binding(2) var U2: texture_3d<f32>;
@group(0) @binding(3) var PHI: texture_3d<f32>;
@group(0) @binding(4) var HEAT: texture_3d<f32>;   // burning's heating rate over the last step (one texel of 0 without)

fn red_cell(c: vec3<i32>) -> Red {
  var u1 = textureLoad(U1, c, 0);
  var u2 = textureLoad(U2, c, 0);
  if (u2.w > 0.5) { return red_identity(); }   // solid: no gas
  // A gas stored as its deviation from a reference (hydro/ref_on.wgsl): the whole state.
  if (REF_DEV) {
    let r = ref_at(c);
    u1.x += r.x;
    u2 = vec4<f32>(u2.x + r.z, u2.y + r.z, u2.zw);
  }
  comp_use(comp_tex(c));
  // (An axisymmetric run's cell is a ring: its true volume, 2 pi R dx^2, so masses are true ones.)
  var dv = select(P.geom.x, 6.2831853 * (f32(c.x) + 0.5) * P.dx * P.dx * P.dx, cylindrical());
  // (A 1D axisymmetric run's ring is per unit length, as its mass: docs/numerics.md section 30.)
  if (cylindrical() && P.dims.y == 1u) { dv /= P.dx; }
  // (A spherical run's cell is a ring too, of volume 2 pi dr^3/3 dcos(theta): sph_volume.)
  if (spherical()) { dv = sph_volume(c.x, c.y); }
  // A partly filled cell holds gas in its share of the volume (hydro/cut.ts).
  if (CUT) { dv *= cut_at(c).x; }
  let rho = max(u1.x, P.rho_floor);
  let v = u1.yzw / rho;
  let eint = u2.y;
  let p = max(eos_pressure(rho, eint), P.p_floor);
  let cs = eos_sound_speed(rho, p);
  let speed = length(v);
  let T = eos_temperature(rho, eint);
  let s = u2.z / rho;

  var egrav = 0.0;
  var jeans = 0.0;
  if (has_potential()) {
    let phi = textureLoad(PHI, c, 0).x;
    // Periodic potentials are defined up to a constant; weighting by (rho - mean) removes it.
    let w = select(rho, rho - P.rho_mean, P.grav_bc == 0u);
    egrav = 0.5 * w * phi * dv;
    // Truelove: Jeans length under 4 cells.
    let lj = cs * sqrt(3.14159265 / (P.G * rho)) * jeans_comoving();
    jeans = select(0.0, 1.0, lj < 4.0 * P.dx);
  }
  // Potential energy in the uniform external field, measured from the box center. A 2D run
  // lies in the plane z = 0 (as gravity/bh.wgsl's cell_pos).
  let xb = (vec3<f32>(c) + 0.5) * P.dx + P.org.xyz;
  var x = select(xb, vec3<f32>(xb.xy, 0.0), P.dims.z == 1u);
  // A spherical run: positions and momenta in (R, z, phi), as an axisymmetric run has them.
  var mom = u1.yzw;
  if (spherical()) {
    let g = sph_cell(c.x, c.y);
    let ct = cos(P.sph.w + (f32(c.y) + 0.5) * P.sph.z);
    x = g.r * P.dx * vec3<f32>(g.st, ct, 0.0);
    mom = vec3<f32>(u1.y * g.st + u1.z * ct, u1.y * ct - u1.z * g.st, u1.w);
    // 3D (docs/numerics.md): Cartesian, phi from -pi/2; the (r, theta, phi) basis turned.
    if (P.dims.z > 1u) {
      let ph = -1.5707963 + (f32(c.z) + 0.5) * 3.14159265 / f32(P.dims.z);
      let cp = cos(ph);
      let sp = sin(ph);
      x = g.r * P.dx * vec3<f32>(g.st * cp, g.st * sp, ct);
      let mR = u1.y * g.st + u1.z * ct;
      mom = vec3<f32>(mR * cp - u1.w * sp, mR * sp + u1.w * cp, u1.y * ct - u1.z * g.st);
    }
  }
  egrav -= rho * dot(P.gext.xyz, x) * dv;
  // A rotating frame's centrifugal potential: the total energy is then the Jacobi integral,
  // which is what the frame conserves.
  if (P.rot.w != 0.0) { egrav += rho * rot_phi(x) * dv; }
  let floored = select(0.0, 1.0, u1.x <= P.rho_floor * 1.0001 || p <= P.p_floor * 1.0001);

  var r0: Red;
  r0[0] = rho * dv;
  r0[1] = mom.x * dv;
  r0[2] = mom.y * dv;
  r0[3] = mom.z * dv;
  r0[4] = 0.5 * rho * dot(v, v) * dv;
  // Internal energy as the total holds it, E - KE (the same as e_int wherever the two are
  // synchronized; where an equation of state keeps E apart from e_int, the total is E).
  r0[5] = (u2.x - 0.5 * rho * dot(v, v)) * dv;
  r0[6] = egrav;
  r0[7] = speed / cs;
  r0[8] = floored;
  r0[9] = jeans;
  r0[10] = rho;
  r0[11] = rho;
  r0[12] = T;
  r0[13] = T;
  r0[14] = s;
  r0[15] = s;
  r0[16] = p;
  r0[17] = p;
  r0[18] = speed;
  r0[19] = speed;
  r0[20] = rho * dv * x.x;
  r0[21] = rho * dv * x.y;
  r0[22] = rho * dv * x.z;
  r0[23] = textureLoad(HEAT, c, 0).x * dv;
  // The pressure summed over the volume: the expansion's drag on the internal energy, for the
  // Layzer-Irvine integral of a comoving run (gravity/layzer_irvine.wgsl).
  r0[24] = p * dv;
  // Special relativity (hydro/sr.wgsl): the mass is the conserved D, the momentum S, the energy
  // tau, split as tau - e (kinetic, with the rest mass left out) and e; the density, speed and
  // pressure are the proper ones, and the Mach number's place holds the Lorentz factor.
  if (SR) {
    if (GR) { gr_at(gr_cell_x(c)); }
    let w = sr_prim(u1, u2);
    var W = sqrt(1.0 + dot(w.u, w.u));
    var sp = length(w.u) / W;
    // (On a metric: the normal observer's Lorentz factor and speed.)
    if (GR) {
      let k = gr_dot_low(w.u, w.u);
      W = sqrt(1.0 + k);
      sp = sqrt(k) / W;
    }
    r0[0] = u1.x * dv;
    r0[4] = (u2.x - w.e) * dv;
    r0[5] = w.e * dv;
    r0[7] = W;
    r0[8] = select(0.0, 1.0, w.rho <= gr_rho_floor() * 1.0001 || w.p <= gr_p_floor() * 1.0001 || W >= SR_W_MAX * 0.999);
    r0[10] = w.rho;
    r0[11] = w.rho;
    r0[14] = u2.z / max(u1.x, P.rho_floor);
    r0[15] = r0[14];
    r0[16] = w.p;
    r0[17] = w.p;
    r0[18] = sp;
    r0[19] = sp;
    // Around a black hole: the rest mass, energy and angular momentum about the spin axis going
    // in through the horizon, summed over the shell of cells just outside it and divided by its
    // thickness (the gas alone: a run with a field takes them from mhd/diagnostics.wgsl).
    if (GR) {
      let x = gr_cell_x(c);
      let hw = gr_hole_w(gr_radius(x)) * dv;
      if (hw > 0.0) {
        let k = gr_kin(w.u);
        let ur = dot(k.ui, gr_dr(x));
        let wt = w.rho + sr_gamma() / (sr_gamma() - 1.0) * w.p;
        r0[25] = -w.rho * ur * hw;
        r0[26] = -wt * ur * k.en * hw;
        // (The momentum about the axis: x S_y - y S_x, or in (R, z) R S_phi.)
        var lz = x.x * k.ul.y - x.y * k.ul.x;
        if (cylindrical()) { lz = x.x * k.ul.z; }
        r0[27] = -wt * ur * lz * hw;
      }
    }
  }
  return r0;
}
