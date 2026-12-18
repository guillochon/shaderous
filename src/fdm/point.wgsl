// Cell by cell steps of the fuzzy dark matter scheme (fdm/fdm_run.ts), chosen by MODE:
//   0  kick: psi *= exp(-i (m / hbar) V kick), V in the real part of the auxiliary field, and
//      the norm put back to where it started (see NORM)
//   1  Poisson source: the auxiliary field becomes 4 pi G (|psi|^2 - mean)
// Dispatched as (n^2 / 256, n) workgroups.
#include "fdm/common.wgsl"

@group(0) @binding(1) var<storage, read_write> PSI: array<vec2<f32>>;
@group(0) @binding(2) var<storage, read_write> AUX: array<vec2<f32>>;

// The norm as it is now and as it started (fdm/norm.wgsl). The evolution keeps it exactly, but
// float32 does not quite: no float32 twiddle factor of the FFTs has a modulus of exactly 1, and
// their small errors, the same every step, took 0.3% of the mass of the soliton merger over
// its 19k steps at 128^3. Scaling back to the starting norm once per batch of steps keeps the
// mass to the accuracy of the sum, with no drift.
@group(0) @binding(3) var<storage, read> NORM: array<f32>;
@group(0) @binding(4) var<storage, read> NORM0: array<f32>;

override MODE: u32 = 0u;

@compute @workgroup_size(256)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
  let idx = gid.x + gid.y * F.n * F.n;
  let psi = PSI[idx];
  if (MODE == 0u) {
    let scale = select(1.0, sqrt(NORM0[0] / NORM[0]), NORM[0] > 0.0);
    PSI[idx] = cmul(psi, cis(-F.m_hbar * F.kick * AUX[idx].x)) * scale;
  } else {
    AUX[idx] = vec2<f32>(F.src * (dot(psi, psi) - F.rho_mean), 0.0);
  }
}
