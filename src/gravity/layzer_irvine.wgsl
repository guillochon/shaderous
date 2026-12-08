// The Layzer-Irvine integral of a comoving run (docs/numerics.md section 22, src/gravity/layzer_irvine.ts).
// With K, U and W the gas's kinetic, internal and potential energies and P its pressure summed
// over the comoving volume,
//   d(K + U + W)/dt = -H (2K + W + 3P),
// so K + U + W + I, I the time integral of H (2K + W + 3P), keeps its starting value. Run after
// the diagnostics' reduction of the state where a step ended (RED, src/sim.ts DIAG_OPS): the
// integral takes the trapezoid over the step, of H at a1 times those sums at its two ends.
// INIT starts it from the state as it stands.
#include "hydro/common.wgsl"

@group(0) @binding(1) var<storage, read> RED: array<f32>;
@group(0) @binding(2) var<storage, read> clock: Clock;
@group(0) @binding(3) var<storage, read_write> LI: array<f32, 8>;

override INIT: bool = false;

@compute @workgroup_size(1)
fn main() {
  let k = RED[4];
  let u = RED[5];
  let w = RED[6];
  let p = RED[24];
  let hs = cosmo_hubble(clock.a1) * (2.0 * k + w + 3.0 * p);
  if (INIT || LI[0] == 0.0) {
    LI[0] = 1.0;
    LI[1] = k + u + w;   // K + U + W at the start
    LI[2] = hs;          // H (2K + W + 3P) where the last step ended
    LI[3] = 0.0;         // the integral, and its Kahan compensation
    LI[4] = 0.0;
    LI[5] = clock.a1;    // the scale factor it was started at
    return;
  }
  // A held step (dt = 0) moved nothing.
  if (clock.dt <= 0.0) { return; }
  let s = kahan1(LI[3], LI[4], 0.5 * clock.dt * (LI[2] + hs));
  LI[3] = s.x;
  LI[4] = s.y;
  LI[2] = hs;
}
