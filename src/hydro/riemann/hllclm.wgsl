// HLLC with reduced dissipation at low Mach number, in the frame where x is the face normal,
// blended toward HLL by w_hll in [0, 1].
//
// A Godunov flux damps a velocity jump across a face at a rate set by the sound speed,
// whatever the flow speed, so in slow flow the damping swamps the flow itself. Following
// Thornber et al. (2008), the velocity jump handed to the solver is scaled by the local Mach
// number,
//   v_L, v_R  ->  (v_L + v_R) / 2  +-  z (v_L - v_R) / 2,    z = min(1, max(Z_MIN, |v_L| / c_L, |v_R| / c_R))
// which makes that damping proportional to the flow speed and leaves the solver as it is at
// Mach 1 and above, shocks included.
//
// Some of it has to stay. This scheme's time integration (one predictor, one update) is not
// stable on its own with the third-order reconstruction, which is unlimited in smooth slow
// flow: it relies on the solver's damping. A Gresho vortex at Mach 0.01 on 64 x 64 cells
// gains kinetic energy without bound with Z_MIN = 0.02 (within one time unit) and 0.1 (within
// four); with 0.2, 0.3 and 0.5 it decays, keeping 92%, 90% and 85% after four time units
// where plain HLLC keeps 75%. Z_MIN is the middle one, for a margin. So the fix here removes
// up to 70% of the damping of slow flow, not all of it. The same is why the damping of
// pressure jumps is left alone: scaling the acoustic wave speeds down in both (HLLC-LM,
// Fleischmann et al. 2020) blows the vortex up at Mach 0.03.
const Z_MIN: f32 = 0.3;

fn riemann_flux(l0: Side, r0: Side, w_hll: f32) -> Flux {
  var l = l0;
  var r = r0;
  let z = min(1.0, max(Z_MIN, max(len3(l0.v) / l0.cs, len3(r0.v) / r0.cs)));
  let mean = 0.5 * (l0.v + r0.v);
  let half = 0.5 * z * (l0.v - r0.v);
  l.v = mean + half;
  r.v = mean - half;
#include "hydro/riemann/hllc_core.wgsl"
