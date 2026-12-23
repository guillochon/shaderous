// HLLC flux in the frame where x is the face normal, blended toward HLL by w_hll in [0, 1].
// Wave speeds are the Davis estimates, so nothing here depends on the equation of state
// beyond the pressure, sound speed and internal energy carried in each Side.
fn riemann_flux(l: Side, r: Side, w_hll: f32) -> Flux {
#include "hydro/riemann/hllc_core.wgsl"
