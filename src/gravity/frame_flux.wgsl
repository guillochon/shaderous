// The frame slot for a rotating frame with the centrifugal force (gravity/rot.wgsl), where the
// update can take the Coriolis force from the mass fluxes of the step (sim.ts coriolisByFlux).
// Mass that a face carries outward changes the gas's moment of inertia, and the Coriolis force
// must take that much out of its angular momentum in the frame. With the force on a cell formed
// from the mean of the mass fluxes through its two faces along each axis, -2 Omega x F, the two
// agree to rounding on cells of one size: a face between x and x + dx hands half of its flux to
// each side, whose arms sum to twice its own. A turn of the cell's own momentum
// (gravity/frame_rot.wgsl) does not: the fluxes differ from it by their upwinding.
#include "gravity/rot.wgsl"
const FRAME_ON = true;
const FRAME_FLUX = true;

// The turns are left out: the update kicks with frame_flux_kick, half before the fluxes and half after.
fn frame_open(u1: vec4<f32>, u2: vec4<f32>, tau: f32) -> FrameState {
  return FrameState(u1, u2);
}
fn frame_close(u1: vec4<f32>, u2: vec4<f32>, tau: f32) -> FrameState {
  return FrameState(u1, u2);
}
// As a turn's (gravity/frame_rot.wgsl).
fn frame_predict(v: vec3<f32>, rho: f32, p: f32) -> vec4<f32> {
  return vec4<f32>(-2.0 * cross(P.rot.xyz, v), 0.0);
}
// The momentum that the force gives a cell over dt, from its mean mass flux m.
fn frame_flux_kick(m: vec3<f32>, dt: f32) -> vec3<f32> {
  return -2.0 * dt * cross(P.rot.xyz, m);
}
