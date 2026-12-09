// The composition moments a cell ends the step with (species/mixture.ts), for the equation of
// state that the update reads the new state with: the cell's own and those of each face's upwind
// cell, carried by this step's face mass fluxes as the species pass will carry them. (Moments are
// linear in the mass fractions, so moving them by mass is moving the fractions.) Where the
// composition changes from one cell to the next the species pass is first order (comp_jump), and
// this is what it will find; elsewhere the cell keeps its own, bit for bit.
//
// Read with the composition the cell started the step with, a cell that a material front crosses
// takes the other material's equation of state at the mixture's density: a water cell that took
// in a fifth of its volume of rock in one step (aneos-sliding-interface, the disc's diagonal edge)
// read as water squeezed to 1.76 g/cm^3, whose least energy (eos_eint_floor, applied by
// dual_energy) is twice the mixture's whole energy. The energy was raised to it, and the cell's
// pressure to 1.5 times its neighbors'.
//
// `lo` and `hi` are the mass fluxes through the cell's lower and upper faces along x, y and z
// (hydro: the Faces' m; MHD: the flux buffers' first entry, as the cell's density is updated).
// `g` scales the fluxes as net_inflow's are scaled (1 / the open share of a cut cell, else 1).
// Requires load_comp, g_dt and g_dx.
fn comp_face_in(F: f32, below: vec4<f32>, above: vec4<f32>) -> vec4<f32> {
  return F * select(above, below, F >= 0.0);
}
fn comp_after(c: vec3<i32>, lo3: vec3<f32>, hi3: vec3<f32>, rho0: f32, g: f32) -> vec4<f32> {
  let k = load_comp(c);
  if (!COMP) { return k; }
  var inflow = vec4<f32>(0.0);
  var other = false;
  for (var a = 0; a < 3; a++) {
    let e = vec3<i32>(select(0, 1, a == 0), select(0, 1, a == 1), select(0, 1, a == 2));
    let lo = lo3[a];
    let hi = hi3[a];
    // (An axis with no flow through either face, as one a 1D or 2D run lacks, is not loaded.)
    if (lo == 0.0 && hi == 0.0) { continue; }
    let kl = select(k, load_comp(c - e), lo > 0.0);
    let kh = select(k, load_comp(c + e), hi < 0.0);
    other = other || any(kl != k) || any(kh != k);
    inflow += comp_face_in(lo, kl, k) - comp_face_in(hi, k, kh);
  }
  if (!other) { return k; }
  let dtdx = g * g_dt / g_dx;
  let rho1 = rho0 + dtdx * (lo3.x - hi3.x + lo3.y - hi3.y + lo3.z - hi3.z);
  let kn = (rho0 * k + dtdx * inflow) / rho1;
  if (!(rho1 > 0.0) || any(kn != kn)) { return k; }
  return kn;
}
