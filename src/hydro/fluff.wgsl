// Limits on tenuous gas. Next to a body a million times denser, the few-cell layer of ambient
// gas picks up the dense side's truncation error as heat and speed, and a handful of such cells
// then dictate the timestep for the whole grid. Below a density threshold the specific internal
// energy and the speed are capped. This is not conservative, but the gas involved carries a
// negligible share of the mass. Requires P.
struct Tamed { mom: vec3<f32>, eint: f32, changed: bool }

fn tame_fluff(rho: f32, mom: vec3<f32>, eint: f32) -> Tamed {
  var o = Tamed(mom, eint, false);
  if (rho < P.fluff.x) {
    let emax = rho * P.fluff.y;
    if (eint > emax) { o.eint = emax; o.changed = true; }
    let pmax = rho * P.fluff.z;
    let pm = length(mom);
    if (pm > pmax) { o.mom = mom * (pmax / pm); o.changed = true; }
  }
  return o;
}

// The total energy of a tamed cell: the new kinetic energy and the lesser of what the total held
// beyond its old kinetic energy (e_old = E - KE_old, with the field's energy where there is one)
// and the tamed internal energy (with the field's), so the limits only ever take energy away.
// Where E and e_int agree, as for a gas, that is KE + the capped e_int, as it always was. Where an
// equation of state keeps E apart from e_int (EOS_KEEP_TOTAL), rebuilding the total from e_int
// added energy: ANEOS rock's least e_int below its zero-pressure density, its cold curve, is
// above the planets' cap, and tenuous rock held there with E - KE far below it was given
// KE + cap every step it was tamed. A Pluto of rock moving across the grid gained 23% of its
// kinetic energy by t = 1.5 so (plans/aneos-mixed-cells.md, "Carried across the grid").
fn tamed_total(ke: f32, e_old: f32, e_new: f32) -> f32 {
  return ke + min(e_old, e_new);
}

// The Alfven speed ceiling (MHD): where the field is strong for the gas it threads, mass is added
// at rest until v_A = |B| / sqrt(rho) is P.fluff.w at most (0 for none). Field that rises out
// of a disk into its thin corona, or that a sink leaves behind once it has taken the gas, would
// otherwise set an ever smaller timestep. Not conservative: the mass it adds is the price.
fn alfven_floor(rho: f32, b2: f32) -> f32 {
  let va = P.fluff.w;
  if (!(va > 0.0)) { return rho; }
  return max(rho, b2 / (va * va));
}
