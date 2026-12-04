# Plan: mixed rock-water cells that keep their pressure

Status (2026-12-04): fixed for now without the five-equation model (see "What fixed it" below),
by three changes: the composition guard fires between ANEOS materials at any difference, so faces
at a material interface are first order; the update reads the new state with the composition the
step leaves the cell with; and first-order faces keep the cell's hydrostatic pressure change.
`aneos-sliding-interface` passes (pressure within 5e-5 of its own, at rest and carried across), and
the icy world holds to t = 10, uniform and adaptive. The five-equation model stays the plan if a
first-order mixed layer spreads too far in a long collision, or if shocks through mixed cells show
the same trouble.

## The problem

The `icy-world` preset (a pyrolite core under water ice, Pluto's mass) is steady while its start-up
damping lasts (to t = 3), then falls apart. By t = 5 the cells at the rock-ice interface reach
1000-2000 K, pressure there has holes and reversals, and a hot shell grows outward with
bulges along the grid's axes. By t = 8 it has lost mass and 4% of its total energy.

What the diagnostics showed (center slices every 0.5 to t = 8 at 128^3, on 3fcb211):

- **It is the mixed cells.** The same body made all water, or all rock, stays steady to t = 8:
  kinetic energy flat, energy conserved. Only the two-material body blows up, and it starts in the
  one-cell ring of mixed cells.
- **Their temperature is not the trouble.** Solved alone, a mixed cell's temperature is well
  behaved: a 1% density error moves it by about 1 K.
- **Their pressure is.** Pyrolite barely compressed (0.3 GPa at the icy world's core edge) has a
  bulk modulus of about 100 GPa, some 300 times the pressure, and no tension below 3.33 g/cm^3.
  Across the interface, density and the mass fractions are moved separately: density by the
  hydro, the fractions by the species pass from the hydro's mass flux and their own
  reconstruction. A cell of 97% rock whose density and composition disagree by 0.3% reads a
  pressure off by its whole size, or zero.
- **First order at the interface does not fix it.** The species' composition guard (`comp_jump`,
  `species/mixture.ts`) drops faces to first order where two gases meet, but never fires for two
  ANEOS materials: their moments x and w are the same. With it made to fire (a scratch build),
  the mixed cells stayed between 150 and 175 K while the damping lasted (50 to 300 K without), but
  the body still blew up, at t = 4 instead of 5.
- **The test.** `aneos-sliding-interface`: a pyrolite disc in water at 0.28 GPa and 156 K, carried
  across a periodic 64^2 box at 2.6 km/s. An interface moving at uniform pressure and velocity
  should keep them uniform. Before the fix the pressure ranged from 0.21 to 11.9 times its own,
  with speeds a quarter of water's sound speed. (At rest it held to 1e-4; a drift to 0.94 first
  measured there came from code units rounded in the test.)

This is the known failure of mixing two materials by mass at one pressure and temperature: it
cannot keep a moving interface in pressure balance (Abgrall 1996; Karni 1994). Gases forgive it.
Stiff condensed matter does not, and a planet sliding across the grid mixes all the time.

## What fixed it

Three changes, all needed (docs/numerics.md section 12 has them as they landed):

1. **A guard for materials** (`species/mixture.ts`, COMP_JUMP_MATERIALS): faces of a cell next to
   one of another composition go to first order, at any difference in the mass fraction (moment
   y). With the gases' thresholds (1% to 5% in w) cells of 99.5% rock beside mixed ones stayed
   second order. Without the guard the disc's pressure ranged over 0 to 8.4 times its own.
2. **The new state read with its new composition** (`hydro/comp_after.wgsl`, in both update
   passes). This was the hidden one. The update applied the floor on the internal energy (the
   table's lowest isotherm, `dual_energy`) with the composition the cell started the step with:
   a water cell that took in a fifth of its volume of rock read as water squeezed to 1.76 g/cm^3,
   whose least energy is twice the mixture's, and was raised to it (1.5 times the pressure). It
   showed only at full-size steps from the sharp start: a debug run that stopped at t = 0.004,
   0.008, ... kept every cell above the floor, and passed, which first made the guard alone look
   enough (in the suite it gave 0.97 to 1.08).
3. **Hydrostatic balance at first order** (`to_side`, `hydro/flux.wgsl`): a first-order cell keeps
   the hydrostatic part of its face pressure, -rho dphi / 2, with the density along its adiabat.
   The guard alone moved `planet-settled`'s central density by 2.1% (bound: 40% of the reference's
   2.3%); with this, 0.7% (1.3% before any of this).

Also tried: the face internal energy taken from the cell instead of the face's own equation of
state (0.83 to 1.15 with the gas-threshold guard and the floor bug; not kept).

With all three: the sliding test holds the pressure to 5e-5, at rest and carried across, and the
icy world (128^3, to t = 10) keeps its mass to 1e-6, uniform and with two levels of refinement,
and its total energy settles after the start-up damping (-0.79844 from t = 4 on). Its mixed cells
(5% to 95% rock) stay at 148 to 155 K, against 1000 to 2000 K by t = 5 before. All six ANEOS GPU
tests pass. The cost: 16.5 ms a step on the icy world, against 14.8 (+11%).

Left open:

- **MHD.** The magnetized update passes (`mhd/update.wgsl`, `mhd/amr_update.wgsl`) do not call
  comp_after; a magnetized run with two ANEOS materials still reads the new state with the old
  composition.
- **A mixed layer at first order spreads.** In a long collision the first-order interface widens
  by numerical diffusion; how fast at the resolutions used is not yet measured.
- **Moving bodies.** The icy world carried across the grid, and moon-forming-impact's energy
  drift, are the next checks.

## The fallback: a volume-fraction (five-equation) model

As in Allaire, Clerc & Kokh (2002) and Kapila et al. (2001):

- **Carry the volume fraction.** Each cell also holds alpha, the first material's share of its
  volume, moved non-conservatively with the face velocity: d alpha/dt + u . grad alpha = K div u,
  where K = alpha (1 - alpha)(rho_2 c_2^2 - rho_1 c_1^2) / (alpha rho_2 c_2^2 + (1 - alpha) rho_1 c_1^2)
  moves volume between the materials as a mixed cell is compressed.
- **Each material's density follows.** rho_k = (rho X_k) / alpha_k, with no balance to solve.
- **The pressure is one equation in one unknown.** The cell's specific energy e = X_1 e_1(rho_1, p)
  + X_2 e_2(rho_2, p). Each material has its own temperature, so water's large heat no longer sets
  rock's.
- **The flux.** Each face needs the contact speed of its Riemann solution (HLLC's S*), recorded
  for the alpha pass as the mass flux is for the species. Mass, momentum and total energy stay
  conserved. Only alpha's update is not in conservation form.
- **Robustness.** At strong shocks the five-equation model can lose positivity of alpha, or
  heat the mixture wrongly. If giant-impact or moon-forming-impact show it, the six-equation
  relaxation of Saurel, Petitpas & Berry (2009) is the follow-up: each material carries its own
  energy, and the pressures are relaxed to one after each step.

## Steps

1. The alpha field: storage beside the species, its initial value from each cell's materials,
   its pass (advection with S*, the K div u source), and its reconstruction with the same
   limiter as the species so the two agree at faces.
2. The closure: an_mix_state in `eos/aneos.wgsl` and mixState in `eos/aneos.ts` take alpha and
   solve for p at given e. The pair tables at 1/4, 1/2 and 3/4 go.
3. Each material's temperature, for the view and the diagnostics.
4. Tests: `aneos-sliding-interface` passes and leaves the known failures. Then the icy world to
   t = 10 at rest, and moving across the grid at a third of rock's sound speed. Then `giant-impact`
   and `planet-rest` still pass, and `moon-forming-impact` keeps its energy drift.

## Also seen

- **The starting state.** Rock's pressure barely depends on its temperature, so a small
  difference in energy is a large one in temperature: the all-rock body has cells at the 50 K
  floor. (In the test this first looked like the GPU reading cells differently; it was code units
  rounded in the test.)
- **Water alone.** The all-water body keeps 50 to 100 K of temperature noise, though it stays
  steady.
