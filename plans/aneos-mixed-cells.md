# Plan: mixed rock-water cells that keep their pressure

Status (2026-12-04): fixed for now without the five-equation model (see "What fixed it" below),
by three changes: the composition guard fires between ANEOS materials at any difference, so faces
at a material interface are first order; the update reads the new state with the composition the
step leaves the cell with; and first-order faces keep the cell's hydrostatic pressure change.
`aneos-sliding-interface` passes (pressure within 5e-5 of its own, at rest and carried across), and
the icy world holds to t = 10, uniform and adaptive. Carried across the grid, cold rock gained
energy; the cause was the tenuous-gas limits rebuilding the total energy from ANEOS's floored
internal energy, fixed 2026-12-05 ("Carried across the grid", "Found" below). The five-equation model stays the plan if a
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

Magnetized runs have all of it since 2026-12-08 (the MHD faces lacked the guard too, and needed
the start of the step, not the half step, at a guarded cell): `aneos-sliding-interface-mhd`,
docs/numerics.md section 12.

Left open:

- **A mixed layer at first order spreads.** Measured below (carried across the grid): the whole
  mantle is mixed after the body has moved one radius.
- **Moving bodies.** Carried across the grid, a body with cold rock gained energy (below; found
  and fixed 2026-12-05). moon-forming-impact (256^3, two levels, to t = 20) with the fix keeps its
  total energy to 2e-5 (-0.496900 to -0.496921); before it, the total jumped by 9.3e-4 during the
  impact (t = 2 to 4; 1.3% of the peak kinetic energy, 0.070), and ten times as much mass left
  the box by t = 20 (1.1e-3 against 3.5e-5). (The two start from slightly different planets,
  mass 1.020855 against 1.020754: the settle runs the solver, limits included.)

## Carried across the grid (2026-12-04, after f741219)

The icy world in a box twice the preset's (8 units, 0.2 Earth radii each), 256 cells across at
the finest of two refinement levels (the preset's 1/32 cell), start-up damping off, started at
(-1.8, -0.9, 0) and moving at (0.9, 0.45, 0): 800 m/s, about Pluto's escape speed, to t = 4
(four body radii). The same body at the same place at rest, for comparison.

| run | eTot at t = 0 | eTot at t = 2 | eTot at t = 4 |
| --- | --- | --- | --- |
| icy world at rest | -0.79499 | -0.79482 | -0.79484 |
| icy world moving | -0.2381 | -0.1508 | -0.0942 |
| all water, moving | 0.21116 | 0.21110 | 0.21087 |
| all rock, moving | -0.3670 | -0.1655 | +0.2135 |
| icy world moving, before f741219 | -0.2381 | +0.5774 | (+1.01 at t = 3) |
| icy world moving, limits fixed (caffbad) | -0.2381 | -0.23793 | -0.23797 |
| all rock moving, limits fixed (caffbad) | -0.3670 | -0.36678 | -0.36717 |

(The bulk motion's kinetic energy is 0.557; mass is kept exactly in all.) The moving icy world
gains 26% of it as heat by t = 4: internal energy 0.122 to 0.214, and the body swells (eGrav
-0.917 to -0.868). **The gain is the rock's, not the mixture's:** water alone carried the same
way keeps its energy to 1e-3 of the heat, and rock alone gains more than the icy world.
Today's fix halves it but does not touch the cause. A pressure floor 1e-32 in place of 1e-18
changes nothing (eTot at t = 2 the same to 1e-4).

**First suspect (not the main cause: see "Tried" below): the face's internal energy, inverted
from its pressure.** to_side reconstructs
density and pressure and takes the internal energy from them (eos_face). For cold rock at or
below its zero-pressure density (3.33 g/cm^3 at 150 K) the pressure is 1e-20 dyn/cm^2 at any
temperature up to where vapor appears, so the inversion is degenerate: any positive pressure is
read as rock in the vapor dome, at the temperature whose vapor pressure it is (aneosFromP):

| rho / rho0 | p = 3.6e-8 (the floor) | p = 1e2 | p = 1e7 dyn/cm^2 |
| --- | --- | --- | --- |
| 1.0 | 491 K | 491 K | 495 K |
| 0.9 | 1284 K | 2114 K | 2118 K |
| 0.5 | 1284 K | 2205 K | 3736 K |

against 150 K and 3.4e7 erg/g above the table's lowest isotherm for the rock itself; the
excess is 2e9 to 7e10 erg/g, where the bulk motion's kinetic energy is 2.5e9 erg/g. Water at
the same states reads 50 to 250 K. Carried across the grid, the body's surface cells are part
rock, part space: their densities fall below rho0, and the reconstructed face pressure,
between a full neighbor's (about 5e8) and theirs, is positive. Each such face hands its cell
rock at a thousand or more kelvin. At rest no energy crosses a face, which is why the settled
tests never saw it. In the moving all-rock body the hot cells (over 500 K) are at a median
density of 0.83 of the central one (below rho0, 0.985 of it), in a shell at the surface, all
round; cells at the 50 K floor, likewise below rho0, sit beside them.

**The mixed layer spreads at first order.** In the moving icy world every water cell holds 5% to
95% rock by t = 1 (the body has moved 32 cells; first-order upwinding spreads a front by about
sqrt(32), 5 or 6 cells, and the mantle is about 8 cells thick). The guard then keeps every
face in it first order, so the layer does not sharpen again.

### Tried: bounding the face's energy by its cells' (2026-12-04, not kept)

Fix 2 above, built: each face's internal energy per mass clamped to its two cells' range at the
start of the step, widened by that range and by a quarter of the face's p / rho, for ANEOS alone
(an EOS_FLAT_P constant); the cells' energies from U2 / U1 on the uniform grid and from the
primitives (W2.w) on the block grid, whose ghosts alone are filled, with prim_from_cons no longer
replacing a floored cell's energy by the pressure floor's inverse. Unit tests passed. Results,
total energy gained (code units; the bulk kinetic energy is 0.557):

| run | f741219 | with the bound |
| --- | --- | --- |
| all rock, 256^3 AMR, to t = 2 | +0.20 | +0.27 |
| all rock, 128^3 AMR, to t = 2 | +0.27 | +0.35 |
| all rock, 128^3 uniform, to t = 2 | +0.27 | +0.35 |
| icy world, 256^3 AMR, to t = 4 | +0.144 | +0.099 |

Worse for rock alone, better for the icy world: not the main cause, and not kept.

### What is established

- **Not the block grid**: uniform and adaptive grids gain the same (+0.27 at 128^3 to t = 2).
- **Not the surface alone**: a 2D disc of the same cold rock (1 bar, 150 K) in gas 1e-9 as dense,
  without gravity, carried once across a periodic box, keeps its internal energy to 1e-5 of its
  kinetic and its total to 1e-10, with or without the bound. It takes gravity, and rock.
- **Not the build before f741219 either**: it gains as much (+0.27; the mixed-cell fix neither
  causes nor cures it).
- **Gravity's switches make it worse, not better**: without the well-balanced reconstruction the
  gain at 128^3 by t = 1.5 is 0.87 against 0.17; with kick-form gravitational work, 0.34 (these
  three with the bound).
- **Nothing in the update rebuilds the total energy here** (dual_energy keeps E for ANEOS,
  EOS_KEEP_TOTAL; the Jeans floor is off; fluff only takes energy away), so the sum of E changes
  only through the fluxes, which conserve it, and the gravitational work. Yet total energy (with
  the potential energy, which moves by 0.007) grows by 0.17 while the kinetic grows by 0.016 (the
  body speeds up by 1.4%, a self-force of the grid). (Wrong: the tenuous-gas limits do rebuild
  it, and add energy doing so: "Found" below.)
- **The heat is at the surface**: the outer three cells, hot cells (over 500 K) beside cells at
  the 50 K floor, at densities below rock's zero-pressure density.

The reproducer is the GPU test `aneos-moving-rock` (128^3 uniform, to t = 1.5, 90 s): it gained
19% of the bulk kinetic energy, against under 1% to pass.

### Found: the tenuous-gas limits added energy (2026-12-05, fixed)

A per-step budget of the all-rock body (128^3 uniform, to t = 1.5, 779 steps; a debug pass
writing every cell's six energy fluxes and its flux-form work, every fourth step):

- **The energy fluxes conserve**: both cells of every face computed the same bits (no face
  differs), and the flux through the box's faces is 2e-11.
- **The gravitational work is right**: the summed flux-form work follows the change of the
  potential energy step by step, for rock as for water.
- **Yet the sum of E grows** from t = 0.75 on: +0.018, +0.049, +0.061 in the last three quarters
  of a time unit, while the work and the potential energy move by under 3e-4. So something
  outside the fluxes and the work sets E.

That is the tenuous-gas limits (hydro/fluff.wgsl; the planet preset's are rho < 1e-6 code,
specific energy under 1, speed under 3). Where they cap a cell they rebuilt its total as
KE + the capped internal energy. ANEOS keeps E apart from the stored e_int (EOS_KEEP_TOTAL), and
the stored e_int never goes under the table's least, eos_eint_floor; for rock below its
zero-pressure density that least is its cold curve, the energy to pull it apart, which is over
the cap. Tenuous rock with E - KE far below the floor sat at the floor, was capped, and was
given KE + cap: energy from nowhere, every step it was tamed. Water's least energy is under the
cap, so water never was. (At the end the stored e_int of the rock run exceeds E - KE by 0.53
summed over the grid, in 2.0 million of its 2.1 million cells: the stored e_int of tenuous rock
is the floor, not heat.)

Moving rock to t = 1.5 at 128^3:

| run | total energy gained (of 0.557) | internal | kinetic |
| --- | --- | --- | --- |
| limits as the preset has them | +0.131 | +0.108 | +0.016 |
| no limits | +2e-6 | -0.023 | +0.016 |
| limits without the energy cap | +2e-6 | -0.023 | +0.016 |

The fix (hydro/fluff.wgsl `tamed_total`, at all five places the limits apply: the hydro and
MHD updates, uniform and block grids, and the gravity corrections) gives a tamed cell
KE_new + min(E - KE_old, capped e_int): the limits only take energy away. For a gas, where E - KE
is the stored e_int, it is what it was. With it `aneos-moving-rock` passes: total energy kept to
1e-5 of the bulk kinetic energy (-4% internal, +2.8% kinetic, +1.3% potential; the body still
speeds up by 1.4%, the grid's self-force, now paid from its heat).

At 256^3 with two refinement levels, to t = 4, the icy world moving keeps its total energy to
2e-4 of the bulk kinetic energy and rock alone to 3e-4 (table above; they gained 26% and 104%).

### Other fixes

- **Sharpen the mixed layer**: a compressive limiter for the composition (THINC, or
  Xiao et al. 2005), so a front carried across the grid stays two or three cells wide instead of
  spreading; the five-equation model needs it as well.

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
