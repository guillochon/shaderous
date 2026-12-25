# Additions since the paper draft

What Shaderous can do that the draft in [`paper/main.tex`](paper/main.tex) does not describe, and what the draft says that is no longer true. Whether an item goes into this paper or a second one is open: each entry has a **Paper** field for that decision.

**Baseline.** The draft as of commit `3a16e82` (2026-12-23). Its text was last revised as a whole on 2026-12-02 (`71015b1`, `6fcb946`). Since then it has gained only the subsection on relativistic magnetic fields and black holes (`429cfb5`, 2026-12-10) and one sentence on the net torque of self-gravity (`3a16e82`). A feature is an addition if the *text* of the draft does not describe it, even where a commit before 2026-12-02 built it. Some additions have rows in the validation tables of the appendix but no description in the text. Their entries say so.

**Covered so far:** commits up to `9425373` (2026-12-23).

**To add an entry:** copy the fields of an existing one into the theme where it belongs, take the numbers from `docs/numerics.md` or from a test's pass criterion and say which, and move "Covered so far" forward. If the change makes a statement of the draft wrong, add a row to [Out of date in the draft](#out-of-date-in-the-draft). When an item goes into a manuscript, write where in its **Paper** field and keep the entry.

In the entries, **Docs** are sections of [`docs/numerics.md`](../docs/numerics.md) unless another file is named, and **Tests** are ids of the validation suite (`src/validation/`). Numbers are measurements that the docs record, unless marked "criterion" (the bound that the test enforces). **Needs** lists only gaps that the code, docs or plans show.

## Contents

- [Relativity](#relativity): evolving spacetimes, relativistic stars, lensed view
- [New solvers](#new-solvers): planets in one layer and in many, boxes of four to six dimensions, fuzzy dark matter
- [Particles, stars and galaxies](#particles-stars-and-galaxies): particles, sinks from gas, molecular clouds, galaxies, tracers and sources that move with the gas
- [Hydrodynamics](#hydrodynamics): reference state, density along the adiabat, symmetry, barotropic HLLC
- [Mesh and time](#mesh-and-time): seven levels, automatic bins, refinement criteria, settling and binaries
- [Coordinates, cosmology and radiation](#coordinates-cosmology-and-radiation)
- [Equations of state](#equations-of-state)
- [Verification](#verification)
- [Page and infrastructure](#page-and-infrastructure)
- [Out of date in the draft](#out-of-date-in-the-draft)
- [Natural groupings](#natural-groupings)

## Relativity

The draft describes special relativity, relativistic MHD and the fixed Kerr metric. What follows came after.

### Black holes on an evolving metric

- **What:** Einstein's equations in vacuum, on the uniform grid and on refined blocks that follow the holes: one hole, a head-on collision, and an orbiting pair through merger, with the gravitational wave extracted.
- **Method:** Z4c with moving punctures, fourth-order differences, RK4, fields stored as departures from flat space so that float32 can hold a weak wave. Bowen-York starting data are solved for in float64 on the CPU. Levels can step at their own paces (after Mongwane 2015).
- **When:** 2026-12-10 to 12-16; `143ea39`, `8e33beb`, `7c3fa3a`, `91927ab`, `fd43bdb`, `7f5e233`, `62dd580`.
- **Docs:** §31; `plans/evolving-metric.md`.
- **Presets:** `black-holes-single`, `black-holes-head-on`, `black-holes-orbit`, `black-holes-wave`.
- **Tests:** the `nr-*` tests without a star. A hole is held for 1000 M. The head-on collision radiates 0.0546% of the mass (published 0.0553%, Sperhake 2007) and rings at 0.376 − 0.0881i (theory 0.3737 − 0.0890i). For run R1 of Brügmann et al. (2008), at cells of M/32 and M/64, the holes make 2.0 and 1.84 orbits (published about 1.8), radiate 3.59% and 3.54% (3.52%), and leave a spin of 0.681 and 0.686 (0.688).
- **Needs:** the peak of the wave arrives late, at t = 232.5 and 217.0 against 203.9, and the delay halves with the cell size, so a third resolution would show convergence. Refinement boundaries add noise of about 1e-5 to ψ4 (3% of the wave). No unequal masses or spinning pairs have been compared with published runs. A figure of the waveform against a published one.
- **Paper:** undecided

### Relativistic stars on an evolving metric

- **What:** gas and metric evolved together: a star that rings, one that collapses to a black hole, one that moves across the mesh, two that collide, and two in orbit.
- **Method:** the relativistic gas of the draft's Section on relativity on a stored metric, with its stress-energy as the source of Z4c. Pairs start from conformal thin-sandwich data.
- **When:** 2026-12-11 to 12-16; `c08ed9f`, `cb39566`, `22caf19`, `652a8fc`, `8c1c718`, `b51b9c9`, `fb38bf1`, `67a6632`, `0edfccf`.
- **Docs:** §31; `plans/evolving-metric.md`.
- **Presets:** `relativistic-star`, `relativistic-star-collapse`, `relativistic-star-moving`, `relativistic-star-collision`, `relativistic-star-orbit`.
- **Tests:** `nr-star*`, `gr-tov`, `gr-stored-*`. The fundamental mode is 1.441 kHz on the uniform grid and 1.454 on blocks (1.450, Font et al. 2002); on a held metric 2.69 and 2.64 against 2.696. After collapse the mass of the horizon is that of the star to 0.33%. Two orbiting stars make 3.66 turns by t = 2400 and keep their rest mass to 4e-5.
- **Needs:** a magnetic field on an evolving metric (not built), local timesteps for stars (one timestep now), a merger compared with a published one, an orbit whose starting speed is not set by hand.
- **Paper:** undecided

### Lensed view

- **What:** the volume view follows light along its bent paths, about a Kerr hole or through an evolving metric, with isosurfaces, block outlines and a sky.
- **Method:** null geodesics integrated in the ray-march shader; a finer copy of the metric about each tracked hole.
- **When:** 2026-12-13; `049dc0e`, `a3b4cbe`, `ed1d531`, `c5ba0b5`, `5080fef`.
- **Docs:** §31; `plans/lensed-view.md`; `src/reference/lensing.ts`.
- **Tests:** the shadow of a Schwarzschild hole is within 0.001 M of 3√3 M in the reference, and 66.6 and 167.7 pixels wide on the page against 66.8 and 167.7.
- **Needs:** no Doppler or gravitational shift, and all light is taken from one moment of the run. This is a display, not a radiative transfer calculation; a paper must say so.
- **Paper:** undecided

## New solvers

### Weather on a planet: one layer

- **What:** the shallow-water equations over a whole turning sphere, with heating, drag, random eddies, a deep wind, mountains and dye.
- **Method:** finite volumes on a Goldberg grid of 10n² + 2 cells, with quadratic fits and an HLLC flux scaled at low Froude number. The ground enters by hydrostatic reconstruction in the manner of Audusse et al. (2004), and heating follows Showman & Polvani (2011).
- **When:** 2026-12-21 and 12-22; `d22035b`, `00389fa`, `c965fb8`, `a70ff4f`, `7962826`.
- **Docs:** §32; `plans/planet-weather.md`.
- **Presets:** `jet-stream`, `mountain-waves`, `hot-jupiter-weather`, `jupiter-bands`, `great-red-spot`, `planet-weather`.
- **Tests:** `globe-*`. Williamson's steady wind: depth error 1.5e-6 at n = 128, order 2.7. Rossby-Haurwitz wave: 11.30 degrees a day, energy lost 5e-6 in five days. Hot Jupiter: 114 and −216 m/s against 115 and −215 in Showman & Polvani's Fig. 8. The jet of Galewsky et al. (2004) without its push: 5.6 m/s of spurious wind on day 5 at n = 128.
- **Needs:** a table against published shallow-water codes at equal resolution. The Galewsky jet needs n = 128 at the least: at n = 64 the grid's own waves are as large as the storms.
- **Paper:** undecided

### Weather on a planet: many layers

- **What:** a hydrostatic atmosphere of 5 to 60 layers over the same grid, with heating, mountains, rain and hurricanes, and a grid that can crowd around one place.
- **Method:** layers that move with the air and are remapped (Lin 2004); the "simple physics" of Reed & Jablonowski (2012) for water; Smagorinsky (1963) mixing; the transformation of Schmidt (1977) for the zoomed grid.
- **When:** 2026-12-22 and 12-23; `e15e96b`, `db61440`, `b0de0c9`, `c90e14c`, `a70ff4f`, `6716a74`, `c5af148`.
- **Docs:** §33; `plans/planet-weather.md`.
- **Presets:** `storm-track`, `great-red-spot-layers`, `earth-climate`, `hot-jupiter-layers`, `earth-mountains`, `earth-rain`, `hurricane`, `hurricane-atlantic`.
- **Tests:** `air-*`. Storm of Jablonowski & Williamson (2006): 943.2 hPa on day 9 at n = 128 (four published models: 940 to 950). Held & Suarez (1994): jets of 34.3 and 34.7 m/s (published about 30). Hot Jupiter of Menou & Rauscher (2009): −653 to 1249 m/s (−630 to 1239 in the spectral model of Heng et al. 2011). Wet Earth: 2.6 mm of rain a day (Thatcher & Jablonowski 2016: 2.1). Hurricane: 66 m/s and 952 hPa after three days at n = 64.
- **Needs:** the hurricane is not converged (50, 66 and 81 m/s at 112, 56 and 28 km, the last after a day and a half). The published storm values are read off color bands, not tables. The rain belt at the equator is wider and weaker than the published one.
- **Paper:** undecided

### Boxes of four to six dimensions

- **What:** a uniform-grid solver whose shaders are generated for D = 1 to 6 dimensions, with turbulence driving, walls, obstacles, and views by cuts and by projection.
- **Method:** unsplit MUSCL-Hancock on storage buffers. A barotropic gas takes HLL, and an ideal gas HLLC blended with HLL at shocks. The state can be stored in half precision with stochastic rounding (Croci & Giles 2020).
- **When:** 2026-12-18 to 12-20; `7e15993`, `8469ea3`, `d305dca`, `8c47489`, `0355593`, `4b239f4`.
- **Docs:** §34; `plans/four-dimensional.md`.
- **Presets:** `driven-turbulence-4d`, `driven-turbulence-4d-128`, `kelvin-helmholtz-4d`, `rayleigh-taylor-4d`, `sedov-4d`, `sod-diag-4d`, `hypersphere-4d`, `torus-wind-4d`, `wake-4d`, `colliding-branes-4d`, `sound-pulse-4d`, `sound-pulse-3d`.
- **Tests:** `hyper-*`. The same run as the 1D to 3D solver to 3e-7. Order 1.98 in four dimensions, and 1.98 and 1.91 at the finest pair in five and six. Turbulence: the width of the density PDF gives b = 0.253, 0.340 and 0.344 at Mach 1.08, 2.18 and 3.73 (about 1/3 for solenoidal driving in 3D, Federrath et al. 2010). Half precision changes the rms Mach number from 2.180 to 2.177.
- **Needs:** production runs at 128⁴ (8.6 GB in half precision), more seeds and resolutions for b against Mach, and power spectra. The solver has no gravity, field, refinement or saved states.
- **Paper:** undecided

### Fuzzy dark matter

- **What:** a wavefunction of ultralight bosons under the Schrödinger-Poisson equations in a periodic cube.
- **Method:** the spectral kick-drift-kick scheme and units of [jaxion](https://github.com/JaxionProject/jaxion), with FFTs on whole lines in workgroup memory. Contributed by Philip Mocz (pull request #28).
- **When:** `d5fbf89` (dated 2026-11-11), `6ac6c5f` (12-12), merged 2026-12-18 in `fae886a`.
- **Docs:** §35.
- **Presets:** `soliton-merger` (core profile of Schive et al. 2014).
- **Tests:** `fdm-free-waves`, `fdm-vs-cpu`, `fdm-soliton`. Criteria: plane waves to 1e-4; ψ within 1e-4 of the float64 reference after 200 steps; a lone soliton keeps its mass to 1e-4 and its energy to 1% of its potential energy.
- **Needs:** a convergence study, a merger compared with jaxion or a published one, throughput. The solver has no gas and no expansion.
- **Paper:** undecided (authorship to settle if it is used)

## Particles, stars and galaxies

### Particles

- **What:** light tracers and millions of particles with mass, on the uniform grid and on blocks, that attract the gas and one another.
- **Method:** kick-drift-kick, with cloud-in-cell deposit in 64-bit fixed point so that the sum does not depend on order.
- **When:** 2026-11-28; `dff33c7`, `912ec8c`, `342ed5a`, `b17c5c4`.
- **Docs:** §27. **In the draft:** the table of particle tests only.
- **Presets:** `plummer`, `plummer-collapse`, and the galaxies below.
- **Tests:** `particles-*`. On a 256³ grid with self-gravity a step takes 37 ms without particles, 52 with 10⁶ and 74 with 4×10⁶.
- **Needs:** a description in the text; a cosmological or collisional comparison if particles are to be a headline feature.
- **Paper:** undecided

### Sink particles made from gas

- **What:** dense, bound, converging gas at the finest level turns into sinks that accrete and can shine.
- **Method:** the criteria of Federrath et al. (2010); accretion luminosity released into the radiation about a sink, after Offner et al. (2009).
- **When:** 2026-11-28 on; `aa4a3b3`, `2f0408d`, `61356fe` (12-15, the accreted gas carries its kicks).
- **Docs:** §27. **In the draft:** the table of sink tests; the text covers only the 32 point masses.
- **Tests:** `sink-collapse`: accretion at 1.35 and 1.19 times Shu's rate, momentum kept to 1.4e-6; `sink-luminosity`.
- **Needs:** the text, and new values in the draft's table (see below).
- **Paper:** undecided

### Star-forming molecular clouds

- **What:** a turbulent cloud of 1000 solar masses that fragments into sinks, with an optional tangled field and dust-opacity radiation.
- **When:** 2026-11-28 on; `8f515f1`, `802e63c`, `2f0408d`, `46b75b0`.
- **Docs:** §27.
- **Presets:** `molecular-cloud`, `molecular-cloud-magnetized`, `molecular-cloud-radiating`, `molecular-cloud-magnetized-radiating`.
- **Tests:** `cloud-sfe`: 88% of the mass in sinks by two free-fall times. Radiation raises the number of sinks from 28 to 35 and heats gas to 207 K.
- **Needs:** convergence in the number and masses of the sinks, several seeds. The tables in the docs are from a cloud of 2 pc and the presets now have 3 pc.
- **Paper:** undecided

### Galaxies

- **What:** disk galaxies in a fixed potential or with live stars: spiral shocks, self-gravitating gas, and a star-forming medium with supernovae.
- **Method:** a logarithmic halo, Miyamoto-Nagai disk and Hernquist bulge; cooling from Koyama & Inutsuka to Rosen & Bregman; stochastic star formation by the Schmidt law; supernovae spread over 3 to 40 Myr with mass return.
- **When:** 2026-11-28 to 12-02; `7d95181`, `144dc6e`, `2813667`, `917fc60`, `f5cb010`, `6f2e72c`.
- **Docs:** §28. **In the draft:** the table of galaxy tests only.
- **Presets:** `galaxy-disk`, `galaxy-disk-3d`, `galaxy-shocks`, `galaxy-shocks-3d`, `galaxy-gas`, `galaxy-ism`, `galaxy`, `galaxy-live-ism`.
- **Tests:** `galaxy-*`, `sf-*`, `sn-return`. A 2D disk keeps its angular momentum to 2.0e-4 over two orbits at 512 cells. Seeds grow 3.2 times in an orbit at Q = 0.7 and 1.8 times at Q = 2. A live disk of 625,000 particles keeps its surface density to 3% over an orbit.
- **Needs:** star formation rates against the observed relation, resolution of the star-forming runs, comparison with an established galaxy code.
- **Paper:** undecided

### Sources in number, and masses that move with the gas

- **What:** 256 sources and sinks of gas in place of 8, placed in groups, and masses or tracers that feel the forces that a parcel of gas feels.
- **When:** 2026-12-09; `9ddbd1b`, `8083f9a`, `f76d0a7`.
- **Docs:** §15.
- **Tests:** `with-gas-*`: tracers in a polytrope stay within 0.16 cells (0.32 on blocks). 256 small sources cost 7% of a step on 256³ cells, and 210% if every cell tests each one.
- **Paper:** undecided

## Hydrodynamics

### Reference state

- **What:** the gas can be stored as its difference from a hydrostatic state, which removes the loss of small pressure differences to float32.
- **Method:** a deviation form after Edelmann et al. (2021).
- **When:** 2026-11-26; `d76b3b0`.
- **Docs:** §7. **Presets:** `gresho-gas`, `atmosphere`, `convection`.
- **Tests:** the Gresho vortex at Mach 1e-4 keeps its velocity to 4.7% on 256² cells, where the error is 41% on 128² without it. A column with a density contrast of 1e-24 stays below Mach 1e-8.
- **Needs:** it takes the ideal gas with explicit pressure on the uniform grid only. The draft discusses what single precision costs near hydrostatic balance and at low Mach number, and this changes that discussion.
- **Paper:** undecided

### Density along the adiabat

- **What:** the density at faces is reconstructed along the adiabat, by default for an ideal gas, so that a layer near the adiabat neither convects nor damps falsely.
- **Method:** related to Grosheintz-Laval & Käppeli (2020), with bounds near shocks, flames and infall.
- **When:** 2026-11-26 and 11-27; `5492989`, `bdbc31e`; bound on face pressures `a979958`; pull of point masses in the same balance `1fddc6d`.
- **Docs:** §8. **Presets:** `convection`.
- **Tests:** a layer at the adiabat gains 2 times its kinetic energy by t = 1000, against 14 before. An atmosphere about a point mass stays below Mach 1e-6.
- **Needs:** the draft's section on well-balanced reconstruction describes the pressure only, and this changes the default scheme of every ideal-gas run. Convection below a superadiabatic excess of about 1e-4 is out of reach on 128 cells.
- **Paper:** undecided

### Runs that keep their symmetry to the bit

- **What:** sums of squares and dot products are formed in an order-independent way, so that a run that is symmetric across the diagonal stays so exactly.
- **When:** 2026-12-02; `750f872` (relativistic gas), `e9b3812`.
- **Docs:** §29.
- **Needs:** the text of the draft does not mention it. The docs give the cases that were checked: blast waves and 2D Riemann problems.
- **Paper:** undecided

### HLLC for a barotropic gas

- **What:** isothermal and polytropic gases take the chosen solver, HLLC by default, in place of HLL.
- **When:** 2026-12-21; `8ddd48b`.
- **Docs:** §6.
- **Tests:** `globe-flat-vortex`: a vortex at Mach 0.05 on 128² cells loses 7.4% of its kinetic energy in five turns, against 26% with HLL, and 2.7% with the low-Mach HLLC.
- **Needs:** the draft states the opposite (see below), and any result in it from a barotropic gas without a field came from HLL.
- **Paper:** undecided

## Mesh and time

### Deeper meshes and longer cycles of local timesteps

- **What:** up to seven levels; cycles of up to 32 substeps, automatic by default up to 16; refinement checks that do not wait for their answer.
- **When:** `ec5c015`, `e9dea1e` (2026-11-26), `41dbcd7` (11-28), `aaf4f4e` (12-03).
- **Docs:** §17, §18. **In the draft:** rows of the table of added tests only.
- **Tests:** `amr-seven-levels`, `amr-time-bins-32`, `amr-split-cycles`. With automatic cycles a 5-level 3D Sedov run takes 56% less time (`CHANGELOG.md`). Pipelined checks save 37% on a 6-level 2D blast.
- **Needs:** new performance numbers for the draft's section on local timesteps.
- **Paper:** undecided

### Refinement zones and refinement on radiation

- **What:** regions held at the finest level whatever their gas holds, with an order in which they give up blocks, and refinement on the gradient of the radiation energy.
- **When:** `ecefcd0`, `6a08199` (2026-11-24), `d719f0b` (12-08).
- **Docs:** §17, §24. **Tests:** `rad-flux-match` (energy to 1.6e-7), `rad-blocks-refine`.
- **Paper:** undecided

### Start-up damping and binaries let go on circular orbits

- **What:** a damping that fades to zero settles stars in place. A frame that follows a binary is steered to the rate of its orbit meanwhile, and holds the center of mass.
- **When:** `e9f20f7` (2026-11-24), `89f1e2d` (11-25), `e9eec8e` (12-05). A related option lets a star's field fall off as the square root of the pressure: `51051ac` (11-26).
- **Docs:** §19.
- **Tests:** for white dwarfs of 0.6 and 0.9 solar masses the rate of the frame swings by 0.2% an orbit, against 1.6% before.
- **Paper:** undecided

## Coordinates, cosmology and radiation

### 3D spherical coordinates

- **What:** (r, θ, φ) over half of space, with cones about the poles left out, on the uniform grid and on blocks. Hydrodynamics, special relativity, species and cooling.
- **When:** 2026-11-30; `dd4a64a`, `35a1aca`, `76c42ae`; restart from spherical files `b24c6cb`.
- **Docs:** §22. **In the draft:** a table of tests only.
- **Presets:** `sr-jet-breakout-3d`, `sr-jet-breakout-cooling-3d`.
- **Needs:** no gravity, field or full sphere.
- **Paper:** undecided

### Fields, viscosity and resistivity in (R, z)

- **What:** constrained transport on refined blocks in (R, z), viscosity and resistivity there, and local timesteps without a field.
- **When:** 2026-12-08; `b749cf5`, `5fb7cb7`, `f919ad6`, `73e7095`.
- **Docs:** §22. **Tests:** `cyl-mhd-blocks`, `cyl-viscous` (2.8e-4), `cyl-resistive` (3.1e-4 and 5.8e-4), each against an exact solution.
- **Paper:** undecided

### Comoving coordinates: exact waves, magnetic fields, viscosity

- **What:** magnetic fields and viscosity in an expanding box, on both grids, and the Layzer-Irvine energy check.
- **Method:** linear solutions of Berlok (2022), which the draft lists as a future addition.
- **When:** 2026-12-03 to 12-08; `4760389`, `6266b37`, `11b8120`, `8003978`, `17eed60`.
- **Docs:** §22.
- **Tests:** `cosmo-wave-*`: sound and gravity waves to 0.3 to 1.7%, an Alfvén wave to 0.08%. `cosmo-layzer-irvine`: the residual through the pancake to its caustic stays within 0.5%.
- **Needs:** conduction, resistivity and local timesteps are refused there. Radiation and tabulated equations of state too.
- **Paper:** undecided

### Radiation: magnetic fields, hydrogen and helium, dust

- **What:** transport with a magnetic field on both grids, with the hydrogen and helium equation of state, and with dust opacities.
- **When:** `55d2e4f` (2026-11-28), `2f0408d`, `5566311` (12-03); ripples in beams removed by `d6fde35` (12-08).
- **Docs:** §24.
- **Tests:** `rad-mhd`, `rad-hhe-equilibrium`, `rad-linear-wave`, `rad-shock-profile` (a Mach 3 shock against Lowrie & Edwards 2008).
- **Paper:** undecided

## Equations of state

### Hydrogen and helium at stellar densities

- **What:** pressure ionization calibrated on published tables, degenerate electrons, a faded Debye-Hückel term, and any hydrogen fraction from 0 to 1.
- **When:** 2026-12-03; `199e8f3`.
- **Docs:** §9. **Tests:** along the solar Model S the pressure is within 0.9% rms and Γ₁ within 0.3%; the CMS tables are matched within 8% above 3×10⁵ K and below 100 g cm⁻³.
- **Needs:** it replaces the model in the draft (see below).
- **Paper:** undecided

### ANEOS: shocks, vapor, and two materials in a cell

- **What:** finer tables, entropy and vapor fraction, planets settled layer by layer, and cells of two materials at one pressure.
- **Method:** each material is read at its own density, with Wood's sound speed for the mixture.
- **When:** 2026-12-03 to 12-09; `3d8e708`, `f741219`, `24f6ef7`, `3fcb211`, `c1b2456`, `958386f`, `b28fd65`, `7847114`.
- **Docs:** §25.
- **Presets:** `aneos-shock-rock`, `aneos-shock-iron`, `aneos-shock-water`, `rock-in-water`, `icy-world`.
- **Tests:** `aneos-hugoniot` (the shocked state to 0.6%); forsterite within 4% of the Z-machine shots of Root et al. (2018); `aneos-sliding-interface`; `planet-settled` (central density steady to 1.2%).
- **Needs:** the water model is far from IAPWS-95 (critical temperature 9% too high, liquid up to 28% too thin on the saturation curve), which a paper should state. The draft's giant impact predates the change.
- **Paper:** undecided

## Verification

### Exact solutions from ExactPack

- **What:** twelve presets with closed-form solutions: Riemann problems, Noh, uniform collapse, Coggeshall, and two detonations.
- **When:** 2026-11-26; `322265d`, `8b34d1b`. **Docs:** §23. **In the draft:** a table of tests only.
- **Tests:** `src/validation/exact.ts`. Post-shock density of Noh's problem: 4.000 of 4 (planar), 15.76 of 16 (cylindrical), 61.3 of 64 (spherical).
- **Paper:** undecided

### Classic test problems and linear waves

- **What:** presets of Shu & Osher, Woodward & Colella, 2D Riemann problems, cloud crushing, Bondi and Bondi-Hoyle accretion and others; the linear MHD waves of Gardiner & Stone in 2D and 3D; and spherical runs held at second order.
- **When:** 2026-12-02 to 12-08; `16f81e8`, `0d35f13`, `170622a`.
- **Docs:** §21 to §23. **Presets:** `shu-osher`, `woodward-colella`, `riemann-2d-3`, `riemann-2d-6`, `riemann-2d-12`, `cloud-crushing`, `cloud-crushing-adiabatic`, `bondi`, `bondi-hoyle`, `blast-atmosphere`.
- **Tests:** `mhd-linear-waves`, `sph-order`. The classic presets are not all validation tests.
- **Paper:** undecided

### Random testing since the draft

- **What:** more random setups (seeds 32000 to 32499 among them), then 500 of general relativity and 200 of planets.
- **When:** `829e844`, `1a61181` (2026-11-30), `5cb8245` (2026-12-15), `c965fb8` (12-22).
- **Docs:** `.claude/skills/random-test/SKILL.md`; findings in the commit messages and `CHANGELOG.md`.
- **Paper:** undecided

## Page and infrastructure

Shorter entries; none has a test of physics.

| Addition | When, main commits | Documented in | Paper |
|---|---|---|---|
| Live streaming: a page follows a run on a cluster GPU through a relay (about 5% of the time of a 3D run) | 2026-12-04 to 12-07; `e2a6ecf` to `7eb977f` | `docs/headless.md`, `docs/api.md` | undecided |
| Checkpoints written by a worker while the run steps on (3 to 5 s held in place of 45 s for a white dwarf of 1,408 blocks) | 2026-12; `9331044`, `ee5ead4` | `docs/headless.md` | undecided |
| Pinned readout of the equations in a cell, term by term, with the reaction network's graph; on a metric too | 2026-11-24 to 11-27, 12-13; `cee94e9`, `24932ef`, `b256e0f`, `3734b6d` | `CHANGELOG.md` | undecided |
| Profile tool: several lines and fields, in links and from the command line | 2026-11-26; `15adb36`, `fb13e0f`, `809119c`, `b670eb6` | `docs/headless.md` | undecided |
| Surprise me: a random valid setup that fits the GPU | 2026-12-03; `017d9f1` | `CHANGELOG.md` | undecided |
| A long description for every preset: overview, setup, sources | 2026-12-17; `0230b6a`, `785b2e5` | `docs/setups.md` | undecided |
| (R, z) runs shown whole: mirrored in the slice, revolved in the volume view | `d94a47c` | §22 | undecided |
| Cell and block outlines | 2026-12-22; `5856abc`, `688df01` | `CHANGELOG.md` | undecided |
| A planet as it looks from space: land, sea floor, clouds, rain and haze, with a camera that leans toward the horizon | 2026-12-23; `ed1d22c` | §33, `docs/setups.md` | undecided |
| Millions of particles drawn as starlight | 2026-11-28 on | §28 | undecided |
| Setup and preset search, more color maps, QR code for links | `9596531`, `49f69c2`, `65b8217`, `d2e6020` | `CHANGELOG.md` | undecided |

## Out of date in the draft

Lines are those of `paper/paper/main.tex` at `3a16e82`.

| Line | The draft says | Now |
|---|---|---|
| 51 | 291 validation tests | 427 (and one benchmark) |
| 737 | 84 problems, each a file | 196 preset files; the menu groups variants of a problem, so decide what to count |
| 763 | 23,000 lines of WGSL, 61,000 of TypeScript, 11,000 of them validation | 50,000, 118,000 and 23,000 |
| 139, 266 | A barotropic gas takes the HLL flux | It takes the chosen solver, HLLC by default (`8ddd48b`). Boxes of four or more dimensions still take HLL |
| 217, 221 | Hydrogen and helium: two compositions, pressure ionization not calibrated, no degenerate electrons or Coulomb term | Calibrated, with both terms, for any hydrogen fraction (`199e8f3`). The largest error of the squared sound speed is 0.6%, not 0.4% |
| 226, 228 | ANEOS tables of 401 densities, 2.2 MB | 1048 densities, 5.8 MB (`3fcb211`), with smaller errors in the interpolation |
| 230 | Two materials in a cell are read at the density of the cell | Each at its own density, at one pressure (`3d8e708`, `f741219`) |
| 347 to 376 | The metric is fixed | True of that subsection, but a metric can now also evolve |
| 394 | Stencil passes compiled twice, for interior and shell | The predictor and the update each run as one pipeline over the grid, which skips the boundary mapping at run time (`49f0b22`, 2026-12-15) |
| 403 | A doubled comma | Typo |
| 429 | Cycles of up to eight substeps | Automatic, up to 16; up to 32 on request, except with self-gravity, which stops at 16 |
| 484 | Planets of ANEOS materials are not settled; the central density oscillates by 3.6% | Settled layer by layer, with start-up damping: 1.2% |
| 565 | Radiation transport does not work with the tabulated equations of state | It works with the hydrogen and helium one (`5566311`), not with ANEOS or Helmholtz |
| 588 | Monotonized central limiter on the reduced flux | Minmod, which removed ripples in beams (`d6fde35`) |
| 599 | Refinement in radiation runs | Can also follow the radiation energy (`d719f0b`) |
| 628 | The pancake on blocks is off by 6.5%, "which we have not explained" | 0.7%: a new block now takes its total energy from its own kinetic energy. Magnetic fields and viscosity now run in comoving coordinates |
| 640 | In (R, z) magnetic fields run on the uniform grid | On blocks too, with viscosity and resistivity |
| 642 | Spherical coordinates are (r, θ) | (r, θ, φ) too |
| 739 | Options that do not apply are grayed out in the Setup dialog | Check against the interface before submission |
| 770 | The count of random setups | More since; see [Random testing](#random-testing-since-the-draft) |
| 803 | Radiation transport only without magnetic fields | Works with them on both grids (`55d2e4f`). Still not in comoving or curvilinear coordinates or in a shearing box |
| 814 | Future additions: the comoving waves of Berlok (2022) with pressure and self-gravity | Built. MESA profiles, the coronal mass ejection and the light curves are not |
| 1373 | Collapse into a sink: accretion at 1.33 and 1.22 times Shu's rate, momentum to 1.6e-2 | 1.35 and 1.19, momentum to 1.4e-6 (`61356fe`) |
| 836 on | Measured values from a run in Chrome 156 and later rows | The suite should be run once more and every value read from that run |

Still true, and easy to doubt: species exclude local timesteps for Newtonian gas (317); species, resistivity and spherical coordinates do not work with a field on a metric (376); one-dimensional runs take magnetic fields and implicit pressure on the uniform grid only (644).

## Natural groupings

The decision is open; this only notes what hangs together. The items under *Hydrodynamics*, *Mesh and time*, *Equations of state* and *Coordinates, cosmology and radiation* change or complete methods that the draft already describes, and several of them correct it. Particles, sinks and galaxies already have tables in its appendix. The evolving metric, relativistic stars and the lensed view form one subject with its own literature, and so do the two planet solvers. Boxes of four and more dimensions and fuzzy dark matter are each small and self-contained. They share only the page and the tools with the rest.
