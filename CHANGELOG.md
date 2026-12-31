# Changelog

What changed in each release of Shaderous. A release's section here is the body of its
[GitHub release](https://github.com/guillochon/shaderous/releases) and ships in the
[npm package](https://www.npmjs.com/package/shaderous). To cut a release, see
[docs/headless.md](docs/headless.md#releases).

## Unreleased

### Added

- **A forecast of the weather where you are.** The preset `local-forecast` starts the whole Earth's air from NOAA's newest analysis, fetched when the run starts, with the smallest cells, about 7 km apart, around a place of your
  choice (San Diego at first). The page pins its readout there and shows the hour that the run has reached by your clock. It can start up to ten days back, to compare a run with what the weather did.
  It takes the analysis at points every quarter of a degree, some 65 MB; `domain.globe.coarse` (*Coarser starting weather*) takes every half, 20 MB.
  Settings `domain.globe.flow` `forecast`, `back` and `cycle`; docs/numerics.md section 33. It is an experiment, and no replacement for an official forecast.
- **Clouds and falling rain.** Water that condenses in a planet's air can now make clouds that go with the wind, and rain or snow that falls at its own speed and evaporates in dry air (`domain.globe.clouds`), and the air can lose heat to space
  (`domain.globe.cooling`). Both are on in `local-forecast`: in the storm of December 31, 2026, its rain over two days now agrees with that of NOAA's 3 km forecast as well as the GFS's does. docs/numerics.md section 33, tests `air-clouds-reference` and `air-restart`.
- **A forecast that starts with the rain in the air.** With `domain.globe.regional` (*Start with observed rain*), a run of `local-forecast` in or near the contiguous United States starts from NOAA's 3 km analysis around the place, which takes in weather radar,
  with its clouds, rain and snow. It is off at first: in a test storm it brought back the light rain of the first hours around the place, but did not improve the two days' rain as a whole. It fetches some 75 MB more. docs/numerics.md section 33.
- **Use my location.** A crosshair button beside the latitude and longitude of `local-forecast` and `hurricane-atlantic` fills in where you are. The browser asks for permission when the button is pressed, and not before.
  Any setup that features a latitude and a longitude with `place` has it.
- **Air that speeds up and down.** Any globe with layers of air can now drop hydrostatic balance: the setting `domain.globe.vertical` (*Vertical acceleration*) gives each surface between two layers a speed up of its own,
  solved for in each column, so that cells of a few kilometers can carry updrafts. `local-forecast` uses it from the start; the other presets keep the balance. The new field *Wind, upward* shows it.
  Checked against the linear equations of a gravity wave and with a rising warm bubble (`air-rise-reference`, `air-rise-wave`, `air-rise-bubble`; docs/numerics.md section 33).

### Changed

- **The Coriolis force of a rotating frame follows the mass fluxes.** In a frame with the centrifugal force, on Cartesian
  cells, the force on a cell now comes from the mass that crosses its faces, not from its own momentum, so moving mass no
  longer adds angular momentum. MHD, implicit pressure and cut cells keep the old form. Runs in a
  rotating frame will differ slightly from earlier releases (docs/numerics.md section 22).
- **Self-gravity on the adaptive mesh is solved level by level.** Every step, each level now takes its boundary
  values from its coarser level's finished potential. All levels used to relax together, and the potential energy
  jumped after the mesh changed: in a common envelope on six levels, by over 1% where it now stays within 0.1%.
  Runs with self-gravity on an adaptive mesh will differ slightly from earlier releases. The setting `physics.levelsInOrder`
  (`ginorder` in links), turned off, brings the old way back (docs/numerics.md section 13).

### Fixed

- The sliders of a planet's preset that set its starting air, such as where the storm of `hurricane-atlantic` starts, now build the run again with it.

## 0.6.0 (2026-12-23)

### Added

- **General relativity around a black hole.** Gas, with or without a magnetic field, on the fixed metric of a
  spinning hole (Kerr-Schild), in 3D and in axisymmetric (R, z), on the uniform grid and the adaptive mesh with
  per-block timesteps. Relativistic MHD takes HLLE, HLLC and HLLD fluxes, on a metric and in flat space. The
  diagnostics give what falls through the horizon. The presets `gr-bondi` and `gr-torus`, with variants for spin,
  tilt, a magnetic field and an adaptive mesh, and the `gr-*` and `srmhd-*` validation tests; docs/numerics.md section 31.
- **Black holes and stars whose metric evolves.** Einstein's equations (Z4c, moving punctures) on the uniform grid and on
  refined blocks that follow the holes, alone or together with a star's gas. Presets: one black hole, two that collide
  head on, two that orbit and merge, and the waves that they send out (`black-holes-*`); a relativistic star that
  rings, collapses, moves, collides with another or orbits it (`relativistic-star*`). The diagnostics have the holes'
  masses and spins, the gravitational wave and the constraints. Checked by the `nr-*` validation tests.
- **Lensed view.** The volume view of a run in general relativity can follow light along its bent paths, so a hole shows
  its shadow and the far side of its disk (Lensed and Sky under View).
- **Boxes of four, five and six dimensions.** A solver for uniform boxes past three dimensions: barotropic or ideal gas,
  driven turbulence, walls, obstacles and a uniform gravity, in full or half precision. The page shows a cut that can be moved and
  tilted along the extra axes, or all of them at once (Hypervolume). Eleven presets, among them `driven-turbulence-4d`,
  `rayleigh-taylor-4d` and `torus-wind-4d`, and the `hyper-*` validation tests; docs/numerics.md section 34.
- **A long description for every preset**, behind "Click for more": what it shows, in plain language, then its setup and
  assumptions, then further reading. Setups of your own can have one (`about`).
- **Validation page:** the tests are in groups that collapse, with a summary of every run and a Stop button.
- **Weather on a planet.** The shallow-water equations over a whole turning sphere, on a Goldberg
  grid of up to 655,362 hexagons (and 12 pentagons) with no singular poles. A new Globe view with its
  cells, contours and a graticule, and a Flat map; fields for the wind east and north, vorticity,
  potential vorticity and divergence; diagnostics of angular momentum, enstrophy and the fastest
  wind; and the query tool on both views. What drives the weather can be set: the planet's radius and spin,
  heating (even, from a star that never sets, from a sun, or at the equator), drag, and random eddies.
  New tools: Storm puts down a cyclone in balance (with Shift, an anticyclone), and Dye colors the air.
  Five presets: `hot-jupiter-weather`, checked against Showman & Polvani (2011); `jupiter-bands`;
  `great-red-spot`; `planet-weather`, a planet of your own; and `jet-stream`, the unstable jet of Galewsky,
  Scott & Polvani (2004). The solver is checked against a float64 reference and the standard tests (the
  `globe-*` validation tests; docs/numerics.md section 32).
  The Setup dialog of a planet shows only the settings that its solver reads, on two pages, and previews
  the wind that the layer starts with and the depth that heating pulls it toward. Planets at the ends of
  the settings (very large, fast-spinning, strongly heated, winds faster than the waves) run on. `npm run random-test --
  --planets` draws random planets.
- **Rain and hurricanes.** Air in many layers can hold water: vapor that the wind carries, rain with the heat that it frees, a sea that evaporates, and
  mixing near the ground, after the simple physics of Reed & Jablonowski (2012). Two presets: `hurricane`, a weak storm over a sea at 29 °C that
  grows to 66 m/s in days, and `earth-rain`, the heated Earth with a belt of rain on the equator, dry belts beside it and faster jets, as in the test of
  Thatcher & Jablonowski (2016). New fields show the vapor and the rain. Settings `domain.globe.moist`, `sea` and `depth`; the `air-water-reference`, `air-cyclone` and
  `air-moist-climate` validation tests.
- **A planet as it looks from space** (Mode, From space). A planet with the Earth's land or with water in its air shows in its own colors: land and sea
  floor from a map six times finer than the solver's (sixty times, on the coasts of the western Atlantic), white clouds where the air is damp,
  the rain over them as a weather radar shows it, and the haze at the horizon. Tilt leans the camera of any globe toward the horizon. Setups and links hold
  both (`view.fromSpace`, `view.tilt`). The map, 3.6 MB, is fetched when the view is first opened.
- **A hurricane in the Atlantic, on a grid that crowds around a place.** The preset `hurricane-atlantic` starts a weak storm east of the Caribbean, in the trade winds and over the Earth's land. The sliders set
  where it starts, how deep it is and how warm the sea is. Any planet can now have its cells up to 10 times smaller around a place of your choice (`domain.globe.zoom`, `zoomLat`, `zoomLon`; the `air-zoom` validation test).
  Relief draws the coasts, and a setup can open with it (`view.relief`) and with the camera at a longitude (`view.yaw`).
- **Better storms.** On every planet with rain, the turbulence near the sea has a least strength, that of eddies 600 m deep, however thin the layers are, and wind, heat and vapor mix sideways where the wind changes
  sharply (Smagorinsky 1963). Moist air also takes less time a step.
- **Profiles on a planet.** The Profile tool and `profile()` work on the globe and its map: a line is an arc of a great circle, and its part behind the globe is
  hidden.
- **Planets: wind, relief, night, and saved states.** The globe and the map can show arrows of the wind, the relief of the land or of a layer's surface, and the night side,
  and the globe can turn as seen from space. One layer of fluid gets a graph of its mean wind against latitude. Export and Import state, checkpoints and `--from` now work on a planet: a run
  goes on from its file exactly (the `air-restart` validation test). Other programs read the file as a map of longitude and latitude.
- **Mountains on a planet.** The ground of a planet can be level, a lone mountain, or the Earth's land (from NOAA's ETOPO1), under one layer of fluid or under
  air in many layers. Two presets: `mountain-waves`, the wind over a mountain of Williamson et al. (1992), and `earth-mountains`, the heated
  Earth with Tibet, the Rocky Mountains and the Andes in the way of its winds. A new field shows the height of a layer's surface.
- **A planet's air, heated.** Air in many layers can be driven: heating toward the temperatures that a star would
  set, drag near the ground, and the mixing of columns that are warm below and cold above. Two presets: `earth-climate`, whose jet
  streams, trade winds and storms keep themselves going, with the averages of Held & Suarez (1994), and `hot-jupiter-layers`, the hot
  Jupiter of Menou & Rauscher (2009) with a jet of 1.2 km/s. Choosing another weather in the Setup dialog now brings the planet and the numbers it was made for.
- **A planet's air in depth.** For air in many layers, the view mode Atmosphere draws all of it over
  the globe, as fog or, with Contours on, as surfaces of equal value: jet streams as tubes, storms as
  columns. A slider exaggerates the height, 40 times by default. In links `airvol` and `airx`, in
  setups `view.airVolume` and `view.airHeight`.
- **A planet's air in many layers.** A new kind of weather, `storms`: 5 to 60 layers of dry air with
  temperature, in hydrostatic balance, that move with the air and hand it across standard levels
  (after Lin 2004). In the preset `storm-track` a gust of 1 m/s on the jets of Ullrich et al. (2014)
  grows into a line of deep storms in ten days, and in `great-red-spot-layers` (weather `deepspot`) Jupiter's great spot is a lens of
  spinning air, held together by a deep wind that can be turned off. The view is cut at a pressure or a height (`view.level`,
  `view.atHeight`; link keys `level`, `levelkm`), with the temperature, wind, height of the level and the pressure at the ground as
  fields. Section shows the mean wind and temperature against latitude and height, and the query tool draws the column of air over a place.
  Checked against a float64 reference, air at rest, balanced jets, and the storm of Jablonowski & Williamson (2006), as deep as in their four models
  (the `air-*` validation tests; docs/numerics.md section 33).
- **Cell boundaries.** A Cells checkbox beside the picture (`showCells`, link key `cells`) draws the
  boundaries of the grid's cells: in a slice, each at its own size on an adaptive mesh and curved on a
  spherical grid, and the hexagons of a planet, on the globe and on its flat map. The lines show where
  cells are more than about 6 pixels wide, and the status line says when to zoom in. In a slice, Blocks
  now draws crisp lines about three times as thick, so the two can be shown together or each alone.
- **Fuzzy dark matter**, contributed by Philip Mocz. A wavefunction of ultralight bosons evolved under the
  Schrödinger-Poisson equations on a periodic uniform 3D grid, with the spectral kick-drift-kick
  scheme and units (kpc, km/s, solar masses) of [jaxion](https://github.com/JaxionProject/jaxion).
  The FFTs run one axis at a time on whole lines in workgroup memory, ten passes a step, and the
  norm is held to its start once per batch, which float32 twiddles otherwise lose. The run belongs
  to a uniform grid as an evolving metric does: after each batch the wavefunction is drawn as a
  fluid (density, momentum, flow and gradient energies, potential), so the view, the diagnostics
  and the query tool read it as they read gas. A new view field, Phase. The preset
  `soliton-merger` is jaxion's soliton binary merger, made from the flow `soliton-binary` (boson
  mass, core radius, separation and phase). A float64 CPU reference (`src/reference/fdm.ts`) with
  unit tests, and three validation tests: free plane waves against the exact solution, the GPU
  against the reference, and a lone soliton.
- **A setup's opening volume view.** A setup document's `view` takes the volume view's camera
  distance (`dist`), density cut (`minRho`), fog opacity (`opacity`) and fog (`fog`), and its
  isosurfaces (`contours`, `nContours`, `surfaceOpacity`), as the View panel and links name them.
  A preset opens with what its document sets and the page's defaults for the rest. The soliton
  merger opens on three isosurfaces over the fog, with the camera close in.

### Changed

- **The page loads faster.** On a repeat visit the default setup takes its first step after about 0.9 s, where it took 2.9 s, and on
  a first visit over a slow connection after 8.5 s, where it took 22 s. The default page downloads 1.5 MB in place of 2.8 MB.
  Setups that burn, refine their mesh or evolve a metric gain 7 to 12 s on a first visit. Magnetic setups gain only on
  later visits. Presets compile when they are asked for, and tables and shaders load side by side.
- **A download that fails says so.** A table or a piece of code that does not arrive gives a clear message, and a table can be
  tried again.
- **The solvers share more code.** The uniform grid, the adaptive mesh, the boxes of four to six dimensions and the planets
  share what they do alike, in 890 fewer lines. The results are the same to the bit in every case compared, and the
  steps take as long as before.
- **Controls that a run cannot use are hidden.** A view control is grayed out only where another choice of view would make
  it work. The rest are left out: Blocks without an adaptive mesh, the units of a setup that has none, the volume view's
  settings in a plain 2D run, and the tools that the gas cannot take.
- **Diagnostics panel.** Its two columns differ by one row at most, and every label is drawn as a formula, those of sinks and
  bodies too. The exported CSV has the rows that the panel shows.
- The controls are grayed out while a preset loads, and hold the loading preset's settings.

### Fixed

- **Radiation with hydrogen and helium.** The Setup dialog refused radiation transport with the hydrogen and helium
  equation of state, which the solver can run.
- **Self-gravity's net torque on the adaptive mesh.** An isolated body's gravity gives it no net
  torque, but the mesh's refinement boundaries and the solver's lag gave it a small one, which
  slowly changed a binary's orbit: a double white dwarf's separation grew by 0.8% over ten
  orbits. It is now kept off the field, as the net force was (3D, isolated boundaries).
- **A rotating frame that follows a binary** now turns exactly as much faster or slower as the
  gas is told it does. At small timesteps the change a step makes was lost to float32 rounding.
- **`view()` while a movie records** applies at once, as its documentation says, so a script can move the
  camera. It waited until the recording ended.
- **A barotropic gas keeps its vortices.** It took the HLL flux whatever solver was chosen, which
  smears shear at the sound speed. It now takes the chosen solver, HLLC by default, as any other gas
  does. A balanced vortex at Mach 0.05 on 128² cells lost 26% of its kinetic energy in five turns; it
  now loses 7.4% with HLLC and 2.7% with the low-Mach HLLC (`globe-flat-vortex`). Isothermal and other
  barotropic runs will differ slightly from earlier releases. Boxes of four and more dimensions still
  take HLL for such a gas.

## 0.5.2 (2026-12-09)

### Added

- **Surprise me**, an orange dice button beside the preset menu. It loads a random setup that passes every option
  rule and fits the GPU memory setting (`gpumem`): the grid and the refinement levels are coarsened
  until the blocks and buffers fit, and a draw that cannot be made to fit is replaced by the next.
  Draws favor what is worth watching: the first presets of the menu, gravity, the equations of
  state, cooling, radiation, burning, relativity, and the kinds of body and built-in flows. A panel,
  at the bottom of the page that shows while the run loads and can be dragged by its title, says what is loading (the problem, the grid, the memory, the
  physics that is on); Esc or its close button dismisses it. The seed is in the setup's name, so
  Share keeps the draw. The generator is the random tests' (`src/setup/random.ts`).
- **Groups of sinks and sources.** The sink and source tools gain Count, Spread and Random: one
  click places Count of them within a circle of radius Spread (a ball in 3D), on a regular grid
  or at random, each with the full Flux and Mass. The brush previews the members. A group the
  run has no room for places nothing, and the source tool no longer drops its oldest source.
  A run now holds 256 sources and sinks of gas, not 8 (at most 32 of them moving, one per point
  mass). A cell tests only the sources that can reach it, sorted into bins of the box, so 256
  small fixed sources cost 7% of a step on a 256³ grid (tested one by one, 210%).
  The API's `tool('sink' | 'source')` takes `count`, `spread`, `random` and `seed`.
- **Move w/ gas.** A sink or source that is not Fixed, and the query tool's pinned tracer, can
  move with the gas: it feels every force a parcel of the gas feels there (pressure, magnetic,
  viscous, gravity), keeping any velocity of its own relative to the gas. Setup documents' mass
  parts take `withGas`, and the API's sink and source tools `withGas`. Four new validation tests
  (`with-gas-*`). See [docs/numerics.md §15](docs/numerics.md#15-point-masses-and-sinks).
- **ANEOS credits in the material menus.** Each material's choice names its model's Zenodo
  record (pyrolite, Fe85Si15, water, forsterite) on hover, and the menus' tips cite pyaneos and
  M-ANEOS, as M-ANEOS asks of those who use its tables.
- **Vapor and entropy in the giant-impact activity.** Activity 7 of
  [docs/teaching.md](docs/teaching.md) gains two steps: the vapor fraction and the specific
  entropy after contact, and what the shocked arm of rock tells about the disk.
- **Shock (Hugoniot) tests of the ANEOS materials.** `aneosHugoniot` and `aneosHugoniotAtUp`
  (`src/eos/aneos.ts`) give the states a shock reaches from rest. The tables' Hugoniots match
  ANEOS's own for all four materials (pressure to 1e-3 at the median, 2.5% at worst, to
  1000 GPa and more). Forsterite's matches the Z-machine shots of Root et al. 2018 (260 to 960 GPa)
  to 4%, 2.5% rms. A new GPU test, `aneos-hugoniot`, drives rock and water into a wall in 1D: the
  shocked state is the table's Hugoniot to 0.6%, and the shock runs at its speed to 5e-4.
  See [docs/numerics.md §25](docs/numerics.md#25-aneos-materials-and-planets).
- **IAPWS-95 test of the ANEOS water table** (`aneos_water_iapws.test.ts`): its saturation
  curve and critical point against real water's. The model's critical point is 9% too hot, its
  vapor pressure an eighth to a third of water's and its liquid up to 28% thin on the curve;
  the test holds these where they are, and the docs say so.
  See [docs/numerics.md §25](docs/numerics.md#25-aneos-materials-and-planets).
- **Planar impact (ANEOS)** presets: two slabs of rock (pyrolite), iron alloy or water meeting
  head on in 1D, with the impact speed (km/s) and starting temperature as sliders (the flow
  `aneos-shock`). The material between the shocks lands on its Hugoniot's state: at 4 km/s,
  rock at 141 GPa and the iron alloy at 322 GPa. **Rock in water** (`rock-in-water`): a rock
  disc in water carried across a periodic box at one pressure, the two-material interface of
  the GPU test `aneos-sliding-interface`.
- **Follow a live run.** A run on a cluster's GPU can be watched as it goes: the runner's
  `--stream URL` sends frames to a relay (`tools/stream/relay.mjs`, deployed at
  stream.astrocrash.net), and a page follows it from **Follow a live run** at the top of the
  preset menu (or a `?follow=` link; the API's `follow()`). Each viewer gets only what its view
  shows: the variables its field reads, finer blocks where it looks, at the level it can hold.
  The job packs and quantizes frames on the GPU while it steps (some 5% of a 3D run's time),
  sends only blocks that changed, and the relay shares replies between viewers. Run becomes
  Follow/Pause, the status bar gives the frame rate and how long since a frame, and says when
  the run is held writing a checkpoint. A menu beside the entry picks the rate, from 30 frames a
  second to one a minute. Record takes a movie frame each time a frame is shown. See
  [docs/headless.md](docs/headless.md#options) and [docs/api.md](docs/api.md).
- **Magnetic fields, viscosity and resistivity in (R, z)**, and a magnetic field on blocks
  there: constrained transport and the re-mesh take the rings' areas and edge lengths
  (`cyl-mhd-blocks`, `cyl-viscous`, `cyl-resistive`, each against exact solutions). Per-block
  timesteps now run in (R, z) on blocks without a field.
- **(R, z) runs shown whole.** The slice view shows the meridional plane across the axis, R from
  -R_max to R_max, with the components that change sign flipped on the far side (view key
  `mirrorImages`, on by default), and the volume view revolves the half-plane about the axis.
  The query tool and profiles cross the axis too. Display only: the run is unchanged.
- **Comoving coordinates: magnetic fields and viscosity**, on the uniform grid and on blocks,
  tested against exact linear waves (Alfven, magnetosonic, damped) from a float64 reference of
  Berlok 2022's equations, which also checks sound and gravity waves at γ = 5/3 and 4/3.
  Thermal conduction is still refused there.
- **The Layzer-Irvine energy check** of comoving runs (`layzerIrvine` in the diagnostics, LI
  resid in the panel): through the Zel'dovich pancake to its caustic the residual stays within
  0.5% (`cosmo-layzer-irvine`). See [docs/numerics.md §22](docs/numerics.md#22-rotating-frames-symmetry-and-coordinates).
- **Refinement on the radiation** (`mesh.refineRad`, link key `refrad`): with radiation on
  blocks, a radiation front is refined through transparent gas that asks for nothing itself.
  New tests `rad-flux-match` (a pulse in and out of fine blocks, energy kept to 1.6e-7) and
  `rad-blocks-refine`.
- **Spherical `.athdf` files are read.** A spherical run (uniform or logarithmic r, uniform grid
  or blocks, 2D or 3D) restarts from Athena++'s `spherical_polar` files and its own.
- **ANEOS entropy and vapor fraction** as view fields and probe, slice and stats variables; an
  **Icy world** preset (water over rock); planets settle as stars do, layer by layer, with
  start-up damping.
- **Validation against float64 solutions**: Gardiner & Stone's linear MHD waves in 2D and 3D
  (`mhd-linear-waves`, second order), a damped radiation-hydro sound wave (`rad-linear-wave`),
  and a Mach 3 radiative shock's structure against Lowrie & Edwards 2008 (`rad-shock-profile`).
  `sph-order` holds spherical runs at second order on logarithmic grids.
- **`tools/vram.mjs`**: the GPU's used and free memory (and on Windows its shared memory in
  system RAM), with `--need` to refuse a start without room.

### Changed

- **A checkpoint leaves the page ten times sooner.** On a 1,408-block 3D white dwarf (138 MB of
  arrays) the run was held some 45 s for each checkpoint, now 3 to 5 s. Two parts: the pressure of
  an equation of state solved for the temperature (Helmholtz, hydrogen-helium, ANEOS and the
  others solved cell by cell) is no longer worked out on the page's one thread (30 s there) but
  by the writer's thread while the run steps on, to the same numbers (`snapshotOut({ deferPressure
  })`, `fillPressure`); and the arrays come out as files the browser saves, 256 MB at a time
  (`snapshotDownload`), at 30 to 60 MB/s instead of 10 as base64 through the debugging protocol,
  which a page of an older build still uses. The files are the same as before but for HDF5's
  object times.
- **The runner steps on while a checkpoint is written.** The `.athdf` file is assembled and
  compressed by a worker thread once the state is out of the page, so the GPU, the steps and the
  live stream no longer wait for HDF5: on a 1,408-block 3D white dwarf (a 345 MB file) the main
  thread's longest stall while writing went from the whole write (16 to 115 s) to 0.1 s, and a
  5-minute run with a checkpoint every other output took 2,399 steps instead of 1,426. One file is
  written at a time (the next checkpoint, the last output and the runner's exit wait for it), as
  `NAME.athdf.part` renamed when whole; a failed write is logged at once and stops the run at its
  next output. The writer's thread ends with each file, so its memory (some 100 MB more than
  before while it writes) is given back, and no more GPU memory is used.
- **A binary is let go on a circular orbit after start-up damping.** While `physics.startDamping`
  holds the stars, a frame that follows the binary is now steered toward the rate at which
  self-gravity holds each star in orbit (`frame.balance` in the diagnostics). Before, the frame
  stayed at its starting rate, the stars crept inward, and they were let go onto an eccentric
  orbit: the 0.6 + 0.9 Msun white dwarfs' frame rate swung by 1.6% each orbit, now by 0.2%.
- **Hydrogen and helium equation of state at stellar densities.** Pressure ionization is now
  calibrated (an excluded volume per bound electron), and the free energy has degenerate electrons and a
  faded Debye-Hückel Coulomb term. Along Model S (OPAL) the Sun's pressure is within 0.9% rms and Γ1
  within 0.3%; against the CMS tables, within 8% above 3e5 K below 100 g/cm³.
- **Any hydrogen mass fraction** (`physics.eosParams.hheX`): six tables (X = 0 to 1) blended in X replace the
  solar and hydrogen pair.
- **Radiation transport works with the hydrogen and helium equation of state** (bracketed temperature
  solve; validation test `rad-hhe-equilibrium`).
- **Rock and water share a cell at one pressure.** A cell between two ANEOS materials reads each
  at its own density, moved to a common pressure (sound speed Wood's, energy the mass-weighted
  sum), where both were read at the cell's density and the lighter crushed. Faces between cells of
  different composition are first order, the update reads the composition the step leaves, and
  this holds in magnetized runs too. A rock disc carried across water keeps its pressure to 5e-5
  (`aneos-sliding-interface`, and `-mhd` to 1.7e-4) where it ranged from 0.2 to 12 times its own.
  The tables have 1048 densities (were 401), fine where solids reach zero pressure: the iron
  alloy's solid pressure error falls from 23% to 4e-4. See
  [docs/numerics.md §25](docs/numerics.md#25-aneos-materials-and-planets).
- **ANEOS shaders compile five times faster**, for the same arithmetic: the planet preset loads
  and steps in 52 s, not 240.
- **Per-block timesteps: a cycle is as long as its slowest block asks**, not always 2^K
  substeps at the dt set at its start; the magnetic field's cap on the bins is lifted.
- **Smoother play on large adaptive runs.** A long cycle of per-block timesteps is split across
  submissions with frames drawn between (15-25 frames a second where it was 2-5, the same step
  rate); isosurfaces are 2.5 times faster and drawn within a third of the GPU's time while the run
  plays; the slice view reads its color range back at most 30 times a second; fps counts frames
  shown.
- **Faster loads.** The self-gravity solver is built only for a run that uses it (a point mass
  alone loads in 6.3 s, was 9.2), a galaxy's potential is left out of runs without one, and a
  view-only page builds 15 pipelines, not 44. A preset picked from the menus opens on its own grid.
- **Closer views**: the volume view's camera comes 4 times closer, and the slice view zooms 4
  times deeper.
- **Radiation beside a beam** no longer ripples at the grid scale: the reduced flux's slope is
  limited by minmod. See [docs/numerics.md §24](docs/numerics.md#24-radiation-transport).
- The Refinement menu is greyed under a reference state, saying why; the X-point is refused
  beside a star or point mass, and the helium shell flow on anything but a white dwarf.

### Fixed

- **Forsterite's vapor fraction above 6300 K.** The view took a flat run of the compressed solid
  (7.8 g/cm³, 600 GPa) for the vapor dome, which put the critical density there, so all of the
  fluid hotter than 6300 K and below 7.8 g/cm³ counted as vapor. A dome is now looked for below
  10 GPa only. A new test checks every material's dome against ANEOS's own, from the
  critical point to 10 mbar (`aneos_dome.test.ts`, [docs/numerics.md §25](docs/numerics.md#25-aneos-materials-and-planets)):
  critical temperatures within one table node, and boiling points at 1 bar within 3 K.
- **Gas and radiation in a cosmological box.** In the pancake preset's units the quartic for the
  temperature fell below float32's range and the GPU lost it to subnormals (temperatures up to
  2000 times too high, and the run blew up). It is now solved for a^(1/4) T
  (`cosmo-gasrad-range`, `cosmo-pancake-radiation`).
- **Cold ANEOS rock carried across the grid kept gaining energy** (19% of its kinetic energy by
  t = 1.5): the tenuous-gas limits now only take energy away.
- **The page re-meshed at other steps than the API near checkpoints** (#27): steps held at a
  checkpoint are taken back.
- **Comoving MHD on blocks** dropped half of the expansion drag's energy without self-gravity.
- **`.athdf` files of refined spherical runs** recorded the finest level's radial ratio and
  placed refined blocks' faces as at level 0.
- **Checkpoints from a browser whose downloads fail** come out as base64 for the rest of the
  run, where they failed the run.
- **Play after an API `run(until)`** no longer ends the run at once.
- **Special relativity**: stats, slice, probe and snapshots give proper primitives.
- **A one-field view-only checkpoint** opens again, and the query tool reads it.
- **Typing in the setup search** shows in the box again.

## 0.5.1 (2026-12-02)

### Added

- **Classic test presets**, under *Shocks and blasts*:
  - *Shu-Osher*: a Mach 3 shock running into a density wave, in 1D, with a new `shu-osher` flow. At
    512 cells, at t = 1.8 the shock is at x = 2.4 and the short waves behind it peak near 4.5.
  - *Woodward-Colella*: two blast waves between reflecting walls, in 1D. At 512 cells, at t = 0.038
    the density peaks at 5.7 at x = 0.78 (on the usual [0, 1] axis), and mass and energy are kept
    to rounding.
  - *2D Riemann problems*: Lax & Liu's configurations 3, 6 and 12. Configurations 3 and 12 stay
    symmetric about the diagonal to 2e-5 of the peak density.
- **Two relativistic presets**, under *Special relativity*:
  - Del Zanna & Bucciantini's 2D Riemann problem (*Relativistic 2D Riemann problem*).
  - Martí & Müller's first blast wave run into a dense cloud (*Relativistic shock hitting a
    cloud*).
- **Astrophysical presets** made from parts that were already there:
  - *Bondi accretion* (Accretion disks): isothermal gas falling onto a point mass with a sink,
    in axisymmetric (R, z). Its accretion rate reaches 0.98 of Bondi's by t = 20.
  - *Bondi-Hoyle-Lyttleton accretion* (Accretion disks): a point mass in a Mach 3 wind tunnel,
    with a bow shock, an accretion line, and the flip-flop instability in 2D. In 3D at the default
    grid, the rate settles at about 0.3 of Hoyle & Lyttleton's.
  - *Star cluster* (Gravitational collapse): a Plummer sphere of 100,000 particles in
    equilibrium, whose virial ratio stays at 0.495 over ten crossing times, and the same sphere
    collapsing from rest into violent relaxation. These are the first presets with the `cluster`
    part.
  - *Shock hitting an interstellar cloud* (Instabilities): a cold cloud in warm gas of the
    two-phase interstellar medium, both in thermal balance, hit by a Mach 5 shock, with cooling
    and conduction, and without them.
  - *Blast in a stratified atmosphere* (Shocks and blasts): a blast halfway up 10 scale heights,
    stored against the column at rest (Reference state: Column).

### Fixed

- **Runs keep their symmetry across the diagonal**, to the bit. Before, a y face rounded
  differently from the matching x face: a compiler may fuse a multiply into the add after it, and
  the solver takes a y face's velocity components in another order. Every sum of squares and dot
  product in the step now adds its terms smallest first, so the order of the components no
  longer matters. The relativistic 2D Riemann problem was off by 5% of its peak density across
  the diagonal by t = 0.4, and the relativistic 2D blast by 3e-3. The Newtonian 2D Riemann
  problems and the Sedov blast, on the uniform grid and on blocks, were off by up to 2e-5. All are
  now exact, at no measurable cost. Magnetic runs keep their old sums for now.

## 0.5.0 (2026-12-02)

### Added

- **Special relativity** (Solver: Relativity; `physics.relativity`, link key `sr`): gas at any
  speed below light, c = 1 in code units, up to a Lorentz factor of 50, on the uniform grid and
  the adaptive mesh (with per-block timesteps) in 1D, 2D and 3D (docs/numerics.md section 29). The stored state is the conserved
  (D, S, tau) with the proper internal energy beside it; the primitives come from it in closed
  form, and from a bracketed Newton solve where a step makes a new state; the flux is HLLE. On
  the relativistic blast waves of Martí & Müller the GPU's density errors are those of a float64
  version of the same scheme (first blast wave at 512 cells 0.022, the second 0.076 with its
  shell peaking at 8.2 of 10.42), and with a tangential speed of 0.9 the shock runs within 0.5%
  of its exact speed. Cold fast gas, whose heat single precision cannot hold in the energy,
  takes its pressure from its entropy instead: a beam at W = 10 with eps = 1e-6 keeps its
  pressure to 0.3%, where without it the pressure is 100 times off. For the ideal gas with
  gamma at most 2, without gravity, burning or a magnetic field, so far; species ride on D, and
  optically thin cooling acts in the gas's own frame. The
  view shows the proper density and pressure, the velocity v, the relativistic Mach number and
  a new field, the Lorentz factor. The flux is the relativistic HLLC of Mignone & Bodo by default
  (it holds a contact at rest where HLLE spreads it), HLLE with the HLL choice.
- **Presets for it** (group *Special relativity*): Martí & Müller's two blast waves and the
  second with a tangential velocity of 0.9 (1D), a 2D blast, a relativistic Kelvin-Helmholtz
  layer, and a jet driven at W = 7 into gas a hundred times denser (bow shock, cocoon, backflow)
  with a cold variant at W = 10 whose pressure comes from its entropy, and one on the adaptive
  mesh at 2048 cells across; and a jet breaking out of a star, in 2D spherical (r, theta)
  coordinates, on the uniform grid and on the adaptive mesh (special relativity now runs in
  spherical coordinates); and the W = 7 jet as a round jet in axisymmetric (R, z) coordinates
  (special relativity now runs in (R, z) too, on the uniform grid and on blocks); and the jet
  breaking out of a star with a radiating cocoon and three passive species marking the jet's, the
  star's and the medium's gas (`sr-jet-breakout-cooling`); and both in 3D spherical
  coordinates on three levels of blocks (`sr-jet-breakout-3d`, `sr-jet-breakout-cooling-3d`).
- **Spherical runs in 3D**, (r, theta, phi) (`domain.geometry: "spherical"`, `ndim: 3`;
  docs/numerics.md), on the uniform grid and the adaptive mesh: the half of space x > 0 with
  cones about the poles left out (`domain.thetaCut`, default 10 degrees), so that a jet along x
  runs on the equator and never crosses an axis. Hydrodynamics, special relativity, species and
  cooling; the slice view draws the meridional or the equatorial half-disk.

- **A reference state** (Solver: Reference state; `physics.reference`, link key `ref`): the gas
  is stored as its difference from a state at rest in hydrostatic balance, built from the
  initial state, so single precision holds small pressure differences to their own size instead
  of to the size of the pressure (docs/numerics.md section 7). *Uniform* (no gravity) holds slow
  flow under a large background pressure: the Gresho vortex at Mach 10⁻⁴ keeps its velocity to
  13% on 128² cells and 4.7% on 256², where without it the error is 41% and does not fall with
  the grid. *Column* (a uniform field) holds a static atmosphere over any number of decades: an
  isothermal column with a density contrast of 10⁻²⁴ stays below Mach 10⁻⁸ for a sound crossing,
  where without it it falls apart past a contrast of 10⁻¹⁰. For the ideal gas with explicit
  pressure on the uniform grid, so far.
- **Presets for it**: *Deep atmosphere* (an isothermal atmosphere at rest over 40 scale heights,
  which stirs itself up within a sound crossing without the reference and stays still with it)
  and *Gresho vortex: gas at Mach 0.001*, each with the reference among its featured settings.
- **A convection preset** (*Convection*, under Instabilities): a layer steeper than the adiabat,
  built in the grid's own hydrostatic balance and stored against its reference column, whose
  seeded cells grow into convection at about Mach 0.1 (Mach 0.3 at a superadiabatic excess of
  0.1, 0.0075 at 10⁻⁴; the speed goes as the excess's square root). Below an excess of about
  10⁻⁴ on 128 cells the scheme's own error in the buoyancy drives the flow instead
  (docs/numerics.md section 7): deep stellar convection is not within reach yet.
- **Density along the adiabat** (Solver: Density along the adiabat; `physics.isentropicRecon`,
  link key `isen`; on by default): for the ideal gas, the density is reconstructed from each
  neighbor brought to the cell's pressure along the adiabat, as the balanced reconstruction does
  the pressure along hydrostatic balance (docs/numerics.md section 8). The density reconstructed
  as it was put the faces of a stratified layer off its adiabat by about (dx / H)², and a
  layer stable by 10⁻⁵ of the adiabatic gradient convected at Mach 0.008 on 128 cells, gaining
  20 times its kinetic energy. Now a layer at the adiabat gains 2 times instead of 14 by
  t = 1000, and one convecting at an excess of 10⁻⁴ keeps convecting (10 times its starting
  kinetic energy) where with the plain density it dies away. Across shocks, in reaction zones
  and in fast infall it would do harm (unchecked, a Sedov blast 1.7 cells out of round, the
  Evrard collapse's energy drifting 4.8%, a detonation slowed 1.2%), so what it changes is
  bounded there, continuously, rather than switched off: switches turned rounding into a
  difference of method (a Sedov octant differed from the whole box by 1.5e-5), and weights fed
  back at shocks (a sink's converging flow lost its symmetry, 5e-3 in 64 steps). The blast is
  1.07 cells out of round (1.10 before), the collapse drifts 0.31% (0.23%), the detonation's
  speed is off 0.075% (0.12%). With a symmetric limiter (MC, van Leer, minmod) a cell's lower
  face had taken the plain density and its upper face this one; both take it now. Results of
  ideal-gas runs change.

- **Several profiles at once.** Each line the Profile tool places is added to those on show, up
  to six, each in a colour of its own and numbered; their plots are overlaid in one panel, one
  field for all, and hovering the plot reads every line at that distance. Each line can be
  swapped end for end or removed in the panel; its CSV numbers the lines. The API's `profile`
  reads any of them (`line`) and adds one (`show: 'add'`).
- **More fields along the same profile lines:** the panel lists the fields plotted, a row each
  with its line pattern, its menu, its log switch and a button to remove it; **+ Field** adds
  one, as many as the run offers. The first is solid against the left axis, the second against
  an axis on the right, the rest on scales of their own. Hovering reads every field on every
  line, the CSV has a column a field, and the link carries them (`proff`, `profsp` and
  `proflog` take lists).
- **Profiles in the shareable link:** `prof` (the lines' ends), `proff` (the field), `profsp`
  and `proflog`. A link opens with the lines and their panel on show.
- **Profiles from the command-line runner:** `--profile NAME:FROM:TO[:FIELD,..]` writes a field
  along a line at each output, as JSON, `.npy` or CSV (`--profile-format`), with `--profile-n`
  samples.
- **Up to seven levels of refinement** (docs/numerics.md section 17), from five: 128 times finer than
  the coarsest grid, for problems whose interesting part is small against the box. A level needs
  a whole 16-cell root block per side (7 levels from 2048 cells across). 3D grids go to 4096³ at
  the finest, adaptive only; the leaf index (64 MB there) is counted in a grid's memory. A 2D
  Sedov blast on one root block, 7 levels deep, matches the similarity solution to 0.3% and the
  same blast on 4 levels exactly (validation `amr-seven-levels`).
- **Longer local timesteps:** `tbins` 4 and 5, blocks stepping up to 16 and 32 times the
  smallest step (validation `amr-time-bins-32`). With self-gravity they stop at 16: over 32
  substeps an Evrard collapse lost four times the energy it does with one timestep.
- **The Setup dialog's grid menus adjust each other.** Every resolution and number of levels can
  be picked; one the other cannot hold changes the other (more levels than the resolution has
  room for raise it; a grid too large for the GPU memory lowers the resolution, or raises the
  levels), and such choices are marked with an asterisk whose tip says what will change.
- **A warning when a crash has cut the GPU memory budget.** Under the status line, in amber:
  the budget in force against the automatic one, and a click opens Performance. Auto there now
  also forgets the crash and restores the full automatic budget (before, a lowered budget stayed
  until the user typed a value).
- **A field profile for the fields inside stars** (`field.taper`, *Field profile* in the star's
  field): the dipole and the random field can now fall off as the square root of the pressure,
  as Guillochon & McCourt's do, so the plasma beta stays about the central one out to the
  field's edge. With the pressure (as before, and still the default), the beta of a white dwarf's
  outer layers is thousands of times the central one, and gas pulled off the surface carries
  almost no field.
- **The field inside a star in a binary fills the star as it settles.** A star settled in the
  binary's Roche potential is stretched toward L1, past where its round profile has pressure,
  and the dipole's and the random field's taper stopped at the round star's edge: a donor near
  filling its lobe started with no field in the tip at L1 that becomes the stream. The taper now
  follows the star as it will settle, solved before the run in the settling's own balance
  (about 1.5 s a star).
- **One-dimensional runs** (`dim=1`): a row of cells, drawn repeated across the axis. On the
  uniform grid and the adaptive mesh, in curved geometries, with gravity, species, burning,
  cooling, viscosity, conduction, compressive driving, comoving coordinates, magnetic fields,
  implicit pressure, the liquid, radiation, walls, pistons and inflow. Uniform grids go to
  262,144 cells (past 2048 on blocks with no levels), and zoomed in far enough every cell is a
  pixel. Brio-Wu matches the published plateau; the radiative shock agrees between 1D, 2D and
  refined blocks.
- **Particles** (docs/numerics.md section 27): light tracers and particles with mass on the
  uniform grid and on blocks, stepped kick-drift-kick with the gas, pulling on the gas, on
  one another and on point masses (momentum conserved), with totals in the diagnostics. A
  `cluster` setup part places a Plummer sphere or a uniform ball. The query tool's tracer is now
  a light particle, no longer one of the 32 point-mass slots.
- **Sink particles made from the gas** (`physics.sinks`): a cell at the finest level above the
  threshold (the Jeans density at four cells, unless given), at a potential minimum with
  converging flow, makes a sink, which then accretes the bound gas within its radius. The same
  sinks run to run. The query tool reads a star's mass, accretion rate and luminosity; the
  diagnostics give the stars' count, mass, efficiency, accretion rate and luminosity.
- **Star-forming molecular clouds**: 1000 M☉ of 10 K gas in a 3 pc sphere, stirred at virial
  parameter 1, refined on the Jeans length, in pc and km/s. Variants: *Magnetized* (a
  Kolmogorov tangled field at plasma beta 0.1, `cloud-field` part, with an optional uniform
  field), *Radiating* (Bell & Lin's ice-grain dust opacity, a solar molecular composition, and
  sinks that release their accretion luminosity into the gas) and *Magnetized, radiating*. The
  turbulent cloud puts 88% of its mass in sinks by two free-fall times (validation `cloud-sfe`).
- **Radiation transport with a magnetic field**, on the uniform grid and on blocks (validation
  `rad-mhd`).
- **Galaxies**: a `galaxy` part (logarithmic halo, Miyamoto-Nagai disk, Hernquist bulge, and
  optional spiral arms in the pattern's frame), and a `galaxy-gas` flow in equilibrium with it,
  self-gravitating, with a hot halo. A `galaxy` cooling module (Koyama & Inutsuka to Rosen &
  Bregman), stochastic star formation by the Schmidt law, and supernovae delayed 3-40 Myr by the
  stars' age. The disk and bulge can be live (`live`: 2.5 million particles). Presets under
  *Disk galaxy*: axisymmetric and spiral shocks (2D and 3D), self-gravitating gas, a star-forming
  interstellar medium, and live stars with gas or with the star-forming medium.
- **Large particle sets drawn as starlight**: past 250,000 particles, each is one pixel adding
  its mass to the projected surface density, the same at any zoom, every particle drawn
  (2.5 million cost 3 ms a step). Particles with mass are drawn fainter the more there are.
- **Refinement zones** (`mesh.zones`; the Setup dialog's Mesh page): spheres, shells and cones
  about L1 or a star kept at the finest level whatever their gas, with tiers that say which
  give up blocks first when the budget runs out. *Add binary zones* places the set for a binary.
- **Start-up damping** (`physics.startDamping`): every cell's velocity damped at a rate that
  falls smoothly to zero, so what settled stars are still out of balance with is taken away
  while small instead of ringing through the run.
- **A star field's edge as a setting** (`field.cut`): the fraction of the central pressure where
  a dipole or random field stops (0 for the surface; it was fixed at 1%).
- **The cell's equations in the pinned readout**: the mass, momentum and energy equations the
  run solves, with only the terms that are on (fluxes, pressure, gravity, cooling, frames,
  damping zones, sources and sinks, expansion, MHD, burning, radiation, species), each colored
  by its size against the largest, with a sum that shows when terms balance; sparklines and CSV
  export. Runs that burn add a graph of the network's 13 nuclei and 16 reactions at the cell,
  with each reaction's net rate. On phones the readout is a sheet along the bottom.
- **Twelve presets with exact solutions** from ExactPack, each checked against its solution
  (validation `exact`): Riemann problems (Einfeldt 1-2-3, stationary contact, slow shock,
  shock-contact-shock, LeBlanc), the Noh implosion, the uniform collapse, Coggeshall, Mader and
  EHEP, with the open faces held at the exact solution.
- **A search box over the preset menu**: a fuzzy match on presets and their variants ("kh",
  "tidal full"), closest first; the magnifying-glass button opens it ready to type.
- **Tool hotkeys**: M V T O B G S K R Q P pick up or put away each editing tool; the letter shows
  on hover.
- **Share shows a QR code** of the link, for a phone, with the link in a field to copy by hand
  when the clipboard refuses.
- **Smoother isosurfaces**: a jump across several contour levels within a cell (a planet's
  edge) is drawn once at its middle, instead of in terraces following the cells. While a brush
  tool is in hand, the curve where its ball meets each isosurface is drawn.
- **A frame that follows a gas-only binary** also holds its center of mass at the origin.
- **A burning watch** for helium and carbon-oxygen runs: with species he4, c12 and o16 the run
  stops when a step's nuclear energy passes `switchAt` of a cell's internal energy, and
  `--from FILE --switch-burn` restarts it with all thirteen species.
- **Headless runner**: the page's WebGPU errors and warnings go to the log, a WebGPU error or a
  lost device stops the run at once instead of hanging, and `SHADEROUS_CHROME_ARGS` adds Chrome
  switches.
- **A hybrid burning step** (`physics.burn.tables`, on by default): the network's step is
  blended with tabulated paths, carbon and oxygen burning along eight self-heated paths and
  silicon burning along a constant-temperature path, with smooth bands between them and the
  network for what is left (short steps, ignition and helium-rich fuel stay with it). The
  tables ship in the package (11 MB gzipped). A detonation at 1024², 600 steps takes 6.2-6.5 s
  with the tables, 13.4 s with the network alone; against the prototype, 384 single steps
  agree to 1.6e-4 (L1) at most, and Ni56 spreads across steps match.
- **A residual burning network** (10 layers of 128, each layer after the first added to its
  input), trained on data that includes the ions' Coulomb energy, as the simulator's equation of
  state does by default. It replaces the shipped 4 x 130 network.
- **A color map menu** with a preview of each ramp, an invert switch and 13 more ramps (jet,
  rainbow, bone, copper, RdBu, RdYlBu, Blues and others); the ramp is saved in links and setups.
- **Searching the Setup dialog**: a preset search above the presets (a setup matched by name,
  group or description brings all its variants), and a settings search that lists what matches
  in place of the pages, each setting editable there with a link to its own page.
- **Checkpoints of runs with particles can be written compressed** (HDF5 refused the
  particles' dataset without chunks, which stopped a galaxy run at its first checkpoint).

### Changed

- **Local timesteps are automatic by default** (`tbins`, choice *Automatic*): cycles of up to
  16 substeps, paused while they save too little; not with self-gravity, obstacles or particles.
  A 5-level 3D Sedov run to a fixed time takes 56% less.
- **Refinement checks are pipelined**: the steps after a check run while its answer comes back
  from the GPU, instead of waiting for it. A 6-level 2D Sedov run takes 37% less time, a 3D
  Evrard collapse 30% less.
- **Block outlines are off by default** in the view (the Blocks checkbox and `blocks=1` still
  show them).
- **Firefox draws at the display's full rate while a run steps** (40-48 frames a second before
  on a 144 Hz display, 144 now).
- **A new logo**, and a sandbox preset (*Shaderous logo*) that blows gas over the wordmark.
- **The volume view's ray-marcher is compiled only when a 3D run needs it**, and only its own
  (the uniform grid's or the mesh's): 1.3 s less on a cold shader cache before the page opens.
- **Supernova ejecta cap the temperature.** Stars return `snReturn` of their mass with the
  energy, so energy landing in near-empty gas heats the ejecta too: about 2e8 K instead of the
  1e10 K a galaxy run reached.
- **Recording** loads the simulation first when none is loaded, and Run and Step stay disabled
  for the whole movie.

### Fixed

- **A run no longer falls to one step a batch** (a tenth of its speed, until paused and played
  again) after the window comes back from the background or the view is zoomed: the steps per
  batch now come from GPU timestamps of the steps themselves, where the device has them, not from
  when the browser reports work done, which counted the frames drawn and the GPU's idle waits.

- **Relativistic runs on the adaptive mesh** no longer grow small blasts in near-vacuum (a 2D
  blast at 2048 finest on 3 levels, in its emptied center): cells made by refining fast hot gas,
  whose heat is a small difference of its conserved energy and momentum, are checked against
  their neighbors and take their parent's state where interpolation would invent heat. Gas held
  at the speed limit no longer turns the excess kinetic energy into heat either.
- The scan that finds which bindings a pass uses (gpu/reach.ts) took the `/*` of a line comment
  ("cooling/*.wgsl" in hydro/common.wgsl) for the start of a block comment. Nothing closed it
  until now, so nothing was dropped; any later `*/` in a shader would have cut the uniform block
  out of every particle pass's bindings, and every 2D and 3D run would have stopped at its first
  step.
- Building a run on a GPU that shares the system's memory (Apple silicon, most Intel GPUs) no
  longer takes about twice the GPU memory setting. WebGPU cleared each atlas texture through a
  staging buffer of its whole size, all at once, out of the system's memory: at 8 GB the
  browser's GPU process peaked at 14.9 GB on an Apple M-series Mac. There the atlas textures are
  now cleared by a render pass: 9.0 GB, and steps no slower.
- The predictor's positivity fallback checks each face's density as it will be, signed, rather
  than the cell's density less half the largest increment either way. With the density along
  the adiabat, the face below a cell in a column at 0.6 cells per scale height rises to twice the
  cell's density; read as a fall, it put every cell at first order, which drops the balanced
  pressure increments, and the column, at rest within 10⁻⁵ of the sound speed before, rose at
  Mach 5 in a sound crossing (now 1.5×10⁻⁶).
- The third-order reconstruction judges smoothness at any scale. Its test squared 1% of the
  density (or pressure) and floored that at 10⁻³⁰, so every difference below about 7×10⁻¹⁶ counted
  as smooth and was left unlimited, however steep, and above a scale of 2×10¹⁹ the square
  overflowed to the same effect. Gas thinner than about 10⁻¹⁶ in code units fell to first order
  at its first step: a column at rest stirred itself up to Mach 0.24 wherever it crossed that
  density. Where the square is an ordinary single-precision number the arithmetic is as before.
- Limiters tell a same-signed pair of differences by their signs, not by their product. The
  product of two differences below about 10⁻¹⁹ underflows single precision to 0, which read as
  opposite signs and limited the increment to nothing: with the smoothness test above now
  reaching such thin gas, every cell of an atmosphere thinner than that went to first order in
  density, and a column at 1.2 cells per scale height from 5×10⁻¹¹ down rose at Mach 15 in a
  sound crossing (0.87 now; 0.80 before either change). The same test in the other limiters, the
  adaptive mesh's prolongation, the species' and radiation's slopes is changed alike.
- **Gas at rest about a point mass stays at rest.** The point masses' pull on the gas was taken
  at each cell's center, while the balanced reconstruction holds a cell's pressure against the
  differences of their potential between cells: the two differed by a third derivative of the
  potential times dx^2, which stirred an isothermal atmosphere about a mass softened over one cell
  to Mach 2e-3 where the potential was only a hundredth of c^2 deep, and to Mach 0.1 at one c^2
  (the point-mass map of hydro-proofs). Wherever the balanced reconstruction is on, the kick is
  now the centered difference of those same potential differences, on the uniform grid, on
  blocks and with a field, and the masses are given back the same: the atmosphere stays below
  Mach 1e-6 at a hundredth of c^2 and 4e-5 at one c^2.
- **A movie's frame holds no longer touch the clock.** Banking a held step, of no length, folded
  the compensation of the clock's summation into its time.
- **HLLC is exact at rest.** It formed its star state's density as rho (S - u) / (S - S*) and
  the flux from that less rho, which at a face at rest is rho S / S - rho: up to 10⁻⁷ of the
  density, every step, carried up a stratified column by waves that grow as the gas thins. It
  now forms the difference as rho (S* - u) / (S - S*), zero there (and likewise the momentum and
  energy). The Rayleigh-Taylor layers at rest stay exactly still with the density along the
  adiabat, which they did not with the old form. Results of every HLLC run change at the
  rounding level.
- **Stars load in seconds.** A white dwarf's initial conditions asked the tabulated equation of
  state for the same ambient gas's energy in every cell (91% of a 0.6 M☉ dwarf's box at 128³):
  it now remembers its last answers, exactly, and a run with species keeps one equation of state
  a composition instead of one a cell. A giant's cored envelope is solved by regula falsi
  instead of nested bisection, to the same digits. The white dwarf preset loads in 9 s instead
  of 28-36, the white dwarf collision in 3 s instead of 21, the common envelope in 10 s instead
  of 22-28; what is left is mostly compiling shaders.
- **White dwarfs are built at their true radius.** The cold white dwarf a setup starts from was
  integrated with a sound speed missing a factor of the equation of state's density scale
  (0.98 in white dwarf units), so every one was built too soft: 3% too small at 0.6 M☉ and 5% at
  0.9 M☉, and 18% too dense at the center of the 0.9 M☉ one. The grid's settling was right all
  along and puffed each star back out to its true size, but everything taken from the built
  star was not: a binary's `fill` placed the orbit from the small radius, so a donor's true
  fill was 3-5% above the one asked for, and refinement zones sized by the star's radius fell
  short of it.
- **Steep atmospheres under a lid stay at rest.** The lower bound on face pressures now follows
  hydrostatic balance. At a reflecting wall it had raised the balanced wall pressure of a column
  with fewer than 2 cells per scale height, and the top cell fell at Mach 0.002 to 0.08 in a
  sound crossing; it now stays below Mach 10⁻⁴ down to h = 0.6 (docs/numerics.md section 8).
- **Self-gravity on the adaptive mesh no longer pushes a body on itself.** A body moving across
  the mesh felt its own pull from where it had been, and refinement boundaries pushed it too: a
  0.6 M☉ white dwarf at 0.05 lost 2e-3 of its momentum per unit time. Its net force is now kept
  at zero.
- **A recorded run is the same as an unrecorded one.** A movie's held frames counted toward the
  refinement checks, so recorded runs re-meshed at other steps, and right after a re-mesh a held
  step rewrote the new cells' internal energy. Re-meshes now land at the same step in every run,
  and a held step leaves every cell as it was.
- **Session logs replay runs with local timesteps exactly.** Their pauses depended on timing and
  are now logged.
- **Large adaptive runs no longer hang.** The network burn past 16,383 leaves, and a 2D mesh
  with a magnetic field past 65,535, went over WebGPU's dispatch limit and waited on work that
  never ran.
- **The headless runner writes large .athdf files** (hundreds of MB) from any page, and no
  longer keeps every call's result, which ran it out of memory.
- **The Jeans floor no longer works on the gas's heat.** Cells it held up were drained to the
  pressure floor or heated; their heat now follows its own adiabat.
- **A run a script drives shows as running**: the status line says so and Run is held.
- **No batch clock on Metal.** Timestamps around every batch of steps made Chrome lose the
  device within seconds on an Apple M4 Pro ("Insufficient Memory"); the clock is off on Metal,
  and anywhere it gives up if its readings are not sensible.
- **A device lost for want of memory is learned from, once**: the automatic GPU budget drops
  below what the run held and the setting is dropped, but a repeat crash at the same size no
  longer halves it again, and a run holding under a quarter of the default budget is not
  blamed.
- **Fixes from 700 randomly drawn setups** (seeds 20000-20499, 30000-30259, 32000-32499): a
  Jeans floor with an infinite adiabat, stars formed in closed boxes, an obstacle in a shearing
  box, a random cloud field cut by a periodic face, units left out making every unit NaN, gas
  faster than light under special relativity (the check now samples the initial state), and
  more; each now refused by the setup check or fixed.
- **The burning watch's C/O rate** now includes the heavy-ion reactions' proton exits: it was
  1.78 times too low, so a run could switch to all thirteen species late (0.98 now).

## 0.4.0 (2026-11-23)

### Added

- **Releasing a followed frame after a merger** (an orbit's `release`). A frame that follows a
  binary keeps the axis of its mass; once one star is torn apart over the other there is no axis
  left, and the frame turned at random (in a 1024³ double white dwarf its rate fell from 0.36 to
  0.07 as the donor came apart, and was back at 0.13 two time units later). Released, it watches
  how much the mass still looks like a binary (e, its quadrupole over its moment of inertia in
  the orbital plane: 0.90 to 0.94 for that pair before it merged, 0.2 to 0.4 after), and as e
  falls from 0.7 to 0.3 it hands over from keeping the axis to slowing down by its starting rate
  per orbit; once stopped, the run carries on in an inertial frame. In a merging pair of
  polytropes the released frame stopped an orbit after the merger and the remnant stayed compact
  and centered, keeping 68% of the mass in the box, where the frame left following swung between
  -0.22 and 0.47 and 52% stayed. A checkpoint saved before the release is released when loaded
  with it set. The diagnostics' `frame.release` says how far it has got.
- **Opening a checkpoint for viewing only** (docs/architecture.md, "Viewing a checkpoint too large to run"), for runs too large to continue
  on this device: "Open for viewing" in the page, `viewAthdf()` in the API, `load_athdf` with
  `view: true` in the MCP server. The file is read in parts, never copied whole (files past
  WebAssembly's 4 GB open), its finest levels merged into coarser ones until it fits the GPU
  memory budget (mass and momentum kept, the magnetic field divergence-free), and shown by a mesh
  that holds only what the display reads, about a quarter of what running it takes. It does not
  step. Where that keeps more of its levels, it holds only the field shown (about 0.1 MB a block
  in 3D), worked out on the GPU from the file and read again when the field changes; probes then
  read the file's own cells. Field lines load the face field when turned on. Uniform-grid files
  open too, downsampled by twos if they must be. A 3.5 GB magnetized double white dwarf
  checkpoint (19,419 blocks to level 5) opens whole in the default 2.5 GB budget in about 35 s,
  another field in about 20 s, and with field lines at level 4.
- **Wind tunnels and bodies from mesh files** (plans/wind-tunnel.md). Obstacles may be read from
  STL, OBJ, PLY, glTF and GLB files (a `mesh` shape; airfoil `.dat` and SVG outlines for 2D),
  given beside a setup document, through the MCP server's `dir`, by URL, or dropped on the Setup
  dialog, which keeps them in the browser. The diagnostics report the force and torque the gas
  exerts on each obstacle, exactly the momentum its walls took (`bodies`; test `force-balance`
  to 5e-6), with drag and lift coefficients in a `tunnel`: a part that sets an inlet, an outlet
  with a sponge, the sides and floor, and the gas (the liquid with implicit pressure below Mach
  0.3). A rotor can be run in its own frame (`rotor`), now that the liquid's implicit pressure
  runs in a rotating frame. Spheres and boxes can move on the uniform grid (`motion`: spin,
  slide, swing, path), pushing the gas with mass conserved. A preset, `wind-tunnel`, puts a
  car-like body in a tunnel. The cylinder at Reynolds number 100 gives a drag coefficient of
  1.38 extrapolated (published 1.32 to 1.35, with 3% blockage).
- **Stars in binaries, and Roche lobe overflow.** A `binary` orbit may now hold stars as well as
  point masses: a star and a point mass, or two stars. On a circular orbit its stars start
  tidally locked and settled in the Roche potential (the grid's, the point masses' and the
  centrifugal term), stretched toward their companions, each out to its L1 point. `fill` sets
  the separation from how full the first star is of its Roche lobe (Eggleton 1983), and
  `corotating` runs in the frame turning with the orbit, where a binary in balance stands
  still; with `track` the frame follows the orbit as it changes, keeping the axis of the binary's
  quadrupole in place, with the Euler force of its changing turn. Two stars held still in a
  followed frame keep their orbit; moving across the grid, the same pair spiraled in. The setup checks warn of a star that overflows its lobe from the start. A new preset,
  **Roche lobe overflow**: a Sun-like star pouring gas through L1 onto a 3 solar mass black hole,
  stably, in a stream that winds into a disk; and its variant **Two stars**, a Sun-like star
  filling its lobe beside a 0.6 solar mass star, both resolved. A circular binary's orbit is
  found as its stars settle, from the settled stars' own pull: at the point masses' rate two
  stretched stars fell together (a separation 3.1% smaller by t = 10; now 0.1%).
- **Rigidly rotating stars**, settled with the centrifugal potential, and a preset
  **polytrope-rotating**.
- **Partly filled cells** (`physics.cutCells`): obstacles at rest cut the uniform grid's cells
  for the liquid with implicit pressure, with the wall's shear taken off the wall and small cells
  redistributed. Drag and lift converge toward the reference values where the staircase walls
  did not (a NACA 0012 at Re 1000, the cylinder at Re 40). Built-in bodies `naca0012` and blade
  sections; a **wind turbine** preset, a three-bladed rotor in its own frame with its power
  coefficient. Obstacles refine the adaptive mesh from their own shapes (`refine`,
  `refineBand`, `refineLevel`), so parts thinner than a coarse cell stay whole.
- **More combinations of physics.** Radiation transport with implicit pressure; species in
  axisymmetric and spherical runs; species that set the equation of state under implicit
  pressure and with MHD on the adaptive mesh; the Jeans floor and Jeans refinement in comoving
  coordinates (in proper lengths); axisymmetric runs mirrored across z = 0; any number of stars
  under mirror symmetry. Each has a validation test.
- **A magnetized double white dwarf** example setup, and Slurm scripts for chained runs on a
  cluster (resubmitted from checkpoints, requeued jobs resuming, checkpoints kept per stretch of
  simulated time).
- **The command-line runner**: `--from FILE.athdf` carries a run on from a checkpoint; several
  views per output, `--overlays` (color bar, axes, status line), a wall-clock budget,
  checkpoints on their own schedule; the adaptive mesh's status (blocks, a full budget) in
  `diag.jsonl` and `state()`; `SHADEROUS_DIST` serves another built page. Checkpoints of
  gigabytes: the runner and the MCP server write and read the .athdf file themselves, array by
  array, past the browser's memory.
- **Setup checks** refuse many more setups that could not run (found by randomized testing of
  setup documents drawn from the option table): equation-of-state constants and table scales
  that do not fit 32-bit numbers in the units chosen, a gamma of 1 outside the barotropic gas,
  flows without what they need (units, a star, their species), a star with G = 0, uniform
  fields with a divergence of their own in (R, z) and (r, θ), and others.
- The view turns with a rotating frame; the block grid draws derivative fields from the state
  shown; presets are grouped by what they model.

### Changed

- **Faster steps.** Equations of state that iterate or read a table keep each cell's primitives
  from the timestep pass on the uniform grid instead of converting the state at every load
  (`physics.storedPrims`): a 3D white dwarf with the Helmholtz gas about 3 times faster on an
  A100, an ANEOS planet 2.7 to 3.9 times. The Koren reconstruction skips its limiter where the
  flow is smooth (4 to 9% a step). Shaders compile faster where the equation of state is
  costly.

### Fixed

- HLLC and its low-Mach version take the HLL flux where gas too cold for its wave speeds gave
  0 / 0 (every flux NaN), and HLLD takes HLLE where the contact speed rounds onto a fast wave.
- The Helmholtz equation of state starts Newton's iteration for thin hot gas from the ideal gas
  and radiation; below its tables' densities the solve by pressure returned up to 1e5 times the
  energy, and stars' thin surroundings could run away to NaN.
- Radiation pushes the gas by the absorbed share of the flux: in thin gas the difference it took
  rounded to nothing or to noise, depending on the GPU's compiler.
- Implicit pressure takes gas at zero pressure (its sound speed from the pressure floor).
- The helium-shell ignition flow requires the Helmholtz gas it uses.

- Opening a checkpoint for viewing picks a level the GPU's atlas can really hold: it planned
  against the memory budget's bytes alone, but the atlas is a cube of slots (and, with a magnetic
  field, was bounded by a flux register a view does not use), so a file just under the budget
  failed with "the mesh has no leaf at level ..." and was drawn with holes. If the GPU makes a
  smaller atlas than asked, the view is planned again against it.
- A view's field lines no longer flicker "Reading ... and the magnetic field" without end: the
  reader's WebAssembly memory could run short of a 60 MB run for the faces after many reads, and
  the page tried again every frame. The faces are read 128 blocks at a time, a reader that runs
  short starts over in a fresh worker, and a read that still fails says why once.
- Turning on a view's field lines keeps the view as it was (a volume stays a volume): the file,
  opened again with its face field, reset the view as for a file just opened.
- The command-line runner starts `diag.jsonl` empty: a second run into the same folder appended
  its diagnostics to the first run's.

## 0.3.0 (2026-11-19)

### Added

- **Frames and coordinates.** Rotating frames, mirror symmetry (half, quadrant and octant
  boxes), comoving coordinates for cosmology, the shearing box, and axisymmetric (R, z) and
  spherical (r, θ) grids, each on the uniform grid and the adaptive mesh.
- **Radiation transport.** Two-moment (M1) transport with a reduced speed of light chosen cell
  by cell, on the uniform grid and the adaptive mesh, with a light curve in the Diagnostics
  panel and presets for a clump's shadow, radiative shocks and a star held up partly by
  radiation.
- **Nearly incompressible flow.** A weakly compressible liquid, and implicit pressure for the
  liquid and the ideal gas: steps set by the flow speed instead of the sound speed, with
  self-gravity, uniform fields, point masses, species, obstacles and inlets, on both grids.
- **Equations of state.** Hydrogen and helium with molecules, dissociation and ionization from
  a table of one free energy; ANEOS rock, iron and water, with planets built from them and a
  Moon-forming impact preset.
- **Stars.** A point-mass core (a giant), with a common-envelope preset and example setup;
  presets with the hydrogen and helium equation of state (a tidal disruption, a common
  envelope, interstellar gas).
- **The page and the API.** A setup preview where shapes are clicked, dragged and turned;
  field brushes and field-line tubes; session logs with exact replay; screenshots at the grid's
  own resolution; a gallery of the presets in the README.
- **Releases** have a changelog: this file, in the npm package and as the notes of each GitHub
  release.

### Changed

- **Self-gravity conserves energy better and costs less.** The Poisson solve starts from the
  potential extrapolated in time and takes one V-cycle a step on the uniform grid instead of
  two (about 10% faster per step at 128³), and the gravitational work is moved to the mean of
  the old and new potentials after each solve. The Evrard collapse at 64³ now drifts 0.23% in
  total energy (0.82% before).
- **Implicit pressure is time-centered** where the step resolves sound, on both grids, at the
  same one solve a step: a resolved sound wave keeps 98% of its amplitude over a period (86%
  before), and a shock tube's error falls by 40%.
- Per-block timesteps: a run starts with 16 single steps before its first cycle, and the
  half-step potential of each block follows the potential's curvature in time (the Evrard
  collapse loses no more energy with per-block steps than with one timestep).

### Fixed

- Adaptive mesh: cells created by refinement in cold, fast gas got an internal energy many
  orders of magnitude too large (a Zel'dovich pancake on blocks was off by 6.5% in density,
  now 0.7%, as on the uniform grid).
- Adaptive mesh: the potential's boundary values at the edges and corners of refined regions
  were first order, so the error grew with each level added (a uniform sphere on three levels:
  0.26%, now 0.05%).
- Implicit pressure: species in a liquid lost 0.2% of their mass over a run; they are now
  carried on the whole step's mass fluxes and conserved to round-off.
- Diffusion: a face takes the smaller of its two cells' densities, so thin gas beside dense gas
  no longer blows up.
- Species that set the equation of state no longer raise a WebGPU validation error on the
  uniform grid.
- Restarts resume at the step they were saved at.
- Headless runs and the GPU test suite no longer wait forever at their end on macOS, where
  Chrome's crash handler could outlive Chrome and hold the browser's close.

## 0.2.0 (2026-11-17)

### Added

- Resistivity, with tearing-mode and island-coalescence presets.
- Turbulence driving, with driven-turbulence presets with and without a magnetic field.
- Moving walls (the lid-driven cavity preset) and line-tied walls (the X-point collapse
  preset).
- Presets: an Alfvén-wave collision, Elsasser packets and a magnetized Kelvin-Helmholtz
  instability.
- Nuclear heating as a view field and the L nuc diagnostic.
- Temperature in `slice()` and `probe()`.

### Changed

- Faster self-gravity on the uniform grid (the isolated boundary is summed once per solve),
  burning on the adaptive mesh (only the leaves' interior cells), and `slice()` and `probe()`
  (pressure only where they sample).
- A snapshot's pressure is that of each cell's own composition.

### Fixed

- The timestep shown while a run is held at a frame time no longer reads 0.

## 0.1.2 (2026-11-16)

The first release on npm: the built page with the headless runner (`npx shaderous`) and the MCP
server (`npx shaderous mcp`), listed in the MCP Registry.
