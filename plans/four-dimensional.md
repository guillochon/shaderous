# Plan: four-dimensional (and higher) turbulent boxes

Status (2026-12-21): stages 1 to 5, and 5b to 5d, are built (section 8 has what each was checked
against); stage 6 (production runs at 128^4, and 48^5) is not. Drafted 2026-11-28; revised 2026-12-18
to make the solver generic in the number of dimensions.

## 1. Goal

Run driven, periodic, compressible turbulence in four spatial dimensions, up to 128^4 cells, and
show it in the page as any other run is shown: the volume view, slices, movies, diagnostics
graphs and the MCP tools. Little has been published on 4D compressible turbulence, so a clean
128^4 box is worth showing in its own right.

The solver, `SimN`, takes the number of dimensions `D` as a parameter when its shaders are
generated, so the same code runs D = 1 to 6. D = 4 is the product: presets and the science checks
are 4D. D = 3 (and 1, 2) exists to check `SimN` cell by cell against the existing `Sim`. D = 5
and 6 are experimental, at small `n` (section 3, memory).

| Stage | Result | Size |
|---|---|---|
| 1 | `SimN` behind the `Simulation` interface: shader generator, isothermal, periodic, no driving; checked at D = 3 against `Sim`, then run at 64^4 | Medium |
| 2 | Display: a 3D cut through the D-dimensional grid, D-3 position sliders and a tilt | Small |
| 3 | D-dimensional OU driving, diagnostics, presets (4D) | Small |
| 4 | Adiabatic, fp16 storage, 128^4 | Medium |
| 5 | Checks: convergence, diagonal shock tube, density-PDF width against Mach (4D); a 4D shock tube and Kelvin-Helmholtz preset | Small |
| 5b | Walls, obstacles and a uniform field (done 2026-12-19, section 3); presets `rayleigh-taylor-4d` and `hypersphere-4d` | Small |
| 5c | The page's tools (done 2026-12-19, src/hyper/tools.ts): mass, velocity and temperature on a D-dimensional ball about the cut's point; obstacles drawn through x, y, z along the line of sight and through every axis past z (a bit mask of x, y, z); the query tool's tracers, held, carried by the gas or moved by the field | Small |
| 5d | The hypervolume view (done 2026-12-19): every axis past z at once, each point of the drawn box showing the cell where a chosen quantity peaks along w (and v and u), the volume view drawing the field in gray, tinted by the color map (the hue wheel by default) at where along w that peak lies, as much as the peak stands out of its column; the color bar two bars, gray for the field and the color map for w; turns in the x-w, y-w and z-w planes; obstacles as a gray fog as thick as the share of each line that is solid. A torus obstacle (a ring in any plane, or the product of two circles: the Clifford torus) and the preset torus-wind-4d; wake-4d, a subsonic wind kept blowing by a uniform push through a periodic box, whose wakes shed eddies without end; colliding-branes-4d, two rippled slabs of dense gas (the init kind branes) that collide, bounce apart and collide again across the periodic box | Small |
| 6 | 128^4 production runs (locally at fp16, or fp32 on a Runpod pod); a 48^5 run if 4D works | Small |

Roughly one to two weeks of sessions in all; being generic in D adds a day or two over a 4D-only
solver, mostly in the generator and the display's sliders.

### Non-goals

- `ndim > 3` across the engine. Every grid pass addresses 3D textures with `vec3<i32>` (some 630
  texture uses in the WGSL), and `ndim` is `1 | 2 | 3` in `domain.ts`, the setup compiler and
  the UI. A 128^4 grid also cannot be a 3D texture: its fourth axis folded into z is 16384 deep,
  past the 2048 limit. Generalising all of it is months of work for one kind of run.
- Adaptive refinement, self-gravity, MHD, radiation, species, cooling, moving walls, point
  masses, sources and stars in `SimN` (walls, obstacles and a uniform field came in stage 5b). Each is refused (section 4).
- Sharing kernels with the 3D solver. The `SimN` path is its own code; shared pieces are copied
  and adapted, so the 3D passes never take extra axes into account.
- Turbulence science above 4D. At the sizes memory allows (section 3), 6D has no inertial range
  and 5D a marginal one; those dimensions are for tests and a demonstration run.

## 2. A separate code path behind the existing seam

The UI reaches the solver only through `Simulation` (`sim.ts`), and `create.ts` already picks
one of two implementations (`Sim`, `AmrSim`) from the config. The D-dimensional solver is a third:

- `src/hyper/sim_n.ts`: `class SimN implements Simulation`.
- `src/hyper/gen.ts`: the shader generator (section 3), which writes the WGSL for a given `D`,
  the cut pass included (section 5).
- `src/hyper/shape.ts`: the grid's sides and `hyperUnsupported`; `src/hyper/init.ts`: the
  initial states a setup document names.
- `create.ts`: `createSim` and `fieldShaderFor` branch on `cfg.problem.hyper`.

The box is a property of the problem, as a setup's geometry is: `Problem.hyper` (a setup
document's `domain.hyper`), with `ndim = min(D, 3)`:

```ts
hyper?: {
  dims: number;      // D, 1..6; 4 for every preset
  nw?: number;       // side along the axes past z (default n)
  init?: (params) => (x: number[]) => { rho, v: number[] };  // else Problem.init on x, y, z
};
// domain.hyper in a document: { dims, nw?, init?: { kind: 'rest' | 'wave' | 'modes', amp, kMin, kMax, count, seed } }
```

The cut's place along the extra axes (and later `tilt` and `fp16`) are settings of the run, not
of the problem. The page treats the run as a 3D box: the box it shows is the current 3D cut through the
D-dimensional grid (section 5). `n` is the side along x, y, z as usual; `nw` the side along the
others. For D <= 3 there is no extra axis: `cut` is empty, and `n` along the axes the run lacks
is 1, which is what the comparison with `Sim` uses. Probes, slices and the profile tool then
work on the cut with no change.

Of the `Simulation` members, about 35 are required. Those for things a turbulent box has no
use for (`placeStar`, `settleStar`, `addMass`, `readMasses`, `removeMasses`, `readGasLumps`,
`retuneMasses`, `setSources`, `debris`, `debrisLedger`, `massChanged`, `refreshPotential`,
`setTracerFixed`) are stubs that do nothing or return null/false. `encodeBrush` is a stub at
first (section 7). The members that matter: `encodeSteps`, `submitted`, `stepsResume` (always
null), `readDiagnostics`/`diagnostics`, `runToEnd`, `reset`, `writeParams`, `buildHydro`,
`probe`, `displayDims`, `fieldShader`, `fieldResources`, `status`, `destroy`.

Later changes to the `Simulation` interface must be carried into `SimN`; the compiler finds
each one.

## 3. The solver

- **Generated per D.** The WGSL is written by TypeScript with `D` baked in, and every loop over
  axes unrolled: the flux sweeps, the Riemann solve's normal and D-1 transverse velocities, the
  CFL sum, the index decode. Velocities are named scalars (`v0`..`v{D-1}`) or vec4 plus scalars,
  never an array indexed at run time: those go to local memory, are slow, and crashed Firefox
  (memory note on run-time-indexed WGSL arrays). Pipelines are built for the `D` of the loaded
  config only.
- **Storage.** D+2 conserved fields for an ideal gas (rho, D momenta, E), D+1 for a barotropic
  one, the state kept twice (the two parities) and the half-step primitives once: rho, the D
  velocities, p for an ideal gas only, and one field of flags (the predictor's and the shock
  detector's). So 3D+4 fields a cell barotropic, 3D+7 ideal: 16 and 19 at D = 4. Fields are packed into storage buffers, as many per
  buffer as `maxStorageBufferBindingSize` allows, at a field offset; one buffer per field would
  need 12 bindings for 4D adiabatic, past WebGPU's default limit of 8 storage buffers per stage.
  Request the adapter's `maxStorageBuffersPerShaderStage` and `maxStorageBufferBindingSize` at
  device creation and fail with a clear message if the packing does not fit. A 128^4 fp32 field
  is 1.07 GB. Index: x fastest, then y, z and the extra axes, as a u32 (4.3G cells at most).
- **Dispatch.** One flat range of cells, or x and y as dispatch axes with z and the extra axes
  folded into the third (65535 workgroups per dimension at most). The cell's coordinates come
  from the flat index by div/mod. Workgroup 8x8x4 or 256 flat: measure both at 64^4.
- **Scheme.** The uniform grid's own (it is not RK2): unsplit MUSCL-Hancock, a Hancock
  predictor to the half step, then one gather update from the face states, with the run's limiter
  (Koren's third-order edge values by default) and HLL for a barotropic gas. Fluxes along each of the D axes are summed into the update of
  a cell, recomputed per cell rather than stored (storing them would add D state-sized buffers).
- **Time step.** CFL on `sum_a (|v_a| + c) / dx`, reduced over the grid. Courant number 0.3 to
  start at D = 4, as unsplit schemes allow less as D grows; scale it about as 1/D and check at
  D = 5, 6 with the sound wave.
- **Boundaries.** Periodic by default; ghost cells are not stored, the stencil wraps. Since stage
  5b each face may be outflow, outflow only, reflecting or no-slip (codes 1 to 4 of
  `hydro/boundary.wgsl`; periodic faces in pairs): x, y, z from `domain.bc`, the axes past z
  from `domain.hyper.bc`. A neighbor past a face is made where it is loaded: the edge cell at an
  open face, the mirror image at a wall, in hydrostatic balance along a uniform field
  (p + rho g d, Athena++'s rt.cpp), and the flux through a wall face is taken between the cell
  and its own mirror, so no mass crosses it.
- **Obstacles (stage 5b).** Up to 8 balls (a subset of the axes makes them cylinders) and boxes
  (bounds, null unbounded) in `domain.hyper.obstacles`, tested in the shader from each cell's
  coordinates, so they cost no memory. A solid cell is held and skipped; the gas beside it sees
  its own mirror image, as at a wall. The cut marks solid cells and the renderer draws them as a
  body.
- **Uniform field (stage 5b).** `physics.gext` along x, y, z: half a kick in the predictor, then
  dt g times the mean of the old and new density, and the work from the face mass fluxes, so the
  total energy with the potential (a new diagnostic channel) is kept to rounding.
- **Ideal gas (stage 4).** The total energy is stored, the face pressure reconstructed, and the
  flux is the uniform grid's HLLC, blended toward HLL at shocks by its shock detector (the
  carbuncle fix), or HLL when the run asks. No dual energy: where E minus the kinetic energy
  falls below the pressure floor's internal energy it is held there, as the uniform grid does
  past its own fallback. Density is reconstructed as it is, not along the adiabat
  (`isentropicRecon` does not apply).
- **fp16 (stage 4).** `domain.hyper.precision: 'f16'`: every field stored as f16 (`shader-f16`,
  refused where the device lacks it; no u32 packing fallback) and computed in f32. The x side
  must be even. Halves memory and bandwidth. The update's writes round stochastically (to one of
  the two neighbouring f16 values, each with the chance of its nearness, drawn from a hash of the
  cell, the field and the step); the half-step state, made anew each step, rounds to nearest.
  Rounded to nearest, a 128^4 box stirred from rest lost 2e-4 of its mass in 45 steps: the
  increments of gas near rest, below half an f16 step, fell one way more than the other (Croci &
  Giles 2020, arXiv:2010.16225, show round-to-nearest stagnating for small time steps).

### Memory (3D+7 fields ideal, 3D+4 barotropic, section 3)

| D | Grid | Cells | ideal fp32 | ideal fp16 | barotropic fp16 | Where |
|---|---|---|---|---|---|---|
| 4 | 64^4 | 16.8M | 1.3 GB | 0.6 GB | 0.5 GB | local, interactive |
| 4 | 128^4 | 268M | 20.4 GB | 10.2 GB | 8.6 GB | local at fp16 |
| 5 | 32^5 | 33.6M | 3.0 GB | 1.5 GB | 1.3 GB | local, interactive |
| 5 | 48^5 | 255M | 22.4 GB | 11.2 GB | 9.7 GB | local at fp16, barotropic |
| 5 | 64^5 | 1.07G | 94.5 GB | 47.2 GB | 40.8 GB | A100 80 GB pod at fp16 |
| 6 | 24^6 | 191M | 19.1 GB | 9.6 GB | 8.4 GB | local at fp16, barotropic |
| 6 | 32^6 | 1.07G | 107 GB | 54 GB | 47 GB | pod at fp16 |

(The first version of this table left out the half-step state.) The local RTX 3080 has 12 GB;
the page uses what its GPU memory setting allows (2.5 GB by default), so a 128^4 run needs it
raised. Pod runs use the headless setup
already used for the 512^3 MRI runs. Turbulence wants 64 or more cells a side for any inertial
range at second order: 128^4 has one, 48^5 barely, 24^6 none (fine for the convergence and shock
tube checks).

### Speed

Estimated 0.5 to 1 s per step at 128^4 on a 3080-class GPU (four flux sweeps instead of three on
twice the cells of 512^3); measured 0.3 s at fp16, isothermal (section 8); 48^5 about the same
per cell times 5/4. A box reaches steady turbulence in a few eddy turnovers: a few thousand
steps, so tens of minutes. 128^4 is a recorded run, not an interactive one.

## 4. Refusals

`refusal()` in `sim.ts` gains a `hyperUnsupported(c)` that turns away every option section 1
lists as a non-goal, with one message naming the D-dimensional box, and refuses `dims` outside
1..6. The option table's rules mark the same, so the setup dialog greys those options out as it
does for other unsupported combinations. `amrLevels` must be 0; `onBlocks` must not be reached
for a `hyper` config.

## 5. Display

`displayDims` is `[n, n, n]` (or the run's own sides for D <= 3). A cut pass after each batch
of steps copies the 3D cut through the grid into rgba32float textures laid out as the uniform
grid's state (u1 = rho and the x, y, z momenta, u2 = E and rho e) and a third with the momenta
along w, v, u. The renderer binds them to `render/field.wgsl` as it binds `Sim`'s (the third at
binding 17, a 1-texel stand-in for other runs), so the view modes, probes and profiles work
unchanged, and fields 50 to 52 (Velocity w, v, u) read the third.

The cut sits at a cell along each extra axis (`SimN.setCut`, fractions of the box). The tilt
(`SimN.setTilt`, 0 to 90 degrees) turns its x axis toward w about the middle cell along x: the
cut's cell i samples

```
x = mid + (i - mid) cos(tilt),   w = cut_w + (i - mid) sin(tilt)
```

bilinearly in the (x, w) plane, wrapping periodically, and gives the momenta along the cut's own
x and w (rotated). At 0 and 90 degrees the samples are cells: at 90 the cut shows w, y, z at the
middle of x. A full rotation (a D x 3 basis passed as a uniform) is left for later, if it earns
its place.

Controls (View panel, so also the API's control list): `cutw`, and `cutv`, `cutu` for D = 5, 6
(0 to 0.999), and `cuttilt` (0 to 90), shown for the axes the loaded box has. All are
display-only: they change no state, so a paused run can be scrubbed through the extra axes, and
the page keeps them when the run is built again. A movie can sweep one by `control` calls
between `record` frames. The status line says where the cut is and how far it is turned.

## 6. Driving, diagnostics, presets

- **Driving** (built in stage 3). `hyper/drive.ts` lists the D-dimensional wave vectors of the
  shell `kMin..kMax` (one of each pair, shortest first, at most 256: 44 for the default band in
  4D, 110 in 5D, 242 in 6D) and draws their first amplitudes with the solenoidal/compressive
  projection, `zeta^2 (D - 1) + (1 - zeta)^2` of the noise kept. The run has its own buffer
  (six vec4 a mode, k and the two amplitudes as two vec4 each; a uniform in the update), not the
  device's shared 3D one, which it leaves without modes; its clock is built with
  `ADVANCE_DRIVE` off. A one-workgroup pass after the clock takes the amplitudes' OU step from the
  same counter hash as `drive_ou.wgsl`, and the update adds the kick `dt rho a(x)` with the
  density at the start of the step. At D = 3 the modes, their first amplitudes and the noise are
  the 3D driving's draw for draw.
- **Diagnostics.** A reduction over all cells fills `Diagnostics`: mass, eKin, eInt, eTot,
  maxMach, rms Mach. `momentum` holds the x, y, z parts; the others go in
  `momentumExtra: number[]`. The page shows p w, p v, p u and the rms Mach number for `hyper`
  runs only.
- **Presets.** `driven-turbulence-4d`, a variant of driven turbulence: isothermal, solenoidal,
  64^4, rms acceleration 8, which holds an rms Mach number of about 2.2 from t = 0.5, and its
  variant `driven-turbulence-4d-128` at 128^4 and fp16 (8.6 GB; 17 GB at fp32). Stage 5 adds
  `sod-diag-4d` (Sod's tube along (1, 1, 1, 1), init kind `tube`) and `kelvin-helmholtz-4d`
  (the 3D preset's slab, its seed modulated along z and w, init kind `shear`), both 64^4 ideal
  gases. After stage 5: `sedov-4d` (init kind `blast`; the shock grows as t^(1/3), measured
  slopes 0.32 to 0.36, xi = 1.04) and `sound-pulse-4d` with its 3D variant (init kind `pulse`;
  the 4D wake inside the shell matches the exact solution, 1.1e-5 against 1.2e-5 at the
  centre, and the 3D run leaves the inside at rest). A 5D pulse at 32^5 is too coarse to show
  its sharp shell. No 5D or 6D presets; those are loaded by setting `hyper.dims`.

## 7. Left for later

- Snapshots: athdf has no axes past z. A raw dump with a JSON header (D, sides, fields), read
  back by `load`, if runs need restarting.
- A power spectrum (an FFT over 128^4 is 268M points; a shell-binned estimate on the GPU may be
  enough).
- A full rotation of the cut (section 5). The hypervolume turns in x-w, y-w and z-w, the cut only x toward w.

## 8. Checks

Stage 1 (done 2026-12-18): `SimN` for a barotropic gas in a periodic box, with no driving. The
validation tests `hyper-vs-sim` and `hyper-higher` (`src/validation/hyper.ts`) cover check 1:
- At D = 1, 2 and 3 it matches `Sim` from one turbulent state over 20 steps: exact at D = 1,
  within 3e-7 at D = 3.
- A 3D state copied along the axes past z gives the 3D run at D = 4, 5 and 6, at a common fixed
  step.
- A wave along each axis gives the run along x bit for bit.
- Mass and momentum are conserved.

A 64^4 isothermal box at rms Mach 1 takes 340 steps to t = 0.5 in 6 to 9 s on the 3080 (about
20 ms a step), and the page draws its cut.

Stage 2 (done 2026-12-18): the cut's sliders and tilt (section 5), checked in the page at 64^4.
The untilted cut is unchanged, cell for cell. At 90 degrees the cut's cell (i, j, k) has the
density of the untilted cut at w = cell i, read at x = mid, and its velocities along x and w
are that cell's w velocity and minus its x velocity, all exactly. The query, the profile and
the field menu agree on the velocity along w.

Stage 3 (done 2026-12-18): driving and the 4D preset (section 6). The validation test
`hyper-driving`:
- At D = 3 a driven turbulent box matches the uniform grid's over 20 steps, within 5e-7 in
  density and 8e-7 in momentum, solenoidal and at the natural mix.
- Gas at rest stirred by modes held still gains the kinetic energy <|a|^2> t^2 / 2 of its own
  amplitudes by t = 0.005: within 0.05% (solenoidal) and 0.1% (compressive) in 4D at 16^4,
  0.4% in 5D at 8^5. A solenoidal stir leaves the density unchanged to 6e-8, a compressive one
  moves it by 9e-4.

At 64^4 the preset runs about 1000 steps per unit time, 23 s on the 3080.

Stage 4 (done 2026-12-18): the ideal gas, fp16 storage and the 128^4 variant. The validation
test `hyper-energy`:
- An ideal gas (gamma = 5/3, with a pressure bump) matches the uniform grid's HLLC over 20 steps
  at D = 1 (exactly), 2 and 3, within 1.5e-6 in density, momentum and energy, and so does a
  driven ideal box at D = 3; a 3D ideal state copied along the axes past z gives the 3D run at
  D = 4 and 5 within 3e-7. (The uniform grid's isentropic reconstruction is turned off for the
  comparison.)
- Stored at f16, from the same rounded state, a 3D isothermal and an ideal box stay within 1.3%
  of the uniform grid's f32 run over 20 steps, cell by cell, and hold their mass to 6e-6.

The test `hyper-half` stirs the 4D preset's box at 64^4 at f32 and at f16 to t = 3. Averaged
over t = 1 to 3, the rms Mach number (2.177 and 2.180) and the width of the log-density PDF
(0.6525 and 0.6527) agree within 0.2%, the volume below a tenth of the mean density within 3%,
and the f16 run's mass moves by 4e-6. (Rounded to nearest instead, the mass fell by 3e-4.) In
passing, for check 5: sigma_s^2 = ln(1 + b^2 M^2) with these numbers gives b = 0.33.

The variant `driven-turbulence-4d-128` loads at 128^4 in 8.6 GB once GPU memory is raised past
it; it reaches rms Mach 2.25 by t = 0.5, then takes 0.30 to 0.33 s a step on the 3080 at a time
step of 4.6e-4: about 2200 steps and 11 minutes per unit time. Its mass moved by 1.2e-6 over
the first 1000 steps.

Stage 5 (done 2026-12-18): checks 2, 3 and 5, and two presets.
- `hyper-convergence` (check 2): an isothermal sound wave of amplitude 1e-3 along (1, ..., 1),
  run one period. The mean density error over the amplitude falls at second order:
  | D | sides | errors | orders |
  |---|---|---|---|
  | 4 | 16, 32, 64 | 0.104, 0.0266, 0.0067 | 1.97, 1.98 |
  | 5 | 8, 16, 32 | 0.367, 0.109, 0.0275 | 1.76, 1.98 |
  | 6 | 8, 12, 16 | 0.386, 0.195, 0.112 | 1.69, 1.91 |
  (5D at 32 a side is 33.6M cells, 2.55 GB isothermal at f32; 6D at 16 is 16.8M cells.)
- `hyper-shock-tube` (check 3): Sod's tubes along the diagonal (init kind `tube`: the state
  depends on the sum of the coordinates, two tubes 1 / (2 sqrt(D)) apart in the periodic box),
  to t = 0.05, against the exact solution. Relative L1 of density, pressure and diagonal
  velocity: 0.035, 0.032, 0.079 at D = 4 and 64 a side; 0.066, 0.069, 0.177 at D = 5 and 32.
  The same tubes along x at the same spacing along the tube give 0.026, 0.023, 0.063 and 0.050,
  0.044, 0.108: the diagonal costs a factor 1.3 to 1.6, as the 3D diagonal tube does.
- `hyper-pdf-mach` (check 5): 4D isothermal, 64^4, solenoidal stirring at rms acceleration 2, 8
  and 24, the PDF width and Mach number averaged at t = 1, 1.5 and 2. From
  sigma_s^2 = ln(1 + b^2 M^2): b = 0.253 at Mach 1.08, 0.340 at 2.18, 0.344 at 3.73. So in 4D,
  as in 3D, solenoidal stirring gives b near 1/3 once the flow is supersonic; the transonic run
  falls below it, as the relation (fitted to supersonic runs) does in 3D too.
- Presets `sod-diag-4d` (27 steps to t = 0.05) and `kelvin-helmholtz-4d`: in the page at 64^4
  the slab's billows roll up by t = 2 (1332 steps, 48 s), mass held to 1e-8. At D = 3 the
  `shear` state is the 3D flow's cell for cell (a unit test).

1. `SimN` at D = 3 against `Sim` on the same setups (sound wave, Sod, a short isothermal
   turbulence run without driving): equal to rounding, cell by cell, wherever the schemes are
   the same. D = 1 and 2 against the 1D and 2D runs the same way. This is the main check of the
   generator.
2. A sound wave along the diagonal (1, ..., 1) converges at second order: at D = 4 from 16^4 to
   64^4; at D = 5 and 6 from 8 to 24 a side.
3. A shock tube along the diagonal matches the 1D exact solution (D = 4, 5).
4. A tilted cut of an x-only state equals the 3D run's (the display path).
5. Driven isothermal turbulence at D = 4: the log-density PDF's width against rms Mach,
   sigma_s^2 = ln(1 + b^2 M^2), gives b near 1/3 for solenoidal driving if the 3D relation
   carries to 4D. That it does or does not is a result worth reporting either way.
6. Unit test: a `hyper` config round-trips through the link and is refused with every non-goal
   option set, and with `dims` 0 or 7.
7. Walls, obstacles and the field (`hyper-walls`, stage 5b): reflecting faces along w equal the
   mirror-symmetric periodic box twice as long (1.2e-7), an obstacle filling half of a periodic
   box equals the walled box bit for bit, closed 4D and 5D boxes with a ball and a blast keep
   mass and energy to 4e-8, layers at rest in the field stay at Mach 7e-4 to t = 1 and an
   isothermal atmosphere at 5e-5, and uniform gas falls freely at -g t.
8. The tools (`hyper-tools`, stage 5c): in 4D the mass tool adds exactly the gas of the cells its
   ball holds, the velocity tool sets theirs to 1e-8, a drawn disc's cells are solid and at rest
   and a flow past it keeps its mass, and a tracer carried by a uniform flow moves by v t along x
   and w to 2e-5 of a cell.
9. The hypervolume (`hyper-hypervolume`, stage 5d): in 4D and 5D, with a ball of extra gas off
   the center, each texel holds its column's largest density over w (and v) exactly, and the w
   of the peak; turned 90 degrees in x-w, the texel at drawn x holds the column along grid x at
   w = x, exactly; with a box over half of w and a Clifford torus, each texel's solid share is
   its column's, exactly.
