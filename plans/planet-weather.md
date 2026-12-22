# Plan: weather on a whole planet

Status (2026-12-21): not started. Written from the code (`src/create.ts`, `src/hyper/`,
`src/eos/barotropic.wgsl`, `src/render/`) and `docs/numerics.md` sections 6, 11 and 22. Nothing was
run for it: costs are estimates made from measurements in the docs, and say which. The papers of
section 10 were looked up in Crossref or OpenAlex (title, authors, year). Test parameters quoted
here are from memory, and must be read in the papers before they are coded.

## 1. Goal

A spinning globe on the page with a thin layer of fluid on it that makes its own jet streams,
waves, cyclones and long-lived spots. Turn the globe, change its spin, drop a storm on it, and watch.
The planets are Earth, Jupiter and a tidally locked hot Jupiter.

The layer obeys the **shallow-water equations** on a rotating sphere: one depth and one horizontal
velocity at each point. They leave out the vertical, so one GPU can run a whole planet for years of
its time, and they keep what shapes the large scale: rotation, its change with latitude, waves,
and the turbulence that organizes into bands.

| Stage | Result | Size |
|---|---|---|
| 0 | The equations in a flat box on today's code: a vortex and gravity waves in rotation. Checks the numerics before a sphere exists | Small |
| 1 | Float64 reference on a cubed sphere, its float32 twin, and the standard tests. Decides the scheme | Medium |
| 2 | The GPU solver, `SphereRun`, with the standard tests | Medium |
| 3 | The globe: a view mode, a flat map, probes, a storm brush, the diagnostics | Medium |
| 4 | Presets: an unstable jet, Jupiter's bands and spot, a hot Jupiter; relaxation, drag and stirring | Medium |
| 5 | Mountains, and Earth's own | Small |
| 6 | Two layers: storms that feed on the contrast between equator and pole | Large |

Stages 1 to 4 are the product. Stages 5 and 6 are independent of each other.

### Non-goals

- **A forecast, or a climate.** There is no temperature, moisture, cloud, rain or season in one
  layer. The docs and each preset say which feature of the real planet the run shows and which it
  cannot.
- **Hurricanes.** They run on heat from the sea. A vortex placed by hand drifts poleward and west
  as a real one does, but does not form or strengthen as one.
- Local weather over real ground: `plans/hyperlocal-weather.md`, which is a 3D run in a box and
  shares nothing with this but the subject.
- Three-dimensional atmospheres (the primitive equations), and adaptive refinement.

## 2. The equations

With depth $`h`$, tangent velocity $`\mathbf v`$, ground height $`b`$, up $`\hat{\mathbf r}`$ and
$`f = 2\Omega\sin\varphi`$ at latitude $`\varphi`$:

```math
\partial_t h + \nabla\cdot(h\mathbf v) = Q, \qquad
\partial_t(h\mathbf v) + \nabla\cdot\left(h\mathbf v\mathbf v + \tfrac12 g h^2\right)
= -f\,\hat{\mathbf r}\times h\mathbf v - g h\nabla b + \mathbf S .
```

These are the equations of a gas with $`\rho = h`$ and $`p = \tfrac12 g\rho^2`$: the barotropic gas
of `eos/barotropic.wgsl` with $`\gamma = 2`$ and $`K = g/2`$, whose sound speed is the speed
$`\sqrt{gh}`$ of long waves. The code's Riemann solver, limiters and predictor carry over. So does stage 0:
a periodic 2D box with that gas and `physics.rotation` with its centrifugal force off (an f-plane)
runs with no new code.

$`Q`$ and $`\mathbf S`$ are section 6's heating and drag. The layer's thickness need not be the
air's. For an active layer over a deep quiet one, $`g`$ is a reduced gravity and $`h`$ an equivalent
depth, chosen so that the **deformation radius** $`L_D = \sqrt{gh}/f`$, the width over which rotation
matters, is the planet's.

## 3. The grid

**Recommended: the cubed sphere**, six $`n\times n`$ faces with equal angles between grid lines
([Ronchi, Iacono & Paolucci 1996][Ronchi1996]; [Putman & Lin 2007][Putman2007] compare its variants
for finite volumes).

| Grid | For | Against |
|---|---|---|
| Cubed sphere | Six square arrays; cells within a factor of 1.41 in area; no pole | Ghost cells across twelve edges, eight corners where three faces meet, and an imprint of the cube at low resolution |
| Latitude-longitude | One rectangle; simple to draw | Cells vanish at the poles: at 1024 × 512 the last ring's are 330 times narrower than the equator's, and so is the step |
| Spherical harmonics | The reference method; no imprint | Legendre transforms cost $`n^3`$, and it rings at steep fronts |
| Icosahedral hexagons | The most even | Unstructured neighbors, and none of the code's dimension-by-dimension stencils |

**Vectors stay in three dimensions.** The momentum of a cell is stored as a Cartesian 3-vector
tangent to the sphere, not as components along the face's own curved, non-orthogonal axes. Then

- a ghost cell copied or interpolated from another face needs no change of basis, which is where cubed-sphere
  codes gather their bugs;
- no Christoffel terms appear. Each cell sums its faces' fluxes of the 3-vector, then drops the
  part along $`\hat{\mathbf r}`$;
- it fits the storage there is: $`(h, \mathbf m)`$ is one `rgba32float`.

The Riemann problem at a face takes the velocity along the face's unit normal in the tangent
plane, and the one across it. Rotating into this pair and back is two dot products each way.

**Pressure as differences.** A uniform depth must stay at rest, but the pressures on a curved cell's four
faces do not sum to zero in single precision. So the pressure force on a cell is
$`-\sum_f \ell_f\hat{\mathbf n}_f\,(p_f - p_c)`$, with $`p_c`$ the cell's own. Uniform $`h`$
then gives exactly zero, and the numbers stay small. The momentum's 3-vector was never conserved on
a sphere. What is conserved is the angular momentum about the axis (without mountains or drag), and the tests
measure it. Mass goes in flux form and is kept to round-off.

**Ghost cells.** Grid lines continued past an edge do not meet the next face's cell centers, but
they lie on its cross lines, so a ghost is a one-dimensional interpolation along the edge, by
weights precomputed once. Two layers are needed. The flux through the edge itself must be
computed from the same two states by both faces, so that mass is conserved: the edge's reconstructed
states are exchanged, or the lower-numbered face computes the flux for both. Corner ghosts, which
the predictor's transverse terms may ask for, have no owner: one-sided differences there, as on the
rims of blocks (section 11 of the numerics).

## 4. Balance

Weather is nearly in balance: the pressure gradient and the Coriolis force cancel to a few
percent, and the flow is the small difference. A scheme that treats them apart makes false waves.

- The predictor's half step takes both, from the same cell slopes.
- The corrector applies the Coriolis force as an exact rotation by $`f\Delta t`$ about
  $`\hat{\mathbf r}`$, half on each side of the fluxes, as `gravity/frame_rot.wgsl` does in a box.
- Reconstruct the *unbalanced* part if the two are not enough: subtract from the depth's slope the
  part the cell's velocity balances, as section 8 of the numerics does for gravity. Stage 1
  measures whether this is needed, on a steady zonal flow.
- **Mountains**: hydrostatic reconstruction ([Audusse et al. 2004][Audusse2004]), so that a level
  surface over uneven ground stays at rest to round-off.

**Dissipation.** Winds are 5 to 20% of the wave speed on Earth, where an upwind flux damps
vortices. The low-Mach HLLC that the code has (section 6 of the numerics) is meant for this, but it
is not now used for a barotropic gas, which takes HLL. HLL also has no shear wave, and would smear
the jets: a slow vortex on 64² cells loses 8.4% of its energy in four turns with it and 2.2% with
HLLC (section 9 of the numerics). So the solver takes the liquid's HLLC with $`\gamma = 2`$. If the energy and enstrophy still
decay too fast in stage 1's tests, the alternatives are the fourth-order reconstruction of
[Ullrich, Jablonowski & van Leer (2010)][Ullrich2010], whose method is the closest published one
to this, or a vorticity-conserving scheme on staggered winds, which would be a different code.

## 5. The solver on the GPU

`src/sphere/sphere_run.ts`, `class SphereRun implements Simulation`, chosen in `create.ts` where
`SimN` is: `Problem.globe` (a document's `domain.globe`) selects it. A run of its own and not a
mode of `Sim`, because the geometry, ghosts, tools and view all differ. `SimN` shows the pattern: some 35
members to implement, the others stubs, and a refusal list (`sphereUnsupported`).

- **State**: `texture_2d_array`, six layers of $`n + 4`$ cells a side with the ghosts in place:
  $`(h, \mathbf m)`$, and $`(b, \text{dye}, h_\text{eq}, \cdot)`$. The geometry (normals, lengths,
  areas, $`f`$) is a function of the cell's two angles: computed in the shader at first, stored if
  it costs too much or loses digits.
- **A step**: ghosts (one pass over the 12 edges), predictor, update, clock. Three passes and a
  reduction.
- **Memory**: 32 bytes a cell twice, and as much again for the half step: under 40 MB at
  $`n = 256`$, 160 MB at 512.

**Cost.** Cells are $`\pi a/2n`$ wide at a face's center and 0.71 of that at the middle of its edges. The
estimates take 0.4 of the smallest cell at the wave speed plus the wind, and twice the 0.44 ms that the explicit scheme
takes for 512² cells (Apple M4 Pro, section 9 of the numerics):

| Run | $`n`$ | Cell | Step | Steps a planet's day | Time a planet's day |
|---|---|---|---|---|---|
| Earth, 10 km deep (313 m/s) | 256 | 39 km | 29 s | 3 000 | 4 s |
| Jupiter, $`L_D`$ 2000 km (500 m/s) | 512 | 219 km | 100 s | 350 | 2 s |

An unstable jet rolls up in about six days: half a minute. Jupiter's bands need some
thousand rotations or more: half an hour or longer, so that preset starts from a saved, already
banded state (`docs/headless.md` runs make it) and offers the start from rest as a choice.

Single precision: $`p`$ is about $`5\times10^8`$ m³/s² on Earth and rounds at 30, which over a
28 km cell is an acceleration of $`10^{-7}`$ m/s². That is $`3\times10^{-6}`$ m/s a step, and at
random over a day's 3 000 steps $`2\times10^{-4}`$ m/s. If the errors do not come at random, store
$`h`$ as its departure from the mean depth.

## 6. Heating, drag and stirring

- **Relaxation**: $`Q = (h_\text{eq} - h)/\tau_\text{rad}`$ toward a depth that stands for the
  temperature the star would set. For a tidally locked planet $`h_\text{eq}`$ is thick at noon and
  thin on the night side. Fluid that is added brings no momentum of its own, and fluid
  that leaves takes its own with it. [Showman & Polvani (2011)][Showman2011] show that this
  difference is part of what drives the eastward jet at the equator, so it needs its own test.
- **Drag**: $`\mathbf S = -h\mathbf v/\tau_\text{drag}`$, taken implicitly.
- **Stirring**, in two kinds. *Storms*: round pulses of mass at random places and times, as
  [Showman (2007)][Showman2007] has for Jupiter's thunderstorms. *Random eddies*: a smooth
  random field at one scale, as [Scott & Polvani (2007)][Scott2007]. Both from a seed and the step's
  number, so that a run repeats.

## 7. The page

**The globe.** A fourth view mode beside volume, slice and projection (`VIEW_MODES`,
`render/view_options.ts`), offered only for these runs. A ray meets the sphere in closed form;
the point's direction gives the face and the cell; the color map does the rest. That is one lookup a
pixel, so it is far cheaper than the volume view. Options: relief drawn from $`h`$ (exaggerated),
arrows or streaks of the wind, latitude and longitude lines, day and night shading, and a frame
that turns with the planet or stands still.

**The flat map.** After each batch a pass resamples the globe onto longitude and latitude in the
layout the slice view reads (`U1`, `U2`), as `SimN`'s cut pass does. Probes, profiles, contours and the
color range then work unchanged. The sampling must carry vectors as (east, north, up).
A map of 4n by 2n is not a shape the uniform grid's view expects (`gridDims` gives squares, and
halves under mirrors), so the first version is a square of samples drawn at 2:1.

**Fields**: depth, wind speed, wind east and north, **relative vorticity**, **potential vorticity**
$`(\zeta + f)/h`$, divergence, dye. Potential vorticity is the one to show by default: it is
carried by the flow, and bands and spots stand out in it.

**Tools.** The brush adds mass, a vortex of either sign in balance (the wind from the depth, so that it does not ring), or
dye. Diagnostics: mass, energy, enstrophy, angular momentum about the axis, the fastest wind and
where it is, and a graph of the mean eastward wind against latitude.

**Files.** `.athdf` holds blocks in Cartesian, cylindrical or spherical coordinates and has no
cubed sphere. Saves hold the six faces in a dataset of their own, as the wavefunction's do, with the map beside them for
other readers.

**Presets**, in a new group, "Planets' weather", each with its `about` as `CLAUDE.md` asks:

| Preset | What it shows |
|---|---|
| A jet stream breaks up | [Galewsky, Scott & Polvani (2004)][Galewsky2004]: a jet at mid-latitudes, balanced but unstable, rolls into cyclones |
| Jupiter's bands | Small storms stirred at random merge into jets. The one-layer model makes Jupiter's *equatorial* jet blow the wrong way: Showman (2007) found it always westward, and the text must say so |
| A great red spot | A vortex held between two opposed jets, over the sloped lower layer of [Dowling & Ingersoll (1989)][Dowling1989]; small vortices merge into it |
| A hot Jupiter | A planet that keeps one face to its star; a jet at the equator carries the hot spot east |
| Planet of your own | Radius, spin, depth and stirring as sliders. Spin sets the number of bands |

## 8. Tests

| Test | Pass |
|---|---|
| `globe-rest` | Uniform depth, and level water over mountains, at rest to round-off for a day |
| `globe-advect` | A cosine bell carried once around at several angles to the axis, over corners and edges: mass to $`10^{-6}`$, error falling at second order |
| `globe-zonal` | Steady flow about the axis and at 45° to it ([Williamson et al. 1992][Williamson1992], test 2): order 1.8 or better; no pattern of the cube above a stated size |
| `globe-mountain` | Their test 5, flow over a cone: against the reference at higher resolution |
| `globe-rossby-haurwitz` | Their test 6, a wave with four lobes: its drift rate, and symmetric to round-off for some days |
| `globe-jet` | Galewsky's jet without the bump stays zonal for 5 days at $`n = 256`$; with it, the vorticity at day 6 against the reference |
| `globe-angular-momentum` | Drift over 10 days, reported; also energy and enstrophy |
| `globe-hot-jupiter` | The equatorial jet's direction and speed against a published case of Showman & Polvani (2011) |
| `globe-gpu-reference` | Fields after 50 steps against the float32 reference |

**The jet without a bump is the strict one**: nothing but the grid can break it, and a cubed
sphere breaks it into four. If it does so before day 5 at $`n = 256`$, the edge treatment is not good
enough.

## 9. Order of work, gates and risks

1. **Stage 0** is a few setups and their numbers: a balanced vortex on an f-plane at Froude numbers of
   0.05, 0.1 and 0.2, its decay against resolution with HLL. It says how much the flux matters before a
   sphere is written.
2. **Stage 1** passes `globe-rest`, `globe-zonal` and the unperturbed jet, in float32 too. **Gate:** if
   neither the balanced slopes nor the higher-order reconstruction holds the jet, stop and
   reconsider the scheme (section 4).
3. **Stage 2**, then **stage 3** with the unstable jet as its one preset. This is the first thing worth
   shipping.
4. **Stage 4**, one planet at a time: the hot Jupiter first, which settles within some tens of days
   and has a published answer; Jupiter last, which needs long runs.
5. **Stage 5.** Mountains are $`b`$ and hydrostatic reconstruction. Earth's heights come from a
   public elevation set, averaged to half a degree (its license to be checked, and its credit
   shown). Himalayan heights in a 10 km layer make extreme flow: they are scaled down, and
   the page says by how much.
6. **Stage 6.** Real storms at mid-latitudes grow from the temperature contrast between equator and
   pole, which one layer cannot hold. Two layers of different density, coupled by pressure, can: each
   is this solver again, with the other's depth in its pressure gradient. Two things make it large:
   the coupled system can lose hyperbolicity where the layers shear too fast, and a layer can vanish.

| Risk | Sign | Remedy |
|---|---|---|
| The cube shows through | Four- or eight-fold patterns in a zonal flow | Better edge interpolation; the reference's higher order |
| Too much dissipation for long runs | Energy decays with stirring off | Section 4's list |
| Bands take too long to form | Jupiter's preset is dull for minutes | Saved starting states |
| The view asks for many special cases | Tools that assume a box fail on a globe | They are refused by name, as `SimN` refuses its own |

## 10. References

- [Williamson et al. (1992)][Williamson1992], "A standard test set for numerical approximations to
  the shallow water equations in spherical geometry".
- [Galewsky, Scott & Polvani (2004)][Galewsky2004], "An initial-value problem for testing numerical
  models of the global shallow-water equations" (open access).
- [Ronchi, Iacono & Paolucci (1996)][Ronchi1996], "The 'Cubed Sphere': A New Method for the Solution
  of Partial Differential Equations in Spherical Geometry".
- [Putman & Lin (2007)][Putman2007], "Finite-volume transport on various cubed-sphere grids".
- [Ullrich, Jablonowski & van Leer (2010)][Ullrich2010], "High-order finite-volume methods for the
  shallow-water equations on the sphere".
- [Audusse et al. (2004)][Audusse2004], "A Fast and Stable Well-Balanced Scheme with Hydrostatic
  Reconstruction for Shallow Water Flows".
- [Dowling & Ingersoll (1989)][Dowling1989], "Jupiter's Great Red Spot as a Shallow Water System".
- [Showman (2007)][Showman2007], "Numerical Simulations of Forced Shallow-Water Turbulence: Effects
  of Moist Convection on the Large-Scale Circulation of Jupiter and Saturn".
- [Scott & Polvani (2007)][Scott2007], "Forced-Dissipative Shallow-Water Turbulence on the Sphere
  and the Atmospheric Circulation of the Giant Planets".
- [Showman & Polvani (2011)][Showman2011], "Equatorial Superrotation on Tidally Locked Exoplanets";
  [Perez-Becker & Showman (2013)][PerezBecker2013], "Atmospheric Heat Redistribution on Hot
  Jupiters", for how the day-night contrast depends on heating and drag.

[Williamson1992]: https://doi.org/10.1016/S0021-9991(05)80016-6
[Galewsky2004]: https://doi.org/10.1111/j.1600-0870.2004.00071.x
[Ronchi1996]: https://doi.org/10.1006/jcph.1996.0047
[Putman2007]: https://doi.org/10.1016/j.jcp.2007.07.022
[Ullrich2010]: https://doi.org/10.1016/j.jcp.2010.04.044
[Audusse2004]: https://doi.org/10.1137/S1064827503431090
[Dowling1989]: https://doi.org/10.1175/1520-0469(1989)046%3C3256:JGRSAA%3E2.0.CO;2
[Showman2007]: https://doi.org/10.1175/JAS4007.1
[Scott2007]: https://doi.org/10.1175/JAS4003.1
[Showman2011]: https://doi.org/10.1088/0004-637X/738/1/71
[PerezBecker2013]: https://doi.org/10.1088/0004-637X/776/2/134
