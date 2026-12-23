# Plan: weather on a whole planet

Status (2026-12-23): stages 0 to 10 are built, and a grid that crowds around a place (`src/sphere/`, `src/reference/{shallow,atmosphere}.ts`,
`src/render/globe.wgsl`, the presets under "Weather on a planet", the tests `globe-*` and `air-*`; docs/numerics.md sections
32 and 33). The order was
changed the same day: many layers come before mountains (now stage 10), and an earlier stage of two layers was dropped. The box "As built" below says what differs from the text of the
sections, which is left as planned.

> **As built.**
> - *Layout (sections 3, 5).* Tables of neighbors and sides in storage buffers, with no ghosts and no
>   texture arrays. It takes 624 bytes a cell and the map's, not 270: 409 MB for the cells at
>   $`n = 256`$, the largest offered.
> - *Scheme (sections 3, 4).* The fit is a quadratic, not a plane; the limiter has 1% of slack;
>   and the products of the slopes along a side are added to its flux. The last was not planned,
>   and is what brought the jet's error down. The Coriolis force is taken at the mean of the old and new momenta.
>   The balanced slopes and the gentler limiter were not needed.
> - *Gate of stage 1.* Passed: at $`n = 128`$ the undisturbed jet does not break up by day 5. Its largest
>   wind across the jet is then 5.6 m/s of 80, and it grows some 4.5-fold a day; 28 at 64 and 2.5 at
>   256. With the icosahedron's axis leaned by 31.7 degrees it is 6.6. Relaxed points and a shorter
>   step changed nothing. The cubed sphere was not built.
> - *Stage 0.* A balanced vortex in a flat box lost 26, 16 and 8.4% of its kinetic energy in 5 turns
>   at $`128^2`$ with HLL, at Froude numbers 0.05, 0.1 and 0.2. A barotropic gas has since been given
>   HLLC, as section 4 argues for the globe: the low-Mach one now loses 2.7% at 0.05 and 1.0% at 0.2.
> - *Stage 4.* The hot Jupiter agrees with two cases of Showman & Polvani (2011) (`globe-hot-jupiter`).
>   Jupiter's bands are stirred by random eddies only: Showman (2007)'s pulses of mass were not built,
>   because we could read only its abstract. Section 7 says that one layer always gives a westward jet at the
>   equator. That is wrong: with cooling and not drag it blows eastward (Scott & Polvani 2008), and so it
>   does here. The red spot has a slope chosen by us to make its lane's potential vorticity nearly even, not Dowling &
>   Ingersoll's measured one. Without it the spot goes to waves in some weeks. Its small storms
>   fade; they do not merge into it.
> - *Tests of section 8.* The jet with its hill is `globe-jet-hill`. The steady flow at 45 degrees is a unit test on the reference (`tests/unit/shallow.test.ts`), with
>   the grid leaned. Angular momentum, energy and enstrophy are
>   measured inside `globe-jet` and `globe-rossby-haurwitz`.
> - *Page (section 7).* Arrows of the wind, relief, day and night, the graph of the mean eastward wind, and saves and restarts came last, after
>   stage 9; profiles with stage 9. Not built: the storm and dye brushes on air in many layers, where a storm out of balance would ring. The map is $`8n \times 4n`$ texels.
> - *Stage 9.* As planned, with the simple physics of Reed & Jablonowski (2012). Moist air hands its layers across every 2 steps and mixes top-heavy columns: a
>   storm blew up without. The mass of the rain is not taken from the pressure. The presets are `hurricane` and `earth-rain`.
> - *After stage 9.* A grid that crowds around a place (Schmidt's transformation, `domain.globe.zoom`), in place of an adaptive one. The mixing near the ground reaches at least 600 m, and
>   Smagorinsky's mixing acts along the layers, on every moist planet. The preset `hurricane-atlantic` uses both.
>
>   A view from space (`view.fromSpace`) draws a planet's land, sea and clouds in their own colors, after the movie of that storm; docs/numerics.md section 33.
>   Not brought over from the movie: a camera that follows the storm, the storm's track and category, and the infrared style.

Written from the code (`src/create.ts`, `src/hyper/`,
`src/eos/barotropic.wgsl`, `src/render/`) and `docs/numerics.md` sections 6, 11 and 22. When it was written,
nothing had been run for it but the grid itself, built and measured in section 3: costs are estimates made from
measurements in the docs, and say which. The papers of
section 11 were looked up in Crossref or OpenAlex (title, authors, year). Test parameters quoted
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
| 1 | The Goldberg grid and a float64 reference on it, its float32 twin, and the standard tests. Decides the scheme, and whether the cubed sphere is needed | Medium |
| 2 | The GPU solver, `SphereRun`, with the standard tests | Medium |
| 3 | The globe: a view mode, a flat map, probes, the diagnostics | Medium |
| 4 | Presets: an unstable jet, Jupiter's bands and spot, a hot Jupiter; relaxation, drag and stirring; the storm brush | Medium |
| 5 | **3D**: a stack of many layers with temperature, on the CPU, with the standard dry tests | Large |
| 6 | The 3D solver on the GPU, and a storm track that grows from a small push | Large |
| 7 | The page in 3D: heights and pressure levels, temperature, the wind against latitude and height | Medium |
| 8 | Heating, drag and vertical mixing in 3D: an Earth with its own jet streams, a hot Jupiter | Medium |
| 9 | Moisture: rain, and hurricanes that form over a warm sea | Large |
| 10 | Mountains, and Earth's own, under one layer and under many | Medium |

Stages 1 to 4 are the one-layer product, and are built. Stages 5 to 9 are section 10, in that order. Stage 10 needs only
stage 4 for one layer and stage 6 for many.

### Non-goals

These hold for one layer (stages 0 to 4); section 10 gives the limits in three dimensions.

- **A forecast, or a climate.** There is no temperature, moisture, cloud, rain or season in one
  layer. The docs and each preset say which feature of the real planet the run shows and which it
  cannot.
- **Hurricanes.** They run on heat from the sea. A vortex placed by hand drifts poleward and west
  as a real one does, but does not form or strengthen as one.
- Local weather over real ground: `plans/hyperlocal-weather.md`, which is a 3D run in a box and
  shares nothing with this but the subject.
- Adaptive refinement.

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
$`\sqrt{gh}`$ of long waves. The code's Riemann solver carries over, and the predictor's idea; its row-by-row limiters do not (section 3).
Stage 0 is ready to run: a periodic 2D box with that gas and `physics.rotation` with its centrifugal force off (an f-plane)
needs no new code.

$`Q`$ and $`\mathbf S`$ are section 6's heating and drag. The layer's thickness need not be the
air's. For an active layer over a deep quiet one, $`g`$ is a reduced gravity and $`h`$ an equivalent
depth, chosen so that the **deformation radius** $`L_D = \sqrt{gh}/f`$, the width over which rotation
matters, is the planet's.

## 3. The grid

**A Goldberg grid**: hexagons, and the 12 pentagons that no such tiling of a sphere can do without.
The pentagons are ordinary cells with five sides. There is no pole and no singular point: the vectors
and the equations are the same in every cell. The global weather model NICAM runs on this grid
([Tomita et al. 2001][Tomita2001]; [Satoh et al. 2008][Satoh2008]), and MPAS on a relative of it
([Skamarock et al. 2012][Skamarock2012]).

**How it is built.** Start from the 12 corners of an icosahedron and halve every edge, pushing the
midpoints out to the sphere, $`k`$ times. With $`n = 2^k`$ this leaves $`10n^2 + 2`$ points, each
the center of a cell whose sides lie halfway to its neighbors (its Voronoi cell). How the points are
placed matters. Measured on 2026-12-21, at up to 163 842 cells ($`n = 128`$) for the two that halve
and 40 962 for the other:

| Points placed by | Largest cell / smallest, in area | Largest spacing / smallest |
|---|---|---|
| **Halving edges on the sphere** | **1.36** | **1.20** |
| Halving, then moving each point to its cell's centroid at every level | 1.57 | 1.34 |
| Dividing the icosahedron's flat faces evenly | 2.05 | 1.47 |
| (Cubed sphere, equal angles) | 1.41 | 1.41 along a grid line |

Halving is the most even, its ratios no longer change past $`n = 32`$, and it needs no iteration. Its
cost is that a point lies up to 4% of a cell from its cell's centroid. A cell's value is therefore
taken to be at the centroid, in the slopes and in the reconstruction. Its spacing also changes direction
abruptly along the icosahedron's 30 edges. If stage 1 finds errors there, the remedy is to relax the points as if
joined by springs (Tomita et al. 2001).

**Layout.** Pairs of the icosahedron's 20 triangles make 10 diamonds, each an $`n\times n`$ array,
plus two single cells at the ends. Inside a diamond the six neighbors of cell $`(i, j)`$ are always
$`(i\pm1, j)`$, $`(i, j\pm1)`$, $`(i+1, j-1)`$ and $`(i-1, j+1)`$ (or the mirror image, by
convention), so no neighbor list is read. Each diamond has two rings of ghosts. A ghost is a **copy** of
a real cell, found through a table made once. The cubed sphere has to interpolate there. A pentagon has a sixth side of
length zero, so it needs no branch.

| Grid | For | Against |
|---|---|---|
| **Goldberg** | Even; six like neighbors, so waves travel nearly alike in all directions; ghosts are copies | Six fluxes a cell for four; slopes from all neighbors at once; a cell must be searched for from a point |
| Cubed sphere (**fallback**) | Six square arrays; the code's row-by-row stencils | Ghosts interpolated across 12 edges, 8 corners where three faces meet; steps set by cells 0.71 as wide as the widest |
| Latitude-longitude | One rectangle | Cells vanish at the poles: at 1024 × 512 the last ring's are 330 times narrower than the equator's, and so is the step |
| Spherical harmonics | No imprint of a grid | Legendre transforms cost $`n^3`$, and it rings at steep fronts |

The fallback is described by [Ronchi, Iacono & Paolucci (1996)][Ronchi1996] and
[Putman & Lin (2007)][Putman2007]. Sections 2 and 4 to 8 hold for it with little change.

**Where the unknowns sit.** Depth and momentum are both at the cell, with a Riemann problem at each
side. MPAS and its kin keep the wind's normal component on the sides instead (a C-grid), which can conserve
energy and handle potential vorticity well ([Thuburn et al. 2009][Thuburn2009];
[Ringler et al. 2010][Ringler2010]). That is a different code, and its operators have accuracy
problems of their own on these grids ([Peixoto 2016][Peixoto2016]). It is the place to look if
section 4's dissipation proves too strong.

**Vectors stay in three dimensions.** The momentum of a cell is stored as a Cartesian 3-vector
tangent to the sphere. Then a ghost needs no change of basis though the diamonds' axes turn from one to the next, no
Christoffel terms appear, and $`(h, \mathbf m)`$ is one `vec4`. A cell sums its sides' fluxes of the
3-vector and drops the part along $`\hat{\mathbf r}`$.

**The slopes** are new. Each quantity's gradient in the cell's tangent plane is the least-squares fit to
its five or six neighbors, which is exact for a linear field on any cell shape. One limiter for
each quantity then scales it so that no value at a side leaves the range of the neighbors. That is
stricter than the limiters the code has and clips smooth peaks, so stage 1 also tries one that spares
smooth extrema. The half step follows from the gradients and the equations, as in the
code's predictor.

**The fluxes** are computed once for each side, by the cell that owns it (three sides a cell), and
stored. Both neighbors read the same numbers, so mass is kept to round-off with no care for the order
of operations. The Riemann problem takes the velocity along the side's normal and the one across it,
two dot products each.

**Pressure as differences.** A uniform depth must stay at rest, but the pressures on a cell's sides
do not sum to zero in single precision, nor on a curved cell at all. So the pressure force on a
cell is $`-\sum_e \ell_e\hat{\mathbf n}_e\,(p_e - p_c)`$, with $`p_c`$ the cell's own. Uniform $`h`$
then gives exactly zero, and the numbers stay small. The momentum's 3-vector is not conserved on
a sphere. What is conserved is the angular momentum about the axis (without mountains or drag), and
the tests measure it.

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
was not used for a barotropic gas, which took HLL, when this was written. HLL also has no shear wave, and would smear
the jets: a slow vortex on 64² cells loses 8.4% of its energy in four turns with it and 2.2% with
HLLC (section 9 of the numerics). So the solver takes the liquid's HLLC with $`\gamma = 2`$. If the energy and enstrophy still
decay too fast in stage 1's tests, the alternatives are the fourth-order reconstruction of
[Ullrich, Jablonowski & van Leer (2010)][Ullrich2010] (made for the cubed sphere; on hexagons it needs a
fit over two rings of neighbors), or the C-grid of section 3, which would be a different code.

## 5. The solver on the GPU

`src/sphere/sphere_run.ts`, `class SphereRun implements Simulation`, chosen in `create.ts` where
`SimN` is: `Problem.globe` (a document's `domain.globe`) selects it. A run of its own and not a
mode of `Sim`, because the geometry, ghosts, tools and view all differ. `SimN` shows the pattern: some 35
members to implement, the others stubs, and a refusal list (`sphereUnsupported`).

- **State**: `texture_2d_array`, ten layers of $`n + 4`$ cells a side with the ghosts in place, the
  two single cells in spare corners: $`(h, \mathbf m)`$, and $`(b, \text{dye}, h_\text{eq}, \cdot)`$.
- **Geometry**: centroids, areas, and each owned side's normal, length and midpoint, made once in float64
  on the CPU and stored. From float32 positions, a cell of 0.004 radians would have its sides to
  only some $`10^{-5}`$ of their length.
- **A step**: ghosts, slopes and half step, fluxes on the sides, update, clock. Four passes and a
  reduction.
- **Memory**, estimated: 16 bytes a cell for each of two states and the half step, 48 for the
  fluxes, 16 for the second texture and some 160 for geometry and slope weights: 270 bytes a cell, 180 MB at
  $`n = 256`$ and 710 MB at 512.

**Cost.** The estimates take 0.4 of the smallest spacing at the wave speed plus the wind, and three times
the 0.44 ms that the explicit scheme takes for 512² cells (Apple M4 Pro, section 9 of the numerics):
twice for the sphere, and half as much again for six sides in place of four.

| Run | $`n`$ | Cells | Spacing | Step | Steps a planet's day | Time a planet's day |
|---|---|---|---|---|---|---|
| Earth, 10 km deep (313 m/s) | 128 | 163 842 | 56 km | 56 s | 1 500 | 1.3 s |
| Earth | 256 | 655 362 | 28 km | 28 s | 3 100 | 10 s |
| Jupiter, $`L_D`$ 2000 km (500 m/s) | 256 | 655 362 | 313 km | 206 s | 170 | 0.6 s |
| Jupiter | 512 | 2 621 442 | 156 km | 103 s | 350 | 5 s |

An unstable jet rolls up in about six days: 8 seconds at $`n = 128`$, a minute at 256. Jupiter's bands
need some thousand rotations or more: 10 minutes at 256, over an hour at 512. So that preset starts
from a saved, already banded state (`docs/headless.md` runs make it) and offers the start from rest
as a choice.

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
`render/view_options.ts`), offered only for these runs. A ray meets the sphere in closed form. The
cell is then found by the way the grid was built: the icosahedron's triangle that holds the point,
then which of its four children, $`k`$ times (8 at $`n = 256`$). The nearest corner of the last
triangle is the cell, and its three corners give a smooth value between cells. If that costs too much a pixel,
a small direction-to-cell texture skips most of the descent. Options: the hexagons themselves, flat colored or outlined; relief
drawn from $`h`$ (exaggerated); arrows or streaks of the wind; latitude and longitude lines; day and
night shading; and a frame that turns with the planet or stands still.

**The flat map.** After each batch a pass resamples the globe onto longitude and latitude in the
layout the slice view reads (`U1`, `U2`), as `SimN`'s cut pass does, by the same descent, its result kept. Probes, profiles, contours and the
color range then work unchanged. The sampling must carry vectors as (east, north, up).
A map twice as wide as it is high is not a shape the uniform grid's view expects (`gridDims` gives squares, and
halves under mirrors), so the first version is a square of samples drawn at 2:1.

**Fields**: depth, wind speed, wind east and north, **relative vorticity**, **potential vorticity**
$`(\zeta + f)/h`$, divergence, dye. Potential vorticity is the one to show by default: it is
carried by the flow, and bands and spots stand out in it.

**Tools.** The brush (stage 4) adds mass, a vortex of either sign in balance (the wind from the depth, so that it does not ring), or
dye. Diagnostics: mass, energy, enstrophy, angular momentum about the axis, the fastest wind and
where it is, and a graph of the mean eastward wind against latitude.

**Files.** `.athdf` holds blocks in Cartesian, cylindrical or spherical coordinates and has no
hexagons. Saves hold the cells in a dataset of their own, as the wavefunction's do, with their centers, and the map
beside them for other readers.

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
| `globe-grid` (unit) | $`10n^2 + 2`$ cells, 12 of them pentagons; areas sum to the sphere's; every neighbor is mutual, across diamonds too; section 3's ratios |
| `globe-rest` | Uniform depth, and level water over mountains, at rest to round-off for a day |
| `globe-advect` | A cosine bell carried once around at several angles to the axis, over pentagons and diamond edges: mass to $`10^{-6}`$, error falling at second order |
| `globe-zonal` | Steady flow about the axis and at 45° to it ([Williamson et al. 1992][Williamson1992], test 2): order 1.8 or better; no five-fold pattern above a stated size |
| `globe-mountain` | Their test 5, flow over a cone: against the reference at higher resolution |
| `globe-rossby-haurwitz` | Their test 6, a wave with four lobes: its drift rate, and symmetric to round-off for some days |
| `globe-jet` | Galewsky's jet without the bump stays zonal for 5 days at $`n = 128`$; with it, the vorticity at day 6 against the reference |
| `globe-angular-momentum` | Drift over 10 days, reported; also energy and enstrophy |
| `globe-hot-jupiter` | The equatorial jet's direction and speed against a published case of Showman & Polvani (2011) |
| `globe-gpu-reference` | Fields after 50 steps against the float32 reference |

**The jet without a bump is the strict one**: nothing but the grid can break it. The
Goldberg grid would break it into five waves, the cubed sphere into four. It is run with the axis through
a pentagon and also tilted, so that the pentagons do not line up with the jet.

## 9. Order of work, gates and risks

1. **Stage 0** is a few setups and their numbers: a balanced vortex on an f-plane at Froude numbers of
   0.05, 0.1 and 0.2, its decay against resolution with HLL. It says how much the flux matters before a
   sphere is written.
2. **Stage 1** builds the grid first, with its unit test, then passes `globe-rest`, `globe-zonal` and
   the unperturbed jet, in float32 too. **Gate:** if the jet breaks up before day 5 at $`n = 128`$, try in
   order the balanced slopes (section 4), the gentler limiter, relaxed points, and 256. If it still does, build
   the cubed sphere's reference and compare the two at equal numbers of cells before any GPU work.
3. **Stage 2**, then **stage 3** with the unstable jet as its one preset. This is the first thing worth
   shipping.
4. **Stage 4**, one planet at a time: the hot Jupiter first, which settles within some tens of days
   and has a published answer; Jupiter last, which needs long runs.
5. **Stages 5 to 9**: section 10.
6. **Stage 10.** Mountains are $`b`$ and hydrostatic reconstruction for one layer. For many, the lowest
   surface follows the ground, and the pressure force of section 10 must hold air at rest over it. Earth's heights come from a
   public elevation set, averaged to half a degree (its license to be checked, and its credit
   shown). Himalayan heights in one 10 km layer make extreme flow: they are scaled down there, and
   the page says by how much.

| Risk | Sign | Remedy |
|---|---|---|
| The grid shows through | Five-fold patterns in a zonal flow, or errors along the icosahedron's edges | Stage 1's list, ending in the cubed sphere |
| The new slopes blur more than the code's limiters | The `globe-advect` bell loses its height | The gentler limiter; a fit over two rings |
| Diamond edges joined wrongly | A seam, or mass that drifts | `globe-grid`; a slow neighbor-list version of the reference, which must agree to round-off |
| Too much dissipation for long runs | Energy decays with stirring off | Section 4's list |
| Bands take too long to form | Jupiter's preset is dull for minutes | Saved starting states |
| The view asks for many special cases | Tools that assume a box fail on a globe | They are refused by name, as `SimN` refuses its own |

## 10. Three dimensions

Added 2026-12-22. Stages 5 to 7 were built the same day; the box says what came of them, and the text below it is left as planned.

> **As built (stages 5 to 7).**
> - *The flux.* The side's wind is the mean of the two sides' less the jump of the column's push over twice the wave speed; everything is
>   carried upwind by it. It neither rang nor damped the storms in the tests below.
> - *The pressure force.* Not Lin (1997)'s form: the push from cell to cell is $`\Delta\Phi`$ plus the mean of the two cells' heat times
>   $`\Delta\Pi`$, from the columns' sums as departures from a standard column. Air at rest stays so over level ground, exactly.
>   Over a hill a sharp bend of the temperature with height leaves 0.2 m/s with 10 layers and 0.06 with 40: look at this again in stage 10.
> - *The remap.* Parabolas, every 8 steps. Every 2 or every 32 steps, or straight lines, gave nearly the same after 4 days.
> - *Gate.* Passed at $`n = 32`$ and 64, and the storm at 128 also. With the push of Jablonowski & Williamson the lowest pressure on day 9 is 945.6 hPa at $`n = 64`$ and 943.2 at 128, and
>   their four models lie between 940 and 950 (`air-storm-published`; read from the bands of color in their figure, for they give no table).
> - *Names.* `AirRun`, not `AtmosphereRun`; the tests are `air-rest`, `air-balance`, `air-storm`, `air-gpu-reference` and `air-views`, and
>   `tests/unit/atmosphere.test.ts`. `atmosphere-layers` became the comparison with the one-layer reference at $`R/c_p = 1`$, not the Rossby-Haurwitz wave. The resting
>   columns ran for a day, not ten, and the balanced state for five.
> - *Cost.* About 10 ns a cell and step with the GPU shared, twice the guess below: some 90 s for ten days at $`n = 64`$ with 30 layers.
> - *Page.* A level in hPa or km, the section against latitude and height, and the column in the query tool. The storm and dye brushes do
>   not work on it yet.
> - *In depth.* Added after stage 7: a mode Atmosphere, which marches rays through the air over the globe, its height exaggerated (`air-depth`).

> **As built (stage 8).** `src/sphere/drive.ts` and the pass `air/drive`. Top-heavy columns have their heat mixed and not their winds: mixed too, the winds jumped where a
> column crossed from just stable to just not, and the GPU left the reference by 4e-3. The presets start from balanced jets (`earth-climate`) or rest (`hot-jupiter-layers`), not
> from saved states: storms are there within two weeks. The averages agree with Held & Suarez and with Heng et al. (`air-climate`, `air-hot-jupiter`).
>
> **As built (stage 10).** Heights from ETOPO1 at every degree (`earth_land.ts`, `terrain.ts`), or Williamson et al.'s mountain. One layer: hydrostatic reconstruction, with a floor on the flux's damping
> that still water needed. Many layers: the ground's potential, and air that starts in balance over it; the false wind over the steepest slopes is 6 m/s at `n = 64` (`air-mountains`).
> The page has no shading for relief yet.

**What it adds.** One layer has no temperature, so it cannot hold the contrast between a warm equator and a
cold pole that real storms feed on. With height come weather fronts, a jet stream that the heating makes and
keeps, day and night sides with a wind that differs from one height to the next, and, with moisture, hurricanes.

### The method: a stack of today's layers

Cut the air into some 30 layers by pressure, and let the surfaces between them move with the air. No air then
crosses a surface during a step, and each layer obeys nearly the equations of section 2, as
[Lin (2004)][Lin2004] shows. With $`\delta p`$ the pressure difference across a layer (its mass, times $`g`$), $`\theta`$ the
potential temperature, $`\Phi = gz`$ and $`\Pi = (p/p_0)^{R/c_p}`$:

```math
\partial_t\,\delta p + \nabla\cdot(\delta p\,\mathbf v) = 0, \qquad
\partial_t(\delta p\,\theta) + \nabla\cdot(\delta p\,\theta\mathbf v) = 0,
```

```math
\partial_t(\delta p\,\mathbf v) + \nabla\cdot(\delta p\,\mathbf v\mathbf v)
= -f\,\hat{\mathbf r}\times\delta p\,\mathbf v - \delta p\,(\nabla\Phi + c_p\theta\,\nabla\Pi) .
```

The layers feel each other only through the last term. The pressure at a surface is the sum of the $`\delta p`$ above it, and
the height is a sum over the layers below it (hydrostatic balance): two running sums in each column. Every few steps the
layers have drifted, and a **remap** puts the column back on its standard surfaces, conserving mass, heat and momentum.

What carries over unchanged is the grid, its tables, the fits and limiters, the Coriolis step, the clock's
form, the map and the globe. The tables are the same for every layer, so they are stored once. What is new is the column
sums, the pressure force, the flux at a side, and the remap.

| Way | For | Against |
|---|---|---|
| **Stacked layers, hydrostatic** | Reuses the solver; the step is set by the horizontal spacing alone | No vertical acceleration: wrong below a spacing of some 10 km, which the finest grid here (28 km on Earth) does not reach |
| Full Euler equations on the same columns | Deep atmospheres, small planets; THOR does it on GPUs on an icosahedral grid ([Mendonça et al. 2016][Mendonca2016]) | Sound crosses a 500 m layer in 1.5 s, so the vertical must be solved implicitly, with a second set of fast waves to split off |
| The code's 3D gas on $`(r, \theta, \phi)`$ | Exists | Cells vanish at the poles, and the vertical sound step is about a second against some 50 |

If the second is ever wanted, [Chen et al. (2013)][Chen2013] extend the first to it with the same layers. So the
first is not a dead end.

### Three things to settle in the reference, before the GPU

1. **The flux at a side.** HLLC takes a layer's own pressure to drive its waves. In a stack, the
   pressure is that of the whole column, and the fastest wave (about 340 m/s on Earth) moves all layers together.
   Start from a low-Mach flux in the manner of Chen et al.: the side's wind is the mean of the two, less a term in
   the jump of the *column's* pressure, and mass, heat and momentum are carried upwind by it.
   Too much of that term damps the storms, and too little lets the grid ring.
2. **The pressure force.** Its two parts are large and nearly cancel where the layers slope. An atmosphere at
   rest must stay at rest. [Lin (1997)][Lin1997] gives a form from the pressure on the layer's faces, which is the
   first to try. Heights are kept as departures from a standard column, for single precision.
3. **The remap.** It blurs the column a little each time. Measure how often it is needed, and whether parabolas in the
   vertical are enough.

### Stages

| Stage | Result | Size |
|---|---|---|
| 5 | A float64 reference of the stack on the CPU, its float32 twin, and the dry tests below. Settles the three points above | Large |
| 6 | The GPU solver, `AtmosphereRun`, and one preset: a storm track grows from a small push in ten days | Large |
| 7 | The page: choose a height or a pressure level; temperature, wind and surface pressure; the mean wind against latitude and height; a probe that reads a whole column | Medium |
| 8 | Heating, drag and vertical mixing: an Earth that keeps its own jet streams and storms, and a hot Jupiter in 3D | Medium |
| 9 | Moisture: vapor, rain and the heat it frees, evaporation from a warm sea, mixing near the ground. Hurricanes that form and strengthen | Large |

**Many layers from the start.** The number of layers is a setting of the reference and of the GPU solver from their first
version, 30 by default. There is no version for two layers on the way: two layers of fixed density are other equations, in which a
layer can vanish and strong shear makes the system ill-posed, and what they would teach does not carry over. Small counts
serve only as quick tests. Today's one-layer solver stays as it is, for the presets built on it.

**Exchange between layers** comes in two kinds. The remap hands on the mass, heat and momentum that rising and
sinking air has carried past the standard surfaces. Thunderstorms and thermals are far smaller than a cell, so their mixing is a rule
(stage 8): where a column has warm air (by potential temperature) under cold, neighboring layers mix until it does not, keeping
the column's mass, heat and momentum. Heating from below needs that rule even in dry air.

The ground is flat until stage 10. The reference takes the ground's height as an input from the start, so that mountains
do not change its layout.

### Cost

Measured 2026-12-22 on an RTX 3080 that another program was also using: the one-layer solver takes 0.10, 0.40 and 1.5 to 2.2 ms a step at
$`n = 64`$, 128 and 256, about 2.4 ns a cell. The table **assumes** twice that for a cell of a 30-layer
stack (two more sums, a scalar more in each fit and flux) and as many steps a day as the unstable jet takes now.

| $`n`$ | Spacing on Earth | Cells, 30 layers | Steps a day | Time a day | Ten days |
|---|---|---|---|---|---|
| 32 | 224 km | 0.3 million | 380 | 0.6 s | 6 s |
| 64 | 112 km | 1.2 million | 770 | 5 s | 50 s |
| 128 | 56 km | 4.9 million | 1 550 | 40 s | 6 min |
| 256 | 28 km | 20 million | 3 100 | 5 min | 50 min |

So 64 is the page's default and 128 is for a movie. A climate of 1 000 days takes 10 minutes at 32
and over an hour at 64, so stage 8's presets start from saved states, as section 5 has it for Jupiter.

**Memory.** Everything today's solver stores for each cell, with two more quantities, would be about 340 bytes: 0.4, 1.7
and 6.8 GB at 64, 128 and 256. Slopes, side values and fluxes are needed for one group of layers at a time, so they can share
one scratch buffer. That leaves some 60 bytes a cell: 0.3 GB at 128 and 1.2 GB at 256, plus the scratch and the grid's tables.
This only works if the pressure force comes from the columns' sums and not from the sides' values of all
layers at once, so stage 5 must decide it. The passes must also keep to 8 storage buffers each (`gpu/device.ts`).

### Tests

| Test | Pass |
|---|---|
| `atmosphere-rest` | An isothermal column and a stratified one stay at rest for ten days, on flat ground, and over a mountain in stage 10; the wind that errors make is reported |
| `atmosphere-remap` (unit) | Mass, heat and momentum kept to round-off; a column already on its surfaces is unchanged |
| `atmosphere-mixing` (unit) | An unstable column mixes to a neutral one; mass, heat and momentum kept to round-off (stage 8) |
| `atmosphere-layers` | The same uniform-in-height wind in every layer gives the one-layer solver's Rossby-Haurwitz wave |
| `atmosphere-baroclinic` | [Jablonowski & Williamson (2006)][Jablonowski2006]: the balanced state holds with no push, then with one the storm's depth at day 9 lies within the spread of the published codes |
| `atmosphere-held-suarez` | [Held & Suarez (1994)][Held1994]: the mean wind and temperature of a long run against theirs |
| `atmosphere-hot-jupiter` | The shallow hot Jupiter of [Heng, Menou & Phillipps (2011)][Heng2011]. Not their deep one: their two solvers did not agree on it |
| `atmosphere-cyclone` | [Reed & Jablonowski (2012)][Reed2012]: a weak vortex over a warm sea becomes a hurricane within ten days |
| `atmosphere-gpu-reference` | Fields after 50 steps against the reference |

Reed & Jablonowski found that the storm forms at spacings of about 55 km and finer, so on Earth the hurricane needs
$`n = 128`$ at least.

**Gate after stage 5:** at $`n = 32`$ and 64 the resting column, the balanced state and the storm pass. As with one
layer, the balanced state without a push is the strict test, since only the grid can break it.

### Limits, to be said on the page

- Water since stage 9, but with no clouds that shade, no seasons and no real radiation: heating is a pull toward
  a set temperature, as in Held & Suarez.
- Not a forecast. Starting from today's weather needs observations and a balance step that are not planned.
- The deep interior of Jupiter is out: the layer is thin beside the planet's radius. A thin 3D Jupiter
  with a heat flux from below, after [Schneider & Liu (2008)][Schneider2008], is a candidate preset once stage 8 works.

## 11. References

- [Williamson et al. (1992)][Williamson1992], "A standard test set for numerical approximations to
  the shallow water equations in spherical geometry".
- [Galewsky, Scott & Polvani (2004)][Galewsky2004], "An initial-value problem for testing numerical
  models of the global shallow-water equations" (open access).
- [Tomita et al. (2001)][Tomita2001], "Shallow Water Model on a Modified Icosahedral Geodesic Grid by
  Using Spring Dynamics".
- [Satoh et al. (2008)][Satoh2008], "Nonhydrostatic icosahedral atmospheric model (NICAM) for global
  cloud resolving simulations".
- [Skamarock et al. (2012)][Skamarock2012], "A Multiscale Nonhydrostatic Atmospheric Model Using
  Centroidal Voronoi Tesselations and C-Grid Staggering".
- [Thuburn et al. (2009)][Thuburn2009], "Numerical representation of geostrophic modes on arbitrarily
  structured C-grids"; [Ringler et al. (2010)][Ringler2010], "A unified approach to energy
  conservation and potential vorticity dynamics for arbitrarily-structured C-grids".
- [Peixoto (2016)][Peixoto2016], "Accuracy analysis of mimetic finite volume operators on geodesic
  grids and a consistent alternative".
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

For section 10:

- [Lin (2004)][Lin2004], "A 'Vertically Lagrangian' Finite-Volume Dynamical Core for Global Models";
  [Lin (1997)][Lin1997], "A finite-volume integration method for computing pressure gradient force in
  general vertical coordinates".
- [Chen et al. (2013)][Chen2013], "A Control-Volume Model of the Compressible Euler Equations with a
  Vertical Lagrangian Coordinate".
- [Mendonça et al. (2016)][Mendonca2016], "THOR: A New and Flexible Global Circulation Model to Explore
  Planetary Atmospheres".
- [Jablonowski & Williamson (2006)][Jablonowski2006], "A baroclinic instability test case for atmospheric
  model dynamical cores".
- [Held & Suarez (1994)][Held1994], "A Proposal for the Intercomparison of the Dynamical Cores of
  Atmospheric General Circulation Models".
- [Heng, Menou & Phillipps (2011)][Heng2011], "Atmospheric circulation of tidally locked exoplanets: a
  suite of benchmark tests for dynamical solvers".
- [Reed & Jablonowski (2012)][Reed2012], "Idealized tropical cyclone simulations of intermediate
  complexity: A test case for AGCMs".
- [Schneider & Liu (2008)][Schneider2008], "Formation of Jets and Equatorial Superrotation on Jupiter".

[Williamson1992]: https://doi.org/10.1016/S0021-9991(05)80016-6
[Galewsky2004]: https://doi.org/10.1111/j.1600-0870.2004.00071.x
[Tomita2001]: https://doi.org/10.1006/jcph.2001.6897
[Satoh2008]: https://doi.org/10.1016/j.jcp.2007.02.006
[Skamarock2012]: https://doi.org/10.1175/MWR-D-11-00215.1
[Thuburn2009]: https://doi.org/10.1016/j.jcp.2009.08.006
[Ringler2010]: https://doi.org/10.1016/j.jcp.2009.12.007
[Peixoto2016]: https://doi.org/10.1016/j.jcp.2015.12.058
[Ronchi1996]: https://doi.org/10.1006/jcph.1996.0047
[Putman2007]: https://doi.org/10.1016/j.jcp.2007.07.022
[Ullrich2010]: https://doi.org/10.1016/j.jcp.2010.04.044
[Audusse2004]: https://doi.org/10.1137/S1064827503431090
[Dowling1989]: https://doi.org/10.1175/1520-0469(1989)046%3C3256:JGRSAA%3E2.0.CO;2
[Showman2007]: https://doi.org/10.1175/JAS4007.1
[Scott2007]: https://doi.org/10.1175/JAS4003.1
[Showman2011]: https://doi.org/10.1088/0004-637X/738/1/71
[PerezBecker2013]: https://doi.org/10.1088/0004-637X/776/2/134
[Lin2004]: https://doi.org/10.1175/1520-0493(2004)132%3C2293:AVLFDC%3E2.0.CO;2
[Lin1997]: https://doi.org/10.1002/qj.49712354214
[Chen2013]: https://doi.org/10.1175/MWR-D-12-00129.1
[Mendonca2016]: https://doi.org/10.3847/0004-637X/829/2/115
[Jablonowski2006]: https://doi.org/10.1256/qj.06.12
[Held1994]: https://doi.org/10.1175/1520-0477(1994)075%3C1825:APFTIO%3E2.0.CO;2
[Heng2011]: https://doi.org/10.1111/j.1365-2966.2011.18315.x
[Reed2012]: https://doi.org/10.1029/2011MS000099
[Schneider2008]: https://doi.org/10.1175/2008JAS2798.1
