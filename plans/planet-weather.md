# Plan: weather on a whole planet

Status (2026-12-22): stages 0 to 4 are built (`src/sphere/`, `src/reference/shallow.ts`,
`src/render/globe.wgsl`, five presets, the tests `globe-*`; docs/numerics.md section
32). Stage 5 is next. The box "As built" below says what differs from the text of the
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
> - *Tests of section 8 not built:* `globe-advect` (`globe-dye` does part of it), `globe-mountain` (stage 5),
>   the steady flow at 45 degrees to the axis, and the jet with its hill
>   against a reference at higher resolution. Angular momentum, energy and enstrophy are
>   measured inside `globe-jet` and `globe-rossby-haurwitz`.
> - *Page (section 7).* Not built: arrows of the wind, relief, day and night, the graph of the mean
>   eastward wind, profiles, saves and restarts. The map is $`8n \times 4n`$ texels.

Written from the code (`src/create.ts`, `src/hyper/`,
`src/eos/barotropic.wgsl`, `src/render/`) and `docs/numerics.md` sections 6, 11 and 22. When it was written,
nothing had been run for it but the grid itself, built and measured in section 3: costs are estimates made from
measurements in the docs, and say which. The papers of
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
| 1 | The Goldberg grid and a float64 reference on it, its float32 twin, and the standard tests. Decides the scheme, and whether the cubed sphere is needed | Medium |
| 2 | The GPU solver, `SphereRun`, with the standard tests | Medium |
| 3 | The globe: a view mode, a flat map, probes, the diagnostics | Medium |
| 4 | Presets: an unstable jet, Jupiter's bands and spot, a hot Jupiter; relaxation, drag and stirring; the storm brush | Medium |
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
| The grid shows through | Five-fold patterns in a zonal flow, or errors along the icosahedron's edges | Stage 1's list, ending in the cubed sphere |
| The new slopes blur more than the code's limiters | The `globe-advect` bell loses its height | The gentler limiter; a fit over two rings |
| Diamond edges joined wrongly | A seam, or mass that drifts | `globe-grid`; a slow neighbor-list version of the reference, which must agree to round-off |
| Too much dissipation for long runs | Energy decays with stirring off | Section 4's list |
| Bands take too long to form | Jupiter's preset is dull for minutes | Saved starting states |
| The view asks for many special cases | Tools that assume a box fail on a globe | They are refused by name, as `SimN` refuses its own |

## 10. References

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
