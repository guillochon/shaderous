# Plan: a free-form grid for a planet's air, and cheaper steps

Status (2027-01-01): stages 0 to 4 are done. The coarse-Pacific test (section 6) says that the oval is not needed, so stages 5 to 9 wait for a decision: a stronger zoom may do instead.
A prototype of the grid exists ([free-form-globe-prototype.py](free-form-globe-prototype.py)); section 5 has its numbers.

Goal: run the local forecast with cells of 2.5 km around the place, about 20 km over the ocean upwind of it, and
coarse cells elsewhere, several times faster than today and with rain that is no worse.

Four changes, in the order they are made:

1. Stop looking up each side's two cells (section 2).
2. Merge the passes of clouds and rain into those of wind and vapor (section 3).
3. Take slightly longer steps (section 4).
4. Replace the zoomed grid by a free-form one (section 5).

The first two should not change any result, so they come first and are checked bit by bit. The third is a setting. The
fourth is most of the work and of the gain.

## 1. Where the time goes

Measured on the 2.4 km storm (RTX 3080, $`n = 256`$, zoom 12, 30 layers, clouds, vertical acceleration):

| | |
|---|---|
| Cells | 655,362, times 30 layers: 19.7 million |
| Smallest distance between two cells | 2.30 km |
| Step | 2.2 to 2.3 s, some 265 steps for 10 simulated minutes |
| Time | 93 s for 10 simulated minutes: 0.35 s a step, 18 ns for each cell, layer and step |
| GPU | 100% busy, memory busy 94% of the time, power at its limit |
| Cells more than 1000 km from San Diego | 53% |

By a rough count the arithmetic uses about 1% of what the card can do, so moving data is the likely limit. That is not
yet shown: **stage 0 is a profile.**

**Stage 0. Baseline.** Once the GPU is free:

- Time every pass with the page's GPU timing (`src/gpu/timing.ts`) for a few hundred steps of the 2.4 km storm. Write the
  table here. If the passes of sections 2 and 3 take less than a tenth of the step, skip them.
- Note `maxStorageBuffersPerShaderStage` of the card (section 3 needs 13; `src/gpu/device.ts` asks for up to 16).
- Save the state after 50 steps of `local-forecast` at $`n = 64`$ from a fixed start, for the bit-by-bit comparisons.

**What it showed** (ms of GPU time a step; RTX 3080, which binds 16 storage buffers; the 2026-12-31 start, zoom 10):

| Pass | $`n = 256`$, before | $`n = 256`$, after sections 2 and 3 | $`n = 64`$, before | $`n = 64`$, after |
|---|---|---|---|---|
| `rise_side` | 81.1 | 42.7 | 2.18 | |
| `drops_side` | 40.3 | in `predict` | 2.06 | in `predict` |
| `rise_carry` | 31.5 | in `carry` | 1.80 | in `carry` |
| `carry` | 28.6 | 50.4 | 1.67 | |
| `predict` | 28.2 | 52.0 | 1.85 | |
| `force` | 25.1 | 26.5 | 1.09 | |
| `drops_carry` | 24.0 | in `carry` | 1.34 | in `carry` |
| `mix_rate` | 19.8 | 21.0 | 0.92 | |
| `flux` | 14.0 | 12.5 | 0.86 | |
| **The whole step** | **337** | **252** | **15.8** | **12.7** |

The six passes of sections 2 and 3 take 69% of a step, far more than the tenth that would have made them not worth changing.

*Not foreseen:* `rise_side` was the dearest pass of the big grid. Memory lets it take one layer at a time there, and each time it worked out the surface
below the layer as well, so nearly every surface was done twice. A surface now keeps its values for the next layers (`SURFACES` in
`air/common.wgsl`), which halves the pass. At $`n = 64`$, with all layers in hand at once, it changes nothing.

`rise_carry` also joins `carry`, where the GPU binds 16 storage buffers: 2% of a step at $`n = 64`$ and 5% at $`n = 256`$. Where it binds fewer, the pass stays on its own.

## 2. Stop looking up each side's two cells

**Now.** Six values at each side are stored by cell (`SIDE[6 cell + side]`; likewise `VSIDE`, `DSIDE` and `RSIDE`). To find the upwind one,
`carry`, `vapor_carry`, `drops_carry` and `rise_carry` read the 48-byte `Side` record of each of a cell's six sides,
for two indices.

**Change.** Store them by side: entry $`2e`$ for the cell that the normal points out of, $`2e + 1`$ for the other. A cell
already holds that number for each of its sides (`CELL.side`, $`2e`$ plus 1 where the normal points in). Then:

- the predictor writes its values at `CELL.side[k]`;
- `flux` reads entries $`2e`$ and $`2e + 1`$, which lie next to each other;
- the carry passes read entry $`2e`$ or $`2e + 1`$ by the sign of the flux, and no longer bind `SIDES`;
- `Side.a` and `Side.b` become cell numbers, which `flux` needs for `PHI`, `HEAT` and `SLOPE`;
- `rise_carry` also needs the upwind cell itself: that is the cell, or `CELL.nbr[k]`. This requires that neighbor $`k`$ lies across side
  $`k`$. It does in `buildGlobe`; a unit test will hold the new grid to it.

There are always $`2 \times`$ edges $`= 6`$ entries a cell on average, whatever the number of sides of each cell. The
buffers keep their size, and **the free-form grid needs no more room for cells with seven sides.**

*Risk.* The predictor's writes scatter: a cell's six entries are no longer next to each other. If that costs more than the lookups
did, keep the old order on the writing side and put the neighbor's slot in the cell table.

*Done when* the saved state of stage 0 is reproduced bit for bit, with and without `AirRun.join`, and the profile shows a gain.
Files: `air/{predict,flux,carry,vapor_side,vapor_carry,drops_side,drops_carry,rise_side,rise_carry,common}.wgsl`, `air_run.ts`, `globe_run.ts` (`globeSlots`).
The one-layer solver (`sphere_run.ts`) shares `globeSlots` and keeps working as it is, or changes with it.

## 3. Merge clouds and rain into the wind's passes

**Now.** Vapor is already part of `predict` and `carry` (`VAPOR_TOO` in `air_run.ts`), which took a third less time than
passes of its own and gave the same numbers to the bit. Cloud and drops still have `drops_side` and `drops_carry`, which read the same
cell table, neighbors, sides and mass fluxes again.

**Change.** Add cloud and drops to those slots the same way.

- *Buffers.* `predict` binds 10 storage buffers and would bind 12. `carry` binds 11, loses `SIDES` (section 2) and would bind 13.
- *Where the GPU has fewer,* the separate passes stay, as they do for vapor now. They are also the check.
- *The same numbers.* `drops_side` and the vapor's slot limit and clamp in slightly different words. Move the code as it is, and do not unify it.
- *Also, if the profile says so:* `drops_mix` into `mix`, by the same argument; and `rise_carry` into `carry`, if 16 buffers allow it.

*Done when* the state is the same to the bit with `join` on and off, `air-clouds-reference`, `air-water-reference` and `air-restart` pass, and the
profile shows a gain.

## 4. Slightly longer steps

This is the limit on the *step*: the Courant number, `physics.cfl`. The slope limiter stays as it is.

**Now.** `physics.cfl` is 0.8, and `reduce.wgsl` halves it: a step is 0.4 of the time that the fastest wave and wind take
across the smallest distance. For first-order upwind fluxes on hexagons, a simple count of what flows out of a cell gives a limit of
about 0.75. This scheme's own limit is not known.

**Change.** Try 0.9 and 1.0, which are steps 1.125 and 1.25 times as long. Both can be set today without new code.

1. *Find the edge.* On the CPU reference at small $`n`$, raise the number until a run blows up. Use only values with a margin of at least a fifth below that.
2. *Standard tests* at 0.8, 0.9 and 1.0: `air-rest`, `air-balance`, `air-mountains`, `air-rise-bubble`, `air-rise-wave`, `air-storm`, `air-zoom`, and `globe-jet`. Pass: every
   test's own limits hold, and no error grows by more than 5%.
3. *The 7 km storm*, 48 hours, compared with the same run at 0.8: rain over the county and the map correlation with NOAA's RRFS.

Clouds are the part most likely to object: their weight on the vertical motion blew up once already, with explicit steps of 8 minutes, and is now
inside the implicit solve.

*If it passes,* only `local-forecast` gets the new value at first. The other presets keep 0.8 until their own tests have run.

*A second step, independent of this one:* take the largest of (signal / own cell size) over the cells, where the code now divides the smallest cell by the
fastest signal anywhere. On the storm at hour 48 that was worth a factor of 1.11, since the strongest jet lay 4100 km from the smallest cells. On the
free-form grid it also keeps a single tight cell in the ramp from setting everyone's step.

**What it showed** (2027-01-01). Both changes are in. The air in layers takes its step from each cell's own size, and `local-forecast` has `physics.cfl` 1.

- *The edge.* Forecasts of 12 hours at $`n = 64`$ and zoom 10. With the old rule 1.4 held and 2.0 did not. With each cell's own size 1.25 held and 1.4 did not. So 1.0 is a fifth below a value that is known to hold, and no more than that should be tried.
- *Standard tests.* All pass their limits at 0.9 and 1.0 but `air-zoom`, which compares with a reference that takes its own steps at 0.8. Most errors change by under 5%. A few that are tiny grow more: the false cold beside the bubble from 0.0015 to 0.0021 K, and the pressure of the storm's quiet half at $`n = 32`$ on day 4 from 0.26 to 0.30 hPa.
- *The 7 km storm*, 48 hours from the 3 km analysis at $`n = 64`$ and zoom 16, in mm:

| Run | Steps | Wall time | County | LA and Ventura | Map | $`r`$ with the RRFS |
|---|---|---|---|---|---|---|
| RRFS | | | 52.5 | 107.8 | 42.4 | |
| Old rule, 0.8 | 24,967 | 348 s | 69.2 | 112.6 | 44.1 | 0.824 |
| Own size, 0.8 | 22,847 | 323 s | 63.2 | 115.2 | 44.3 | 0.831 |
| Own size, 0.9 | 20,304 | 289 s | 65.8 | 112.8 | 44.4 | 0.821 |
| Own size, 1.0 | 18,299 | 263 s | 65.8 | 110.5 | 44.1 | 0.820 |

Rain in the one cell at downtown San Diego went from 36 to 73 mm among these runs (RRFS 51). Judge a run by areas.

## 5. The free-form grid

### What the prototype shows

Points are spread by a wanted cell size and relaxed to the weighted centers of their cells, halved three times from a coarse start. All of it ran on the CPU in
under a minute, in Python. Wanted sizes: 2.5 km at San Diego; 20 km in an oval of 7000 by 3400 km
over the North Pacific; 100 km at most; and 20 m of growth for each kilometer in between.

| Version | Cells | Smallest distance | Step against today's |
|---|---|---|---|
| Today's grid | 655,362 | 2.30 km | 1 |
| Free everywhere | 288,002 | 1.07 km | 0.46 |
| A regular patch held out to 420 km | 299,010 | 1.49 km | 0.65 |
| The same, and points that crowd a neighbor dropped | **255,183** | **2.50 km** | **1.09** |
| The same with faster growth (30 m a km) and 120 km at most | 191,226 | 1.94 km | 0.84 |

Three things follow:

- **The fine zone must be a regular patch.** A grid that is free everywhere puts cells of five and seven sides beside San Diego. Their
  short distances halve the step, which undoes the gain. In the held patch all 71,074 cells within 350 km have six sides, and their distances agree to 0.1%.
- **Growth of 2% is safer than 3%** at the patch's rim.
- **The step counts as much as the number of cells.** Judge a grid by cells times steps.

In the fourth row 98.4% of the cells have six sides. The rest have five or seven, but 21 have four, and 164 have eight or nine. Those are faults of a short
relaxation and must go (below). Cells are 1.09 times longer than wide in the median and 1.44 times at the 99th percentile; the worst is 2.9.

### 5a. The grid maker

A tool, run by hand, that writes a grid to a file: `tools/globe_mesh/`. Start from the prototype.

- Repair the faults: no cell of fewer than five or more than seven sides, none longer than 1.8 times its width, no distance under 0.9 of the wanted size
  inside 500 km or 0.7 elsewhere. The tool refuses to write a grid that fails.
- Number the cells along a space-filling curve, so that neighbors lie close in memory. The prototype's order is nearly random and would be slow.
- Three sizes of the same design, with every length 1, 2 and 4 times as long: some 250,000, 63,000 and 16,000 cells. The small ones are for tests and weaker GPUs.
- The file holds the points, and the neighbors in order around each cell. Estimated size for the largest: 3 MB of points and up to 6 MB of neighbors before compression.

**Any place, not only San Diego.** The grid is made once in the place's own frame, with north up, and turned to the place that the user
picks. The second zone is then always the same oval to the west, which is upwind in the middle latitudes of both hemispheres (mirrored in the south). In the tropics the wind
comes from the east, and there the zoomed grid stays. *To decide:* whether the page offers this for every place, or for places between 25 and 60 degrees only.

### 5b. Tables and fits

- `GlobeGrid` gets a count of sides per cell and an offset into lists, in place of six slots a cell (`nbr`, `cellEdge`, `cellCorner`). The icosahedral grid becomes one
  way to fill it.
- `fit.ts` takes five to seven neighbors. The quadratic has five coefficients, so seven neighbors only overdetermine it more.
- The cell table on the GPU becomes a short fixed record (center, area, offset, count) and packed lists: per side a neighbor, a side and three weights of the
  gradient, and the square of weights for the values at the sides. It grows only where a cell has seven sides. Slots for seven in every cell would make the record 352 bytes, not 288.
- The shaders loop to the cell's count. `predict` keeps its sums in separate variables and gets a seventh: arrays indexed at run time have crashed drivers here.
- Everything else that assumes six: `moist.ts` (`aroundTable`) and `air/{mix,mix_rate,force,curl}.wgsl`, `near_land.ts`, `reference/{atmosphere,rise,shallow}.ts`, and the
  one-layer solver's `predict`, `slopes`, `dye_side`, `update` and `forcing`. *Proposed:* only air in many layers gets the free-form grid, and a setup that asks for it with one
  layer is refused.

### 5c. Finding the cell under a point

Today `globe_find` walks down the icosahedron's halved triangles, in `find.wgsl` and `globeCellAt`. A free-form grid has no such tree. In its place:

- a coarse map of longitude and latitude, laid out like the zoomed grid's, that holds a cell near each texel;
- from there, steps to whichever neighbor is nearer until none is. On a grid whose cells are the points nearest to each center, that always ends at the right cell.

The users are `air/index`, `air/spread`, `sky_map`, `render/globe.wgsl`, `render/slice.wgsl`, `capture.ts`, `app.ts`, `profile.ts` and the probe. Those that blend three corners take
the cell and the two neighbors around the point. The page's map keeps its zoomed layout, which is only about display.

### 5d. Setup, saves and restarts

- An option next to *Zoomed-in grid*: `domain.globe.grid`, `even` or `free-form`, with its rules in `options.ts`, the schema, the random tests and the docs.
- A saved file names its grid and a checksum of it. `shape.ts` refuses a restart on another one. Files of today's grids still load.
- The forecast's start needs no change: `gfs.ts` and `hrrr.ts` fill cells by their centers.

### 5e. Checks

In this order, and each must pass before the next:

1. *Unit tests of the grid:* areas add up to the sphere's; every side is shared by two cells that agree on it; the points find their own cells; each centroid is in its own cell.
2. *Fits:* a smooth field's gradient and side values converge at the same order on the three sizes as on the icosahedral grid.
3. *Nothing happens when nothing should:* `air-rest`, also over the Earth's mountains. Wind that grows where the cell size changes is the main danger of a grid like this.
4. *GPU against reference:* `air-gpu-reference`, `air-water-reference`, `air-clouds-reference` and `air-rise-reference` on the smallest grid.
5. *Known flows:* `air-balance` and `air-storm` with the storm track across the ramp, against the icosahedral grid with as fine cells there.
6. *The storm*, in section 6.

## 6. The storm again

The same start (2026-12-31 12 UTC, HRRR inside the GFS) for 68 hours, to midnight on Saturday, on the 255,000 cells. Compare with today's 2.4 km run, the RRFS,
the GFS and the gauges (`runs/san-diego-storm-2026-12-31/score.py`): rain by area and 6-hour window, the map correlation, and time per simulated hour.

*A test worth doing before section 5:* the 7 km storm at $`n = 64`$ and zoom 16, against $`n = 128`$ and zoom 8. The cells are as fine at San Diego, but the far Pacific is four times as
coarse. If the rain hardly changes, a stronger zoom gives most of the gain at once, and the oval over the Pacific is not needed. It takes little GPU time and needs only a higher limit on the zoom.

**What it showed** (2027-01-01; 48 hours, `physics.cfl` 1, rain in mm):

| Run | Cells | Wall time | County | LA and Ventura | Map | $`r`$ with the RRFS |
|---|---|---|---|---|---|---|
| RRFS | | | 52.5 | 107.8 | 42.4 | |
| $`n = 128`$, zoom 8 | 163,842 | 1313 s | 48.5 | 128.7 | 45.7 | 0.739 |
| $`n = 64`$, zoom 16 | 40,962 | 263 s | 65.8 | 110.5 | 44.1 | 0.820 |

The first day's rain is nearly the same ($`r = 0.95`$ between the two). The second day's is not ($`r = 0.61`$), so the far Pacific does matter by then, but the finer ocean did not bring the run nearer to the RRFS. One storm cannot
show that a coarse ocean is better. It does give no reason to pay for a fine one.

*What follows.* A stronger zoom does more than the free-form grid, with almost no new code: $`n = 128`$ at zoom 24 has cells of about 2.3 km at the place, and 163,842 of them in all, where the free-form grid needs
255,183 and today's run 655,362. Its ocean is three times as coarse as that of $`n = 128`$ at zoom 8; the test above had four times. Proposed: raise `MAX_ZOOM`, run the 2.3 km storm so, and build the free-form grid only if that fails.

## 7. What to expect

| Change | Factor | Basis |
|---|---|---|
| 255,183 cells, not 655,362 | 2.6 | counted; time in proportion to cells is assumed |
| Smallest distance 2.50 km, not 2.30 | 1.09 | measured on the prototype |
| Sections 2 and 3 | 1.15 to 1.3 | estimate, until the profile |
| Courant number 0.9 to 1.0 | 1.125 to 1.25 | exact, if the tests allow it |
| **All together** | **about 3.7 to 4.6** | |

Ten simulated minutes would take some 20 to 25 s, not 93, and the 68 hours about 2.5 hours, not 10.5. The cells at San Diego are 2.5 km, a
little coarser than today's 2.3: part of the gain is that.

## 8. Risks

- **False waves at the ramp.** Waves that the fine cells carry cannot go on into coarse ones, and may be reflected. Test 3 and 5 of section 5e look for it. The remedy is a gentler ramp, which costs cells.
- **Accuracy at cells of five and seven sides.** They lose some. They lie outside 420 km, where the weather still passes on its way in.
- **The ocean oval may not help.** The test in section 6 says so before it is built.
- **Work.** The lookup (5c) touches the renderer, and an error there shows as a wrong picture over a right run. Keep the icosahedral grid's path untouched.
- **Going back.** Sections 2 to 4 stand alone. The free-form grid is an option, and the zoomed one stays the default until the storm's comparison is in.

## 9. Order of work

| Stage | What | Needs the GPU |
|---|---|---|
| 0 | Profile and saved baseline | yes |
| 1 | Side values by side (section 2) | for checks |
| 2 | Clouds and rain in the wind's passes (section 3) | for checks |
| 3 | Longer steps (section 4) | yes |
| 4 | The coarse-Pacific test (section 6) | yes; a stop here if it says the oval is not needed |
| 5 | Grid maker (5a) | no |
| 6 | Tables, fits and the CPU reference (5b) | no |
| 7 | GPU tables and lookup, setup, saves (5b to 5d) | for checks |
| 8 | Checks of section 5e | yes |
| 9 | The storm again, and the docs (`docs/numerics.md` section 33, `docs/setups.md`) | yes |
