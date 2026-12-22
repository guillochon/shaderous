# Plan: a lensed view (light bent by the metric, in the 3D viewer)

Status (2026-12-21): stages 1 to 4 done (sections 9 and 10), with stage 5's isosurfaces (2026-12-13) and
stage 7's far field beyond the box. Not done: the rest of stage 5 (picking, field lines), stage 6,
the rest of stage 7, and the GPU tests. Written after the evolving metric reached two stars in
orbit (`plans/evolving-metric.md` section 10) and with gas on a fixed Kerr metric long in
place (`docs/numerics.md` section 31), when neither was drawn as it would be seen: the volume
view's rays were straight lines through the box.

## 1. Goal

An option of the volume view, `lensed`, for any run with a metric: the rays of the picture
are the paths light takes. A black hole shows its shadow and the ring of light about it, a
disk its far side lifted over the hole, two holes their two shadows and what each does to the
other's, a neutron star more than half of its surface. It applies to

- gas on the fixed Kerr metric, with or without a magnetic field (section 31: closed form),
- gas on a stored metric (`gr/stored.ts`),
- an evolving metric, on the uniform grid and on blocks, in vacuum or with gas
  (`gr/z4c.ts`, `gr/z4c_blocks.ts`, `gr/coupled.ts`).

| Stage | Result | Size |
|---|---|---|
| 1 | Float64 reference of the rays, its float32 twin, and the tests of section 6 | Small |
| 2 | The fixed Kerr metric in the ray-marcher: fog, a sky to see the bending against, the shadow. Cost measured | Medium |
| 3 | A metric read from textures: stored metrics, and gas with a metric on the uniform grid | Medium |
| 4 | The evolving metric on blocks: two holes, a star on the adaptive mesh | Medium |
| 5 | The rest of the volume view along bent rays: isosurfaces, picking, tubes and overlays | Medium |
| 6 | The frame that turns with the orbit: most of light's travel time, at no cost | Small |
| 7 | Open: brightness as seen (Doppler and gravitational shift), the metric beyond the box, a camera near the hole | Open |

Stages 2 and 3 do not depend on each other beyond the shared ray step. Stage 2 alone is
worth shipping: it covers every GRMHD preset.

### Non-goals

- **Light's travel time.** A picture is made from one moment of the run: the gas and the
  metric are taken as they are on the slice being drawn, as if frozen while the light
  crosses. For an evolving metric this is not what a far observer sees (light crosses a box
  of 100 M in half an orbit of two holes about to merge), and it depends on the slicing. It
  is the picture every frame can afford, and is said to be so in the docs. What is not
  left out is the part of it that is an orbit's turning (stage 6, section 3): no history is
  kept, and nothing that is not rotation is corrected (a head-on collision, a jet, the
  inspiral's shrinking, merger and ringdown).
- **Radiative transfer.** The colors stay the transfer function's: a visualization of a
  field, not a spectrum. Stage 7 may scale brightness by the shift; synchrotron images of a
  disk are another plan (`plans/radiation-light-curves.md` is the nearest).
- **The slice and projection views**, which are maps of the grid, not pictures.
- **Polarization, a moving camera's aberration.**

## 2. What there is

- `render/raymarch.wgsl`: one fragment shader, front to back, the ray `ro + rd t` clipped to
  the unit box; samples from the `<volume>` slot (`vol_look(p)`, any point of the box: the
  uniform display volume or an adaptive mesh's leaves, `render/volume_uniform.wgsl`,
  `render/volume_atlas.wgsl`); step `vol_step` (two thirds of a cell); up to 1024 samples
  uniform, 4096 on blocks. Isosurfaces are found and shaded in the same loop.
  `render/pick.wgsl` marches the same ray to say what is under the pointer.
- Field lines as tubes, particles, paths and overlays are rasterized with the camera's
  straight projection and composited by depth along the ray (`TUBE`, `TUBE_T`).
- The camera: an eye outside or inside the box, in the box's units ([-0.5, 0.5]^3).
- The fixed Kerr metric in closed form, with the derivatives the gas's source needs
  ($`\partial_i H`$, $`\partial_i l_j`$: `gr/metric.wgsl`).
- A stored metric: lapse, shift and $`\gamma_{ij}`$ at cell centers in three textures, with
  fourth-order differences (`gr/metric.wgsl`, "A stored metric").
- An evolving metric on blocks is drawn through a resample onto a uniform box, 128 cells
  across by default (`gr/z4c_blocks_show.wgsl`: lapse, $`\chi`$, K, the constraint, the
  wave, the shift's size). The fine cells at a hole are not in it.
- Horizons found by the run (center, radius or a surface of free shape:
  `gr/metric_run.ts`), drawn as outlines; for Kerr, the horizon's radius in closed form.

## 3. The rays

**Equations.** Light in 3+1 form, with coordinate time as the parameter and the covariant
spatial momentum $`p_i`$ as the unknown beside the position:

```math
\frac{dx^i}{dt} = \alpha\,\frac{\gamma^{ij} p_j}{|p|} - \beta^i,\qquad
\frac{dp_i}{dt} = -|p|\,\partial_i\alpha + p_j\,\partial_i\beta^j
  - \frac{\alpha}{2|p|}\,p_j p_k\,\partial_i\gamma^{jk},\qquad |p| = \sqrt{\gamma^{jk}p_j p_k}.
```

The null condition is built in (the energy is $`\alpha|p| - \beta^i p_i`$, never solved
for), so single precision cannot drift off the light cone; only the direction carries
error. The equations do not care about the size of $`p`$: it is renormalized every step,
which keeps float32 in range near a horizon. Rays are followed backward from the eye (the
sign of $`t`$).

For Kerr in Kerr-Schild form everything is flat space plus a term in $`H`$, as for the gas:
$`\gamma^{ij} = \delta_{ij} - 2H l_i l_j / s^2`$, and the right side is written with
$`\partial_i H`$ and $`\partial_i l_j`$, which `gr/metric.wgsl` already has. Far from the
hole the right side goes to zero by itself and the ray is straight to rounding.

**Stepping.** Second-order midpoint to begin with (two evaluations a step); the reference
decides whether the ring of light needs fourth order. The step is the smaller of the gas's
(`vol_step`) and a limit on how far the direction may turn in one step (a few hundredths of
a radian: about $`0.02\,r^2/M`$ far away). Where the turn limit is the larger by far
(most of the box), the metric is evaluated once per several gas samples and the samples are
placed along the chord: the bending costs little where there is little.

**Where a ray ends.**

- In a hole: inside the Kerr horizon (closed form), inside a horizon the run has found
  (spheres about their centers at the smallest radius of the surface: up to two), or where
  the lapse is below a floor (0.1: a hole not yet found, a star collapsing). Black.
- On the sky: beyond a sphere about the box (section 4), in the direction it then has.
- At the sample limit (a ray circling near the ring of light): black, and counted in the
  tests so the limit is known to be enough.

A ray may leave the box and come back; the march tests the box per sample instead of
clipping once.

**The camera.** The eye is a point of the slice and the pixel's direction is taken as
$`p_i`$ in the flat frame of the box. That is right to $`M/r`$ at the eye: fine from
outside the box, wrong for an eye close to a hole (stage 7: the frame of the slice's
observer there, $`p_i = e^{\hat a}{}_i n_{\hat a}`$ from $`\gamma_{ij}`$).

**The frame that turns with the orbit** (stage 6; the option `retarded`, off by default).
Two bodies in orbit before merger are nearly unchanging in the frame turning at the orbit's
rate $`\Omega`$, and in that frame a frozen slice is the right thing to follow light
through. Its coordinates differ from the run's by a shift:

```math
\beta^i \to \beta^i + (\Omega \times x)^i,\qquad
p_j\,\partial_i\beta^j \to p_j\,\partial_i\beta^j + (p \times \Omega)_i .
```

Both terms are closed form: one cross product in each equation, no texture read, and every
ray then sees the metric and the gas turned back by $`\Omega`$ times the time its light
has been on the way. The frames agree on the plane through the center that faces the eye,
so the center is seen as it is on the slice and the near and far sides are turned forward
and back from it; the eye's own rays start with the time light takes from that plane
already counted (flat, from the eye's distance). $`\Omega`$ and its axis come from the
tracked holes or the stars' density peaks (two positions a few steps apart), about the
center of mass.

On the fixed Kerr metric the rays are exact already, the metric being the same at every
time and unchanged by a turn about the spin. Only the gas is turned back: each sample is
read at its point turned about the spin axis by $`\Delta t/(r^{3/2} + a)`$, the rate of a
circular orbit at its radius, with $`\Delta t`$ the coordinate time the ray has run. No
read is added. (Wrong where the gas does not orbit: a jet, the plunging region, a disk
tilted to the spin. There it is no worse than the frozen picture to first order in how far
the turn is from the gas's own motion.)

How much it mends: two stars 30 apart ($`\Omega = 0.0072`$) are 6 degrees out between
their near and far sides in the frozen picture; two holes 6 apart ($`\Omega \approx
0.08`$) about 14. It is an extrapolation by one rate: it holds while $`\Omega`$ changes
little in a crossing time, so not at merger, and light that circles a hole before leaving
(tens of M on the way) is turned back by more than the orbit has stayed the same for.

## 4. Where the metric comes from

| Run | Source for the rays | Stage |
|---|---|---|
| Fixed Kerr (GRMHD): 3D, (R, z), uniform or adaptive mesh | Closed form, any point, also beyond the box | 2 |
| Stored metric, uniform | The stored textures | 3 |
| Gas and metric together, uniform grid | The metric's own state textures | 3 |
| Evolving metric on blocks (vacuum, or with gas on the adaptive mesh) | A resample onto a uniform box, as the picture's fields are | 4 |

**The lens box (stages 3, 4).** Ten numbers a cell: $`\alpha - 1`$, $`\beta^i`$,
$`\gamma_{ij} - \delta_{ij}`$, in three `rgba16float` or `rgba32float` textures the size of
the display volume, written when the display volume is. For an evolving metric they are
formed from $`\chi`$, $`\tilde\gamma_{ij}`$, $`\alpha`$, $`\beta^i`$ by a second output of the
pass that already resamples the blocks (`z4c_blocks_show.wgsl`); mirrors and the half turn
are unfolded there, as now. The rays read them trilinearly; the derivatives are the exact
gradient of the trilinear field from the same eight texels (no second lookup), which is
continuous along a ray within a cell and first-order across faces. Whether that is smooth
enough is stage 3's first measurement; the fallback is the cubic B-spline of eight lookups
the isosurfaces use (`lin_smooth`).

Tensors are written out as scalars: no arrays indexed at run time in WGSL (Firefox).

**What the lens box cannot hold.** At 128 to 256 cells across a box of 96, a cell is 0.4 to
0.75: a hole of mass 1 is two or three cells. The shadow's edge comes from rays that pass
at 1.5 to 3 horizon radii, so it will be soft and its size off by a cell. Two remedies, in
order: a second, small lens box about each hole the run tracks (the same pass, another
origin and cell size; the ray reads the finest box that holds the point); then, if wanted,
reading the metric's blocks directly as `volume_atlas.wgsl` reads the gas's, which costs
a block search per evaluation.

**Beyond the box.** Kerr's closed form holds everywhere, so stage 2 bends rays between the
eye and the box too. A box of textures ends at its faces; what is left out is a turn of
about $`2M/R`$ for a box of half-width $`R`$ (a quarter of the whole for a ray at
$`b = R/2`$). Stage 3 takes space as flat outside; stage 7 continues with one mass's far
field, the mass from the run (the total at the faces), matched at a sphere inside the box.

**(R, z) runs.** The display volume is already revolved about the axis for the picture
(`vol_revolved`); the Kerr closed form is three-dimensional. Nothing special.

## 5. What is drawn

- **Fog.** The existing emission and absorption, sample by sample along the bent path. The
  length a sample stands for is the coordinate length of its piece of the path.
- **A sky.** With nothing behind a hole there is no bending to see, and a vacuum run has
  nothing else. A view option `sky`: `none` (the background color, as now), `grid` (lines
  of latitude and longitude on the far sphere, each quadrant its own tint, which is what
  shows which way an image is turned), `stars` (points from a hash of the direction).
  Procedural, no texture to load. Drawn only where the ray ends on the sky.
- **Isosurfaces (stage 5).** Found along the bent path as now along the straight one; lit
  with the direction of the ray where it meets them.
- **Picking (stage 5).** `pick.wgsl` takes the shared ray step, so the pointer picks what
  is seen there.
- **Tubes, particles, paths, overlays (stage 5).** Rasterized geometry cannot be bent by
  the fragment shader. First: with `lensed` on they are not drawn in the volume, and the
  panel says so. Then, for field lines only (the one that matters for GRMHD): tubes as
  capsules tested along the ray in the march, a few hundred segments from a buffer, if the
  cost allows. The horizon's outline becomes unnecessary: the shadow is the picture of it.
- **The option.** `lensed` and `sky` in `render/view_options.ts`, so the link, the API,
  the setup document's `view`, the headless runner and movies have them without more
  (`node tools/gen.mjs`). Shown in the View panel only for a run with a metric; default off.
  On for the black-hole presets once stage 2's cost is known.

**Cost.** Today a sample is one to eight lookups. A lensed sample adds a metric evaluation:
arithmetic only for Kerr, 24 texel loads for a lens box. Budget: no worse than half the
frame rate of the unlensed view at the same size on the desktop GPU, and the view drops to
half resolution while the camera moves if it is. The lensed march is its own pipeline
(a `<rays>` slot beside `<volume>`: straight, Kerr, lens box), compiled when first asked
for, so the unlensed view costs what it does now. Measured in stage 2 before anything else
is built on it.

## 6. Tests

**Reference (`src/reference/lensing.ts`, float64, and the same in float32).** The equations
of section 3 as the shader will write them, on the closed-form Kerr metric and on a metric
given as a function.

- Weak field: the turn of a ray passing at $`b = 100M`$ is $`4M/b`$ to its second-order
  term.
- Schwarzschild: rays at $`b`$ just above and below $`3\sqrt3\,M`$ escape and are caught.
- Kerr, $`a = 0.9`$, an eye in the equatorial plane: the shadow's left and right edges
  against their closed forms.
- Kept along every ray: the energy, the angular momentum about the spin, Carter's constant.
  In float32 these say how many turns about the ring of light can be trusted.
- The same rays with the metric sampled on a lattice and interpolated as the lens box is:
  the error in the direction a ray leaves in, against cell size. This sets the lens box's
  size and says whether the trilinear gradient is enough.

**GPU.**

- A small picture of the `grid` sky behind a Schwarzschild hole: the shadow's radius within
  a pixel of $`3\sqrt3\,M`$ as seen from the eye's distance.
- Kerr through the closed form against Kerr written into stored textures
  (`kerrSchildStored`): the two pictures differ by less than a set amount outside a band
  about the shadow's edge.
- The fixed Kerr metric in an evolving run's gauge is not the same picture (other
  coordinates); the test there is a single hole's shadow being round and of the size its
  horizon mass gives, to the lens box's cell.
- `lensed` off: the picture is bit for bit what it was.

## 7. Stages

1. **Reference and tests** (section 6, first list). Decides: midpoint or fourth order; the
   turn limit per step; the sample limit; whether float32 needs anything beyond
   renormalizing $`p`$.
2. **Kerr in the ray-marcher.** The `<rays>` slot; `gr_ray_rhs` in `gr/metric.wgsl` beside
   the gas's source; the march's loop taking its point and direction from the ray step;
   ends in the hole and on the sky; `sky`; the option, panel, link and docs. Fog only. The
   GRMHD presets looked at one by one (torus, the tilted disk, Bondi flow), cost measured
   on the desktop GPU and on a laptop's.
3. **Lens box.** The three textures and their fill from a stored metric and from the
   uniform metric's state; trilinear value and gradient; flat beyond the box. A star's
   picture (one star: more than half its surface seen, its limb brighter in fog).
4. **Blocks.** The second output of the blocks' resample; a small lens box about each
   tracked hole; rays ending in found horizons and at the lapse floor. Two holes in orbit
   and through merger; two stars to collapse.
5. **The rest of the view.** Isosurfaces, picking, field lines; what is hidden and said so.
6. **The frame that turns with the orbit** (section 3). `retarded`; the two terms in the
   ray step; $`\Omega`$ from tracked holes and from stars' density peaks; the disk's turn
   in the Kerr sampling. Reference test: a point of light on a circular orbit in flat
   space, seen where it was when the light left, to the order of the extrapolation. Looked
   at: two stars in orbit and two holes, on and off.
7. **Open** (below).

## 8. Open questions and risks

1. **Cost on blocks.** The atlas march is already the expensive view (4096 samples). If the
   lensed one is too slow there, it renders at half resolution always, or only on pause.
2. **The lens box's resolution** near a puncture, where $`\chi \to 0`$ and
   $`\gamma_{ij} = \tilde\gamma_{ij}/\chi`$ is huge and badly interpolated. Rays stop at
   the horizon before that matters only if the horizon is resolved by the box; hence the
   small box per hole, and the lapse floor as the backstop.
3. **Frozen light and the gauge** (non-goals). In the moving-puncture gauge the slice near
   a hole is far from any observer's "now"; pictures of two holes will look right in their
   shapes and wrong in their timing. If that matters, the fix is to keep a short history of
   lens boxes and read them at the ray's own time, which is memory, not method. Stage 6
   takes the orbit's turning out of this for nothing; what is left is the timing of
   whatever is not rotation, and the gauge's part.
4. **Brightness as seen** (stage 7). Scaling emission by the cube or fourth power of the
   shift needs the gas's velocity at each sample (three more channels in the display
   volume) and a decision on what the transfer function's color then means.
5. **Beyond the box, and an eye near a hole** (stage 7; sections 3, 4).
6. **Mirrors and octants.** The display volume is unfolded for the picture; the lens box
   must be unfolded the same way, including the sign of the shift's and the metric's
   off-diagonal parts across each mirror.

## 9. Done (2026-12-13): stages 1 and 2

- **Reference** (`src/reference/lensing.ts`, `tests/unit/lensing.test.ts`): the equations in
  any metric (`rayRate`) and in Kerr-Schild's closed form as the shader writes it
  (`kerrRayRate`, with a rounding for single precision), agreeing to 1e-13; the tests of
  section 6's first list. Numbers in docs/numerics.md section 31, "The lensed view".
- **Decided by it.** Fourth order, not the midpoint: with steps limited to a turn of 0.1 and
  0.3 of the distance from the hole, the midpoint puts the shadow's edge 0.35 M out and
  fourth order within 0.001 M, at 140 steps for the worst ray. Single precision needs
  nothing beyond setting |p| to 1 each step (the same edge, the same constants). 256 steps
  are enough. A ray ends at 1.03 horizon radii.
- **The lattice** (stage 3's question). Trilinear values with their exact gradient: rays
  passing at 12 M or more leave within 1e-4 radians at cells of M / 2, but at 8 M the error
  is 7e-3 and does not fall steadily with the cell (the gradient is first order and uneven
  along a ray), and at 5.5 M it is 0.1. Stage 3 should start from the smooth interpolant
  (`lin_smooth`'s B-spline), not the trilinear one.
- **In the ray-marcher** (`render/rays_kerr.wgsl`, the `<rays>` slot; `renderer.ts`
  `lensOf`, `lensVolume`). Its own pipeline, compiled when a lensed frame first asks. Not in
  `gr/metric.wgsl` as planned: the picture's lengths are the view's box, so the hole's
  place, mass and spin come in the camera's block, and the closed form is written again
  there. Each step's chord carries the gas's samples, so the metric is evaluated four times
  a step, not per sample.
- **Options** `lensed` (link `lens`) and `sky` (0 none, 1 grid, 2 stars; a whole number, not
  a name), in the View panel for a run on the closed-form Kerr metric. Off by default in
  every preset.
- **Looked at:** the torus without spin, with spin, tilted with a field, on the adaptive
  mesh, and (R, z) revolved. The shadow's size in pixels against 3 sqrt(3) M: within half a
  pixel. Cost on an RTX A5000: 2.3 ms per million pixels over the straight picture (uniform
  grid), 2.7 on the adaptive mesh, from screenshots of 8 and 33 million pixels with the
  readback in both. Not measured: a laptop's GPU; the straight picture's own cost apart
  from the readback, so the budget of section 5 (half the frame rate) is not checked.
- **Not done of stage 2:** the GPU tests of section 6 as tests (the shadow's size was
  measured by hand in the page; `lensed` off is the same shader text as before but for one
  branch on a constant, not compared bit for bit); the Bondi preset was not looked at; the
  presets are not switched to `lensed`. Rays that run out of steps are black, uncounted.

## 10. Done (2026-12-13): stages 3 and 4, and the far field of stage 7

- **The lens box** (`render/lens_box.ts`, `render/lens_box.wgsl`): not three textures read
  by `textureLoad` as section 4 had it (ten quantities, eight texels each, four evaluations
  a step: seconds a frame), but one `rgba16float` texture of ten boxes stacked along z, a
  texel a quantity's value and its gradient by central differences, sampled with the linear
  filter: ten lookups an evaluation. The inverse metric is what is stored, so the rays
  invert nothing. Half-floats are enough because the gradient is stored, not differenced
  from them. At most 128 cells a side (168 MB).
- **Sources** (`Simulation.lensSource`): the gas's stored metric on a uniform grid (fixed, or
  evolved beside the gas), an octant with three mirrors unfolded when its images are shown;
  a metric on blocks (holes in vacuum; stars on the adaptive mesh) by
  `gr/z4c_blocks_lens.wgsl`, a sibling of the display's resample. Filled again when the
  metric has stepped. `lensKind` says which runs: a cubic box, in 3D.
- **The rays** (`render/rays_box.wgsl`; the march along a chord and the sky are shared with
  Kerr's in `render/rays_march.wgsl`). Reference: `latticeSlice`, second order in the cell.
- **The far field** (stage 7's first item, brought forward: with boxes of 16 to 24 M the
  kink at the faces was plain in the sky's grid). One mass at the box's middle in isotropic
  coordinates, its mass read from the lapse at the middles of the faces, in the shader.
- **The chip.** "Lensed · approximate" over the view and on screenshots and movies, for Kerr
  too; its tip says in what.
- **Looked at:** one hole (box 16, cells M / 8) at the start and at t = 20, in the trumpet
  gauge: shadow, ring, the sky's grid continuous across the faces. Cost 10 ms per million
  pixels on the RTX A5000.
- **The small box about each tracked hole** (section 4): 64 cells, three masses to a side,
  for up to two holes of a run of black holes in vacuum (`LensSource.holes`), in a second
  texture; the two holes' cells go from 0.19 to 0.05. Not for a hole a star collapses to.
- **Not done:** rays ending in found horizons (the
  lapse and the stall end them). GPU tests. The far field's mass is at the middle and at
  rest whatever the run has.
