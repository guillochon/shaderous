# Spherical runs in 3D: (r, θ, φ)

Spherical runs are 2D today, in $`(r, \theta)`$, bodies of revolution about $`z`$
(docs/numerics.md section 22, "Spherical (r, θ) runs"). This plan adds the third axis, the
azimuth $`\phi`$, on the uniform grid and on blocks, for hydrodynamics, special relativity,
passive species and cooling, so that a jet can break out of a star in 3D spherical coordinates
(the presets `sr-jet-breakout-3d` and `sr-jet-breakout-cooling-3d`).

## 1. Layout: the jet on the equator

A jet along the polar axis would cross the coordinate axis, which then has to pass gas to the
cell at $`\phi + \pi`$, and the cells next to the axis are $`r\sin(\Delta\theta/2)\Delta\phi`$
wide: about 80 times narrower than the equator's at 64 cells over $`[0, \pi/2]`$ and 256 in
$`\phi`$, a timestep as much smaller, and worse where the jet is refined. Codes merge $`\phi`$
cells near the axis to avoid it. Here instead (chosen 2026-11-30) the jet runs along the
equator, $`+x`$ ($`\theta = \pi/2`$, $`\phi = 0`$), in the best-shaped cells of the grid, and
the poles are cut out:

| Code axis | Meaning |
|---|---|
| x | $`r`$, from $`r_\text{min}`$ to the box side, uniform or logarithmic (as in 2D) |
| y | $`\theta`$, from $`\theta_c`$ to $`\pi - \theta_c`$: cones of half-angle $`\theta_c`$ about $`\pm z`$ are not in the grid; their surfaces are reflecting walls |
| z | $`\phi`$: over $`[-\pi/2, \pi/2]`$, both faces reflecting (the half of space $`x > 0`$: the plane $`x = 0`$ a plane of symmetry, one jet and its mirror image), or over $`[-\pi, \pi)`$, periodic |

`domain.geometry: "spherical"` with `ndim: 3`, and two new keys: `domain.thetaCut` (degrees,
default 10) and `domain.phi` (`"half"`, default, or `"full"`). The same $`n`$ cells along each
axis: at the equator a cell's $`\theta`$ and $`\phi`$ sides are then nearly equal
($`(\pi - 2\theta_c)/n`$ and $`\pi/n`$ for a half).

The cut cones are the price: perpendicular to the jet, but a cocoon that grows sideways reaches
their walls, where it reflects. And next to them the $`\phi`$ cells are $`\sin\theta_c`$ of the
equator's width (0.17 at 10°): on a uniform grid the step is that much smaller. On blocks the
jet's refined blocks are smaller still and set the step; per-block timesteps take the rest.

## 2. Geometry

Everything stays a closed form of the indices (as in 2D, no differences of $`r^3`$ or
$`\cos\theta`$):

- $`\theta`$ of face $`j`$ is $`\theta_c + j\Delta\theta`$; $`\sin`$ of a face formed from the
  nearer cut, $`\sin(\theta_c + \min(j, n - j)\Delta\theta)`$. With $`\theta_c = 0`$ these are
  the 2D grid's bit for bit (the offset is a constant added as 0).
- Volume $`\tfrac13\Delta(r^3)\,\Delta\cos\theta\,\Delta\phi`$ (in 2D, $`2\pi`$ for
  $`\Delta\phi`$).
- The $`\phi`$ faces' weight, area $`\times\,\Delta x`$ / volume:
  $`\langle 1/r\rangle\Delta x\;\Delta\theta / (\Delta\cos\theta\,\Delta\phi)`$, the same on both
  faces; lever arm 1 for every momentum (across a $`\phi`$ face $`r\sin\theta`$ does not change).
- $`h_\phi = \Delta x / (r\sin\theta\Delta\phi)`$, taken as the face weight above (the cell's
  volume over its $`\phi`$ face's area), for the predictor's slopes and the timestep.
- The sources are the 2D ones. The geometric terms of a spherical divergence come from the
  turning of the basis with $`\theta`$ and $`\phi`$, which the 2D sources already hold
  ($`v_\phi^2`$ in the radial and polar sources, the lever arms for $`r\sin\theta\,v_\phi`$); what
  3D adds is the $`\phi`$ faces' fluxes. Uniform pressure stays balanced: the two $`\phi`$ faces
  weigh the same, so their pressures cancel in the $`\phi`$ momentum, and the radial and polar
  balances are the 2D ones.
- The walls at the cuts reflect $`v_\theta`$ only ($`v_\phi`$ is not flipped: they are walls,
  not an axis); their face weights are no longer 0.

## 3. Stages

1. **Uniform grid, hydrodynamics.** `SphGrid` gains $`\theta_c`$ and $`\Delta\phi`$ (Params);
   `SphCell` gains the $`\phi`$ weight and $`h_\phi`$; update, predictor (Newtonian and
   relativistic), rates and the species pass take the $`\phi`$ faces; the boundary map's axis
   rule applies only where $`\theta_c = 0`$; the initial state places parts at
   $`(x, y, z) = r(\sin\theta\cos\phi, \sin\theta\sin\phi, \cos\theta)`$ and turns their
   Cartesian velocities to $`(v_r, v_\theta, v_\phi)`$ (2D keeps $`(R, z)`$); diagnostics' volumes.
   Refusals: gravity, MHD, radiation, viscosity, conduction, frames, shear, cosmology, mirrors
   (the half range is the mirror), particles.
   Tests: gas at rest (uniform pressure held to rounding), a blast at the origin (the shell at
   one radius on every ray, and at the 2D run's radius), a blast off-center (against a 3D
   Cartesian run), conservation with the full periodic range, and the 2D runs unchanged bit for
   bit.
2. **Blocks.** The level grid in 3D (`blk_sph`), prolongation (no shift along $`\phi`$: the
   children's volumes do not change with $`\phi`$), restriction and the matched fluxes'
   fine-face areas for $`\phi`$ faces (each child's face area goes as $`\Delta(r^2)`$, not
   equal), regrid. Tests as stage 1 on two levels; per-block timesteps.
3. **Special relativity, species, cooling** in 3D spherical (the relativistic rate's $`\phi`$
   axis), the display (slices through the origin, mapped to $`(r, \theta, \phi)`$, as the 2D view
   maps its half-disk), probes and `.athdf` output (`spherical_polar`, the third axis's faces).
4. **Presets**: the breakout flow in 3D (its jet along $`+x`$), `sr-jet-breakout-3d` and
   `sr-jet-breakout-cooling-3d` on blocks of 3 levels; their tests; docs and the paper.

## 3.1 As built: stage 1

- `SphGrid` carries the cut ($`t_0`$, from `P.sph.w`, which was an unused 1 and is 0 in 2D) and
  the step in $`\phi`$ ($`\pi`$ over the cells along it in 3D, by the run's axis count
  `P.geom.y`: on blocks `P.dims` is the atlas); `SphCell` the $`\phi`$ weight `wp` and
  `hp`. With $`t_0 = 0`$ and no $`\phi`$ step every 2D formula is the same expression as before.
- The $`\phi`$ faces' fluxes are weighed in the update and the species pass; the predictor's
  `g_hr.z` and the species' half step take `hp`; the rates (Newtonian and relativistic, on both
  grids) add the $`\phi`$ axis. The polar walls flip $`v_\theta`$ only.
- Positions: a 3D run's init is called with $`(r, \theta, \phi)`$ (the uniform grid passes
  $`\phi_k`$; blocks through `sphSetup`), and a setup's parts are placed at Cartesian
  $`(x, y, z)`$ with their velocities turned to $`(v_r, v_\theta, v_\phi)`$ (setup/compile.ts).
  The diagnostics' positions and momenta are Cartesian.
- `domain.thetaCut` (degrees, 1 to 28, default 10); 3D refuses gravity, radiation and, until
  stage 2, blocks.
- Tests (`src/validation/sph3d.ts`): `sph3d-rest` ($`|v|`$ $`4.4\times10^{-7}`$ uniform,
  $`3.4\times10^{-7}`$ logarithmic, after 100 steps at 64^3), `sph3d-blast` (the shell at 0.30781
  on every one of the $`64^2`$ rays and in the 2D run alike), `sph3d-offcenter` (mass and
  energy to $`3\times10^{-9}`$ and $`2\times10^{-8}`$; the $`\phi`$ mirror to $`2.7\times10^{-3}`$,
  where the same ball on a 3D Cartesian grid keeps $`y \to -y`$ to $`1.8\times10^{-3}`$: the
  Newtonian scheme does not hold mirror images to rounding in 3D). The 2D spherical tests and
  the relativistic jets give the numbers they did.

## 3.2 As built: stage 2

Most of the block grid needed nothing: a block's level grid (`sph_level`) takes the cut and the
$`\phi`$ step (doubled per level, like the other steps), restriction's child weights cover
$`\phi`$ as the equal pair they are, prolongation needs no shift along $`\phi`$, and the matched
fluxes' fine-face areas already split radial faces (by $`\Delta\cos\theta`$) from the others (by
$`r`$), which a $`\phi`$ face's area varies with as a polar face's does. Added: the $`\phi`$ faces
in the block update and species pass, `g_hr.z` in the block predictor and species half step,
the block boundary's axis rule (walls at the cuts), Cartesian diagnostics.
`sph3d-blocks`: the blast at the origin on two levels (64 finest) puts its shell at the uniform
grid's 0.30781 on all 4096 finest rays; the off-center ball on two levels to $`t = 0.05`$ keeps
mass and energy to $`2\times10^{-9}`$ and $`3\times10^{-8}`$ with one timestep, $`2\times10^{-9}`$
and $`4\times10^{-8}`$ with blocks in bins up to 2, across two re-meshes.

## 3.3 As built: stages 3 and 4

- **Special relativity** needed nothing of its own beyond the rate's $`\phi`$ axis (stage 1):
  its sources and predictor take the same geometry. `sph3d-sr-blast` (the `sr-sph-blast` setup at
  64 cells per axis): the shell at 0.25891 on every ray, and in the 2D run.
- **The view**: a slice of a 3D spherical run is a surface of its grid. Across $`\phi`$ the
  meridional half-disk, as in 2D; across $`\theta`$ the half-disk of $`(r, \phi)`$, $`\phi`$
  upward from $`-\pi/2`$ (the shader's map flipped: `sphViewParam` adds 2 to its value, which
  `render/slice.wgsl sph_code` reads); across $`r`$ a shell, flat. The page's pointer, probes and
  markers take the slice axis (`curvedView`, `sphFromView`, `sphToView`). The volume and
  projection views draw the grid's cube as it is.
- **Output**: `.athdf` snapshots give $`\theta`$ from the cut and $`\phi`$ from $`-\pi/2`$.
- **Setups**: the option rules let a spherical run be 3D (and the app's grid resolution no
  longer forces it to 2D); the `jet-breakout` flow in 3D sends its jet along $`+x`$, radially.
- **Presets** `sr-jet-breakout-3d` (256 cells finest, 3 levels, logarithmic in $`r`$, cuts of
  10°) and `sr-jet-breakout-cooling-3d`. The first reaches $`t = 0.1`$ in 4.7 s and $`t = 1.6`$
  in 76 s on an RTX 3080, its mass 1.427 (half the 2D run's 2.898, less the cones), with no
  floored cell; by then its cocoon has filled the default 2.5 GB of blocks (1919 leaves) and the
  mesh refines no further. `sph3d-jet-breakout` (128 finest, 2 levels, to $`t = 2`$): the jet out
  of the star along $`+x`$ (1.39; 2D 1.29), and with cooling the species to $`4\times10^{-8}`$,
  the medium's mass to $`3\times10^{-8}`$, the star's gas at 0.62 of its uncooled heat (2D 0.65).

## 4. Not covered

The polar axis itself (a jet along it, gas through it), self-gravity, magnetic fields and
radiation in 3D spherical coordinates, and the volume view of such a run (slices only).
