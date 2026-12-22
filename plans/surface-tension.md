# Plan: two liquids and the surface tension between them

Status (2026-12-21): not started. Written from the code (`src/pressure/`, `src/hydro/`,
`src/species/`) and `docs/numerics.md` sections 9, 11 and 12. Nothing was run for it: every cost
below is an estimate made from a measurement in the docs, and says which. The papers of section 10
were looked up in Crossref or OpenAlex (title, authors, year). What this plan says of their
formulas and numbers is from memory, and must be read in the papers before it is coded.

## 1. Goal

Two fluids that do not mix, such as water and air or oil and water, with a surface between them that
pulls itself tight. Drops that wobble, merge and splash; bubbles that rise and flatten; a jet of
water that breaks into beads; ripples on a pond; a heavy fluid on a light one whose small ripples are
held flat.

| Stage | Result | Size |
|---|---|---|
| 1 | Float64 reference in 2D: the interface, the variable-density solve and the surface force; the same in float32. Decides the interface method and the density ratio the plan can promise | Medium |
| 2 | GPU, uniform grid, 2D and 3D: two fluids of any density ratio that stage 1 allows, no surface tension. Rayleigh-Taylor and a dam break | Large |
| 3 | Surface tension: a drop at rest, a drop that oscillates, capillary waves, a rising bubble | Medium |
| 4 | What a person sees: setup options, presets, the surface drawn as a liquid's, a brush that adds drops, docs | Medium |
| 5 | Walls that a liquid wets or beads on (a contact angle); obstacles | Medium |
| 6 | The adaptive mesh, refined on the surface | Large |

Stages 1 to 4 are the product. Stage 5 does not depend on stage 6. Stage 1 can say no: section 7
has its gates.

### Non-goals

- **A compressible gas beside the liquid**: underwater explosions, cavitation, a shock hitting a
  drop. Both fluids are incompressible here. That problem needs a two-material model with an
  energy (the five-equation model of `plans/aneos-mixed-cells.md` is the nearest thing planned).
- Evaporation, heat, surfactants, and tension that varies along the surface (Marangoni flow).
- Three or more fluids.
- **The film between two drops.** Real drops can bounce because the air between them must drain
  through a film far thinner than a cell. Here two surfaces that come within a few cells merge.
  The docs must say so beside every preset with a collision in it.

## 2. What exists and what is missing

| Needed | In the code | Missing |
|---|---|---|
| A step not limited by sound | Implicit pressure, on both grids (section 9 of the numerics) | A form with two densities and no compressibility (section 4) |
| A pressure solve with variable coefficients | `pressure/multigrid.ts` solves $`\alpha p - \nabla\cdot(\beta\nabla p) = b`$ with $`\beta`$ on every face and level; the ideal gas already uses $`\beta = 1/\rho_f`$ | Evidence that it converges where $`\rho`$ jumps by 100 or 1000 in a cell; $`\alpha = 0`$ in a closed box |
| Forces that balance pressure to round-off | The kick on each face of `source_gas.wgsl` and `correct_gas.wgsl`, which holds a column at Mach $`10^{-6}`$ | The surface force as one more kick of that kind |
| An interface that stays sharp | None. The passive scalar and the species spread as they move | The phase field (section 3) |
| Viscosity | `hydro/diffusion_core.wgsl`, one $`\nu`$, a face taking the smaller density of its two cells | A viscosity for each fluid |
| A surface to draw | Isosurfaces of any field in the volume view | A liquid's shading; the field to contour |

The liquid (`eos/liquid.wgsl`) has one rest density and its pressure is a function of the
density, so it cannot be two fluids. Two fluids with explicit pressure would need a sound speed
some ten times the flow in each, and is not considered further.

## 3. The interface

**Recommended: a conservative phase field.** The volume fraction $`\phi`$ of fluid 1 obeys

```math
\partial_t\phi + \nabla\cdot(\mathbf u\,\phi) = \nabla\cdot\left[\gamma\left(\epsilon\nabla\phi - \phi(1-\phi)\,\hat{\mathbf n}\right)\right],
\qquad \hat{\mathbf n} = \frac{\nabla\phi}{|\nabla\phi|},
```

whose right-hand side keeps the surface a tanh profile of width $`\epsilon`$, about a cell, and
vanishes on that profile ([Mirjalili, Ivey & Mani 2020][Mirjalili2020]). The form to try beside it
is [Jain (2022)][Jain2022]'s, which writes the sharpening with the signed distance
$`\psi = \epsilon\ln[\phi/(1-\phi)]`$; that paper reports better accuracy, a looser limit on the
step and weaker spurious currents.

Why it fits this code:

- It is a flux through each face, made from a few neighbors. Both cells of a face compute it, as
  they do the Riemann and viscous fluxes, so each fluid's volume is conserved to round-off. No
  list of interface cells is needed, and no per-cell branching.
- It stays within 0 and 1 for a stated choice of $`\epsilon`$, $`\gamma`$ and step.
- The same fluxes can be matched at refinement faces later.

What it costs: the surface is 3 to 4 cells thick, a drop less than some 8 cells across dissolves
into the other fluid or is badly resolved, and its explicit diffusion limits the step
($`\gamma\epsilon\,\Delta t/\Delta x^2 \le 1/2d`$: with $`\epsilon = \Delta x`$ and $`\gamma`$
the largest speed, a Courant number of 1/6 in 3D).

| Alternative | Why not first |
|---|---|
| Geometric volume of fluid (planes in cells) | Sharpest, and the best measured. Its plane reconstruction and flux clipping branch by case in each cell, and it needs a curvature from height functions over 7-cell columns. The fallback if stage 1 fails on drops that lose their shape |
| Level set | Smooth, so its curvature is easy, but it does not conserve volume: small drops vanish |
| Particles or a tracked mesh | Merging and breaking need surgery on the mesh |

## 4. The step

Both fluids are incompressible, so $`\nabla\cdot\mathbf u = 0`$ and the density is a function of
the phase, never evolved on its own:

```math
\rho = \rho_1\phi + \rho_2(1-\phi), \qquad \mu = \mu_1\phi + \mu_2(1-\phi).
```

1. **Clock.** The least of the flow's step, the phase field's (section 3), viscosity's, gravity's
   and the capillary step (section 6).
2. **Predictor**, as the liquid's: half a step of advection with the last pressure's gradient.
3. **Phase.** Advect $`\phi`$ on the face velocities the last solve made divergence-free, with the
   sharpening flux. Call the whole flux of a face $`F_\phi`$.
4. **Momentum.** The mass a face carries is not reconstructed: it is
   $`F_\rho = (\rho_1 - \rho_2)F_\phi + \rho_2 u_f`$, the sharpening included, and momentum rides
   on it. At a density ratio of 1000, a face whose mass flux and momentum flux disagree makes gas
   with the liquid's momentum, and the run blows up
   ([Mirjalili & Mani 2021][Mirjalili2021], with a corrigendum of 2022 to read beside it).
5. **Face kicks**: gravity, and the surface force (section 5).
6. **Solve** $`-\nabla\cdot(\tfrac1{\rho_f}\nabla p) = -\nabla\cdot\mathbf u^*/\Delta t`$ for the
   change of the pressure since the last step, as the ideal gas does.
7. **Correct**, with the density-weighted face pressures of `correct_gas.wgsl`.

**The solve.** With $`\alpha = 0`$ the pressure in a closed box is known only up to a constant.
`coarse_solve.wgsl` sets the mean from the sum of the equation, which divides by the sum of
$`\alpha`$: this case must set the mean to zero instead, and the right-hand side's sum must be zero
to round-off or be made so. The larger risk is convergence. `coarsen.wgsl` gives a coarse face the
mean of its fine faces' $`\beta`$, which is known to be a poor coarse operator where $`\beta`$
jumps by orders of magnitude off the coarse grid's faces. In order, stage 1 tries:

1. what there is, with more cycles;
2. a coarse $`\beta`$ that takes the two fine faces in series along the normal (harmonic) and the
   others in parallel (the mean);
3. the V-cycle as the preconditioner of conjugate gradients, which costs two global sums an
   iteration;
4. the constant-coefficient split of [Dodd & Ferrante (2014)][Dodd2014], which replaces
   $`1/\rho`$ by a constant plus a correction from the extrapolated pressure. Its solve is as
   cheap as gravity's, but it limits the step.

**Viscosity.** The rule that a face takes the smaller density of its two cells was made for thin
gas beside dense gas (section 11 of the numerics). Here a face takes the viscosity
$`\mu_f`$ from its own $`\phi`$, and the limit on the step uses the largest $`\mu/\rho`$.

**Where it lives.** A module of its own, `src/twophase/`, that a uniform-grid `Sim` owns, as it
owns the fuzzy dark matter run (`Sim.quantum`, `src/fdm/fdm_run.ts`): `Problem.twoPhase` selects
it, it writes $`\rho`$, momentum and pressure where the grid keeps its gas, and the view,
diagnostics, probes and files read them. It uses `PressureSolver` and `faces.wgsl` as they are.
The gas passes are not touched, so existing runs stay the same bit for bit. The phase is a field of
its own (an `r32float` texture for each parity), not read back from the density: two fluids may
have the same density.

**Memory**, estimated: state 64 bytes a cell (two parities of two `rgba32float`), phase 8, face
velocities and old pressure 16 to 32, and the multigrid's 28 on the finest level times 8/7 in 3D. About
130 bytes a cell, so 270 MB at 128³ and 2.2 GB at 256³.

## 5. The surface force

The tension $`\sigma`$ pulls with $`\sigma\kappa\,\nabla\phi`$ in the cells the surface crosses,
$`\kappa`$ its curvature ([Brackbill, Kothe & Zemach 1992][Brackbill1992]). A static drop is then
held only if the discrete pressure gradient and the discrete force are the same operator
([Francois et al. 2006][Francois2006]; [Popinet 2018][Popinet2018] reviews the subject). The face
kick gives this directly:

```math
k_f = \frac{\sigma\,\kappa_f}{\rho_f}\,\frac{\phi_R - \phi_L}{\Delta x},
```

which a pressure difference $`p_R - p_L = \sigma\kappa_f(\phi_R - \phi_L)`$ cancels exactly, and
the cell's share cancels with it by the same algebra that holds a stratified column. For a uniform
$`\kappa_f`$ a drop then stays at rest to round-off, whatever the density ratio. This is the first
test to pass, with $`\kappa`$ prescribed.

What is left is the error in $`\kappa`$ itself, which drives the spurious currents. Compute
$`\kappa = -\nabla\cdot(\nabla\psi/|\nabla\psi|)`$ from the signed distance $`\psi`$ of section 3, which
is nearly linear across the surface where $`\phi`$ is steep, and average it to the face with weights
$`\phi(1-\phi)`$ so that cells far from the surface do not count. Single precision needs care:
$`\psi`$ takes the logarithm of a number near 0 or 1, so $`1-\phi`$ must be formed where $`\phi`$
is not yet rounded to 1, and $`\kappa`$ is set to zero where $`\phi(1-\phi)`$ is below some
$`10^{-4}`$.

The force is not in flux form, so the momentum of a closed box is not kept to round-off. The tests
report the drift.

## 6. The step, and what a run costs

An explicit surface force must resolve the shortest ripple the grid holds:

```math
\Delta t_\sigma = \sqrt{\frac{(\rho_1 + \rho_2)\,\Delta x^3}{4\pi\sigma}} .
```

Making the force implicit does not lift this if the ripples matter
([Denner & van Wachem 2015][Denner2015]), so it stays explicit.

A free drop's slowest wobble has the period $`2\pi\sqrt{\rho R^3/8\sigma}`$, so with a light gas
around it one wobble takes $`7.9\,(R/\Delta x)^{3/2}`$ steps, whatever the liquid:

| Cells in a radius | Steps a wobble | Time a wobble on 128³ (estimate) |
|---|---|---|
| 16 | 504 | 15 s |
| 32 | 1 430 | 45 s |

(A water drop of radius 1 mm wobbles in 8.3 ms, with steps of 5.8 µs at 32 cells a radius.) The
time assumes 30 ms a step: the implicit ideal gas takes 18 ms on 128³ with three cycles (Apple M4
Pro, section 9 of the numerics), and the phase, the curvature and more cycles are guessed to add two
thirds. In 2D at 512², at 2.9 ms before the same increase, a run is interactive.

## 7. Stages

**Stage 1: the reference** (`src/reference/twophase.ts`, 2D, with a float32 mode as
`reference/psplit.ts` has). Zalesak's slotted disk and the reversed-vortex test for the
interface; the step of section 4; the force of section 5. Gates:

- a drop with a prescribed curvature stays at rest to round-off at density ratios 1, 10, 100, 1000;
- the solve reaches a residual of $`10^{-4}`$ in at most 10 cycles (or the equal cost) at the
  largest ratio promised. If 1000 fails with all four remedies, the plan goes on at 100 and says
  so: a drop in a gas a hundredth as dense behaves nearly as one in air;
- float32 changes the static drop's spurious speed by less than a factor of 2.

**Stage 2: two fluids on the GPU.** The module, its refusals (`twoPhaseUnsupported`: Cartesian
uniform grid; no gravity of its own, field, species, radiation, relativity, frames, mirrors, point
masses or particles), walls and periodic faces, restarts from a file, the GPU against the reference.

**Stage 3: surface tension.** The curvature pass, the kick, the capillary step, the tests of
section 8.

**Stage 4: the page.** The options in `setup/options.ts` (the two densities, viscosities, $`\sigma`$; the
Reynolds, Bond or Weber number shown as a readout), the parts that fill a shape with fluid 1, a brush that adds
fluid of either kind, diagnostics (each fluid's volume, the surface's area and energy), and a
**liquid look** for the $`\phi = 1/2`$ surface: Fresnel reflection of the sky grid, and
absorption by the depth of liquid behind it. Editing must keep $`\nabla\cdot\mathbf u = 0`$, so a
brush that adds fluid replaces the other fluid and adds no volume.

Presets, each with its `about` as `CLAUDE.md` asks:

| Preset | What it shows |
|---|---|
| Wobbling drop | An ellipsoid oscillating in free fall |
| Two drops merging | Off-center as a parameter; the neck, then the wobble |
| Rising bubble | A sphere flattening into a cap |
| Splash | A drop falling into a pool: the crown and the jet |
| A jet breaking into drops | The Rayleigh-Plateau instability, from one wavelength on a periodic column |
| Ripples and fingers | Rayleigh-Taylor with $`\sigma`$ as a slider: past a value the ripple does not grow |

A splash's crown sheds drops smaller than any uniform grid holds. It is the preset to look at last,
and may have to wait for stage 6.

**Stage 5: walls.** A contact angle sets the direction of $`\hat{\mathbf n}`$ in the first cell
beside a wall, in the sharpening flux and the curvature alike. Obstacles take the same rule. The
speed at which a contact line moves over a no-slip wall depends on the cell size in every method of
this kind, which the docs must say.

**Stage 6: blocks.** The surface is thin, so refinement should pay: a drop in a box 8 radii wide
has liquid in under 1% of the box. The flux of $`\phi`$ is matched at refinement faces as the
mass flux is. The surface itself is always held at the finest level, with a margin, so the curvature never crosses a
refinement face. One step serves all blocks, as implicit pressure already requires. The block
solver's convergence at large density jumps has to be measured again: its coarse levels are not the
uniform grid's.

## 8. Tests

| Test | Pass |
|---|---|
| `tp-disk`, `tp-vortex` | Shape errors as the reference's; volume kept to $`10^{-6}`$; $`\phi`$ within $`[0, 1]`$ to $`10^{-5}`$ |
| `tp-gpu-reference` | Fields after 50 steps against the float32 reference, to a few times round-off |
| `tp-static-drop` | The pressure jump is $`\sigma/R`$ in 2D and $`2\sigma/R`$ in 3D to 1%; the spurious speed, as $`\mu u/\sigma`$, reported and not growing |
| `tp-moving-drop` | The same drop carried across a periodic box: the harder test ([Popinet 2009][Popinet2009]) |
| `tp-capillary-wave` | Decay against [Prosperetti (1981)][Prosperetti1981]'s solution for two viscous fluids, to 2% at 64 cells a wavelength |
| `tp-drop-period` | The 3D period against $`2\pi\sqrt{\rho R^3/8\sigma}`$ to 3% at 24 cells a radius, with the light fluid's inertia allowed for (Lamb's formula) |
| `tp-jet` | Growth rate of the most unstable wavelength against [Rayleigh (1878)][Rayleigh1878] |
| `tp-bubble` | Center of mass, rise speed and circularity against the first benchmark of [Hysing et al. (2009)][Hysing2009]. Their second is compared only up to breakup: past it their own codes disagree |
| `tp-rt-cutoff` | Ripples shorter than $`2\pi\sqrt{\sigma/(g\,\Delta\rho)}`$ do not grow, longer ones do |

Thresholds are targets, to be set from stage 1's results. Each test should run in under a minute;
none needs more than 128 cells a side but the convergence runs.

## 9. Risks

1. **The solve at a ratio of 1000** (section 4) is the largest. It decides the cost of every run.
2. **Spurious currents** could stir a small, still drop. They scale as $`\sigma/\mu`$, so water at
   millimeter scales is the hard case. If section 5's curvature is not enough, height functions are the
   remedy.
3. **Merging at the grid's scale** (non-goals): two runs at different resolutions merge at
   different times.
4. **The thin gas's speed.** Air squeezed from under a falling drop moves much faster than the
   drop and may set the step.
5. **The surface's diffusion** of tiny drops makes thin sheets vanish instead of breaking up. The
   diagnostics' area and largest $`\phi`$ show when this happens.

## 10. References

- [Brackbill, Kothe & Zemach (1992)][Brackbill1992], "A continuum method for modeling surface tension".
- [Francois et al. (2006)][Francois2006], "A balanced-force algorithm for continuous and sharp
  interfacial surface tension models within a volume tracking framework".
- [Popinet (2009)][Popinet2009], "An accurate adaptive solver for surface-tension-driven
  interfacial flows"; [Popinet (2018)][Popinet2018], "Numerical Models of Surface Tension".
- [Mirjalili, Ivey & Mani (2020)][Mirjalili2020], "A conservative diffuse interface method for
  two-phase flows with provable boundedness properties".
- [Mirjalili & Mani (2021)][Mirjalili2021], "Consistent, energy-conserving momentum transport for
  simulations of two-phase flows using the phase field equations";
  [corrigendum (2022)](https://doi.org/10.1016/j.jcp.2022.111020).
- [Jain (2022)][Jain2022], "Accurate conservative phase-field method for simulation of two-phase flows".
- [Dodd & Ferrante (2014)][Dodd2014], "A fast pressure-correction method for incompressible
  two-fluid flows".
- [Denner & van Wachem (2015)][Denner2015], "Numerical time-step restrictions as a result of
  capillary waves".
- [Prosperetti (1981)][Prosperetti1981], "Motion of two superposed viscous fluids".
- [Hysing et al. (2009)][Hysing2009], "Quantitative benchmark computations of two-dimensional bubble dynamics".
- [Rayleigh (1878)][Rayleigh1878], "On the instability of jets".

[Brackbill1992]: https://doi.org/10.1016/0021-9991(92)90240-Y
[Francois2006]: https://doi.org/10.1016/j.jcp.2005.08.004
[Popinet2009]: https://doi.org/10.1016/j.jcp.2009.04.042
[Popinet2018]: https://doi.org/10.1146/annurev-fluid-122316-045034
[Mirjalili2020]: https://doi.org/10.1016/j.jcp.2019.109006
[Mirjalili2021]: https://doi.org/10.1016/j.jcp.2020.109918
[Jain2022]: https://doi.org/10.1016/j.jcp.2022.111529
[Dodd2014]: https://doi.org/10.1016/j.jcp.2014.05.024
[Denner2015]: https://doi.org/10.1016/j.jcp.2015.01.021
[Prosperetti1981]: https://doi.org/10.1063/1.863522
[Hysing2009]: https://doi.org/10.1002/fld.1934
[Rayleigh1878]: https://doi.org/10.1112/plms/s1-10.1.4
