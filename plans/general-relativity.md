# Plan: general-relativistic MHD on a fixed black-hole metric

Status: 2026-12-10. Stages 1 to 6 are built and measured (each stage's section says what, and
what it left), on the uniform grid and on refined blocks, with and without a field, Cartesian
and in (R, z). Of stage 7, HLLC through the face's frame for gas without a field and cooling
on a metric (with and without a field) and HLLD for relativistic MHD, flat and on a metric,
are built; the long 3D run on a pod is not started (section 8's end says what it needs). Section 3's float32 figures are
measured.

## 1. Goal

Run gas, with or without a magnetic field, around a spinning black hole: Bondi accretion, a
Fishbone-Moncrief torus going turbulent by the magnetorotational instability, the plunge inside
the innermost stable orbit and the funnel above the hole. The metric is fixed (Kerr, in
Kerr-Schild coordinates); the gas does not act back on it. The runs use the engine that exists:
the Cartesian grid and its blocks, axisymmetric (R, z), constrained transport, per-block
timesteps, the page's views and the MCP tools.

| Stage | Result | Size |
|---|---|---|
| 1 | Float64 reference: the metric, the GRMHD state and its recovery, a whole step; float32's limits measured | Medium |
| 2 | GR hydrodynamics on the GPU: the special-relativistic path with a metric. Bondi flow, a torus at rest | Medium |
| 3 | Special-relativistic MHD on the GPU (flat metric), uniform grid and blocks | Large |
| 4 | GRMHD in 3D Cartesian Kerr-Schild: stages 2 and 3 joined. Magnetized Bondi, a turbulent torus | Medium |
| 5 | Axisymmetric (R, z) GRMHD: the 2D torus, the run a laptop can do | Medium |
| 6 | Floors, the horizon's tallies (accretion rate, flux on the hole), views, presets, setup options, docs | Medium |
| 7 | HLLC and HLLD through a local frame, cooling (built); a long 3D run on a pod (not started) | Open |

Stages 2 and 3 do not depend on each other and can be built in either order or side by side;
each ends with tests of its own.

### Non-goals

- A metric that evolves (no Einstein equations, no self-gravity of the gas, no neutron-star
  mergers). The gas is a test fluid.
- Newtonian gravity mixed with relativistic gas. With `relativity: "general"` the metric is the
  only gravity; self-gravity, point masses, the galaxy potential and uniform fields are refused,
  as they are for special relativity today.
- Spherical Kerr-Schild grids. The spherical runs carry no magnetic field yet (§22 of
  docs/numerics.md); a spherical GRMHD grid waits for that. It would be the better grid for a
  thin disk, and section 9 says what it would take.
- Equations of state other than the ideal gas with $`\Gamma \le 2`$; burning, radiation,
  viscosity, conduction, the shearing box, rotating frames, comoving coordinates, particles.
- Ray-traced images (light bending in the view). The views show the coordinate grid as it is.

## 2. Formulation

### The metric

Kerr-Schild form, $`G = c = 1`$, mass $`M`$ and spin $`a`$ ($`|a| < M`$):

```math
g_{\mu\nu} = \eta_{\mu\nu} + 2H\,l_\mu l_\nu, \qquad
H = \frac{M r^3}{r^4 + a^2 z^2}, \qquad
l_\mu = \Big(1,\ \frac{rx + ay}{r^2 + a^2},\ \frac{ry - ax}{r^2 + a^2},\ \frac{z}{r}\Big),
```

with $`r`$ the larger root of $`r^4 - (x^2 + y^2 + z^2 - a^2)r^2 - a^2z^2 = 0`$. Three properties
make this the metric to build on:

- **Its determinant is flat space's.** $`\sqrt{-g} = 1`$ in Cartesian Kerr-Schild and $`R`$ in
  the cylindrical form. Cell volumes, face areas, the divergence, and the divergence-free
  condition $`\partial_i(\sqrt{-g}B^i) = 0`$ are the ones the grid has now. Constrained
  transport, flux matching at refinement faces and restriction/prolongation need no change.
- **It crosses the horizon smoothly.** The grid runs inside $`r_h = M + \sqrt{M^2 - a^2}`$ and
  the cells near the ring are cut out (section 5); nothing inside can reach the outside but
  numerical diffusion.
- **Everything is in closed form**, with $`s = \sqrt{1 + 2H}`$:
  $`\alpha = 1/s`$, $`\beta^i = 2H\,l_i/s^2`$, $`\gamma_{ij} = \delta_{ij} + 2Hl_il_j`$,
  $`\gamma^{ij} = \delta_{ij} - 2Hl_il_j/s^2`$, $`g^{\mu\nu} = \eta^{\mu\nu} - 2Hl^\mu l^\nu`$. No
  matrix is inverted, and each differs from flat space by a term proportional to $`H`$, formed
  on its own, so slow gas far from the hole keeps its bits.

The shader evaluates $`H`$, $`l`$ and their gradients from the cell's position
(`gr/metric.wgsl`); nothing is stored per cell. `gr/metric_flat.wgsl` gives $`H = 0`$ as
constants, so special-relativistic MHD is the same code with the metric folded away.

A flat metric with `mass: 0` must give the special-relativistic results; $`a = 0`$ is
Schwarzschild. Other fixed metrics (a boosted hole, two superposed holes, a star's
Tolman-Oppenheimer-Volkoff metric) would be other files with the same interface; none is
planned.

### Stored state

In the coordinate basis, with $`b^\mu`$ the field in the gas's frame and
$`T^{\mu\nu} = (\rho h + b^2)u^\mu u^\nu + (p + b^2/2)g^{\mu\nu} - b^\mu b^\nu`$:

```math
D = \rho u^t, \qquad S_i = T^t{}_i, \qquad \mathcal{E} = -T^t{}_t - D, \qquad B^i = b^iu^t - b^tu^i .
```

```math
\partial_t D + \partial_j(\rho u^j) = 0, \quad
\partial_t S_i + \partial_j T^j{}_i = \tfrac12 T^{\mu\nu}\partial_i g_{\mu\nu}, \quad
\partial_t \mathcal{E} + \partial_j(-T^j{}_t - \rho u^j) = 0, \quad
\partial_t B^i + \partial_j(B^iv^j - B^jv^i) = 0,
```

with $`v^i = u^i/u^t`$ the coordinate velocity.

- The momenta carry a lower index and the energy is $`-T^t{}_t`$, the energy at infinity. The
  metric does not depend on time, so **the energy equation has no source**: total energy is
  conserved to rounding, as it is in the Newtonian code with gravity in flux form.
- On a flat metric this is exactly today's special-relativistic state $`(D, \mathbf{S}, \tau)`$,
  in the same textures: `U1 = (D, S)`, `U2 = (E, e, D s, solid)`.
- The induction equation is the Newtonian one with the coordinate velocity. The face field, the
  edge electric fields of Gardiner & Stone and the corner upwinding stay as they are; only the
  reference $`-\mathbf{v}\times\mathbf{B}`$ takes $`v^i = u^i/u^t`$.
- Primitives: $`\rho`$, $`p`$, and $`\tilde u^i`$, the four-velocity projected into the frame of
  the observer at rest in the slicing ($`W = \sqrt{1 + \gamma_{ij}\tilde u^i\tilde u^j}`$,
  $`u^t = W/\alpha`$, $`u^i = \tilde u^i - \beta^iW/\alpha`$). This is the $`\mathbf{u} = W\mathbf{v}`$
  the special-relativistic code already limits and reconstructs: no slope can make a face
  faster than light, inside the horizon included.

### The momentum source

```math
\tfrac12T^{\mu\nu}\partial_ig_{\mu\nu} = (\partial_iH)\,T^{\mu\nu}l_\mu l_\nu + 2H\,(T^{\mu\nu}l_\mu)\,\partial_il_\nu .
```

Both terms are proportional to $`H`$ or its gradient, with no cancellation between large terms.
It is taken from the half-step state at the cell center. In (R, z) the flat geometry's own
source joins it, as today (section 7).

### Recovery

The stored state is turned into the normal observer's: $`D_n = \alpha D`$, $`S_i^n = \alpha S_i`$,
$`\tau_n = \mathcal{E} + (1 - \alpha)D + \beta^iS_i`$ (with $`1 - \alpha = 2H/[s(s + 1)]`$),
$`\mathcal{B}^i = \alpha B^i`$. From there it is special-relativistic MHD with the metric
$`\gamma_{ij}`$ for the dot products.

- Without a field: the Galeazzi et al. (2013) root find the code has, with $`\gamma^{ij}`$ in
  $`|\mathbf{S}|^2`$.
- With a field: Kastaun, Kalinani & Ciolfi (2021), the same bracketed scheme extended to MHD
  (one unknown, a root that always exists inside a known bracket, no rest-mass cancellation). A
  fixed number of safeguarded Newton steps, as now.
- The closed form used on every load keeps working without a field. With a field there is no
  closed form from $`(D, S, \mathcal{E}, e, B)`$ that is as cheap, so the MHD path keeps the
  primitives each recovery found beside the state (the hydro path has such a store,
  `hydro/prim_store_on.wgsl`; stage 3 checks what the MHD path's textures have room for), and
  only the passes that make a new state run the root find.
- Cold or magnetically dominated gas takes its pressure from the carried entropy, as cold fast
  gas does now.

### Fluxes and wave speeds

HLLE in the coordinate frame first. Along axis $`i`$, with the normal observer's velocity
$`v^i = \tilde u^i/W`$ and $`c^2`$ the sound speed squared, or with a field Gammie et al.
(2003)'s bound on the fast speed, $`c^2 = c_s^2 + v_A^2 - c_s^2v_A^2`$,
$`v_A^2 = b^2/(\rho h + b^2)`$:

```math
\lambda_\pm = \frac{\alpha}{1 - v^2c^2}\Big[v^i(1 - c^2) \pm c\sqrt{(1 - v^2)\big(\gamma^{ii}(1 - v^2c^2) - v^iv^i(1 - c^2)\big)}\Big] - \beta^i .
```

The metric at a face is evaluated at the face center, once, so the two cells sharing it compute
the same flux to the bit. The step's rate is the sum over axes of each one's fastest
$`|\lambda|`$. HLLC and HLLD come later through a local orthonormal frame at the face
(White, Stone & Gammie 2016), which lets the flat-space solvers be used unchanged (stage 7).

### Integrators

- **Without a field** (stage 2): the hydro path's MUSCL-Hancock step in conserved form, as for
  special relativity, plus the source. It keeps blocks, per-block timesteps, species, the
  passive scalar and obstacles as they are.
- **With a field** (stages 3 to 5): the MHD path's van Leer predictor-corrector. Its stage 1
  is already a first-order half step in conserved form followed by a conversion to primitives,
  which is what a relativistic scheme wants.

## 3. Single precision

No production GRMHD code runs in float32, so stage 1 measured it before anything was built on
the GPU: the float64 reference with every operation of the state, its conversion and the
recovery rounded (`tests/unit/grmhd_f32.test.ts`; $`a = 0.9375`$, $`\Gamma = 5/3`$, errors to 1%).

| what | measured |
|---|---|
| least $`\varepsilon`$, gas at rest | $`1.8\times10^{-7}`$ for $`r \le 10M`$; $`6\times10^{-9}`$ at 100; $`3\times10^{-9}`$ at 1000; $`6\times10^{-10}`$ at $`10^4`$ |
| least $`\varepsilon`$, gas at the orbital speed | $`6\times10^{-5}`$ at $`r = 2M`$; $`3\times10^{-6}`$ at 10; $`3\times10^{-7}`$ at 100; $`3\times10^{-8}`$ at 1000 (about $`3\times10^{-5}u^2`$) |
| least $`\varepsilon`$ at $`W = 10`$ | $`3\times10^{-3}`$ at any radius (special relativity's figure) |
| largest $`b^2/p`$, $`\sigma = 1`$ to 100, orbital speed | $`2\times10^4`$ to $`6\times10^4`$ (the pressure's error is 2 to 5 times $`10^{-7}b^2`$) |
| largest $`b^2/p`$ at $`W = 5`$ | 200 to 3000 |
| noise in a torus's force balance, 200 cells per radius | 2 to 4 times $`10^{-6}`$ of the orbital acceleration, the same for tori at 12, 100, 1000 and $`10^4 M`$ |
| the same at 800 cells per radius | 2 to 4 times $`10^{-5}`$ (it grows as $`r/h`$, as a pressure gradient's does in the Newtonian code) |

What follows from it:

- **The metric costs no precision.** Every metric quantity is "flat plus a term in $`H`$", the
  source carries $`H`$ or its gradient in each term, and $`\mathcal{E}`$ and its flux are formed
  without the rest mass. The limits are special relativity's, and the force balance is as
  clean at $`10^4M`$ as at $`10M`$: weak fields need no separate treatment.
- **A torus has room.** At $`r \sim 10M`$ its $`p/\rho`$ is near $`10^{-2}`$, three to four
  orders above the least heat kept.
- **The funnel does not.** At $`W = 5`$ and $`\sigma = 30`$ the pressure is noise unless
  $`\varepsilon \gtrsim 0.05`$. The entropy path and a cap on $`\sigma`$ cover it (section 5); a
  cap near 30 is the first guess, against the 100 double-precision codes use. Jets from these
  runs will have a trustworthy speed and field, not a trustworthy temperature.
- **The speed limit** stays $`W \le 50`$.
- **Both recoveries converge in a fixed count**: 16 steps without a field, 24 with one
  (regula falsi with the Illinois rule; no derivative to mirror in the shader).

Not measured here, because it is truncation error and not rounding: how long a torus at rest
keeps its shape. It is not held by construction; the flux difference and the source cancel at
second order (`tests/unit/gr_solutions.test.ts`). Stage 2 measures the drift over ten orbits,
and that sets the least resolution the presets use. Sums over components go through `sum3`, as
in the special-relativistic code; the magnetic field's sums are not sorted yet, and stage 3
sorts them.

## 4. Stage 1: the float64 reference

Built:

- `src/reference/gr_metric.ts`: Kerr-Schild $`H`$, $`l_\mu`$, their gradients, lapse, shift,
  $`\gamma`$; Boyer-Lindquist vectors to Cartesian Kerr-Schild for setups; the horizon, the
  innermost stable orbit, the orbital frequency.
- `src/reference/grmhd.ts`: primitives to state, state to the normal observer's, both
  recoveries, fluxes, wave speeds, HLLE, the source; each with optional rounding to float32.
  Checked component by component against $`T^{\mu\nu}`$ built in full, and against `sr.ts` on
  the flat metric.
- `src/reference/gr_solutions.ts`: the Bondi-Michel flow (with a radial field) and the
  Fishbone-Moncrief torus. With $`u_\phi u^t`$ constant the torus's cusp lies well outside the
  innermost stable orbit (at $`6.4M`$ for no spin and a peak at $`14M`$), so an inner edge
  inside it is refused.
- `src/reference/grmhd_step.ts`: the second-order rate of change of a cell (limited slopes,
  HLLE with the metric at each face, the source). On the Bondi flow, on both sides of the
  horizon, and on tori around holes of spin 0, 0.9375 and $`-0.5`$ it falls by 4 when the cells
  halve: the solutions, the fluxes and the source agree.
- The float32 study of section 3.

Left: time stepping. The 1D flat-metric step with a field (the Balsara tubes' reference) is
stage 3's first task; the hydro path's step with a metric (`sr_hydro.ts` extended) is stage
2's, since each is the mirror of that stage's shaders.

## 5. Stage 2: GR hydrodynamics on the GPU

`physics.relativity: "general"` with `physics.metric: { mass, spin, pos, excise, outer }`.

Built (uniform 3D Cartesian grid):

- `gr/metric.wgsl`: $`H`$ and $`l_i`$ at a point, the products with $`\gamma`$, the
  kinematics of $`\tilde u`$ ($`u^t`$, $`u^i`$, $`u_i`$, $`-u_t`$ and $`-u_t - 1`$ without
  cancellation), the momentum source, all in closed form from the cell's position. Nothing is
  stored: the metric of "here" is two private variables, which a pass sets at a cell's center
  (`gr_at`) or a face's (`gr_face`, with $`l`$ turned as the face's velocities are) before it
  converts, recovers or forms a flux. There is no flat file: the hole's numbers are constants
  of the `<relativity>` slot and every branch is on the constant `GR`, so a run without a
  metric compiles to the shader it had (the 34 special-relativistic GPU tests pass unchanged).
- `hydro/sr.wgsl`: the state, the closed-form primitives, both recoveries, the flux and the
  wave speeds each take a `GR` branch. The recoveries first form the normal observer's state
  and then run as they did. HLLE only; the face velocity is the flux of $`D`$ over $`D`$.
- The source in the update, from the half-step state, and half a step of it in the predictor,
  whose face fluxes take each face's metric. The step's limit takes $`M / r^2`$ as gravity's
  acceleration.
- Excision and the outer boundary ride on the `fixed` cells (they are held, and their
  neighbors read them as gas): cells with $`r < r_x`$ (default $`0.6\,r_h`$) or beyond
  `outer` keep their initial state. A setup whose $`r_x`$ is not more than a cell is refused.
- Setup: `physics.metric` (the document's spin is $`a/M`$), the flows `gr-torus` and
  `gr-bondi` (`setup/parts/flows/gr.ts`), the presets `gr-torus`, `gr-torus-spin` and
  `gr-bondi`. The setup's velocity is the normal observer's, $`\tilde u / W`$.
- Tests `gr-bondi` and `gr-torus` (`src/validation/gr.ts`), below.

Measured:

| test | result |
|---|---|
| Bondi-Michel flow, $`r_c = 8M`$, to $`t = 30M`$, held inside $`1.2M`$ and beyond $`7.4M`$ | mean density error over $`3M < r < 7M`$: 0.18% at $`32^3`$ ($`\Delta x = M/2`$), 0.039% at $`64^3`$: a ratio of 4.6. Largest error between the horizon and $`3M`$ at $`64^3`$: 0.9%. No cell floored |
| Fishbone-Moncrief torus, $`a = 0.9375M`$, edge $`5M`$, peak $`9M`$, one orbit of the peak ($`175.5M`$), box $`48M`$ | density change summed over the grid, as a share of the mass: 15% at $`64^3`$, 4.5% at $`128^3`$ ($`\Delta x = 0.375M`$): a ratio of 3.4. Peak density 0.968 from 0.991; mass $`-1.4\times10^{-4}`$. No cell floored |

Left of this stage: the float64 whole step with a metric and the GPU against it; dust on
geodesics and the orbiting blob; ten orbits of the torus; the energy tally into the excised
cells; floors that fall with radius; 2D; blocks. The plan below is as first written.

- `gr/metric.wgsl` and `gr/metric_flat.wgsl`; `hydro/sr.wgsl` takes the metric in its state,
  recovery, flux and speeds. With the flat file the generated shader must equal today's, so the
  special-relativistic tests stay bit for bit.
- The source, in the update and in the predictor's half step. The step's limit from the
  source's acceleration, as for gravity.
- **Excision.** Cells with $`r < r_x`$, a radius between the ring ($`r = 0`$) and the horizon
  (AthenaK takes $`r = M`$; the reference is finite and the Bondi flow steady down to at least
  $`1.2M`$ without spin), are held
  at the floor state with the infall velocity of the metric and are not updated; the faces
  around them compute fluxes as usual. They ride on the existing `solid` channel's plumbing but
  absorb instead of reflecting. At least four cells must lie between $`r_x`$ and $`r_h`$; a setup
  that does not resolve that is refused with the refinement it needs.
- Floors applied in the normal observer's frame: density and pressure falling with radius
  ($`\rho_\text{floor} \propto r^{-3/2}`$, $`p_\text{floor} \propto r^{-5/2}`$), $`W \le 50`$.
- Setup: a `torus` part (Fishbone-Moncrief: inner edge, pressure maximum, entropy constant;
  the spin comes from the metric) and a `bondi` flow (sonic radius, entropy). Both are built
  on the CPU in float64 and transformed from Boyer-Lindquist.
- Blocks: refinement zones around the hole (they exist); re-meshing recovers as it does now,
  with each cell's own metric.

Tests (`src/validation/gr.ts`):

| test | passes when |
|---|---|
| flat metric against the special-relativistic suite | bit for bit |
| `mass: 0` Kerr-Schild file against flat | to rounding |
| GPU against the float64 step, 20 steps of a 2D Bondi flow | $`10^{-5}`$ |
| dust falling radially from rest | $`u^r(r)`$ of the geodesic |
| Bondi-Michel flow, $`a = 0`$, three resolutions | second order; steady to the truncation error |
| a blob on a circular orbit at $`r = 8M`$, $`a = 0`$ and $`0.9`$ | period $`2\pi(r^{3/2} + a)`$ to 1% |
| Fishbone-Moncrief torus without a field, $`a = 0`$ and $`0.9375`$, 10 orbits | peak density within a few percent (the figure sets the presets' resolution) |
| total energy with closed outer faces | change equals the tallied loss into the excised cells |
| the same torus on 3 levels | the uniform grid's result |

## 6. Stage 3: special-relativistic MHD

`relativity: "special"` with a magnetic field, on the flat metric file. This is the largest
stage: the MHD path's state, conversions and solver all change, though its passes and buffers
do not.

Built (uniform Cartesian grid, 1D to 3D, ideal MHD, HLLE):

- `mhd/rel.wgsl`, written on the metric of "here" (flat unless a pass sets one, so stage 4 uses
  it as it is): the state from primitives, the primitives from a stored state and its internal
  energy (one bracketed Newton solve for $`\rho h W^2`$), the Kastaun recovery in a fixed 24
  steps, the flux, the bound on the fast speed, the timestep's rate. It is included with
  `hydro/sr.wgsl`, so every shader has it.
- Branches on `SR` in `mhd/riemann/common.wgsl` (the two sides' states and fluxes, HLLE with
  the face velocity $`F_D / D_\text{HLL}`$), `mhd/common.wgsl` and `mhd/flux.wgsl` (a cell's
  primitives, `mhd_prim`), `mhd/emf.wgsl` (the reference field takes the coordinate velocity,
  which needs the energy texture: bound in that pass now), `mhd/update.wgsl` (the state from the
  fluxes, then the recovery with the cell's new field; a floored recovery rebuilds the state),
  `mhd/rates.wgsl`.
- The initial state with the cell's field (`sim.ts`), the refusals (`relativityUnsupported`:
  no blocks, curved coordinates, mirror symmetry, resistivity, cooling or species with a field
  yet) and the option rule (`relativity.field`). The view and the stream recover a cell's gas
  with its field (`view_prim`); the diagnostics pass does not yet.
- The preset `sr-orszag-tang` (the vortex at half the speed of light).
- `src/reference/srmhd_1d.ts`: the float64 step on a line (the GPU's scheme, with `grmhd.ts` on
  the flat metric), with the Balsara tube and the exact Alfvén wave; `tests/unit/srmhd_1d.test.ts`.

Measured (`src/validation/relmhd.ts`):

| test | result |
|---|---|
| Balsara (2001) tube 1, 256 cells in 2D, along $`x`$ and $`y`$, against the float64 step | L1 of the density $`6.8\times10^{-4}`$ at the same resolution (the GPU takes half the timestep in 2D), $`7.3\times10^{-3}`$ against 2048 cells; the axes agree to $`5\times10^{-8}`$ |
| circularly polarized Alfvén wave, $`B_\perp = B_0`$, $`v_A = 0.38`$, one period | L1 of the transverse field 0.023 at 32, 0.0040 at 64 (ratio 5.6); the float64 step: 0.017, 0.0022 |
| relativistic Orszag-Tang at $`v = 0.5`$, $`128^2`$, $`t = 1`$ | mass to $`10^{-9}`$, energy to $`10^{-10}`$, $`\nabla\cdot B`$ $`8\times10^{-8}`$, no floors |
| every Newtonian MHD test (33), special-relativistic test (35) | pass unchanged |

Left of this stage: the GPU against the float64 step to rounding; tubes 2 to 5 and along $`z`$;
the oblique wave; the loop, rotor and Komissarov blasts; the entropy path; HLLD; blocks. The
plan below is as first written.

- `mhd/rel.wgsl`: state from primitives, the Kastaun recovery, the entropy path, fluxes, fast
  speed bound. `mhd/riemann/rel_hlle.wgsl`.
- The stage's three passes (fluxes, edge fields, update) keep their layout. The flux pass
  reconstructs $`(\rho, \tilde u, p)`$ and the tangential field; the edge pass's reference
  field takes the coordinate velocity; the update writes $`(D, S, \mathcal{E})`$ and the faces,
  then recovers.
- The first-order flux correction (`mhd/fofc.wgsl`) takes a failed recovery (no root in the
  bracket, a floor hit) as its trigger besides negative density and pressure.
- Shock flag from the total pressure $`p + b^2/2`$, as now.
- Blocks: `mhd/amr_*.wgsl` the same way; restriction and prolongation act on the state and the
  faces, then recover. Per-block timesteps: the half-step ghosts are built as relativistic gas,
  as the special-relativistic hydro path does.
- The field's sums of squares and dot products sorted (`sum3`).

Tests (`src/validation/srmhd.ts`), exact or published references:

| test | passes when |
|---|---|
| GPU against the float64 step | $`10^{-5}`$ |
| zero field against the special-relativistic hydro suite's HLLE results | to the integrators' difference (documented) |
| Balsara (2001) shock tubes 1 to 5, 1600 cells against the float64 step at 16000 | L1 falling at first order; plateaus of Giacomazzo & Rezzolla (2006) to 1% |
| the tubes along x, y, z | equal to $`10^{-6}`$ |
| circularly polarized Alfvén wave at large amplitude (Del Zanna et al. 2007), 1D and oblique 2D | second order |
| field loop carried at 0.5 | magnetic energy as the Newtonian loop's |
| relativistic rotor and Orszag-Tang (Del Zanna et al. 2003; Beckwith & Stone 2011) | published maxima to a few percent; $`\nabla\cdot B`$ at rounding |
| Komissarov (1999) cylindrical blast, weak and strong field | runs to the end; symmetric to the bit (weak), no floor outside the blast |
| blocks without refinement against the uniform grid | equal |
| a field loop crossing two levels | $`\nabla\cdot B`$ at rounding; energy as uniform |

## 7. Stages 4 and 5: GRMHD

Built (stage 4, uniform 3D Cartesian grid):

- The MHD passes set the metric: each cell's before its primitives (`mhd_prim_field`), each
  face's, in the face's frame, before its Riemann problem (`mhd/flux.wgsl`); the update adds the
  momentum source with the field's terms (`rel_source`, `gr_source_of`), of the stage's own gas.
- Held cells. Inside the excised sphere a cell stores its gas without a field, so its
  primitives never change, and the field passes through by induction, carried by that gas to
  the centre. The first design held the field too (no electric field on edges among held cells):
  the flux the flow brought piled up against them and grew a thousandfold in 100 $`M`$. Beyond
  the outer radius the field is held with the gas (those cells feed the flow).
- Magnetization limits in the recovery: $`\rho \ge b^2/100`$, $`e \ge b^2/5000`$.
- The flow `gr-torus-field` (the loop $`A_\phi \propto \max(\rho - \rho_\text{cut}, 0)`$,
  normalized by the ratio of the largest gas and magnetic pressures in the equatorial plane) and
  the preset of the same name.

Measured (`src/validation/gr.ts`):

| test | result |
|---|---|
| Bondi-Michel flow along a monopole field, $`\beta = 1`$ at $`3M`$, to $`t = 30M`$ | mean density error over $`3M < r < 7M`$ 0.31% at $`32^3`$, 0.072% at $`64^3`$ (ratio 4.3; without the field 0.18% and 0.039%); the radial field within 0.061% of its start; $`\nabla\cdot B`$ outside the excised cells $`3\times10^{-7}\,|B|/\Delta x`$ |
| the magnetized torus ($`a = 0.9375M`$, $`\beta = 100`$), $`64^3`$, one orbit of the peak | magnetic energy grown 7.9 times (the orbits wind the loop up); mass conserved to $`7\times10^{-6}`$; $`\nabla\cdot B`$ $`1.1\times10^{-7}`$ of the largest field over a cell; every cell finite |
| the preset `gr-torus-field`, $`128^3`$, outflow-only faces, to $`t = 2000M`$ | finite throughout; the mass falls steadily, by 7% at $`1000M`$ and 25% at $`2000M`$ (into the hole and out of the 48 $`M`$ box) |

Three failures of the long torus run, and what cured each:

- The field grew without bound at the faces of the box within 800 $`M`$: the gas at rest to the
  normal observers flows in through an open face, carrying the field the ghost copies from
  inside. Outflow-only faces now clamp the ghost's coordinate velocity (`mhd_bc_u`), and the
  preset has such faces.
- The run failed at a different place and time each time it was run (once not at all in 2000
  $`M`$): the cells on the recovery's floors, thousands at every step, were listed for the
  first-order flux correction, whose list is filled in the order the GPU reaches the cells.
  Floors no longer list a cell.
- Gas added by the magnetization limits moving with the flow fed a runaway along the axis; it
  now comes without momentum.

Left: the torus's growth rate against the linear MRI. The plan below is as first written.

**Stage 4, 3D Cartesian.** The MHD path takes `gr/metric.wgsl`: the conversions gain lapse,
shift and $`\gamma`$; the flux pass evaluates the metric at each face; the update adds the
source; excision holds the faces of excised cells (their edge fields are the infalling flow's,
so flux threads the hole and stays divergence-free). The torus part gains a field from a
vector potential on the edges, $`A_\phi \propto \max(\rho - \rho_\text{cut}, 0)`$ (weak, one
loop) or the strong-flux form of the code comparison (Porth et al. 2019), normalized by
$`\beta_\text{min}`$. With $`\sqrt{-g} = 1`$ the field is the plain discrete curl, as now.

| test | passes when |
|---|---|
| zero field against stage 2 | to the integrators' difference |
| flat metric against stage 3 | bit for bit |
| Bondi flow with a radial field (the flow is unchanged by it), $`b^2/\rho`$ at the horizon 1 and 10 | second order in $`\rho`$, $`u^r`$; the field's $`r^{-2}`$ kept |
| Gammie (1999) magnetized inflow in the equatorial plane | HARM's errors' order |
| torus with one field loop, $`a = 0.9375`$, to $`t = 2000M`$ at low resolution | MRI grows at the linear rate's order; $`\dot M`$ and $`\phi_\text{BH} = \Phi/\sqrt{\dot M}`$ within the code comparison's spread for the lowest resolution |
| $`\nabla\cdot B`$ everywhere outside the excised cells | rounding, for the whole run |

Built (stage 5, gas without a field): `gr/metric.wgsl` serves an (R, z) run as the plane
$`y = 0`$ of the Cartesian coordinates (`gr_xc`, `gr_sw`: positions (R, z, 0), vectors along
(R, z, phi)), the momentum about the axis has no metric source, the radial momentum's geometric
source is $`(p + S_\phi u^\phi/u^t)/R`$ with the metric's coordinate velocity (`sr_cyl_src`),
and the predictor's geometric energy term is the metric's flux (it was flat space's, and the
run converged at first order until it was not). The flows `gr-torus` and `gr-bondi` give their
cells on the plane; the option rule is `relativity.grid`.

| test | result |
|---|---|
| `gr-rz-bondi`, 64 and 128 cells to $`R = 16M`$ | mean density error 0.034% and 0.0085% (ratio 4.0); $`\dot M`$ through the horizon within 0.82% and 0.08% |
| `gr-rz-torus`, 64 and 128 cells to $`R = 48M`$, one orbit | density change 7.2% and 1.4% of the mass; angular momentum about the axis conserved to $`2\times10^{-9}`$ |

With a field (`mhd/update.wgsl`): the radial source is $`T^\phi{}_\phi/R`$ of the whole stress,
from the stage's gas and field; the passes, the constrained transport and `mhd/rel.wgsl` are as
they were (the metric functions already served the plane).

| test | result |
|---|---|
| `srmhd-rz-pinch`: a z-pinch moving at $`0.5c`$ along its axis, flat space | pressure held to $`6\times10^{-7}`$, $`B_\phi`$ to $`2.7\times10^{-5}`$ at 128 cells (3.8 times less than at 64) |
| `grmhd-rz-bondi`, 64 and 128 cells | mean density error 0.050% and 0.012%; horizon $`\dot M`$ within 0.06%, flux within 0.01% |
| `grmhd-rz-torus`, 128 cells, one orbit | magnetic energy grown 27 times; mass to $`2\times10^{-6}`$, angular momentum (gas and field) to $`5\times10^{-7}`$ |
| preset `gr-torus-field-rz`, 512 cells, to $`2000M`$ (130 s) | the disk turbulent by $`500M`$, a funnel of ordered field through the hole; mass lost 0.086 per $`M`$ after $`1000M`$ against $`\dot M`$ of 0.03 to 0.09 at the horizon; $`\dot E/\dot M \approx 0.9`$; $`\phi \approx 1.5`$; Lorentz factor at its limit of 50 in the funnel |

The presets: `gr-torus-rz` (256 cells, 1000 M in 3 s) and `gr-torus-field-rz`. Left of stage 5:
the growth of the channel mode against the linear rate.

**Stage 5, (R, z).** Cylindrical Kerr-Schild has the determinant of flat cylindrical
coordinates, and in the orthonormal triad the code's (R, z) runs use, the flat part of the
metric is $`\delta_{ij}`$ with $`l = (rR/(r^2 + a^2),\ -aR/(r^2 + a^2),\ z/r)`$ along
$`(R, \phi, z)`$. So the run is the special-relativistic (R, z) scheme (its face weights, its
lever arm for $`S_\phi`$, its source $`T^{\hat\phi}{}_{\hat\phi}/R`$ in place of
$`p + S_\phi v_\phi`$) plus the metric's source and algebra. Angular momentum about the axis is
then conserved to rounding, which Cartesian runs do not give. The magnetic field on (R, z)
blocks exists (PR #16); stage 5 gives it the relativistic state.

Tests: the stage 2 torus and Bondi flow in (R, z) against 3D; the magnetized torus in 2D to
$`t = 2000M`$ (the channel flows and their breakup; no sustained turbulence is expected in
axisymmetry); angular momentum and energy budgets closed against the horizon's tallies.

## 8. Stage 6: what a person sees

Built so far, of the list below: the setup option, its rules and the three presets (stages 2 to
4); the tally of rest mass, magnetic flux, energy and angular momentum through the horizon
(`hydro/diagnostics.wgsl` and `mhd/diagnostics.wgsl`, the `hole` rows of the diagnostics; within 0.4%, 0.5% and 0.1% of the
Bondi-Michel flow's own at $`64^3`$; in the torus preset $`\dot M \approx 0.02`$ and $`\phi \approx 0.07`$ at
$`1000M`$, far from arrested, and with 3.6 cells across the horizon's radius a rough measure: in that run
the box loses mass ten times faster than the hole gains it, 0.24 per $`M`$ against 0.02, which
has not been looked into); the largest Lorentz factor and the count of floored cells from
the gas recovered with its field; section 31 of docs/numerics.md. Also built: the view's fields
$`\sigma`$, $`-u_t`$ and $`u_\phi`$ (`render/field_value.wgsl`; $`b^2`$ and $`\beta`$ are the
magnetic group's strength and beta), and the outlines of the horizon, the ergosphere and the
innermost stable orbit over the picture (`ui/app.ts` `holeOutlines`), looked at in the (R, z)
slice, mirrored and revolved, and in a 3D slice and volume; floors that fall with radius
(`gr_rho_floor`, `gr_p_floor`: the run's floors at $`r = M`$, as $`r^{-3/2}`$ and $`r^{-5/2}`$
outward, in the recovery and the faces' states; test `gr-rz-floors`). Found on the way: with a
field the diagnostics' largest Lorentz factor and floored cells were of a recovery in flat
space (`mhd/diagnostics.wgsl` had not set the cell's metric). A saved state, and so the tools that
read one, gives the proper density and pressure and the velocity $`\tilde u/W`$ of the gas
recovered with the metric and the field (`io/snapshot.ts` `primitivesFrom`; it was the Newtonian
reading of the stored state on a metric, and special relativity's without the field; checked
in `grmhd-rz-bondi`). The torus flows take a
`tilt` (the torus built about the hole's axis and turned, its $`\tilde u`$ and its loop of field
with it), and the preset `gr-torus-tilted` is the magnetized torus tilted 15° ($`128^3`$,
$`600M`$ in under three minutes): the mass it loses matches the tally through the horizon (13
against 13 to 18 by $`600M`$), and by then the torus's plane has turned about a quarter of the
way around the hole's axis, as the frame dragging at its pressure maximum ($`2a/r^3`$, 88° in
$`600M`$ at $`9M`$) would have it.

Built (2026-12-10): the metric on refined blocks, for gas without a field (`amr/gr.wgsl`; docs
section 31, "The adaptive mesh"). `gr/metric.wgsl` `gr_cell_x` and `gr_dx` answer for the block
a pass names (`gr_block`), so the shared flux, predictor and recovery code is unchanged; the
ghosts' recovery, the finer neighbor's fluxes at a level edge, the re-mesh's new cells, the
timestep, the refinement flags (finest within $`6M`$ of the hole; held cells' surfaces ask for
nothing), the diagnostics' tallies and the view take the metric at their cells. Test
`gr-amr-bondi` (density to 0.026% in the mean across a level edge, $`\dot M`$ to 0.37%); preset
`gr-torus-amr` (256 finest cells on 2 levels, a quarter of the uniform cells); the (R, z) torus
runs on blocks too.

Built (2026-12-10): relativity with a field on refined blocks, flat and on a metric (docs
section 31, the same heading). The block MHD passes (`mhd/amr_assemble`, `amr_flux`, `amr_emf`,
`amr_update`, `amr_regrid_energy`, `amr_diagnostics`) take the uniform grid's relativistic
branches with the metric at their cells; one timestep for all blocks; a re-mesh interpolates
$`D`$, $`S_i`$ and the internal energy and rebuilds the energy with the new field (`rel_made`).
Tests `srmhd-amr-alfven` (the uniform grid's error on coarse blocks, and through 9 re-meshes)
and `grmhd-amr-bondi` (density 0.039%, $`\dot M`$ 0.35%, horizon flux 0.23% across a level
edge); preset `gr-torus-field-amr` (the magnetized 3D torus, 256 finest cells on 2 levels, 16%
of the uniform cells); the (R, z) magnetized torus at 1024 finest cells follows the uniform
grid's run on 19% of its cells. The view's field strength and $`\beta`$ on blocks are of
$`b^2`$, as on the uniform grid (`amr/field.wgsl`). Saved states from blocks take each leaf
cell's metric and field for their proper primitives (`io/capture.ts`; checked in
`grmhd-amr-bondi`).

Per-block timesteps with a field (2026-12-10; docs section 31, the same heading, and section
21): the block update's relativistic branch takes deposits (no source, no cooling, flags
kept, recovered again), and the refusal is gone (`AmrSim.timeBins`); the blending of
neighbors' states in time was already common to both. Tests `srmhd-amr-bins` and
`grmhd-amr-bins`. Found on the way, and fixed for every run with a field: the first bin sweep
read parents' bins left from the last cycle (`amr/bins_relax.wgsl`), which brought a mesh of
several levels around one fast region to the fastest bin almost everywhere. Measured on the 3D
torus, 3 levels at 512 finest and 4 at 1024 (645 blocks, this desktop's budget): 0.73 and
0.72 of the block updates, the same answers, and no gain in time (48 s against 44 s; 109 s
against 111 s), so the automatic choice keeps one timestep there. On a pod
(2026-12-10, an A40, 40 GB of blocks: 4 levels at 1024 finest, 13,679 blocks with the budget
full, to 3 M): 0.63 of the block updates and 302 to 320 s against 354 s, 10 to 14% less time,
the automatic choice keeping the bins on; mass the same, magnetic and internal energy within
2e-4. The gain is small because over half the blocks (7,300) are the finest, which step
every time. The A40 took 1.1 to 1.2 s per step there, about 115 s per M: 10^4 M on it would
be near two weeks, so the long run wants a faster card or a smaller mesh.

Stage 7, built (2026-12-10; docs section 31, "HLLC on a metric" and "Cooling on a metric").
HLLC for gas on a metric through the orthonormal frame of the normal observer at each face
(`hydro/riemann/gr_hllc.wgsl`; float64 `reference/grmhd.ts` `hllcFlux`, checked against the
physical flux, the coordinate HLLE and a contact at rest in the coordinates): test `gr-hllc`
(Bondi as HLLE; the torus's drift 10% smaller and its peak twice as well held). It is what the
setup's HLLC chooses; the presets keep HLLE. Cooling on a metric over the proper time
$`dt/u^t`$, for gas and, new in flat space too, for gas with a field: tests `gr-cooling`
(0.08% against the decay law; 3% without the lapse) and `srmhd-cooling`.

HLLD for relativistic MHD (2026-12-10; docs section 30, "HLLD", and section 31, "HLLD on a
metric"): the five-wave solver of Mignone, Ugliano & Bodo (2009) in flat space
(`mhd/riemann/rel_hlld.wgsl`; float64 `reference/rel_hlld.ts`, 14 unit tests), carried to a
metric through `gr_hllc.wgsl`'s frame with the field's components, on the uniform grid, in
(R, z) and on blocks. It is what the setup's HLLC chooses with a field; the presets keep HLLE.
Tests `srmhd-hlld` (a contact and a sheared layer at rest held to one cell where HLLE spreads
them over 8 and 32; the Balsara tube 41% nearer the converged answer) and `grmhd-hlld` (the
monopole inflow as HLLE; the (R, z) torus's field energy up 36.8 times in one turn against
27.2). It costs 1.5 times HLLE per step. Left: no long run of the torus with it (the funnel's
strongly magnetized gas is where the root find is likeliest to fail to HLLE; not measured);
the 3D torus with it is untried.

Stage 7, not started:

- **A long 3D run on a pod.** The magnetized torus on 4 or 5 levels to $`10^4M`$, for the
  saturated accretion rate and the flux on the hole against the published code comparisons
  (Porth et al. 2019). Per-block timesteps with a field are built and save 10 to 14% of the time on
  13,679 blocks (above). It needs a paid GPU pod, and a cost estimate first: an A40 takes
  about 115 s per M at 4 levels and 1024 finest.

- **Setup.** `physics.relativity: "general"`, `physics.metric`, the refusals of section 1 as
  option rules with their reasons, the `torus` part and the `bondi` flow in the schema, the
  option table and the random tests' draws. Lengths are in code units with $`M`$ free, so
  $`M = 1`$ makes them gravitational radii.
- **Presets.** Bondi accretion; a torus in (R, z) with and without a field; a 3D torus on
  refined blocks; a tilted torus (the Cartesian grid takes any tilt at no cost).
- **Fields.** $`\rho`$, $`p`$, $`W`$, $`b^2`$, $`\sigma = b^2/\rho`$, $`\beta = 2p/b^2`$, the
  radial four-velocity, the specific energy $`-u_t`$ (unbound where it exceeds 1) and angular
  momentum $`u_\phi`$. The excised region drawn black, with the horizon, the ergosphere and
  the innermost stable orbit as optional outlines.
- **Tallies.** Mass, energy and angular momentum fluxes and the magnetic flux through a shell
  just outside the horizon, as time series in the diagnostics graphs and the MCP `diagnostics`
  tool; `stats`, `slice` and `probe` give proper primitives, as for special relativity.
- **Floors** for magnetized runs: the cap on $`\sigma`$ (mass added in the normal frame), a
  least $`\beta`$, and a count of floored cells in the diagnostics.
- **Docs.** A section 30 of docs/numerics.md with the measured tables; docs/setups.md; the
  paper's future-work line becomes a subsection. This plan is deleted when it is done.

## 9. Open questions and risks

1. **Float32 in the funnel** (section 3). Measured, and fine everywhere but in fast, strongly
   magnetized gas, whose temperature will be the entropy path's.
2. **Resolution in Cartesian coordinates.** The horizon needs about 8 cells across $`r_h`$ and
   the torus sits at 10 to 40 $`M`$, so a 3D run needs 4 or 5 levels, fixed in place. The
   MRI's fastest mode in a $`\beta = 100`$ torus is a few percent of the scale height, which a
   laptop will not resolve in 3D; the 3D presets will be under-resolved demonstrations, and
   the measured runs go to a pod. The (R, z) stage is what makes the feature usable in the
   page.
3. **The excision boundary with a field.** Holding cells fixed next to evolving faces is where
   Cartesian GRMHD codes see trouble. If the faces' treatment in stage 4 leaves noise at the
   horizon, the fallback is to evolve the excised cells with first-order fluxes and reset only
   their gas, not their field.
4. **Cost.** The relativistic conversions and the metric at every face roughly double the
   arithmetic of a Newtonian MHD step; the root find adds to it. Measured in stages 2 and 3
   (shader compile time too: the ANEOS shaders showed how a large inlined function costs).
5. **A spherical grid** would resolve the horizon and a thin disk far better. It needs the
   magnetic field in spherical coordinates first (not built), and then this plan's algebra
   with spherical Kerr-Schild's $`\sqrt{-g} = (r^2 + a^2\cos^2\theta)\sin\theta`$ in place of
   the flat weights. A separate plan, after this one.

## References

Balsara 2001, ApJS 132, 83. Beckwith & Stone 2011, ApJS 193, 6. Del Zanna, Bucciantini &
Londrillo 2003, A&A 400, 397. Del Zanna et al. 2007, A&A 473, 11. Fishbone & Moncrief 1976,
ApJ 207, 962. Galeazzi et al. 2013, PRD 88, 064009. Gammie 1999, ApJ 522, L57. Gammie,
McKinney & Tóth 2003, ApJ 589, 444. Giacomazzo & Rezzolla 2006, JFM 562, 223. Hawley, Smarr &
Wilson 1984, ApJ 277, 296. Kastaun, Kalinani & Ciolfi 2021, PRD 103, 023018. Komissarov 1999,
MNRAS 303, 343. Michel 1972, Ap&SS 15, 153. Porth et al. 2019, ApJS 243, 26. Stone et al. 2024
(AthenaK), arXiv:2409.16053. White, Stone & Gammie 2016, ApJS 225, 22.
