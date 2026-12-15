# Plan: super-time-stepping for viscosity, conduction and resistivity

Status (2026-12-15): not started. What exists is in section 1. Written after reading the GPU
release of GIZMO ([Hopkins et al. 2026][H26]), which integrates its stiff parabolic operators
by super-time-stepping. Its source was not read (it is GPL); everything below comes from the
published method papers and from this code.

Goal: viscosity, thermal conduction and Ohmic resistivity that no longer hold the timestep to
$`\Delta x^2/D`$. A run whose diffusion is a hundred times faster than its flow on the finest
cells should take its steps at the flow's Courant limit and pay for the diffusion with a few tens
of cheap stages per step, not a hundred full hydro steps. Conservation to round-off, the
refinement and time-bin matching, the separately evolved internal energy and constrained
transport all keep working.

## 1. What there is

- **Diffusion in the face flux.** `hydro/diffusion_core.wgsl` holds the viscous stress
  (`visc_flux`), the conductive heat flux (`cond_flux`) and the viscous heat a face leaves in a
  cell (`visc_heat_d`); `hydro/diffusion.wgsl` (`add_diffusion`) adds them to the Riemann flux of
  each face in `hydro/flux.wgsl` (`axis_fluxes`, `flux_between`); `mhd/diffusion.wgsl`
  (`mhd_add_diffusion`) does the same for the MHD fluxes (`mhd/flux.wgsl`, `mhd/amr_flux.wgsl`),
  with the resistive Poynting flux `ohm_eflux` of `mhd/ohm.wgsl`. All from the state at the start
  of the step (hydro), or from each of the two van Leer stages' states (MHD). Which terms are
  compiled in is the `<diffusion>` slot (`VISCOSITY`, `CONDUCTION`, `RESISTIVITY`; `src/sim.ts`
  line ~1563, `diffusionKey`).
- **Conservation across levels and bins comes free.** Because the diffusive flux is part of the
  face flux, both cells of a face compute it bit for bit, the coarse cell at a refinement boundary
  recomputes the $`2^{d-1}`$ fine fluxes from the fine states (`docs/numerics.md` §17, "Ghost cells
  and conservation across levels"), and a slower block takes a faster neighbor's fluxes at its
  start and midpoint (§18). With a field the flux register of `mhd/amr_block.wgsl` does it.
- **Heating of the internal energy.** The update adds $`\sum(\text{face } d_w - \mathbf v\cdot
  d_\text{mom})`$ to $`\rho e`$ (`net_inflow_heated` in `hydro/flux.wgsl`; `visc_heating` in
  `mhd/update.wgsl` and `mhd/amr_update.wgsl`), conduction adds the same heat flux to $`E`$ and
  $`\rho e`$, and resistivity adds $`\eta J^2`$ (`ohm_heat`).
- **Resistivity in constrained transport.** Each edge field gains $`\eta\mathbf J`$ from the
  cell-centered field of the four cells around the edge (`mhd/emf.wgsl` line ~111,
  `mhd/amr_emf.wgsl`), so $`\nabla\cdot\mathbf B`$ stays where it was.
- **The timestep.** `diff_speed` (`hydro/diff_rate.wgsl`) adds $`s_\text{diff} = 2.5\,d\,D/\Delta x`$
  to each cell's signal rate, with $`D = \max(\tfrac43\nu,\ \kappa\rho T/e,\ \eta)`$, in
  `hydro/rates.wgsl`, `mhd/rates.wgsl`, `amr/assemble.wgsl` and `mhd/amr_assemble.wgsl` (plus a
  near-axis term in (R, z) runs). `hydro/clock.wgsl` turns the maximum rate into
  $`\Delta t = C\,\Delta x/\max(\text{rate})`$, $`C = 0.8`$. The diffusive rate is folded into the
  same maximum as the sound speed: nothing on the GPU or the CPU knows the diffusive limit on
  its own today.
- **Where diffusion is available.** Cartesian and (R, z) grids, uniform and blocks, with and
  without a field, with per-block timesteps and with implicit pressure. Refused in spherical
  runs, shearing boxes, special and general relativity, conduction and resistivity in comoving
  coordinates (`src/sim.ts`, the `*Unsupported` functions near lines 1213-1480).
- **Cost.** Viscosity makes the flux update 1.6 times as long in 2D and 1.8 times in 3D (its
  cross derivatives); conduction alone adds nothing measurable (`docs/numerics.md` §11). §11 says
  plainly: "There is no implicit or super-time-stepping solve, so strong diffusion on a fine mesh
  is slow."
- **Tests.** `viscosity`, `conduction`, `mhd-diffusion`, `mhd-resistivity` in
  `src/validation/tests.ts` (shear waves $`\exp(-2\nu k^2 t)`$ to 1%, the temperature wave at
  $`\kappa k^2(\gamma-1)/\gamma`$, the resistive field wave $`\exp(-2\eta k^2 t)`$, Kelvin-Helmholtz
  with time bins conserving energy to $`10^{-5}`$). `src/reference/linear.ts` already evolves one
  Fourier mode of a linear system exactly by its matrix exponential (the radiation wave).
- **Who would gain now.** The lid-driven cavity and other low-Mach viscous runs with implicit
  pressure, where "viscosity sets its step, not the flow" (`docs/numerics.md` §9, implicit pressure's limits: the cavity
  at Reynolds number 100); the thermal instability with conduction at 1024² and above; the
  `tearing` preset at small $`S`$; any refined run with diffusion, where the finest cells set
  $`\Delta x^2`$.

| Stage | Result | Size |
|---|---|---|
| 1 | Float64 reference of RKL2 (and RKL1, for comparison) on the discrete operators, in `src/reference/sts.ts`, with unit tests; the float32 version of it | Small |
| 2 | Hydro on the uniform grid: viscosity and conduction by RKL2, Strang split, s chosen from a lagged readback; the tests of section 7 at $`\tau`$ up to 100 | Medium |
| 3 | Hydro on blocks with one timestep, then with per-block timesteps (STS at cycle boundaries) | Medium |
| 4 | Resistivity and MHD viscosity/conduction, uniform grid then blocks (edges per stage, face registers) | Large |
| 5 | (R, z) runs, implicit pressure, the `auto` setting, merged half-steps, docs and presets | Medium |

Stage 1 is a day or two; stages 2 and 3 a week or two of sessions; stage 4 as much again.

### Non-goals

- An implicit solve (multigrid on the diffusion operator). It would remove the stage count
  altogether, and the pressure multigrid (`pressure/multigrid.ts`) shows the cost: a V-cycle's
  many small passes cost more than its cells below $`512^2`$. STS is a fixed sequence of
  explicit passes, the shape every other part of the step already has.
- Anisotropic (Braginskii) conduction and viscosity along the field, saturated conduction, and
  diffusion coefficients that vary in space (other than through $`\rho`$ and $`T`$ as now). STS
  would carry them unchanged, and RKL2 was first written for anisotropic conduction
  ([Meyer et al. 2012][MBA12]; [Vaidya et al. 2017][V17]), but they are separate physics.
- Radiation. Gray M1 in opaque cells is a diffusion too, but the radiation already runs its own
  sweeps with the local exchange implicit and a reduced speed of light that sets its
  diffusion rate cell by cell (`docs/numerics.md` §24, "The reduced speed of light"). Its limit
  is on $`\hat c`$, not on $`D`$; super-time-stepping the sweeps would be a different plan.
- Geometries where diffusion is refused today (spherical runs, shearing boxes, relativity) and
  comoving coordinates (viscosity is allowed there, but $`a(t)`$ changes within a step and the
  operator with it: refused with STS until someone needs it).
- Moving obstacles, partly filled (cut) cells and the force tallies on bodies (`hydro/forces.ts`)
  in the first version: their viscous part is read from the wall faces' fluxes in the update,
  and under STS the effective flux of a step is a combination of every stage's (section 4.6).
  Refused with STS, reason given. Static obstacles (no-slip walls) are supported from stage 2.
- Changing the explicit path. With the setting off, every bit of today's step stays as it is.

## 2. Which method

Three candidates, all explicit, all a fixed sequence of $`s`$ stages of the plain diffusion
operator $`M`$ that together cover a step $`\tau`$ many times the explicit limit
$`\Delta t_\text{par}`$:

| Method | Order | Step for $`s`$ stages | Stiffest modes | Stages internally stable |
|---|---|---|---|---|
| STS ([Alexiades, Amiez & Gremaud 1996][AAG96]): Chebyshev substeps with a damping $`\nu`$ | 1 | $`\approx s^2`$ as $`\nu \to 0`$ (much less at a damping one can use) | damped only by $`\nu`$; tuned per problem | no: individual substeps are unstable, the ordering matters, round-off grows with $`s`$ |
| RKL1 ([Meyer, Balsara & Aslam 2014][MBA14]) | 1 | $`(s^2+s)/2`$ | $`R(-\beta) = (-1)^s`$: not damped | yes (three-term recursion) |
| RKL2 ([Meyer et al. 2012][MBA12], [2014][MBA14]) | 2 | $`(s^2+s-2)/4`$ | damped: $`R \in [2/(s^2+s),\ 1]`$ on the whole stable interval | yes |

(The 1996 paper is by Alexiades, Amiez and Gremaud; it is cited elsewhere as by other authors.)

**RKL2**, for these reasons:

- **Second order in time.** The hydro step is second order and the MHD step takes its diffusion
  in both van Leer stages, second order; the validation's decay rates (0.1% on 64 cells) would
  not survive a first-order integrator at $`\tau = 50`$. RKL1 and classic STS would make every
  diffusion test a first-order test.
- **Its stability polynomial is $`R_s(z) = a_s + b_s P_s(1 + w_1 z)`$** with $`P_s`$ the Legendre
  polynomial, $`b_s \to \tfrac12`$, $`a_s = 1 - b_s`$. On the stable interval
  $`z \in [-(s^2+s-2)/4,\ 0]`$ (in units of $`\Delta t_\text{par}`$) it lies between
  $`1 - 2b_s = 2/(s^2+s)`$ and 1: every Fourier mode decays and none changes sign. RKL1's
  $`P_s(1 + 2z/(s^2+s))`$ reaches $`\pm1`$ at the end of its interval, so grid-scale noise is
  carried with no damping and flips sign each step: a checkerboard in float32 round-off would
  live forever. Classic STS damps only through its parameter $`\nu`$, which trades the gain away.
- **Internal stability.** The recursion (section 3) is a three-term recurrence like Chebyshev's
  in RKC, whose round-off growth is bounded ([Verwer, Hundsdorfer & Sommeijer 1990][VHS90]);
  Alexiades' STS takes individually unstable substeps whose errors only cancel in exact
  arithmetic. In single precision this decides it.
- **It is what codes like this one use.** PLUTO ([Vaidya et al. 2017][V17]) and Athena++
  ([Stone et al. 2020][S20] and later versions, which offer RKL1 and RKL2 for their diffusion;
  the exact splitting Athena++ uses was not checked for this plan) chose it for the same
  operators.

RKL2 needs $`\sqrt2`$ more stages than RKL1 for the same $`\tau`$ (about 20 against 14 at
$`\tau = 100`$). That is the price of the second order and of the damping, and worth it.

## 3. The scheme

### Coefficients ([Meyer et al. 2014][MBA14])

With $`\tau`$ the length the stages cover and $`s \ge 2`$:

```math
b_0 = b_1 = b_2 = \tfrac13,\quad b_j = \frac{j^2+j-2}{2j(j+1)},\quad a_j = 1 - b_j,\quad
w_1 = \frac{4}{s^2+s-2},
```
```math
\mu_j = \frac{2j-1}{j}\frac{b_j}{b_{j-1}},\quad
\nu_j = -\frac{j-1}{j}\frac{b_j}{b_{j-2}},\quad
\tilde\mu_j = \mu_j w_1,\quad \tilde\mu_1 = b_1 w_1,\quad
\tilde\gamma_j = -a_{j-1}\tilde\mu_j ,
```
```math
Y_1 = Y_0 + \tilde\mu_1\tau M(Y_0),\qquad
Y_j = \mu_j Y_{j-1} + \nu_j Y_{j-2} + (1-\mu_j-\nu_j)Y_0 + \tilde\mu_j\tau M(Y_{j-1}) + \tilde\gamma_j\tau M(Y_0),
```

stable for $`\tau \le \Delta t_\text{par}(s^2+s-2)/4`$, so
$`s = \left\lceil\tfrac12\left(\sqrt{9 + 16\,\tau/\Delta t_\text{par}} - 1\right)\right\rceil`$.
These are written from memory of the paper; stage 1's reference checks them against the
properties above (order, the bound, $`R \in (0, 1]`$) before any shader uses them.

**Conservation.** The coefficients on $`Y`$ sum to 1 in every stage and each $`M`$ is a sum of
face fluxes that both cells compute bit for bit, so mass (untouched), momentum and total energy
are conserved stage by stage, as the update conserves them. Nothing new is needed at refinement
boundaries beyond what the update does: a coarse cell recomputes the fine diffusive fluxes from
the fine stage state (section 4.3).

### Increments, not states (float32)

Stored as states, the recursion forms $`\mu_j Y_{j-1} + \nu_j Y_{j-2}`$ with $`\mu_j \approx 2`$,
$`\nu_j \approx -1`$: a cancellation at the scale of $`E`$ every stage. The registers hold the
increments $`D_j = Y_j - Y_0`$ instead:

```math
D_j = \mu_j D_{j-1} + \nu_j D_{j-2} + \tilde\mu_j\tau M(Y_0 + D_{j-1}) + \tilde\gamma_j\tau M(Y_0),\qquad D_0 = 0,
```

and the state is $`Y_0 + D_s`$, rounded once. Round-off then scales with the change the
diffusion makes, not with the total energy (which in a hot, slow gas is many times the kinetic
energy being diffused). Stage 1 measures both forms in `Math.fround` arithmetic at $`s = 40`$.

### Which channels

Density and the passive scalar and species do not diffuse. The registers carry the momentum,
the total energy and the internal energy (five numbers); with resistivity also the three face
fields. Within one STS the density is constant, so viscosity is linear in the momentum, resistivity
linear in $`\mathbf B`$, and conduction linear in $`e`$ for an ideal gas: the linear stability
theory applies as it is (the energy terms are slaved to these).

The internal energy's rate needs no register of its own for $`M(Y_0)`$ in Cartesian hydro: the
viscous heat of a cell is its net energy inflow less $`\mathbf v\cdot`$ its net momentum inflow,
the same $`\mathbf v`$ for all faces (`visc_heat_d`), and conduction enters $`E`$ and $`\rho e`$
alike. So $`M_{\rho e}(Y_0) = M_E(Y_0) - \mathbf v_0\cdot M_\text{mom}(Y_0)`$, and $`M(Y_0)`$ fits in
one `rgba32float` texel. An (R, z) run's hoop heating (`g_cyl_heat`) and resistivity's
$`\eta J^2`$ break that identity and take a fifth channel.

### Splitting

**Strang**: half an STS over $`\Delta t/2`$, the whole hydro step with no diffusion in its
fluxes, half an STS over $`\Delta t/2`$. Second order overall, and the two halves see the same
$`\Delta t`$. It costs $`2s(\tau/2)`$ stages where Lie splitting (hydro, then one STS over
$`\Delta t`$) costs $`s(\tau)`$: 28 against 20 at $`\tau = 100`$, 10 against 7 at $`\tau = 10`$.
Lie is a setting for measurement (section 7, the damped sound wave says what it costs in
accuracy). Merging the trailing half of one step with the leading half of the next, when no
readout, output or regrid falls between them, recovers most of the difference; that is stage 5.

Order within a step (uniform grid):

```
rates      the flow's rate and, separately, the diffusive rate (a third reduction channel)
clock      dt from the flow alone, capped so that the encoded s stages cover dt/2
STS        stages 1..s over dt/2; the last writes Y0 + D_s (and stored primitives) to the other parity
predictor, update, [species, pressure, radiation, gravity, correct, sweeps, burning]   as now, diffusion off
STS        stages 1..s over dt/2
```

The timestep is taken from the state before the leading half. Viscosity only lowers speeds, and
conduction moves the temperature toward its neighbors, so the largest sound speed does not
rise; the CFL number's margin covers the rest. Stored primitives (`physics.storedPrims`) are
written by the rates pass from the old state, so the leading half's last stage writes them
again.

### How many stages, and who decides

The step is set on the GPU (`hydro/clock.wgsl`); the number of dispatches is set by the CPU when
it encodes them. Three ways to reconcile that were considered:

1. Indirect dispatches for up to $`s_\text{max}`$ stages, the unused ones of zero workgroups. The
   GPU would choose $`s`$ every step. But which register holds $`D_s`$ depends on $`s \bmod 3`$,
   which the CPU then does not know, and the final state must land in the other state parity
   (below): it needs a fourth register.
2. A fixed $`s`$ per run. Wasteful whenever the diffusion weakens.
3. **The CPU encodes $`s`$, from a lagged readback; the GPU caps $`\Delta t`$ so that $`s`$
   stages suffice.** The clock writes the $`s`$ the step would need; it is read back at fixed
   step counts, as `amr/bins_cap.wgsl`'s largest bin sets the length of the cycle four after it
   (`docs/numerics.md` §18), so the run is the same however its steps are cut into calls. The
   encoded $`s`$ is the largest needed over the last window times a margin (1.25, rounded up),
   never above `sts.maxStages` (default 32, so $`\tau \le 263`$ per half). When the diffusion grows
   faster than the readback follows, the cap shortens the step: safe, and visible in the step
   count. This one.

With $`s`$ known to the CPU, the stage coefficients are a small table the clock writes for the
step's $`\tau`$ ($`\mu_j, \nu_j, \tilde\mu_j\tau, \tilde\gamma_j\tau`$), and each stage reads its
row through a dynamic offset into a buffer of stage indices (WebGPU has no push constants).

$`\Delta t_\text{par}`$ is the diffusive rate's own limit at a Courant number of 1:
$`\Delta x / s_\text{diff} = 0.4\,\Delta x^2/(dD)`$, a fifth inside the forward-Euler limit
$`0.5\,\Delta x^2/(dD)`$ of the plain Laplacian, as `diff_rate.wgsl`'s comment already reasons. Whether
the viscous operator's cross terms and the (R, z) hoop terms stay inside that fifth at every
wavevector was not derived; the noise test of section 7 is there to find out, and STS punishes
an underestimate (growth at the end of the interval) where the explicit scheme's 0.8 hid it.

## 4. Design

### 4.1 Registers and memory

The RKL2 stage $`j`$ reads $`Y_0`$, $`D_{j-1}`$, $`D_{j-2}`$ and $`M(Y_0)`$ and writes $`D_j`$. A pass
cannot write an `rgba32float` texture it reads (read-write storage textures are only for
one-channel formats in core WebGPU), so these are four distinct textures plus the output:

| Register | Where |
|---|---|
| $`Y_0`$ | the state, parity $`p`$ |
| $`D`$, three in rotation | the other state parity $`1-p`$; the predictor's `PA`/`PB` (free between steps, and at cycle boundaries with time bins); **one new pair** |
| $`M(Y_0)`$ | **one new** `rgba32float` |
| $`Y_0 + D_s`$ | written by the last stage into whichever rotation register is free; if that is not parity $`1-p`$, a `copyTextureToTexture` puts it there (no shader, one texture's bandwidth) |

The registers take the state's layout (two `rgba32float` per texel), so the rotation needs no
shader variants. Extra memory: **48 bytes per texel** (32 for the new pair, 16 for $`M(Y_0)`$):

- Uniform grid: 48 B per cell on top of 112 (hydro) — 768 MiB more at $`256^3`$.
- Blocks: the hydro texel is 152 B (`AmrSim.blockBytes`, 9 × 16 + 8), a 3D block of
  $`20^3`$ texels 1.22 MB; STS adds 384 kB (32%), so the atlas holds about a quarter fewer blocks
  in the same budget. In 2D, 19 kB a block. `AmrSim.blockBytesFor` counts it when the setting is
  on.
- With a field (stage 4): the face field at parity $`p`$ is $`Y_0`$, its other parity and the
  half-step faces two of the face registers, one new face texture the third, and one more for
  $`M_B(Y_0)`$: 32 B per texel more, against `MHD_BLOCK_BYTES` = 180. The face update adds
  $`D_s`$ with its compensation (the Kahan-style compensation textures of §21), so the face field
  keeps its round-off guarantees. Resistivity also takes $`M_{\rho e}`$'s fifth channel (a
  `r32float`, 4 B).

Two ways to spend less, left as options and not the default: pack each $`D`$ register as
momentum-and-energy plus a one-channel $`\rho e`$ (20 B instead of 32, at the price of layout
variants), or recompute $`M(Y_0)`$ in every stage instead of storing it (16 B less, one more flux
evaluation per stage, perhaps 60-100% more stage time).

The registers are scratch within one STS. They are never regridded, never written to a
snapshot, and need no ghosts of their own: ghosts come from the assembly of each stage's state.

### 4.2 The uniform grid (stage 2)

New files:

- `hydro/sts_stage.wgsl`: one cell per invocation, gather form like the update. It forms the
  stage state $`Y_0 + D_{j-1}`$ on load (through `bc_map` at the box, which already gives a
  reflecting face its symmetry and an obstacle its wall), computes the $`2d`$ diffusive face fluxes
  with the existing `visc_flux` and `cond_flux` (so the two cells of a face agree bit for bit,
  and the one-sided rims and walls are the existing ones), sums them with the viscous heat, and
  writes $`D_j`$. Stage 1 also writes $`M(Y_0)`$. Compiled as interior and shell variants like the
  update (`hydro/region_pass.ts`); the interior variant can use the update's stencil tile
  (`hydro/tile.wgsl`) for the velocity loads, which are what makes viscosity costly.
- `hydro/sts_commit.wgsl`, or the last stage with a commit flag: $`Y_0 + D_s`$, the dual-energy
  choice (`hydro/dual_energy.wgsl`) and the floors (`hydro/pfloor.wgsl`), with a count of floored
  cells for the diagnostics (section 5); and the stored primitives when on.
- `hydro/sts.ts`: the pipelines, bind groups for the three rotation patterns, the coefficient and
  stage-index buffers, the readback of the needed $`s`$, and `encodeHalf(pass, p)`.

Changes:

- `hydro/rates.wgsl` and `mhd/rates.wgsl`: with STS on, `diff_speed` goes into a third reduction
  channel instead of the rate (the `RATES` record grows from two floats to three; `gpu/reduce`
  takes the extra max).
- `hydro/clock.wgsl`: $`\Delta t`$ from the flow; $`\Delta t_\text{par}`$ from the third channel;
  the needed $`s`$ written to the clock; $`\Delta t`$ capped by the encoded $`s`$; the coefficient table.
- `src/sim.ts`: the `<diffusion>` slot is split, so that the update compiles with
  `VISCOSITY = CONDUCTION = false` (and gains back the 1.6-1.8 times viscosity cost) while the STS
  passes compile with them on; `encodeSteps` calls the two halves around the predictor/update
  (and around `mhd.encode` in stage 4); `stsUnsupported(c)` with its reasons (section 1,
  Non-goals); memory accounting.
- Setup: `physics.diffusionIntegrator` in `src/setup/options.ts` (`'explicit'` default,
  `'rkl2'`; `'auto'` in stage 5), link key `sts`, `apply: 'restart'` (it changes pipelines);
  `physics.stsMaxStages` (link key `stsmax`); `src/setup/compile.ts` and `codec.ts` carry them.
  `tools/random-test` draws them from the option table with no change of its own.

Dispatches per stage: one (two for the shell variant's slabs, as the update has). At
$`\tau = 100`$ per step, Strang: 28 stage dispatches per step plus one copy; at about 1.7 µs per
dependent dispatch (measured on the Ampere GPU), 50 µs a step, which matters only on small grids.

### 4.3 Blocks, one timestep (stage 3)

Per stage, two passes over the leaves:

1. **Assemble** the stage's primitives with ghosts into `W1`/`W2` (`amr/assemble.wgsl`, a variant
   that reads $`Y_0 + D_{j-1}`$; only density, velocity and the internal energy are needed). Ghosts
   at refinement boundaries come out as now: restricted from finer leaves, prolonged from
   coarser ones.
2. **Stage update** (`amr/sts_stage.wgsl`): the diffusive fluxes from the assembled cells, with
   `load_vel` and `face_rim` as in `amr/update.wgsl`; a coarse cell beside finer leaves recomputes
   the $`2^{d-1}`$ fine diffusive fluxes on its face from the fine cells, as the update does for the
   whole flux; then $`D_j`$.

`amr/assemble.wgsl`'s rate (lines ~138 and ~149) moves `diff_speed` to the third channel when STS
is on, as on the grid; `amr/amr_sim.ts` encodes the halves around predict/update and accounts the
memory. The step's own assembly must come again after the leading half (the predictor reads the
diffused state): one extra assembly per step, which the leading half's last stage could fold in.

Re-meshing happens between steps, never inside an STS. Pipelined refinement checks are
untouched.

### 4.4 Blocks with per-block timesteps (stage 3)

Blocks in different bins are at different times except at the boundaries of a cycle, when every
leaf stands at the same time. So **the STS runs at the cycle's boundaries**: half an STS over
$`T/2`$ before the cycle, the cycle's substeps with diffusion off, half an STS over $`T/2`$ after,
with $`T = 2^m\Delta t_\text{min}`$ the cycle's length and $`\tau`$ set by the finest cells'
$`\Delta t_\text{par}`$ anywhere. Then:

- every leaf takes the same stages at the same time, so the refinement matching of 4.3 is all the
  matching there is: no fluxes are carried across bin boundaries in time;
- the bins are assigned from the flow's rate alone (`amr/bins_init.wgsl` reads the rate without
  `diff_speed`), so diffusion no longer forces fine blocks into fast bins;
- the cycle length is decided as now, from the lagged `bins_cap` readback; the encoded $`s`$ is
  decided the same way, on the same cycles, and the clock caps $`\Delta t_\text{min}`$ so that $`s`$
  stages cover $`T/2`$;
- `PA`/`PB` are free at a cycle boundary (the half-step stores are read only within a cycle), so
  the register table of 4.1 holds.

The cost: coarse leaves take as many stages as the finest need. A stage on a coarse leaf is
cheap and the alternative (stages per bin, with fluxes matched in time between bins) is the
hard problem local-timestep STS papers address ([Dellinger et al. 2024][D24]); not here.

The open question is accuracy: a fine block that takes 32 hydro substeps in a cycle receives its
diffusion in two lumps. The splitting error grows as $`T^2`$, and where diffusion and flow
interact on the finest level (a viscous boundary layer, a conduction front behind a shock) that
may be visible. Until the tests of section 7 say otherwise, STS with time bins caps cycles at 4
substeps (`tbins` 2) unless the run asks for more by number.

### 4.5 Resistivity and MHD (stage 4)

The diffusion operator on the field is $`-\nabla\times(\eta\mathbf J)`$ on the faces, by edge
fields, plus the Poynting flux $`\eta\mathbf J\times\mathbf B`$ in the energy and $`\eta J^2`$ in the
internal energy. Per stage on the uniform grid:

1. **Edges** (`mhd/sts_edge.wgsl`): the cell-centered field of the stage state from its faces
   ($`Y_0 + D_{j-1}`$, averaged on load as `mhd/bcell.wgsl` does), $`\eta\mathbf J`$ at every edge from
   the four cells around it (the code of `mhd/emf.wgsl`'s `RESISTIVITY` branch, without the ideal
   EMF), including the line-tied and moving walls' rules (`bc_tied_keep`).
2. **Faces and cells** (`mhd/sts_stage.wgsl`): the face increments from the edges (Stokes, as the
   CT update), the momentum and energy increments of viscosity and conduction from
   `mhd_add_diffusion`'s terms, the Poynting flux through each face, the heats.

$`\nabla\cdot\mathbf B`$: each stage's face increment is a discrete curl, so $`D_j`$ is
divergence-free, and so is any linear combination of them: CT survives RKL2 untouched. The
final face field is $`B_0 + D_s`$ with its compensation updated.

On blocks: the MHD assembly (cells, faces, centered field, edge ghosts), the flux pass writing
boundary fluxes to the register, the edge pass into the edge atlas (each edge from the finest
leaves around it, `mhd/amr_emf.wgsl`'s definer lookup), the update reading fine fluxes and fine
edges at refinement boundaries: four passes per stage, chunked by the flux scratch as now
(`mhd/amr_mhd.ts`). With time bins, as 4.4: at cycle boundaries every leaf is synchronized, so
the blending of a neighbor's ghosts by time (§21, Time bins) is not needed in the stages.

The MHD step today takes viscosity and conduction in both van Leer stages; with STS on, neither
stage has them (`mhd/flux.wgsl`, `mhd/amr_flux.wgsl` compiled without), and `mhd/emf.wgsl`'s
$`\eta\mathbf J`$ is compiled out.

### 4.6 Things that read the diffusive flux

- **Forces on bodies** (`hydro/forces.ts`, `walls_on.wgsl`) take viscosity's part from the wall
  faces' fluxes in the update. Under RKL2 the step's effective wall flux is
  $`\sum_j c_j F(Y_j)`$ with weights from the recursion; it can be accumulated by running the same
  recursion on a per-wall-face register, but that is a register more. Refused with STS in the
  first version.
- **Mirror symmetry** (`mirror_flux`) keeps the viscous normal stress: the stage shader takes the
  same function.
- **Species and the face mass fluxes**: diffusion moves no mass, so nothing changes.
- **Gravity**: the density is untouched by the STS, so the potential and the flux-form work are
  unaffected. Implicit pressure (stage 5): the pressure solve sees the diffused velocity
  of the leading half and the trailing half acts after its correction; the step then is limited
  by the flow alone, the case the cavity measures.
- **Cooling and burning** are substepped inside the hydro step as now.
- **Held steps** ($`\Delta t = 0`$, movie frames and refinement holds): the clock writes
  $`\tau = 0`$ and the STS stages are skipped by the same check that skips the step (the
  coefficients alone would make them exact no-ops, at the cost of their dispatches).
- **The view's timestep field** (`render/field_value.wgsl` line ~147) adds `diff_speed` to the
  rate; with STS it shows the flow's rate, and a second field shows $`\tau`$.

### 4.7 (R, z) runs (stage 5)

The viscous stress on blocks and the grid has the hoop terms (`cyl_tau_phiphi`, the radial
faces' weights, `g_cyl_heat`), and `rates.wgsl` adds a near-axis diffusive rate. All are part of
the operator $`M`$, so the stage shader takes them as the update does. $`M_{\rho e}(Y_0)`$ needs its
fifth channel here (section 3). Whether $`\Delta t_\text{par}`$ near the axis is the true limit is
the open question of section 3; the noise test runs in (R, z) too.

## 5. Positivity

RKL2 keeps every Fourier mode's amplitude in $`(0, 1]`$, but the stage polynomial in the discrete
operator is not a matrix with non-negative entries for $`s > 1`$: near a sharp front (hot gas
beside cold gas 10⁴ times cooler, a current sheet one cell wide) the internal energy and the
temperature can undershoot. [Meyer et al. (2014)][MBA14] and [Vaidya et al. (2017)][V17] report
robust behavior in their tests but do not claim positivity. Explicit diffusion at its limit is
monotone for conduction; STS is not.

What to do, in order:

1. **Measure it** (section 7, the hot-bubble test): the floored cells are counted in the commit
   and shown in the diagnostics (`stsFloored`), so a run says when it happened.
2. **The cap on $`\tau`$** (`physics.stsMaxStages`): undershoots grow with $`s`$; a smaller cap
   shortens the step instead.
3. **The existing floors** in the commit (`pfloor.wgsl`, the dual-energy choice), which keep a
   cell physical at the price of energy conservation in that cell (as they do today, counted).
4. If 1 shows the floors acting in ordinary runs: a per-step fallback in which the clock, seeing
   last step's floored count non-zero (read back with the $`s`$ readback), halves $`\tau`$ for the
   next steps. Not built until a run needs it.

The face density stays the smaller of the two cells' (`diff_rho`), so no cell diffuses faster
than its own $`D`$: $`\Delta t_\text{par}`$'s bound holds per cell as today.

## 6. Cost, estimated

Let $`U`$ be the inviscid update's time, $`U_v \approx 1.7U`$ the viscous one's, $`c`$ a stage's.
Today a step of the flow's length takes $`\tau/0.8`$ explicit steps (the explicit step uses the
diffusive rate at $`C = 0.8`$). With Strang STS it takes $`U + 2s(\tau/2)\,c`$. Taking
$`c \approx 0.7U`$ (a guess: a stage does viscosity's loads and one texture write, without the
Riemann solves; the measurement is part of stage 2):

| $`\tau`$ | explicit steps | stages (Strang) | estimated speed-up |
|---|---|---|---|
| 3 | 3.75 | 6 | 1.2 |
| 10 | 12.5 | 10 | 2.7 |
| 100 | 125 | 28 | 10 |
| 250 | 312 | 44 | 17 |

Break-even near $`\tau \approx 2.5`$, which is why `explicit` stays the default and `auto` (stage
5) switches only above about 3. Conduction alone is cheaper per stage than viscosity (no cross
derivatives), so its speed-ups are larger than this table's.

## 7. Tests and validation

### Unit tests (stage 1): `tests/unit/sts.test.ts` on `src/reference/sts.ts`

- The coefficients: $`R_s(z)`$ evaluated by running the recursion on the scalar problem
  $`y' = \lambda y`$ equals $`a_s + b_s P_s(1 + w_1 z)`$ to $`10^{-12}`$; $`|R_s| \le 1`$ on
  $`[-(s^2+s-2)/4, 0]`$ and $`> 1`$ just beyond it; $`R_s \ge 2/(s^2+s) - 10^{-12}`$ there; for
  $`s = 2, \dots, 64`$. RKL1 likewise with $`(s^2+s)/2`$.
- Order: the 1D heat equation on 256 cells, a Gaussian, fixed $`s = 10`$, $`\tau`$ halved four
  times, against the exact semi-discrete solution (matrix exponential of the 1D Laplacian): the
  error falls by $`\ge 3.6`$ per halving (RKL2) and $`\ge 1.8`$ (RKL1).
- Conservation: the sum of the cells is unchanged to $`10^{-14}`$ (float64).
- Float32: the same run in `Math.fround` arithmetic at $`s = 40`$, state form against increment
  form, on a background energy $`10^3`$ times the diffused part: the increment form's error is at
  least 10 times smaller, and below $`10^{-5}`$ of the diffused part.
- The stage-count formula: the smallest $`s`$ whose bound covers $`\tau`$, for $`\tau`$ from 0.1 to
  1000.

These run in `npm test`, which gates the Pages deploy.

### GPU validation (stages 2-4): a new `sts` test in `src/validation/tests.ts`, and the existing tests with the setting on

The existing criteria must hold with `diffusionIntegrator: 'rkl2'` at the diffusivities they use
today (where $`\tau`$ is small, $`s = 2`$): `viscosity`, `conduction`, `mhd-diffusion`,
`mhd-resistivity`, unchanged pass criteria. And new cases at large $`\tau`$:

| Case | Setup | Pass |
|---|---|---|
| Shear wave, $`\tau \approx 50`$ | 64², $`\rho = p = 1`$, $`\nu = 0.4`$ ($`\tau \approx 131\nu`$ at 64² for this gas), $`t_\text{end} = 0.1`$ (kinetic energy falls by $`e^{-3.2}`$) | decay $`\exp(-2\nu k^2 t)`$ to 1%; energy $`10^{-6}`$; steps taken $`\le 1/20`$ of the explicit run's |
| Spatial convergence | the shear wave at 32², 64², 128² with $`\tau`$ fixed at 50 | error ratio $`\ge 3.5`$ per doubling (the shear wave is an exact solution, so this is the scheme's order) |
| Temporal convergence | 128², $`\tau`$ = 80, 40, 20, 10, against the explicit run at $`\tau \le 1`$ | error slope $`\ge 1.8`$ (Strang); recorded for Lie |
| Damped sound wave | a sound wave with $`\nu`$ and $`\kappa`$, 1D and 2D diagonal, $`\tau \approx 20`$; the exact answer from the $`3\times3`$ linear system $`(\delta\rho, \delta v, \delta T)`$ evolved by its matrix exponential, added to `src/reference/linear.ts` | amplitude and phase to 1% (Strang); the Lie error recorded. This is the test of the splitting: the flow and the diffusion act on the same mode |
| Temperature wave, $`\tau \approx 50`$ | the `conduction` test's wave at constant pressure, $`\kappa`$ raised | rate $`\kappa k^2(\gamma-1)/\gamma`$ to 1%; energy $`10^{-6}`$ |
| Resistive field wave, $`\tau \approx 50`$ (stage 4) | `mhd-resistivity`'s wave, $`\eta`$ raised, 2D and 3D, uniform and blocks | $`\exp(-2\eta k^2 t)`$ to 1%; $`|\nabla\cdot B|\,\Delta x/\max|B| < 10^{-6}`$; energy $`10^{-6}`$; internal energy takes what the field loses to 2% |
| Noise | white noise of 1% in $`\mathbf v`$ and $`T`$ (and $`\mathbf B`$, stage 4), 2D, 3D and (R, z), 500 steps at $`s`$ = `stsMaxStages`, $`\tau`$ at the bound | the perturbation's energy never rises from one step to the next; nothing non-finite. With the bound deliberately exceeded by 10% (a test-only switch), growth is detected: the test can fail |
| Hot bubble | $`T`$ contrast $`10^4`$ at constant pressure, conduction at $`\tau = 100`$ | `stsFloored` = 0 at the default cap; minimum internal energy recorded; energy $`10^{-6}`$. If this fails, section 5 item 4 is built |
| Blocks | the shear wave on an unrefined block grid and refined at a wall (the `viscosity` test's `walls_refined`); Kelvin-Helmholtz with $`\nu`$ and $`\kappa`$ on two levels with per-block timesteps (`timeBinsAlways`) | the existing tolerances: 1% decay, mass $`10^{-6}`$, energy $`10^{-5}`$; every same-level shared face's diffusive flux bit for bit (the flux-determinism check extended to the stage pass) |
| Bins accuracy | the shear wave with refinement and a flow (a shear wave advected across a refinement boundary), cycles of 2, 4, 16 substeps | decay to 1% at cycles of 4; the error at 16 recorded, and the cap of 4.4 lifted only if it is within 2% |
| Explicit unchanged | every existing test with the setting off | same bits as before the change |

### Speed (stage 2, then 3)

On the RTX 3080 (and an A100 on a pod when stage 3 lands), at normal priority as benchmarks are:
the shear wave at 512² and at 128³ with $`\nu`$ set for $`\tau = 10`$ and $`\tau = 100`$, to a fixed
time, explicit against RKL2, best of three. Pass: at least 5 times faster at $`\tau = 100`$ in 2D
and 3D, and no slower than explicit at $`\tau = 3`$. Also recorded: the stage's cost $`c/U`$
(replacing the 0.7 of section 6), the break-even $`\tau`$, and the cavity of `src/validation/liquid.ts`
with implicit pressure at Reynolds number 100, 128² and 512² (stage 5), whose step viscosity
sets today.

## 8. Order of work

1. `src/reference/sts.ts` and its unit tests (coefficients, order, float32 form). Decide here if
   anything in section 3 was misremembered.
2. Uniform grid, hydro: the third rate channel, the clock's cap and table, `hydro/sts*.wgsl`,
   `hydro/sts.ts`, the setting, the shear-wave, temperature-wave, convergence, noise and hot-bubble
   tests. The damped sound wave's reference. Speed measured.
3. Blocks with one timestep; then with time bins at cycle boundaries, and the bins-accuracy test.
4. MHD: viscosity and conduction with a field (they reuse 2-3), then resistivity on the grid and
   on blocks.
5. (R, z) runs, implicit pressure, `auto`, merged half-steps, the view's $`\tau`$ field,
   `docs/numerics.md` §3, §11, §18, §21 and `docs/architecture.md`'s step table, a preset that
   needs it (the thermal instability at 2048², or a conduction front on blocks).

## 9. Open questions

- Is $`0.4\,\Delta x^2/(dD)`$ inside the stable limit of the viscous operator with its cross
  terms, in 3D and near the axis of an (R, z) run? Not derived; the noise test decides.
- How much accuracy does a 16- or 32-substep cycle lose by taking its diffusion in two lumps
  (4.4)? If much, the alternative is STS per substep over the blocks that step, with diffusive
  fluxes matched in time as the update matches its own: much harder.
- Strang or Lie by default: the damped sound wave says what Lie costs; the speed table says what
  Strang costs.
- Is the float32 increment form enough at $`s \approx 40`$ in a hot gas, or does the energy register
  want a compensation like the face field's?
- What a stage really costs against the update, and whether the update's stencil tile pays in
  the stage pass. The estimates of section 6 are guesses until measured.
- Whether positivity needs more than floors and a cap in real runs (section 5).
- What GIZMO's GPU release does with STS in detail (its splitting, its stage counts, how it treats
  positivity) was not studied: the paper's abstract-level description was the prompt, and its
  code is not to be read.

## References

[H26]: https://arxiv.org/abs/2612.17558
[AAG96]: https://doi.org/10.1002/(SICI)1099-0887(199601)12:1%3C31::AID-CNM950%3E3.0.CO;2-5
[MBA12]: https://doi.org/10.1111/j.1365-2966.2012.20744.x
[MBA14]: https://doi.org/10.1016/j.jcp.2013.08.021
[V17]: https://doi.org/10.1093/mnras/stx2176
[VHS90]: https://doi.org/10.1007/BF01386405
[S20]: https://doi.org/10.3847/1538-4365/ab929b
[D24]: https://doi.org/10.23967/eccomas.2024.028

- Hopkins et al. (2026), arXiv:2612.17558: the GPU release of GIZMO, which uses
  super-time-stepping for its parabolic operators (the prompt for this plan; its source not read).
- Alexiades, Amiez & Gremaud (1996), Commun. Numer. Meth. Eng. 12, 31: super-time-stepping.
- Meyer, Balsara & Aslam (2012), MNRAS 422, 2102: second-order super-time-stepping (RKL2's
  first form) for anisotropic conduction.
- Meyer, Balsara & Aslam (2014), J. Comput. Phys. 257, 594: the Runge-Kutta-Legendre methods
  RKL1 and RKL2, their coefficients and stability.
- Vaidya et al. (2017), MNRAS 472, 3147: RKL2 in PLUTO, anisotropic diffusion, its scaling.
- Verwer, Hundsdorfer & Sommeijer (1990), Numer. Math. 57, 157: internal stability of
  Runge-Kutta-Chebyshev recursions.
- Stone et al. (2020), ApJS 249, 4: Athena++, whose `nu_iso`, `kappa_iso` and `eta_ohm` this
  code's diffusion matches.
- Dellinger et al. (2024), ECCOMAS: super-time-stepping with local timesteps (for the
  alternative in 4.4, not used).
