# Plan: sub-cycling the radiation within the hydro step

Status (2026-12-15): not started. Written from the code and `docs/numerics.md` section 24; no
run was made for it, so every cost below is either quoted from the docs or an estimate marked
as one.

## 1. Goal

Spend less GPU time per unit of simulated time on radiation runs, or, for the same time, run
at a larger reduced speed of light $`\hat c`$ and so shrink the errors that come from it (the
supercritical shock of `rad-shock` is 3.2% too cool behind at $`\hat c = c/5`$ and 1.1% at
$`c/2.5`$).

The prompt for this plan is the GPU release of GIZMO ([Hopkins et al. 2026][H26]): explicit M1
transport is sub-cycled up to about 20 times inside one gas step, the parent step being the
least of the other limits and $`20\,C\,\Delta x/\hat c`$, with the neighbor list held fixed
over the sub-cycles; they report gains of 10 to 20 times. Only the published description is
used here. GIZMO's source is GPL and is not to be read for this work.

**The first finding: Shaderous already sub-cycles.** Every hydro step runs `N_r` radiation
sweeps (8 by default, at most 16), and the step is at most `N_r` sweeps of
$`0.5\,\Delta x/(d\hat c)`$ (section 2). So most of what GIZMO reports is already taken, and
what is left is smaller and of a different kind:

1. **Sweeps that are not needed.** The number of sweeps is fixed. Where something other than
   the radiation limits the step (the gas's own Courant condition, gravity, cooling, a source),
   all `N_r` sweeps still run, each over `dt / N_r`, shorter than stability asks. The float64
   reference (`src/reference/radiation.ts`, `step()`) already takes
   $`\lceil dt/\tau_s\rceil`$ sweeps; the GPU does not.
2. **A cap that shortens the hydro step.** Where the radiation limits the step, a cap of 8 or
   16 makes extra hydro steps. That is worth at most about 1.5 times on the uniform grid at the
   measured costs (section 3).
3. **Coarse blocks sweeping at the finest blocks' step.** On the adaptive mesh every leaf
   sweeps `N_r` times over the same `dt / N_r`, which the finest leaves set. A block $`k`$
   levels coarser could take $`2^k`$ times fewer sweeps.
4. **Per-block timesteps with radiation** ([issue 18][I18]), off today. Item 3 is the step
   toward it.

| Stage | Result | Size |
|---|---|---|
| 1 | Measure: the GPU time of a sweep, of its assembly on blocks, of the hydro step and of the advection and commit, on the uniform grid in 1D, 2D and 3D and on blocks; which limit sets the step in each radiation test and preset; the leaves per level of the block tests. Decide which of stages 2 to 4 go on | Small |
| 2 | The number of sweeps from the step, on the GPU: $`n = \lceil dt/\tau_s\rceil`$ up to a cap, the cap raised from 16 to 64; uniform grid and blocks | Medium |
| 3 | Sweeps by level on blocks: a block's sweep as long as its own cells allow, with the coarse side of a refinement face summing the fine side's fluxes over its sweeps | Large |
| 4 | A cheaper sweep, if stage 1 shows where its time goes (the opacity of 13 cells per cell, the temperature's Newton iterations) | Medium, optional |
| 5 | Per-block timesteps with radiation (issue 18): stage 3's schedule driven by the gas's time bins | Large; open |
| 6 | What a person sees: the setting's label and range, docs section 24, the paper | Small |

Stage 2 does not depend on stage 3; stage 4 on neither. Stage 5 needs stage 3.

### Non-goals

- Implicit radiation transport. The point of the reduced speed of light and the per-cell rule
  is to stay explicit; an implicit solve is another plan.
- A second-order-in-time sweep ([He, Wibking & Krumholz 2024][He2024]). Section 24 says the
  first-order sweep is not what limits the tests; `radiation-opaque-edges.md` section 2.3 names
  a second stage as the likely cure for one instability. Neither is taken up here; section 6
  says where sub-cycling touches it.
- Moving the advection, the compression work or the gas's response into the sub-cycles
  (section 5).
- Changing the per-cell rule for $`r`$, the face flux or the exchange.
- Curvilinear coordinates, more groups, sources that shine (section 24's "Not yet" list).

## 2. What there is

### The step and its sweeps

Uniform grid (`src/sim.ts`, about line 4175; `src/radiation/passes.ts`):

```
rates, clock        the step; the radiation's push adds (4/9) min(1, tau_c) E / rho to c_s^2
                    (radiation/rate_on.wgsl), and dt <= N_r * 0.5 dx / (d chat) (hydro/clock.wgsl)
predict, update     the update records the face mass fluxes
radiation/advect    E/rho and F/rho carried with those fluxes, plus v . P; each cell's change times r
gravity, correct
radiation/sweep     N_r times, each over clock.dt / N_r: transport, then the local exchange
radiation/commit    the gas's side of the sweeps into the state
radiation/escape    one workgroup: the energy that left the box this step
```

Blocks (`src/amr/amr_sim.ts`, about lines 3308 and 3416; `src/amr/radiation.ts`): the same, with
`amr/rad_assemble` before the advection and before every sweep (radiation and
$`\kappa_R\rho`$ of every leaf with two layers of ghosts), so 2 `N_r` passes for the sweeps; the
radiation limit is folded into each cell's rate with its own $`\Delta x`$
(`amr/assemble.wgsl`, line 167), so the finest leaves set the step; per-block time bins are off
with radiation (`amr_sim.ts` line 3669, `!this.rad`).

The count: `radSweeps` in `SimConfig` (default 8, `src/sim.ts` line 944), clamped to 1 to
`MAX_RAD_SWEEPS = 16` (`src/radiation/radiation.ts`), the setting `physics.radSweeps` (link key
`rsweeps`, applied live; `src/setup/options.ts` line 518). It reaches the shaders as
`P.rad2.x`; the sweep's Courant number `RAD_CFL = 0.5` as `P.rad2.y`. The sweep's step is
`clock.dt / P.rad2.x` (`radiation/sweep.wgsl` line 63, `amr/rad_sweep.wgsl`): the same for every
cell and every sweep. The TypeScript encoders flip the parity of `R` and `G` once per encoded
sweep, so the count is fixed when the step is encoded. The CPU never knows `dt` when it encodes
(the clock is on the GPU and the run keeps batches in flight).

### How the step includes the radiation

- **Streaming.** $`\Delta t \le N_r \cdot 0.5\,\Delta x/(d\,\hat c)`$, with $`\hat c`$, not
  $`r c`$: `hydro/clock.wgsl` line 90 on the uniform grid, the cell's rate on blocks.
- **Diffusion in opaque cells.** It is not a separate limit. The per-cell rule
  $`r = \min(1, (\hat c/c)\max(1, \tau_c/\tau_0))`$, $`\tau_0 = 2.5/3`$, is built so that a
  cell's explicit diffusion rate $`2.5\,d\,D/\Delta x`$, $`D = rc/(3\kappa_R\rho)`$, never
  exceeds the streaming rate $`d\,\hat c`$: with $`r = (\hat c/c)\tau_c/\tau_0`$ the two are
  equal, and where $`r`$ is capped at 1 the diffusion rate is lower still. So one sweep step
  $`\tau_s = 0.5\,\Delta x/(d\hat c)`$ covers every cell (`TAU_0` in
  `src/radiation/radiation.ts` has the derivation).
- **The radiation's push** on the gas, $`\tfrac49\min(1,\tau_c)E/\rho`$ added to $`c_s^2`$
  (`radiation/rate_on.wgsl`, `amr/rad_rate_on.wgsl`), from $`E`$ as the step starts.
- `radLocalC = false` gives a uniform $`r = \hat c/c`$ and the same step.

### What the sweeps see of the gas

Within a hydro step the sweeps run after the update and the gravity correction, on the gas as
the step left it:

- **Frozen:** the density, the momentum the update made, the mesh, the solids.
- **Evolving, sweep by sweep:** the gas's internal energy and the momentum the radiation has
  given it, in `G = (rho e, momentum gained)`. The first sweep reads $`\rho e`$ from the state
  (`SW.first`), later ones from `G`. The temperature, and so both opacities and $`r`$, follow
  `G`'s internal energy: on the uniform grid `rad_load` recomputes them for each of the 13
  cells of the stencil; on blocks the assembly writes $`\kappa_R\rho`$ to `RK` before each
  sweep.
- **The work term** $`r\,\mathbf v\cdot\Delta(\rho\mathbf v)`$ comes off $`E`$ in each sweep
  at the velocity half way through that sweep's kick, so summed over the sweeps it is the
  kinetic energy the commit adds.
- **Once per hydro step, outside the sweeps:** the advection with the gas
  ($`r\nabla\cdot(\mathbf vE)`$, $`r\nabla\cdot(\mathbf v\cdot\mathsf P)`$ and the same for
  $`\mathbf F`$, `radiation/advect.wgsl`), the commit (`radiation/commit.wgsl`: internal
  energy, kinetic energy, the dual-energy synchronization), and the luminosity count.

The exchange (`radiation/exchange.wgsl`) is implicit per cell over the sweep's own step: the
flux by $`1/(1+\theta_F)`$, the temperature by backward Euler with Newton (12 iterations, two
equation-of-state calls each), and $`E_\text{gas} + E/r`$ kept exactly by giving the root's
rounding to the larger of the two energies.

### What a sweep costs

The one measurement in the docs (section 24, RTX 3080, 3D $`128^3`$): 2.1 ms a step without
radiation, 6.6 ms with 8 sweeps. So 8 sweeps with the advection, commit and escape cost 4.5 ms,
at most 0.56 ms a sweep, about 0.27 of a hydro step ($`S/H \approx 0.27`$). The same paragraph
says that at $`\hat c`$ about 15 times the gas's signal speed a unit of simulated time costs
4.2 times what the gas alone does; I could not reconstruct 4.2 from the other numbers without
knowing which signal speed was meant, and stage 1 measures it again.

From the shaders, per cell and sweep, on the uniform grid in 3D: 13 calls of `rad_load`, each
two or three texture loads (`R`, `U1`, and `U2` or `G`), one equation-of-state temperature and
one Rosseland opacity; six face fluxes (each with two Eddington rows and two square roots);
then one exchange with up to 24 equation-of-state evaluations. The hydro step has more passes
(rates, clock, predict, update, gravity, correct), but each pass is cheaper per cell. On blocks
each sweep is two passes, and a coarse cell beside finer blocks computes their 4 fine fluxes
per face (`fine_flux`). Nothing in the repository gives the 1D or 2D ratio, or the assembly's
share on blocks.

### Accuracy, as section 24 has measured it

- The supercritical shock of `rad-shock` at $`\hat c = c/5`$ is the same with 4, 8 and 16
  sweeps a step and with the sweep's step halved (shock position 0.9612 to 0.9617, density
  behind 1.0252 to 1.0255, temperature 0.9676 to 0.9680). 16 sweeps took 2 710 hydro steps,
  8 took 5 419. The error is the reduced speed in the precursor, not the step.
- The pulse of `rad-advect` narrows by 3.4% at the default Courant number and 2.0% at half,
  first order in the hydro step and the same whatever the sweeps' number. The cause is the
  radiation's pressure, which the Riemann solver does not see.
- `rad-linear-wave` converges at 1.5 to 1.9 in $`T`$, $`E`$, $`F`$: the sweep is first order
  in time.

## 3. What sub-cycling can buy

Let $`H`$ be the GPU time of a hydro step without its radiation, $`A`$ that of the advection,
commit and escape, $`S`$ that of a sweep (with its assembly on blocks), $`\tau_s`$ the sweep's
step and $`\Delta t_h`$ the step every other limit allows. The time per unit of simulated time is

```math
\frac{H + A + n S}{\min(\Delta t_h,\ N\tau_s)},\qquad n = N \text{ today},\quad
n = \lceil \min(\Delta t_h, N\tau_s)/\tau_s\rceil \text{ after stage 2.}
```

**Where the radiation sets the step** ($`\Delta t_h > N\tau_s`$) this is $`(H + A)/(N\tau_s) + S/\tau_s`$:
the hydro is spread over $`N`$ sweeps and the sweeps' own cost is the floor. With
$`S = 0.27H`$ and $`A`$ left out, against `N_r = 8`: 1.19 times at 16, 1.31 at 32, 1.38 at 64,
1.46 at most. That is the whole of the GIZMO-style gain still on the table on the uniform grid;
against no sub-cycling at all ($`N = 1`$) the present 8 already gives 3.2 times. (GIZMO's 10 to
20 times are against no sub-cycling, and presumably come from a gas step far more costly than a
radiation update; I have not looked at their timings beyond the summary.)

**Where something else sets the step** ($`\Delta t_h < N\tau_s`$) the gain is in the sweeps not
taken: $`(H + A + NS)/(H + A + nS)`$. In `rad-advect` ($`\hat c = 1`$, 2D, gas speed 1 and a
sound speed about 1) the gas's step is about $`0.2\Delta x`$ and $`\tau_s = 0.25\Delta x`$, so
one sweep would do where 8 run, two after rounding to the cap's parity: about 2 times faster at
$`S/H = 0.27`$ (an estimate from the test's parameters and the 3D cost ratio, not a measurement). Runs with gravity, cooling or a fast flow anywhere will be in this case some
of the time.

**On blocks**, sweeps by level (stage 3) scale the sweeps' cost by

```math
\frac{\sum_l C_l\, \max\!\big(1,\ n_L/2^{L-l}\big)}{\sum_l C_l\, n_L},
```

$`C_l`$ the cells of leaves at level $`l`$, $`L`$ the finest. With equal cells on three levels
that is 0.58; with a tenth of the cells on the finest of three levels, a tenth on the middle one
and the rest on the coarsest, 0.35. Stage 1 reads
$`C_l`$ off the block tests' meshes.

**Raising $`\hat c`$.** The sweeps' cost per unit time grows as $`\hat c`$; sub-cycling changes
only the constant. At a fixed budget, stage 2 lets $`\hat c`$ rise by the factor it saves (up to
about 1.4 where the radiation limits, on the uniform grid), from $`c/5`$ to about $`c/3.5`$ in
`rad-shock`, between the 3.2% and 1.1% errors. Stage 3 on a mesh with most of its cells coarse
could give a factor of 2 or 3. Neither halves the precursor's error for free.

## 4. Stage 1: measure

Nothing changes in the code that runs a simulation; the tools exist.

1. **Per-pipeline GPU time** with `src/gpu/timing.ts` (the `profile` tool of the page and the
   MCP server): the sweep, the assembly, the advection, the commit, the escape, and everything
   else, per step. On an idle machine, at normal priority (a benchmark), on the RTX 3080 and the
   M4 Pro:
   - uniform grid: `rad-equilibrium`'s box scaled up, at $`512^2`$ and $`2048^2`$ in 2D,
     $`128^3`$ and $`256^3`$ in 3D, 4096 cells in 1D; an ideal gas and the hydrogen and helium
     equation of state (whose temperature is costlier);
   - blocks: the meshes of `rad-blocks-star` and `rad-blocks-cooling-sphere`, with the leaves per
     level counted.
   The splitting into timed passes costs a little; the untimed step time is also recorded and
   compared.
2. **Which limit sets the step**, step by step, in every radiation test of section 24 and in the
   presets `radiation-shadow` and `radiating-sphere`: the clock's `dt` against
   $`N_r\tau_s`$, read back from the clock at each readout. The share of steps where the
   radiation binds, and the mean of $`\lceil dt/\tau_s\rceil`$ where it does not.
3. **The zero-workgroup indirect dispatch.** Stage 2 encodes the cap's worth of sweeps and lets
   the GPU skip the ones not needed. Time 64 indirect dispatches of zero workgroups in one pass
   (the memory of dependent-dispatch overhead says about 1.7 µs each on the Ampere card).

**Decision.** Stage 2 goes on if the measured $`S/H`$ and the share of steps not limited by the
radiation predict, by section 3's formula, at least 1.2 times on some test or preset, or if the
cap's gain is at least 1.2. Stage 3 goes on if the block meshes' $`C_l`$ predict at least 1.5
times on the sweeps. Stage 4 goes on if one part of the sweep (the 13 opacities, the Newton
loop) is half of it or more.

## 5. Design

### What goes in the sub-cycle

As now: the transport and the exchange, together, every sweep. The exchange is what makes the
sweeps stable in opaque gas (the flux's damping $`1/(1+\theta_F)`$) and what keeps
$`E = aT^4`$ there; separated from the transport, an opaque cell would carry a large flux
through a sweep with no damping.

Once per hydro step, as now: the advection with the gas and its compression work, the commit,
the escape count, the push in the timestep. The advection's Courant number is the gas's, which
the hydro step bounds whatever the sweeps do; moving it into the sweeps would mean a gas velocity
field per sweep and buys nothing measured (section 24: the advection's errors are the hydro
step's, not the sweeps').

### What the sub-cycles see of the gas

Frozen at the end of the update and correction, with the internal energy and the momentum the
sweeps give it evolving in `G`, exactly as now. Interpolating the gas in time between the start
and the end of the step would need the start state kept through the step and buys nothing the
tests show: `rad-shock` is unchanged from 4 to 16 sweeps a step. The step's length relative to
the sweeps grows under stage 2 only where the radiation binds and the cap is raised, and there
the hydro step is still bounded by the gas's own Courant condition, so the gas moves under a
cell in it whatever the number of sweeps.

What does grow with a longer hydro step is the split between the radiation's force (a kick at
the step's end, summed over the sweeps) and the Riemann solver that does not see the radiation's
pressure (`rad-advect`'s narrowing, first order in the hydro step). In runs where the radiation
binds, a larger cap lengthens the hydro step toward the gas's own limit, so this error grows
toward what a radiation-free step length gives. Section 7 measures it.

### Energy

Each sweep keeps $`E_\text{gas} + E/r`$ exactly in a cell (the exchange) and $`E`$ between
cells of the same $`r`$ (the gathered fluxes). Neither depends on the number of sweeps or on
their length, so stage 2 changes nothing here. The commit adds the kinetic energy of `G`'s
momentum; the work term, summed over the sweeps, matches it whatever $`n`$ is, as long as every
cell sees the same $`n`$ (it does: $`n`$ comes from the global step). In stage 3 a coarse cell
takes fewer, longer sweeps; its own exchange and work term stay exact, and the coarse-fine
faces need the register below.

### Stage 2: the count from the step

- **The count.** The clock pass (`hydro/clock.wgsl`, and on blocks the pass that turns the
  reduced rates into `dt`) also computes $`n = \lceil dt/\tau_s\rceil`$, $`\tau_s`$ the sweep
  step of the finest cells, at most the cap $`N`$ and at least 1, and rounds it up to the parity
  of $`N`$. It writes $`n`$ beside the clock (a field at the end of `Clock` in
  `hydro/common.wgsl`, or the arguments buffer below) and the indirect arguments of the cap's
  sweeps: the full grid for sweep $`k < n`$, zero workgroups after.
- **Parity.** The encoders flip `R` and `G` once per encoded sweep. A skipped sweep writes
  nothing, so after $`N`$ encoded sweeps the radiation is where the encoders think it is only if
  $`N - n`$ is even: hence the rounding, at the cost of at most one extra, shorter sweep.
- **The sweep's step** becomes `clock.dt / n` in `radiation/sweep.wgsl` and
  `amr/rad_sweep.wgsl` (today `clock.dt / P.rad2.x`).
- **The step limit** stays $`\Delta t \le N\tau_s`$ with $`N`$ the cap.
- **On blocks** the assembly before each sweep is skipped with its sweep: both take the same
  arguments. The leaf count is on the GPU already (`amr/bins_args.wgsl` sizes passes there;
  `amr/gravity/gate.wgsl` gates passes the same way).
- **The setting.** `radSweeps` becomes the most sweeps a step, `MAX_RAD_SWEEPS` goes from 16 to
  64, and the default is chosen from stage 1 (16 or 32 likely). The label and tip change from
  "Radiation sweeps per step" to "Most radiation sweeps per step". Old links with `rsweeps=8`
  keep meaning 8 at most.
- **A floor, if needed.** If section 7 finds a result that sweeps at their Courant limit make
  worse than the shorter sweeps of today, a second setting gives the sweep's Courant number a
  target below 0.5. It is not built unless needed.

Files: `src/radiation/radiation.ts` (`MAX_RAD_SWEEPS`, `packRadiation`), `src/radiation/passes.ts`
(the arguments buffer, `encodeSweeps` with `dispatchWorkgroupsIndirect`), `src/amr/radiation.ts`
(the same), `src/hydro/clock.wgsl` and the block clock, `src/hydro/common.wgsl` (`Clock`),
`src/radiation/sweep.wgsl`, `src/amr/rad_sweep.wgsl`, `src/setup/options.ts`, `src/sim.ts`
(default), `docs/numerics.md` section 24.

### Stage 3: sweeps by level on blocks

Each leaf sweeps at its own level's step $`\tau_l = 0.5\,\Delta x_l/(d\hat c)`$. Within one hydro
step the finest level $`L`$ takes $`n_L`$ sweeps (stage 2's count) and level $`l`$ takes
$`n_l = \max(1, n_L/2^{L-l})`$ ($`n_L`$ rounded up to a power of two, or to a multiple of
$`2^{L-l_\text{min}}`$ for the levels that sweep more than once). A level-$`l`$ sweep ends on
fine sub-step $`j`$ when $`j`$ is a multiple of $`n_L/n_l`$.

**Order within a sub-step:** finest first. Every level whose sweep ends on sub-step $`j`$ sweeps
then, from the finest to the coarsest, one assembly and one sweep per level, over that level's
leaves (a list per level, built once a hydro step as the time bins build theirs,
`amr/bins_lists.wgsl`).

**Refinement faces.** The mesh is 2:1, so across a face the fine side sweeps twice for each
coarse sweep, or both sweep once when both have $`n_l = 1`$. Today a coarse cell computes the
fine fluxes itself (`fine_flux` in `amr/rad_sweep.wgsl`), from the fine cells at the same time.
With sub-cycling the fine cells it would need are those at the start of each fine sweep, and the
ping-pong textures no longer hold the first of them by the time the coarse cell sweeps. So:

- **A flux register.** A fine cell on a face shared with a coarser leaf adds its face flux times
  its sweep's step to a register entry for that face (written by the fine cell that owns it, no
  atomics; zeroed by the coarse sweep that reads it). The coarse cell takes, through that face,
  the mean of its fine entries in place of its own flux times its step. What leaves one level
  enters the other: conservation as [Berger & Colella (1989)][Berger1989]'s refluxing gives it,
  but in one pass because the coarse cell sweeps last. Memory: six faces of $`16^2`$ cells of
  four floats, 24.6 kB a block in 3D, beside the 59 kB of face mass fluxes the advection already
  keeps.
- **The fine side's ghosts** from a coarse neighbor are the coarse cell as it was at the start
  of its sweep (it has not swept yet when the fine cells do): a lag of at most one coarse sweep,
  first order in time as the sweep is.
- **The alternative**, as the gas's time bins do it (section 18: the slower block takes the
  faster side's fluxes recomputed from stored states at its start and midpoint), needs the fine
  states at both times kept, a third texture of `R` for the fine blocks. The register is
  smaller and simpler; the alternative keeps the "nothing stored" rule of the gathered fluxes.
  To decide in this stage, from the code it takes.
- **$`r`$ differs** across a refinement face already (each cell's $`\tau_c`$ is its own); the
  register changes nothing about which of $`E`$ and $`E/r`$ is conserved there.

**Leaves not sweeping** on a sub-step keep `R` and `G` in the parity the next reader expects.
Either they copy through (a cheap pass, cost measured in stage 1's terms), or each block carries
a parity bit and the passes read and write by it. The copy is simpler and starts this stage; the
parity bit only if the copy shows in the time.

**The step limit** stays the finest leaves' $`N\tau_L`$; stage 3 changes the cost of the steps,
not their length.

**Re-meshing** happens between hydro steps, so the register is empty and the lists are rebuilt.
Nothing in `amr/rad_regrid.wgsl` changes.

Files: `src/amr/radiation.ts` (the schedule, the register, the per-level lists),
`src/amr/rad_sweep.wgsl` (the step from the level, the register in and out),
`src/amr/rad_assemble.wgsl` (per-level lists), a list pass in the manner of
`amr/bins_lists.wgsl`, `src/amr/amr_sim.ts` (memory per block, line 900), `docs/numerics.md`
section 24 ("On the adaptive mesh").

### Stage 4: a cheaper sweep (optional)

Candidates, each to be timed against stage 1's numbers before it is kept:

- On the uniform grid, `rad_load` computes the temperature and Rosseland opacity of each of the
  13 stencil cells for every cell. One pass a sweep writing $`\kappa_R\rho`$ (as the blocks'
  `RK`) computes each once; it costs a pass and a texture.
- The temperature's Newton loop runs a fixed 12 iterations (`rad_temperature`): an exit once the
  step falls under float32's rounding, if the loop is a large share.
- `R` and `G` as half floats are not a candidate: `rad-f32` holds $`E = aT^4`$ to $`10^{-6}`$
  at $`\tau_c = 10^{10}`$ only in float32.

### Stage 5: per-block timesteps (open)

With stage 3 the radiation already has a schedule by block. Where the radiation sets the step
everywhere, a block's time bin and its level coincide (both go as $`\Delta x`$), so the gas's
time bins (section 18) and stage 3's levels would be the same schedule. The open part is
everything the bins do that the radiation then has to follow: the commit of `G` at each block's
own step end, the advection per block with the bins' face mass fluxes, the push in each block's
rate, and the luminosity count summed over the blocks' own steps. To be written as its own plan
when stage 3 is done, with [issue 18][I18] and `plans/radiation-light-curves.md` section 2.4,
which wants it for tidal disruptions.

## 6. Accuracy: does sub-cycling change it?

**Stage 2 where the radiation binds:** the sweeps are as before (same $`\tau_s`$), only fewer
hydro steps. What changes is the length of the hydro step relative to the gas's own limit:
`rad-shock` says that does not matter for the precursor; `rad-advect`'s narrowing is first order
in the hydro step and could grow up to what the gas's own step gives.

**Stage 2 where the radiation does not bind:** the sweeps get longer, up to their Courant
limit, where today they run at a fraction of it. For a first-order sweep the error in time is
proportional to the sweep's step, so a result that is time-resolved by the sweeps today
(a fast transient in gas whose step the hydro sets) gets that much less accurate. And every
sweep now runs at the stability limit. `radiation-opaque-edges.md` found instabilities that
show at the limit and not below it: nearly transparent gas (0.001 to 0.01 optical depths a cell)
grows noise at a Courant number of 0.5 and not at 0.25 (its section 2.3, reference only), and
sharp opaque edges (its section 2.1). The reference already runs at the limit
($`\lceil dt/\tau_s\rceil`$ sweeps), so its scans of 1008 layouts already describe the stage 2
GPU; the GPU tests and presets, with 8 fixed sweeps, may not have reached the limit. Section 7
checks.

**Stage 3:** a coarse cell's sweep is $`2^{L-l}`$ times longer, still at the coarse cell's
Courant limit; its time error is as large as a cell of its size on a uniform grid has. Its fine
neighbors see it lagged by up to one coarse sweep. Both are first order in time, the order of
the scheme.

## 7. Tests

All in `src/validation/radiation.ts` and `src/validation/waves.ts` unless said; the float64
reference in `tests/unit/radiation.test.ts`. GPU suites on a static build on another port
(`PW_PORT`), not the shared dev server.

### Stage 2

The section 24 tests pass with their criteria as written, and each is run twice, with the cap
at 8 (the old count wherever the radiation binds) and at the new default:

| Test | Pass |
|---|---|
| `rad-equilibrium` | Temperature to $`10^{-4}`$, energy to $`10^{-5}`$ (as now) |
| `rad-f32` | $`E/aT^4 - 1 < 10^{-5}`$ over the same number of sweeps as now ($`10^4`$), energy as now |
| `rad-streaming` | Speed $`\hat c`$ to 0.1% |
| `rad-diffusion` | Spreading at $`c/(3\kappa\rho)`$ to 1% at $`\tau_c = 1`$, 100, $`10^4`$ |
| `rad-advect` | Centroid to 1% of the box, width to 10% (as now); and the width ratio within 0.5% of the fixed-count run's. Sweeps per step read back: 1 or 2, not 8 |
| `rad-shock` | Sub 1%, super at $`c`$ 1%, at $`c/5`$ 5%, at $`c/2.5`$ 2% (as now); and the shock position, density and temperature behind within 0.1% of the fixed-8 run's (section 24 found 0.05% between 4, 8 and 16). Hydro steps fewer by the cap's ratio |
| `rad-marshak` | GPU against the reference to $`2\times10^{-3}`$ of the incident energy (the reference already takes $`\lceil dt/\tau_s\rceil`$ sweeps) |
| `rad-cooling-sphere` | Luminosity steady to 2% over 30 steps, the same at $`\hat c`$ and $`2\hat c`$ to 5% |
| `rad-shadow` | 6% of the beam in the shadow, within 1% of the fixed-count run |
| `rad-linear-wave` | Errors at 128 cells at most $`5.5\times10^{-4}`$ of the amplitude; fitted orders within 0.1 of today's |
| `rad-shock-profile` | Mean temperature errors at 512 cells within 0.35% and 0.44% (gas, radiation); spike peak at 0.987 ± 0.005 |
| `rad-star`, `rad-mhd`, `rad-implicit`, `rad-hhe-equilibrium`, `rad-off`, `rad-restart` and the `rad-blocks-*` tests | As written; the restarts bit for bit |

New:

- **`rad-sweep-count`.** Two runs, one where the gas sets the step (`rad-advect`'s) and one where
  the radiation does (`rad-shock` supercritical): the count the GPU took each step, read back with
  the clock, equals $`\lceil \min(dt, N\tau_s)/\tau_s\rceil`$ rounded to the cap's parity, in
  every step looked at; $`E_\text{gas} + E/r`$ drifts no more than in the fixed-count run.
- **At the limit.** The presets `radiation-shadow` and `radiating-sphere` (and its opaque
  variant at absorption 5000 from `radiation-opaque-edges.md` section 4) to their end: finite
  everywhere, escaped light and radiation left on the grid within 2% of the fixed-count runs.
  The slab of that plan's section 2.1 with a uniform $`r`$: departure of $`E`$ under
  $`10^{-4}`$ at step 800, as with fixed sweeps.
- **Timing** (normal priority, benchmark): GPU time per unit of simulated time at $`128^3`$ and
  $`512^2`$ for `rad-shock`-like and `rad-advect`-like setups, caps 8, 16, 32, 64, against
  today. Pass: within 20% of what section 3's formula predicts from stage 1's measured costs.

### Stage 3

| Test | Pass |
|---|---|
| `rad-blocks-diffusion` | Energy to $`10^{-4}`$, centroid to 0.002 of the box, widths to 2% of the fine uniform grid (as now) |
| `rad-flux-match` | Energy kept to $`10^{-6}`$ at every stage, speed $`\hat c`$ to 2% (as now): the register's test |
| `rad-blocks-advect` | Centroid to $`10^{-4}`$ of the box, width to 2%, $`E_\text{gas} + E/r`$ to $`10^{-5}`$ |
| `rad-blocks-cooling-sphere` | Luminosity on coarse blocks within 1% of the fine uniform grid's (today $`10^{-5}`$: the coarse blocks now take longer sweeps; the tighter number is kept if it holds) and steady to 2% |
| `rad-blocks-star` | Central density, rms speed and energy as written |
| `rad-blocks-refine`, `rad-blocks-restart` | As written; restart bit for bit |

New: **`rad-blocks-levels`**, a plane pulse with $`F = cE`$ streaming through three levels
(coarse, fine, finer and out), sweep counts 1, 2 and 4 a step: energy kept to $`10^{-6}`$ at
every stage, speed $`\hat c`$ to $`2\times10^{-3}`$, the profile within 1% of the uniform finest
grid's once back on the coarse level; and the count of cell-sweeps a step equal to
$`\sum_l C_l n_l`$. Timing: `rad-blocks-star`'s mesh, GPU time per unit time against stage 2
alone, within 20% of the prediction from its $`C_l`$.

### Reference

`tests/unit/radiation.test.ts`: the 1D reference with a two-level mesh (coarse sweeps half as
often, the register at the face) against the same at one level, energy to rounding; the
opaque-edge layouts rerun with the coarse side at its own step, unstable count no larger than
at one step.

## 8. Open questions

- Whether the copy-through of leaves not sweeping (stage 3) eats the saving on meshes of many
  levels with few fine cells; the per-block parity bit is the fallback.
- What the default cap should be. Larger caps lengthen the hydro step where the radiation binds;
  `rad-advect`'s narrowing and the push's lag (the radiation's force reaches the gas once a
  step) are the costs to weigh.
- Whether the sweep's Courant number should be lower than 0.5 by default once every sweep runs
  at it (`radiation-opaque-edges.md` section 2.3: 0.25 removes the transparent-gas growth). That
  halves the saving where the radiation binds and does not change it where it does not.
- The measured $`S/H`$ in 1D and 2D, on Apple and on the Ampere card, and the assembly's share
  on blocks: unknown until stage 1.
- The docs' "4.2 times at $`\hat c`$ 15 times the signal speed": which signal speed, and whether
  it still holds.
- Whether GIZMO's 10 to 20 times would mean anything for a grid code whose gas step is only four
  times a sweep. I think not, and stage 1 will say.

## References

[H26]: https://arxiv.org/abs/2612.17558
[I18]: https://github.com/guillochon/shaderous/issues/18
[He2024]: https://arxiv.org/abs/2404.08247
[Skinner2019]: https://arxiv.org/abs/1806.07390
[Berger1984]: https://doi.org/10.1016/0021-9991(84)90073-1
[Berger1989]: https://doi.org/10.1016/0021-9991(89)90035-1
[Springel2005]: https://doi.org/10.1111/j.1365-2966.2005.09655.x

- Hopkins et al. (2026), arXiv:2612.17558: GIZMO on GPUs; M1 transport sub-cycled within the gas
  step. Only its published description is used; its source is GPL and is not to be read.
- Skinner et al. (2019): the comoving M1 scheme and the $`1/\tau`$ scaling of the dissipation.
- He, Wibking & Krumholz (2024): a two-stage time integration of M1.
- Berger & Oliger (1984); Berger & Colella (1989): sub-cycled refinement levels and refluxing at
  their faces.
- Springel (2005): power-of-two time bins (docs/numerics.md section 18).
- `docs/numerics.md` sections 3, 18 and 24; `plans/radiation-opaque-edges.md`;
  `plans/radiation-light-curves.md`; [issue 18][I18].
