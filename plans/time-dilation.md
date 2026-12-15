# Plan: time dilation for problems that span many scales

Status (2026-12-15): not started. Nothing in this plan exists in the code yet. Written after
the GIZMO GPU release paper ([Hopkins et al. 2026][H26]) cited the method, from the method's
own paper ([Hopkins & Most 2025][HM25], section 1 below). No GIZMO source was read; GIZMO is
GPL, and nothing here should come from it.

Goal: let a region that is in a statistically steady state, such as the inner part of an
accretion flow, advance more slowly along the run's clock than the gas around it, by a factor
that varies smoothly in space, so that the timestep of the whole run is no longer set by its
smallest, fastest cells. A run then reaches the steady state of an accretion flow that spans
several decades in radius in far fewer steps, with the accretion rate and the radial profiles
of the undilated run, and with no seam where the factor changes.

What it is not: a way to follow a transient faster. Wherever the factor is below one, the gas
there evolves slower than physics says it should. Only steady (or time-averaged) answers in
those regions are right.

## 1. The method as published

[Hopkins & Most (2025)][HM25] ("Time-dilation methods for extreme multiscale timestepping
problems", OJAp 9, 2026). What follows is a summary in my words, with their equation numbers.

**The change to the equations (their §2.1, Eqs. 1-2).** Every element's time derivative is
divided by a dimensionless factor $`a(\mathbf{x}, t)`$ with $`0 < a \le 1`$:
$`\tfrac{1}{a}\,\mathrm{D}U/\mathrm{D}t = F(U, \dots)`$. Steady solutions ($`\mathrm{D}U/\mathrm{D}t = 0`$)
are unchanged by construction; anything that changes in time where $`a < 1`$ changes
$`1/a`$ times slower than it should.

**On a timeline (§2.2, Eq. 3).** An element still takes its ordinary CFL-limited step
$`[\Delta t]_0`$ in its own frame, but that step advances the global clock by
$`[\Delta t]_0 / a`$. Seen from the global clock, a region with small $`a`$ takes long steps.

**Conservative form (§2.4, Eqs. 10-11).** For $`\partial_t U + \nabla\cdot F = S`$ the dilated
equation is $`\partial_t U = -a\nabla\cdot F + aS`$, which they rewrite as
$`\partial_t U + \nabla\cdot(aF) = aS + F\cdot\nabla a`$. Two choices follow, and they say
which is right: keeping the extra term $`F\cdot\nabla a`$ gives the right steady state;
dropping it (fluxes $`aF`$ at faces, exactly conservative in the ordinary sense) gives a wrong
one, for example hydrostatic balance with $`P \propto 1/a`$ (§2.4.2). So what is conserved is
not the ordinary total. A sink then measures $`a\dot M`$ rather than $`\dot M`$, and they add
$`\Delta m / a`$ to a sink's mass per parcel accreted (§2.4.1).

**Gravity (§2.4.3).** The acceleration of an element is multiplied by its $`a`$. Pairwise
momentum is then not conserved where two elements have different $`a`$; restoring it would
change the force law.

**Rules for $`a`$ (§2.3, Eqs. 4-9).** $`0 < a \le 1`$; $`a \to 1`$ away from the special
region; smooth in space and time, $`|\nabla\ln a| \ll 1/\Delta x`$ and
$`|\partial_t\ln a| \ll 1/\Delta t`$; the dilated region must be able to reach its local steady
state within the time it is given; $`a`$ must not depend on the local evolved variables (so the
equations keep their character); and the ordering of timescales must survive, a region that
was faster than another must still take more steps than it (Eq. 9).

**Timesteps (§2.5, Eqs. 12-14).** Neighbors are woken as in any individual-timestep code
($`\Delta t_j < f_w (a_j/a_i)\Delta t_i`$, $`f_w \approx 2`$ to 4), plus two limits that keep
$`a`$ smooth over a step: $`\Delta t \le C a/|\partial_t a|`$ and
$`\Delta t \le C a / (v_\text{sig}|\nabla a|)`$. They report these are usually redundant with
the Courant limit.

**Splittings (§2.6).** Dilate only the fast part of a split state (Eqs. 15-17); dilate about
moving centers, $`a(\mathbf{x} - \mathbf{x}_i)`$, which contains the slow-down of hard binaries
of [Mikkola & Aarseth (1996)][MA96]; or give each operator-split physics its own factor
(Eq. 18), of which the reduced speed of light, $`a = \hat c / c`$ for the radiation alone, is
one case.

**Choosing $`a`$ (§2.7, §4.1).** Examples, not one prescription: $`a = \min[(r/r_B)^{1/2}, 1]`$
and $`\min[r/r_B, 1]`$ (Bondi), $`a = 1/(1 + (r_0/r)^{\zeta})`$ with $`\zeta`$ between about
1/3 and 1 and $`r_0`$ where the steps become prohibitive. With several centers, the smallest of
their factors. Results are insensitive to the form at the factor-of-two level when the rules
hold. Their advice: start gentle, and compare with a short undilated run. **De-dilation**
(Eqs. 20-23): a schedule $`a \to a_0 + (1 - a_0)|\sin\pi\phi|^{2\ell}`$ that returns $`a`$ to 1
now and then, or a trigger when a running rate of change or a conserved total drifts too fast.

**Tests (§3).** Bondi accretion (50³ meshless elements, run to $`40\,r_B/c_\infty`$): dilated
and undilated time-averaged $`\dot M`$ agree to a few percent. The Evrard collapse: the dilated
center lags, as it must, with errors at second order through $`\nabla\ln a`$, and reaches the
right $`\rho \propto r^{-3}`$ end state; with the $`F\cdot\nabla a`$ term dropped it goes
wrong. A collapsing magnetized core that launches a jet: a mild ramp gives a delayed but
similar jet; an aggressive early one makes it asymmetric, put down to divergence cleaning
failing. A re-run of a FORGE'd-in-FIRE quasar from one snapshot: $`\dot M`$ and the radial
profiles match the undilated run as far as it could be run.

**Speed (§3.3, §5).** With $`a_\text{min} \approx 10^{-4}`$ the ideal gain was $`10^4`$; they
got about $`5000`$ (a week reached 5 yr, $`2\times10^6\,GM/c^3`$, against 10 days by brute
force), the rest lost to overheads and the timestep hierarchy. The abstract and summary speak
of $`10^3`$ to $`10^6`$ in multi-physics runs. (The $`\gtrsim 10^5`$ in the GIZMO release paper
is that paper's figure; I found nothing that measures it.)

**GR (Appendix A).** The lapse is real time dilation and comes with the redshift source terms
$`\propto \nabla\ln\alpha`$; the numerical $`a`$ is not, and gets none of them.

**Divergence constraints (Appendix C).** Dilating the induction equation cell by cell makes
$`\nabla\cdot B`$ change at a rate set by $`\nabla a`$, zero in a steady state, of order
$`\Delta x|\nabla\ln a|`$ in their cleaning runs. They note that in constrained transport or a
vector-potential scheme, dilating the potential's evolution keeps $`\nabla\cdot B = 0`$ exactly.

**What they say it is and is not.** "Fundamentally a hack": a different set of equations,
which must be checked against full runs; convergence is not guaranteed in general. It assumes
the dilated region is in statistical steady state. Known failure modes: transients in dilated
regions are wrong by design; a too aggressive or too early $`a`$ breaks things (the jet); errors
at second order through $`\nabla\ln a`$; momentum is not conserved by gravity across a
gradient of $`a`$; dilating about designated pairs is hard to justify in hierarchical systems;
a purely time-dependent $`a(t)`$ gains nothing.

### Related methods

- **Multi-zone** ([Cho et al. 2023][Cho23]; [Cho et al. 2024][Cho24]): annuli in radius, run
  one at a time in a V-cycle from outside in and back, each for about its own dynamical time,
  with the rest frozen and used as boundary conditions. Spans $`10^7`$ in radius for magnetized
  Bondi accretion in GRMHD (KHARMA). In the language above, $`a`$ is 1 in the active annulus and
  0 elsewhere, switched in time.
- **Cyclic zoom** ([Guo et al. 2025][Guo25]; built on the multi-level Bondi runs of
  [Guo et al. 2023][Guo23], which I have not re-read for this plan): the mesh's inner levels
  are de-refined and re-refined in cycles, the inner region replaced by a boundary while it is
  coarse. Also $`a \in \{0, 1\}`$, with the interfaces handled explicitly.
- **Reduced speed of light**: shaderous already has a per-cell version for radiation
  (`docs/numerics.md` §24, "The reduced speed of light, cell by cell"): every radiation term but
  the time derivative carries the factor $`r`$, what is conserved is $`E_\text{gas} + E/r`$, and
  in a steady state $`r`$ drops out. That is exactly this method restricted to the radiation,
  and the bookkeeping below is the same as it.

The continuous factor's advantage over the two zoom methods is that there is no interface: no
boundary conditions to invent, no scale where the solution is imprinted with a break, and
nothing to re-mesh. Its cost is that the dilated equations are wrong everywhere $`a < 1`$ for
anything not steady, by an amount that varies smoothly rather than being confined to a zone.

## 2. What exists in shaderous

- **One timestep** (`docs/numerics.md` §3; `hydro/rates.wgsl`, `hydro/clock.wgsl`): the
  smallest over cells of the Courant, acceleration, point-mass pair and output limits. On a
  uniform grid, including the spherical logarithmic grids, every cell takes it.
- **Per-block time bins** (§18; `amr/bins_init.wgsl`, `bins_relax.wgsl`, `bins_cap.wgsl`,
  `bins_tick.wgsl`, `blk_dt.wgsl`): power-of-two steps per block, cycles of at most 32
  substeps (16 with self-gravity), so at most a factor 32 between the fastest and slowest blocks.
  Bins are chosen from the block's own signal rate. Slower blocks take faster neighbors'
  fluxes, recomputed from stored states; conservation to round-off.
- **The updates**, which all apply one $`\Delta t`$ per cell: `hydro/update.wgsl` (uniform
  grid; `clock.dt` throughout), `amr/update.wgsl` (blocks; `g_dt = blk_dt(slot)`),
  `mhd/update.wgsl` and `mhd/amr_update.wgsl` (the gas with a field, the GR conserved update
  `D, S, tau` among them), `mhd/emf.wgsl` and `mhd/amr_emf.wgsl` (edge impulses
  $`(\Delta t/\Delta x)E`$ for constrained transport). The predictors (`hydro/predict.wgsl`,
  `amr/predict.wgsl`) use $`\Delta t/2`$. Fluxes are computed in gather form, each cell
  computing its own faces with the same arithmetic as its neighbor (§17), and the coarse side
  of a level edge recomputes the fine fluxes rather than storing them.
- **Point masses and sinks** (§15; `gravity/bh_*.wgsl`, `gravity/sink.wgsl`,
  `gravity/mass_sums.ts`): sinks remove gas at a rate tied to the local orbital frequency; the
  removed mass and momentum go to the mass; the diagnostics report `Ṁ` (`sink1_mdot` in the
  CSV).
- **Self-gravity** (§13-14): multigrid, instantaneous; energy conserved through a potential
  energy flux that telescopes over cells (`hydro/update.wgsl` around line 355).
- **The fixed metric** (§31; `src/gr/`, `amr/gr.wgsl`): Kerr-Schild GRMHD, Cartesian or
  (R, z), uniform grid or blocks; tests `gr-bondi`, `gr-torus`, `grmhd-bondi`.
- **1D runs** (§30): spherical runs along r, point masses only at the center, the sink tool
  refused, an outflow-only inner face as the accretor. The validation `sph-bondi`
  (`src/validation/sph.ts`) is the 2D (r, θ) Bondi test within 2% of Bondi's rate.
- **Float64 references** (`src/reference/hydro.ts`): the hydro scheme in float64 on the CPU,
  same primitives, predictor and Riemann solvers. No gravity and no curvilinear geometry.
- **Name clash**: `Clock.a` is the cosmological scale factor (comoving runs). The dilation
  factor is written $`a_d`$ here and `dil` in code.

## 3. Stages

| Stage | Result | Size |
|---|---|---|
| 1 | Float64 reference: 1D spherical Bondi (isothermal and adiabatic) on a logarithmic grid with and without dilation; steady $`\dot M`$ and profiles compared, the step counts, weighted conservation; a float32 copy. Decides whether the plan goes on | Small-medium |
| 2 | GPU, uniform grid, hydro with point masses: $`a_d(\mathbf x)`$ in the shaders, the per-cell effective step, the dilated timestep, physical $`\dot M`$. 1D and 2D spherical Bondi, the (R, z) `bondi` preset | Medium |
| 3 | Blocks: the bins chosen on dilated rates, re-mesh with weighted restriction, sinks that add $`\Delta m/a_d`$; a Bondi flow spanning $`10^3`$ in radius on blocks | Medium |
| 4 | Self-gravity and moving centers: Evrard collapse, a circumbinary disk with $`a_d`$ about the binary | Medium |
| 5 | Constrained transport (dilated edge EMFs) and the fixed metric: `grmhd-bondi`, `gr-torus` and the magnetized torus, dilated against undilated | Medium-large |
| 6 | What a person sees: setup options, view field of $`a_d`$ and of local time, diagnostics columns, a ramp and de-dilation schedule, docs | Medium |
| 7 | Science: a large-box torus or Bondi flow to $`10^3 M`$ and beyond; a disruption's debris disk at late times | Open |

Stages 1 and 2 are perhaps a week of sessions; 3 to 6 two or three more. Stage 1 can say no:
if the float64 reference cannot hold Bondi's steady state within 1% at a factor of 100 between
the inner and outer step, nothing after it is worth building.

### Non-goals

- Faster transients. Disruption, first fallback, stream self-intersection, a shock crossing a
  dilated region, a jet's launch: none of it may sit where $`a_d < 1`$.
- Radiation in dilated regions (stage 6 may refuse the combination). Its reduced speed of light
  already is a dilation of its own; composing the two is a later question.
- Comoving coordinates with dilation; the shearing box; rotating frames other than the binary's.
- Light particles in dilated regions (they would drift at $`a_d v`$): refused until asked for.
- A factor computed from the evolving state ($`\Delta t_\text{CFL}`$ of each cell): ruled out by
  the paper's rule that $`a`$ must not depend on local evolved variables (§5, open question 1).
- Dilating the evolving metric (Z4c). The fixed Kerr-Schild metric only.

## 4. Design

### The factor

Analytic, evaluated in the shaders from a few parameters, no texture:

```math
a_d(\mathbf{x}, t) = 1 - \big(1 - \tilde a(r)\big)\,R(t),\qquad
\tilde a(r) = a_\text{min} + (1 - a_\text{min})\frac{(r/r_0)^{\zeta}}{1 + (r/r_0)^{\zeta}},
```

with $`r = |\mathbf{x} - \mathbf{x}_c|`$ the distance to a center, $`r_0`$ the radius where the
factor is halfway, $`\zeta`$ its steepness (1/2 by default, at most 1), $`a_\text{min}`$ its
floor, and $`R(t)`$ a ramp from 0 to 1 over a time set by the user (and, in stage 6, the
de-dilation schedule of the paper's Eq. 20). The center is a point mass (by id), the center of
mass of a group of point masses (a binary), or a fixed position. With several centers, the
smallest factor. In a run on the fixed metric $`r`$ is the Kerr-Schild radius.

The floor matters on a Cartesian grid: the paper's $`\min[(r/r_0)^\zeta, 1]`$ goes to zero at
the center, where the cells are few and $`\Delta x|\nabla\ln a_d| = \zeta\Delta x/r`$ is order
one. The floor makes the factor flat within a few softening lengths of the mass, so the mass,
its sink and the gas they touch share one factor. On a logarithmic spherical grid
$`\Delta x|\nabla\ln a_d| \approx \zeta\,\Delta\ln r`$, small everywhere.

The setup gains `physics.dilation` (`src/setup/options.ts`, `src/schema/schema.ts`):
`center` (a mass id, an array of ids, or a position), `r0`, `zeta`, `aMin`, `ramp`. The
uniforms (the `Params` record of `hydro/common.wgsl`, and its copy for blocks) carry
$`\mathbf{x}_c`$, $`r_0`$, $`\zeta`$, $`a_\text{min}`$ and $`R(t)`$; a moving center's position
comes from the point-mass buffer the shaders already read (`gravity/ext_bind.wgsl`). A new
include, `hydro/dilation.wgsl`, has `fn dil(x: vec3<f32>) -> f32` and its "off" twin returning
1, chosen as `<rad_rate>` and other optional passes are.

### Bookkeeping: the cell's factor, not the face's

The grid form chosen here is the paper's non-conservative form (their Eq. 10) applied cell by
cell. Each cell's whole update is multiplied by its own factor:

```math
U_i^{n+1} = U_i^n + a_{d,i}\,\Delta t\left[-\frac{1}{V_i}\sum_f F_f A_f + S_i\right],
```

with the face fluxes $`F_f`$ undilated and the same on both sides of the face. Divided by
$`a_{d,i}`$ this reads

```math
\frac{U_i^{n+1}V_i}{a_{d,i}} = \frac{U_i^nV_i}{a_{d,i}} - \Delta t\sum_f F_f A_f + \Delta t\,S_iV_i ,
```

so with $`a_d`$ fixed in time the weighted totals $`\sum_i U_iV_i/a_{d,i}`$ (mass, momentum,
energy) change only by the fluxes through the box's faces and by the sources, exactly, to
round-off. It is the radiation's $`E/r`$ again. A dilated cell behaves as a cell of volume
$`V/a_d`$: a large reservoir whose state changes slowly. In a steady state the bracket is zero
and $`a_d`$ drops out, so the steady solution, including the well-balanced hydrostatic states
of §8, is the undilated scheme's to round-off. The flux through a sphere in the weighted
measure is the physical one: in the steady state $`F A`$ is the same at every radius, so the
accretion rate measured anywhere is the physical $`\dot M`$, not $`a_d\dot M`$.

The alternative, fluxes $`a_{d,f}F_f`$ at faces with no extra term, is exactly conservative in
the ordinary sense and wrong in steady state (their §2.4.2): it is not offered.

What this costs in shaderous: almost nothing in the update. Every use of the step in a cell's
update becomes the cell's effective step $`a_{d,i}\Delta t`$: fluxes, gravity kicks, the
well-balanced kick, sources and sinks of gas, damping zones, cooling's substeps, burning,
diffusion, drag of bodies, the debris tally's $`\Delta t`$. One rule needs care: in the
gather form a face's flux is computed by both its cells, and the MUSCL-Hancock predictor's
half step must use the factor of the cell whose state it predicts, $`a_{d,L}\Delta t/2`$ on the
left and $`a_{d,R}\Delta t/2`$ on the right, whichever cell is doing the computing. Otherwise
the two sides of the face compute different fluxes and the weighted conservation is lost.

When $`a_d`$ changes in time (the ramp, a moving center) the stored state $`U`$ is left as it
is and the weighted totals change by $`U V \Delta(1/a_d)`$. That is bookkeeping, not physics:
the physical state does not jump. The diagnostics report both totals.

### The timestep

A cell's in-frame step is $`a_{d,i}\Delta t`$, so each limit of §3 is applied to it:

```math
\Delta t = \min_i\left[\frac{1}{a_{d,i}}\,\frac{C\,\Delta x}{\sum_d(|v_d| + c_s) + s_\text{diff}},\quad
\frac{1}{a_{d,i}}\,C\sqrt{\frac{\Delta x}{|\mathbf{g}|}}\right],
```

with the pair and output limits as before. Concretely `hydro/rates.wgsl` and the block assembly multiply
each cell's signal rate and the square root of its acceleration term by $`a_{d,i}`$ before the
reduction. Two more limits keep $`a_d`$ smooth over a step (paper Eqs. 13-14):
$`\Delta t \le C a_d / |\partial_t a_d|`$ (the ramp; checked on the CPU, once per step) and
$`\Delta t \le C a_d / (|\mathbf{v}_c|\,|\nabla a_d|)`$ for a moving center (the pair
timestep's neighborhood). The point-mass pair limit applies to $`a_d(\mathbf{x}_\text{pair})\Delta t`$.

This is where the gain is. On a uniform grid, including the logarithmic spherical grids, the
global step is set by the inner cells; with $`a_d \propto t_\text{CFL}`$ roughly, the inner cells
stop setting it. Time bins remain useful where cells are smaller than the dilation accounts
for (refined features in the undilated outer flow); the bin of a block is then chosen from its
largest dilated rate (`amr/bins_init.wgsl` reads the rates the assembly wrote, which are
already dilated). Dilation and bins compose: dilation removes the radial trend in the step;
bins handle what is left, up to a factor 32.

### Gravity

- **Point masses** pull with $`a_{d,i}\,\mathbf{g}`$ per global step through the effective step,
  with nothing else to change. A point mass's own drift and kick use $`a_d`$ at its position:
  with the floor, the mass sits in the flat core and so do its neighbors. A fixed mass (Bondi,
  the disruption's hole) is unaffected.
- **Back-reaction on a mass**: `mass_sums` adds up the momentum the gas lost to the mass's pull
  and to its sink. The gas's loss in a cell is $`a_{d,i}`$ times the undilated one; to keep the
  weighted momentum, the mass gets the sum of the losses each divided by its cell's
  $`a_{d,i}`$, and then multiplied by $`a_d(\mathbf{x}_m)`$ for its own clock. In the flat core
  the two factors cancel. Outside it they do not, and momentum between gas and mass is not
  conserved (paper §2.4.3). The validation measures by how much.
- **Self-gravity** is instantaneous and the Poisson solve uses the physical density: nothing
  changes in the multigrid. The kick is dilated with the rest of the update. The potential
  energy flux of §14 no longer telescopes across a gradient of $`a_d`$, so total energy is
  conserved only in the weighted measure and only away from self-gravity; the diagnostics say
  so. The meaning: the outer gas sees the inner mass distribution change $`1/a_d`$ times
  slower than physics, which is harmless if the inner region is steady (stage 4's Evrard
  collapse shows the lag).
- **The time-bin gravity extrapolation** of §18 (potential carried forward at its last rate)
  is unchanged; with dilation the rates are smaller, so it is if anything better.

### Sinks and the accretion rate

A sink in the flat core removes, per global step, $`a_d`$ times what it would in its own frame.
Following the paper (§2.4.1) the mass gains $`\Delta m / a_d`$ (and the momentum likewise),
which keeps the weighted mass of gas and masses together exact and makes the mass grow at the
physical rate as seen from the undilated outer flow. The diagnostics' `Ṁ` becomes the physical
rate, $`\Delta m/(a_d\Delta t)`$; `sink1_mdot_frame`, the rate in the sink's own frame, is kept
for debugging. Seen from inside the core, the mass grows $`1/a_d`$ times faster than it would;
for a hole that barely grows over a run (Bondi, a torus, a binary held on its orbit) this does
not matter, and the plan does not try to fix it.

An outflow-only inner face (the 1D and spherical runs) is a sink of the same kind: the mass
through it per global step is $`a_d F A\Delta t`$ at the innermost face in the ordinary measure,
$`F A\Delta t`$ in the weighted one, and the reported rate is the latter.

### Time, diagnostics and movies

`clock.t` is the global time: the physical time of the gas where $`a_d = 1`$, the outer flow,
the boundary conditions and anything fed in from outside. A cell's own elapsed time is
$`\tau(\mathbf{x}) = \int a_d\,dt`$, $`a_d t`$ for a fixed factor; a view field shows $`a_d`$ and
one shows $`\tau`$. Time series of a dilated region are slowed by $`a_d`$: a QPO at frequency
$`f`$ in the core appears at $`a_d f`$. Their variability is not physical and the panels say so
(a chip over the view like the 1D one: "dilated: times inside r0 run slow"). Movies are of the
global time; frames show $`a_\text{min}`$ and $`r_0`$. Time-averaged quantities in dilated
regions (rates, profiles, stresses) are physical, averaged over the global time.

The diagnostics gain the weighted totals (mass, momentum, energy), the physical and frame
accretion rates, and the fraction of cells with $`a_d < 1`$. A light curve from the core
(`L rad`, or a future $`\eta\dot M c^2`$ of `plans/radiation-light-curves.md`) takes the
physical $`\dot M`$, and its variability is meaningless.

### Adaptive mesh

- **Level edges**: the coarse cell sums the recomputed fine fluxes (§17). With the predictor
  rule above each fine flux is the same number on both sides, and each cell multiplies its own
  sum by its own $`a_d`$, so the weighted totals are conserved across levels with no new code.
  With bins the slower block's half-step fluxes are taken from the faster block as now.
- **Re-mesh**: restriction conserves $`\sum UV`$ today. It should conserve
  $`\sum UV/a_d`$: the coarse cell is $`U_c = a_{d,c}\sum_f U_fV_f/(a_{d,f}V_c)`$, and
  prolongation the matching inverse (`amr/regrid.wgsl`, `mhd/amr_regrid.wgsl`). The difference
  from today's restriction is of order $`(\Delta x\nabla\ln a_d)^2`$; measuring it may show it
  can be skipped.
- **Refinement criteria** are unchanged. A ramp in $`a_d`$ refines nothing.

### Constrained transport

The field is updated from edge impulses $`I = (\Delta t/\Delta x)E`$ (`mhd/emf.wgsl`). Two ways:

- **A: dilate the edges.** $`I = a_{d,e}(\Delta t/\Delta x)E`$ with $`a_d`$ at the edge's
  center. The update is still a discrete curl, so $`\nabla\cdot B`$ stays zero to round-off;
  this is the paper's "dilate the vector potential". The equation solved is
  $`\partial_t B = -\nabla\times(a_dE) = -a_d\nabla\times E - \nabla a_d\times E`$: an extra
  EMF term whose size relative to the physical one is about $`\zeta\ell/r`$, with $`\ell`$ the
  scale of the field (for a disk, $`H/R`$). Its steady state is $`\nabla\times(a_dE) = 0`$, not
  $`\nabla\times E = 0`$: off where $`E`$ has a part across $`\nabla a_d`$ (a radial monopole
  inflow has $`E = 0`$ and is exact).
- **B: dilate the faces.** Each face's change times its own $`a_d`$. Right steady state, but
  $`\nabla\cdot(B/a_d)`$ is what is conserved, so $`\nabla\cdot B = \nabla\ln a_d\cdot(B - B_0)`$,
  a monopole term in the Lorentz force of relative size $`\zeta\ell/r`$ where the field has
  changed since dilation began. shaderous has no divergence cleaning to remove it.

A is the plan: exact $`\nabla\cdot B`$ is the scheme's foundation, and the error of A is a
smooth, bounded change to the induction equation, of the same order as B's. Stage 5 measures it
on the magnetized torus (open question 4). The face fluxes of the gas use the cell factor as
above; the field's energy in the cell's total energy is then updated with a mix of the two,
which the dual-energy and the cell-centered field already reconcile each step (to be checked).

### The fixed metric

The GR update is $`\partial_t(\sqrt\gamma U) = -\partial_i(\sqrt\gamma F^i) + \sqrt\gamma S`$;
the whole right-hand side of each cell is multiplied by $`a_{d,i}`$, as above. The lapse and the
geometric sources stay as they are (the paper's Appendix A): $`a_d`$ is not time dilation in
the physical sense. Near the horizon the flow is supersonic and inward; with the floor
$`a_\text{min}`$ there, the inner region (horizon to $`r_0`$) is uniformly slowed, which is the
whole point: there the step is $`\sim\Delta x/c`$. The excised cells inside the horizon are
unaffected. GR with a field runs Cartesian or (R, z) only (§31); so does this.

## 5. What gains, and by how much

The ceiling is $`1/a_\text{min}`$ (the global step grows by at most that much). The limit is
the paper's rule that the core reach its local steady state in the time it is given: over a
global time $`T`$ in which the outer flow changes, the core advances $`a_\text{min}T`$, which
must be many, $`N \approx 10`$ to 30, of its own dynamical times $`t_\text{in}`$. So

```math
\text{gain} \lesssim \min\left(\frac{1}{a_\text{min}},\ \frac{T}{N\,t_\text{in}}\right),\qquad
\text{and no more than the step ratio } \frac{\Delta t_\text{CFL}(\text{outer})}{\Delta t_\text{CFL}(\text{inner})}
\text{ that bins do not already take.}
```

These are estimates from the problems' scales, not measurements.

| Problem | Scale range | Estimate |
|---|---|---|
| Bondi, 1D/2D spherical log grid, $`r_\text{in} = 10^{-2}r_B`$ to $`10\,r_B`$ | inner step $`\propto r^{3/2}`$: $`10^3`$ between $`r_\text{in}`$ and $`r_B`$ | 30 to 100 with $`\zeta = 1/2`$ to 1, to the same $`\dot M`$. Uniform grid: no bins to compete with |
| Bondi to $`r_\text{in} = 10^{-4}r_B`$ (stage 7) | $`10^6`$ in step | $`10^3`$ or more; then the reference run itself is hard to make |
| `gr-torus`, box $`\sim 50M`$, inner edge $`6M`$ | orbital times $`(50/6)^{3/2} \approx 24`$ | small, 2 to 5; bins take most of it. Not worth it |
| Large-box torus or GR Bondi to $`10^3M`$ (stage 7) | orbit at $`10M`$ $`\approx 200M`$, at $`10^3M`$ $`\approx 2\times10^5M`$ | with $`N = 20`$: $`a_\text{min} \approx 0.02`$, a gain near 50 beyond bins |
| Disruption debris disk, late times ($`t \gg t_\text{min}`$) | orbit at pericenter $`\approx 10^4`$ s against fallback $`\approx 3.5\times10^6`$ s ($`10^6M_\odot`$, Sun-like star) | $`a_\text{min} \approx 0.03`$: up to about 30, only once the disk has formed |
| Disruption, disruption to circularization | transient everywhere | none: not to be dilated |
| Circumbinary disk (`binary` preset: box 12, separation 1) | orbits at $`a`$ and $`6a`$: 15 | 3 to 5, with the binary itself dilated; worth more in a disk to $`50a`$ run for its viscous time |

The honest summary: large gains need large dynamic range, which shaderous's runs mostly do not
have today because they could not afford it. The first real use is accretion from far outside
the Bondi or circularization radius onto a hole, run to a steady state.

## 6. Tests and pass criteria

### Stage 1: the float64 reference

New `src/reference/dilation.ts`: a 1D spherical finite-volume code on a logarithmic grid in
float64 (reusing `riemannFlux` and the limiters of `src/reference/hydro.ts`), with a point mass
at the origin, well-balanced gravity as §8 does it, an outflow-only inner face and a held outer
reservoir as `sph-bondi` has; a switch to round each step to float32 (as `z4c_kernel_f32.ts`
does for the metric). Unit tests in `tests/unit/dilation.test.ts`, running in seconds.

- **Steady state.** Isothermal Bondi, $`c_\infty = 1`$, $`GM = 1`$, 256 cells from
  $`r_\text{in} = 0.01`$ to $`r_\text{out} = 16`$, undilated and with $`\zeta = 1/2`$ and 1,
  $`r_0 = 1`$, $`a_\text{min} = 10^{-2}`$: time-averaged $`\dot M`$ through every shell inside
  $`r_B`$ within 1% of Bondi's in both, and the dilated within 0.3% of the undilated; density and
  velocity profiles within 0.5% of the undilated at every radius.
- **Adiabatic Bondi**, $`\gamma = 4/3`$ and 1.4 (the transonic solution has a sonic point
  inside $`r_B`$): the same criteria.
- **Cost.** Steps to reach $`\dot M`$ within 1% of its final value: the undilated run's over
  the dilated run's at least a third of the step ratio predicted from the factor (a gain of at
  least 30 at $`a_\text{min} = 10^{-2}`$, $`\zeta = 1`$).
- **Conservation.** Closed box (reflecting inner face, no mass): weighted mass, momentum and
  energy constant to $`10^{-13}`$ relative over $`10^4`$ steps, and ordinary mass changing
  during transients (the check that the test can see the difference).
- **Wrong form fails.** With fluxes $`a_dF`$ at faces and no extra term, a hydrostatic
  atmosphere settles to $`P \propto 1/a_d`$ (paper §2.4.2): the test asserts it does, to show
  the reference distinguishes the forms.
- **Transient lags.** A sound pulse crossing from $`a_d = 1`$ into the core slows by $`a_d`$
  and its amplitude is right after it leaves again (within 1% at $`\zeta \le 1/2`$, with the
  second-order error in $`\nabla\ln a_d`$ measured, not required).
- **Float32.** The rounded run's $`\dot M`$ within 0.1% of float64; the weighted mass's drift
  over $`10^5`$ steps reported, and below $`10^{-5}`$ relative.

Go/no-go: all of these pass, or the failures are understood and the fix is in the reference.

### Stage 2: GPU, uniform grid

- `sph-bondi-dilated` in `src/validation/sph.ts`: the `sph-bondi` setup (2D, 128²) with
  $`r_0 = 1`$, $`\zeta = 1/2`$, $`a_\text{min} = 0.05`$: the same 2% criterion against Bondi,
  within 0.5% of the undilated run's average, in at most a quarter of its steps.
- A 1D spherical version at 1024 cells against the stage-1 float32 reference: $`\dot M`$ to
  0.2%, profiles to 0.5%.
- The (R, z) `bondi` preset (sink of radius 0.25 on the axis) with $`a_\text{min} = 0.1`$:
  physical `Ṁ` within 2% of Bondi's, `sink1_mdot_frame` equal to $`a_\text{min}`$ times it to
  1%.
- **Bit-identical off.** With dilation off, the validation suite's results unchanged to the
  bit on the uniform grid (the "off" include returns exactly 1.0 and $`1.0 \times \Delta t`$ is
  exact).
- **Hydrostatic balance.** The polytrope at rest (`sph-*`, §16) with $`a_d`$ on: velocities stay
  at the undilated run's level ($`\le 1.1\times`$).

### Stage 3: blocks

- Bondi on blocks, Cartesian 3D, box $`32\,r_B`$, four levels toward the mass, sink of radius
  $`r_B/16`$: physical $`\dot M`$ within 3% of Bondi's and of the undilated run with bins; cost
  in block updates to steady state at most a third of the undilated run's.
- Weighted mass conserved across re-meshing to $`10^{-6}`$ (the level of §17's checks), with
  and without the weighted restriction (to decide whether it is needed).
- Bins with dilation: no block goes non-finite in the `mhd-near-vacuum` style stress test with
  $`a_d`$ about the disk's center.

### Stage 4: gravity and moving centers

- Evrard collapse (paper §3.2.2) with $`a_d`$ about the center, $`r_0`$ = a tenth of the cloud:
  at $`t = 0.8`$ the outer profile matches the undilated run within 2%, the core lags, and by
  late time (after the bounce has left) $`\rho \propto r^{-3}`$ in the settled part within 5% of
  the undilated run. Weighted energy drift reported, against the undilated $`5.7\times10^{-4}`$.
- The `binary` preset, held on its orbit, with $`a_d`$ about the center of mass,
  $`r_0 = 2`$ separations, $`a_\text{min} = 0.25`$: the binary's accretion rate averaged over
  100 orbits in the global time within 10% of the undilated run's over the same 100 global
  orbits (which are $`100 a_\text{min}`$ of its own), the cavity's size within 5%; and the
  torque on the binary reported.

### Stage 5: fields and the metric

- `grmhd-bondi` with $`a_d`$ about the hole, $`r_0 = 4M`$, $`a_\text{min} = 0.1`$: density error
  and $`\dot M`$ as in §31's table (0.31% and 0.38% at $`32^3`$/$`64^3`$) to within a factor 1.5,
  and $`\nabla\cdot B`$ outside excised cells at the undilated $`3\times10^{-7}|B|/\Delta x`$.
  $`E = 0`$ in this flow, so option A is exact here; the test is of the plumbing.
- `gr-bondi` and `gr-torus` (no field): the torus's accretion rate through the horizon,
  averaged over $`t = 1000`$ to $`2000M`$, within 10% of the undilated run's; the time it took.
- The magnetized torus (`gr-torus-field`, (R, z) for cost) with $`a_\text{min} = 0.2`$ inside
  $`r_0 = 10M`$: $`\dot M`$, the magnetic flux on the horizon and the time-averaged
  $`\langle B_\phi\rangle`$ and Maxwell stress profiles within 20% of the undilated run's, and the
  extra-EMF term $`\nabla a_d\times E`$ measured relative to $`a_d\nabla\times E`$ (option A's
  error), reported per radius. If it is above 10% where the stress lives, option B with a
  cleaning step is the fallback (open question 4).

### Stage 6: on the page

- The view fields of $`a_d`$ and $`\tau`$ match the formula at sampled cells to $`10^{-6}`$.
- A saved state and its restart reproduce the run bit for bit (the ramp's phase in the
  checkpoint).
- `tests/unit` covers the option rules: dilation refused with radiation, comoving, shearing box,
  evolving metric, light particles; the random tester (`src/setup/random.ts`) learns them.

## 7. Files

| File | Change |
|---|---|
| `src/reference/dilation.ts`, `tests/unit/dilation.test.ts` | New (stage 1) |
| `src/hydro/dilation.wgsl`, `src/hydro/dilation_off.wgsl` | New: `dil(x)` and its off twin |
| `src/hydro/common.wgsl` (`Params`), `src/sim.ts` (uniform buffer, `writeParams`) | Center, $`r_0`$, $`\zeta`$, $`a_\text{min}`$, ramp |
| `src/hydro/rates.wgsl`, `src/amr/` assembly rates | Dilated signal rate and acceleration |
| `src/hydro/predict.wgsl`, `src/amr/predict.wgsl`, `src/hydro/predictor.wgsl` | Half step by the predicted cell's own factor |
| `src/hydro/update.wgsl`, `src/amr/update.wgsl` | Effective step $`a_d\Delta t`$ throughout |
| `src/mhd/update.wgsl`, `src/mhd/amr_update.wgsl`, `src/mhd/emf.wgsl`, `src/mhd/amr_emf.wgsl` | The same; edge impulses times the edge's factor |
| `src/gravity/sink.wgsl`, `src/gravity/bh_*.wgsl`, `src/gravity/mass_sums.ts` | Weighted back-reaction, $`\Delta m/a_d`$, physical $`\dot M`$ |
| `src/amr/regrid.wgsl`, `src/mhd/amr_regrid.wgsl` | Weighted restriction and prolongation (if stage 3 says so) |
| `src/amr/bins_init.wgsl` | None expected: it reads the dilated rates |
| `src/hydro/diagnostics.wgsl`, `src/amr/diagnostics.wgsl` | Weighted totals, frame and physical rates |
| `src/setup/options.ts`, `src/schema/schema.ts`, `src/setup/check.ts`, `src/setup/random.ts` | `physics.dilation` and its refusals |
| `src/render/`, `src/ui/` | View fields $`a_d`$ and $`\tau`$; the chip |
| `src/validation/sph.ts`, `tests/gpu/validation.spec.ts` | Stage 2-5 tests |
| `docs/numerics.md` | A new section after §18; `docs/setups.md` the option |

## 8. Open questions

1. **Choosing the factor automatically.** A factor proportional to each cell's own CFL step
   would flatten the step exactly but depends on the evolved state, which the paper forbids
   (the equations would change character). A factor fitted once from the initial state's
   CFL steps, smoothed and frozen, or refitted every many dynamical times, may be allowed. Not
   in the first version.
2. **How small $`a_\text{min}`$ can be in float32.** The weighted totals divide by $`a_d`$; at
   $`a_\text{min} = 10^{-4}`$ a core cell's weighted mass is $`10^4`$ times its ordinary mass,
   and sums of the two kinds of cell lose digits. The update itself is unaffected (it multiplies
   by $`a_d`$). Stage 1's float32 copy measures the drift; the diagnostics may need the weighted
   sums in two parts.
3. **Moving centers.** A center that moves (a binary's center of mass in a run that is not in
   the binary's frame, a hole that recoils) makes $`a_d`$ time-dependent at a fixed cell, and the
   paper warns about spurious motion of distant gas. The `binary` preset runs in the frame of the
   masses, where its center stays put. Others are refused until tested.
4. **Fields.** Option A or B (section 4), and whether either is good enough in a turbulent
   disk at $`\zeta\,H/R \sim 0.05`$. The stage 5 numbers decide.
5. **Self-gravity energy.** Whether the potential-energy flux of §14 can be made to telescope in
   the weighted measure (each cell's share divided by its $`a_d`$), so that a self-gravitating
   dilated run conserves a weighted total energy.
6. **De-dilation.** Whether the paper's schedule (Eq. 20) is worth having, or whether a run
   that wants the true variability of the core should simply be restarted undilated from a
   checkpoint (a restart with a different `physics.dilation` already works by construction).
7. **The ordering rule (paper Eq. 9).** A slowly evolving outer region next to a dilated core
   must still be slower than the core in the core's own time. With $`a_d`$ a function of radius
   only and $`\zeta \le 1`$ against dynamical times rising as $`r^{3/2}`$ this holds; a user
   could break it with a large $`r_0`$. The option check should refuse $`\zeta > 3/2`$ and warn
   when $`a_\text{min}`$ times the outer dynamical time is below the inner one.
8. **Is the speed real.** The paper got half its ideal gain from overheads. Here the global step
   grows by $`1/a_\text{min}`$ but every cell still steps every step; on blocks, bins are what
   stop fast regions from making slow ones step. Whether the combination is near
   $`1/a_\text{min}`$ in wall time is for stage 3 to measure.

## References

- [Hopkins & Most 2025][HM25]: the method. arXiv:2510.09756; OJAp 9 (2026).
- [Hopkins et al. 2026][H26]: the GIZMO GPU release that cites it.
- [Cho et al. 2023][Cho23]; [Cho et al. 2024][Cho24]: multi-zone Bondi accretion in GRMHD.
- [Guo et al. 2025][Guo25]: cyclic zoom; [Guo et al. 2023][Guo23]: its predecessor (title not
  checked for this plan).
- [Mikkola & Aarseth 1996][MA96]: slow-down of hard binaries.
- `docs/numerics.md` §3, §15, §17, §18, §24, §30, §31.

The arXiv links were checked when this was written; the two ADS bibcodes (Guo et al. 2023,
Mikkola & Aarseth 1996) were written from memory and not checked.

[HM25]: https://arxiv.org/abs/2510.09756
[H26]: https://arxiv.org/abs/2612.17558
[Cho23]: https://arxiv.org/abs/2310.19135
[Cho24]: https://arxiv.org/abs/2405.13887
[Guo25]: https://arxiv.org/abs/2504.16802
[Guo23]: https://ui.adsabs.harvard.edu/abs/2023ApJ...946...26G
[MA96]: https://ui.adsabs.harvard.edu/abs/1996CeMDA..64..197M
