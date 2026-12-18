# Plan: a metric that evolves (numerical relativity)

Status: stages 1 to 6 done, 2026-12-11, with what each left open listed in its section. The
reference and its float32 twin exist (`src/reference/z4c.ts`); the vacuum equations run on the
GPU on a uniform grid (`src/gr/z4c.ts`, section 5) and on refined blocks that follow black
holes (`src/gr/z4c_blocks.ts`, section 6), each level at its own timestep (section 9); the gas
runs on a metric read from textures (section 7); gas and metric run together on a uniform grid
and on refined blocks (`src/gr/coupled.ts`, section 8): a star holds itself up and rings at
the published frequency, moves across the mesh, and one on the unstable branch collapses to a
black hole of its mass. Two black holes with momentum (Bowen-York data,
`src/reference/bowen_york.ts`) orbit twice and merge: the energy radiated and the final spin
are within 2% of the published run at cells of $`M/32`$ and within 0.6% at $`M/64`$, the
merger 14% and 6% late (section 9).
The wave of two holes converges (its 2.8 over 70 M was noise trailing the wave: section 10). Open: no magnetic field on a
stored or evolving metric (sections 7, 8). Black holes in vacuum and a star with its gas are options and presets (stage 7, section 10).

## 1. Goal

Solve Einstein's equations for the metric together with the gas, so that the spacetime is made
by what is in the box: a neutron star that holds itself up, rings and collapses to a black hole;
a black hole that moves; two black holes that fall together, merge and ring down, with the
gravitational wave read off the grid; and, on a pod, two neutron stars. The fixed Kerr metric of
docs/numerics.md section 31 stays as it is, for runs whose gas is too light to matter.

| Stage | Result | Size |
|---|---|---|
| 1 | Done. Float64 reference of the metric's evolution and the standard testbeds; the same rounded to float32. Decided that the plan goes on | Medium |
| 2 | Done. Vacuum on the GPU, uniform grid: the testbeds, one black hole held for $`1000M`$ | Large |
| 3 | Done; refinement boundaries are fourth order, the wave of two holes converges (its 2.8 over 70 M was noise trailing the wave, section 10). Vacuum on blocks: refinement that follows the holes, outgoing-wave edges, two holes head-on, the wave and the ring-down | Large |
| 4 | Done, without a magnetic field. Gas on a stored metric that does not evolve: the fixed-metric tests of section 31 again, a star in a frozen metric | Medium |
| 5 | Done on the uniform grid; not on refined blocks, no moving star. Gas and metric together: a star at rest, its oscillations, its collapse to a black hole | Medium |
| 6 | Orbiting black holes: initial data with spin and momentum, the metric on per-block timesteps, a few orbits and a merger | Large |
| 7 | What a person sees: setup options, presets, view fields, tallies, docs, the paper | Medium |
| 8 | Neutron-star binaries, with a field; axisymmetric (R, z) runs. On a pod | Open |

Stage 4 does not depend on stages 2 and 3 and can be built beside them. Stages 1 to 5 are
perhaps three to five weeks of sessions; stage 6 as much again.

### Non-goals

- Replacing the fixed metric. A torus around a hole does not need Einstein's equations, and
  the closed-form metric is exact, free and costs no memory.
- Spacetimes that are not asymptotically flat (cosmology with a perturbed metric), and
  alternative theories of gravity.
- Neutrinos, a nuclear equation of state at finite temperature and its composition, radiation
  on a curved metric. The gas is section 31's: an ideal gas with or without a field. A cold
  polytrope with a thermal part is the one addition (stage 5).
- Waveforms good enough for data analysis. The aim is the physics shown correctly and measured
  to percent level, not phase errors of a hundredth of a radian over twenty orbits.
- Solving the constraints for arbitrary matter on the GPU. Initial data come from closed forms,
  from an ordinary differential equation, from one elliptic equation solved on the CPU in
  float64 (stage 6), or from a file (stage 8).
- Ray-traced images. The views show the coordinate grid.

## 2. Formulation

### Which form of the equations

Z4c ([Bernuzzi & Hilditch 2010][BH10]; [Hilditch et al. 2013][H13]): the conformal
decomposition of BSSN ([Shibata & Nakamura 1995][SN95]; [Baumgarte & Shapiro 1999][BS99]) with
one more field, $`\Theta`$, which makes the Hamiltonian constraint's violation a wave that
leaves the grid, and with damping terms ($`\kappa_1`$, $`\kappa_2`$) that make violations decay.
BSSN leaves that violation where it was made. In float32 every step makes some, so the choice
matters more here than in a float64 code. Z4c is BSSN plus a few terms, so stage 1 measures
both from one reference. CCZ4 is the alternative with the same properties; Z4c is preferred
because it is what the block-structured GPU codes nearest to this one run
([Daszuta et al. 2021][D21]; [Zhu et al. 2024][Z24]).

Fields, 22 in all: the conformal factor $`\chi = \gamma^{-1/3}`$, the conformal metric
$`\tilde\gamma_{ij}`$ (6, unit determinant), $`\hat K = K - 2\Theta`$,
$`\tilde A_{ij}`$ (6, trace-free), $`\Theta`$, $`\tilde\Gamma^i`$ (3), the lapse $`\alpha`$ and
the shift $`\beta^i`$ (3).

Gauge: the moving-puncture gauge ([Campanelli et al. 2006][C06]; [Baker et al. 2006][B06]),
which lets black holes sit on the grid with nothing cut out and move across it:

```math
\partial_t\alpha = \beta^i\partial_i\alpha - 2\alpha\hat K, \qquad
\partial_t\beta^i = \beta^j\partial_j\beta^i + \tfrac34\tilde\Gamma^i - \eta\beta^i ,
```

the shift in its integrated form, which needs no further field.

### What is stored

The departures from flat space, never the fields themselves: $`\chi - 1`$,
$`\tilde\gamma_{ij} - \delta_{ij}`$ and $`\alpha - 1`$; the other fields are already zero in
flat space. This is section 31's rule ("flat space plus a term, formed on its own") carried to
a stored metric, and it is what lets a weak field far from the source keep its bits. Every
expression in the shader is written in the departures: $`\tilde\gamma^{ij}`$ as
$`\delta^{ij}`$ minus a series or a cofactor form in the departure, $`1/\chi`$ as
$`1 - (\chi - 1)/\chi`$, and so on. The float64 reference is written the same way, so that
rounding it gives the shader's arithmetic.

Six `rgba32float` textures hold the 22 fields (two channels spare), in the uniform grid's
textures and in the block atlas. The Runge-Kutta step needs four such sets (the state, and
three that take turns as a stage's state, its rate and the sum of rates; a texture of this
format cannot be read and written in one pass): 384 bytes a cell, measured in stage 2, and
571 on blocks, which add a copy with ghost layers (stage 3); several times what the gas takes. The metric is most of a run's memory: a 2.5 GB budget holds 7
million cells ($`191^3`$), or 1700 blocks.

After each step the algebraic constraints are enforced, as every such code does:
$`\det\tilde\gamma = 1`$ and $`\tilde A_{ij}`$ trace-free, and $`\chi`$ and $`\alpha`$ kept
above small floors.

### Space and time

- **Fourth-order centered differences** for every derivative, the advection terms
  $`\beta^i\partial_i`$ included, with Kreiss-Oliger dissipation. Blocks carry two ghost
  layers, which is exactly a fourth-order centered stencil. The lopsided advection stencils
  and the sixth-derivative dissipation that fourth-order codes usually pair with it need three.
  Stage 1 measures in float64 whether two layers do (centered advection, fourth-derivative
  dissipation, which costs an order of accuracy in the dissipation term) or whether the blocks
  must grow to three for a run with an evolving metric. Second order throughout is the
  fall-back that needs nothing new from the grid, and stage 1 measures it too: it is enough for
  a star, not for an orbit.
- **Mixed derivatives need the cells across a block's edges and corners**, which the gas's
  passes never read without a field. With a field the tree already keeps edge neighbors
  (docs section 21). Stage 3 extends the texel lookup of `amr/assemble.wgsl` to corners for the
  metric's textures.
- **Time: the classical fourth-order Runge-Kutta step**, method of lines, one timestep for
  every block at first. The metric's speed limit is light's everywhere, so the step is
  $`\Delta t = C\,\Delta x_\text{finest}`$ with $`C`$ near 0.25 to 0.4, close to what
  relativistic gas already takes.
- **Coupling to the gas at second order.** The gas keeps its predictor-corrector. Within one
  step: the metric's first stage takes the stress-energy at $`t^n`$; the gas's predictor runs on
  the metric at $`t^n`$; the metric's second and third stages take the stress-energy of the
  half-step state; the gas's corrector runs on the metric of the third stage (at
  $`t^{n+1/2}`$); the metric's fourth stage takes the stress-energy of the new state. No pass
  runs twice, and the metric the fluxes see is time-centered.

### Edges of the box

Outgoing-wave (Sommerfeld) conditions on every field: at the outermost cells the right-hand
side is $`-v\,(x^i/r)\partial_if - v\,(f - f_\infty)/r`$ with one-sided differences, $`v`$ the
field's speed. They reflect at the percent level, so the box is made large with coarse blocks
(a root grid of side $`500M`$ to $`1000M`$ costs little on blocks). Reflecting faces take each
tensor component's parity, so a head-on collision runs in an octant and an orbit in half the
box.

### Refinement

Metric fields are not conserved quantities. A new fine block is filled by fourth-order
interpolation without limiting, a coarse ghost of a fine block the same, and a coarse cell
under fine ones takes their mean. No flux matching is needed for the metric; the gas keeps its
own. What is refined:

- **Around each black hole**: nested regions of fixed size per level, centered on the hole's
  tracked position ($`\dot x^i_\text{p} = -\beta^i(x_\text{p})`$, integrated on the CPU from a
  small readback, a few steps late, as the mesh's indicators are now). The rule "keep every
  block near a point mass at the finest level" (docs section 17) is the starting point; it
  gains a radius per level.
- **Around dense gas**: `refineDense`, as the star presets do.
- **Elsewhere**: fixed nested boxes out to the wave zone. Löhner's indicator on $`\chi`$ is
  tried, but smooth $`1/r`$ fields do not raise it, so fixed boxes are the expected answer.

### Gas on an evolving metric

Section 31's scheme reads its metric through one file, `gr/metric.wgsl`, written for
Kerr-Schild: $`H`$, $`l_\mu`$ and their gradients, with $`\sqrt{-g} = 1`$. An evolved metric
has none of that. Stage 4 adds a second implementation of the same interface, which returns
$`\alpha`$, $`\beta^i`$, $`\gamma_{ij}`$, $`\sqrt\gamma`$ and their first derivatives from the
stored fields, and changes what the general case needs:

- **Densitized variables.** The stored gas state becomes $`\sqrt\gamma`$ times section 31's
  $`(D, S_i, \tau)`$, and the face field $`\sqrt\gamma B^i`$, so that the divergence and
  constrained transport stay the grid's own. On Kerr-Schild $`\sqrt\gamma`$ is $`1/\alpha`$
  and section 31's state is recovered, which is the test.
- **An energy source.** The metric changes in time, so the energy equation gains the source in
  $`K_{ij}`$ and $`\partial_i\alpha`$ of the usual 3+1 form
  ([Banyuls et al. 1997][Ban97]). Energy is no longer conserved to rounding; the constraints
  measure the error instead.
- **The metric at a face** is the fourth-order mean of the cells along the face's normal, two
  on each side. The two cells that share a face read the same four cells in the same order, so
  their fluxes agree to the bit and conservation without stored fluxes holds as it does now.
  Across a refinement boundary the coarse cell forms the fine faces' metric from the fine
  cells, as it forms their gas states.
- **The stress-energy the metric needs**, $`\rho_\text{ADM}`$, $`S_i`$ and $`S_{ij}`$ of the
  normal observer, comes from the gas's primitives in the assemble pass, into two more
  textures (10 numbers).
- **Inside a black hole** the gas is not cut out by radius, since the hole moves. Where the
  lapse is below a threshold (0.2 to 0.3) the gas is held at the floor and its stress-energy
  left out of the metric's source.

The recovery, the Riemann solvers through the face's orthonormal frame, floors and cooling
are section 31's, with $`\gamma_{ij}`$ now a full symmetric matrix where Kerr-Schild's was a
rank-one change of the identity.

## 3. Single precision

No numerical relativity code runs in float32. Whether this one can is the plan's first
question, and it is answered in float64 with every operation rounded (`Math.fround`), as
section 31's was (`tests/unit/grmhd_f32.test.ts`), before any shader is written.

Measured in stage 1 (float64 against the same arithmetic with every operation rounded to
float32; runs of `tests/unit/z4c_long.test.ts`, fourth order, Z4c with
$`\kappa_1 = 0.02`$ unless said):

| Run | Float64 | Float32 | Verdict |
|---|---|---|---|
| Rates and constraints of a Kerr-Schild hole (spin 0.9, $`\Delta x = 0.1M`$) | $`10^{-7}`$, falling 15 times on halving | rates differ from float64 by under $`10^{-3}`$ | fourth order; rounding in a rate is far below the truncation of a coarse grid |
| One hole, octant, $`32^3`$ cells of $`M/4`$, $`1000M`$ | Hamiltonian rms beyond $`2M`$ at most 0.0130, 0.0108 at the end; horizon mass 0.999 | 0.0130, 0.0108, 0.999 | the same to four digits |
| The same with three-cell stencils (lopsided advection, sixth-derivative dissipation) | 0.0129 at most, 0.0081 at the end; horizon mass 0.894 and falling | the same to four digits | holds, no better |
| The same on $`40^3`$ cells of $`3M/16`$, $`300M`$ | 0.0160 at most, 0.0124 at the end | the same to four digits | the same |
| The same with the compensated update, $`300M`$ | | as without, to four digits | not needed |
| The same without damping ($`\kappa_1 = 0`$) | fails at $`280M`$ | fails at $`270M`$ | damping is required |
| The same at second order | fails at $`60M`$ | fails at $`60M`$ | fourth order is required at this resolution |
| The same with BSSN | constraint grows from $`100M`$, fails at $`620M`$ | the same | Z4c |
| Noise of $`10^{-10}`$ on flat space, 50 and 100 cells, 1000 crossings | Hamiltonian falls to $`10^{-12}`$; fields drift linearly to $`10^{-8}`$ | falls to $`10^{-11}`$; the same drift | pass |
| Gravitational wave of $`10^{-8}`$, 50 and 100 cells, 1000 crossings | error 5% and 3.5% of the amplitude; Hamiltonian $`2\times10^{-15}`$ | 4.5% and 2.5%; $`6\times10^{-12}`$ and $`3\times10^{-11}`$, level | pass: storing departures works |
| Gauge wave of 0.01, 50 cells, 1000 crossings | Hamiltonian 0.0037, phase error of order one | 0.0036, the same | the same |
| Gauge wave of 0.01, 100 cells, 1000 crossings | Hamiltonian $`3\times10^{-5}`$ | 0.25 and the wave ten times too large; already $`10^{-3}`$ at 100 crossings | **float32 fails**: the over-resolution rule below |
| Gauge wave of 0.01 with BSSN, 50 cells | fails at 280 crossings | fails at 650 | Z4c |
| Gauge wave of 0.1, 50 cells | grows a hundredfold by 100 crossings | the same | fails in both, as it does for conformal formulations in the literature |

Not measured: the shifted gauge wave; a spinning or moving hole; a box edge further than $`8M`$
(the horizon mass above swings between 0.91 and 1.00 with the edge that close, and the
measure itself is crude, from the fields along one axis); the published pass criteria of the
testbeds to the letter; the compensated update beyond $`300M`$. At cells of $`M/2`$ a quick
run to $`150M`$ held the hole only with the three-cell stencils, and not smoothly.

What was expected beforehand, with what the table says of each:

- **Second derivatives are where bits are lost.** Differencing a field of size $`u`$ that
  varies over a length $`L`$ on cells of $`\Delta x`$ leaves a rounding error of about
  $`\epsilon\,u/\Delta x^2`$ in a second derivative of size $`u/L^2`$: a relative error of
  $`\epsilon\,(L/\Delta x)^2`$, with $`\epsilon = 6\times10^{-8}`$. At 30 cells per scale
  length that is $`5\times10^{-5}`$; at 300 it is $`5\times10^{-3}`$. Storing departures from
  flat space is what makes $`u`$ the size of the field's variation and not one. The rule that
  follows is unusual: a smooth region must not be over-resolved. Nested boxes around a hole
  keep $`r/\Delta x`$ between about 8 and 64 at every level, which is the comfortable range.
- **The noise is constraint violation made at every step**, at every point. That is the
  "robust stability" testbed of [Alcubierre et al. (2004)][AwA1] and
  [Babiuc et al. (2008)][AwA2], with a noise amplitude set by the arithmetic and some $`10^3`$
  times larger than the testbed's. A formulation that passes it with damping is the first
  requirement.
- **The state's own update** adds $`\Delta t`$ times a rate to a stored number $`10^5`$ times
  in a long run, and each addition rounds. If that random walk shows in stage 1, the
  integrator's accumulator carries the lost low bits (compensated summation; the face fields of
  MHD already keep such a compensation, docs section 21), at the cost of one more copy of the
  fields.
- **Waves are large enough.** At $`100M`$ from an equal-mass merger the wave's strain is near
  $`10^{-3}`$, a tenth of the static departure $`M/r`$ it rides on, so float32 holds it to
  about six digits of its own size.
- **A star's balance** is the gradient of $`\alpha - 1`$ against the pressure gradient, the
  same subtraction as a Newtonian star's, for which the code has its well-balanced
  reconstruction and settled initial states (docs sections 8 and 16). Stage 5 measures the
  drift of a star at rest and decides whether the relativistic star needs the same.

The first point is confirmed and is the one limit found: a smooth wave on 100 cells a
wavelength loses to rounding within a few hundred crossings where 50 cells do not, so the
refinement criterion of stage 3 must also coarsen what is over-resolved. The second is
confirmed for Z4c with damping. The third did not show: the compensated update changed nothing
and is dropped, which saves a copy of the fields.

## 4. Stage 1: the float64 reference, and float32's limits

`src/reference/z4c.ts`: the right-hand sides of Z4c and BSSN in the stored (departure) form,
the constraints, the gauge, dissipation and the Runge-Kutta step on a uniform grid with periodic
or outgoing-wave edges, in one, two and three dimensions; a switch that rounds every operation.
Unit tests:

- the constraints and the right-hand side of exact stationary data vanish to the stencil's
  order (Schwarzschild in isotropic and in Kerr-Schild coordinates, the latter from
  `src/reference/gr_metric.ts`);
- the testbeds: robust stability, the linear wave, the gauge wave and the shifted gauge wave,
  for 1000 crossing times, with their published pass criteria;
- a single puncture in one octant at a coarse resolution: the lapse collapses, the slice
  settles to a trumpet, the constraints stay bounded;
- each of these again with rounding, with two and with three ghost layers' worth of stencil,
  at second and at fourth order, with BSSN and with Z4c, with and without the compensated
  update.

Results (2026-12-10; the table is in section 3). The reference is `src/reference/z4c.ts`
over the kernel `src/reference/z4c_kernel.ts`; its float32 twin `z4c_kernel_f32.ts` is
generated from it by `npm run gen`. Fast checks are `tests/unit/z4c.test.ts`; the long runs
are `tests/unit/z4c_long.test.ts`, which run only when `Z4C_CASE` names one.

- **Go.** One black hole is held for $`1000M`$ on $`32^3`$ cells of $`M/4`$ in float32 with
  the Hamiltonian constraint bounded near 0.01, and float32 matches float64 to four digits in
  every black-hole run made.
- **Formulation:** Z4c with $`\kappa_1 = 0.02`$, $`\kappa_2 = 0`$; 1+log slicing and the
  integrated Gamma driver with $`\eta = 2/M`$. BSSN and undamped Z4c both lose the hole.
- **Order:** fourth. Second order loses the hole by $`60M`$ at $`M/4`$.
- **Ghost layers:** two. Centered advection and fourth-derivative dissipation with
  $`\sigma = 0.2`$ hold the hole at $`M/4`$ as well as the three-cell stencils do, so the
  blocks keep their two layers. The three-cell stencils remain in the reference in case
  moving holes (stage 3) need them.
- **Compensated update:** not used.
- **The limit to carry forward:** no more than about 50 cells across the shortest scale of a
  smooth field over hundreds of crossing times.
- Not done here: the shifted gauge wave, and the testbeds' published pass criteria checked to
  the letter (see stage 2's results for both).

## 5. Stage 2: vacuum on the GPU, uniform grid

- The six textures, the right-hand-side pass, the Runge-Kutta combination passes, the
  algebraic constraints, the constraint norms as a reduction, outgoing-wave and reflecting
  edges, all in `src/gr/z4c*.wgsl` behind `physics.metric.evolve`.
- The right-hand side is long (some thousands of operations a cell). It is split into passes
  only if a single shader will not compile or runs slowly; the Ricci tensor is the natural
  cut.
- Tests `nr-*`: the testbeds against the float64 reference run with rounding, to a few units
  of rounding after 20 steps and by their own criteria after 1000 crossing times; a single
  puncture in an octant held for $`1000M`$ with the Hamiltonian constraint's norm bounded and
  the horizon's mass (stage 3's measure) within 1%; convergence at the order chosen.
- Measured: cell updates per second, and the memory per cell. These decide what stage 6 can
  afford.

Results (2026-12-11, RTX 3080, Chrome):

- **How it is built.** `src/gr/z4c.ts` (`MetricGpu`) steps four sets of six textures with two
  compute passes: the rate of every cell, and a sum $`a + s\,b`$ with the algebraic
  constraints after it where the reference enforces them; 11 passes a step. The arithmetic of
  a cell is not written by hand: `tests/unit/trace_wgsl.ts` runs the reference kernel's
  per-cell functions once on symbols, with every loop unrolled, and writes what was computed
  as straight-line WGSL (`gr/z4c_rate.wgsl`, 4400 statements and 270 texel reads;
  `z4c_con.wgsl`; `z4c_enforce.wgsl`; made by `npm run gen` and checked by the unit tests).
  One shader holds the whole right-hand side; no split was needed. The textures hold no ghost
  cells: a read past an edge is folded back by the edge's rule (`gr/z4c.wgsl`), in the order
  the reference fills its ghost layers. The constraints' norms are a reduction
  (`gr/z4c_norms.wgsl`).
- **Against the reference** (`nr-reference`): after one step the GPU's fields differ from the
  float32 reference's by about one unit of rounding, after 20 steps by 7 to 25, on a gauge
  wave, on noise in every field with the full gauge, and on a black hole with mirror and
  outgoing edges.
- **Testbeds, 1000 crossing times at 50 cells** (`nr-gauge-wave`, `nr-linear-wave`,
  `nr-robust`): as the float32 reference in each. The gauge wave keeps its size within 5%
  with the Hamiltonian constraint at 0.006, and converges at order 3.95 between 25 and 50
  cells. The wave of $`10^{-8}`$ ends 2% off the exact one. The noise decays.
- **One black hole, $`1000M`$** (`nr-puncture`, $`32^3`$ cells of $`M/4`$ in an octant): the
  Hamiltonian constraint beyond $`2M`$ at most 0.0130 and 0.01083 at the end, the lapse at the
  hole 0.0351, the horizon mass 0.9993: the reference's numbers. 24 seconds.
- **Speed and memory** (`nr-speed`): 14.7 and 14.9 million cells stepped a second at $`64^3`$
  and $`128^3`$ (a step being all four stages); 384 bytes a cell. A $`128^3`$ box takes
  0.14 s a step, so $`1000M`$ at cells of $`M/8`$ is about 40 minutes.
- **Not done.** The option `physics.metric.evolve`: nothing in `Sim` knows `MetricGpu` yet,
  and an option with nothing behind it in the page would mislead; it comes with stage 4, where
  the gas first reads a stored metric. The shifted gauge wave: its exact solution has a shift
  that changes in time under harmonic coordinates, which neither a held shift nor the Gamma
  driver follows, so it does not test this gauge; dropped. The testbeds' published pass
  criteria were not checked to the letter: the tests compare with the references of stage 1.
  Only one GPU and browser were tried; shader compile time was not measured on its own (the
  first test, three setups with both pipelines compiled, takes 5.5 s in all).

## 6. Stage 3: vacuum on blocks, and waves

- The metric's textures in the atlas; corner and edge neighbors for its stencils;
  prolongation and restriction (fourth order and the mean as first built; one order above
  the scheme's since, see the results); the fields carried through a re-mesh.
- The tracked position of each hole, and the nested refinement around it.
- Brill-Lindquist data, which is in closed form: any number of holes at rest,
  $`\psi = 1 + \sum m_a/2|x - x_a|`$.
- The wave: the Weyl scalar $`\psi_4`$ from the fields the right-hand side already forms, in a
  pass of its own run only when asked; sampled on spheres by the CPU and projected on the
  spin-weighted harmonics of $`l = 2`$.
- A black hole's mass and spin. First the simplest measure that works (the area of the
  surface where the expansion of outgoing light changes sign, searched as a radius per
  direction from the tracked position on the CPU); a full horizon finder only if that fails.
- Tests: a single hole on five levels as on the uniform grid; a hole given a push by the gauge
  crossing a refinement boundary without a lasting kick in the constraints; two equal holes
  head-on from rest, in an octant, with the radiated energy against the published value for
  the same separation; the ring-down's frequency and decay against the least-damped mode of a
  Schwarzschild hole, $`M\omega = 0.3737 - 0.0890\,i`$; fourth-order convergence of the wave.

### Results (done 2026-12-11)

- **What was built.** `src/gr/z4c_blocks.ts` (`MetricBlocks`): the 22 fields on an octree of
  blocks of $`16^3`$ cells (`src/gr/z4c_mesh.ts`), every leaf a slot of six atlas textures. It
  is the metric's own tree and atlas, not the gas's (`amr/`): the gas's tree balances across
  faces and carries the gas's ghost layout, and the metric needs neighbors across edges and
  corners too. Joining the two is stage 5's. Each Runge-Kutta stage is three passes: fill (the
  state with two ghost layers, a ghost read by lookup in the tree: the same level copied, a
  finer or a coarser leaf by the fifth-degree polynomial through $`6^3`$ of its cells, see
  "Refinement boundaries" below; the box's edges as on the uniform grid), rate, and sums. One timestep
  for all blocks, half the finest cell. A re-mesh is the fill pass reading the old tree and
  writing the new leaves. 571 bytes a cell (four state sets and the ghosted one).
- **One level is the uniform grid** (`nr-blocks-uniform`): the same bits after 20 steps, when measured. On Chrome 159 and Apple metal-3 (relaxed math, 2026-12) the two modules round the same text differently: under 1 unit of float32 rounding after 1 step, spread evenly over every distance from a face between blocks, 24.5 after 20. The test now looks for a wrong ghost where one would show, at the faces after 1 step.
- **One hole on six levels** (`nr-blocks-hole`, an octant of side $`128M`$, cells of $`4M`$ at
  the edge and $`M/8`$ at the hole, 43 blocks, $`200M`$ in 20 s): the Hamiltonian constraint
  beyond $`2M`$ at most $`10.8\times10^{-6}`$, the horizon's mass within 0.88% of 1 throughout.
  27 million cells stepped a second.
- **The hole's place and mass** (`src/gr/z4c_holes.ts`). The place follows
  $`dx/dt = -\beta`$, read by a probe pass (cubic interpolation in the finest leaf) twice a
  step of the tracker; the mesh is nested cubes about it and is built again when the set of
  leaves changes. The mass is $`\sqrt{A/16\pi}`$ of the surface where the expansion of outgoing
  light vanishes, found as one radius per direction about the tracked place from the probed
  metric and extrinsic curvature (the surface's own tilt is neglected: right for a round
  horizon, approximate for the two just merged). At cells of $`M/4`$ it reads 0.91, at
  $`M/8`$ 0.991, at $`M/16`$ of a hole of half the mass 0.990 of the true value.
- **A hole pushed across the mesh** (`nr-blocks-push`): a hole $`0.03M`$ off the plane where
  blocks of all levels meet, pushed through it by a shift of 0.4 that falls off within a few
  $`M`$, against the same hole not pushed. It crosses, the mesh is rebuilt twice; its
  Hamiltonian constraint ends at $`7.07\times10^{-5}`$ against $`7.09\times10^{-5}`$, its
  largest from $`10M`$ on is $`9.1\times10^{-5}`$ against $`9.3\times10^{-5}`$, and the two
  masses agree to 0.007%. This is a push by the gauge, with re-meshes under the hole; it is
  not a hole with momentum, which needs Bowen-York data (stage 6).
- **A floor on $`\chi`$** ($`10^{-5}`$, with the algebraic constraints) was needed: a
  puncture at some offsets from the cells (0.03 of a cell of $`M/8`$) undershot
  $`\chi`$ below zero within $`3M`$ and the run blew up. The plan's "kept above small floors"
  had not been done in stage 2; the uniform-grid tests are unchanged by it.
- **Two holes head-on** (`nr-head-on`; Brill-Lindquist data $`8.6M`$ apart, model BL1 of
  [Sperhake 2007](https://doi.org/10.1103/PhysRevD.76.104015), octant of side $`128M`$, seven
  levels with cells of $`M/16`$ at the holes and $`M/2`$ within $`44M`$, about 310 blocks,
  $`220M`$ in 4 minutes on an RTX 3080). The Weyl tensor's electric and magnetic parts are a
  pass of their own (`gr/z4c_weyl.wgsl`, generated like the rate), probed on a sphere and
  contracted with the tetrad on the CPU. Measured against published:

  | | here | published |
  |---|---|---|
  | Energy radiated, $`l = 2, m = 0`$, at $`40M`$ | 0.0546% of $`M`$ | $`0.0553 \pm 0.0008`$% (0.0522% without the initial burst) |
  | Ring-down $`M\omega`$ | $`0.376 - 0.0881\,i`$ | $`0.3737 - 0.0890\,i`$ |
  | Each hole's horizon mass at $`10M`$ | 0.5095 | 0.5145 |
  | Common horizon first found | $`50M`$ | |
  | Final horizon mass | 0.985 | 0.9994 (what is left) |

  The parts of $`\psi_4`$ that the symmetry forbids are $`10^{-21}`$ (imaginary) and
  $`10^{-7}`$ ($`m \ne 0`$) against a peak of $`3.8\times10^{-4}`$. The final horizon mass
  drifts down from 0.984 at $`60M`$: the horizon is found on cells of $`M/16`$ with the
  simple finder, and its error is the largest of the table.
- **Refinement boundaries: fourth order, after a correction** (2026-12-11). The first
  version filled a ghost cell from a finer leaf with the mean of the eight cells over it and
  from a coarser leaf with a cubic. The mean is second order for values at cell centers, and
  the cubic's error, $`O(h^4)`$ in a ghost cell and zero in the cell beside it, is divided by
  $`h^2`$ in the second derivatives the equations take: a gauge wave crossing one split block
  (`nr-blocks-convergence`) converged at order 3.07. Both are now the polynomial of degree five
  through six cells along each axis: centered where six cells of the other level are there,
  and taken on the side that has them where they are not (a coarse cell under finer leaves is
  never used to fill a fine ghost, which would cost $`6^3`$ reads for each of $`6^3`$; a
  ghost beside its own leaf takes the six cells on the far side). The same wave now converges
  at order 3.70 and 3.61 between blocks of 8, 12 and 16 cells, as the same blocks unsplit do
  (3.79, 3.78; the dissipation's own error is third order and small), with an error 6% below
  theirs. The single hole runs at 27 million cells a second, against 29 million before (a
  ghost reads 216 cells where it read 64 or 8, and looks its leaf up once a block, not once a
  cell).
- **Convergence of the wave of two holes: about order 2.8 over 70 M** (since found to be noise trailing the wave, section 10: "The order of the two holes' wave") (`nr-wave-convergence`; holes
  $`2.303M`$ apart, $`\psi_4`$ at $`20M`$ for $`70M`$). The test as first written compared
  three meshes that were not the same shape: with blocks of 16 cells and 2, 3 and 4 root
  blocks, each mesh refined different regions, and the ratio of the differences was 2.38. It
  now runs one tree with blocks of 8, 12 and 16 cells a side (cells in the ratio
  $`1 : 2/3 : 1/2`$), the mesh held still. On that mesh the old ghost cells gave a ratio of
  2.92, and the new ones 3.80: the waves differ by 5.5% and 1.45% (root mean square), where
  fourth order gives 5.94, third 4.11 and second 2.86. The radiated energies are 0.0747,
  0.0738 and 0.0740%. What is left is not the refinement boundaries (above). Not found; the
  suspects are the punctures, where the fields are not smooth and $`\chi`$ sits on its floor,
  and the coarsest of the three, whose holes are 8 cells across. Stage 6's phase errors over
  orbits depend on it: to be measured there with the finer pair of a triple.
- **Not done or not checked.** The magnetic part of the Weyl tensor is tested only to vanish
  where it should (a hole at rest, the head-on collision): its sign has no test yet and needs
  a spinning hole or an orbit. No spin measure. The outgoing-wave edges are the uniform
  grid's; no run looked for reflections off them. Per-block timesteps are stage 6's. One GPU
  and browser.

## 7. Stage 4: gas on a stored metric

Independent of stages 2 and 3: the fields are filled once from a closed form and not evolved.

- The second implementation of the metric interface, the densitized state, the energy source,
  the face metric, the stress-energy textures (section 2).
- Tests: section 31's `gr-bondi`, `grmhd-bondi`, `gr-torus`, `grmhd-torus` and `gr-hllc`
  (the (R, z) tests wait for stage 8), with the Kerr-Schild metric sampled into the
  stored fields, within their own bounds and close to the closed-form runs (the difference is
  the fourth-order face mean against the exact face value). A star of
  Tolman-Oppenheimer-Volkoff in its own frozen metric (the Cowling approximation): its central
  density held, its radial mode's frequency against the published Cowling value
  ([Font et al. 2002][F02]).
- A cold polytrope with a thermal part, $`p = K\rho^\Gamma + (\Gamma_\text{th} - 1)\rho
  \varepsilon_\text{th}`$, if the ideal gas alone cannot hold the star's surface; the floors of
  section 31 with a density that follows the star, not $`r^{-3/2}`$.

### Results (done 2026-12-11, without a magnetic field)

- **What was built.** A second implementation of the metric's interface inside
  `gr/metric.wgsl`: with `GR_STORED` (the `<relativity>` slot), "here" is a lapse, a shift, a
  spatial metric, its inverse and $`\sqrt{-g}`$, read from three textures that hold
  $`\alpha - 1`$, $`\beta^i`$ and $`\gamma_{ij} - \delta_{ij}`$ at the cell centers
  (`src/gr/stored.ts`; shared bindings 90 to 92). `gr_at`, `gr_face`, the products with the
  metric, `gr_kin`, the source, the timestep's acceleration and the held cells each take the
  branch of the run's metric; the closed-form Kerr-Schild branch is untouched, and section
  31's tests give the numbers they gave. In `hydro/sr.wgsl` the state and the fluxes are
  section 31's times $`\sqrt{-g}`$ (the "densitized" state: the grid's own divergence then
  conserves them), the conversion to the normal observer's quantities divides by it, and the
  wave speeds are $`\alpha\lambda - \beta^n`$ with $`\gamma^{nn}`$. The HLLC solver
  (`hydro/riemann/gr_hllc.wgsl`) builds its orthonormal frame at a face from any metric.
  `SimConfig.metric.stored` takes a function of position, or `'kerr-schild'` to sample the
  hole's own metric.
- **The face metric** is the mean of two cells on each side along the normal, weights
  $`(-1, 9, 9, -1)/16`$, formed from the stored departures, the same sum from both cells that
  share the face. **The source** is
  $`\sqrt{-g}\,[-wW^2\partial_i\alpha/\alpha + (wW/\alpha)u_k\partial_i\beta^k + \tfrac12 w\tilde u^j\tilde u^k\partial_i\gamma_{jk}] + p\,\partial_i\sqrt{-g}`$
  with fourth-order centered differences of the stored fields.
- **The energy** kept is section 31's, $`\sqrt{-g}\,(-T^t{}_t - \rho u^t)`$, the energy at
  infinity, which a metric that does not change in time conserves exactly and which has no
  source. The plan's Valencia $`\tau`$ with its source in $`K_{ij}`$ and $`\partial_i\alpha`$
  is not built: it is needed only once the metric evolves, and is stage 5's first step (the
  two are related by $`\tilde E = \alpha\tilde\tau + (\alpha - 1)\tilde D - \beta^i\tilde S_i`$).
- **Section 31 again on stored Kerr-Schild** (`gr-stored-bondi`, `gr-stored-torus`):

  | | stored | closed form |
  |---|---|---|
  | Bondi, mean density error at $`64^3`$, HLLE | 0.03879% | 0.03866% |
  | the same, HLLC | 0.03901% | 0.03888% |
  | Bondi, error at $`32^3`$ over $`64^3`$ | 5.27 | |
  | Bondi, rest mass through the horizon | +0.382% | +0.381% |
  | Torus, density change at $`128^3`$ after one turn | 4.441% | 4.422% |
  | Torus, rest mass | $`-1.34\times10^{-4}`$ | $`-1.40\times10^{-4}`$ |
  | Torus, cells on a floor | 2 | 0 |

  The Bondi run with its inner cells held where the stored lapse is below 0.612 (its value at
  $`1.2M`$), in place of a radius, gives the same error.
- **A star in its own frozen metric** (`gr-tov`; `src/reference/tov.ts` integrates the star
  and gives it in isotropic coordinates; $`p = 100\rho^2`$, central density
  $`1.28\times10^{-3}`$, $`1.4\,M_\odot`$, the model of
  [Font et al. 2002](https://doi.org/10.1103/PhysRevD.65.084024); the ideal gas with
  $`\gamma = 2`$ and its energy equation, started on the polytrope; air at $`10^{-8}`$ of the
  central density; floors constant in space):

  | | $`64^3`$, 1200 (16 periods) | $`128^3`$, 600 | published (their Table I, fixed spacetime) |
  |---|---|---|---|
  | Cells per radius | 21.7 | 43.3 | |
  | Central density, largest departure | 1.9% | 1.05% | |
  | Central density at the end | $`-0.14`$% | $`+0.01`$% | |
  | Rest mass | $`+1.2\times10^{-4}`$ | $`+2.1\times10^{-5}`$ | |
  | Fundamental mode | 2.663 kHz | 2.663 kHz | 2.696 kHz |
  | First overtone | (4.36 and 4.65) | 4.504 kHz | 4.534 kHz |
  | Second overtone | 6.20 kHz | 6.165 kHz | 6.346 kHz |

  No perturbation is put in: the oscillation is the one the truncation error at the center and
  the surface starts, as in that paper. The frequencies are the peaks of a least-squares
  spectrum of the central density; a run of 600 resolves 0.34 kHz, so the 1.2% difference of
  the fundamental is within what the run's length can tell.
- **Not done.** A magnetic field on a stored metric (`mhd/rel.wgsl`, the HLLD frame and the
  field's source are written on Kerr-Schild's $`H`$ and $`l`$): `grmhd-bondi` and
  `grmhd-torus` were not run again, and `Sim` refuses a field with a stored metric. Blocks: the
  stored metric is on the uniform 3D grid only. The stress-energy textures
  ($`\rho_{\rm ADM}`$, $`S_i`$, $`S_{ij}`$): nothing reads them until stage 5, where they can
  be tested against the constraints of the star, so they are left to it. The setup option
  `physics.metric.evolve` and anything in the page (stage 7): a stored metric is reached from
  `SimConfig` only. A thermal part for a cold star was not needed for this one. Cells whose stored lapse is
  below `metric.lapseFloor` are held as they are, like the excised sphere's; the gas is not
  brought to a floor there, which is what an evolving lapse will want (stage 5).

## 8. Stage 5: gas and metric together

- The interleaved step of section 2. The stress-energy into the right-hand side, with
  $`8\pi`$ in the units $`G = c = 1`$; `physics.metric.mass` no longer sets the scale, the
  gas does.
- Initial data: the star from its ordinary differential equations in isotropic coordinates,
  integrated on the CPU in float64; several stars far apart superposed, which violates the
  constraints slightly and is where the damping earns its place.
- Tests `nr-star-*`: a stable star for ten dynamical times with the central density's drift
  and the constraints bounded; its fundamental radial mode against the published full-relativity
  frequency, which differs from the Cowling one by nearly a factor of two and so tests the
  coupling; a star on the unstable branch migrating to the stable one or, pushed inward,
  collapsing: the lapse falls, a horizon appears with the star's mass, the gas inside is held
  at the floor and the run goes on; a star moving across the grid at 0.1 through refinement
  boundaries.

### Results (2026-12-11)

Done on the uniform grid, `MetricGpu` with a `Sim` on the same cells (`src/gr/coupled.ts`,
`GasAndMetric`); reached from `SimConfig` and the tests only.

- **The step: each held in turn, not interleaved.** Section 2's interleaving puts the metric's
  stages between the gas's predictor and corrector, inside the gas's passes. What was built
  instead is Strang splitting, second order as well, with the two solvers left whole: the
  metric half a step with the gas's conserved state held, the gas a whole step on the metric
  of mid-step, the metric half a step (two halves that meet are one step). What the gas weighs
  is found again before each Runge-Kutta rate from the held conserved state and that stage's
  own metric (`gr/z4c_stress.wgsl`): $`\rho = (\tau + D)/\sqrt\gamma`$, $`S_i`$ the momentum
  over $`\sqrt\gamma`$, $`S_{ij} = S_i S_j/(\rho + p) + p\,\gamma_{ij}`$, with
  $`\sqrt\gamma = \chi^{-3/2}`$. Both take one fixed step, a quarter of a cell
  (`SimConfig.dtMax` holds the gas to it; its own limit must not be the smaller one, so its
  Courant number is 0.8).
- **Matter in the metric's equations**, added to the generated kernel's rates by hand
  (`gr/z4c.wgsl`, `z4c_matter_rate`), which leaves the kernel the vacuum one:
  $`\partial_t \hat K \mathrel{+}= 4\pi\alpha(S + \rho)`$,
  $`\partial_t \Theta \mathrel{-}= 8\pi\alpha\rho`$,
  $`\partial_t \tilde A_{ij} \mathrel{-}= 8\pi\alpha\,(\chi S_{ij})^\text{TF}`$,
  $`\partial_t \tilde\Gamma^i \mathrel{-}= 16\pi\alpha\,\tilde\gamma^{ij} S_j`$, and
  $`16\pi\rho`$ and $`8\pi S_i`$ off the constraints. Without gas the shader is as it was
  (a constant switches the terms out).
- **The gas's energy stays section 31's**, the energy at infinity times $`\sqrt{-g}`$, not the
  Valencia $`\tau`$ this plan first named. In a metric that changes it has a source,
  $`-\tfrac12\sqrt{-g}\,T^{\mu\nu}\partial_t g_{\mu\nu}`$ (`gr/metric.wgsl`, `gst_source_t`),
  read from three more textures that hold the rates of the lapse, the shift and the spatial
  metric: the metric's own right-hand side at mid-step, exported with the fields
  (`gr/z4c_export.wgsl`). The fluxes and the other sources are stage 4's, unchanged.
- **A plane of symmetry.** The stored metric is mirrored with the gas (the shift's component
  along the axis and the metric's mixed components change sign below the plane), so a star
  can be run as one octant, at an eighth of the cost.
- **A star at rest, and its radial mode** (`nr-star`; 1.4 solar masses, $`p = 100\rho^2`$,
  central density $`1.28\times10^{-3}`$; one octant of side 24, three radii, at $`64^3`$,
  21.7 cells a radius; to $`t = 1200`$, 5.9 ms; 5 minutes a run). At rest the central density
  stays within 3.5% (it settles 2% low and rings at 1% about that), the rest mass within
  0.010%, the Hamiltonian constraint falls from $`2.1\times10^{-4}`$ to
  $`3.1\times10^{-5}`$ and stays, and the least lapse stays within 0.004 of the star's 0.670.
  What it rings at, unpushed, is the first overtone, 3.81 kHz against the published 3.958.
  With the pressure lowered by 1% the fundamental mode is the largest line, at **1.441 kHz
  against the published 1.450** ([Font et al. 2002](https://doi.org/10.1103/PhysRevD.65.084024),
  table II; the same star in a fixed metric, stage 4, rings at 2.66 kHz, so this tests the
  coupling).
  Since 2026-12-16 the test runs the star at rest to $`t = 300`$ and pushed to 900 (the two
  runs to 1200 took 50 minutes on Apple metal-3, 116 ms a step; now 24.8): at rest the drift
  is at most 2.6%, the rest mass within 3e-6, the constraint 2.1e-4 to 3.1e-5; pushed, the
  fundamental mode is still at 1.441 kHz.
- **The box must be large.** The same star in a box that ends 1.5 radii from the center, at
  either resolution tried (21.7 and 43 cells a radius, whole or as an octant), rings louder
  and louder: the fundamental mode grows from 6% to 12% in $`t = 1000`$ and the run then
  fails. Halving the step changed nothing. With the edge at three radii it does not grow. So
  it is the outgoing-wave edge so near the star (the fields there are not yet $`1/r`$ falling
  to a constant, which the edge assumes), not the splitting. Not studied further; refinement
  (below) is what puts the edge far away at an affordable cost.
- **Collapse to a black hole** (`nr-star-collapse`; the star of central density
  $`8\times10^{-3}`$ on the unstable branch, mass 1.447, with its pressure lowered by 2%; one
  octant of side 8 at $`64^3`$, 34 cells a radius; to $`t = 100`$ in 100 s). The central
  density rises ninefold by $`t = 45`$ as the lapse falls from 0.274 to 0.1; a horizon is
  first found at $`t = 51.9`$ (0.26 ms) with mass 1.32 and has **1.452 at its largest, 0.33%
  from the star's mass**; the run goes on, the central lapse falling to 0.011, and at
  $`t = 100`$ the horizon's mass is 1.424 (1.6% low and falling slowly, as a single hole's
  does at 34 cells across) and the Hamiltonian constraint is 0.028. Gas where the lapse is
  below 0.1 is replaced by gas at the floors (`hydro/update.wgsl`): without that the run
  failed at $`t = 71`$ (at 17 cells a radius), the density inside having grown 112-fold as the slices stretched.
  The lapse reaches 0.1 at $`t = 46`$, before a horizon is found (it is looked for only once
  the lapse is below 0.15, every 20 steps), so some gas is removed before it is known to be
  inside; the mass the horizon then has says little was lost. Published: a horizon at 0.21 ms
  for a 1% push of a different kind, so the times are not compared.
- **The same star left alone** also collapsed here (at 17 cells a radius, some 12 later than the pushed one),
  where the published run migrates to the stable branch: which way it goes is set by the
  sign of the discretization's own push, and ours is inward. Not a test.
- **Gas and metric together on refined blocks** (2026-12-11; `GasAndMetricBlocks` in
  `src/gr/coupled.ts`). The trees stay two: the gas on its blocks (`amr/amr_sim.ts`), the
  metric on its own (`gr/z4c_blocks.ts`), over the same box and the same root blocks, and each
  reads the other where its own cells are. The metric's mesh is built from the gas's (every
  block the gas splits is split, so the metric is nowhere coarser; its own balance across edges
  and corners may split a few more) and is rebuilt when the gas re-meshes. What the gas weighs
  is sampled at the metric's cells from the gas's leaves (`gr/z4c_blocks_stress.wgsl`: the
  cell itself at the same level, the cell and its slopes where the gas is coarser, the mean
  of the cells over it where the gas is finer). The metric and its rate are sampled from the
  metric's leaves at every texel of the gas's atlas, ghost cells included
  (`gr/z4c_blocks_export.wgsl`: copied where a metric cell sits there, a cubic through
  $`4^3`$ of the leaf's cells where the metric is finer), into textures laid out as the gas's
  state, which the gas reads as stage 4's stored metric, its stencils held inside the block's
  own texels. The step is the uniform grid's: the metric half a step, the gas a whole one, the
  metric half a step, every block of both on one timestep, a quarter of the finest cell. No
  plane of symmetry on blocks yet, so these runs are whole stars.
- **Two things the block passes lacked**, found by the star not holding: the energy's source
  where the metric changes (it was in the uniform grid's update only), without which the
  star's first overtone grew until the lapse swung by 0.1 at $`t = 130`$; and, for passes that
  find the metric by place alone, the block the place is in, which a stored metric needs.
- **A star at rest on blocks, and its radial mode** (`nr-star-blocks`; the star of `nr-star`
  with its pressure lowered by 1%, a box of side 96 with the edge six radii away, cells of
  0.375 where the gas is denser than a thousandth of the central density and 0.75 and 1.5
  beyond, 176 blocks each of gas and metric; to $`t = 700`$ in 8 minutes). The central density
  stays within 6.7% (the 1% push rings at 3%), the rest mass within 0.0044%, the Hamiltonian
  constraint falls from $`9.9\times10^{-6}`$ to $`1.5\times10^{-6}`$, and the fundamental
  mode is at **1.454 kHz against the published 1.450**. The uniform octant found 1.441 kHz
  with the edge at three radii and the same cells at the star.
- **A star moving at 0.1** (`nr-star-moving`; the same star boosted along $`x`$:
  `boostedStar` in `src/reference/tov.ts` gives the boost of the star's metric as a slice,
  with the shift and the extrinsic curvature that has, and the gas's velocity for the slice's
  observers; started at $`x = -10`$ on the mesh above, which follows it, to $`t = 200`$).
  Its center moves forward at every sample, 12.0 in all, across one re-mesh of the gas that
  the metric follows (204 blocks, then 232); the rest mass stays within 0.0009%, the largest
  density within 5.3%; the Hamiltonian constraint, $`4.1\times10^{-5}`$ in the data, rises to
  $`6.8\times10^{-4}`$ in the first steps and falls to $`9.8\times10^{-5}`$. The speed in the
  coordinates is not 0.1: the shift of the boost relaxes in a time $`1/\eta`$ to the one the
  Gamma driver wants, and the center then moves at 0.044 rising to 0.067. The gas's momentum
  along $`x`$ over its rest mass falls from 0.0846 to 0.0760 over the run; that number is not
  conserved in coordinates that change, and no test here says how much of the fall is error.
  The refined region is carried with the star (the gas refines where it is dense), so the star
  crosses block faces and the mesh changes under it, but it does not cross a fixed boundary
  between levels.
- **The collapse at half and twice the resolution** (`nr-star-collapse-resolutions`; $`32^3`$
  and $`128^3`$, 17 and 68 cells a radius, the second 42 minutes beside another run). A
  horizon is first found at $`t = 58.8`$, 51.9 and 50.6 at the three resolutions (looked for
  every 1.25, 0.6 and 0.3): the differences, 6.9 and 1.3, fall by 5.5 for a halving of the
  cell. Its mass at its largest is 1.460, 1.452 and 1.456 against the star's 1.447 (0.88%,
  0.33%, 0.59%: not falling with the cell, so what is left is not resolution alone), and at
  $`t = 100`$ 1.429, 1.424, 1.425. The largest Hamiltonian constraint, at the center where
  the slices stretch, rises with resolution (0.021, 0.028, 0.038).
  Since 2026-12-16 the test runs 32^3 alone (1 minute; a horizon at 57.5, mass at its largest
  1.459, at the end 1.424): 128^3 took about 1.8 hours on Apple metal-3, and the multigrid
  wants a power of two, so nothing between 64 and 128.
- **Not done.** A magnetic field with an evolving metric (none on a stored metric yet:
  section 7). The Valencia $`\tau`$ (see above). The migration of an unstable star to the
  stable branch. Two stars, or stars superposed. A star crossing a fixed boundary between
  levels (the refined region here moves with it). On blocks: a plane of symmetry, per-block
  timesteps for the gas with the metric (the metric alone has them: section 9), and a
  collapse (the lapse floor's rule is in the block update but no test runs it there). The
  gas's refinement in these tests is by density alone.

## 9. Stage 6: orbiting black holes

- Initial data with momentum and spin (Bowen-York punctures:
  [Brandt & Brügmann 1997][BB97]): one nonlinear elliptic equation for a regular function,
  solved on the CPU in float64 in a worker and interpolated onto the blocks. The GPU's
  multigrid is not used: float32 would put a floor under the constraints from the first step.
- The metric on per-block timesteps. With one timestep for every block, eight levels cost
  several times what the finest level alone costs; an inspiral of $`1000M`$ at $`M/64`$ is
  some $`10^{12}`$ cell updates of four stages each, a day or more on a desktop GPU by the
  guess that stage 2 replaces. The existing bins (docs section 18) are extended to the metric:
  a slower block's ghost cells are filled from the coarser block's fields interpolated in
  time, here from the Runge-Kutta stages. This is the part of the plan most likely to cost
  more than its size says.
- Tests: an equal-mass binary without spin from a few orbits out: the number of orbits, the
  merger time and the wave against a published run from the same data; the final hole's spin
  against 0.69 and the energy radiated; a hole with spin held, its spin measured.

### Results (2026-12-11; vacuum)

- **Holes with momentum and spin** (`src/reference/bowen_york.ts`, `bowenYork`). The
  conformal factor is $`\psi = 1 + \sum m/2r + u`$ with $`\Delta u = -\tfrac18 \bar A^2
  \psi^{-7}`$, $`\bar A_{ij}`$ the Bowen-York curvature of the holes' momenta and spins. $`u`$
  is solved for in float64 on a lattice that is even (spacing 1/16 by default) about the holes
  and stretches by a constant ratio to an edge near 500, where $`u`$ is set to its monopole
  $`Q/r`$, $`Q`$ found with the solution. The second-order Laplacian of such a lattice is a
  sum of three tridiagonal matrices; each is diagonalized once, and each pass of the iteration
  ($`u`$ from the right side formed with the last $`u`$) is then three transforms each way.
  Seven passes and a minute for two holes on $`148\times252\times148`$ points. $`u`$ and its
  first derivatives are continuous at a puncture and no more, so the lattice's error there is
  what bounds the data: a sixth-degree interpolation carries $`u`$ to the blocks' cells, and
  $`\chi = \psi^{-4}`$, the lapse $`\psi^{-2}`$ and $`\tilde A_{ij} = \psi^{-6}\bar A_{ij}`$ are
  formed there. For the published run R1 it gives each hole 0.505 and the total 0.996, as
  published (`tests/unit/bowen_york.test.ts`). **Not in a worker**: it is a function that
  returns when done, and a page would have to call it from one.
- **The metric on per-block timesteps** (`MetricBlocks.enableBins`, `stepBins`). The levels
  are put in bins, bin $`b`$ stepping by $`2^b`$ of the finest step, the coarsest levels
  sharing the last (no step longer than `dtMax`: the shift's damping bounds it). A bin is
  stepped, then the bin below it twice, and so down. A ghost cell under a leaf of another bin
  is read from that leaf's state brought to the stage's time by the quadratic in time through
  its last step, $`u + \tau u' + \tau^2 c`$, and turned into what a Runge-Kutta stage of the
  stepping leaf would itself hold there ([Mongwane 2015][Mongwane15]): inside the last step
  of a slower leaf, ahead of the last state of a faster one. A fifth set of textures holds
  those; the leaves are numbered finest first, so a bin's slots are whole layers of the atlas
  and a pass covers only them. A re-mesh carries $`u'`$ and $`c`$ to the new mesh with the
  state. Vacuum only.
- **The finest two levels share a pace.** Half a cell a step holds at a hole, where the lapse
  is small and the gauge's waves slow. Where the lapse is near 1 it is at this scheme's limit
  (speed $`\sqrt{2\alpha}`$, the shortest wave along a diagonal). With every level at half its
  cell, the level six cells from a moving hole grew what a re-mesh had left at the scale of the
  grid by 3.5% a step until the run failed; with one timestep that level steps by a quarter
  of its cell and the same noise is gone in $`4M`$. So every level but the finest steps by a
  quarter of its cell. (Three false leads first: the curvature term of a faster bin read
  ahead, the history lost at a re-mesh, the place of the old refinement boundary. The last
  was where the noise sat, not why it grew.)
- **Against one timestep.** The gauge wave across a split block stepped twice for each step
  of the rest converges at orders 3.70 and 3.57, as with one timestep (`nr-blocks-convergence`).
  One hole for $`200M`$ on six levels at four paces (`nr-bins-hole`): the constraint and the
  horizon's mass are those of the run with one timestep to three digits, in 1.95 times fewer
  block-steps and 1.35 times less time. The head-on collision at four paces on seven levels
  (`nr-bins-head-on`): 0.0546% of the mass radiated and $`M\omega = 0.376 - 0.0882\,i`$, the
  numbers of `nr-head-on`, in 116 s against its 380 s (beside other runs).
- **A hole with spin, held** (`nr-spin`; mass parameter 0.8, spin 0.4 along $`z`$, total mass
  0.8985; eight levels, cells of 1/32, for $`100M`$ in 100 s). The horizon's angular
  momentum, $`(1/8\pi)\oint K_{ij}\phi^i s^j\,dA`$ over the surface found, is 0.3964 to
  0.3971 throughout (0.9% low at worst), $`-0.3965`$ for the opposite spin; the same integral
  over spheres of radius 1 to 8 is within 0.5% of 0.4; the hole's mass from its area and spin
  is 0.893, 0.6% under the total. **At cells of 1/8 the hole keeps 0.336 of the 0.4**: the
  spin is lost at the puncture in the first $`20M`$ and then holds, so it is the resolution of
  the hole that sets it.
- **A hole with momentum** (`nr-boost`; mass parameter 1, momentum 0.3, total 1.055; six
  levels at their paces, $`120M`$). It moves forward across eight re-meshes; its coordinate
  speed starts at zero with the shift and is 0.234 over the last 20, still rising toward
  momentum over mass, 0.284. The horizon finder is not used here: it takes the surface
  direction by direction along radii from a center, with the sphere's normal for the
  surface's, which a hole at rest satisfies and a moving or fast-spinning one does not.
- **Two holes in orbit, to merger** (`nr-orbit`; run R1 of [Brügmann et al. 2008][Bruegmann08]:
  punctures at $`y = \pm3.257`$, momenta $`\mp0.133`$, mass parameters 0.483; the half
  $`z > 0`$ of a box of side 384, eight levels with cells of $`M/32`$ at the holes, cells of
  1/2 out to 48; each level at its pace; $`300M`$ in about 4.4 s of wall time per $`M`$ alone on the desktop GPU, 1,650 blocks). Against the published numbers:

  | | here, $`M/32`$ | here, $`M/64`$ | published |
  | --- | --- | --- | --- |
  | orbits before the lapse at the center is below 0.3 | 2.00 | 1.84 | about 1.8 |
  | that time | 176.5 | 160.5 | (merger at roughly 160) |
  | peak of $`\lvert\psi_4^{22}\rvert`$ at $`r = 40`$ | 232.5 | 217.0 | $`203.9 \pm 0.2`$ |
  | energy radiated ($`l = 2`$, through $`r = 40`$) | 3.59% | 3.54% | 3.52% |
  | angular momentum left (inside $`r = 8`$ at the end) | 0.627 | 0.633 | 0.634 |
  | final spin $`J/M^2`$, $`M`$ the total less the energy radiated | 0.681 | 0.686 | 0.688 |
  | final spin from the ring-down's frequency | 0.673 | 0.669 | 0.688 |

  The second column is `nr-orbit-fine`: nine levels, 1,770 blocks, $`280M`$ in 35 minutes.
  **The merger is late, and less so with finer cells**: the peak is 28.6 after the published
  one at $`M/32`$ and 13.1 at $`M/64`$, so the lateness is resolution, falling by 2.2 for a
  halving of the cell (first order, where the scheme is fourth; the published series reaches
  fourth order only at its finest cells, $`M/58`$ and finer, and second below). The energy,
  the angular momentum and the spin from it, which do not depend on when the holes merge, are
  within 1 to 2% at $`M/32`$ and within 0.6% at $`M/64`$. The spin from the ring-down's
  frequency stays 2 to 3% low at both (a fit over $`40M`$ of a wave at $`r = 40`$). The
  Hamiltonian constraint stays below $`3.5\times10^{-5}`$ at $`M/32`$; at $`M/64`$ one sample
  (the punctures included) reads $`1.2\times10^{-3}`$ at $`t = 30`$ and $`1.3\times10^{-5}`$
  ten later. Each hole's mass at $`t = 20`$ is 0.5054 and 0.5062 (0.505 in the data). The
  angular momentum inside spheres from 1.5 to 8 agrees to four digits at the end. **The
  horizon of the final hole is not found** by the finder above (0.68 and 0.60 of the
  directions), and the mass and spin it then gives (0.94, 0.83) are wrong; the spin is taken
  from the angular momentum instead. No common horizon time is reported for the same reason.
- **Not done.** The solver in a worker. Per-block timesteps with gas (the metric alone). A
  horizon finder for a surface that is not near a coordinate sphere (so: no horizon mass or
  spin for the final hole of an orbit, no time of the common horizon). The wave
  extrapolated to infinity, or modes above $`l = 2`$. A second published case (unequal
  masses, spins). The orbit at a third resolution, and so an order of convergence for the
  merger's time.
  Leaves beside another bin are third order in time, not fourth. Nothing is offered as an
  option or a preset (stage 7).


### Where the time goes (2026-12-12)

`nr-profile` times each dispatch of a step as a pass of its own (`src/gr/profile.ts`,
`MetricBlocks.profile`; run with `PW_GPU_TIMING=1` so Chrome does not round the timestamps).
On the desktop GPU:

- **The GPU is busy throughout.** The passes' times add up to the time of the same steps
  untimed (3,302 of 3,308 ms for a unit of time of the orbit), and splitting the pass costs
  nothing. No time goes to the page between submissions.
- **One hole, one timestep** (43 blocks): 37 ns for a cell's step, 27 million a second. Of
  it the rates 47%, **the ghost cells 45%**, the sums 8%. A ghost texel costs 1.8 ns and
  there are 1.95 for a cell, so writing a block out with its ghost layers costs what the whole
  right side of the equations does (about 4 ns for a cell and stage each).
- **The orbit at its start** (1,480 blocks, 21,760 block-steps and 3.3 s for a unit of time):

  | by what the pass does | | by the levels stepped | |
  | --- | --- | --- | --- |
  | rates | 48.7% | 7 and 6 (cells of 1/32, 1/16; 180 blocks) | 51.7% |
  | ghost cells | 33.2% | 3 (the wave's zone; 728 blocks) | 20.7% |
  | neighbors of another pace brought to the stage | 9.6% | 5 (52 blocks) | 10.9% |
  | Runge-Kutta sums | 6.7% | 4 (56 blocks) | 8.3% |
  | the history kept for other paces | 1.6% | 2 to 0 (464 blocks) | 8.3% |

- **Per-level paces cost more for a block's step.** One hole: 1.95 times fewer block-steps,
  1.36 times less time. The rates fall by 1.77, the ghost cells by 1.22 only, and the
  neighbors brought and the history add 10%.
- **The mesh grows by a ninth as soon as the holes leave the block edges they start on**:
  1,480 blocks at $`t = 0`$, 1,620 to 1,650 after the first re-mesh (a cube 64 cells wide
  takes four blocks along an axis when it sits on their edges and five when it does not), and
  the time with it: 4.3 s for a unit of time, the 4.4 of the run.
- **Beside the steps, 5%**: for a unit of time the mesh formed four times on the CPU 100 to
  190 ms, the wave read twice 50, the holes' places 10 to 25, the constraints 6. A re-mesh
  itself is 17 ms.

What that says to do, largest first: the ghost cells (done in part, below: it was the
cells under a coarser leaf that cost, not the copies); the half-turn symmetry of equal holes (half the blocks); the
second-finest level at its own pace (2,688 of the 21,760 block-steps, 12%); the neighbors
brought only where they border the bin stepped (up to 10%); blocks of 8 cells or cubes held to
the block edges (the ninth above). The right side itself is half the time and not looked into.

### Ghost cells under a coarser block, in two steps (2026-12-12)

Of the 45 ms the ghost cells took for a unit of time of the one hole, 34 were the ghost cells
of a leaf that lie under a coarser one: each the quintic through $`6^3`$ coarse cells, 216
cells read, as much work as the right side of the equations for a cell. (The block's own
cells copied: 3 ms. Ghost cells under a leaf of the same level: 1. Under finer leaves: about
12, measured after.) Those ghost cells are now formed in two steps (`gr/z4c_blocks_pro.wgsl`):

- A leaf's ghost cells beyond one face all take the same six coarse cells along that face's
  normal (the six on the far side of the leaf). A pass (`z4c_blocks_prolong.wgsl`) sums those
  six, for each face with a coarser leaf across it or across one of its edges or corners, each
  of the two layers and each column of coarse cells the face's ghost cells can reach
  ($`(8 + 12)^2`$ for a block of 16), into scratch textures: 12 sheets a leaf.
- The pass that writes the ghost layers leaves those cells out, and a last pass
  (`z4c_blocks_finish.wgsl`) forms each from $`6 \times 6`$ columns. 6 + 36 cells read for
  216.
- A column that would need a coarse value which is itself interpolated (the coarse cell lies
  under finer leaves) is marked instead, and a ghost cell that reaches a marked column is
  formed the direct way, as before. So the numbers are those of the direct way but for the
  order of the sums: `nr-ghost-columns` compares the two on a periodic box with a split block,
  the hole's six levels in an octant and two holes off the block edges with a ball of finer
  cells about them, with one timestep and with a pace for each level: every texel within
  $`1.1\times10^{-6}`$ of $`1 +`$ its size, the states after two steps within
  $`2.5\times10^{-6}`$.

| for a unit of time | before | after |
| --- | --- | --- |
| one hole, one timestep | 104 ms, ghost cells 45 | 84 ms, ghost cells 26 (17 + 5.4 + 3.5) |
| one hole, a pace for each level | 77 ms, ghost cells 37 | 71 ms, ghost cells 31 |
| the orbit at its start | 3,308 ms, ghost cells 1,097 | 2,871 ms, ghost cells 651 (410 + 123 + 118) |

The orbit is 13% faster (31 million cell updates a second for 27), the one hole 19%. The
scratch adds 4,800 texels a leaf to the 24,400 there were (28,500 with a pace for each level), in six textures each. **What is
left of the ghost cells**: in the pass that writes the layers, mostly the ghost cells of a
leaf under *finer* leaves, each still the quintic through $`6^3`$ fine cells (about 12 of
the 17 ms for the one hole). The same two steps would serve, but its columns are fine cells
($`48^2`$ a sheet for a block of 16) and the stencil along the normal is not one for a
whole face, so it is not done.

### The horizon as a surface of free shape; data without holding the page (2026-12-12)

- **The horizon finder** (`gr/z4c_holes.ts` `horizon`). The surface is $`r = h(\theta, \phi)`$
  about a center, $`h`$ a sum of real spherical harmonics to degree 8. The expansion of the
  surfaces $`r - h = \text{const}`$, $`D_i s^i + K_{ij} s^i s^j - K`$ with $`s`$ their unit
  normal, is formed on the surface at $`10 \times 20`$ directions (the divergence differenced
  over a cell), and each harmonic of $`\rho\,\Theta`$ is taken off $`h`$ divided by
  $`1 + l(l+1)/2`$ ([Gundlach 1998][Gundlach98]'s flow), until $`h`$ moves by less than
  $`10^{-5}`$ of itself. The look along radii with a sphere's normal, which was the whole
  finder, is the start (or an earlier surface is). About ten passes, each one readback of
  1,400 points.
- **Against known surfaces** (`tests/unit/horizon.test.ts`; a Kerr hole in Kerr-Schild
  coordinates, the metric and $`K_{ij}`$ from `reference/gr_metric.ts`): a hole without spin
  from a center 0.37 off its own, mass within $`10^{-3}`$; spin 0.7, whose surface is an
  ellipsoid, the area's mass $`\sqrt{M r_+/2}`$ within $`10^{-3}`$ and the angular momentum
  $`aM`$ within $`2\times10^{-3}`$.
- **In runs.** The hole with momentum (`nr-boost`): found at every sample from $`t = 5`$,
  mass 1.0002 to 1.0027 over $`t = 20`$ to 120 (the puncture's in the data: 1.011). The
  spinning hole (`nr-spin`): spin within 0.19% of 0.4 where the look along radii gave 0.9%,
  mass within 0.04% where it gave 0.6%. **The hole left by the orbit** (`nr-orbit`, $`M/32`$):
  found at every sample from $`t = 180`$ (the first taken once the punctures are within 2.5),
  angular momentum 0.6274 at the end (0.6273 inside the sphere of radius 8), mass from area
  and spin 0.9560 (the total less the energy radiated: 0.9600, 0.4% more), spin 0.6865
  (published 0.688). `nr-orbit-fine` was not run again.
- **The data solved and sampled in a worker** (`gr/puncture_solve.ts`, `puncture_worker.ts`).
  The solve returns plain numbers ($`u`$ on its lattice: `solvePunctures`), which cross from
  a worker; the functions of the slice are made from them on the page (`punctureData`). Given
  a mesh's layout the worker also samples the fields on its blocks (8 s for the orbit's 1,480,
  which was on the page), and `MetricBlocks.setTexturesInParts` hands them to the GPU 16 MB
  at a time. `nr-puncture-worker`: the same numbers as the solve on the page, exactly; over
  the 39 s of the orbit's solve and sampling and the upload a 20 ms timer on the page was
  never more than 31 ms late.
- **Not done.** (The time of the first common horizon: since 2026-12-12 a horizon about
  both holes is looked for every 0.5 while the two are within 2.5 of their mass of each
  other and none has been found, `MetricRun.near`; on the page the head-on preset reports
  40.0, which the old samples would also have given, so the finer time is not shown by a
  run yet.) Then: the
  surface about a center the finder moves to the surface's own; a horizon in the star's
  collapse found this way (it is, the function being the same, but those tests were not run
  again). Nothing calls the worker but its test: stage 7's presets will.

### Ghost cells a window at a time; half the space by a half turn (2026-12-12)

- **Ghost windows.** The padded copy of every block (22³ cells for a block of 16³, 2.6 times
  the block) and the ghost-column scratch were held for all blocks at once, and were most of
  the memory. They now hold `window` layers of the atlas of blocks (by default about 128
  blocks), and a rate is taken window by window: prolong, fill, finish, right-hand side for
  the blocks of one window, then the next. The states are whole as before, so a ghost read
  from another block is the same number: `nr-ghost-columns` runs a mesh with a window of one
  layer and of all, and the states are identical to the bit. Memory is now
  $`96 A^2 (5 L_z B^3 + w (P^3 + 12 (B/2 + 12)^2))`$ bytes with per-level paces (`A` the
  atlas's side, `L_z` its layers, `w` the window): 1.97 MB a block for the states plus the window's share, where the padded copy and the
  columns of every block made it 3.45 MB. (`MetricBlocks.bytes`.)
- **Half turn.** Two equal holes, each the other turned by $`\pi`$ about the z axis (equal
  masses, opposite momenta, equal spins along z), make a metric that is the same after that
  turn. Only $`y > 0`$ is then evolved: the face $`y = 0`$ is an edge of kind `halfturn`,
  whose ghost at $`(x, -y, z)`$ is the cell at $`(-x, y, z)`$ with each component's sign for
  the turn (x and y components change sign, z ones do not: `mb_ghost1`). Ghosts there are
  read directly (no column plan); the mesh is built with each hole's twin (`Holes.mesh` with
  `turn`), and a hole that crosses $`y = 0`$ is replaced by its twin coming the other way.
  It is an option: any other pair, or `physics.metric.half = off`, runs the whole space.
  `nr-half-turn`: a boosted pair for 10 M in the half and the whole space, 156 blocks against
  312, fields apart by 4e-6 (rounding), $`\psi_4`$ by 0.25%.
- **The orbit in half the space** (`nr-orbit-half`, RTX A5000): 824 blocks at most in
  textures for 888, **1.76 GB**, 643 s for 300 M where the whole space took 1085 s. Radiated 3.59% (whole space 3.52%), angular momentum inside
  radius 8 0.627, two orbits, common horizon at 180, final mass 0.9561 and spin 0.6860
  (0.9560 and 0.6865), Hamiltonian constraint at most 3.5e-5.
  On Apple metal-3 (2026-12) the run was not finite at t = 290: the hole followed after the
  merger wandered a few hundredths about the axis of the turn, its cubes and its twin's took a
  block more on one side or the other, and the mesh was built again almost every advance (348
  re-meshes, 44 before the merger); the blocks at the corners of the levels about it (4 and 8
  from the axis) were each time formed again from coarser ones, and the constraints grew there
  from t = 235. A hole nearer its twin than the finest cell is now put on the axis
  (`Holes.advance`): 44 re-meshes, constraint at most 5.0e-5, radiated 3.589%, final spin
  0.6871, 28.0 minutes.
  Since then `nr-orbit` and `nr-orbit-fine` run in half the space, and `nr-orbit-half`, the
  same run, is gone: on Apple metal-3 the whole space took 57.7 minutes and 1.6 hours, the half
  27.9 and 46.1. `nr-orbit`: 2.00 orbits, radiated 3.589%, J inside 8 0.628, spin from it
  0.681, from the ring-down 0.673, of the horizon 0.687. `nr-orbit-fine`: 1.84 orbits to the
  lapse below 0.3 at 160.5, the peak of psi4_22 at 216.5, radiated 3.537%, J inside 8 0.6336,
  spin from it 0.687, from the ring-down 0.670; constraint at most 1.2e-3, 5.7e-6 at the end.
- **Not measured.** The cost of the windows in time on its own (the half-space orbit takes
  0.59 of the whole one's time for half its blocks, so it is not large).

## 10. Stage 7: what a person sees

### Done (2026-12-12): black holes in vacuum on the page

- **How it sits in the page.** The metric's run (`src/gr/metric_run.ts`, `MetricRun`: the
  blocks, the holes followed, per-level paces, the tallies) is a companion of an ordinary
  uniform run, whose gas is never stepped: its two state textures are the picture.
  `gr/z4c_blocks_show.wgsl` resamples the metric onto that grid (the finest leaf over each
  cell's center, linear within the leaf; a point past a mirror or the half turn is read at
  its image, so the whole of space is shown where half of it is evolved), and
  `render/field_value.wgsl` names the channels. `Sim.encodeSteps` starts the metric's
  advance and returns no steps; `stepsResume` is its promise, so the page's loop, its pause,
  restart, end time and movie recording work as for any run. An advance is as many of the
  slowest blocks' steps (1/4 M) as take about a third of a second.
- **Setup.** `physics.metric.evolve`, with `extent` (the metric's own box), `levels`,
  `zone` (cells of M/2 to that radius; the wave is read at 5/6 of it) and `half`
  (`auto`: half the space where the holes are each other's half turn; `off`). The part
  `puncture` (mass parameter, position, momentum, spin), at most two. Refusals as option
  rules: 3D Cartesian, no gas physics, gravity, field, radiation, species, adaptive mesh or
  other parts; at run time, holes off the plane $`z = 0`$ or spins not along z (the half
  $`z > 0`$ is evolved), and a mesh larger than the GPU memory allowed. The random tests
  draw one hole at rest.
- **Presets** (group General relativity, family Black holes): the orbit and merger (the
  default; half the space), the same seen from far in $`r\,\psi_4`$, the head-on collision,
  one hole.
- **Fields.** Lapse, $`\chi`$, $`K`$, the size of the shift, $`r\,\mathrm{Re}\,\psi_4`$,
  $`r\,\mathrm{Im}\,\psi_4`$ (the Weyl tensor in the flat frame of the sphere about the
  origin through each point), the Hamiltonian constraint. The last three are formed only
  while one is shown (a rate's worth of work a picture). Each horizon is drawn as found
  (every 2 M): its section in a slice, three great circles in perspective.
- **Tallies** (`Diagnostics.spacetime`, so the panel's rows and graphs, the CSV, the API and
  the MCP `diagnostics`): the constraints' norms, the least lapse, blocks, each hole's mass
  and the first's spin from its horizon, the separation, $`r|\psi_4|`$ of $`l = m = 2`$ with its real and imaginary parts (the waveform), and
  the energy radiated in $`l = 2`$. The status line says when the constraint has grown
  thirtyfold past 0.01, when the mesh is full, and when a field is no longer finite (the
  run then stops).
- **Memory.** The metric gets the page's GPU budget less the picture's grid; its textures
  hold a quarter more blocks than the first mesh with the holes moved off their block
  corners. The orbit preset: 740 blocks at the start, 824 at most, textures for 1089,
  2.15 GB, with the $`128^3`$ picture about 2.4 GB, inside the default 2.5 GB.
- **Measured on the page** (RTX A5000): the orbit loads in 38 s (the constraint solve in a
  worker) and runs at 2.1 s per M, 300 M in about 11 minutes; one hole (347 blocks once it
  has moved off the corner) at 0.9 s per M, its horizon's mass 1.000 at $`t = 7`$.
- **A bug found on the way.** With gas, ghost cells formed in two steps (section 9) sent
  `nr-star-moving` non-finite at $`t = 70`$; formed the direct way it runs to 200 as before.
  It was not rerun when the two steps went in. With gas the direct way is now the default
  (`BlocksConfig.directGhosts`); why the two steps fail there is not found (the star at
  rest and every vacuum test pass either way). **Found since: section "The moving star's
  air" below. The two steps were not at fault.**

### The moving star's air (2026-12-12)

Why `nr-star-moving` failed with ghost cells in two steps was looked for in the ghost cells
first, and they are right: in the failing run the ghost cells of the state equal those formed
the direct way from the same state to 2e-7, none is left unwritten (the textures filled with
a mark first), and the two runs agree to 1e-5 until 63 time units in. Then the star was
started a little elsewhere, and both ways failed or ran by chance: of x0 = -10.001, -9.99
and -10.3 (the test has -10), the direct way failed for the first at t = 41 and ran the other
two to 90; the two steps failed for the first two and ran the third.

The cause is the thin gas about the star (1e-8 of its central density, at rest, the star
moving through it at 0.1 c). At the star's surface it is driven to the speed limit (a Lorentz
factor of 50): cells whose momentum is 100 to 8,000 times their density D are there in every
run from t = 30 on, the ones that pass included. Float32 does not hold such a state (tau + D
cancels), and two things then go wrong:

- **The gas's weight in the metric** (`gr/z4c_blocks_stress.wgsl`) divided S_i S_j by
  rho + p as recovered, which for such a cell is nothing: one cell of air weighed as much as
  the star (a stress of 2.5e3 where the star's center has 1.4e-3), and the metric went
  non-finite within a step. The divisor is now no less than |S|, which is all a gas slower
  than light can have. With that alone the two-step run at -9.99 passed; -10.001 still
  failed both ways, in the gas itself: a cell's momentum went from 7e-9 to 1e-5 to 3e3 in
  two steps, the metric finite until the gas was not.
- **The gas itself**: a first reset to air (every thin cell replaced by air of the air's
  density) was not a cure: at a limit of 1e-6 of the central density six runs were finite
  at 90 but the test (to 200) failed at 131, and at 1e-5 and 1e-4 runs failed sooner.

**What the thin gas does** (measured: the largest |S|/D and heat over D of any cell, with
where, every 40 steps; a star at rest for comparison). The air is at rest and the star's
gravity is a neutron star's: it falls in, |S|/D rising by 0.017 a unit of time (M/R^2) to
0.5 at the surface, where it is shocked to a heat of 0.1 to 0.3 of its rest mass. That
much is physics, and the star at rest has it too, without harm (|S|/D under 2). Behind a
moving star the hot gas is left as an outflow from the surface (0.4 c in cells of 6e-9),
it is in pressure balance with air a hundred times thinner, whose heat per mass is then a
hundred times more, and from t = 30 on tens of thousands of cells have |S| over D of 100 and
more and heat of 10 D. A cell handed more momentum than its energy has (|S|^2 over
tau (tau + 2D), which no gas has) is rebuilt by the recovery at the speed limit, where it
holds 49 D of energy it never had: the last step to a failure. The Riemann solver (HLL for
HLLC), the limiter (minmod for MC) and denser air (1e-6, 1e-4 for 1e-8) change when, not
whether: all three have thousands of cells over |S| = D by t = 45.

**Two changes cure it** (2026-12-12):

- `hydro/advance.wgsl`, with an evolving metric: a cell's momentum is cut to what its
  energy has, |S|^2 <= tau (tau + 2 D) as the slices' observers count them (with margins
  for float32: 1% and a speed of 1e-3). Alone: two of three starting places ran to 200, the
  third failed at 67, and the fast hot gas was there as before.
- `SimConfig.metric.air` (`{ rho, p, under }`; `GR_AIR` in the relativity slot,
  `amr/update.wgsl` and `hydro/update.wgsl`): gas whose density (rho W) is under `under` is
  brought to rest after every update **at its own density**, on the air's adiabat. No mass
  is made or lost, the air no longer falls, and nothing thin is hot. `starBlocksRun` sets
  it at 1e-6 of the central density (100 times the air's).

With both, seven runs to 200 (x0 = -10.001, -9.99, -10, -10.3, -9.7 the direct way;
-10.001 and -9.99 with ghost cells in two steps): all finite, the largest constraint
6.8e-4 and 1.0e-4 at the end in each, the star moved 12.0, its rest mass within 2e-6, and
|S|/D at 0.5 (the fall of gas just above the limit) but for moments at 1 to 2 in a few
hundred cells. With the first kind of reset in place of this one (and the cut) three runs
were finite too, but the star lost 2e-4 of its mass and cells at |S| = 100 D came and went.

Rerun with these in: `nr-star`, `nr-star-blocks`, `nr-star-moving`, `nr-star-collapse`, all
passing.

Not done: the direct way is still the default with gas (the two steps could be again);
the reset without the cut was not run; the uniform grid's tests (`nr-star`, the collapses)
get the cut but set no air, and were not tried with the star started elsewhere; the cut
applies only with an evolving metric, though special relativity's recovery rebuilds at the
speed limit the same way.

### The order of the two holes' wave, looked at again (2026-12-12)

Two suspects for the order of about 2.8 (section 6) were tried on `nr-wave-convergence` and
neither is the cause:

- **Dissipation** (Kreiss-Oliger, third order on blocks). At a quarter of its strength
  (0.05 for 0.2) the ratio is 3.77 for 3.80 and the differences are larger (7.9% and 2.1%
  for 5.5% and 1.45%).
- **Where the punctures sit in their cells.** With the holes placed so that each puncture
  is on a cell corner at all three resolutions (z = 1.125 for 1.1515) the ratio is 3.91 and
  the differences 5.5% and 1.42%. The radiated energy does then converge cleanly: 0.07035,
  0.07158 and 0.07183% (differences in the ratio 4.9, order about 3.5), where the default
  place gives 0.0747, 0.0738, 0.0740, not even in order.

**Found (2026-12-12): the scheme converges; the 2.8 is noise that trails the wave.** The
three runs again with the whole series kept (the wave at r = 6, 9, 12, 16, 20 and 22, and
the lapse, chi and K at four points from (1,1,1) to (12,12,12)):

- **The lapse and chi converge at order 3.75 to 3.8** at all four points and in every span
  of time (ratios of 5.4 to 5.5, fourth order being 5.94); K at 3.2 to 3.5.
- **The wave itself converges faster than fourth order between these three.** At r = 20
  over t = 25 to 45 the waves differ by 2.0% and 0.21%, a ratio of 9.5 (the coarsest, with
  holes 8 cells across, is not yet in the regime where the ratio means an order); at every
  radius the finer two agree to 0.1 to 0.2% while the wave passes.
- **After the wave, noise.** The difference of the finer two then rises to about 1e-5 at
  every radius alike (the wave falls as 1/r, this does not), irregular from one sample to
  the next, and later the farther out: above 4e-6 at t = 32, 37, 46 and 53 for r = 9, 12,
  16 and 22 (read then as a speed of 0.6 and waves a few cells long; neither is so, see
  below). At r = 20 over t = 45 to 70, where the
  wave has decayed, the differences are 10.6% and 2.9% of it, ratio 3.6. The ratio over all
  70 M (3.78) is this, not the scheme's order.
- **Dissipation decides it.** At 0.05, 0.2 and 0.5 the ratio over 70 M is 3.77, 3.78 and
  7.44 (orders 2.8, 2.8, 4.6) and the differences 7.9 and 2.1%, 5.5 and 1.46%, 15.2 and
  2.05%: more dissipation removes the noise (its irregular part falls by 2 to 3) and adds
  an error of its own that converges; less leaves more noise. 0.2 has the smallest errors
  and stays.

`nr-wave-convergence` now also asks for the ratio over the wave (t = 25 to 45) to be above
fourth order's and the finer two to agree there within 0.4%, and reports the span after.

**Where the noise is made (2026-12-12): at the refinement boundaries near the holes.**
Looked at more closely it is not waves a few cells long, and the 0.6 above was wrong:

- The fourth difference of A_xx and K within every leaf, by radius and time (blocks of
  12), shows nothing after the wave inside r = 24: it stays at float32's floor (5e-7 at
  r = 16 to 24) from t = 2 to 70. The only thing that moves is the first burst, at the
  speed of light.
- The spectrum of the finer two's difference over t = 38 to 70 has two parts: one at the
  wave's own period (16; a shift in time of the ring-down, 60 to 70% of it at r = 6 and
  9), and one of period 3 to 6, 9 to 18 cells long, which is most of it from r = 12 out
  (8e-6 of 1.06e-5 at r = 16). That part at one radius matches the same at the next
  2.5 and 3.5 later for radii 3 and 4 apart: it travels outward at the speed of light. It
  is a resolved wave that differs between resolutions, small at r = 6 and present from
  r = 9: outside where level 3 ends.
- **With every level about a hole half again as wide** (reach of 6 blocks for 4: the
  levels end 3, 6 and 12 from a hole for 2, 4 and 8; 1387 blocks for 589) that part falls
  by 4 to 10 at r = 12, 16 and 22 (at r = 16, 8.1e-6 to 6.7e-7 in the band of periods 4 to
  5), no tone appears at a longer period, and the finer two differ at r = 20 by 0.61% over
  70 M for 1.46%, by 1.19% for 2.94% after t = 45, and by 0.16% for 0.21% over the wave.

So the trailing wave is made where the field near the merged hole crosses from one level
to the next, 2 to 8 M from the holes, and what is left with wider levels is mostly the
ring-down's shift in time. Not done: which of the three boundaries (the mesh has one reach
for all); the coarsest run with wide levels, so no ratio; the presets keep their reach
(wider costs 2.4 times the blocks). A finer fourth resolution was not run.

### Done (2026-12-12): files

The metric's run is in saved states and checkpoints (`Snapshot.spacetime`,
`MetricRun.save` and `resume`; datasets `ShaderousMetric`, `ShaderousMetricBlocks`, attribute
`ShaderousMetricInfo`), and a run goes on from one (docs/numerics.md). Measured on the page:
one hole (347 blocks) 140 MB written in 4.8 s; the head-on pair (681 blocks) 246 MB, saved
at 20, loaded, run to 30: constraint 1.13484e-4 against 1.13484e-4 never stopped, wave
1.7228e-4 against 1.7223e-4. Not tested: the orbit preset's file (about 320 MB), a file
written compressed from the page, the headless runner.

### Done (2026-12-12): a star with its gas on the page

- **How it sits in the page.** The uniform grid's pair of the tests (`GasAndMetric`: a `Sim`
  whose gas is on a stored metric, and a `MetricGpu` on the same cells) is made by
  `Sim.create` when `SimConfig.metric.together` is given (the metric's data, the gas's
  gamma, the step in cells). `Sim.encodeSteps` then hands the steps to `stepTogether`, which
  submits them itself: whole steps up to the end time, a stop (`tStop`) or a movie's frame
  (the nearest step boundary, as `hydro/clock.wgsl` holds there), one shorter step to land on
  a stop (`GasAndMetric.stepShort`: the metric by the two halves of what is left), and after
  that the gas's own held step, so the clock reads dt = 0 as for any run. It returns the
  steps submitted, never 0: the API's `run` reads the clock only after steps it was told of
  (returning 0 at a stop hung `runTo`). `reset` gives the metric its data again.
- **Setup.** The part `tov` (central density, K, starting pressure as a fraction of the
  balanced one; at the origin; `setup/parts/tov.ts`) with `physics.metric.evolve`, at most
  one, not beside punctures. `physics.relativity` stays off in the document: compiling sets
  general relativity, the stored metric of the star, a lapse floor of 0.1, the air (1e-8 of
  the central density) and floors under it. The rules that keep gas physics, gravity,
  fields, the adaptive mesh and other parts out are the black holes' (`metric.blocked`).
  The random tests can draw one (a full box of 32).
- **Presets** (group General relativity, family Relativistic star): the star of 1.4 solar
  masses ringing (1% less pressure, octant of side 24 at 64^3, to 1200), and the collapse
  (central density 8e-3, 2% less pressure, octant of side 8 at 64^3, to 100).
- **Tallies and picture.** `Diagnostics.spacetime` with the constraints, the least lapse and
  the horizon's mass (the panel shows those four rows beside the gas's own; the hole's
  accretion rows of a fixed metric are hidden). The horizon is looked for from the page's
  diagnostics reads once the lapse is under 0.15, every 0.5 of time at most, and outlined
  like the black holes'. The status line names the hole's mass, a constraint grown
  thirtyfold past 0.01, and a field no longer finite (the run then stops stepping).
- **Measured on the page** (RTX A5000, 64^3, 22 steps a second in both). Ringing: rest mass
  1.50617 at t = 35, 70, 105 and 140; the largest density (as D) 3.755e-3, 3.897e-3,
  3.759e-3, 3.632e-3 (the mode's period is 140); least lapse 0.669, 0.665, 0.669, 0.673; the
  Hamiltonian constraint 2.1e-4 at the start, 2.0e-5 at 140; 140 in 64 s. Collapse: least
  lapse 0.274 at 0, 0.160 at 40, 0.099 at 50; a horizon at the reads of t = 54, 58, 62, 70,
  85 and 100 of mass 1.426, 1.453, 1.448, 1.436, 1.449, 1.424 (the star's is 1.447; the
  test `nr-star-collapse`, which looks at every step, first finds it at 51 to 52, and takes 124 s for the same steps: the page adds no cost of its own); 100 in 145 s. A full box (no mirrors,
  side 40, 64^3) to t = 8: rest mass 1.50612, momentum 1e-6. Restart and play checked.

### Done (2026-12-12): a star's metric as pictures, and in saved states

- **Pictures.** For a star run the field menu's Spacetime group offers the lapse, chi and the
  size of the shift beside the gas's fields. They come from the stored metric the gas is on,
  which `gr_at` has set for the cell (`render/field_value.wgsl`, `GR_STORED`): the lapse,
  (sqrt(gamma))^(-2/3), |beta|. K, the constraint and psi4 are not offered (nothing forms
  them on the uniform grid). Found on the way: the Spacetime group was offered in every
  run's menu (the rule that hides a group with nothing left in it showed it again); it is
  now hidden but for black holes and stars.
- **Saved states.** `Sim.saveTogether` puts the metric's 22 fields and the gas's two state
  textures, as they are, in `Snapshot.spacetime` (the black holes' layout with one block:
  the whole grid; `info.kind` is `star`, with the steps taken), so files and checkpoints
  hold them with no new format. `Sim.create` with a restart loads both
  (`MetricGpu.load`, the state textures written over what the file's primitives gave) and
  refuses a state without them. Measured on the page: the collapse saved at t = 30 (a file
  of 30 MB), run to 40; loaded, the diagnostics at 30 are the same numbers, and at 40 the
  energy is -0.72493963 against -0.72493970 never stopped, the constraint 2.23982e-3
  against 2.23984e-3, the least lapse the same to every digit shown.
- **The primitives of a file, `stats`, `slice` and `probe`** (fixed 2026-12-12). They were
  converted as in flat space (`io/capture.ts` gave `metricAt` a hole of mass 0), so the
  density was the conserved one: 3.7e-3 at the center of the star of 1.28e-3. Now
  `capture.ts` reads the stored metric's three textures (`StoredMetricTextures.read`) and
  `primitivesFrom` recovers each cell with its own (`storedPrim`: the normal observers'
  state from the densitized one, then the recovery of `reference/sr.ts`; a unit test takes
  `storedCons` there and back). On the page: `stats` gives a largest density of 1.2799e-3
  at t = 20 and `probe` 1.2746e-3 at the center cell at t = 0, with the pressure
  1.608e-4 = 0.99 * 100 rho^2. A run with a magnetic field on a stored metric (none is
  offered) keeps the old route.

### Done (2026-12-12): a star on the adaptive mesh, on the page

- **The pair.** `AmrSim.create` makes it once the gas is built (`pairMetric`): a
  `MetricBlocks` on `meshForGas` of the gas's tree, over the same box and root blocks, its
  origin the box's low corner from the star's place, outgoing faces, `tg.data` set on it, and
  `GasAndMetricBlocks`. `encodeSteps` hands the steps to `stepTogether` (as `Sim`'s: whole
  steps to the end, a stop or a movie's frame, one shorter to land on a stop, then the gas's
  own held step). Each step is `GasAndMetricBlocks.stepNow`: nothing while the gas awaits an
  answer (`stepsResume`; `encodeSteps` then returns 0 and the callers wait, as for any
  adaptive run); else the metric's half, the gas's step, the metric's half. Should the gas
  take no step after the metric's first half, the half is remembered and not taken again.
  `reset` re-meshes the metric to the gas's new tree and sets its data again.
- **Setup.** `physics.metric.evolve` with a `tov` part now takes `domain.amr` (not with
  mirrors or per-block timesteps: the option rule says so; holes still refuse it). Compiling
  sets the air (`metric.air`, as the test's), `refineRho` and `refineDense` at a thousandth
  of the central density, `refineHi` 2, `refineLo` 1, and no per-block timesteps. The part
  has `pos` and `vx` (the boost of `reference/tov.ts`, along x only), on the uniform grid too.
  `SimConfig.metric.together` carries the velocity (where the horizon is looked for: the
  start plus velocity times time) and `keep`, the star's radius.
- **The metric's mesh about the hole.** In the first collapse on blocks the gas's blocks
  coarsened once the gas had fallen in, the metric's followed, and the least lapse rose
  from 0.053 to 0.105 between t = 80 and 90 on cells of 0.75. The metric now stays at its
  finest within the star's radius of where the star is (`GasAndMetricBlocks.also`): 176
  blocks of the metric over 64 of gas, the least lapse 0.030 at 85 and 0.028 at 100, the
  horizon's mass 1.4452, 1.4459, 1.4460 at 76, 85, 100. The mesh is rebuilt only when the
  gas's is, so a hole that goes on moving after its gas is gone would leave that zone: not
  looked at.
- **Tallies, picture, numbers.** `Diagnostics.spacetime` as the uniform grid's, with the
  metric's blocks; the horizon by `z4c_holes.ts` `horizon` on the blocks; the status line
  names both meshes' blocks. The lapse, chi and shift pictures needed nothing (the gas's
  atlas holds the stored metric). `capture.ts` reads the stored metric of the leaves
  (`AmrSim.readLeafMetric`) for the primitives: `stats` gives 7.86e-3 for the star of 8e-3.
- **Measured on the page** (RTX A5000): see docs/numerics.md. The boosted star's data take
  21 s to set up (the extrinsic curvature is differenced at every cell on the page's
  thread), against 4 s at rest. The page's own play loop was run for 271 steps.
- **Not run:** the GPU tests `nr-star-blocks` and `nr-star-moving` (their path,
  `GasAndMetricBlocks.step`, is unchanged).

### Done (2026-12-12): saved states of a star on the adaptive mesh

- **What is saved** (`AmrSim.saveTogether`, in `Snapshot.spacetime`, so files and
  checkpoints hold it with no new format): the metric's leaves (level, place) and their 22
  fields, as the black holes' run saves its own; then the gas's two state textures leaf by
  leaf, two leaves packed into each further "block" of the metric's size (level -1), the
  gas's leaves listed in `info` (`kind: 'star-blocks'`, with the steps and the time).
- **Going on.** The gas's tree is the file's (`levelAt`, as any adaptive restart). The
  metric's mesh is built from the saved leaves (every ancestor of one is split), its fields
  loaded (`MetricBlocks.load`), and the gas's leaves written into the atlas over what the
  file's primitives gave. A file without them is refused.
- **Reset after loading** returned the gas to the file's state and the metric to the
  star's starting data, on the uniform grid too (not looked at when that was written). Both
  now return the metric to the saved state.
- **Measured on the page** (box 48, 128 cells finest, a star moving at 0.2 from x = -6;
  file of 61 MB): saved at 10, run to 20; loaded, the diagnostics at 10 are the same
  numbers; at 20 the constraint 3.4880196e-3 and the least lapse are the same to every
  digit, the energy -0.31600171 against -0.31600178. Loaded, run to 13, reset, run to 16:
  the constraint 3.901325e-3 against 3.901324e-3 never stopped. The same on the uniform
  grid: 9.134545e-5 against 9.134748e-5.

### Done (2026-12-12): two stars, and a star moving any way

- **The data** (`reference/tov.ts` `boostedStars`): gamma_ij - delta_ij, beta^i and the
  lapse less 1 of each star (boosted along its own velocity, any direction) summed; K_ij from
  the time derivative of that sum, each star's part carried at its velocity. One star gives
  `boostedStar`'s slice (unit test), which is how `vy` and `vz` are done. `conformal()` takes
  the metric alone for its differencing, so the curvature's own differences are not repeated
  twelve times a cell: two stars on 288 blocks set up in 24 s.
- **Not a solution of the constraints** (and since replaced for two stars: next section).
  The Hamiltonian constraint starts at 2.5e-4 (norm). Each star is in the other's psi, and
  its rest mass with it: 3.376 for two stars of 1.506, 24 apart.
- **Setup.** Two `tov` parts with `domain.amr` (the rule refuses two on the uniform grid:
  the hole's place is read off the adaptive mesh's leaves). Each is painted where it is
  denser than what is under it, its velocity the slice's observers' ((v + beta) / lapse with
  the summed shift and lapse). The air is the denser star's, K the first's.
- **Where the hole is** (`together.track`, `AmrSim.holeAt`): nowhere until the least lapse
  is below 0.15 (the dense gas keeps both meshes fine), then the cell of least lapse among
  the gas's leaves, kept while the least lapse stays within two cells of it or half the
  horizon's radius (the gas's cells coarsen over the hole). The metric's fine zone and the
  horizon search are about it. Only a converged surface is reported: just after the stars
  meet the look along radii alone gave 3.66 and 3.38 before settling at 3.085.
- **Measured on the page**: see docs/numerics.md. The gas's mass goes from 3.376 at 66 to
  3e-4 at 90 (the gas inside the lapse's floor is let go, as in one star's collapse). A
  single star along y at 0.2 (128 cells, box 48): the constraint at 10 is 5.16e-3, the same
  as along x.
- **Not looked at:** stars passing off-center or in orbit, unequal stars, a saved state of
  two, two holes at once (one place is tracked: the least lapse's).

### Done (2026-12-12): two stars' data solved for

- **The equations** (`reference/star_pair.ts`, float64): conformal thin-sandwich, conformally
  flat, K = 0. Laplacian(psi) = -2 pi psi^5 E - psi^-7 A^2 / 8; Laplacian(lapse psi) = lapse
  psi (2 pi psi^4 (E + 2 S) + 7 psi^-8 A^2 / 8); the vector Laplacian of the shift = 16 pi
  lapse psi^4 S^i + 2 A_ij d_j (lapse psi^-6), with A_ij = psi^6 (L beta)_ij / (2 lapse).
  Each star's gas moves as a whole at its velocity V: v^i = (V^i + beta^i) / lapse.
- **Each star keeps its balance and its rest mass.** A constant added to psi across a star
  is the star in coordinates c^2 times smaller: psi = c psi_0(c^2 r), lapse psi = a c (lapse
  psi)_0(c^2 r), rho = rho_0(c^2 r), exactly a solution again. Each star gets its c and a
  from the fields at its center, each pass.
- **Only the remainder is on the lattice.** psi = 1 + sum of c (psi_0 - 1) + u, and the same
  for lapse psi with w: the stars' own parts, whose sources are large and end in a corner at
  the surface, are exact, and u, w (5.7e-3 and 1.6e-2 at most for the preset) are smooth.
  The lattice and its direct Laplacian solve are the black holes' (`bowen_york.ts`, now
  exported); the shift by Bowen's potentials (four Laplacians, compact sources); derivatives
  by three-point differences. Spacings of 1, 0.75 and 0.5 agree to 1e-5 in c, 3e-4 in the
  total mass, 1e-4 in the gas's velocity; the run uses 1 (302,400 points, ten passes).
- **Unit test** (`star_pair.test.ts`): one star at rest leaves nothing to solve; for two,
  the Hamiltonian and momentum constraints are differenced between the lattice's points from
  what a run is given, and hold to 3% and 5% of their largest terms on a lattice of 1.5.
- **On the page.** `prepareStars` (gr/star_pair_solve.ts) solves in a worker, 7 s, awaited
  by `AmrSim.create` before the gas is laid down; the result is kept by what was asked, so
  the setup compiled again finds it. Asked for without that, it is solved where it is asked
  for. The fields are read by the cubic through four points (the six of the holes' data cost
  45 s of the load on the page's thread; now 30 s in all, of which the solve is 7).
- **Measured:** see docs/numerics.md. Rest mass 3.027 (added metrics: 3.376; two stars
  alone: 3.012, the 0.5% being the gas's Lorentz factor on a star that is not flattened).
  Hamiltonian constraint at the start 4.4e-5 against 2.5e-4. Horizon 2.79 against the
  solve's total mass 2.783 (added metrics: 3.09).
- **Not looked at:** the central density's fall of 4% before the stars touch (tides, or the
  grid: one moving star was not run as long on this mesh); stars in orbit or passing
  off-center; unequal stars; a spacing-of-lattice study in the run itself. 
- **The load, faster (2026-12-13).** Of 31 s, 15.6 s were the gas laid down on the page's
  thread (6.7 million samples of the setup, indicators and leaves): the initial-state
  workers (amr/init_pool.ts) refused a configuration whose metric holds functions. They now
  take it when the metric is the one the setup compiles to (each worker makes it for
  itself), and are sent the solved stars so that none solves again. In a built page: 20 s
  (solve 7.1, pipelines 2.3, gas 5.6, the metric's fields 3.2 on the page, the rest 1.5),
  the start the same to every digit. One star's runs take the workers too. Under the
  development server eleven workers started at once all fail to load (a single one loads),
  so there the gas is still laid down on the page: not looked into.

### Done (2026-12-13): two stars in orbit

- **Preset** `relativistic-star-orbit` (2026-12-13: now 0.137 with 0.00115 inward, box 192 on three levels; at 0.14 in the box of 96 the stars merged after one turn; docs/numerics.md has the runs. What follows is the first version): 1.4 each, 30 apart, vy of -0.14 and 0.14. Numbers in
  docs/numerics.md: half a turn in 432, a turn in about 870, 28.1 to 30.7 apart, followed
  to t = 525 on the page (45 s for 25 of time, 428 blocks of the metric).
- **The start is slow in coordinates**: 7.3 degrees in the first 25, 8.7 in the next, 10 and
  more after 75. The data's shift is opposite to a star's motion and most of it (0.11 of
  0.15 at the center of one star), so the gas is nearly at rest to the slice's observers;
  the run's shift condition (damping 2) drops the data's shift within a time of 1 and
  builds its own. Not tried: starting the shift's own variable so that the data's shift
  stays.
- **Slower than Newton, as it should be.** From rest at 30 the stars reach 22.5 at t = 100
  (Newton: merged by 87). Total mass over separation is 0.09 to 0.17 on the way, so the
  far clock's time is a fifth to a third longer; no missing factor.
- **Not done:** more than 0.6 of a turn; a circular start (0.14 was a guess: the orbit goes
  in to 28 a quarter turn on and out to 30.7 at half a turn); the waves; the mesh following
  the stars was not looked at beyond the count of blocks; an inspiral to merger (thousands
  of time units from 30 apart).

### Not done

- **Mirrors with the adaptive mesh.**
- **K, the constraint and the wave as pictures** for a star run.
- **Speed**: 22 steps a second at 64^3, the same as the test's; what it is made of was not looked at.
- **The random GPU tests** were not run with the new part (the unit test that every feature
  can be placed passes).
- **The picture is a resample** on a uniform grid of the box drawn (128 cells across by
  default): the fine cells at a hole are not seen, and the blocks of the metric's mesh are
  not drawn. Probes, profiles and statistics read that grid.
- **Holes off the plane $`z = 0`$, spins not along z, more than two holes, the gauge and
  damping parameters as options.**
- **The paper's subsection**, and the measured tables in docs/numerics.md beyond its
  summary. This plan stays until those are done.

## 11. Stage 8: open

- **Neutron-star binaries.** Equilibrium data for two stars in orbit are not something a
  browser solves; they are read from a file made by a public initial-data code. With a field
  this is the run that uses everything section 31 built. It is a pod run: the cost estimate
  comes from stage 6's measured rates.
- **Axisymmetric (R, z).** A head-on collision or a rotating star's collapse in two
  dimensions is the run a laptop could do at high resolution, as (R, z) was for the torus.
  The tensor equations on the axis need care ($`1/R`$ terms that cancel analytically and not
  in float32), which is why it is not an early stage.

## 12. Open questions and risks

1. **Float32** (section 3). The whole plan rests on stage 1's answer. The likely failure is
   not an explosion but constraints that settle at a level too high to trust a mass to 1%.
2. **Memory.** At 384 bytes a cell the default budget holds 1700 blocks. Two
   holes with eight levels each fit only with small nested regions; a star fits easily.
   Dropping the integrator's accumulator for a low-storage scheme saves a third.
3. **Two ghost layers.** If stage 1 says three are needed, every block of a run with an
   evolving metric grows by a third in memory, and the atlas's layout gains a second block
   size.
4. **Shader size.** The right-hand side may exceed what a WGSL compiler turns around in
   reasonable time on some backends (the update pipeline already takes 2.5 s to compile), and
   Firefox has crashed on large function-local arrays. Tensors are written out as scalars, not
   as arrays indexed at run time.
5. **Per-block timesteps for the metric** (stage 6). Without them orbits are a pod run; with
   them the time interpolation at bin boundaries is a known source of reflections.
6. **Horizon measures.** Mass and spin to 1% need a horizon found to a fraction of a cell. The
   cheap search may not be enough for spinning or just-merged holes.
7. **Initial data for stars in orbit** depend on a file from another code, and on its license
   and format.

## References

Each link was resolved in SciX on 2026-12-10 and is the paper named. Figures quoted from them
in the docs or the paper are to be read from the papers, not from this plan.

[SN95]: https://doi.org/10.1103/PhysRevD.52.5428
[BS99]: https://doi.org/10.1103/PhysRevD.59.024007
[BH10]: https://doi.org/10.1103/PhysRevD.81.084003
[H13]: https://doi.org/10.1103/PhysRevD.88.084057
[C06]: https://doi.org/10.1103/PhysRevLett.96.111101
[B06]: https://doi.org/10.1103/PhysRevLett.96.111102
[AwA1]: https://doi.org/10.1088/0264-9381/21/2/019
[AwA2]: https://doi.org/10.1088/0264-9381/25/12/125012
[Ban97]: https://doi.org/10.1086/303604
[BB97]: https://doi.org/10.1103/PhysRevLett.78.3606
[Mongwane15]: https://doi.org/10.1007/s10714-015-1903-7
[Gundlach98]: https://doi.org/10.1103/PhysRevD.57.863
[Bruegmann08]: https://doi.org/10.1103/PhysRevD.77.024027
[F02]: https://doi.org/10.1103/PhysRevD.65.084024
[D21]: https://doi.org/10.3847/1538-4365/ac157b
[Z24]: https://arxiv.org/abs/2409.10383

- Shibata & Nakamura (1995); Baumgarte & Shapiro (1999): the BSSN form.
- Bernuzzi & Hilditch (2010); Hilditch et al. (2013): Z4c and its constraint damping.
- Campanelli et al. (2006); Baker et al. (2006): moving punctures.
- Alcubierre et al. (2004); Babiuc et al. (2008): the standard testbeds.
- Banyuls et al. (1997): relativistic hydrodynamics in 3+1 conservative form.
- Brandt & Brügmann (1997): puncture initial data.
- Brügmann et al. (2008), Phys. Rev. D 77, 024027: the moving-puncture code BAM and its run R1 of two orbiting holes, the comparison of section 9.
- Mongwane (2015), Gen. Relativ. Gravit. 47, 60: ghost values for a Runge-Kutta stage from a neighbor at another timestep.
- Font et al. (2002): a relativistic star's modes on a three-dimensional grid.
- Daszuta et al. (2021): Z4c on block-based refinement (GR-Athena++).
- Zhu et al. (2024): Z4c on GPUs (AthenaK).
