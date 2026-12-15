# Plan: point masses that keep their orbits, sinks made only where gas collapses, runs that repeat

Status (2026-12-15): not started. What exists is in section 1. Written after reading the GIZMO
GPU release ([Hopkins et al. 2026][H26]), whose abstract lists STARFORGE sink formation among the
ported physics, and the papers behind its point-mass methods: the tidal timestep
([Grudić & Hopkins 2020][GH20]) and the STARFORGE methods paper ([Grudić et al. 2021][G21]).
GIZMO is GPL, and nothing here comes from its source. Everything below is from the published
papers, summarized in our own words.

Goal: four changes, each of which can ship on its own:

- **A.** A timestep for point masses that follows their own dynamics: the tidal tensor and the
  two-body time, in place of or beside the present pair limit.
- **B.** A fourth-order Hermite integrator for the point masses among themselves, sub-cycled
  inside the gas step. The gas's pull stays a kick at each end of the step. The aim is that a
  binary keeps its energy and period for a thousand orbits, in near-empty gas and in a disk.
- **C.** The sink-creation tests that are missing: Jeans or virial, boundedness, a potential
  minimum over the control volume, a fully compressive tidal tensor, and collapse before
  capture by an existing sink. Each is evaluated on the GPU for the few candidate cells a step
  finds.
- **D.** Results that repeat to the bit: an audit of every order-dependent reduction or atomic,
  a test that runs one setup twice and compares, and fixes for the places the audit finds.

| Stage | Result | Size |
|---|---|---|
| A | The two-body time as STARFORGE uses it, harmonic not min; the gas's tidal tensor at each mass; a gas limit beside the masses for when B decouples the steps. Measured against the pair limit on the encounter test | Small (2 to 3 sessions) |
| B | Hermite P(EC)² for the masses among themselves, sub-cycled between the gas's two half kicks (a Bridge splitting); Kahan-compensated positions; a float64 reference and its float32 twin; tests over 1000 orbits | Medium to large (6 to 10 sessions) |
| C | Candidates tested over a sphere of cells by one workgroup each, before the sink is made; a counter for each test that refused one; the Boss-Bodenheimer cloud and two refusal tests | Medium (4 to 6 sessions) |
| D | A twice-run bitwise test over a matrix of features; stars and overflowing candidate lists made in key order. Probably no reduction needs to change (section 6) | Small (2 to 3 sessions) |

The order is the order of value, but most of A's value is realized through B. On its own, A
changes little, because the gas's Courant step is nearly always shorter than any point-mass
limit (section 3.4). A is first because B needs a criterion for its sub-steps, and A is where
that criterion is designed and checked.

### Non-goals

- Regularization (Kustaanheimo-Stiefel, chain), and close encounters below the softening
  length. The masses stay Plummer-softened, two cells by default (`docs/numerics.md` §15).
- Individual timesteps for each point mass. With at most 32, a shared sub-step for all of them
  costs nothing worth saving (section 4.4).
- Adaptive softening of the gas's gravity, which STARFORGE uses for its Lagrangian cells. On a
  grid the gravitational resolution is the cell, already consistent with the hydrodynamics.
- The tidal timestep for gas cells in place of the acceleration limit (section 3.3 explains why
  a grid code keeps the acceleration limit).
- Reproducibility across GPUs, drivers or browsers. Compilers may contract `a * b + c` into a
  fused multiply-add or not, and transcendentals differ in their last bits between backends.
  Stage D is about one machine and one browser running the same setup twice, and a replay.
- Sinks that merge, and the light particles' sinks orbiting each other more accurately. Those
  interact through the mesh (`docs/numerics.md` §27). Close binaries are point masses.

## 1. What there is

**Point masses** (`docs/numerics.md` §15). Up to 32 (`MAX_MASSES` in `src/sim.ts`), each a
`Mass` record of nine `vec4<f32>` (`src/gravity/bh.wgsl`, packed by `packMasses` in
`src/sim.ts`): position and $`GM`$, velocity and softening, acceleration and sink radius, the
sink's rate and flags, then the accreted momentum and angular momentum and four Kahan
compensations (for $`GM`$, the accreted mass, the velocity, and the accreted momentum and
angular momentum). Flags: massless (1), fixed (2), on its orbit (4), with gas (8, plus 16 and
32 for its gas-velocity bookkeeping).

The step is kick-drift-kick around the gas's step, all on one GPU thread:

1. The gas's update runs with the masses where they are at $`t^n`$ (`gravity/ext.wgsl`,
   `ahead = 0` in `amr/update.wgsl`; the implicit-pressure faces read them half a step on).
2. `gravity/bh_drift.wgsl`: a half kick with the stored acceleration, half the Coriolis turn,
   then a drift by $`\Delta t\,\mathbf{v}`$, and the sink's rate for the step.
3. The mass sums (`gravity/mass_sums.ts`, `gravity/bh_cell.wgsl`): a reduction over the updated
   gas of each mass's pull on it and what its sink takes. There are 10 channels per mass, so
   groups of `MASS_GROUP = 4` masses fit under the reducer's 64-channel limit.
4. `gravity/bh_kick.wgsl`: accretion (Kahan-compensated), the frame's acceleration, the gas's
   reaction, the light particles' pull (`particles/heavy.wgsl`), the other masses' pull
   (softened by the larger of the pair's lengths), the centrifugal force, the second Coriolis
   half turn and the closing half kick. Then the center-of-mass reset for frame 2, and the
   frame that follows a binary (`follow_binary`).
5. The gas's second half kick and the sinks' removal (`gravity/correct.wgsl`,
   `gravity/sink.wgsl`).

The timestep (`hydro/clock.wgsl`, `docs/numerics.md` §3): for each pair,
$`\tfrac{C}{16}\min(r/v,\ \sqrt{r^3/GM})`$ with $`r`$ softened, which is about 125 steps per
circular orbit at $`C = 0.8`$. Beside it come the gas's Courant limit, $`C\sqrt{\Delta x/|\mathbf g|}`$
with the masses' pull in $`\mathbf g`$ (`hydro/rates.wgsl`, `amr/assemble.wgsl`), the light
particles' limits, and $`\Delta t_\text{max}`$. With per-block time bins the masses move every
sub-step (§18).

The tests: `binary-orbit` (a binary in a disk, 256², one period: separation within 0.5%,
return within 0.03) and `point-mass-encounter` (eccentricity 0.9 in near-empty gas, two
periods: the step follows the pair limit to 10%, and the orbit's energy holds to 1%; §15 quotes
0.7%), both in `src/validation/tests.ts`. `orbit-preview` checks the CPU float64 integrator of
the sink tool's preview (`src/gravity/preview.ts`), which copies the GPU's scheme and would
have to copy B's.

Nothing in the recent history points to an orbit-integration bug in the point masses. The
latest commit, "Two stars in orbit: a round orbit that lasts" (67a6632), is about the
relativistic neutron-star preset on the evolving metric (`src/presets/relativistic-star-orbit.json`).
Its fix was the starting speed and a wider box, not an integrator. The last point-mass orbit
change, e9eec8e, steered the followed frame during start-up damping of two gas stars. Over
long runs the limits are those of any second-order scheme with a variable step: the energy
error of an eccentric orbit accumulates (0.7% over two periods at $`e = 0.9`$, so a thousand
orbits are out of reach), and the phase of a circular orbit drifts by about $`(\omega\Delta t)^2/24`$
per orbit, some $`10^{-4}`$ at 125 steps.

**Light particles and their sinks** (`docs/numerics.md` §27, `src/particles/`). A sink is made
where a cell at the finest level is above $`\rho_\text{thr} = \pi c_s^2/(16G\Delta x^2)`$, is
at a minimum of the potential among its face neighbors, and has $`\nabla\cdot\mathbf v < 0`$
(`particles/sinks_on.wgsl` `sinks_take`). The candidate takes its own cell's gas above the
threshold at once, and is recorded in a list of at most `CAND_MAX = 64` (an `atomicAdd` index).
`particles/sink_finalize.wgsl` `args` then makes the candidates into particles in the order of
their cell keys, one thread doing a selection by key. Accretion within 2.5 finest cells tests
only that the gas is bound to the sink, $`\tfrac12|\mathbf v - \mathbf v_s|^2 < GM/d`$.
Missing, against [Federrath et al. (2010)][F10]: the Jeans test, the boundedness test over the
control volume, and the potential minimum over the whole control volume instead of the six face
neighbors. Missing against STARFORGE: the virial parameter with the velocity gradient, the
compressive tidal tensor, and collapse before capture by an existing sink.

**Reductions** (`src/gpu/reduce.ts`, `reduce.wgsl`, `reduce_buffer.wgsl`): multi-stage, each
stage folding a $`4^3`$ block of the previous one in a fixed loop. No atomics, so the order of
operations is fixed by the grid (or the block slots). Light particles: deposits and sinks'
sums use 64-bit fixed point (`deposit_uniform.wgsl`, `deposit_blocks.wgsl`, `sinks_common.wgsl`
`sink_give`), and the point masses' pull from particles is a fixed-order tree over slots
(`particles/heavy.wgsl`). Section 6 has the full audit.

**Replay** (`src/ui/app.ts`, `src/amr/amr_sim.ts` `replayBins`). The divergence with time bins
recorded in the 2026-11-26 note was the pause of the per-block cycles. It was decided from a
readback and not logged. It is now logged as a `bins` action and replayed, and
`tests/gpu/api.spec.ts` checks it ("a session the page played with per-block timesteps replays
to the bit"). As far as the code shows, no reduction caused it.

## 2. What the papers do, in our words

**The tidal timestep** ([Grudić & Hopkins 2020][GH20]). The tidal tensor
$`T_{ij} = \partial_i g_j`$ has units of inverse time squared and is unchanged by adding a
uniform field. For a point mass $`M`$ at distance $`r`$, its Frobenius norm is
$`\|T\| = \sqrt6\,GM/r^3`$. So $`t_\text{tidal} = (\|T\|^2/6)^{-1/4}`$ equals
$`\sqrt{r^3/GM}`$ in the Kepler limit, and the criterion is $`\Delta t \le \sqrt\eta\,t_\text{tidal}`$.
It stays finite where the acceleration vanishes (the center of a cored cluster, between two
equal masses), and adding a second body only ever shortens it, except in a small region. They
compute $`T`$ in the same tree walk as $`\mathbf g`$, with the softened kernel's derivatives,
and note that a grid can difference $`\mathbf g`$ or $`\Phi`$. They report about ten times less
energy error per force evaluation than the acceleration criterion in cored potentials, and
little difference in cuspy ones.

**STARFORGE's point-mass step** ([Grudić et al. 2021][G21] §2.3). Gas and sinks both take the
tidal step. Sinks also take a two-body step from every other sink: the harmonic mean
$`\sqrt\eta\,(t_\text{c,min}^{-1} + t_\text{dyn,min}^{-1})^{-1}`$, with
$`t_c = \sqrt{r^2+\epsilon^2}/v`$ and $`t_\text{dyn} = \sqrt{(r^2+\epsilon^2)^{3/2}/G(m_s+m_{s'})}`$.
This is symmetric in the pair, so a binary's two members step together. Beside these come a
free-fall step on the sink's own mass at $`\max(\epsilon, \Delta x)`$, at most four times the
smallest neighboring gas step, and a Courant step with the gas's signal speed relative to the
sink. The harmonic mean is a little better than the min where the two times are close, as on an
eccentric orbit.

**STARFORGE's Hermite** ([G21][G21] §2.3.2, after [Makino & Aarseth 1992][MA92]). A sink is
first moved with the gas's kick-drift-kick. If it accreted nothing that step, it is then
re-integrated with fourth-order Hermite among the sinks alone: predict $`\mathbf x, \mathbf v`$
from $`\mathbf a_0, \mathbf j_0`$, evaluate $`\mathbf a, \mathbf j`$, correct, then evaluate and
correct a second time (P(EC)²). The second evaluation costs one more force and jerk. At their
tolerance it gave under $`10^{-6}`$ energy error per orbit of an $`e = 0.9`$ binary, an order of
magnitude below one correction at the same step. Holding $`\sim10^{-5}`$ per orbit with
kick-drift-kick needed thousands of steps per orbit. They do not use Hermite for gas, whose
jerk is undefined at shocks. A sink that accretes keeps its kick-drift-kick result for that
step.

**Time symmetry** ([Hut, Makino & McMillan 1995][HMM95]; [Kokubo, Yoshinaga & Makino 1998][KYM98]).
Iterating the Hermite corrector toward its time-symmetric fixed point, with a step chosen
symmetrically, removes the secular energy drift on periodic orbits. What remains is a bounded
oscillation, as with a symplectic scheme, while the step still adapts. P(EC)² is the first
iterate of that.

**Sink creation** ([F10][F10] §2.2; [G21][G21] §2.5.1). Federrath et al. make a sink at a cell
above the threshold, at the highest refinement level, outside any sink's accretion radius,
with a converging flow, at the potential minimum within a control volume of the accretion
radius, Jeans-unstable within it ($`|E_\text{grav}| > 2E_\text{th}`$), and bound within it
($`E_\text{grav} + E_\text{th} + E_\text{kin} + E_\text{mag} < 0`$, kinetic energy about the
volume's center of mass). STARFORGE, for a Lagrangian cell: above the threshold; the densest
among its neighbors; $`\nabla\cdot\mathbf v < 0`$; and a local virial parameter below 2,
$`\alpha = \left[\tfrac{2\pi^2}{\Delta x^2}(c_s^2 + v_A^2) + \|\nabla\mathbf v\|^2\right]/(4\pi G\rho)`$
(their eq. 21, $`\|\cdot\|`$ the Frobenius norm). That is thermal, magnetic and velocity-gradient
support against self-gravity at the cell's scale, and it reduces to Jeans instability at the
resolution limit when the velocity term is negligible. The tidal tensor must have three
negative eigenvalues, so the gas converges on the cell in every direction; this replaces a
potential minimum and is invariant under a uniform field. Finally, the free-fall time must be
shorter than both the time to approach the nearest sink and the orbital time about it.

## 3. Stage A: the timestep

### 3.1 The point masses' step

In `hydro/clock.wgsl`, the pair loop changes in two ways:

- **Harmonic instead of min**, as STARFORGE does:
  $`\Delta t_{ij} = \eta_2\,(t_c^{-1} + t_\text{dyn}^{-1})^{-1}`$ with the same softened
  $`r`$, and $`\eta_2`$ chosen so that a circular orbit keeps the 125 steps it has now. The
  harmonic mean is never more than twice the min, so at most this halves the step where the
  two times are equal. The change is two lines.
- **The tidal tensor at each mass**, from everything that is not the mass itself:
  - the other masses: analytic, with the Plummer kernel
    $`T_{ij} = GM\,(3d_id_j - \delta_{ij}(r^2+\epsilon^2))/(r^2+\epsilon^2)^{5/2}`$, in the same
    loop;
  - the gas, two ways, to be measured:
    1. *with self-gravity*, second differences of $`\Phi`$ (`G.w` of the field texture) at the
       mass's cell, trilinear over its eight cells, in a one-thread-per-mass pass like
       `gravity/mass_gas.wgsl`. This adds six loads per cell and no reduction.
    2. *without self-gravity* the gas still pulls the masses (the reduction's reaction), but
       there is no potential to difference. Six more channels per mass in the mass sums:
       $`\sum m_c\,\partial_i a_j`$ with the mass's softened kernel. At 16 channels a mass, the
       group falls from 4 to 3 masses (1 + 16·4 = 65 exceeds the reducer's 64). That means
       up to 11 reductions instead of 8 for 32 masses. The reductions are about 1% of a step
       (memory note of 2026-11-26), so the cost is small, but option 1 comes first.
  - the light particles' tidal pull on the mass, added to `particles/heavy.wgsl`'s direct sum.

  Then $`\Delta t \le \sqrt\eta\,(\|T\|^2/6)^{-1/4}`$ per mass. Pairs come in through the masses,
  so this single limit replaces neither the encounter term ($`r/v`$, which the tidal tensor
  cannot see) nor the pair's own orbital term. It adds the gas: a mass inside a common envelope
  or a dense core has an orbital time set by the gas around it, which the pair limit ignores.

### 3.2 The gas beside the masses, once B decouples the steps

Today the masses and the gas share one step, and the pair limit makes that step follow the
masses. Under B the masses sub-cycle, so the gas step may grow to the gas's own limit. Then
nothing stops a mass from crossing several cells within one gas step, while the gas update
sees it fixed at $`t^n`$ (section 1, step 1). The gas therefore needs STARFORGE's Courant step
for sinks, in our terms: for each mass, $`\Delta t \le C\,\min(\epsilon, \Delta x_\text{local})/|\mathbf v_\text{mass} - \mathbf v_\text{gas}|`$,
with $`\mathbf v_\text{gas}`$ read as `mass_gas.wgsl` reads it. It also needs a cap on the
number of sub-steps per gas step (64 by default, a setting) so that a hard binary in a large
gas step does not stall a frame. If the cap binds, the gas step shrinks. This limit is what
lets B save steps; without it B could not ship. It is built in A and switched on with B.

### 3.3 The gas's own step: keep the acceleration limit

On a Lagrangian code the acceleration criterion is the odd one out, because a uniform field
does not change the internal dynamics. On a fixed grid it is not: a uniform field moves gas
across cells, and the limit $`C\sqrt{\Delta x/|\mathbf g|}`$ is what keeps gas from crossing
two cells in a step (`docs/numerics.md` §3 records the case that broke without it). Near a
mass both limits scale the same way. At the softened center the tidal one gives
$`2^{1/4}\sqrt{\epsilon^3/GM}`$, and the acceleration one at its peak
($`r = \epsilon/\sqrt2`$) gives $`\approx 1.6\,C\sqrt{\epsilon^2\Delta x/GM}`$. For
$`\epsilon = 2\Delta x`$ these are $`3.4\sqrt\eta\sqrt{\Delta x^3/GM}`$ and
$`3.2\,C\sqrt{\Delta x^3/GM}`$: the same up to the choice of constants. The tidal limit could be added
to `hydro/rates.wgsl` for gas where $`|\mathbf g|`$ vanishes (the center of a cored cluster, L1),
at six loads of $`\Phi`$ a cell. Whether it ever binds before the Courant step is to be
measured (A.4) before it is shipped. The expectation is that it does not.

### 3.4 Honest expectation

In most runs with gas, the gas's Courant step is shorter than any point-mass limit, so A
changes nothing there. It matters in near-empty gas (the encounter test, a binary in a cavity)
and once B decouples the steps. The measurement that decides whether A ships on its own is
A.4 below.

### 3.5 Files

`src/hydro/clock.wgsl` (pair loop, per-mass tidal term), `src/gravity/bh.wgsl` (a `bh_tidal`
helper beside `bh_accel`), a new `src/gravity/mass_tidal.wgsl` (option 1), and
`src/gravity/bh_cell.wgsl` and `src/gravity/mass_sums.ts` (option 2, only if needed).
`src/particles/heavy.wgsl` for the light particles' term. `src/sim.ts` for a setting
(`physics.pointMassStep: 'pair' | 'tidal'`), and `docs/numerics.md` §3 and §15.

### 3.6 Tests (A)

- **A.1** Unit (`tests/unit/`, float64 mirror in a new `src/reference/nbody.ts`): the Plummer
  tidal tensor against finite differences of `bh_accel`, to $`10^{-8}`$ relative. For one
  mass, $`(\|T\|^2/6)^{-1/4} = \sqrt{r^3/GM}`$ to $`10^{-12}`$ at $`r \gg \epsilon`$.
- **A.2** `point-mass-encounter` passes as it is, with its criterion rewritten for the
  harmonic step, and the energy of the $`e = 0.9`$ orbit holds to 1% over two periods with no
  more steps than today (±10%).
- **A.3** New `point-mass-in-core`: a mass of $`10^{-3}`$ of a uniform self-gravitating
  sphere's mass, on a circular orbit at half its radius, in gas cold enough that the Courant
  step is ten times the orbit's tidal step. Over five orbits the orbital radius holds within
  2% with the tidal term. Without it, the result is reported (expected to fail, which is what
  the test is for).
- **A.4** A measurement, not a test: over `binary-orbit`, `tidal-disruption`,
  `molecular-cloud` and the double white dwarf preset, the share of steps where each new limit
  binds. If none binds in the presets, A ships with B and not before.

## 4. Stage B: Hermite for the masses

### 4.1 The choice of scheme

The candidates, for 2 to 32 softened bodies in float32 on one GPU thread or one workgroup:

| Scheme | For | Against |
|---|---|---|
| Kick-drift-kick sub-cycled at a fixed sub-step | symplectic; no jerk | second order; the sub-step must change as the orbit does, which breaks symplecticity, and 1000 orbits at $`e = 0.9`$ take thousands of sub-steps an orbit |
| Fourth-order symplectic (Yoshida 1990, Forest-Ruth) | bounded energy at fixed step | same loss with a variable step; three force evaluations per step and negative sub-steps |
| Hermite, P(EC) or P(EC)² ([MA92][MA92]; [G21][G21]) | fourth order; jerk analytic for softened point masses; step adapts by the Aarseth criterion; the scheme direct N-body codes use | not symplectic; secular drift unless time-symmetrized |
| Time-symmetric Hermite ([HMM95][HMM95]; [KYM98][KYM98]) | adaptive and without secular drift on periodic orbits | an implicit step choice (a second iteration per step) |
| Wisdom-Holman | very good for one dominant mass | assumes a dominant central body; not equal-mass binaries |

**Choice: Hermite P(EC)², with a symmetrized step as an option.** P(EC)² is what STARFORGE
measured, its second evaluation costs nothing on the GPU at $`N \le 32`$ (section 4.4), and it
is the first iterate toward the time-symmetric scheme. Making the step symmetric (the step
taken is the mean of the criterion at the start and at the predicted end, iterated once) is a
second option, worth trying if B.3 shows a secular drift. Symplectic schemes lose their
advantage once the step adapts, and the step must adapt for eccentric orbits.

### 4.2 Coupling to the gas: a Bridge splitting

The gas cannot enter the Hermite step as a smooth force. Its pull on the masses is known only
at the ends of a gas step (the mass sums at $`t^n`$ and $`t^{n+1}`$), and its jerk would need
either another 3 channels per mass of the reduction ($`\sum m_c\,\dot{\mathbf a}`$ along the
cells' velocities, which still misses $`\partial_t\rho`$) or a difference across steps that
lags by one step. Neither is worth it. Split instead, as the Bridge scheme of
[Fujii et al. (2007)][F07] splits a cluster in a galaxy:

1. **Half kick from everything but the masses' pull on one another**: the gas's reaction from
   the last mass sums, the light particles, the accelerating frame. This is what
   `gravity/bh_drift.wgsl` does now, minus the mass-mass part of `acc` (which `bh_kick.wgsl`
   must then store apart).
2. **The masses alone, Hermite, from $`t^n`$ to $`t^{n+1}`$**, in $`k`$ sub-steps chosen by A's
   criterion with the mass-mass forces only. This replaces the drift.
3. The mass sums at the new positions, as now. **The closing half kick** from the gas and the
   rest, as now, without the mass-mass part.

This is second order in the coupling, which is the gas step's own order. It is high order in
what makes a binary lose its orbit, the masses' pull on one another. It also keeps what the
present scheme guarantees: the gas's kick and the masses' reaction are the same numbers from
the same reduction, so the gas's momentum and the masses' together are conserved to round-off.
No jerk of the gas is ever needed. A uniform acceleration (frame 1 or 2) commutes with the
masses' internal motion, so it is split exactly.

**How the parts interact:**

- **Rotating frame.** A frame turning at constant $`\Omega`$ over the step is an exact change
  of coordinates. The Hermite sub-cycle therefore runs in the inertial frame: rotate the masses'
  positions and velocities out of the frame at $`t^n`$, integrate, and rotate back by
  $`\Omega\Delta t`$. This replaces the two Coriolis half-turns and the centrifugal term in the
  mass-mass part. The Euler force of a frame that follows a binary (`follow_binary`, `dω`)
  stays a kick after the step, as now.
- **Accretion.** Masses and momenta change only at step boundaries, in `bh_kick.wgsl`, before
  the closing half kick, as now. The sub-cycle holds every $`GM`$ constant. Unlike STARFORGE,
  no step falls back to kick-drift-kick when a sink accretes: the Bridge split makes accretion
  a boundary operator like the kick. The first sub-step's $`\mathbf a_0, \mathbf j_0`$ are
  re-evaluated at each gas step anyway.
- **Flags.** Massless: feels the others and pulls on none (as now). Fixed: zero velocity, never
  moved, still pulls. On its orbit: gas kicks skipped (as now), Hermite moves it. With gas:
  excluded from the Hermite step. It moves at its velocity in a straight line through the
  sub-cycle (its velocity is the gas's, set in `gas_kick`), and the others feel it there, with
  the jerk from that velocity.
- **Time bins.** "Point masses move every substep" (§18) still holds: each gas sub-step is a
  Bridge step with its own Hermite sub-cycle.
- **Implicit pressure** (drift-kick-drift in `bh_kick.wgsl`) and the light particles' pull keep
  their present forms at first. B is refused with implicit pressure until it is worked out.
- **The orbit preview** (`src/gravity/preview.ts`) gets the same scheme in float64, so the
  preview and the run agree. `orbit-preview` checks that.
- **The gas sees the masses at $`t^n`$** during its update. With the gas-side limit of 3.2,
  a mass moves at most a fraction of a cell in a gas step, as today.

### 4.3 Float32

The masses' state is float32, relative to the box's center. Over $`10^5`$ to $`10^6`$
sub-steps, rounding in $`\mathbf x \mathrel{+}= \Delta\mathbf x`$ alone walks the energy by
$`\sim\sqrt{N}\,\epsilon_{32} \approx 10^{-4}`$, and systematic rounding can do worse. That is
above the Hermite truncation error the tests ask for. So positions get a Kahan compensation
(`cpos`, a tenth `vec4` in `Mass`; `cvel` exists), and the predictor and corrector add their
increments through `kahan3` (`hydro/common.wgsl`). Relative coordinates within a pair are
formed from the compensated values. The record grows from 144 to 160 bytes (plus 16 for a
stored jerk: 176). `packMasses`, `unpackMasses`, the `.athdf` point-mass fields and the session
snapshot change with it. If Kahan proves too little (B.1's float32 twin decides), the fallback
is double-single arithmetic for the sub-cycle alone. The 32 bodies fit easily, but every
operation costs ~10 times more.

### 4.4 Cost and where it runs

The sub-cycle runs in `bh_drift.wgsl`'s single dispatch. A Hermite evaluation for $`N`$ bodies
is $`N(N-1)/2`$ pairs, at about 60 flops each with the jerk. For 32 bodies that is ~30,000
flops, two evaluations a sub-step, 64 sub-steps: about 4 Mflop on one thread, roughly a
millisecond at a single thread's rate. That is too slow for one thread, so the step becomes one
workgroup of 32 threads, a thread per mass, with the positions in workgroup memory and a
barrier between predict, evaluate and correct. It then costs tens of microseconds. A binary
(the common case) costs nothing whichever way. The step count is decided on the GPU (no
readback): a loop with the criterion recomputed each sub-step, capped as in 3.2.

### 4.5 Files

`src/gravity/bh_drift.wgsl` (becomes the Bridge's step 1 and 2; a new
`src/gravity/hermite.wgsl` holding predict, evaluate and correct), `src/gravity/bh_kick.wgsl`
(the mass-mass part stored apart, the Coriolis halves gone when Hermite is on),
`src/gravity/bh.wgsl` (`Mass` grows), `src/sim.ts` (`packMasses`, `unpackMasses`, a setting
`physics.pointMassIntegrator: 'kdk' | 'hermite'`, KDK the default until B.4 passes),
`src/gravity/preview.ts`, `src/reference/nbody.ts` (float64 reference and float32 twin), the
`.athdf` writer and reader for the record, `docs/numerics.md` §15.

### 4.6 Tests (B), with pass criteria

Each GPU test also runs with `kdk` and reports that number beside it, as the baseline.

- **B.1 Unit, float64 reference** (`tests/unit/nbody.test.ts`): the $`e = 0.9`$ binary with
  $`\epsilon \ll r_p`$; energy error per orbit below $`10^{-7}`$ at the default $`\eta`$; halving
  $`\eta`$'s step cuts the error by at least 14 (fourth order). The float32 twin with Kahan
  positions: below $`10^{-5}`$ in energy and $`10^{-5}`$ in angular momentum over 1000 orbits,
  circular and $`e = 0.9`$.
- **B.2 `binary-kepler-1000`** (GPU, 2D, 32² near-empty gas $`\rho = 10^{-8}`$, no
  self-gravity, sinks off, $`\epsilon = 10^{-3}`$ of the separation): an equal-mass circular
  binary over 1000 orbits. Energy and angular momentum within $`10^{-5}`$. The period, from the
  times of the 1000 crossings of the x axis, within $`10^{-5}`$ of the softened Kepler period.
  Phase after 1000 orbits within $`10^{-2}`$ rad. A rough run-time estimate is a few minutes on
  the desktop GPU with the gas step at 64 sub-steps; this is checked once (the test's own size
  can be cut to 300 orbits if not).
- **B.3 `binary-eccentric`**: $`e = 0.9`$, same box, 300 orbits. Energy within $`10^{-4}`$.
  The pericenter's argument is compared against the float64 reference integrating the same
  softened force (Plummer softening makes the orbit precess physically, so Kepler is not the
  reference), within $`10^{-3}`$ rad per 100 orbits. The pericenter distance is within
  $`10^{-4}`$.
- **B.4 Binary in gas**: `binary-orbit` passes as it is. A new `binary-in-disk-long`: the same
  setup at 128² for 50 orbits, with the masses held by nothing. The masses' and gas's total
  momentum within $`10^{-6}`$ of the masses' (the present guarantee). The binary's semi-major
  axis changes by no more than the KDK run's change $`\pm`$ 20% of it, or by less: the gas's
  torques are physics, and the test shows Hermite does not add to them. The angular momentum
  of gas plus masses about the center of mass is compared with KDK's drift (the grid does not
  conserve it exactly), and must not be worse.
- **B.5 Triple**: a hierarchical triple (inner $`e = 0.3`$, outer 10 times wider) over 100
  outer orbits in near-empty gas, against the float64 reference: the inner semi-major axis
  within $`10^{-4}`$ and the outer within $`10^{-4}`$, at a quarter of KDK's steps or fewer.
- **B.6 Frames**: B.2 in a frame rotating at the binary's $`\Omega`$, and in frame 2 (the
  masses' center held): the same numbers as in the inertial frame to $`10^{-6}`$.
- **B.7** `orbit-preview` and `point-mass-encounter` pass. `tidal-disruption` (one mass) is
  unchanged to the bit: one mass has no mass-mass force, so the Hermite step must reduce to the
  drift. This is a check that the switch does nothing when it should not.

## 5. Stage C: tests at sink creation

### 5.1 Which tests, on a grid

From the two lists in section 2, adapted to cells:

| Test | Now | Plan | Where evaluated |
|---|---|---|---|
| Density above $`\rho_\text{thr}`$ | yes | as now | the cell |
| Finest level | yes | as now | the cell |
| Outside every sink's accretion radius | yes, via the claim word | as now | the cell |
| Converging flow | $`\nabla\cdot\mathbf v < 0`$ | as now, plus negative radial velocity relative to the center for the mass-weighted mean over the control volume | sphere |
| Potential minimum | six face neighbors | minimum over the control volume (sphere of $`r_\text{acc}`$, 2.5 cells), of self-gravity plus point masses | sphere |
| Jeans | none | $`\lvert E_\text{grav}\rvert > 2E_\text{th}`$ over the control volume | sphere |
| Bound | none | $`E_\text{grav} + E_\text{th} + E_\text{kin} + E_\text{mag} < 0`$, kinetic energy about the volume's center of mass velocity | sphere |
| Virial at the cell (STARFORGE) | none | $`\alpha < 2`$ with $`c_s`$, $`v_A`$ and $`\|\nabla\mathbf v\|`$ | the cell (gradient from neighbors) |
| Tidal tensor fully compressive (STARFORGE) | none | three negative eigenvalues of $`-\nabla\nabla\Phi`$ of self-gravity plus masses (an option, replacing the potential minimum where a strong external field moves the minimum) | the cell |
| Collapse before capture (STARFORGE) | none | $`t_\text{ff}`$ shorter than the approach time $`r/v_r`$ and the orbital time about the nearest sink and point mass | per candidate, a loop over sinks |

$`E_\text{grav}`$ over the volume is computed as $`\tfrac12\sum m_c(\Phi_c - \Phi_\text{edge})`$,
with the potential relative to its mean on the sphere's surface. This is how Federrath et al.
take it so that the outside does not count. It is to be confirmed against [F10][F10] §2.2 when
built, together with whether their converging-flow test is on the divergence or on every
radial velocity. Both readings exist in later papers.

### 5.2 How, on the GPU

A sphere of radius 2.5 cells holds 81 cell centers. A candidate is rare: a few a step at most,
at most `CAND_MAX = 64`. So the tests are a pass of one workgroup per candidate, 128 threads
over the sphere's cells, then a tree in workgroup memory for the sums (mass, momentum, the four
energies, the potential's minimum and surface mean). On the uniform grid the cells are texel
loads. On blocks the sphere may cross blocks and levels: each point is found through the leaf
index, as the particles' clouds are (`particles/deposit_blocks.wgsl`, `sinkgrid_blocks.wgsl`).
The candidate is at the finest level, so its neighbors are at the finest level or coarser, and
a coarser leaf is read at its cell (counted once per finest-cell point, which weights it by the
volume the point stands for).

**The order of events must change.** Today the candidate takes its gas inside the second kick
(`sinks_on.wgsl`), before anything could test the sphere. Proposed instead:

1. In `sinks_take`, a cell that passes the cell-local tests (density, level, unclaimed,
   divergence, virial, tidal) is recorded as a candidate but **takes nothing**.
2. After the kick, the new pass (`particles/sink_test.wgsl`) runs the sphere tests for each
   candidate and marks it accepted or not, counting each refusal by test in `HEAD` words (a
   column per test in the diagnostics, so a run shows why it made no sinks).
3. `sink_finalize.wgsl` `args` makes the accepted candidates into sinks in key order, as now,
   but **with zero mass**, at the center of mass of the control volume's gas above the
   threshold, moving with that gas.
4. In the next step the claim pass gives the new sink its cells, and `sinks_take` takes the
   gas above the threshold from all of them: a sink with $`m \le 0`$ takes it unconditionally
   (the present code). This brings in about the same mass as Federrath's creation, one step
   later.

The cost is one step's delay and a sink that weighs nothing for that step. That is harmless
for gravity: the gas is still on the grid and still deposits.

**Two candidates within one control volume** in the same step: accept the one with the lower
potential, which is deterministic by key on ties, in `args`'s sorted loop. It needs a distance
test against the sinks already made this step, which is O(n²) over at most 64.

### 5.3 Files

`src/particles/sinks_on.wgsl` (candidates take nothing; cell-local tests),
`src/particles/sinks_common.wgsl` (candidate record grows by an accept word and the volume's
sums; counters), a new `src/particles/sink_test.wgsl`, `src/particles/sink_finalize.wgsl`,
`src/particles/particles.ts` (the pass and its dispatch, indirect on the candidate count),
`src/sim.ts` (`physics.sinks.tests`: `'federrath2010' | 'starforge' | 'threshold'`, with
`threshold` being today's behavior), the diagnostics columns, and `docs/numerics.md` §27.

### 5.4 Tests (C)

- **C.1 `sink-refuse-hot`**: a uniform isothermal ball at $`4\rho_\text{thr}`$ (threshold set
  by hand) with a sound speed making it Jeans-stable at the control volume's scale, at rest in
  a box with a weak converging velocity. With the tests on: no sink in one sound-crossing time,
  and the refusal counter names Jeans. Today the same setup makes sinks (recorded as the
  baseline).
- **C.2 `sink-refuse-streams`**: two supersonic isothermal streams colliding head-on, above the
  threshold in the shocked layer, self-gravity on but the layer unbound by its kinetic energy.
  No sink before the layer's free-fall time, with the refusal counted as bound or Jeans.
- **C.3 `sink-boss-bodenheimer`** ([Boss & Bodenheimer 1979][BB79]; the test of [F10][F10]
  §4): the rotating isothermal cloud with an $`m = 2`$ perturbation of 10%, at two resolutions.
  Sinks appear only in the two fragments: none along the bar between them farther than the
  accretion radius from the two density maxima, within two cells of mirror symmetry about the
  center. The sinks' first formation time agrees between the resolutions within 5%. The count
  is reported, not tested: it depends on resolution, and the papers disagree.
- **C.4** `sink-collapse` passes with its numbers (Shu's rate times 1.33 at 64³, 1.22 on
  blocks, mass to $`5\times10^{-7}`$), and the central sink forms no more than one step later.
- **C.5** `cloud-sfe` and the `molecular-cloud` preset: the number of sinks and the star
  formation efficiency at $`t_\text{ff}`$, with the tests on and off, and the refusal counts.
  This is a report, not a pass or fail. Fewer sinks with the tests on is expected (Federrath
  et al. found the tests remove spurious sinks), but how many is the result.

## 6. Stage D: runs that repeat

### 6.1 The audit (done for this plan, to be repeated when built)

Every `atomic*` call in `src/**/*.wgsl` outside rendering, grouped:

| Kind | Where | Order-dependent? |
|---|---|---|
| `atomicMax` on the bits of non-negative floats (rates, residuals, flags) | `hydro/rates.wgsl`, `mhd/rates.wgsl`, `amr/assemble.wgsl`, `mhd/amr_assemble.wgsl`, `amr/gravity/residual.wgsl`, `pressure/measure.wgsl`, `amr/pressure/measure.wgsl`, `amr/flag.wgsl`, `amr/rad_flag.wgsl`, `particles/sink_flag.wgsl`, `particles/common.wgsl`, `hydro/burn_watch.wgsl`, `amr/bins_cap.wgsl` | no: max is associative and exact (a NaN rate would break the order of bits, which is a bug in itself) |
| 64-bit fixed-point sums with carry | `particles/deposit_uniform.wgsl`, `deposit_blocks.wgsl`, `sinks_common.wgsl` `sink_give`, `sink_claim.wgsl` supernova words, `debris/debris.wgsl` | no: integer sums |
| `atomicMin` of (distance, sink) for claims | `particles/sink_claim.wgsl` | no: ties broken by index |
| Counters (lost particles, stars made) | `particles/drift.wgsl`, `sink_finalize.wgsl` | no |
| List appends via `atomicAdd` index | `amr/bins_lists.wgsl` (blocks per bin), `mhd/fofc.wgsl`, `mhd/amr_fofc_list.wgsl` (cells to recompute) | the list's order varies; results do not, as long as each item writes only its own outputs. To confirm pass by pass: the first-order flux correction rewrites a cell's faces, which two neighboring listed cells share |
| Stars recorded by `atomicAdd` and placed by `atomicAdd` | `particles/sinks_on.wgsl` `sk_star`, `sink_finalize.wgsl` `stars` | **yes** (below) |
| Candidates past `CAND_MAX`, stars past `STAR_MAX` (8192) | `sinks_on.wgsl` | **yes**, only on overflow: which cells get in depends on thread order |

No floating-point atomics exist (WGSL has none). The reductions (`gpu/reduce.ts`,
`particles/reduce.wgsl`, `particles/heavy.wgsl`, `gravity/mass_sums.ts`) are fixed-order
trees over the grid, the block slots or the particle slots.

**What can make two runs differ.** The stars' slots. Stars made in one step land in particle
slots in thread order. The comment in `sink_finalize.wgsl` says that changes nothing a
particle does, which is true for each particle. But `particles/heavy.wgsl` sums the particles'
pull on each point mass in slot order, and `particles/reduce.wgsl` sums the diagnostics in slot
order. Floating-point addition is not associative, so after the first stars form, a point
mass's acceleration can differ in its last bit between two identical runs. With a binary that
grows into a visible difference. Runs with star formation and no point masses differ only in
the diagnostics' last bits. This is likely but not demonstrated: no test runs a star-forming
setup twice and compares.

**What does not.** The 2026-11-26 replay divergence with time bins was an unlogged pause,
fixed and tested. Readback-driven decisions (re-mesh checks, time-bin pauses) are logged. The
reductions cannot explain a divergence, because their order is fixed by the layout.

**Layout, a different question.** A reduction over blocks sums in slot order. Two runs whose
blocks sit in different slots (a restart that packs them otherwise, or a re-mesh whose
allocation depends on history) give sums that differ in rounding. GIZMO's "reproducible to
round-off" is about this kind of independence (of the decomposition). Making the point-mass
sums independent of layout would take fixed-point channels. Each sum's range must be bounded in
advance, the 41 channels of a group become 82 words, and so `MASS_GROUP` falls to 2, doubling
the mass-sum dispatches, about +1% of a step. The risk is the range: the gas's pull on a mass
spans many decades between a disruption and a disk. Not proposed unless a test needs it.

### 6.2 Plan

1. **A twice-run test** (`tests/gpu/api.spec.ts`, "a setup run twice is the same to the bit"):
   load, run N steps, hash every state texture, the masses' buffer and the particles' buffers
   (a GPU hash pass or a readback), reload, run, compare. The matrix covers the uniform grid;
   blocks with `tbins=3`; MHD with first-order flux correction (`mhd/fofc.wgsl` lists);
   `molecular-cloud` with sinks and Schmidt-law stars (`sf-uniform`); a binary with stars
   (stars plus point masses); and `galaxy-live`. Pass: equal hashes at step 500 in every case.
   It is expected to fail only in the star cases.
2. **Stars in key order**: `sink_finalize.wgsl` `stars` places the step's stars sorted by
   their cell key. The list holds up to 8192, so a one-thread selection sort is too slow, but
   a bitonic sort of (key, index) pairs in one workgroup of 1024 (or a few passes) is cheap
   for the usual few dozen. Then slot order is a function of the run, not the scheduler.
3. **Overflow in key order**: past `CAND_MAX` or `STAR_MAX`, keep the lowest keys instead of
   the first threads. Do this with a second pass over the overflowing step's list, or a
   bounded heap by `atomicMin` on keys. It happens rarely, so the cost is negligible. It must
   be counted (the counters exist).
4. **A layout test** (optional, after 1 to 3): a block run saved and restarted from `.athdf`,
   against the same run continued, compared at step 100. `particles-restart` already checks
   particles bit for bit. If blocks come back in other slots, the hashes differ in the last
   bits, and the plan records that rather than fixing it (non-goal, above), unless B.2-like
   tests need exact restarts.

Cost: items 1 to 3 are two or three sessions. Runtime cost: a sort of a few dozen keys a step
when stars form, and nothing otherwise.

## 7. Order of work

1. D.1, the twice-run test: it is cheap, it says whether the rest of D is needed, and B's and
   C's tests lean on runs repeating.
2. A.1 to A.4, and 3.2's gas limit built but off.
3. B: reference and twin, then the GPU step, then B.2 to B.7. Hermite becomes the default once
   B.4 and B.7 pass.
4. C: the record and the order of events first (5.2), with today's tests reproduced exactly
   behind `threshold`, then the sphere tests, then C.1 to C.5.
5. D.2 and D.3 when D.1 shows the star case failing, which is expected.

## 8. Open questions

- Whether Kahan-compensated float32 positions are enough for B.2's $`10^{-5}`$ over 1000
  orbits, or the sub-cycle needs double-single. B.1's float32 twin answers this before any GPU
  work.
- Whether the Bridge split's second-order coupling error dominates in a dense disk. In that
  case a binary in gas gains nothing from Hermite over a shorter gas step, and B.4 would show
  equal numbers with and without it. If so, B still helps the binaries in cavities and the
  near-empty cases, which are the ones that drift today.
- The gas's tidal tensor at a mass without self-gravity (3.1 option 2): whether the six
  channels are worth it, or a free-fall bound on the local density at the mass, as STARFORGE's
  $`\Delta t_\text{ff}`$, gives the same steps.
- Federrath's exact forms of $`E_\text{grav}`$ in the control volume and of the converging-flow
  test (5.1), to be read off [F10][F10] when C is built.
- Whether the one-step delay of sink creation (5.2) changes `sink-collapse`'s accretion rate
  beyond its tolerance. It should not (one step out of thousands), but the rate there is
  sensitive to the first steps.
- Whether a NaN can ever reach the `atomicMax` rate words. If one can, the maximum is
  order-dependent there too. A NaN step is already a failed run, so this matters only for
  diagnosing one.
- The GIZMO GPU paper's abstract does not detail its timestep criteria, Hermite or reductions.
  What is said of GIZMO here comes from the earlier papers, and the "deterministic reductions"
  claim is the caller's summary, not checked against the paper's body.

## References

- [Hopkins et al. 2026][H26], the GIZMO GPU release.
- [Grudić & Hopkins 2020][GH20], the tidal timestep.
- [Grudić et al. 2021][G21], STARFORGE methods: §2.3 timesteps and Hermite, §2.5 sinks.
- [Federrath et al. 2010][F10], sink particles on adaptive meshes.
- [Makino & Aarseth 1992][MA92], the Hermite scheme.
- [Hut, Makino & McMillan 1995][HMM95], time-symmetric integration.
- [Kokubo, Yoshinaga & Makino 1998][KYM98], iterated time-symmetric Hermite.
- [Fujii et al. 2007][F07], the Bridge scheme.
- [Boss & Bodenheimer 1979][BB79], the rotating-cloud test.

[H26]: https://arxiv.org/abs/2612.17558
[GH20]: https://arxiv.org/abs/1910.06349
[G21]: https://arxiv.org/abs/2010.11254
[F10]: https://ui.adsabs.harvard.edu/abs/2010ApJ...713..269F
[MA92]: https://ui.adsabs.harvard.edu/abs/1992PASJ...44..141M
[HMM95]: https://ui.adsabs.harvard.edu/abs/1995ApJ...443L..93H
[KYM98]: https://ui.adsabs.harvard.edu/abs/1998MNRAS.297.1067K
[F07]: https://ui.adsabs.harvard.edu/abs/2007PASJ...59.1095F
[BB79]: https://ui.adsabs.harvard.edu/abs/1979ApJ...234..289B
