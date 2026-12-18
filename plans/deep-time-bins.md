# Plan: time-bin substeps that cost what their active blocks cost

Status (2026-12-15): not started. Written from reading the code (`src/amr/amr_sim.ts`
`encodeCycle`, `src/amr/gravity.ts`, `src/amr/bins_*.wgsl`, `src/amr/gravity/*.wgsl`) and the
docs (`docs/numerics.md` sections 13, 14, 17, 18; `docs/architecture.md` "Per-block timesteps
on the GPU"). No GPU run was made for it: every cost below is either counted from the code or
taken from earlier measurements, and says which.

## 1. Goal

Make a substep of a cycle of per-block timesteps cost in proportion to the blocks that step on
it, so that

1. cycles longer than 32 substeps (64 to 256) can pay where a mesh spans a large range of
   steps (7 levels are 128 times finer than the roots; a tidal disruption adds a fast region
   around the hole), and
2. time bins become worth turning on with self-gravity: today a 3D tidal disruption (6 levels,
   n = 1024, to t = 2) takes only 9% less time with them, so they are off by default there.

The ideas come from the GPU release of GIZMO ([Hopkins et al. 2026][H26]): there a run's
efficiency is set by its least efficient level of the time hierarchy, and every substep is made
to cost O(N_active), not O(N_total), by touching only active elements, amending lists instead of
rebuilding them, predicting inactive elements on access with higher time derivatives, and
choosing each loop's dispatch strategy from the active count with tunable thresholds. GIZMO's
source is GPL and was not looked at; only the published ideas are used.

| Stage | Result | Size |
|---|---|---|
| 1 | Measure: GPU time per pass and per phase of a cycle (first substep, middle substeps, last substep, cycle bookkeeping) on deep problems; the bins blocks would ask for without the cap; an energy budget that a run with point masses can actually conserve | Medium |
| 2 | Remove the fixed costs of a substep without changing the scheme: gated V-cycles on substeps, potential prediction only where it is read, point-mass sums not over the whole atlas, the update split by refined faces as single steps have it, cycle bookkeeping | Medium |
| 3 | Gravity on substeps: the half-step energy correction on blocks, quadratic prediction of inactive potentials, then cycles of 32 with self-gravity and time bins automatic with it | Medium |
| 4 | A cost model from counted work replaces the 80% / 65% thresholds | Small |
| 5 | Blocks re-binned at their own step boundaries within a cycle (the timestep stays valid in a long cycle) | Large |
| 6 | The synchronized part of the mesh re-meshed within a cycle; the cap raised to 64-256 | Large |
| 7 | Docs, validation entries, presets that take the new defaults | Small |

Stages 2 and 3 do not depend on each other once stage 1 is in. Stage 4 needs stage 1's
constants. Stage 6 needs stage 5. Stages 1 to 4 are perhaps two weeks of sessions; 5 and 6 as
much again, and either may stop at its measurement (sections 6.5 and 6.6 say when).

### Non-goals

- Time bins with species, radiation, light particles, or a magnetic field in an axisymmetric
  run (`AmrSim.timeBins` refuses them; each has its own reason there). Nothing here makes them
  harder later.
- Time bins across several GPUs (`plans/multi-gpu.md` section 5.4, its stage 5). That plan's
  halo swaps "for the blocks active in each substep" become cheaper if this lands first, and its
  cost weights ("cells weighted by bin rate") can use stage 4's model.
- Arbitrary step ratios between face neighbors. The scheme's flux deposits (a slower block
  takes a faster neighbor's fluxes, recomputed, at its start and midpoint: `amr/update.wgsl`,
  `amr/mid_on.wgsl`) need neighbors within one bin. A Saitoh-Makino style limiter that wakes a
  neighbor mid-step ([Saitoh & Makino 2009][SM09]) would need stored flux registers instead;
  out of scope.
- Per-cell timesteps, and a tree code. The unit of work stays the 16^3 block.
- Rewriting the in-block multigrid. Stage 2 may fuse its smallest sublevels; the scheme of
  `docs/numerics.md` section 13 stays.

## 2. What there is

### The cycle

`AmrSim.encodeCycle` (`src/amr/amr_sim.ts`, about line 1677) encodes 2^K substeps of the clock's
`dt`, the smallest step. A block in bin k steps on the substeps that are multiples of 2^k
(`amr/bins_on.wgsl`, `blk_active`). Bins are set once a cycle, on substep 0, from the rates the
assembly measured (`amr/bins_init.wgsl`), then dilated and relaxed (`amr/bins_relax.wgsl`, an odd
number of sweeps, `(K + levels + 2) | 1`) so face neighbors are at most one bin apart and no block
is slower than a coarser neighbor, then cut to the cycle's length (`amr/bins_cap.wgsl`). The
length of a cycle is the slowest bin a leaf asked for four cycles earlier (`BIN_ASK_LAG`).
`dt` is fixed for the whole cycle. Each substep's lists (`amr/bins_lists.wgsl`: LA every block
starting a step, parents included; LL its leaves; LU those plus the leaves owed a faster
neighbor's second-half fluxes; LD those alone) and their dispatch sizes (`amr/bins_args.wgsl`)
are built on the GPU and all passes over them are indirect.

Limits today: `MAX_TIME_BINS = 5` (cycles of 32), `MAX_TIME_BINS_SELF_GRAVITY = 4` (16),
`TIME_BINS_AUTO_MOST = 4`. Automatic bins are refused with self-gravity and obstacles. The
poll (`AmrSim.pollBins`, every `BIN_POLL_CYCLES = 4` cycles) reads the share of block updates
actually made and pauses the cycles for 192 steps (doubling up to 1536) while it is above
`BIN_SHARE_MAX` (0.8, or 0.65 with a gravity field).

### Every pass of a substep, and what it scales with

A middle substep (`s` not 0 and not the last), gas without a field, with self-gravity and a
point mass (the tidal disruption), as encoded today:

| Pass | File | Dispatches | Scales with |
|---|---|---|---|
| substep tick (bank the last one) | `amr/bins_tick.wgsl` MODE 0 | 1 | constant |
| assembly over LA, two ghost layers | `amr/assemble.wgsl`, ARG 14 | 1 indirect | active blocks, parents included |
| prediction over LL | `amr/predict.wgsl`, ARG 13 | 1 indirect | active leaves |
| update over LU | `amr/update.wgsl`, ARG 1 | 1 indirect | active and deposit leaves; a deposit leaf runs the whole 16^3 dispatch for its face strips; `match_faces` is compiled in for every block |
| commit (copy back) over LU | `amr/commit.wgsl`, ARG 1 | 1 indirect | as the update |
| gravity source over LU, restricted up | `amr/gravity/rhs.wgsl`, `rhs_restrict.wgsl` | 1 + `levels` indirect | active; `levels` dispatches even when nothing restricts |
| substep advance, lists emptied | `bins_tick.wgsl` MODE 1 | 1 | constant |
| lists | `amr/bins_lists.wgsl` | 1, `ceil(nAll / 64)` groups | **every block** (one thread each) |
| dispatch sizes | `amr/bins_args.wgsl` | 1 | constant |
| potential carried forward | `amr/gravity/extrap.wgsl` | 1, `gravityCells(nAll, 16)` | **every cell of every block**, parents included (active ones return at once) |
| multipole boundary over LA | `amr/gravity/boundary.wgsl`, ARG 15 | 1 indirect | active |
| V-cycles over LA, `cfg.vcycles` of them (3 on blocks), **ungated** | `smooth`, `restrict`, `prolong`, `ghost.wgsl` | 3 x 57 = 171 indirect | active in kernel time; constant in count |
| remaining ghosts | `ghost.wgsl` MODE 1 | 1 indirect | active |
| potential rate | `amr/gravity/sync.wgsl` | 1 indirect | active |
| point masses: drift, gas sums, frame sums, kick | `bh_drift`, `amr/bh_moment.wgsl` through `MassSums` over a grid of `[cap * 16, 16, 16]`, the frame's `Reducer`, `bh_kick` | about 10 to 14 | **the atlas's capacity** in cells, not even the blocks in use |
| field over LA | `amr/gravity/field.wgsl` (bins) | 1 indirect | active |
| closing kick and commit over LL | `amr/correct.wgsl`, `commit.wgsl`, ARG 2 | 2 indirect | active leaves |

About 200 dependent dispatches a substep whatever the number of active blocks. At the ~1.7 us a
dependent dispatch was measured to cost on the Ampere GPU (session measurements of 2026-11-26),
that is ~0.35 ms of fixed cost a substep before any kernel runs, if an indirect dispatch of zero
workgroups costs what a small one does (not known: stage 1 measures it). For scale, on the
same GPU a tidal disruption on 176 leaves took ~1.3 ms for its whole hydro chain (assembly
~0.3, prediction ~0.35, update ~0.66 ms) and ~2.1 ms per V-cycle over every block.

Two passes are O(all) in their kernels, not only in their count: the potential's extrapolation
(every cell of every block, each substep) and the point-mass and frame sums (every cell of the
atlas's capacity, each substep; the same sums run once per step without bins). And two passes
cost more per active block than their single-step counterparts:

- **The V-cycles are not gated on substeps.** A full solve (`AmrGravity.encodeSolve`, together)
  runs its second and third cycles only while the residual stays above `VCYCLE_TOL` and falls
  (`amr/gravity/gate.wgsl`). `encodeSolveB` runs all three over the active blocks every
  substep. If a single step's gate usually stops after one or two cycles, a substep pays 1.5 to
  3 times as much solve per block as a single step does. This is the first suspect for "50 to
  70% more per block update with gravity" (`docs/numerics.md` section 18) and for the tidal
  disruption's small gain, where gravity is most of a step.
- **The update keeps `match_faces` for every block.** Without bins, leaves with no refined
  neighbor go through a pipeline compiled with `MATCH = 0` (`pUpdatePlain`, built only when
  `K === 0`): that took the TDE's update from 858 to 664 us and Sedov 3D's from 580 to 440, and
  the comment in `amr/update.wgsl` says the loop "slowed every cell of the pass by about half".
  With bins every block pays it.
- The commit copies every active block back into its parity after the update, and again after
  the closing kick; single steps flip parity instead. Part of the "about 10% per block update
  without gravity".

### Once a cycle

- Substep 0 steps every block with the single step's passes over all blocks, plus a commit.
- `setBins`: the timestep reduction (6-7 dispatches), the clock, init, dilate, `(K + levels + 2)
  | 1` relaxation sweeps, the cap. O(blocks) threads; ~25 dispatches.
- The last substep: the multipole moments (isolated boundaries), a full gated solve, the rate
  for all blocks, the self-force, the closing kick and commit over all leaves.
- `cycleDone`: a new 4-byte `GPUBuffer` for the cycle's ask, every cycle; a refinement check
  whenever 8 substeps have passed (so every cycle of 16), which ends the batch. While cycles run
  checks are not pipelined (`lagMode`), and with gravity the page does not queue steps behind
  a check (`docs/architecture.md`), so each cycle waits on a readback that was measured at 3 to
  7 ms (2026-11-28). Through `run()` (the CLI, MCP, tests) the adaptive mesh already keeps one
  batch in flight and idled the GPU 29% on the tidal disruption (2026-11-26).
- Every fourth cycle, the poll.

### Gravity between solves

`docs/numerics.md` section 18 and `amr/gravity.ts` (per-block timesteps): the potential is solved
on every block at a cycle's end; on other substeps only on the blocks starting a step, all
levels together, against the potential of the others carried forward in place at the rate it
last changed (`extrap.wgsl`: `PHI += dt * DPHI`, every substep, so the rounding accumulates over
up to 2^k substeps). A block's half-step potential for the energy's work is `phi + (dt_k / 2)(2 r1
- r0)` (`half_curve.wgsl`). Cycles of 32 lost 2.3e-3 of an Evrard collapse's energy against
5.7e-4 with one timestep and 6.0e-4 with 16 (`MAX_TIME_BINS_SELF_GRAVITY`).

Two findings from reading this, which shape stage 3:

1. **The half-step correction exists only on the uniform grid.** There the update charges the
   work with Φⁿ and the second kick moves it to the mean of the two solves,
   `E -= ½ (ρⁿ⁺¹ - ρⁿ)(Φⁿ⁺¹ - Φⁿ)` (`gravity/correct.wgsl`, the change of density kept by
   `gravity/rhs.wgsl`); this took Evrard's half-step term from -2.7e-3 to about zero.
   `amr/correct.wgsl` has no such term, with or without bins: the block mesh charges an
   extrapolated potential (`half_off.wgsl`: `1.5 Φⁿ - 0.5 Φⁿ⁻¹`; with bins `half_curve.wgsl`), whose
   error grows as the square of the step. A block in bin k has a step 2^k times longer.
2. **The tidal disruption's "drift" is not of a conserved quantity.** `eTot` is the gas's
   kinetic and internal energy plus ½ρΦ of self-gravity (`amr/diagnostics.wgsl`); the point
   mass and the accelerating frame are external fields whose work is not in it
   (`docs/numerics.md` section 14: "the gas's own energy is not conserved under them in either
   form"), and the preset's faces let gas out. So +0.0113 against +0.0082 of -0.429 compares two
   amounts of tidal work and outflow as much as two errors. What part of the 40% is error was not
   determined; stage 1 builds the budget that can say.

A further asymmetry with bins: the hole's pull from the gas is summed every substep over all
leaves (`amr/bh_moment.wgsl`), and an inactive leaf's stored state is already that of the end of
its step (`amr/mid_on.wgsl`), so the hole feels slow gas where it will be, while that gas is
kicked by the hole at the two ends of its own step. The gas-hole exchange of momentum is then
not equal and opposite step by step. Its size is not known.

### Tools to measure with

- `src/gpu/timing.ts`: per-pipeline GPU time from timestamp queries, by splitting a pass at
  each change of pipeline (`TimedPass`); grouped by pipeline label only, so a substep's
  assembly and the first substep's look the same. Opened only by the page's own loop
  (`ui/app.ts` `pump`), not by `run()`.
- `src/gr/profile.ts` `PassProfile`: the same, with a caller-given tag and texel count per
  pipeline, used for the evolving metric's breakdown (`plans/evolving-metric.md` section 9,
  "Where the time goes"; `validation/nr.ts`). It has no `dispatchWorkgroupsIndirect`.
- `batchClock` in `timing.ts`: GPU time of a whole batch from two stamps, cheap and unsplit.
- Chrome rounds timestamps to 100 us unless `--enable-webgpu-developer-features` is on;
  `tools/headless/session.mjs` does not pass it. Splitting a pass per pipeline adds a cost per
  split, which on 200 small dispatches a substep is not negligible: the split timings are for
  comparing passes; totals come from the batch clock.
- `binWork()` gives block updates made against a single timestep's; `ARGS[60..62]` in
  `bins_args.wgsl` keep running totals.

## 3. Stage 1: measurement

### 3.1 Per-phase, per-pass profile of cycles

Extend `PassProfile` (move it to `src/gpu/profile.ts`, keep the metric's use) with
`dispatchWorkgroupsIndirect` and a tag scope, and give `AmrSim` an optional `profile` as
`MetricBlocks` has. `encodeCycle` and `encodeSteps` tag each pipeline with its phase:
`s0` (first substep), `mid` (substeps 1 to 2^K - 2), `last`, `bins` (setBins and the lists),
`cycle` (cycle-end bookkeeping), `step` (single steps). Texel counts of indirect passes are not
known when encoding, so `bins_args.wgsl` also appends one record a substep to a small log
buffer (substep, |LA|, |LU|, |LL|, |LD|; 256 entries, 5 words each), read back with the profile.

Two synthetic measurements need a debug override (a global like `AMR_GRAVITY_SEQUENTIAL` in
`amr/gravity.ts`), `AMR_BINS_FORCE`:

- **Empty substeps:** every leaf forced to the cycle's top bin, so substeps 1 to 2^K - 1 have
  empty lists. Their GPU time is the pure fixed cost of a substep: does an indirect dispatch of
  zero workgroups cost ~1.7 us, or nothing?
- **Full substeps:** every block in bin 0. The difference from a single step is the per-block
  overhead of the bins' passes, pass by pass.

Problems, each with `tbins` 0, 4 and (where allowed) 5, through a static build on its own
preview port (`PW_PORT`), with developer features on for unquantized stamps, after a warm-up of
a few cycles and in batches long enough that readback gaps do not count:

| Problem | Why |
|---|---|
| Sedov 3D, 5 levels (as in `docs/numerics.md` section 18, -56% today) | deep, no gravity |
| Sedov 2D, 7 levels, 2048 finest (`amr-seven-levels`) | the deepest mesh; where a higher cap would pay |
| Evrard, 128 finest, 2 and 3 levels | self-gravity alone, energy conserved |
| `tidal-disruption`, n = 1024, 6 levels, a stretch around pericenter | the case to win |
| Kelvin-Helmholtz 2D, AMR | where bins pause and cost 9% |

Output: for each, the GPU ms per unit of simulated time by phase and by pass, the share of the
mid substeps' time that is fixed (empty-substep cost times the number of substeps), the
substep log's active counts, and V-cycles run per single step (`AmrGravity.stats[0]`) against
the three run per substep.

### 3.2 What a higher cap could buy

Before building stages 5 and 6: a variant of `bins_init.wgsl` (debug, same override) that also
counts each leaf's bin without the clamp to `KMAX` (`floor(log2(dtb / dt))` up to 16) into a
histogram in `binArgs`. From it, the block updates per unit time for any cap K:
`sum over leaves of 2^(K - min(k_b, K))` per cycle of 2^K substeps, against `N_leaf * 2^K`. This
is the most stages 5 and 6 can save, before the relaxation sweeps (which only make bins faster)
and before overheads. If it is under 15% fewer block updates than K = 5 on the 7-level Sedov and
the tidal disruption, stages 5 and 6 stop here.

### 3.3 An energy budget the tidal disruption conserves

- A ledger of external work: `amr/update.wgsl` and `amr/correct.wgsl` already form the energy
  each point-mass and frame kick adds (`dot(kx, ...)`); sum it per workgroup into a buffer and
  reduce it with the diagnostics. Also the energy carried out through open faces and taken by
  sinks, which `docs/numerics.md` section 14 found dominant in open boxes. Then
  `eTot - W_ext + E_out + E_sink` is conserved up to the scheme's error.
- The decomposition of `docs/numerics.md` section 14, per block-step: the half-step term
  `sum Δρ (½(Φ_start + Φ_end) - Φ_charged)` (all three are on the GPU at the closing kick; Δρ is
  not, see 5.1), the solve's asymmetry at cycle ends, and the dual-energy synchronization's
  change. With bins, the half-step term splits by bin.
- A clean case with no external field: a polytrope moving across a closed box on 4 to 5 levels
  (the white dwarf at 0.05 of `docs/architecture.md` "Gravity on blocks" is a starting point),
  where total energy is conserved in principle and bins come from the depth.

Stage 1 is done when these tables exist for every row above, and the three hypotheses below are
each confirmed or ruled out by number.

- H1: ungated substep V-cycles are most of the extra gravity cost per block.
- H2: the fixed cost of an empty substep with gravity is 0.2 ms or more.
- H3: the tidal disruption's extra drift with bins is mostly the half-step term (5.1), not the
  extrapolated boundaries of partial solves or the hole's time-asymmetric pull.

## 4. Stage 2: the fixed costs out

In order of expected gain (to be re-ordered by stage 1). Each lists whether results stay
bit-identical.

1. **Gate the substep V-cycles.** `AmrGravity.encodeSolveB`: a residual pass over LA
   (`residual.wgsl` with a bind group over `listAct`) and the gate (`gate.wgsl`, which already
   sizes from `LIST[0]`, bound to `listAct`) before cycles 2 and 3, as `encodeSolve` does. Not
   bit-identical. If zero-size indirect dispatches cost ~1.7 us (H2), the count matters too:
   then also measure one cycle a substep (warm-started from the prediction, one cycle was
   enough on the uniform grid: `docs/numerics.md` section 13), against Evrard's energy.
2. **Predict the potential only where it is read.** Today every inactive cell is advanced in
   place each substep. Instead:
   - `bins_lists.wgsl` adds a list LH: inactive blocks that share a face (or, at a coarse-fine
     face, a parent or child) with a block of LA. Only those are read by a substep's solve.
   - A pass over LH writes the closed form `Φ = Φ_s + τ r1 (+ ½ τ² (r1 - r0)/dt_k)`, with
     `Φ_s` the block's last solved potential (`phiOld`'s texels, which `sync.wgsl` keeps as
     `PSOLVED`), `τ = (BIN[0] mod 2^k) dt` the time since that solve (known from the bin and
     the substep alone), and the rates `DPHI`, `DPHI0`. The same pass runs over LA first, as the
     active blocks' warm start. Closed form, so nothing accumulates and a block never read is
     never touched.
   - At the last substep, one pass over all blocks before the full solve (once a cycle).
   - Not in-place hot-kernel branches: the stencil keeps reading across faces as now
     (a rarely taken branch in the smoother once cost 3x: the multipole boundary, moved out on
     2026-11-26).
   Not bit-identical (closed form against accumulation; quadratic is stage 3's choice).
3. **Point-mass and frame sums over the blocks in use.** First, the cheap part: the first
   reduction stage of `MassSums` and the frame's `Reducer` cover `[cap * 16, 16, 16]`; size them
   to `tree.highSlot` (a uniform rewritten after each re-mesh), which helps single steps too and
   is bit-identical. Then, if stage 1 shows the sums still matter on substeps: per-block
   partial records (mass and moments about the block's center, `nAll` records), recomputed
   cell by cell for LU each substep, and an inactive block's pull on the hole taken from its
   moments at the hole's current position (error of order (block size / distance)^3; the blocks
   near the hole are the fast ones and are summed cell by cell). Not bit-identical; judged by
   the hole's trajectory against today's.
4. **The update split by refined faces, with bins.** `bins_lists.wgsl` splits LU into leaves
   with and without a refined face neighbor (the same test the CPU lists `listPlain` and
   `listMatch` make), with two dispatch triples, and the `MATCH = 0` pipeline is built when
   `K > 0` too. To check: that nothing of the bins' deposit logic sits under `MATCH`.
   Bit-identical per block (the single-step split was).
5. **Deposits.** If stage 1's LD count is a sizable share of LU: a face-strip kernel for deposit
   leaves (2 x 16 x 16 cells per faster face) instead of a whole-block update and commit.
6. **Bookkeeping.** A ring of ask buffers instead of `createBuffer` every cycle; the per-level
   `rhs_restrict` dispatches only up to the deepest level present in LA's ancestry (at most
   `levels`); tick, advance and args merged where their order allows. Small, bit-identical.
7. **Fewer dispatches in the small sublevels**, only if H2 holds after items 1 and 2: the
   sublevels of 4, 2 and 1 cells per block (64, 8, 1 cells) fit one workgroup, and on a
   substep the active set is small, which is where the 2026-11-26 measurements said fusing the
   coarse multigrid levels pays. Fused per block in workgroup memory, ~36 dispatches of a cycle
   become one, but the coarse correction becomes block-local instead of level-wide (it reads
   across faces today: `smooth.wgsl`, global coloring). Measured against convergence and
   Evrard's energy before it is kept.

The refinement check's wait at each cycle's end is not changed here: longer cycles amortize
it, and stage 6 pipelines intra-cycle checks.

## 5. Stage 3: gravity on substeps

### 5.1 The half-step correction on blocks

Port the uniform grid's correction to `amr/correct.wgsl`, for single steps and per-block steps
alike:

- Charge the work in the update with the block's last solved potential, not an extrapolation
  (`half_off.wgsl`, `half_curve.wgsl` replaced by `phi()` where the flux form and an energy
  equation are on; the well-balanced reconstruction then sees Φⁿ as the uniform grid's does).
- Keep the change of density over the block's whole step, deposits included: an `r32float`
  atlas, written by the update (`+=` for a deposit leaf, `=` for a block starting a step).
  4 bytes a texel; counted in the memory budget (`noteAllocation`).
- At the block's closing kick: `E -= ½ Δρ (Φ_end - Φ_start)`, with `Φ_start` from `PSOLVED`
  (bins) or `phiOld` (single steps). On a substep `sync.wgsl` overwrites `PSOLVED` before the
  kick runs; either the correction moves into a pass between the solve and the sync, or
  `PSOLVED` gets a second texture to take turns with. The correction comes before the dual
  energy synchronization, as on the uniform grid.

Expected: Evrard's half-step term near zero on blocks as on the uniform grid, with and without
bins, and the bins' energy no longer depending on how far a slow block's step reaches. That is
the change most likely to let cycles of 32 run with gravity.

### 5.2 Prediction of inactive potentials

Stage 2's closed form with the quadratic term, `½ τ² (r1 - r0) / dt_k`, from the two rates the
block already keeps: GIZMO's "inactive elements predicted with higher derivatives". Measured
on Evrard with cycles of 32 against the linear form.

### 5.3 What the hole feels

If stage 1's budget shows the gas-hole exchange matters: inactive blocks' contribution to the
hole's pull taken at the substep's time, from the block's moments at the start and end of its
step interpolated linearly (the start's moments kept per block, `nAll` records), instead of the
end-of-step state. Measured by the total momentum of gas and hole in a closed box.

### 5.4 Then

- `MAX_TIME_BINS_SELF_GRAVITY` from 4 to 5 if `amr-time-bins-32`'s Evrard passes the criterion of
  section 9.
- Self-gravity out of the refusals of automatic bins (`AmrSim.timeBins`, `refused`), once the
  tidal disruption and the moving star pass section 9. Obstacles stay refused (their forces are
  summed over steps all blocks take together; unrelated to this plan).

## 6. Stages 4 to 6

### 6.4 Stage 4: a cost model instead of 80% and 65%

The thresholds stand for "the bins' extra passes cost more than the updates they save". Stage 1
gives the passes' costs; the GPU already counts the work. Model, per poll window:

```
T_bins   = a_u ΣLU + a_a ΣLA + a_g ΣLA_gravity + c_s substeps + c_c cycles
T_single = (b_u N_leaf + b_a N_all + b_g N_all + c_1) steps_equivalent
```

with the sums from `ARGS[60]`, `ARGS[61]` and the substep log, and the constants per
configuration class (gravity or not, 2D or 3D, MHD or not) from stage 1, kept in a table in
`amr_sim.ts` with their measurement noted beside them, as GIZMO keeps tunable thresholds.
Pause when `T_bins > T_single` with a margin (10%) and the present doubling of pause lengths
for hysteresis.

Deterministic: decisions come from counted work, not timings, so a run decides the same pauses
in the page, through `run()` and in a replay (which still logs them as 'bins' actions). A
measured mode (the batch clock's GPU ms per simulated time in each mode) is possible but would
make results depend on timing; not the default.

The same model can choose the cycle's length (today the slowest bin asked for, `BIN_ASK_LAG`
cycles back): longer cycles spread the per-cycle costs (the check's wait, setBins, the full
solve) over more substeps; stage 1 says whether that is ever worth a fixed `dt` held longer.

### 6.5 Stage 5: re-binning within a cycle

Why a cycle cannot simply grow: `dt` and every bin are fixed for its length, with no new look at
any block's signal speed (`docs/numerics.md` section 18: at cycles fixed at the most bins, the
near-vacuum disk went non-finite within one cycle). At 256 substeps the fastest blocks take 256
steps at a `dt` chosen once.

GADGET's rule ([Springel 2005][S05]) fits the scheme: at substep `s` the blocks starting a step
are exactly the blocks synchronized at `s` (bin at most the trailing zeros of `s`), and each may
take a new bin then, at most that number. So, each substep, over LA:

- The assembly over LA already writes a rate row per workgroup at the block's list position
  (`redDt.first`, binding 6 of the substep's assembly group): a block's own CFL limit, fresh.
- A pass over LA: new bin = min(the CFL bin, the old bin, the trailing zeros of `s`), and no
  more than one above or below any face neighbor's (inactive neighbors cannot change), and no
  slower than a coarser neighbor. A few relaxation sweeps over LA only (they cannot pass
  through inactive blocks). Parents in LA take their children's fastest.
- Where the CFL bin is below what the neighbors allow, the block takes the lowest bin they
  allow and an overrun counter is incremented. `dt` itself cannot shrink within a cycle (slow
  blocks have already stepped to the cycle's end), so the cycle's `dt` gets a safety factor that
  grows with K, to be measured.
- The lists and dispatch sizes are rebuilt after this, as now.

Stage 5 stops if the overrun counter is not zero on the test problems with the safety factor at
0.8 or above, or if non-finite cells appear: then the cap stays at 32 and stage 6 is not built.

### 6.6 Stage 6: re-meshing the synchronized part within a cycle

Why a cycle cannot grow past 32 otherwise: the mesh is checked between cycles only. At a third
of a cell per step, a block that takes 2^m steps between checks carries a feature 2^m / 3 cells;
32 steps carry it 11, inside the 16-cell buffer block; 128 would carry it 43 (`MAX_TIME_BINS`
comment). What matters is the number of steps a block takes between re-meshes, not the cycle's
length: a block in bin k takes 2^(K - k) steps a cycle.

So: every block may be re-meshed after at most 32 of its own steps. Blocks in bins `>= K - 5`
already are (at the cycle's end). Blocks in bins below `J = K - 5` are synchronized at every
multiple of 2^J substeps; there:

- The refinement indicator over the synchronized leaves only (`flag.wgsl` over LL), read back
  without blocking and applied 2^J substeps later, as pipelined checks are applied at the next
  check now (`AmrSim.pipelinedChecks`).
- `BlockTree.adapt` with a frozen set: only blocks synchronized at the application substep, and
  not sharing a face or edge with an unsynchronized block after the change, may split; 2:1
  balance cascades that would cross into the frozen set are dropped until the cycle's end.
  Merges only at cycle ends.
- New blocks are filled by the existing regrid passes (`amr/regrid.wgsl`), get the potential of
  `amr/gravity/new_blocks.wgsl` with no history (`DPHI` zero), and the bin of their parent.
  They are synchronized, so they need no half-step prediction (`mid_on.wgsl`).
- The tables change mid-cycle. `queue.writeBuffer` (uploadTree) lands before every command of
  the encoder being built (found 2026-11-28), so the re-mesh needs its own submission between
  substeps, as split cycles already make (`openCycle`).

Then `MAX_TIME_BINS` to 8 (cycles of 256): the per-k pipelines (`pBinsCap`, the clock and tick
variants) are already built per k; the sweeps grow with K; `BIN_WANT` and the substep counter
`BIN[0]` are wide enough. Before it: the pre-existing bug that a movie's frame times change a
run with cycles of 32 (tbins = 5; "4 and fewer pass") must be understood and fixed, since longer
cycles would make it worse.

Stage 6 is worth building only if stage 1's histogram promises it (section 3.2) and stage 5
held. It is the largest change here: the tree's adaptation and every table become mid-cycle
state.

## 7. Files

| File | Stages |
|---|---|
| `src/gpu/profile.ts` (from `src/gr/profile.ts`), `src/gr/z4c_blocks.ts` (import) | 1 |
| `src/amr/amr_sim.ts`: `encodeCycle`, `cycleDone`, `buildBins`, `pollBins`, `timeBins`, constants | 1-6 |
| `src/amr/bins_args.wgsl` (substep log, new list triples), `bins_lists.wgsl` (LH, LU split), `bins_init.wgsl` (histogram), `bins_relax.wgsl` (over LA) | 1, 2, 5 |
| `src/amr/gravity.ts`: `encodeSolveB`, `encodeExtrap` (replaced), `setBins` | 2, 3 |
| `src/amr/gravity/extrap.wgsl` (closed form over LH and LA), `sync.wgsl`, `half_on.wgsl`, `half_curve.wgsl`, `half_field.wgsl`, `half_off.wgsl`, `gate.wgsl`, `residual.wgsl` | 2, 3 |
| `src/amr/correct.wgsl`, `src/amr/update.wgsl` (Δρ, ledger) | 1, 3 |
| `src/gravity/mass_sums.ts`, `src/gpu/reduce.ts` (first stage sized to the slots in use), `src/amr/bh_moment.wgsl` | 2, 3 |
| `src/amr/tree.ts` (`adapt` with a frozen set), `src/amr/regrid.wgsl` | 6 |
| `src/validation/tests.ts` (`timeBinsRun`, `amr-time-bins*`, `amr-seven-levels`), `tests/gpu/api.spec.ts` | all |
| `docs/numerics.md` sections 14, 18; `docs/architecture.md` | 7 |

## 8. Risks

- Stage 2's gains may be small if zero-size indirect dispatches are free and the kernels are
  already proportional: then the 9% on the tidal disruption is mostly gravity's per-block cost
  (H1) and 5.1, and stages 5-6 decide the rest.
- The half-step correction changes every self-gravitating AMR run, not only those with bins.
  The AMR gravity validation entries must hold or improve.
- Re-binning within a cycle (stage 5) under the one-bin neighbor rule may leave fast blocks
  unable to go faster when they need to; the overrun counter is there to say so rather than to
  hide it.
- Mid-cycle re-meshing (stage 6) interacts with speculation behind checks, held steps,
  split cycles, replay and movies, each of which has needed its own fixes before
  (`docs/architecture.md`). Every one of the existing tests of those must pass unchanged.

## 9. Tests

Benchmarks by time to `tEnd` after `reset()` (not ms per step: bins change the steps), on a
static build on its own port, the GPU otherwise idle, each run twice and the slower dropped.

Stage 1:
- The profile's total GPU time per cycle within 15% of the batch clock's for the same cycles
  run without the profile (the splitting's cost), on every problem of 3.1.
- The tables of 3.1, the histogram of 3.2 and the budget of 3.3 written into this plan, and
  H1-H3 each answered.
- With the ledger, the tidal disruption without bins conserves `eTot - W_ext + E_out + E_sink` to
  within 2e-3 of |E| to t = 2 (else the ledger is incomplete, and is fixed before it judges
  bins).

Stage 2:
- `amr-time-bins`, `amr-time-bins-32`, `amr-seven-levels`, `amr-split-cycles`, and the replay and
  movie tests of `tests/gpu/api.spec.ts` pass; items marked bit-identical leave every leaf cell
  of a 3D Sedov with tbins 4 identical to the bit.
- Fixed cost of an empty substep with gravity (3.1's measurement) halved at least.
- With gravity, per-block cost of a full substep (all blocks in bin 0) against a single step:
  at most 1.25 times (today 1.5-1.7 per the docs).
- Sedov 3D (5 levels) and 2D (6 levels) with bins: time to `tEnd` no worse than today (3%).

Stage 3:
- Evrard, 128 finest, 2 levels, t = 0.8, two V-cycles: energy lost with bins at most 1.1 times
  that with one timestep (today about 1.0); with 3 levels and cycles of 32, at most 1.2 times
  (today 4 times: 2.3e-3 against 5.7e-4).
- Evrard without bins on blocks: the half-step term of the decomposition below 1e-5 of |E|
  (on the uniform grid it went from -2.7e-3 to about zero).
- The moving polytrope of 3.3 in a closed box: energy drift with bins at most 1.2 times without.
- The tidal disruption (n = 1024, 6 levels, t = 2) with bins: the ledger's conserved energy
  drifts at most 1.2 times as much as without, and the run takes at least 25% less time than
  with one timestep (today 9%). If stage 1's histogram and profile put the attainable saving
  below 25%, the criterion is 70% of what they predict.
- The AMR self-gravity validation entries (`amr-gravity-*`, `sym-evrard` on blocks) pass, with
  energy drifts no larger than today's.

Stage 4:
- Kelvin-Helmholtz 2D on blocks: time to `tEnd` with automatic bins within 3% of `tbins = 0`
  (today +9%). Sedov 2D and 3D: within 3% of stage 2's times. The tidal disruption: the model
  keeps bins on.
- Replay of a played run with automatic bins, bit for bit (as `api.spec.ts` checks today).

Stage 5:
- The 7-level 2D Sedov with K = 5 and re-binning: radius within 0.5% of the 4-level run, mass and
  energy to 1e-6, overrun counter 0, time to `tEnd` within 3% of stage 2's.
- The hydrodynamic near-vacuum disk that blew up at t = 0.071 with fixed long cycles
  (`docs/numerics.md` section 18), with cycles held at 32 regardless of the leaves' asks: finite to
  t = 0.1, overruns 0.

Stage 6:
- `amr-seven-levels` with K = 6 and 7: radius within 0.5% of the 4-level run, deepest level 7
  at the shock, mass and energy to 1e-6, fluxes matched across levels (`fluxMismatch`), fewer
  block updates than K = 5, and time to `tEnd` at least 10% less than K = 5.
- The tidal disruption with K = 6: the stage 3 criteria, and less time than K = 4 and 5.
- `amr-split-cycles` and the movie test with K = 6: bit for bit as now with K = 4.

## 10. Open questions

- Does an indirect dispatch of zero workgroups cost the ~1.7 us of a dependent dispatch on
  Chrome/D3D12 and on Vulkan? It decides whether item 7 of stage 2 is needed. Not measured.
- How many V-cycles does a single step's gate run on the tidal disruption, on average? It sizes
  H1. `AmrGravity.stats` has it; never read for this.
- What the 40% of the tidal disruption was: tidal work and outflow that differ between two
  honest runs, or error. Not determinable from the code; stage 1's ledger answers it.
- Whether the measurement of 9% was made through `run()` (where the GPU idled 29% on this
  problem for other reasons) or in the page. Not recorded; stage 1 measures both.
- How much the point-mass sums over the atlas's capacity cost: their first reduction stage's
  size is the capacity, but the kernel may exit fast on empty slots. Not measured.
- Whether the bins' deposit logic in `amr/update.wgsl` depends on `MATCH` (stage 2, item 4).
  Not checked line by line.
- Whether the hole's time-asymmetric pull (section 2, "Gravity between solves"; 5.3) matters at the level of the other errors.
- Whether a cost model fit on one GPU class (Ampere) holds on others; the constants may need a
  row per class, chosen from the adapter.
- Stage 6: whether the frozen-set rule leaves enough blocks free to re-mesh where the fast
  feature is, or whether 2:1 cascades block it often. Only a run of the tidal disruption can say.

## References

- [H26]: Hopkins, P. F. et al. 2026, the GPU release of GIZMO, arXiv:2612.17558. Ideas only
  (active-only substeps, amended lists, prediction on access with higher derivatives, dispatch
  chosen by active count); its GPL source was not consulted.
- [S05]: Springel, V. 2005, MNRAS 364, 1105 (GADGET-2: power-of-two time bins, new steps taken
  at a particle's own synchronization point).
- [SM09]: Saitoh, T. R. & Makino, J. 2009, ApJ 697, L99 (a neighbor timestep limiter).
- Berger, M. J. & Oliger, J. 1984, J. Comput. Phys. 53, 484 (subcycling in time on refined grids).
- Berger, M. J. & Colella, P. 1989, J. Comput. Phys. 82, 64 (flux correction).
- Springel, V. 2010, MNRAS 401, 791 (the flux form of gravity's energy source).
- `docs/numerics.md` sections 13, 14, 17, 18; `docs/architecture.md` "Regridding",
  "Gravity on blocks", "Per-block timesteps on the GPU"; `plans/multi-gpu.md` section 5.4;
  `plans/evolving-metric.md` section 9 ("Where the time goes", the profile this reuses).

[H26]: https://arxiv.org/abs/2612.17558
[S05]: https://doi.org/10.1111/j.1365-2966.2005.09655.x
[SM09]: https://doi.org/10.1088/0004-637X/697/2/L99
