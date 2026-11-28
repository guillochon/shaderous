# Doron Kushnir's feedback on v0.4.0: status and plan

**Progress (2026-11-27):** points 1 and 2 are done. The tube and collision sweeps confirmed his
numbers (`paper/research/measurements.md`; scripts in `tools/burn/limiter/`). The paper, the
preset tooltips, the option tip and `docs/numerics.md` §20 are rewritten, and both papers are
cited. The collision at 470 km cells made 0.40 Msun (added). Point 3: the reference is fixed
(step 2 below). `build_net.py` builds pynucastro's aprox13, which burns carbon 1.8 times and
oxygen 3-4 times faster than the first reference. The first reference is kept as
`aprox13_features.py` for the inputs. The data is not re-labeled and the network is not
retrained (steps 1 and 3-6).

Checked against `main` at bdbc31e (2026-11-27). Since v0.4.0 the only burning commits are the
burning watch (fec7208) and a dispatch fix (dda05d8). The network weights
(`src/burn/aprox13_net.ts`, last changed in b04be38), the tube and collision presets, and the
text he quotes are all unchanged. So every point still applies.

## 1. The limiter: the igniter fails, not the limiter

**Status: still wrong in the text.** The claim appears in four places:

- `paper/paper/main.tex:294`: "$f_{\rm b}$ below about 0.2 stopped even resolved detonations".
- The tooltips in `src/presets/detonation-co.json:98` and `src/presets/wd-collision-burning.json:64`:
  "They use 0.1, but here anything under about 0.2 stops even resolved detonations".
- `docs/numerics.md:1965` and `docs/setups.md:529` only cite Kushnir et al. 2013. They don't
  repeat the claim, but they give no condition for when the limiter applies.

His diagnosis is consistent with the setup. The default igniter is a 30 km layer at
`tign` = 4e9 K (`src/setup/parts/flows/co_detonation.ts:58`), which only raises the pressure. It
ignites without the limiter because a 2 km cell burns completely in one step. With the limiter,
the ignition region has to be about dx/f across.

Plan:

1. Reproduce his runs on a static build (see the memory note on GPU tests). Run the tube at
   n = 512 with `tign` = 8 for f = 0.05, 0.1, 0.2, 0.4 and 0, and for layer widths of 30 and
   200 km. Record the front speed (he reports 12,040 and 13,580 km/s against 13,620 km/s with
   the limiter off). Also run `tign` = 4 at widths of 15 and 60 km to confirm that those fail.
2. Rewrite the paper paragraph. The limiter does not stop resolved detonations. A hot-spot
   igniter needs a region about dx/f across to start one. With `tign` = 8, or a wide enough
   layer, f = 0.05 to 0.1 gives the unlimited front speed to within 0.3%. Cite Kushnir, Wygoda &
   Sharon 2020 (arXiv:2008.08592, Sec. 2.2, Table 1) and Kushnir & Katz 2020 (MNRAS 493, 5413),
   including the condition that dx/f must be much smaller than the other scales. Also say that
   0.5 to 4 km cells at 1e7 g/cc don't resolve carbon or oxygen burning, which is the regime the
   limiter is for.
3. Rewrite both preset tooltips the same way, in short form: what f does, that the ignition
   region must exceed about dx/f, and the citations. Add one sentence with the dx/f condition to
   `docs/numerics.md` §20, then regenerate `docs/setups.md` if it is generated from the option
   table.
4. Add both papers to `paper/paper/references.bib` and `bibcodes.json`, and to the reference
   list in `docs/numerics.md`. Run the citecheck pass on the new claims.
5. Optional: make the tube's igniter work with the limiter on, so turning the limiter on in the
   preset doesn't look like a failure. Either raise `tign` when the limiter is on, or add a
   velocity-gradient igniter, which he says needs less than a hot spot. Decide after step 1.

## 2. The collision: unresolved, so not comparable with 0.41 Msun

**Status: still in the paper (`main.tex:294`) and the preset blurb.** The paper places the
yield (0.45 earlier, then 0.52 Msun) between the 0.41 and 0.51 Msun of Kushnir 2013 and Raskin
2010. It also reads the limiter's near-zero yield as the limiter suppressing the detonation.
He gets 0.64 Msun on v0.4.0, 0.67 and 0.74 at CFL 0.6 and 0.4, and 0.04 at n = 64. With 940 km
cells, dx/f at f = 0.1 is larger than the star.

Plan:

1. Re-measure the shipped preset on current `main`, then sweep CFL (0.4, 0.6, default) and
   resolution (n = 64, 128, default, and finer if memory allows). Compare 0.52 (b04be38)
   with his 0.64 (v0.4.0) to see whether hydro changes since b04be38 moved the yield.
2. Rewrite the paper: present the collision as a demonstration, not a converged yield. Report
   the spread with CFL and resolution. Drop the comparison with the 0.41/0.51 Msun values, or
   keep it only with the caveat that those needed km-scale cells and a resolved shock ignition.
   Restate the limiter result: at 940 km cells dx/f is larger than the star, so a near-zero
   yield with the limiter means the run is unresolved, not that the limiter is wrong.
3. Update `paper/research/measurements.md` with the new numbers. Check the preset blurb ("detonate
   where they meet") and the tooltip against what the runs show.

## 3. The network: silicon burning too fast and dependent on the step

**Status: reproduced.** I ran the shipped network (two-unit edit, half-precision weights,
`train.roll`, temperature following the energy release) against `burner.py`. The script is
`stepdep.py` in the session scratchpad.

| Case | Reference X(Ni56) | Network |
|---|---|---|
| 1e7 g/cc, 3.5e9 K, C/O, at 0.1 s | 0.647 | 0.049 at 1e-5 s steps; 0.801 at 3e-5 s; 0.786 at 1e-4 s; 0.704 at 1e-3 s |
| 2.1e7 g/cc, 4.4e9 K, C/O, at 1.2e-4 s | 0.186 | 0.705 in one step; 0.292 at 1e-6 s steps; 0.65-0.70 at 3e-6 s and longer |

The jump between 1e-5 and 3e-5 s steps is a split between two branches: short steps stall in
silicon and long steps run to nickel. Neither branch matches the reference. Our earlier
evaluation missed this because it scored at 1, 0.3 and 3 ms steps and scored errors at times,
not across step sizes. The weight edit fixed a silicon-sulfur runaway near 4e9 K, but these
states (fresh C/O at 3.5-4.4e9 K, at 10-100 μs steps) are not in its gates' data.

The proton point is also confirmed. `tools/burn/build_net.py` folds (a,p)(p,g) and then
removes `p`, which also drops the p-exit branches of C12+C12, C12+O16 and O16+O16. aprox13
(Timmes 2000) keeps those rates at their full totals. So the reference is not aprox13 for
carbon and oxygen burning, even though the docs and paper call it "like aprox13".

Plan:

1. Add a test that would have caught this: step-size consistency. For a grid of hot C/O and
   Si/S states (1e6.5 to 1e8 g/cc, 3 to 5.5e9 K), roll the network to 1 ms and 0.1 s with steps
   from 1e-6 to 1e-3 s, and compare each with the reference. Put it in `weightprog/paired.py`
   as a fifth regime, "silicon burning across steps", and add a few cases to the unit tests as
   regression bounds.
2. Fix the reference first, because retraining against a reference that will change wastes a
   round. In `build_net.py`, keep the p-exit branches of the three heavy-ion reactions
   aprox13's way. Assume the proton is captured at once and route each branch to the
   alpha-chain product it effectively makes (the Timmes 2000 / aprox13 treatment, e.g. C12+C12
   → Na23+p counted as → Ne20+α at the same Q, or follow pynucastro's aprox13 example if it has
   one). Then check induction times and final compositions against an independent aprox13,
   such as pynucastro's or the Timmes Fortran, on his cases. He found a factor 1.9 for carbon
   and 4.7 for oxygen, so this should close.
3. Regenerate the trajectory data with the corrected reference (`reburn.py` re-labels the
   stored states). Add trajectories that start in his regime at hydro-like steps of 1e-6 to
   1e-4 s.
4. Retrain from 35b with DAgger rounds that include rollouts at several step sizes. Add a loss
   term for step consistency: one step of 2dt should match two steps of dt, which targets the
   branch split directly. Then decide whether the two gated units are still needed or should be
   refitted.
5. If retraining can't remove the step dependence, add a runtime safeguard. Subcycle the
   network in the shader so no substep in the silicon-burning regime exceeds a fixed step, or
   switch to an NSE/QSE relaxation scheme above about 4.5e9 K (Kushnir's own approach). This is
   a fallback, not the first choice.
6. Rerun the tube (front speed, ash), the collision and the sub-Chandra yields with the new
   network, and update the paper's network paragraph (`main.tex:292`), `docs/numerics.md` §20
   and `CHANGELOG.md`. In the paper, say that the reference keeps aprox13's heavy-ion branches
   and report the step-consistency test.

### Results so far (2026-11-27/28)

All scores are against the new reference. "General" is run_rounds.py's metric, the mean p99
over 4 times (lower is better). "Spread" is stepscore.py's X(Ni56) at 0.01 s across steps of
3e-6 to 1e-3 s, p90, for hot C/O / Si/S.

| Model | How | General | Spread |
|---|---|---|---|
| shipped (35b + gates) | | n/a | 0.35 / 0.49 |
| 35b | | 0.477 | 0.34 / 0.56 |
| 36a | round 36: plain fine-tune on the re-labeled data | 0.349 | 0.58 / 0.55 |
| 37, 38 | further plain rounds | 0.36-0.52 | (not kept) |
| unrolled, 1500 steps, local | weight 0.05, 2-32 steps, clipped to 1x | (val worst 0.90) | 0.28 / 0.47 |
| 39c (Unity) | same, a full round | 0.78 | 0.38 / 0.61 |
| exp A | 2-step stretches only, full round | 1.66-2.0 | collapsed |
| exp B | 2- and 4-step stretches | 1.85-2.0 | collapsed |
| exp C 40c | +8000 burns in Kushnir's regime (gen_kushnir.py), plain round | 0.416 | 0.58 / 0.80 |
| exp D 40c | plain round at lr 1.5e-4 | 0.359 | 0.67 / 0.70 |

Kushnir's two cases, for 36a: one 1.2e-4 s step from 4.4e9 K at 2.1e7 g/cm^3 now gives 0.15
(reference 0.19; shipped 0.71), fixed. At 1e7 g/cm^3 from 3.5e9 K, X(Ni56) at 0.1 s is still
0.03-0.87 across steps (reference 0.65).

What this says:
- The unrolled term's gradient is 10 to 3000 times the single-step gradient (ignition feedback
  through the temperature). Unclipped, it sets the direction of every step. Clipped to the rest,
  it still drags the fit, and over a full round even 2-step stretches collapse. A possible
  contributor not yet checked: spans up to 1 s give steps of up to 0.5 s, far past the
  simulator's 10 ms network step.
- More reference data in exactly this regime made the model worse there, so the limit looks like
  the per-step architecture, not the data.
- Next candidates: an equilibrium (QSE/NSE) relaxation above about 4.5e9 K, which is Kushnir &
  Katz 2020's own approach; or a different step structure. Ship 36a meanwhile? It fixes the
  single-step runaway and the proton exits, but not the step spread.

### The equilibrium treatment: a hybrid step (2026-11-28, prototype)

The surrogate burns carbon and oxygen. Once C + O < 0.03, silicon burning moves along the
reference's own path at the cell's (rho, T) (Townsley-style progress variable):
- `nse.py`: Saha NSE of the alpha chain, and `net_equilibrium` (the reference network's own fixed
  point at constant T, which screening moves away from Saha).
- `qse_table.py` writes `qsetable.npz`: for log rho 6-9.5 and T9 3-7, C/O burned at constant T.
  From C + O = 0.02 on, it records the path time t(p) and X(p) at 48 progress points. 547 of 615
  points are valid; the hot, low-density corner, where equilibrium is mostly helium, is not.
- `qse_proto.py`: `path_step` and `hybrid_roll`. The table is bilinear in (rho, T). The step
  inverts p to t, adds dt and maps back to p. The temperature follows the energy released, with
  the path taken at the step's mean temperature (a predictor-corrector).
- `stepscore.py hybrid:model.pt` scores it.

Checked so far:
- Silicon burning's clock is universal at fixed T. From burned C/O and from the self-heated
  reference's Si-rich ash, the path reaches each progress level at the same time with the same
  Ni (1e7 g/cm^3, T9 4.8: p 0.3 at 13 ms, p 0.5 at 40 ms).
- The path step composes exactly at fixed T: 1, 20, 200 and 2000 steps over 2 ms agree to 4
  digits.
- Kushnir's case 1 (1e7, 3.5e9 K, to 0.1 s) gives Ni56 0.66 at every step from 3e-6 to 1e-3 s
  (reference 0.65; 36a gave 0.03-0.87). It tracks the reference's T and composition within 0.01
  from 1e-4 s on. Case 2 gives 0.15-0.20 (reference 0.19); its 0.15 is the surrogate's single
  1.2e-4 s step, before the path is reached.
- Bugs found on the way:
  1. The progress grid started with a coarse interval interpolated in log t from t = 0, so cells
     jumped ahead on first reaching the path.
  2. Nominal against actual node progress gained about 7e-4 per projection, so small steps
     compounded it 10-fold.
  3. The energy released is not a usable progress variable above about 5e9 K. Helium from
     photodisintegration absorbs what nickel releases: at 1e7 g/cm^3 and T9 5.5, q changes by
     0.5% along the whole path. Cells stalled at "p > 1" in Si.

  The progress variable is now the iron group's mass fraction (Ti-Ni), monotonic along every
  path to 1% of its range.
- The step test (200 starts) with q-progress, before fix 3: the Ni56 spread at 0.01 s across steps
  was p50/p90 0.01/0.02 for C/O (36a: 0.08/0.58) and 0.01/0.10 for Si/S (36a: 0.14/0.55). The
  worst L1 was far better than 36a's at steps under 1e-4 s. At longer steps the C/O p90 was 0.59
  (36a 0.24-0.35), all from the q stall at T9 above 5.

With iron-group progress (and C + O < 0.03 to be on the path):
- Kushnir's case 1 gives 0.64 at every step from 3e-6 to 1e-3 s (reference 0.65). Case 2 gives
  0.15-0.18 (reference 0.19).
- The step test (200 starts), hybrid against 36a, p90:
  - Ni56 spread at 0.01 s: C/O 0.10 against 0.58, Si/S 0.06 against 0.55.
  - Worst L1 by step (1e-6 ... 1e-3 s): C/O 0.48 0.43 0.24 0.20 0.24 0.18 0.21 0.27 (36a 1.59 1.41 1.58
    1.27 0.35 0.30 0.24 0.27); Si/S 0.32 0.28 0.28 0.31 0.65 0.26 0.40 0.97 (36a 1.74 1.33 1.69 1.25 1.04
    1.03 0.94 1.24).
- What is left: Si/S at steps of exactly 1e-4 and 1e-3 s (medians 0.36, 0.50; 0.11 at 1.2e-4 s).
  Those starts hold up to 20% oxygen, so the surrogate takes their single first step to the first
  check, and 36a alone does the same (0.43, 0.53). That is the surrogate's long-step oxygen
  burning, not the path.
- On Unity (tools/burn/unity/stepscore.sbatch, job 2378076, one A100), both models at all eight
  step sizes took 16.5 min, against about 2 h locally. The numbers match the local run (within 0.05
  at the smallest steps). torch.compile is off there because the image has gcc but no g++.

For the shader version, the query readout should say which part burned the cell ("network" or
"silicon-burning path"), next to its species equations. The burn graph's rates
(`netReactionRates`, from the reference's REACLIB fits) don't depend on which part stepped the
cell. Add the label with the shader path, not before (decided 2026-11-28).

Unity is set up for this: tools/burn/unity/rounds.sbatch, the image at
~/containers/shaderous-burn.sif, and experiment folders burn-exp{A,B,C,D} beside burn-train.

## Order

1 and 2 are text changes after a few GPU runs and can ship soon. 3 needs the reference rebuilt,
the data regenerated and a retrain. Do 3.1 (the test) first, so the current failure is on record
before anything changes. A reply to Doron can go out after 1 and 2, with 3 described as in
progress.
