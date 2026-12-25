# Plan: cooling for opaque gas

Status (2026-12-25): not started; no Shaderous code was written for it. The numbers in section 3
were measured outside Shaderous, on three snapshots of one common-envelope run that had no
cooling. The costs in section 7 are estimates.

## 1. Goal

A cooling function that works where gas is opaque: heat leaks out slowly from deep, opaque gas,
and quickly once hydrogen recombines and the gas turns transparent. It should

1. need no radiation field and no shorter timestep,
2. work with adaptive blocks, per-block timesteps, self-gravity, point masses and the equation of
   state with recombination (`hhe`), which the common-envelope runs use together, and
3. report the light that the gas loses, so that a run gives a bolometric light curve.

The first use is stellar mergers and common envelopes. We ran a giant and its companion in 3D, and
handed the ejecta at several times to a 1D code that computes the light curve. The plateau should
not depend on the time of the handover, but it lasted 36, 83 and 142 days for handovers at days
368, 460 and 552. The 3D gas does not cool, so a later handover starts with heat that should
already have been radiated.

Cooling may also change the dynamics. In 3D radiation hydrodynamics of a red supergiant,
[Lau et al. (2025)][L25] found that radiative diffusion roughly halved the ejected mass.

| Stage | Result | Size |
|---|---|---|
| 1 | An opacity law that drops where hydrogen recombines | Small |
| 2 | The cooling function on uniform grids and blocks, with tests against known answers | Medium |
| 3 | The light tally, in the diagnostics and the CSV | Small to medium |
| 4 | The merger rerun with cooling at several handover times; the decision of section 6 | Runs, little code |
| 5 | Only if stage 4 fails: implicit flux-limited diffusion | Large |

## 2. What there is, and why it does not fit

- **Cooling functions** (`docs/numerics.md` §10): `power`, `ism` and `galaxy`. All three are
  optically thin: every photon escapes. On our snapshots, the thin rate with the right opacity
  would radiate $`10^{46}`$ to $`10^{47}`$ erg/s, a million times too much.
- **The integrator** in `hydro/cooling.wgsl` is what we need. It substeps a stiff rate, takes the
  temperature from the equation of state, never shortens the timestep, and limits the loss to 70%
  of a cell's energy per step. Its interface, `cool_rate(rho, T)`, has no information on how deep
  a cell lies.
- **Opacity laws** (`src/opacity/`): `constant`, `electron`, `kramers` and `dust`. None drops at
  recombination.
- **M1 radiation** (`docs/numerics.md` §24) is the accurate method, but it does not fit this
  problem. A pilot of the merger with it, not tuned, took steps about 20,000 times smaller than
  the gas alone, and its energy ran away. A reduced speed of light must stay well above
  $`\tau v`$ for diffusion to be right. With $`\tau \approx 1000`$ and $`v \approx 60`$ km/s that is
  $`0.2c`$, so little can be saved.
- **The multigrid for implicit pressure** (`amr/pressure.ts`) solves an elliptic equation with
  variable coefficients on the blocks. It is the starting point for stage 5.

## 3. The method, and what we measured

The loss per unit volume is that of [Lombardi, McInally & Faber (2015)][LMF15], who developed it
for particle codes with stellar mergers among the intended uses, and note that it also suits grids:

```math
\mathcal{C} = \frac{4\sigma T^4\,\kappa\rho}{1 + \tau^2},
\qquad \tau = \zeta'\,\kappa\rho H, \qquad H = \frac{P}{|\nabla P|}, \qquad \zeta' = 1.06 .
```

It is the thin rate where $`\tau \ll 1`$ and falls as $`1/\tau^2`$ where gas is opaque. The depth
comes from the pressure scale height $`H`$, so a cell needs only its neighbors. The same opacity
$`\kappa`$ (the Rosseland mean) is used in both limits, as those authors did. The method follows
[Stamatellos et al. (2007)][S07], who took the depth from the gravitational potential;
[Wilkins & Clarke (2012)][WC12] found that version accurate for spheres and poor for disks.

There are two sensible choices for the constants, and they differ by a factor of about 8 in the
light from our snapshots. We write the loss as $`4\sigma T^4\kappa\rho\,a/(1+(b\tau_H)^2)`$, with
$`\tau_H = \kappa\rho H`$:

- **published**: $`a = 1`$, $`b = 1.06`$, the formula above;
- **surface**: $`a = \tfrac12`$, $`b = \pi`$, which we chose so that an isothermal opaque slab radiates
  exactly $`\sigma T^4`$ per unit area.

### Against a diffusion solve

We averaged three snapshots of the merger onto $`64^3`$ cells, held the gas temperature fixed, and
solved for the radiation with flux-limited diffusion. The table gives each estimate's luminosity
over that of the diffusion solve.

| Estimate of the depth $`\tau`$ | Day 368 | Day 460 | Day 551 |
|---|---|---|---|
| **Pressure scale height, published** | **1.5** | **1.3** | **1.4** |
| **Pressure scale height, surface** | **0.19** | **0.16** | **0.18** |
| Radial depth through spherical shells, $`1/(1+\tau^2)`$ | 8.7 | 6.5 | 6.1 |
| Shortest of six rays along the axes, $`1/(1+\tau^2)`$ | 3.3 | 3.5 | 3.4 |
| Shortest of six rays, $`\tfrac12/(1+\pi^2\tau^2)`$ | 0.40 | 0.45 | 0.47 |
| Diffusion solve (erg/s) | $`2.9\times10^{40}`$ | $`4.1\times10^{40}`$ | $`4.9\times10^{40}`$ |

- **The published constants give the total to 50%** in these ejecta, with no information from
  outside the neighborhood of a cell. The surface constants are 5 to 6 times too low.
- **In a static atmosphere it is the reverse.** There $`\tau_H`$ is the true depth if the opacity is
  constant, and the light follows from an integral over depth. Down to $`\tau = 1000`$, a gray
  atmosphere radiates 22 times too much with the published constants, and 1.7 times the right
  amount with the surface ones. An isothermal slab radiates 5.9 times too much with the published
  constants.
- **So no single pair of constants suits both** the giant before the merger and the ejecta after
  it. The two pairs bracket the answer, and we plan to run both (section 6).
- **The error depends on radius.** With the published constants, the light from between 2200 and
  4500 solar radii is within 20% on each day; 54, 79 and 95% of the total comes from there. Between
  700 and 1500 solar radii the loss is 7 to 120 times too high. That excess is 46, 11 and 12% of
  the total, and over a long run it would cool gas that should stay hot.
- **Shells fail** because the ejecta are not spherical.
- **Rays are the fallback for the depth.** With the surface constants they are low by nearly the
  same factor on all three days, though by zone in radius the ratio runs from 0.33 to 0.92. A
  constant of 2.2 would correct the total, but it would be fitted to these snapshots. Rays also need
  sums across blocks and levels.

What these numbers do not show:

- The 50% agreement of the published constants is partly a cancellation, as the static atmosphere
  shows.
- The diffusion solve is itself approximate. Its light through the box's faces agrees with the
  net emission to 5%, and on day 460 seven times as many solver iterations changed the total by
  3%. We did not converge it at $`128^3`$. Its first two iterations
  were 6 and 4% above the same iterations at $`64^3`$.
- The gas in these snapshots never cooled, so their luminosities are far above those of a run with
  cooling, where the surface cools first. Only stage 4 tests that.

### The opacity

We computed the light with the same estimate of depth and four opacities, on $`128^3`$ cells:

| Opacity | Light over that with a tabulated opacity | Temperature at the photosphere |
|---|---|---|
| Table of Rosseland means | 1 | 5800 to 6000 K |
| `kramers` (built in) | 0.09 to 0.12 | 1800 to 2000 K |
| Fit with H⁻ (below) | 1.13 to 1.29 | 5900 to 6400 K |

With `kramers`, the gas stays opaque after hydrogen recombines, and the light is ten times too
low. The fit is that of [Metzger & Pejcha (2017)][MP17], in cm²/g with $`T`$ in kelvin:

```math
\kappa = \kappa_m + \left[\kappa_{\mathrm{H}^-}^{-1} + (\kappa_e + \kappa_K)^{-1}\right]^{-1},
```

with $`\kappa_m = 0.1Z`$, $`\kappa_{\mathrm{H}^-} = 1.1\times10^{-25} Z^{0.5}\rho^{0.5}T^{7.7}`$,
$`\kappa_e = 0.2(1+X)`$ and $`\kappa_K = 4\times10^{25} Z(1+X)\rho T^{-7/2}`$. Lowering
$`\kappa_m`$ from $`2\times10^{-3}`$ to $`10^{-4}`$ cm²/g raised the light by another 12 to 19%.
Dust is left out. It matters late, below about 1500 K.

## 4. In the code

### Stage 1: the opacity `recombination`

- `opacity/recombination.wgsl` with `kappa_planck` and `kappa_rosseland`, both the fit above, and
  its float64 mirror in `opacity/opacity.ts`. `physicalOpacity()` fills in the four coefficients
  from the units and the composition, and they fit in `P.kap`.
- $`T^{7.7}`$ overflows float32 in some units, so the coefficients are packed as logarithms and
  the terms are evaluated through `exp`, as `kramers.wgsl` does for $`T^{-3.5}`$.
- M1 radiation can use the law too, but its `kappa_planck` would then be a Rosseland mean. The
  description of the option has to say so.

### Stage 2: the cooling function `opaque`

- `cooling/opaque.wgsl` includes the `<opacity>` slot. `CoolingKind`, `COOLING_MODULES`,
  `packCooling` and the mirrors `coolRate` and `integrateCooling` gain the new kind.
  `P.cool` holds $`4\sigma a`$ in code units, $`b`$, one free number, and the temperature floor. The
  pair of constants is a setting.
- **The scale height.** A module variable `g_cool_H` that the update sets before
  `apply_cooling`, so that the thin functions and their interface do not change. $`\nabla P`$ is
  a central difference of the primitives at the start of the step, whose ghost cells are filled
  already. $`H`$ is held over the substeps, while $`T`$ and $`\kappa`$ are not.
- **Limits on $`H`$.** At a pressure maximum $`|\nabla P| \to 0`$ and $`H \to \infty`$, which
  turns cooling off there. That is right for the center of a star and wrong for a thin, dense
  shell, so we cap $`H`$ at the distance over which the density changes, $`\rho/|\nabla\rho|`$,
  only if the shell test of section 5 requires it. Across a shock $`H`$ is about a cell, and the
  gas there cools too fast; the size of that error has to be measured.
- **Callers.** `hydro/update.wgsl`, `amr/update.wgsl`, the two MHD updates, and the display of
  the cooling rate (`render/field_value.wgsl`). First version: the two hydro updates and the
  display; MHD is refused with the reason given.
- **Refused:** relativity, comoving coordinates, a run with M1 radiation (the light would be
  counted twice), implicit pressure (which has no cooling today), an equation of state without
  an energy, and a problem without physical units.
- **Per-block timesteps** need nothing new: a block cools over its own step when the step starts.
- **The temperature floor** stands for the light that falls on the gas from outside. Without it,
  transparent gas cools to the pressure floor.
- Presets of common envelopes gain the option, off by default until stage 4 has passed.

### Stage 3: the light

- `L cool` in the diagnostics and the CSV: the energy that cooling removed per unit time, summed
  over the leaves. It must be the energy actually removed. The rate evaluated at an output misses
  the cap of 70% and the floor.
- The update therefore has to add up `e - e0` itself. `amr/rad_escape.wgsl` shows how a total is
  kept on the GPU step by step; the choice between a further output of the update and a separate
  pass depends on the binding limits, which we have not checked. The same total closes the energy
  budget in the diagnostics.
- The light is what the gas emits, with no delay for its travel, and in the gas's frame.

## 5. Tests

| Test | Known answer | Passes if |
|---|---|---|
| Uniform transparent gas | $`\dot e = -4\sigma T^4\kappa\rho`$ | The energy is right to 1% |
| Isothermal opaque slab | 5.9 (published) and 1.0 (surface) times $`\sigma T^4`$ | Within 10%, which tests the code and not the method |
| Gray atmosphere, $`T^4 = \tfrac34 T_e^4(\tau + \tfrac23)`$ | 22 (published) and 1.7 (surface) times $`\sigma T_e^4`$, down to $`\tau = 1000`$ | Within 10%, likewise |
| Opaque sphere that cools | Our own 1D diffusion solution, in float64 | The two pairs bracket the luminosity until half the heat is lost |
| Recombining slab | The same 1D code, with the fit and `hhe` | The two pairs bracket the speed of the front |
| The giant alone, before the merger | Its luminosity in the stellar model | The loss is recorded for both pairs |
| Thin, dense shell | The same 1D code | The loss is recorded, and decides the cap on $`H`$ |
| Refined and uniform grids | Each other | `L cool` agrees to 2% |
| Per-block and single timesteps | Each other | `L cool` agrees to 2% |
| Energy budget | Gas energy plus light is constant | To the drift of the same run without cooling |

The thresholds are choices, not predictions. The method is approximate, so tight
thresholds apply only where the formula is exact or where two runs of it are compared.

**Resolution.** On the snapshots the median cell where $`\tau \approx 1`$ had an optical depth of
only 0.01 at 44 solar radii per cell, so the photosphere seen in transparent gas is resolved. A
recombination front is sharper: opacity rises by orders of magnitude between 5000 and 8000 K. The
recombining slab is to be run at 4, 8, 16 and 32 cells per scale height to find what the front needs.

## 6. The decision after stage 4

We rerun the merger with both pairs of constants, at two resolutions, and hand it over at the same three times. The
light curve is now `L cool` before the handover followed by the 1D code's after it.

- **Pass:** the length of the plateau and the energy radiated agree between the three handovers to
  25%, and neither the choice of constants nor doubling the resolution changes them by more than
  that. This can happen, although the two rates differ by 8: the skin may cool until its loss is set
  by the recombination front and not by the constants. The option is then finished, and its
  documentation states the measured error.
- **Fail because the depth is wrong** (deep gas has cooled, by comparison with a diffusion solve on
  the new snapshots): use the shortest of six rays for $`\tau`$.
- **Fail because heat has to move between cells** (the front stalls, the plateau still depends
  on the handover, or the two pairs of constants disagree): stage 5.

The 1D code has approximations of its own, so agreement between handovers tests consistency. It does
not show that the light curve is right.

### Stage 5: implicit flux-limited diffusion

One implicit solve per step for the radiation energy, coupled to the gas's heat, with the multigrid
of `amr/pressure.ts`. It moves heat between cells, gives the right flux in opaque gas, and has no
free constant. Three things make it large:

- the coefficients span many orders of magnitude between cells. In our $`64^3`$ test a conjugate
  gradient solver with an algebraic multigrid preconditioner converged slowly, so the pressure
  solver's smoother may not be enough;
- the coupling to the gas is stiff and nonlinear in $`T`$;
- it must work with per-block timesteps, self-gravity and point masses. Implicit pressure is
  refused with several of these today.

[Hatfull & Ivanova (2025)][HI25] took a middle way for the merger V1309 Sco, in a particle code: a
flux-limited loss from each particle, estimated from its neighborhood.

## 7. Cost

- **Memory:** none for stage 2, which adds no field. Stage 3 adds a few numbers.
- **Time:** six more texture reads per cell for $`\nabla P`$, and up to 24 evaluations of the
  opacity and the equation of state in cells that cool fast. With `hhe` the second part dominates.
  We estimate 5 to 20% of a step, to be measured in stage 2.

## 8. Limits

- The gas only loses heat. Light from one part never heats another, so an outer layer lit from
  below comes out too cold.
- There is no force from radiation beyond what the equation of state's pressure includes.
- The light is bolometric. It has no color, no viewing angle and no light-travel delay.
- The total is uncertain by the spread between the two pairs of constants, a factor of 8 for a
  given state of the gas, and single cells are worse.
- There is no dust, so the light after the plateau is not to be trusted.

## 9. Open questions

- Whether the published constants stay the better pair for the ejecta once the surface has cooled.
- Whether the giant should start to cool only when the merger begins. Its own surface is thinner than
  a cell, so neither pair is right there.
- Whether the cooling of deep gas, too fast by 7 times or more, changes the orbit or the ejected
  mass over a run. [Young et al. (2024)][Y24] combine two estimates of the depth to mend
  a similar failure of the scale height at high optical depth, in disks.
- Whether a table of opacities is worth its memory. The fit's 13 to 29% is below the method's error.
- Which temperature floor suits a merger.

## References

[S07]: https://arxiv.org/abs/0705.0127
[WC12]: https://arxiv.org/abs/1110.2194
[LMF15]: https://arxiv.org/abs/1411.3678
[MP17]: https://arxiv.org/abs/1705.03895
[Y24]: https://doi.org/10.1093/mnras/stae1249
[HI25]: https://arxiv.org/abs/2412.06583
[L25]: https://doi.org/10.1051/0004-6361/202554782

- Stamatellos, Whitworth, Bisbas & Goodwin (2007), A&A 475, 37: cooling from local quantities, with
  the depth from the potential.
- Wilkins & Clarke (2012), MNRAS 419, 3368: tests of that method in spheres and disks.
- Lombardi, McInally & Faber (2015), MNRAS 447, 25: the depth from the pressure scale height.
- Metzger & Pejcha (2017), arXiv:1705.03895: the opacity fit, their equation 13.
- Young et al. (2024), MNRAS, doi:10.1093/mnras/stae1249: two improved estimates for disks.
- Hatfull & Ivanova (2025), arXiv:2412.06583: a light curve of V1309 Sco from a 3D merger.
- Lau et al. (2025), A&A, doi:10.1051/0004-6361/202554782: common envelopes with radiation.
