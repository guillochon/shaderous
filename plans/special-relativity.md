# Plan: special-relativistic hydrodynamics

Status (2026-11-30): stage 1 built (the float64 reference, `src/reference/sr.ts`,
`riemann_exact_sr.ts`, `sr_hydro.ts`, tests in `tests/unit/sr.test.ts`); its findings are in
[What the prototype found](#what-the-prototype-found). Formulas, published values and citations
were checked against the papers (step 1 of the order of work) and corrected where they were
wrong. Stage 2 built on the uniform grid, with the parts of stage 0 it needs ("As built", 6.8).
Stage 3 built (7.1); stage 4 (8.1); stage 5: the display, the presets (9.1), HLLC (9.2) and `docs/numerics.md` section 29. Not done: per-block timesteps, `docs/api.md`'s note on what probe, slice and stats return, and the open items of 6.8 and 9.2.

Goal: gas at any speed below light on a flat metric, in the existing MUSCL-Hancock scheme,
tested against the relativistic shock tubes and blast waves that have exact solutions.

| Stage | What it adds | Grids |
|---|---|---|
| 0 | One door from the stored state to the primitives; no new physics | uniform and blocks |
| 1 | Float64 reference: exact Riemann solver, recovery, the whole step | none (CPU) |
| 2 | The scheme on the GPU: recovery, HLLE, timestep, tests | uniform, 2D and 3D |
| 3 | Cold fast flow: the entropy fallback (dual energy's counterpart) | uniform |
| 4 | Adaptive mesh | blocks |
| 5 | HLLC, display fields, presets, `numerics.md` | both |

**Contents**

1. [What was asked, and what this plan changes](#1-what-was-asked-and-what-this-plan-changes)
2. [Equations and variables](#2-equations-and-variables)
3. [Single precision](#3-single-precision)
4. [Stage 0: one door to the primitives](#4-stage-0-one-door-to-the-primitives)
5. [Stage 1: float64 reference](#5-stage-1-float64-reference)
6. [Stage 2: the scheme on the uniform grid](#6-stage-2-the-scheme-on-the-uniform-grid)
7. [Stage 3: cold fast flow](#7-stage-3-cold-fast-flow)
8. [Stage 4: adaptive mesh](#8-stage-4-adaptive-mesh)
9. [Stage 5: HLLC, display, presets, docs](#9-stage-5-hllc-display-presets-docs)
10. [Validation tests](#10-validation-tests)
11. [Not covered](#11-not-covered)
12. [Open decisions](#12-open-decisions)
13. [Order of work](#13-order-of-work)
14. [References](#14-references)

---

## 1. What was asked, and what this plan changes

The request: special-relativistic hydro on a flat metric, with a primitive recovery and HLLE
fluxes, tested against relativistic Sod and blast waves. The plan keeps all of that. Six
things follow from how this code is built, and are not in the request:

1. **The recovery runs once per cell per pass, and its result is stored.** Every pass here
   converts the stored state to primitives on load (`load_q` calls `prim_from_cons`, 13 cells
   per update). An iterative recovery in that position would run 13 times per cell. The code
   already stores a synchronized internal energy beside $`E`$ (`U2.y`, `hydro/dual_energy.wgsl`).
   In a relativistic run that slot holds the recovered proper internal energy density, and with
   it the primitives of an ideal gas follow in closed form (2.3). The iteration runs only where
   a new state is made: the update, the predictor, and the passes that write a state.
2. **The reconstructed velocity is $`\mathbf{u} = W\mathbf{v}`$, not $`\mathbf{v}`$.** Limited
   slopes of $`\mathbf{v}`$ can give a face state faster than light in 2D and 3D, and
   $`1 - v^2`$ has no bits left in `f32` above a Lorentz factor of a few hundred. $`W =
   \sqrt{1 + u^2}`$ is well conditioned at any speed.
3. **The energy stored is $`\tau = E - D`$**, without the rest mass, so that slow gas keeps its
   pressure in `f32`.
4. **Ideal gas only, at first.** The closed form of item 1 needs $`p`$ from the stored energy
   without the density. Other equations of state need the pressure stored instead (12).
5. **A float64 reference comes before any shader**, as for implicit pressure
   (`plans/incompressible.md` 4.2). It answers the two questions the design turns on: which
   predictor (6.3), and where single precision gives out (3).
6. **HLLE first, HLLC after.** HLLE is what was asked and is the simplest flux to get right.
   The code's default is HLLC for a reason (contacts and shear), and the second blast wave's
   thin shell is the standard example of what HLLE smears. Stage 5 adds the HLLC of
   [Mignone & Bodo (2005)][MignoneBodo2005].

"The new primitive recovery" is taken to mean a recovery written for this mode. The one
proposed is the bracketed one-dimensional root find of [Galeazzi et al. (2013)][Galeazzi2013]
(its magnetized successor is [Kastaun et al. (2021)][Kastaun2021]): the root is bracketed
before the first iteration, so a fixed number of iterations always lands on it, which is what
a shader needs.

## 2. Equations and variables

Units with $`c = 1`$ (12, decision 1).

### 2.1 Conserved state and fluxes

With $`W = (1 - v^2)^{-1/2}`$, $`h = 1 + \varepsilon + p/\rho`$ the specific enthalpy and
$`\varepsilon`$ the specific internal energy:

```math
D = \rho W, \qquad \mathbf{S} = \rho h W^2\,\mathbf{v}, \qquad \tau = \rho h W^2 - p - D,
```

```math
\partial_t D + \nabla\cdot(D\mathbf{v}) = 0, \qquad
\partial_t \mathbf{S} + \nabla\cdot(\mathbf{S}\mathbf{v} + p\,\mathsf{I}) = 0, \qquad
\partial_t \tau + \nabla\cdot(\mathbf{S} - D\mathbf{v}) = 0 .
```

These go where the Newtonian state is now: `U1 = (D, S)`, `U2 = (tau, e, D s, solid flag)`,
with $`e = \rho\varepsilon`$ the proper internal energy density. The passive scalar and the
species ride on the flux of $`D`$ exactly as they ride on the mass flux today.

### 2.2 Primitives

`Q.a = (rho, u_x, u_y, u_z)`, `Q.b` as now. The limiters, the positivity check, the shock flag
(the sign of the velocity difference is that of $`\mathbf{u}`$'s) and the mirror images at
walls take $`\mathbf{u}`$ without change.

### 2.3 From the stored state, in closed form

For an ideal gas, $`p = (\Gamma - 1)\,e`$, and then

```math
Q = \tau + D + p, \qquad \mathbf{u} = \frac{\mathbf{S}}{\sqrt{(Q - |\mathbf{S}|)(Q + |\mathbf{S}|)}}, \qquad
W = \sqrt{1 + u^2}, \qquad \rho = D/W .
```

No iteration and no equation-of-state call beyond the one multiplication. $`\Gamma \le 2`$ is
required (the sound speed stays below light); the setup check refuses more.

### 2.4 Recovery

Given $`(D, \mathbf{S}, \tau)`$, with $`q = \tau/D`$, $`r = |\mathbf{S}|/D`$ and
$`k = r/(1 + q)`$, the unknown is $`z = Wv`$:

```math
W = \sqrt{1 + z^2}, \quad \rho = \frac{D}{W}, \quad
\varepsilon = W q - z r + \frac{z^2}{1 + W}, \quad
h = 1 + \varepsilon + \frac{p(\rho, \varepsilon)}{\rho}, \quad f(z) = z - \frac{r}{h} = 0,
```

with the root in $`\left[\tfrac{k/2}{\sqrt{1 - k^2/4}},\ \tfrac{k}{\sqrt{1 - k^2}}\right]`$.
The form of $`\varepsilon`$ has no rest-mass cancellation, so it reduces to
$`E/\rho - \tfrac12 v^2`$ as the speed falls.

- Before the solve: $`D`$ floored and $`\tau`$ floored. The speed limit (a Lorentz factor of
  50; 3) caps the bracket at $`z_\max`$; where the root lies beyond it ($`f(z_\max) < 0`$),
  the cell is held at $`W_\max`$ with its $`\tau`$ and $`|\mathbf{S}|`$ reduced to match
  ($`\varepsilon(1 + \Gamma z^2) = Wq - z^2W/(1 + W)`$). Each counts as a floored cell in the
  existing diagnostic. (Not, as first written, $`\mathbf{S}`$ scaled where $`k`$ exceeds the
  limit's speed: $`k`$ bounds $`v`$ from above but is no measure of it. Hot gas has $`k`$ near 1
  at moderate speed, and that rule slowed it.)
- The solve: 8 safeguarded steps (Newton inside the bracket, bisection in $`\log z`$ when it
  leaves), started from the closed form of 2.3 with the cell's internal energy from before the
  step. The bracket is widened by $`10^{-6}`$ each way: cold gas has its root at $`z(k)`$
  itself.
- After: the pressure floor, as `prim_from_cons` applies it now.

One module, `hydro/sr.wgsl`, holds 2.1 to 2.4 and the wave speeds, with a float64 mirror in
`src/reference/sr.ts`, the way each equation of state has its mirror.

### 2.5 Wave speeds

With $`c_s^2 = \Gamma p/(\rho h)`$ and $`\sigma = c_s^2/[W^2(1 - c_s^2)]`$, along the face
normal:

```math
\lambda_\pm = \frac{v_n \pm \sqrt{\sigma\,(1 + \sigma - v_n^2)}}{1 + \sigma} .
```

This form takes $`W`$ from $`\mathbf{u}`$ and never forms $`1 - v^2`$. The reference checks it
against the textbook form in $`v`$.

## 3. Single precision

Estimates, to be replaced by measurements from stage 1 (`Math.fround` on the state).

**Speed.** $`\mathbf{u}`$ holds any Lorentz factor. The closed form of 2.3 needs
$`Q - |\mathbf{S}| \approx Q/2W^2`$ resolved against the rounding of $`Q`$, $`6\times10^{-8}`$:
1% in $`W`$ at $`W \approx 300`$, nothing left near 3000. The recovery gives out sooner (the
table below): the speed limit of 2.4 is 50.

**Heat.** The recovery takes $`\varepsilon`$ as the small difference of $`Wq`$ and $`zr`$. An
error of $`\delta`$ in the stored state becomes about $`W^2\delta`$ in $`\varepsilon`$.
Measured in stage 1 (state rounded to `f32`, every operation of the recovery rounded, 8 steps,
three densities, eight directions; pressure, $`W`$ and $`\rho`$ each to 1%):

| $`W`$ | least $`\varepsilon`$ recovered to 1%, $`\Gamma = 5/3`$ ($`4/3`$; $`2`$) |
|---|---|
| 1.00005 ($`v = 0.01`$) | $`10^{-9}`$ (the same) |
| 1.02 | $`6\times10^{-7}`$ ($`10^{-6}`$; $`6\times10^{-7}`$) |
| 2 | $`6\times10^{-5}`$ ($`3\times10^{-5}`$; $`3\times10^{-5}`$) |
| 10 | $`10^{-3}`$ to $`2\times10^{-3}`$ (the same) |
| 50 | $`3\times10^{-2}`$ to $`6\times10^{-2}`$ (the same; none at $`\Gamma = 2`$) |
| 100 | none ($`0.1`$ to $`0.3`$; none) |

The failures at $`W \ge 50`$ for $`\Gamma = 2`$, and at 100 for $`5/3`$, are of the state, not of
the solver: hot fast gas has $`k = |\mathbf{S}|/(\tau + D)`$ within $`10^{-7}`$ of 1, and
rounding the stored state to `f32` moves the exact recovery of it (in float64) from $`W = 99`$
to 60. The closed form of 2.3 with the stored $`e`$ has no such trouble: it holds $`W`$ and
$`\rho`$ to 1% down to $`\varepsilon = 10^{-10}`$ at every $`W`$ to 300.

The two test problems sit well inside this (their fast gas is shocked and hot). A cold jet at
$`W = 10`$ does not, which is what stage 3 is for.

## 4. Stage 0: one door to the primitives

Eighteen shader files turn the stored state into a velocity on their own (`u.yzw / rho`):
`hydro/update.wgsl` (`load_vel`), `hydro/diagnostics.wgsl`, `hydro/damping.wgsl`,
`hydro/species_predict.wgsl`, `render/field_value.wgsl`, `render/field.wgsl`,
`render/bsample.wgsl`, `amr/cons.wgsl`, `amr/diagnostics.wgsl`, `amr/bsample.wgsl`,
`debris/debris.wgsl`, `radiation/advect.wgsl`, `pressure/source_gas.wgsl`, and the MHD files.
The other direction is made in `amr/init_cpu.ts` (line 294), `edit/brush_core.wgsl` and
`amr/cons.wgsl`.

1. Add to `hydro/common.wgsl` the pair `state_velocity(u1, u2)` and
   `state_from_prim(rho, v, p, ...)`, and a slot `<relativity>` that defaults to
   `const SR = false;` in `gpu/shaders.ts` (`DEFAULT_SLOTS`), as `geometry` does.
2. Route the hydro, render, diagnostics and block-grid readers through them. The MHD,
   radiation, pressure and debris files are left alone: those modes are refused with
   relativity (6.6).
3. With `SR = false` the compiled shaders must be what they were. Check: the whole GPU
   validation suite, and `equal to the bit` where a test already asks it (`flux-determinism`,
   the uniform-against-blocks comparison).

Done when the suite passes unchanged and a grep for `yzw /` finds only the helpers and the
refused modes.

## 5. Stage 1: float64 reference

`src/reference/` gains three files, each with unit tests in `tests/unit/sr.test.ts`.

**`riemann_exact_sr.ts`.** The exact solution for an ideal gas: [Martí & Müller (1994)][Marti1994]
without tangential velocities, [Pons et al. (2000)][Pons2000] with them. Same interface as
`riemann_exact.ts` (`(xi) => state`), plus the tangential velocities. Tests: the published
intermediate states of the two blast waves (10.1), and the Newtonian solver's answer for a
tube with all speeds below 0.01.

**`sr.ts`.** 2.1 to 2.5 in float64: prim to state, the closed form, the recovery, the wave
speeds, the HLLE flux. Tests: round trips over a grid of $`\rho`$, $`\varepsilon`$ from
$`10^{-8}`$ to $`10^{3}`$, $`W`$ from 1 to 100 and random directions; the same with
`Math.fround` on the state, which fills in the table of section 3 and fixes the iteration
count; the two forms of the wave speeds against each other.

**`RefSr` in `sr_hydro.ts`.** The step of `reference/hydro.ts` with the relativistic pieces,
on small 1D and 2D grids. It decides:

- **The predictor** (6.3): conserved-form half step with a recovery, against the primitive
  Jacobian of [Mignone et al. (2005)][MignonePlewaBodo2005] in $`(\rho, \mathbf{u}, p)`$. Judge
  on the L1 error of both blast waves, the order of the smooth wave (10.2), and whether either
  needs the first-order fallback more often.
- Whether the shock flag's HLL blend has any role (with HLLE alone, none; kept for stage 5).
- The thresholds of section 10.
- Whether the two blast waves pass with the state rounded to `f32` after each step.

Deliverable: the reference passes 10.1 and 10.2 in float64, and this file records the choices
and the measured single-precision limits.

### What the prototype found

Stage 1, 2026-11-30. The float64 reference is `src/reference/sr.ts` (2.1 to 2.5),
`riemann_exact_sr.ts` (the exact solution, with tangential velocities) and `sr_hydro.ts`
(`RefSr`, the step on 1D and 2D grids, either predictor, the stored state optionally rounded to
`f32` after each step); `tests/unit/sr.test.ts` holds what follows.

- **The exact solver.** Checked by the jump conditions across its shocks ($`V_s[U] = [F]`$ for
  $`D`$, both momenta and $`\tau`$, with tangential speeds to 0.99), by entropy and $`hWv_t`$
  along its rarefactions, by the Newtonian solver at speeds below 0.01, and by an independent
  solver for both blast waves (10.1).
- **The predictor: the conserved form.** Both are second order (the smooth wave of 10.2: 1.6,
  2.2, 2.2 from 80 to 640 cells for the conserved form, 1.7, 2.1, 2.2 for the primitive one;
  advection at 0.9 and 0.99, 1.8 to 2.2 for either). L1 density errors at 400 cells, conserved
  against primitive: first blast wave $`2.72\times10^{-2}`$ against $`2.68\times10^{-2}`$,
  second $`8.9\times10^{-2}`$ against $`9.4\times10^{-2}`$ (shell peaks 7.39 and 7.23 of
  10.42); the wave $`7.2\times10^{-5}`$ against $`9.2\times10^{-5}`$ at 640. Neither took the
  first-order fallback in any of these. The conserved form needs no Jacobian, which settles it.
- **First order**, for comparison: the blast waves' errors are 5 and 2.4 times larger.
- **Single precision.** Both blast waves with the stored state rounded to `f32` after every
  step and every operation of the recovery rounded: the same L1 errors to four digits, no
  floored cell. The limits of the recovery are the table of section 3; the speed limit is 50.
- **Iterations.** With the closed-form guess, 8 steps converge everywhere in the test grid
  ($`W`$ to 49, $`\varepsilon`$ from $`10^{-8}`$ to $`10^3`$, $`\Gamma`$ from 4/3 to 2);
  without one, cold fast gas needs up to 16. Every place the GPU recovers a state has an
  internal energy from before it (the cell's stored $`e`$), so the shader takes the guess and
  8 steps.
- **The shock flag's HLL blend** has no role with HLLE alone; kept for stage 5.
- **Advection's pressure** is uniform only to $`10^{-4}`$ to $`10^{-3}`$ in float64
  (`sr-advection` in 10.2, corrected).

## 6. Stage 2: the scheme on the uniform grid

### 6.1 Configuration

- `SimConfig.relativity: 'off' | 'special'`, default off. Setup key `physics.relativity`, link
  key `sr`, an entry in `setup/options.ts` (page `solver`, `apply: 'shaders'`), the schema and
  `ui/api.ts`.
- `hydroSlots` (`sim.ts`, near line 791) sets `relativity` to `const SR = true;` and forces
  the Riemann slot to `hydro/riemann/sr_hlle.wgsl`, as implicit pressure forces `advect.wgsl`.
- `relativityUnsupported(c)` joins the list at `sim.ts:576` (6.6).
- The setup check refuses a part whose speed is 1 or more, and $`\Gamma > 2`$.

### 6.2 Loads

`prim_from_cons` (`hydro/prim.wgsl`) gets an `SR` branch: the closed form of 2.3, then the
pressure floor. It returns $`\mathbf{u}`$ in `w1.yzw` and the relativistic sound speed in
`w2.y`. `load_q` on both grids and `load_vel` need nothing more.

### 6.3 Predictor

Expected choice, subject to stage 1: **the conserved form.** With the limited slopes the
predictor already makes (`edge_up`, `edge_dn`),

```math
\mathbf{U}^{n+1/2} = \mathbf{U}^n - \frac{\Delta t}{2\Delta x}\sum_d
\left[\mathbf{F}_d\left(\mathbf{W} + \tfrac12\Delta_d\mathbf{W}\right) - \mathbf{F}_d\left(\mathbf{W} - \tfrac12\Delta_d\mathbf{W}\right)\right],
```

then one recovery. It needs no Jacobian (the relativistic one couples every velocity component
to the pressure and is easy to get wrong), and it is the same step in a curved metric later.
The cost is one iterative recovery and six flux evaluations per cell. If stage 1 shows the
primitive Jacobian is as accurate, it saves that cost and is the better choice.

In `hydro/predictor.wgsl`: an `SR` branch after the slopes and the shock flag, in place of
lines 98 to 147. The positivity check after it stays, with one addition: a half-step state
whose recovery had to floor or rescale is first order for the step.

### 6.4 Flux

`hydro/riemann/sr_hlle.wgsl`, the same `riemann_flux(l, r, w_hll) -> Flux`:

- `Side.v` holds $`\mathbf{u}`$ in the face's frame; $`W`$, $`h`$ and the conserved state of
  each side are formed there;
- $`S_L = \min(\lambda_-^L, \lambda_-^R)`$, $`S_R = \max(\lambda_+^L, \lambda_+^R)`$ (2.5);
- `m` is the flux of $`D`$, `mom` of $`\mathbf{S}`$, `e` of $`\tau`$ (as $`S_n - D v_n`$ on
  each side); `s` rides on `m` upwinded, as now;
- `vn` is the face's normal velocity from the HLL state (species and the debris tally read it);
  `ei` is zero until stage 3.

`to_side` (`hydro/flux.wgsl`) is unchanged apart from `eos_face` returning the relativistic
sound speed under `SR`. The barotropic branch and the well-balanced steps are compiled out
(no gravity). Wall images work as they are: the image has $`u_n`$ reversed.

### 6.5 Update and timestep

- `hydro/advance.wgsl`: an `SR` branch. The conservative update of $`(D, \mathbf{S}, \tau)`$
  and the scalar, then the recovery of 2.4, and the recovered $`e`$ stored in `U2.y`. No
  kicks, no `dw`, no `pdv`, no `dual_energy`, no `tame_fluff` (its limits are Newtonian; the
  recovery's floors and speed limit take its place).
- `hydro/rates.wgsl`: the rate is $`\sum_d \max(|\lambda_+^d|, |\lambda_-^d|)`$, never more
  than the number of dimensions. No acceleration term.
- `hydro/diagnostics.wgsl`: mass is $`\sum D`$, momentum $`\sum\mathbf{S}`$, energy
  $`\sum\tau`$; the largest Lorentz factor goes where the largest Mach number goes.
- `DEBUG_FLUX` and the tiled path (`hydro/tile.wgsl`) need no change: they move `Flux` structs.

### 6.6 Initial state, brushes, files, and what is refused

- `amr/init_cpu.ts` and the GPU init path call `state_from_prim` (stage 0), which under `SR`
  takes the setup's $`\mathbf{v}`$ and writes $`(D, \mathbf{S}, \tau, e)`$.
- `edit/brush_core.wgsl`: the brushes rebuild a state from primitives through the same
  helper. A painted velocity is clamped below the speed limit.
- `io/athdf.ts`, checkpoints: the state is written as stored; add the mode to the file's
  attributes so that a restart with the other mode is refused.
- Refused, with a reason each, in `relativityUnsupported`: gravity of any kind (self, point
  masses, uniform field), MHD, implicit pressure, viscosity and conduction, cooling, burning,
  radiation, driving, damping zones, rotating frames, shearing boxes, comoving coordinates,
  axisymmetric and spherical grids, every equation of state but `ideal`, species that set the
  equation of state, and (until stage 4) the adaptive mesh. Passive species, the scalar,
  obstacles, mirror symmetry and every kind of box face are allowed.

### 6.7 Done when

The stage 2 tests of section 10 pass on the uniform grid in 2D and 3D, `npm test` passes, and
every existing GPU test still passes with `SR = false`.

### 6.8 As built

2026-11-30. On the uniform grid in 1D, 2D and 3D; the twelve tests below pass
(`src/validation/sr.ts`, group "Special relativity" on the validation page).

- **Stage 0 was not done as written.** Instead of routing every reader of the state through a
  pair of helpers, the passes a relativistic run executes take an `SR` branch:
  `hydro/prim.wgsl` (the closed form), `hydro/predictor.wgsl` (the conserved-form half step),
  `hydro/advance.wgsl` (the update and the recovery), `hydro/rates.wgsl` (the step) and
  `hydro/diagnostics.wgsl`. `SR` is a constant from the slot `<relativity>`
  (`hydro/common.wgsl`, `const SR = false;` by default), so every other run's shaders compile as
  before. The display (`render/*`), brushes, the block grid and the other modules still read the
  Newtonian meaning: the view shows D as the density and S / D as the velocity (stage 5).
- `hydro/sr.wgsl` holds 2.1 to 2.5, step for step the float64 code of `reference/sr.ts`;
  `hydro/riemann/sr_hlle.wgsl` the flux. The initial state is converted on the CPU
  (`sim.ts`, with `reference/sr.ts`), which refuses gas at or above light speed.
- **Refused** (`relativityUnsupported`, and the option's rules in `setup/options.ts`): as 6.6,
  and also species of any kind (passive ones were to be allowed; the species pass reads the
  density as rho, not D), particles, moving bodies, partly filled cells, debris tallies and a
  reference state.
- **The density along the adiabat** (`isentropicRecon`, flag bit 7) is off in a relativistic
  run. It was on for every ideal gas, gravity or not, and made the GPU step differ from the
  float64 reference by 1% within five steps; without it they agree to 3e-6.
- **The timestep's sum over axes** is taken smallest first: across a flow the relativistic
  rate has the sound speed on every axis, not zero, and summed in x, y, z order the same tube
  along z took a step one rounding apart from x and y (2.5e-6 in the density at the end).
- **Grids are powers of two** (the multigrid asks it even without gravity): the 1D tests run at
  512 and 256 cells, not the 400 and 200 of 10.1 and 10.2.
- **Results** (GPU; the float64 reference in brackets):

  | test | result |
  |---|---|
  | `sr-recovery` | above the f32 limit of section 3: W and rho within 1.2e-3 of float64 (the f32 mirror: 8e-4, hot gas at W = 40), p within 0.4%; below it W and rho within 0.8%; closed form 2.8e-4 |
  | `sr-sod` | L1 0.0095 along x, y and z (0.0096), equal to 1e-6 |
  | `sr-blast-1` | L1 0.0216 at 512 cells (0.0221), shock 0.55 cells from exact, no floored cell |
  | `sr-blast-2` | L1 0.076 (0.076), shell peak 8.17 of 10.42 (8.17), shock 1.9 cells ahead (1.9) |
  | `sr-diagonal` | L1 along (1, 1) 0.64 of that along x at 256^2 |
  | `sr-transverse` | v_t = 0.9: L1 0.096 (0.098), shock speed 0.46% fast (0.48%) |
  | `sr-newtonian` | against the Newtonian scheme: mean density difference 1.2e-4, largest 1.5e-3 at the contact |
  | `sr-advection` | order 2.02 and 2.01 at v = 0.9 and 0.99; pressure uniform to 3.5e-5 and 2.4e-4 |
  | `sr-conservation` | D, S, tau to 1e-8 over 300 steps at W = 5 |
  | `sr-reference` | GPU against float64 after 20 steps: 2.6e-6 in rho, 6.6e-6 in u, 4.6e-7 in p |
  | `sr-blast-2d` | mirror images in x and y, and the image across the diagonal, equal to the bit (below) |
  | `sr-wall` | D and tau to 1e-5 between reflecting walls, through the reflection |

- **The diagonal (closed 2026-12-02).** The 2D blast kept its mirror symmetries to the bit but its
  image across the diagonal only to 3e-3 at t = 0.15, where the float64 step keeps 4e-10. The
  guess was right: fused multiply-adds (which WGSL allows) in dot() and length(), whose terms a y
  face takes in a different order from an x face (the solvers rotate the velocity to put the
  face's normal first). Del Zanna & Bucciantini's 2D Riemann problem (preset `sr-riemann-2d`)
  showed it most: bit-equal for 3 steps, 3e-7 at the meeting point by step 4, 5e-6 by step 8, and
  5% of the peak density across the diagonal by t = 0.4, in the lower-left quadrant. Every such sum
  now goes through `sum3` (hydro/common.wgsl, shared since with the Newtonian step), which adds the three products smallest first; the
  min and max between them keep a compiler from fusing a multiply into the adds. Both problems now
  keep the diagonal to the bit (the Riemann problem to t = 0.4), at no measurable cost (600 steps
  of the W = 7 jet at 1024^2: 0.96 s before, 1.00 s after, two runs each). `sr-blast-2d` takes
  1e-5 on all three symmetries.
- Not done from 10: `sr-wall` with an obstacle, the 3D layer of `sr-blast-2d`, the
  `DEBUG_FLUX` half of `sr-conservation`, and `sr-wave` on the GPU (the reference has it, unit
  tested).

## 7. Stage 3: cold fast flow

The counterpart of dual energy, in the slot the Newtonian scheme already uses for it.

- `Flux.ei` carries the entropy: `m` times $`\sigma = p/\rho^\Gamma`$ of the upwind side.
  The update forms $`(D\sigma)^{n+1}`$ from the cell's own $`\sigma^n`$ (from the stored $`e`$)
  and the net flux, with no source: entropy is advected in smooth flow.
- The recovery of 2.4 runs first. Where its $`\varepsilon`$ is below a fraction $`\eta`$ of
  what single precision resolves there (the measured table of section 3), and the cell is not
  flagged as a shock, the solve is repeated with the closure $`p = \sigma\rho^\Gamma`$ in
  place of $`\varepsilon(z)`$: the same iteration, a different function. $`\tau`$ is then
  rebuilt from the primitives, as $`E`$ is rebuilt today, and the energy is not conserved in
  that cell.
- Tests: a cold beam ($`\varepsilon = 10^{-6}`$, $`W = 10`$) crossing a periodic box keeps its
  pressure to 1%; the two blast waves are unchanged to rounding (no cell takes the fallback).

### 7.1 As built

2026-11-30. As above, with three changes found on the way, all in `hydro/sr.wgsl` and its
float64 mirror (`reference/sr.ts` `recoverEntropy`, `reference/sr_hydro.ts` option `entropy`):

- **The switch** is eps < `SR_ETA` u^2 with `SR_ETA` = 1e-3, or a recovery that floored, away
  from cells the predictor flags as shocks. Stage 1's table says eps comes out of the recovery
  with an absolute error near 1.5e-7 u^2 (the least eps kept to 1% goes as u^2: 1e-9 at
  u^2 = 1e-4, 6e-5 at u^2 = 3, 1.5e-3 at 99), so this is where eps is off by more than about
  1.5e-4 of itself.
- **The predictor needs it too.** With the update alone, the half step's recovery of a cold cell
  still made a noisy pressure, the face states carried it, and the entropy each face carries
  (the upwind face state's p / rho^gamma) took the noise in: the cold beam's pressure stayed 56
  times off. The predictor now takes the closure as well, with sigma carried half a step along v
  by its differences across the cell's faces; the beam then holds 3.5e-4 in the f32 reference.
- **The solve.** `sr_recover_entropy` brackets the root in [r / h(W = 1), r] (h falls as z grows,
  and h >= 1). Writing it showed a flaw in both recoveries: a Newton step that landed exactly on
  an end of the bracket (as one does once the root is found, the root being that end) was taken
  for one outside it and bisected away, so the last of the 8 steps could be a bisection. Now
  the ends count as inside. On the GPU this moved the second blast wave's L1 from 0.072 to 0.076,
  now the float64 reference's to four digits.
- **Tests:** `sr-cold-beam` (GPU: pressure uniform to 3e-3, 128 cells, eps = 1e-6, W = 10, once
  round a periodic box); unit tests of the same in the f32 reference (1% with the entropy, more
  than 100% without). Both blast waves take no entropy cell; their GPU results are unchanged.

## 8. Stage 4: adaptive mesh

- `amr/predict.wgsl` and `amr/update.wgsl` share the predictor, the flux and `advance`, so
  they take stages 2 and 3 through their own `load_q`.
- `amr/cons.wgsl` restricts and prolongs the stored state. A mean of admissible states is
  admissible ($`|\mathbf{S}| < \tau + D`$ is a convex condition); limited linear prolongation
  can leave it by rounding. After either, the stored $`e`$ is not the recovery of the new
  state: `amr/regrid.wgsl` and the ghost fill run the recovery on every cell they write.
- Flux correction at refinement faces is in conserved fluxes and needs no change.
- `amr/flag.wgsl`: the indicators read density and pressure, which now mean the proper ones.
- Per-block timesteps: allowed only after the tests pass with them on.
- Tests: the second blast wave with three levels follows its shell; a tube across a refinement
  boundary conserves $`D`$, $`\mathbf{S}`$ and $`\tau`$ to rounding; uniform against blocks
  to $`10^{-5}`$, as the Newtonian test has it.

### 8.1 As built

2026-11-30.

- **Primitives of made states.** `hydro/sr.wgsl` `sr_prim_made` (and `hydro/prim.wgsl`
  `prim_from_made`): the recovery, started from the state's own e, or the closed form where the
  gas is too cold for it (`sr_cold`). `amr/assemble.wgsl` takes it for every ghost that is not a
  copy of a leaf cell (interpolated from a coarser block, restricted from a finer one), and
  `amr/regrid.wgsl` stores its e for every cell it prolongs or restricts. Prolongation keeps the
  interpolated tau (it conserves it), not the Newtonian rebuild of E from KE and e, and rebuilds
  the neighbors' states for its slopes from (rho, u, p) with `sr_state`.
- `amr/update.wgsl` hands stage 3 its inputs; `amr/diagnostics.wgsl`, `amr/field.wgsl`'s
  gradients and `amr/init_cpu.ts` as on the uniform grid; the step's rate takes the run's axes
  from P.geom.y (`sr_rate`), the block grid's P.dims not being its cells.
- **Per-block timesteps are off** for a relativistic run (`AmrSim.timeBins`): not tested with them.
- `amr/flag.wgsl` needed nothing: its indicators read the assembled primitives, the proper ones.
- **Tests:** `sr-amr-unrefined` (blocks without refinement equal to the uniform grid, to 0 in D,
  the same 199 steps), `sr-amr-blast` (the second blast wave on 3 levels at 512 finest: L1
  0.0764, shell 8.17, shock 1.9 cells ahead, all the uniform grid's; D and tau to 1e-7; 63
  re-meshes; 84% of the uniform grid's cells, the rarefaction and shell spanning three quarters
  of the box by then), `sr-amr-conservation` (a dense square at 0.8 c across 2 levels, periodic:
  D, S, tau to 2e-7, same-level fluxes to the bit, coarse-fine to 5e-7).
- **Prolongation is checked** (found from a run of `sr-blast-2d` at 2048 finest on 3 levels,
  which grew small blasts in its emptied center, the uniform grid none). Limited linear
  prolongation of D, S and tau, each with its own slope, is conservative but ill-conditioned in
  fast hot gas: the heat is a difference of order 1 / (2 W^2) between tau + D and |S| (3e-4 at
  W = 40), and mismatched slopes recovered as single cells at 30 to 90 times their neighbors'
  pressure; where |S| came out above tau + D, the closed form gave |u| of 1e15, and the run ended
  with 8 times its mass and energies of 1e18. Now (`amr/cons.wgsl` `sr_child_ok`) a child is taken
  only if it recovers without a floor, with a pressure within half the least and twice the
  greatest of its parent's and the parent's neighbors', and W at most a tenth above theirs; else
  the parent's state (piecewise constant: conservative and admissible). A re-mesh decides for all
  of a parent's children alike; a ghost from a coarser block for itself. The closed form also
  caps |u| at the speed limit, for any state no gas has. `sr-amr-blast-2d` checks it: within
  r = 0.1 at t = 0.3, the largest pressure 2.4 times the median (D drift 0).
- **The speed limit no longer makes heat.** Held at W_max with its tau, a cell turned the kinetic
  energy above the limit into heat; it now takes the lesser of that heat and the internal energy
  it had before (the e0 every caller passes), so the limit only takes energy away.
- Preset `sr-jet-amr`: the W = 7 jet at 2048 finest, 3 levels, to its end in about a minute and a
  half on an RTX 3080 class GPU, 33% to 53% of the uniform grid's cells.

## 9. Stage 5: HLLC, display, presets, docs

- `hydro/riemann/sr_hllc.wgsl`: [Mignone & Bodo (2005)][MignoneBodo2005], blended toward HLLE
  by the shock flag as the Newtonian HLLC is. The Riemann menu then offers both in a
  relativistic run, HLLC the default.
- Display (`render/field_value.wgsl`, `problems/types.ts` `FIELDS`): density is the proper
  density; velocity is $`\mathbf{v}`$; new field "Lorentz factor"; the Mach number is the
  relativistic one, $`u/(W_s c_s)`$ with $`W_s`$ the sound speed's Lorentz factor. The status
  line shows the largest Lorentz factor. `docs/api.md` (probe, slice, stats) says which
  quantities change meaning.
- Presets, in a group "Relativistic": the two blast waves, the tube with tangential velocity,
  a 2D blast, a relativistic Kelvin-Helmholtz layer, and a jet into uniform gas (an `inlet`
  region at $`W = 7`$).
- `docs/numerics.md`: a section "Special relativity" (after 22) with the equations, the
  recovery, the measured limits of section 3 and the test results; `docs/setups.md` and the
  schema for `physics.relativity`; the `shaderous-sim` skill's list of options.

### 9.1 As built: display and presets

2026-11-30.

- **Display** (`render/field_value.wgsl`, `render/field.wgsl` gradients): density and pressure
  are the proper ones, the velocity is v = u / W, the Mach number the relativistic one
  (W v / (W_s c_s)), kinetic energy is tau - e as the diagnostics take it, the timestep field the
  relativistic rate; new field 37, *Lorentz factor*, listed only for a relativistic run
  (`ui/app.ts`). The block grid's display (`amr/field.wgsl`) waits for stage 4. Not done:
  `docs/api.md`'s note on what probe, slice and stats return (they read the stored state).
- **Presets** (group *Special relativity*): `sr-blast-1`, `sr-blast-2`, `sr-blast-transverse`
  (v_t = 0.9 ahead of it), `sr-blast-2d`, `sr-kelvin-helmholtz` (the built-in shear-layer flow at
  +-0.5 c, gamma = 4/3), `sr-jet` (a planar beam at W = 7, density ratio 0.01, pressure matched,
  about Mach 22, from a held `inflow` box at the left face; its head reaches the far side at
  t = 2.4, about 0.42 c) and `sr-jet-cold` (W = 10, a hundred times less pressure, Mach about
  300: its beam takes its pressure from the entropy). Each sets the MC limiter and CFL 0.4,
  the scheme the tests check: with the defaults (Koren, 0.8) the transverse blast wave's shell
  peaked at 17.7 against its exact 14.6; with them, 14.8.

### 9.0 Docs

`docs/numerics.md` section 29 (appended, not inserted after 22 as first planned: that would
have renumbered sections 23 to 28, which other pages cite by number).

### 9.2 As built: HLLC

2026-11-30. `hydro/riemann/sr_hllc.wgsl`, mirrored by `reference/sr.ts` `hllcFlux`: Mignone &
Bodo's HLLC, the contact speed as the smaller root of their quadratic in the form
2 m / (b + sqrt(b^2 - 4 F_E m)) (no division by F_E^hll), the star states formed as differences
from the outer state with k = (l* - v_n) / (S - l*) as the Newtonian HLLC forms them, and blended
toward HLLE by the cells' shock flags. In a relativistic run both HLLC choices of the solver
menu select it (the default) and HLL selects HLLE. The validation tests of 10.1 and 10.2 keep
HLLE (`riemann: 'hll'`), with which their thresholds and the float64 comparisons were set.

- `sr-hllc`: a contact at rest held to 1.1e-6 (the float64 step: to the bit; HLLE spreads it
  over 10 cells); with tangential velocities +-0.5 across it, 7.9e-6; at +-0.9, 6.7e-2. The float64
  step holds that one to 3e-8, but with only its stored state rounded to f32, 1.4e-2: rounding
  grows across a strongly sheared contact. Open: whether a reformulation keeps the tangential
  momentum's rounding out of the star pressure (HLLE at 0.9: 0.6).
- The blast waves gain nothing from it (first blast wave, L1 0.0219 against 0.0221): their
  contacts ride with their shocks. Its gain is on slow contacts and shear: the relativistic
  Kelvin-Helmholtz preset, the jet's cocoon.
- Every preset runs with it (the default); both jets to their end on 512^2.

### 9.3 As built: spherical runs

2026-11-30. Special relativity in 2D (and 1D) spherical (r, theta) runs, on the uniform grid.

- **Update** (`hydro/update.wgsl`): the geometric momentum sources with S v in place of rho v v,
  (w_+ - w_-) (p + ...) from the half step's own pressure. The Newtonian sources take the faces'
  pressures from the flux as mom - m vn, which is not the pressure of a relativistic flux (S_n is
  not D v_n); with the cell's own, uniform pressure is in balance to the bit. The face areas and
  lever arms carry D, tau and the angular momenta as they are.
- **Predictor**: the conserved-form half step takes its face states from the slopes as they are
  and scales each axis's flux difference by dx over the cell's length; the geometric terms of the
  divergence, (2 G_r + cot G_theta) / r for each density with flux G, and the curvature of S v
  for the momenta.
- **Step**: each axis's fastest wave over its own length (`sr_rate_sph`).
- **The entropy recovery had no speed limit**: emptied gas at a blast's center reached W = 75 in
  every geometry. It is now capped at W_max as the energy's is.
- **Tests:** `sr-sph-rest` (gas at rest to |u| < 4e-7, uniform and logarithmic r);
  `sr-sph-blast` (a spherical blast's shell at r = 0.280 in 1D spherical, 0.277 in 2D, 0.270 in
  3D Cartesian at 128^3, within 1.3 Cartesian cells; the same on every ray of the 2D run);
  `sr-jet-breakout`.
- **Flow `jet-breakout`** (`setup/parts/flows/jet_breakout.ts`) and preset `sr-jet-breakout`: a
  cold star, rho_s (r / R)^-n (1 - r / R)^m, n = 2, m = 3, p = 1e-3 rho, in gas at 1e-6; a hot
  jet (W_0 = 5, h_0 = 5, rho_j = 1, Gamma = 4/3) held in cones of 10 degrees about both poles
  out to r = 0.05; 512^2 cells, logarithmic in r from 0.02 to 4. It breaks out at t of about 1.5,
  reaching W = 23 (W_0 h_0 = 25), and the cocoon follows. Its two jets are not each other's
  mirror cell for cell: the cocoon is turbulent, and last-bit differences between theta and
  pi - theta grow; the test asks their reaches to agree to 10%.
- **On the adaptive mesh** too: `amr/update.wgsl` takes the same sources and `amr/assemble.wgsl`
  the same step; the face weights, lever arms and flux matching of the Newtonian spherical blocks
  carry the rest. `sr-sph-amr-blast` (2 levels, 256^2 finest: the shell at the uniform grid's
  radius, 0.277461 on both, on every ray alike; D to 1e-8) and `sr-jet-breakout-amr` (2 levels,
  512^2 finest, logarithmic: the jets out of the star at 1.29 and 1.41). Preset
  `sr-jet-breakout-amr` (1024^2 finest, 2 levels); `sr-jet-breakout` now sets `amr: 0`, for a
  link that had refinement on opened it on blocks, which were refused then.

### 9.4 As built: combinations

- **Species.** They ride on $`D`$, as the passive scalar does: the species pass's mass flux is
  the flux of $`D`$ already, and its density the stored $`D`$. Three places took $`\rho`$ or
  $`\mathbf{S}/D`$ for granted: the initial state packs $`X D`$, not $`X\rho`$; the species
  predictor's velocity is $`\mathbf{u}/W`$ from the closed form (uniform grid) or from the stored
  $`\mathbf{u}`$ (blocks), where $`\mathbf{S}/D = hW\mathbf{v}`$ carried hot gas's species
  3.5 times too far; and the species pipelines take the relativity slot. `sr-species`: a pulse
  carried at 0.9 in gas at $`p = 1`$, L1 $`2.4\times10^{-4}`$ from the start and $`1.5\times10^{-6}`$
  from the passive scalar; the 2D blast with a ring of a third species, on the grid and on two
  levels: each species' mass to $`1.6\times10^{-7}`$, the fractions summing to 1 to $`2\times10^{-7}`$.
- **Axisymmetric (R, z).** As 9.3 for $`(r, \theta)`$: the update's radial source is
  $`(p + S_\phi v_\phi)/R`$ from the half step (`sr_cyl_src`), and the half step adds the
  divergence's $`F_R/R`$ for $`D`$, $`\tau`$ and $`\mathbf{S}`$, with the curvature of
  $`\mathbf{S}\mathbf{v}`$ ($`S_R`$ loses $`S_\phi v_\phi/R`$; $`S_\phi`$, conserved as
  $`R S_\phi`$, takes its flux twice). The step: `sr_cyl_dt_terms`, `cyl_dt_terms` with the
  radial axis's fastest wave and $`v_\phi = u_\phi/W`$. The face weights, the blocks' ring
  weights and prolongation's centroid shift are the Newtonian ones. Tests: `sr-cyl-rest`
  ($`|\mathbf{u}|`$ $`8.3\times10^{-7}`$ after 200 steps), `sr-cyl-blast` (the shell at 0.2783
  against the 1D spherical 0.2799, the same on blocks; $`D`$ to $`4\times10^{-9}`$),
  `sr-cyl-swirl` ($`R S_\phi`$ to $`8\times10^{-8}`$ at $`v_\phi`$ up to 0.9), `sr-cyl-balance` (a
  column rotating in balance, $`p = 1 + 2R^2`$: $`u_R`$ $`1.2\times10^{-4}`$ at $`t = 1`$), and
  `sr-jet-axisymmetric` (preset: the $`W = 7`$ beam as a round jet, its head at 0.443 against
  0.424 from one-dimensional momentum balance).
- **Per-block timesteps.** The deposit pass's `advance` is `sr_advance`, which recovers the cell
  after the faster side's second-half fluxes (with the entropy path for cold gas), and a stale
  neighbor's ghost is predicted in place from primitives as any other. One piece was Newtonian:
  a block half way through its step gives its ghosts from its half-step prediction
  (`amr/mid_on.wgsl` `mid_cons`), which built $`\rho\mathbf{v}`$ and $`e + \rho v^2/2`$ from what
  is $`(\rho, \mathbf{u}, p)`$ under special relativity: far off in $`\tau`$ for fast gas, and the
  W = 7 jet on blocks floored 419 cells by $`t = 0.5`$ (the blast waves of the first tests, whose
  slow blocks hold slow gas, did not show it). It now takes `sr_state`, and `sr-amr-bins` runs
  that jet to $`t = 0.5`$ asking for no floored cell (115 before the fix).
  The spherical sources take the half step's pressure, the whole step's worth at the block's
  own update, which the faces' halves sum to. `sr-amr-bins` (timeBins 3): blast wave 2 on 3
  levels L1 0.079, shell 8.16, shock 1.9 cells (as with one step), $`\tau`$ to $`8\times10^{-8}`$,
  86% of the block updates; the 2D blast's emptied center at 4.6 times its median pressure; the
  spherical blast's shell on every ray where one timestep puts it, on 51% of the updates.
- **Optically thin cooling** (`hydro/cooling.wgsl` `sr_cooling`). The gas cools in its own frame:
  $`e`$ at fixed $`\rho`$ over $`\Delta t/W`$, by the Newtonian integrator (`cool_integrate`),
  losing $`\Delta q`$ per unit proper volume; the four-force $`-\Lambda u^\mu`$ of isotropic
  emission then gives $`\Delta\tau = W^2\Delta q`$, $`\Delta\mathbf{S} = W\mathbf{u}\,\Delta q`$, and
  the recovery starts from the cooled $`e`$ (a floored recovery takes the cooled state at the
  cell's own $`\mathbf{u}`$). `sr-cooling` ($`\Lambda = \rho^2 T^{1/2}`$, $`t = 1.2`$): at rest the
  Newtonian decay to $`6\times10^{-6}`$ (blocks $`2.5\times10^{-5}`$); at 0.9, against a float64 RK4
  of $`d(\tau, S)/dt = -\Lambda(W, u)`$, $`e`$ 0.8697 against 0.8704 and $`u`$ 2.3890 against 2.3884
  (from 2.065: lab-uniform gas is not the boosted rest-frame decay, which would leave $`e`$ at 1.02).
- **Preset `sr-jet-breakout-cooling`**: the breakout with $`\Lambda = 0.3\rho^2T^{1/2}`$ down to
  $`T = 10^{-3}`$ (the star's and medium's own temperature, so only shocked gas cools) and the
  species jet, star and medium, which the `jet-breakout` flow fills where a run has them. Test
  `sr-jet-breakout-cooling` (256^2, $`t = 3.5`$): fractions sum to 1 to $`2\times10^{-7}`$; the
  medium's mass to $`6\times10^{-7}`$, the star's to $`4\times10^{-4}`$ (star gas the cocoon pushes into
  the nozzle's held cells leaves there: $`1.7\times10^{-4}`$ with cooling off); out of the star at
  both poles; the gas inside the star holds 0.65 of its heat without cooling (0.68 to 0.67 for
  rates 0.03 to 1). The reach on the axis alone is noisy (1.1 to 2.7 across rates, not in
  order), so the test takes it over the 10 degrees about each pole.
  Cooling also made cold fast gas at the cocoon's edge, whose heat recovered from $`\tau`$ and
  $`|\mathbf{S}|`$ after cooling came out at the pressure floor (11 cells at 512^2 by $`t = 2.5`$,
  none with cooling off): `sr_cooling` now keeps such cells' velocity and takes the cooled $`e`$
  where $`\varepsilon < 10^{-3}u^2`$, as the update's entropy path does. That left 3 cells, in gas
  at $`T \sim 10^{-8}`$, far under the cooling floor. They were the update's: dense shocked star
  gas ($`\rho \approx 90`$, $`u \approx 1`$) cooled to the floor is at Mach 20, its heat 0.5% of
  $`\tau`$, and the energy's errors at its radiative shocks are as large as that heat; the entropy
  path, off at shocks, could not catch it (by $`t = 1`$, 444 sampled points under $`T = 10^{-5}`$).
  Raising $`\eta`$ to $`10^{-2}`$ cut that to 20 but still floored at shocks. The fix: at a shock
  too, cold gas whose recovery has less entropy than it carried in takes the carried entropy (a
  shock only raises it). At 512^2 then no floored cell at any time to $`t = 3.5`$, with or without
  cooling, and the coldest gas at $`T \approx 4\times10^{-5}`$. Every other test's numbers are
  unchanged but `sr-amr-blast-2d`'s center (2.4 to 3.1 times its median pressure, under 20) and the
  block breakout's turbulent jet. That one floored cells inside its beam with or without the
  rule: the per-block timesteps' half-step ghosts (above), now fixed; with them and without, no
  floored cell at any checkpoint to $`t = 3`$.

## 10. Validation tests

In `src/validation/sr.ts`, a group "Special relativity" on the validation page. Thresholds are
set from stage 1; the exact values below come from the exact solver, not from this file.

### 10.1 Shock tubes and blast waves (stage 2)

| id | Setup ($`\Gamma = 5/3`$, at rest, $`t = 0.4`$ unless said) | Criterion |
|---|---|---|
| `sr-sod` | $`(\rho, p) = (1, 1)`$ against $`(0.125, 0.1)`$ | L1 density error against the exact solution, along x, y and z, and equal along the three to rounding |
| `sr-blast-1` | $`(10, 13.33)`$ against $`(1, 10^{-6})`$; post-shock speed about 0.71 | L1 error; shock position within a cell; no floored cells |
| `sr-blast-2` | $`(1, 1000)`$ against $`(1, 0.01)`$; post-shock speed about 0.96, shell about 1% of the box | L1 error; shock position within a cell; peak density of the shell above a fraction set in stage 1 (HLLE at 400 cells: 7.4 of 10.42) |
| `sr-diagonal` | `sr-blast-1` along (1, 1, 0) | L1 error within a factor of the axis-aligned run's |
| `sr-transverse` | `sr-blast-2` with tangential speeds 0, 0.9 and 0.99 on the right side ([Pons et al. 2000][Pons2000]) | L1 error; the shock's speed within 1% |

The intermediate states (pressure 1.448 and speed 0.714 for the first blast wave, shell
density 5.07, shock speed 0.828; 18.6 and 0.9604 for the second, shell density 10.42, shock
speed 0.9868) are the exact solver's, and agree with an independent solver written to check
it. [Martí & Müller (2003)][Marti2003] quote the speeds (0.72 and 0.83; 0.960 and 0.986) and,
for the second, a shell density of "10.6", a rounded figure. (This file first said 10.75.)

### 10.2 Limits, order and conservation (stage 2)

| id | Criterion |
|---|---|
| `sr-recovery` | the WGSL recovery and closed form against the float64 mirror over the grid of section 5 (a test shader like `eos/eos_test.wgsl`) |
| `sr-newtonian` | the Sod tube with pressures scaled by $`10^{-4}`$ (speeds near 0.01): density within $`10^{-3}`$ of the Newtonian run's, cell by cell |
| `sr-advection` | a density pulse in uniform pressure carried at $`v = 0.9`$ and $`0.99`$ once round a periodic box: second order; pressure uniform to $`2\times10^{-3}`$ (the float64 reference's own deviation is $`10^{-4}`$ to $`10^{-3}`$ at 128 and 256 cells: HLLE smears the density, and with it $`h`$, into the momentum; $`10^{-5}`$ was not reachable) |
| `sr-wave` | the isentropic simple wave of [Zhang & MacFadyen (2006)][Zhang2006]: $`\rho = 1 + \alpha((x/L)^2 - 1)^4`$ for $`\lvert x\rvert < L`$, $`p = K\rho^\Gamma`$, $`v`$ from the Riemann invariant $`J_-`$ with $`v = 0`$ where $`\rho = 1`$; $`\alpha = 1`$, $`L = 0.3`$, $`K = 100`$, $`\Gamma = 5/3`$, $`-0.35 \le x \le 1`$, $`t = 0.8`$; the exact solution by characteristics. 80 to 640 cells: second order (the reference: 1.6, 2.2, 2.2) |
| `sr-conservation` | $`D`$, $`\mathbf{S}`$, $`\tau`$ to rounding over 1000 steps of a periodic flow at $`W = 5`$; both cells of every face agree to the bit (`DEBUG_FLUX`) |
| `sr-reference` | the GPU against `RefSr` cell by cell after 20 steps of a 2D blast, to $`10^{-5}`$ |
| `sr-blast-2d` | a 2D blast ($`p = 1000`$ inside radius 0.1, 0.01 outside): quadrants equal to rounding, no floored cells, the same in one layer of a 3D grid |
| `sr-wall` | `sr-blast-1` reflected off a wall and off an obstacle: no $`D`$ through the wall |

Later stages add `sr-cold-beam` (7), `sr-amr-*` (8) and `sr-hllc-contact` (a contact at rest
held to the bit, 9).

## 11. Not covered

- **Curved metrics.** The choices here are the ones a fixed metric needs next: $`\mathbf{u}`$
  as the primitive, $`\tau`$ as the energy, a conserved-form predictor, a recovery that takes
  $`|\mathbf{S}|^2`$ as an input (a 3-metric changes how it is formed, not the solve). What a
  metric adds is volume and area factors on the fluxes, geometric sources, and HLLE in a local
  orthonormal frame.
- Relativistic MHD.
- Gravity. Newtonian gravity with relativistic gas is not consistent; it waits for a metric.
- Equations of state other than the ideal gas (12, decision 2).
- (Axisymmetric and spherical grids: done, 9.3 and 9.4.) Was: jets are the obvious use; it is its own stage after 5,
  with the geometric sources in $`\rho h u_\phi^2`$.
- Lorentz factors above about 100 (section 3).

**Toward GRMHD of black holes.** This plan builds the gas side of a GRMHD code. It does not
build the metric (above), relativistic MHD (an electric field $`-\mathbf{v}\times\mathbf{B}`$
involving the lapse and shift, divergence control in that setting, fast magnetosonic wave speeds)
or spherical-like grids. Two of its choices do not carry over as they are:

- **The closed-form load of 2.3.** With a magnetic field, $`p`$ and $`\mathbf{B}`$ no longer
  give $`\mathbf{u}`$ in closed form; it is still a nonlinear solve. "Recover once per pass and
  store the result" still holds, but the cell has to store the velocity (or all the
  primitives), not just $`e`$, and that competes with $`\mathbf{B}`$ for slots.
- **Single precision in the funnel.** Near the hole $`b^2/\rho`$ reaches 100 or more.
  $`\tau`$ is then dominated by field energy and the gas pressure is a small difference of
  large numbers. Double-precision codes already live on floors there. That is a reason to be
  clever with `f32`, not to give it up. Candidates, to measure in an SRMHD extension of the
  stage 1 harness (with `Math.fround`) before any GRMHD shader is written:
  - store the gas part of the energy: the fluxes stay conservative in total $`\tau`$, and the
    update takes the cell's field energy back out, so the stored number never carries it;
  - entropy as the primary variable in strongly magnetized or cold cells (stage 3's fallback,
    extended with a $`b^2/\rho`$ switch);
  - compensated (two-float) arithmetic only where the cancellation happens: the energy update
    and the recovery's $`\varepsilon`$;
  - the stored primitives as the recovery's starting point, so its rounding does not
    accumulate from step to step.

## 12. Open decisions

1. **Units.** The plan fixes $`c = 1`$ in code units: a relativistic setup chooses its scales
   so. The alternative is a speed of light as a run parameter carried through `hydro/sr.wgsl`;
   it buys setups in other units and a Newtonian limit by raising $`c`$, at the price of the
   factor in every formula. Recommended: $`c = 1`$.
2. **What the slot stores.** $`e`$ gives the closed form for an ideal gas only. Storing the
   pressure instead gives it for any equation of state, but every reader of `U2.y` as an
   internal energy then needs the equation of state inverted. Recommended: $`e`$ now; revisit
   with the first request for another equation of state (the approximate Synge gas of
   [Ryu et al. 2006][Ryu2006] is the likely one).
3. **Predictor** (6.3): settled by stage 1, the conserved form.
4. **The speed limit** (2.4): settled by stage 1, at 50.

## 13. Order of work

1. Check the formulas, published values, citations and links of this file against the papers
   (section 14's list); correct the file. (Done.)
2. Stage 0, pushed alone, with the full GPU suite as its test.
3. Stage 1; record its findings here as a section "What the prototype found". (Done.)
4. Stage 2: `hydro/sr.wgsl` and `sr-recovery` first, then the flux, the update, the
   predictor, the timestep; tests of 10.1 and 10.2.
5. Stages 3, 4, 5 in that order. Each ends with its tests and an "As built" section here.

`npm test` before each push (the Pages deploy runs it); GPU tests on a static build, at
below-normal priority.

## 14. References

Checked 2026-11-30 against Crossref (authors, year, volume, first page, DOI) and, for Galeazzi
et al., the arXiv source (appendix C holds the recovery, with the bracket of 2.4).

- [Del Zanna & Bucciantini (2002)][DelZanna2002], A&A 390, 1177: 2D relativistic tests.
- [Galeazzi, Kastaun, Rezzolla & Font (2013)][Galeazzi2013], Phys. Rev. D 88, 064009: the
  recovery (appendix C).
- [Kastaun, Kalinani & Ciolfi (2021)][Kastaun2021], Phys. Rev. D 103, 023018: its magnetized
  form, with error bounds.
- [Martí & Müller (1994)][Marti1994], J. Fluid Mech. 258, 317: exact Riemann solution.
- [Martí & Müller (2003)][Marti2003], Living Rev. Relativ. 6, 7: the two blast waves and
  their solutions.
- [Mignone & Bodo (2005)][MignoneBodo2005], MNRAS 364, 126: relativistic HLLC.
- [Mignone, Plewa & Bodo (2005)][MignonePlewaBodo2005], ApJS 160, 199: primitive form of the
  equations.
- [Pons, Martí & Müller (2000)][Pons2000], J. Fluid Mech. 422, 125: exact solution with
  tangential velocities.
- [Ryu, Chattopadhyay & Choi (2006)][Ryu2006], ApJS 166, 410: an equation of state between
  $`\Gamma = 5/3`$ and $`4/3`$.
- [Schneider, Katscher, Rischke, Waldhauser, Maruhn & Munz (1993)][Schneider1993], J. Comput.
  Phys. 105, 92: HLLE for relativistic gas.
- [White, Stone & Gammie (2016)][White2016], ApJS 225, 22: the same pieces in a curved metric.
- [Zhang & MacFadyen (2006)][Zhang2006], ApJS 164, 255: the smooth-wave test.

[DelZanna2002]: https://doi.org/10.1051/0004-6361:20020776
[Galeazzi2013]: https://doi.org/10.1103/PhysRevD.88.064009
[Kastaun2021]: https://doi.org/10.1103/PhysRevD.103.023018
[Marti1994]: https://doi.org/10.1017/S0022112094003344
[Marti2003]: https://doi.org/10.12942/lrr-2003-7
[MignoneBodo2005]: https://doi.org/10.1111/j.1365-2966.2005.09546.x
[MignonePlewaBodo2005]: https://doi.org/10.1086/430905
[Pons2000]: https://doi.org/10.1017/S0022112000001439
[Ryu2006]: https://doi.org/10.1086/505937
[Schneider1993]: https://doi.org/10.1006/jcph.1993.1056
[White2016]: https://doi.org/10.3847/0067-0049/225/2/22
[Zhang2006]: https://doi.org/10.1086/500792
