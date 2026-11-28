# Plan: four-dimensional turbulent boxes

Status: draft, 2026-11-28. Nothing here is built. Speeds and memory below are estimates, not
measurements.

## 1. Goal

Run driven, periodic, compressible turbulence in four spatial dimensions, up to 128^4 cells, and
show it in the page as any other run is shown: the volume view, slices, movies, diagnostics
graphs and the MCP tools. Little has been published on 4D compressible turbulence, so a clean
128^4 box is worth showing in its own right.

| Stage | Result | Size |
|---|---|---|
| 1 | `Sim4` behind the `Simulation` interface: 64^4 isothermal, periodic, no driving | Medium |
| 2 | Display: a 3D cut through the 4D grid, w slider and 4D rotation | Small |
| 3 | 4D OU driving, diagnostics, presets | Small |
| 4 | Adiabatic, fp16 storage, 128^4 | Medium |
| 5 | Checks: convergence, diagonal shock tube, density-PDF width against Mach | Small |
| 6 | 128^4 production runs (locally at fp16, or fp32 on a Runpod pod) | Small |

Roughly one to two weeks of sessions in all.

### Non-goals

- `ndim: 4` across the engine. Every grid pass addresses 3D textures with `vec3<i32>` (some 630
  texture uses in the WGSL), and `ndim` is `1 | 2 | 3` in `domain.ts`, the setup compiler and
  the UI. A 128^4 grid also cannot be a 3D texture: its fourth axis folded into z is 16384 deep,
  past the 2048 limit. Generalising all of it is months of work for one kind of run.
- Adaptive refinement, self-gravity, MHD, radiation, species, cooling, walls, point masses,
  sources and stars in 4D. Each is refused (section 4).
- Sharing kernels with the 3D solver. The 4D path is its own code; shared pieces are copied
  and adapted, so the 3D passes never take a fourth axis into account.

## 2. A separate code path behind the existing seam

The UI reaches the solver only through `Simulation` (`sim.ts`), and `create.ts` already picks
one of two implementations (`Sim`, `AmrSim`) from the config. The 4D solver is a third:

- `src/four/sim4.ts`: `class Sim4 implements Simulation`.
- `src/four/*.wgsl`: its own passes (section 3) and its display pass (`four/field.wgsl`).
- `create.ts`: `createSim` and `fieldShaderFor` branch on `cfg.four`.

The config keeps `ndim: 3` and gains

```ts
four?: { nw: number; w: number; tilt: number; fp16?: boolean };
```

so the page treats the run as a 3D box: the box it shows is the current 3D cut through the 4D
grid (section 5). `n` is the side along x, y, z as usual; `nw` the side along w (equal to `n` at
first). Probes, slices and the profile tool then work on the cut with no change.

Of the `Simulation` members, about 35 are required. Those for things a turbulent box has no
use for (`placeStar`, `settleStar`, `addMass`, `readMasses`, `removeMasses`, `readGasLumps`,
`retuneMasses`, `setSources`, `debris`, `debrisLedger`, `massChanged`, `refreshPotential`,
`setTracerFixed`) are stubs that do nothing or return null/false. `encodeBrush` is a stub at
first (section 7). The members that matter: `encodeSteps`, `submitted`, `stepsResume` (always
null), `readDiagnostics`/`diagnostics`, `runToEnd`, `reset`, `writeParams`, `buildHydro`,
`probe`, `displayDims`, `fieldShader`, `fieldResources`, `status`, `destroy`.

Later changes to the `Simulation` interface must be carried into `Sim4`; the compiler finds
each one.

## 3. The solver

- **Storage.** One storage buffer per conserved field (rho, four momenta, and E when adiabatic),
  times two for the state and the RK2 midpoint. A 128^4 fp32 field is 1.07 GB, under the
  4 GiB `maxBufferSize` on NVIDIA. Index `((w * n + z) * n + y) * n + x`.
- **Scheme.** The uniform grid's own: PLM reconstruction on primitives, HLLC (HLLE for the
  isothermal case), RK2, unsplit. Fluxes along each of the four axes are summed into the update
  of a cell, recomputed per cell rather than stored (storing them would add four state-sized
  buffers). The Riemann solvers are per-axis: a normal velocity and three transverse ones
  instead of two.
- **Time step.** CFL on `sum_a (|v_a| + c) / dx`, reduced over the grid (a 4D version of the
  existing reduction). Courant number 0.3 to start, as unsplit 4D allows less than 3D.
- **Boundaries.** Periodic on all four axes; ghost cells are not stored, the stencil wraps.
- **Workgroups.** 8x8x4 over (x, y, z), one dispatch z-slab per w, or the w loop inside the
  kernel. Measure both at 64^4.
- **fp16 (stage 4).** Fields stored as f16 (`shader-f16`) or packed in u32 pairs where f16 is
  not offered, and computed in f32. Halves memory and bandwidth; check the density PDF's tails
  against fp32 at 64^4 before trusting it at 128^4.

### Memory at 128^4 (268M cells)

| Case | Per state copy | Two copies |
|---|---|---|
| Isothermal fp32 (5 fields) | 5.4 GB | 10.7 GB |
| Adiabatic fp32 (6 fields) | 6.4 GB | 12.9 GB |
| Isothermal fp16 | 2.7 GB | 5.4 GB |
| Adiabatic fp16 | 3.2 GB | 6.4 GB |

The local RTX 3080 has 12 GB, so 128^4 there is fp16 only. fp32 runs on an L40S (48 GB) or
A100 (80 GB) pod with the headless setup already used for the 512^3 MRI runs. 64^4 (16.8M
cells, the size of a 256^3 run) is 0.7-0.8 GB at fp32 and runs interactively.

### Speed

Estimate 0.5 to 1 s per step at 128^4 on a 3080-class GPU (four flux sweeps instead of three on
twice the cells of 512^3). A box reaches steady turbulence in a few eddy turnovers: a few
thousand steps, so tens of minutes. 128^4 is a recorded run, not an interactive one.

## 4. Refusals

`refusal()` in `sim.ts` gains a `fourUnsupported(c)` that turns away every option section 1
lists as a non-goal, with one message naming the 4D box. The option table's rules mark the same,
so the setup dialog greys those options out as it does for other unsupported combinations.
`amrLevels` must be 0; `onBlocks` must not be reached for a 4D config.

## 5. Display

`displayDims` is `[n, n, n]`. `four/field.wgsl` fills the display volume as `render/field.wgsl`
does, with the same outputs, so the renderer's view modes need no change. For a display texel
at (x, y, z) in [0, 1)^3 it samples the 4D state at

```
p = origin + x e1 + y e2 + z e3,   origin = (0, 0, 0, w)
```

where (e1, e2, e3) are x, y, z rotated by `tilt` in the x-w plane (one angle to start; a full
4D rotation later if it earns its place). Sampling is trilinear along the cut, wrapping
periodically.

Two controls join the control list: `w` (0 to 1, the cut's place along w) and `tilt` (0 to 90
degrees). Both are display-only: they change no state, so a paused run can be scrubbed through
w. A movie can sweep w by `control` calls between `record` frames.

## 6. Driving, diagnostics, presets

- **Driving.** `hydro/drive.ts` lists modes for `ndim` 1 to 3; `four/drive.ts` lists 4D wave
  vectors in the same shell `kMin..kMax` and applies the solenoidal/compressive projection with
  `ndim - 1 = 3` transverse directions (the `zeta^2 (ndim - 1) + (1 - zeta)^2` normalisation
  carries over). OU in time as `drive_ou.wgsl`.
- **Diagnostics.** A reduction over all 4D cells fills `Diagnostics`: mass, eKin, eInt, eTot,
  maxMach, rms Mach. `momentum` holds the x, y, z parts; the w part is added as an optional
  `momentumW`, shown only for 4D runs.
- **Presets.** `turbulence-4d` (isothermal, Mach ~2, solenoidal, 64^4) and its 128^4 variant.

## 7. Left for later

- Editing brushes on the cut (a 4D ball centred on the cut).
- 4D snapshots: athdf has no fourth axis. A raw dump with a JSON header, read back by `load`,
  if runs need restarting.
- A 4D power spectrum (an FFT over 128^4 is 268M points; a shell-binned estimate on the GPU may
  be enough).

## 8. Checks

1. A 4D sound wave along the diagonal (1,1,1,1) converges at second order, 16^4 to 64^4.
2. A shock tube along the diagonal matches the 1D exact solution.
3. A tilted 4D cut of an x-only state equals the 3D run's (the display path).
4. Driven isothermal turbulence: the log-density PDF's width against rms Mach,
   sigma_s^2 = ln(1 + b^2 M^2), gives b near 1/3 for solenoidal driving if the 3D relation
   carries to 4D. That it does or does not is a result worth reporting either way.
5. Unit test: a `four` config round-trips through the link and is refused with every non-goal
   option set.
