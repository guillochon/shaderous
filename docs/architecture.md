# Architecture

This page explains how Shaderous maps a finite-volume hydrodynamics code onto WebGPU: what
the interface allows and forbids, the design choices that follow, and how a step moves through
the GPU. The physics and equations are in [numerics.md](numerics.md).

**Contents**

1. [Overview](#overview)
2. [What WebGPU constrains](#what-webgpu-constrains)
3. [Source layout](#source-layout)
4. [Shader assembly](#shader-assembly)
5. [State storage](#state-storage)
6. [Anatomy of a uniform-grid step](#anatomy-of-a-uniform-grid-step)
7. [Gathered fluxes and bit-identical faces](#gathered-fluxes-and-bit-identical-faces)
8. [Boundaries without ghost cells](#boundaries-without-ghost-cells)
9. [Reductions and the GPU-resident timestep](#reductions-and-the-gpu-resident-timestep)
10. [Multigrid on textures](#multigrid-on-textures)
11. [Adaptive mesh](#adaptive-mesh)
12. [Per-block timesteps on the GPU](#per-block-timesteps-on-the-gpu)
13. [Rendering](#rendering)
14. [Frame loop and pacing](#frame-loop-and-pacing)
15. [GPU memory budget](#gpu-memory-budget)
16. [Setups: one document, compiled](#setups-one-document-compiled)
17. [Input, output and links](#input-output-and-links)
18. [Testing](#testing)
19. [Performance notes](#performance-notes)
20. [Limitations and lessons that carry over](#limitations-and-lessons-that-carry-over)

---

## Overview

Shaderous is a TypeScript application built with Vite. It uses four libraries:
[KaTeX](https://katex.org/) for formulas, [Mediabunny](https://mediabunny.dev/) for movies,
qrcode-generator for the code of a shared link, and
[h5wasm](https://github.com/usnistgov/h5wasm), which it loads only when a user imports or
exports a file. Every fluid, gravity and rendering computation runs in WGSL shaders on the
user's GPU through [WebGPU](https://www.w3.org/TR/webgpu/). The CPU:

- holds the settings and the adaptive-mesh tree (a few kilobytes);
- encodes command buffers;
- reads back, without ever blocking, diagnostics and the per-block refinement flags.

Stepping never waits for the CPU, and the CPU never waits for a step.

```
          CPU (TypeScript)                              GPU (WGSL)
 ┌───────────────────────────────┐        ┌────────────────────────────────────────────┐
 │ UI, presets, link <-> config  │ encode │ rates -> clock -> predictor -> update      │
 │ shader assembly (preprocess)  │──────▶ │ -> [species] -> [Poisson V-cycles]         │
 │ AMR tree (blocks, neighbors)  │        │ -> [second half-kick, point masses]        │
 │ async readbacks (diag, flags) │◀────── │ -> render (ray-march or slice)             │
 └───────────────────────────────┘ mapAsync└────────────────────────────────────────────┘
```

## What WebGPU constrains

Four properties of the interface (not of the hardware) shaped the design.

| Constraint | What follows from it |
|---|---|
| A compute pass cannot read and write the same `rgba32float` texture. A four-channel float texture is either sampled (read) or a write-only storage texture. | Every update reads one copy of the state and writes the other (ping-pong). Ghost cells cannot be filled in place, so they are **computed on load** instead ([below](#ghost-cells-computed-on-load)). Single-channel `r32float` textures *can* be read and written (needs the `readonly_and_readwrite_storage_textures` WGSL feature), and the red-black Gauss-Seidel smoother relies on that. |
| Few storage buffers per stage, and 128 MB per binding by default. | The state lives in **3D textures**, not buffers. On the same flux stencil, storage buffers measured about 1.4 times slower than textures. |
| No 64-bit floats in WGSL. | Everything is `f32`. The scheme has to hold hydrostatic balance and the internal energy of fast flows at that precision: hence dual energy, well-balanced reconstruction, settled initial states, and series forms of the degenerate equation of state ([numerics.md](numerics.md#7-robustness-in-single-precision)). |
| Readback is asynchronous: data reaches the CPU through a mapped buffer, frames later. | The **timestep is computed and used on the GPU**. The CPU reads diagnostics and refinement indicators whenever they arrive and never waits for them. |

WGSL also has no dynamic dispatch or function pointers. Physics modules are therefore chosen
when the shaders are compiled ([below](#shader-assembly)).

At startup `src/gpu/device.ts` asks for a high-performance adapter. It checks a short list of
minimum limits and refuses to run, with a clear message, if any is missing. It then requests
the adapter's full buffer sizes, plus `timestamp-query` if available.

## Source layout

```
src/
  gpu/         device setup and limit checks, shader preprocessor, hierarchical reductions,
               GPU memory budget, timestamp timing
  hydro/       rates, clock, predictor and update passes; riemann/ and limiters/ modules;
               dual energy, diffusion, cooling hooks, species passes
  eos/         WGSL equation-of-state modules and their float64 mirrors (eos.ts); the tables
               of white dwarf matter, hydrogen and helium and the ANEOS materials (aneos/),
               loaded only when a run uses them (tables.ts). table.ts loads and binds all three
               and has the Hermite basis (table_tex.wgsl on the GPU); the free-energy lookup and
               its solve for T (table.wgsl) are the first two's, ANEOS's its own (aneos.wgsl);
               pair_worker.ts builds the table of two ANEOS materials
  gravity/     multigrid passes, multipole boundary, half-kick corrector, point masses, sinks
  pressure/    the implicit pressure step: its multigrid for alpha p - div(beta grad p) = b,
               the face velocities it corrects, and their passes for the liquid and the gas
  radiation/   gray M1 radiation transport: advection, the implicit exchange with the gas,
               escape and diagnostics
  mhd/         constrained transport, HLLD, the field's passes on blocks
  burn/        the nuclear network surrogate, its weights (aprox13_weights.bin) and its
               reference network
  debris/      bound and unbound mass, and the giant-impact census (impact.ts)
  cooling/     WGSL cooling functions and their float64 mirrors
  opacity/     opacity modules, for cooling and radiation transport
  particles/   light particles, and the sinks that gas collapses into
  gr/          a black hole's metric, and metrics that evolve (z4c*.ts), alone or with a star's gas
               (coupled.ts)
  hyper/       the solver for boxes of up to six dimensions, its shaders written per dimension
  fdm/         fuzzy dark matter: the wavefunction's run (fdm_run.ts), which a uniform grid
               owns; its FFT, kick and Poisson passes, and the pass that draws it as a fluid
  sphere/      weather on a globe: the Goldberg grid and its tables, the shallow-water passes, and
               the runs, a kind of their own beside the uniform grid and the mesh (globe_run.ts): one
               layer (sphere_run.ts), or air in many, dry or moist (air_run.ts and air/, set up by air.ts)
  species/     packing and bookkeeping of mass fractions
  amr/         block tree (tree.ts), atlas passes and the adaptive driver (amr_sim.ts);
               gravity/ for the Poisson solve on blocks
  render/      field extraction, ray-marcher, slice view, picking, transfer functions
  edit/        the brushes' passes on the uniform grid (amr/ has the blocks')
  setup/       the setup document: its types, the option table, reader and writer, and the
               compiler that turns one into a Problem; parts/ has the stars, orbits, disks,
               regions and the built-in flows
  presets/     one JSON setup document per problem of the menu
  problems/    the Problem type and the libraries the parts use: Lane-Emden polytropes, cold
               white dwarfs, settle.ts (discrete hydrostatic balance)
  geometry/    meshes of bodies: readers (STL, OBJ, PLY, glTF) and their distance fields
  reference/   float64 CPU versions of the schemes (gas, fields, radiation, relativity, a globe's
               layers, fuzzy dark matter), exact and linear solutions, the exact Riemann solver
  units/       physical constants, unit systems, composition
  validation/  the in-page validation suite (validate.html)
  io/          snapshots, Athena++ HDF5 reader and writer, checkpoints, capture, and the
               loading of data files (asset.ts)
  stream/      a run streamed live to people who watch
  ui/          the simulator front end, shareable links
  schema/      the generated schema and doc tables (`npm run gen`, below)
  create.ts    picks the solver of a run (below)
  domain.ts    the grid and its box; spherical.ts and cosmo.ts, coordinates and expansion
  sim_base.ts  what the solvers do alike on the CPU (below)
  sim.ts       SimConfig and the Simulation interface; owns the textures and encodes a
               uniform-grid step
tests/         unit/ (Vitest, Node) and gpu/ (Playwright, real GPU)
tools/burn/    offline Python tools for the nuclear-burning surrogate
tools/eos/     offline tools that build the equation-of-state tables, and their notes (NOTES.md)
tools/headless/ the command-line runner and the MCP server; slurm/ to run them on a cluster
tools/stream/  the relay that passes a live run on to its viewers
tools/random-test/ setups drawn at random, run and checked
paper/         the method paper (AASTeX)
plans/         design notes, one per large feature
```

`createSim` (`create.ts`) picks one of four solvers from the setup, all behind the `Simulation`
interface that the page and the tools use:

| Solver | Runs |
|---|---|
| `Sim` (`sim.ts`) | a uniform grid in one to three dimensions; it also owns the runs of fuzzy dark matter and of a metric that evolves alone |
| `AmrSim` (`amr/amr_sim.ts`) | an adaptive mesh, and a uniform 1D or 2D grid with a side longer than a texture's |
| `SimN` (`hyper/sim_n.ts`) | a box of four to six dimensions ([numerics.md](numerics.md#34-boxes-of-four-to-six-dimensions)) |
| `SphereRun`, `AirRun` (`sphere/`) | weather on a globe, in one layer or many ([numerics.md](numerics.md#32-weather-on-a-globe)) |

The solvers keep their own steps and shaders, and share the code around them through base classes:

- `SimBase` (`sim_base.ts`), under all of them, holds the clock, waits for diagnostics and steps a run to its end time.
- `GridSim` (`sim.ts`), under `Sim` and `AmrSim`, has the point masses, sources, brushes, settling of stars, the
  readback of the diagnostics and the packs of a live stream.
- `PlainSim` (`sim_base.ts`), under `SimN` and the globes, has their simpler diagnostics and empty versions of the
  tools that they do not take.

A field that a base class holds must not be declared again in a subclass: the second declaration would clear the value
that the base's constructor set. Smaller shared parts are `readBack` and `readBuffer` (`gpu/device.ts`), which read a buffer
back to the CPU; the V-cycle of both uniform-grid multigrids (`gpu/vcycle.ts`); `RadRun` (`radiation/passes.ts`), under the
radiation of both grids; and WGSL that several passes include (`hydro/riemann/hllc_core.wgsl`, `amr/dphi.wgsl`, `mhd/scale_pair.wgsl`).

The rest of this page describes the first two, unless it says otherwise.
### What loads when

The page downloads and compiles only what the open setup needs:

- Presets are compiled when they are asked for, not at page load.
- A run's tables are fetched (`prefetchTables` in `create.ts`), and its slowest shaders requested, before the run
  is built, so that they load and compile side by side.
- The table for a pair of ANEOS materials is made in workers, once per page.
- The weights of the burning network are a file, `burn/aprox13_weights.bin`, which `tools/burn/export_net.py` writes
  and only runs that burn fetch.
- The code that reads and writes `.athdf` files is fetched ten seconds after the first run is ready, or on first use where
  the browser saves data.
- A build strips the comments and the indentation from the shaders (`shaderText` in `vite.config.ts`).

Data files load through `io/asset.ts`, which says why a download failed and lets it be tried again.

## Shader assembly

`src/gpu/preprocess.ts` is a small preprocessor (about 50 lines). Vite's `import.meta.glob`
bundles every `.wgsl` file under `src/` into a registry keyed by path, and `assemble(entry, slots)`
expands two kinds of include:

```wgsl
#include "hydro/common.wgsl"   // a file from the registry, pulled in once per assembly
#include <eos>                 // a slot: whatever the caller maps it to
```

A slot maps to either a registry path or literal WGSL text. This is how the equation of state,
Riemann solver, limiter, cooling function, diffusion terms and species hooks are swapped:

```ts
assemble('hydro/update.wgsl', {
  eos: 'eos/degenerate.wgsl',
  riemann: 'hydro/riemann/hllc.wgsl',
  limiter: 'hydro/limiters/koren.wgsl',
  species: speciesSlot(groups),          // 'hydro/species_on.wgsl' or 'hydro/species_off.wgsl'
});
```

Features that are off are compiled out entirely. A run without diffusion, cooling or species
pays nothing for them, because their slots map to stubs (`*_off.wgsl`) whose constants let the
compiler drop the code. Changing a module in the interface rebuilds only the affected pipelines.
Each equation of state also declares compile-time flags such as `EOS_HAS_ENERGY` and
`EOS_KEEP_TOTAL`, which the shared passes branch on statically.

## State storage

On the uniform grid the state is two pairs of `rgba32float` 3D textures:

| Texture | Channels |
|---|---|
| `U1` | $`\rho`$, $`\rho v_x`$, $`\rho v_y`$, $`\rho v_z`$ |
| `U2` | $`E`$, $`\rho e`$, $`\rho s`$ (passive scalar), spare |

Each pair has a ping and a pong copy; a step reads one and writes the other. Other storage:

- **Gravity:** one `r32float` texture per multigrid level for each of $`\Phi`$, the right-hand side
  and the residual, plus an `rgba32float` field texture holding $`-\nabla\Phi`$ and
  $`\Phi`$. The pull of point masses, a frame or a galaxy is not in it: each pass that needs it adds it
  (`gravity/ext.wgsl`).
- **Species:** an extra `rgba32float` texture with four mass fractions per texel, the groups of
  four stacked along $`z`$. Group $`g`$ of cell $`(x, y, z)`$ is texel $`(x, y, z + g\,n_z)`$.
  When the species set the equation of state, one more `rgba32float` texture holds each cell's
  four composition moments (`species/mixture.ts`); hydro passes read it at binding 27, and the
  passes that write it use binding 26. The species passes also read the predictor's half-step
  state (binding 24), for how far toward first order it went where the gammas jump.
- **Equation-of-state tables:** a tabulated equation of state reads one `rgba32float` 2D
  texture, uploaded once per device and handed to every bind group whose shader reaches it
  (`setSharedBinding` in `gpu/device.ts`). White dwarf matter, hydrogen and helium, and the
  ANEOS materials all use binding 22 (`EOS_TAB`, declared in `eos/table_tex.wgsl`), since a run has only one;
  for a pair of ANEOS materials, the mixture's levels are stacked along the texture's rows. The files are fetched only when a
  run picks that equation of state: 5.8 MB per ANEOS material, 5.2 MB per hydrogen–helium
  composition.
- **Radiation:** $`(E, \mathbf{F})`$ and the gas's energy and momentum gained from it, each in
  two parities that the advection, the implicit sweeps and the commit to the gas alternate
  between (`radiation/passes.ts`).
- **Implicit pressure:** per multigrid level, the pressure, right-hand side, residual and
  coefficient textures of `pressure/multigrid.ts`, beside gravity's.

By default the uniform grid has **no primitive-variable textures**: the predictor and the update
convert the conserved state as they load it, about twenty times a cell in a 3D step. Where memory
bandwidth is scarce this is the cheaper choice: on the GPU where it was measured, the flux update
with all of its arithmetic removed still took 85% as long, so a pass that only rewrites the state
in another form cost more than repeating the conversion. On data-center GPUs (an A100) the update
is limited by arithmetic instead: doubling its texture loads costs 4%, a cheaper limiter saves
17%. And an equation of state that solves for its temperature or reads a table makes each
conversion expensive. **Stored primitives** (`primStored` in `sim.ts`, the setup key
`physics.storedPrims`) therefore convert each cell once a step, in the rates pass, into two
textures that `load_q` reads (`hydro/prim_load_on.wgsl`, `hydro/prim_store_on.wgsl`). The values
are the conversion's own, so results change only at round-off: bit for bit on some drivers,
while others compile the conversion a little differently in the rates pass than in the predictor
(1e-8 relative after 30 steps with the degenerate gas on an A100, 1e-6 with Helmholtz). They cost 32 bytes per cell. On by default for every equation of state but the
ideal gas, the barotropic gas and the liquid: on an A100 a 3D white dwarf's step is 3.0 to 3.1
times faster with Helmholtz and 1.35 to 1.46 times with the degenerate gas, an ANEOS planet's 2.7
to 3.9 times, while the ideal gas gains 1 to 3% there and loses 3 to 5% on an RTX 3080. (The adaptive mesh stores its primitives anyway,
ghosts included: `amr/assemble.wgsl`.)

## Anatomy of a uniform-grid step

`sim.ts` encodes a step as a sequence of compute passes in one command buffer:

| Pass | Shader | Work |
|---|---|---|
| 1. Rates | `hydro/rates.wgsl` | Reads the state once and writes the first stage of the timestep reduction: max signal rate and max $`\lvert g\rvert`$ per $`4^3`$ block, folded in workgroup-shared atomics. With stored primitives it also writes each cell's primitives for the predictor and the update. |
| 2. Clock | `hydro/clock.wgsl` + `gpu/reduce.wgsl` | Finishes the reduction, applies the point-mass and output limits, and writes $`\Delta t`$ and the time to a small buffer that later passes read. |
| 3. Predictor | `hydro/predictor.wgsl` | Limited slopes, the half-step primitive state, shock and first-order flags. |
| 4. Update | `hydro/update.wgsl` | Face states, Riemann solves on all $`2d`$ faces, diffusion fluxes, the conservative update, the first half kick, cooling, dual-energy sync, floors. |
| 5. Species *(optional)* | `hydro/species*.wgsl` | Move each species with the face mass fluxes the update recorded. |
| 6. Implicit pressure *(optional)* | `pressure/source*.wgsl`, `pressure/multigrid.ts`, `pressure/correct*.wgsl` | The pressure equation from the old and the advected state, its V-cycles, and the correction of the face fluxes (with self-gravity, the potential is solved first, for the advected density). Replaces the second half kick. |
| 7. Radiation advection *(optional)* | `radiation/advect.wgsl` | $`E`$ and $`\mathbf F`$ moved with the update's face mass fluxes. |
| 8. Gravity *(optional)* | `gravity/advance.wgsl`, `gravity/rhs.wgsl`, V-cycles, `gravity/field.wgsl` | The guess extrapolated in time, the new source, V-cycles, the field texture. |
| 9. Correct *(optional)* | `gravity/correct.wgsl`, `bh_*.wgsl` | Second half kick and the flux-form work moved to the mean of the two potentials; point masses kick, drift and accrete. |
| 10. Radiation sweeps *(optional)* | `radiation/sweep.wgsl`, `commit.wgsl`, `escape.wgsl` | $`N_r`$ sweeps of transport and exchange with the gas, then their commit to the state. |
| 11. Burning *(optional)* | `hydro/burn*.wgsl` | The network surrogate on the step's end state. |

With a magnetic field, passes 3 and 4 are the field's own two-stage step (`mhd/`).

`sim.profile()`, or **Time GPU passes** in the Performance panel, reports the GPU time of each
pipeline from timestamp queries (`gpu/timing.ts`).

### One pipeline per pass

The predictor and update each run as **one pipeline over the whole grid**
(`hydro/region_pass.ts`). A cell whose whole stencil lies inside the grid sets `g_inner`, and its
loads skip the boundary mapping at run time; the rim of cells that can reach a face takes the
mapping. They were once compiled twice, with the mapping compiled out for the interior and in
general form for the shell, but two pipelines from one source need not round alike (below): in
Chrome 159 on an Apple M4 Pro the two predictors did not, and a relativistic blast uniform along
$`z`$ differed between its layers by $`7\times10^{-3}`$ of its density. One pipeline is no
slower.

### Workgroup shapes

3D passes use $`8\times8\times4`$ workgroups (256 invocations, the default limit). A 2D run uses
$`16\times16\times1`$, which more than halves the cost of its flux update compared with
$`8\times8\times4`$ and three idle layers.

## Gathered fluxes and bit-identical faces

Most GPU finite-volume codes compute each face flux once, store it, and difference the stored
values in a second pass. Shaderous **gathers**: each invocation owns one cell and computes the
fluxes on all of its faces itself. Every interior face is therefore evaluated twice, once by
each of its cells.

Conservation then requires the two evaluations to be **bit-identical**. They are when both
cells read identical inputs and do identical arithmetic in the same order, so the code
ensures that:

- face states are reconstructed by a function of the two cells' stencils that does not depend
  on which side asks;
- every quantity that enters a face flux is formed from the same values whichever cell asks,
  including the potential differences of the well-balanced reconstruction and the diffusion
  gradients;
- the Riemann solver is called with the same (left, right) order from both sides, in the
  frame where the face normal is $`+x`$.

The trade: two flux evaluations per face, in exchange for **no flux storage, no second pass,
and no write races**. The idea extends to refinement and time-bin boundaries, where a cell
*recomputes* its neighbor's fluxes rather than reading stored ones (below). The validation
suite checks that the two cells of every face produce bit-identical mass fluxes for three
flows, and that a uniform state advected ten times across the box conserves mass and momentum
to round-off.

## Boundaries without ghost cells

The uniform grid stores no ghost cells. Every texture load goes through `bc_map`
(`hydro/common.wgsl`), which maps an out-of-range cell index to the texel that holds its value,
with the signs of its velocity and magnetic field components and, at a face that lets nothing
in, the clamp on its normal velocity. Cells inside the grid return at once, and so does every
load of a cell whose whole stencil is inside (`g_inner`). Obstacles are solid cells flagged in the state and treated as
reflecting (or no-slip, with viscosity) walls by the same functions.

The kinds of box face are chosen per face: periodic, outflow, reflecting, outflow only, the
line-tied wall, and the moving wall (whose velocities are in the parameter block, `P.wallv`). What each does to a ghost is written once, in `hydro/boundary.wgsl`
(`bc_ghost_cell`, `bc_vsign`, `bc_bsign`, `bc_side`, `bc_ghost_face`, `bc_wall_velocity`), and
every grid's mapping
calls it: `bc_map` on the uniform grid, `ghost_src` and `row_src` for the gas on blocks (where
the block table holds a domain face as `-1 - kind`), and `map_cell` and `face_map`
(`mhd/amr_lookup.wgsl`) for MHD on blocks. The interface, the setup format and links read one
table, `problems/boundaries.ts`. A new kind is an entry there, its rules in
`hydro/boundary.wgsl`, and whatever physics is its own: the line-tied wall also zeroes the
electric field along it (`bc_tied_keep`, in both edge passes) and the resistive Poynting flux
through it, and the moving wall sets it to $`-\mathbf{v}_\text{wall}\times\mathbf{B}_n`$
(`moving_wall_e` in `mhd/corner.wgsl`, from the wall faces: `bface` on the uniform grid, the
assembled faces on blocks). The CPU reference solvers (`src/reference`) keep their own mappings of the first
four kinds, as independent checks.

One rule to keep when changing these: `map_cell` must be called inside the per-axis loop of
`face_map`, as written. Hoisted out of the loop, it is inlined at every call site, and the MHD
block passes took twice as long per step.

## Reductions and the GPU-resident timestep

`gpu/reduce.ts` and `gpu/reduce.wgsl` implement multi-stage hierarchical reductions (sum, max,
min) for any number of values per cell. Each stage folds $`4^3`$ blocks of the previous stage's
records ($`4`$ measured faster than $`8`$: shorter serial loops, more threads). Sums are formed
hierarchically to limit single-precision round-off in diagnostics. Maxima of non-negative
floats are accumulated with atomic max on their bit patterns, since those order the same way as
the floats.

The timestep reduction ends in a GPU buffer, never on the CPU. Diagnostics (mass, momentum,
energies, max Mach number, floored-cell count, under-resolved Jeans cells) use the same
machinery and are copied to a mapped buffer that the CPU reads whenever it is ready.

## Multigrid on textures

`gravity/multigrid.ts`. Each level is an `r32float` texture set ($`\Phi`$, right-hand side,
residual), from $`n^3`$ down to $`2^3`$. Red-black Gauss-Seidel smoothing reads and writes $`\Phi`$ in
place, one color per dispatch. Restriction and trilinear prolongation are separate small passes.
For isolated boundaries a reduction gathers the mass moments, and `multipole_eval.wgsl` gives
the boundary potential through the same index-mapping trick the hydro uses. The potential of
the previous step is kept, both as a warm start and to extrapolate $`\Phi^{n+1/2}`$ for the
energy source. The V-cycle itself is `gpu/vcycle.ts`, shared with the implicit pressure solve.

## Adaptive mesh

`src/amr/`.

### Tree on the CPU, data on the GPU

The **tree** (`amr/tree.ts`) is small and lives on the CPU: blocks, levels, parents, children
and face neighbors, with at most one level of difference across a face. Whenever the mesh
changes it is uploaded as flat tables: per-block records, neighbor slots, and the lists of
blocks each pass is dispatched over.

The **data** lives in one 3D **texture atlas** per field. Each block of $`16^3`$ cells (with 2
ghost layers, so $`20^3`$ texels, padded to $`24`$ where a pass needs it) occupies a slot in the
atlas. Parents keep their slots, because gravity and restriction use them. The atlas
grows with the [memory budget](#gpu-memory-budget): in 3D without a magnetic field the desktop's
2.5 GB hold 2197 ($`13^3`$) blocks, and a server's GPU has held 42,875 ($`35^3`$) with a field
([headless.md](headless.md#largest-run-so-far)). When a re-mesh wants more blocks than the budget has,
the most strongly flagged blocks are refined first, and room for them is made by merging the
blocks least flagged (those closest to being merged anyway), as long as these are flagged under
0.8 of the block that needs the room (`EVICT_MARGIN`). If the initial mesh of a
self-gravitating run cannot fit a whole level, that level is left out (the status line says so)
rather than letting a refinement boundary cut through a star at an arbitrary place.

### A step on blocks

```
assemble   primitives for every block, ghosts included, straight from the conserved state
timestep   reduce the signal rate over leaf cells; set dt
predict    half-step states for leaf blocks and their first ghost layer
update     leaf cells only, with fluxes matched at refinement boundaries
[radiation] E and F moved with the update's mass fluxes
[pressure] implicit pressure: the source, V-cycles over the tree's levels, the correction
[gravity]  restrict density, relax every level in the same dispatches, field, second half kick
[radiation] N_r sweeps, each after assembling (E, F) with ghosts, then the commit
```

The two are not taken together. With either every block takes one timestep (per-block
timesteps are refused with implicit pressure and switched off with radiation).

### Ghost cells computed on load

Because a pass cannot write the `rgba32float` texture it reads, ghost layers cannot be copied
within the atlas. Shaderous does not fill them at all. The **assemble** pass
(`amr/assemble.wgsl`), which converts conserved to primitive variables, computes every texel of
a block, ghost or interior, from wherever its value lives:

| The texel lies… | Its value comes from |
|---|---|
| inside the block | the block itself |
| in a same-level neighbor | that neighbor's slot |
| beyond a physical boundary | the boundary image of an interior cell |
| over a finer neighbor | the average of the $`2^d`$ finer cells covering it |
| over a coarser neighbor | limited linear interpolation from the coarse block |

There is no separate exchange step, and no ghost cell is ever stale.

### Conservation at refinement boundaries without flux registers

Berger-Colella AMR, and the GPU codes that follow it, store the fluxes the fine side computes on
a coarse face and correct the coarse cell afterwards. In Shaderous the coarse cell instead
**recomputes the $`2^{d-1}`$ fine fluxes** that tile its face, from the same fine states and with
the same arithmetic as the fine cells, and sums them. Nothing is stored. The fluxes agree bit
for bit between blocks on the same level and to $`10^{-6}`$ across levels, and mass, momentum and
energy are conserved to round-off.

### Thread layout on blocks

Passes over a block and its ghost layers (18 or 20 texels across, not a multiple of 8) run as
flat rows of 64 threads per block (`inv_flat` in `amr/list.wgsl`). $`8\times8\times4`$ tiles had
left about half their threads idle there. In 2D the four $`z`$-layers of a workgroup take four
consecutive blocks. Together with predicting only leaves, this made a 2D Kelvin-Helmholtz step
(2048², 3 levels) 2.8 times faster and a 3D Sedov step 19% faster.

### Regridding

Every 8 steps (`REGRID_EVERY`) a pass reduces the refinement indicator per block into a
buffer with atomic max (`amr/flag.wgsl`), from primitives assembled afresh from the state as it
is. The CPU reads it back without blocking, adapts the tree, and one pass (`amr/regrid.wgsl`)
fills the new leaves into the other state texture by copying, prolonging or restricting. A
signal crosses at most about a third of a cell per step, and flagged blocks keep a buffer block
around them, so no feature can leave its refinement between checks.

With one timestep for all blocks the checks are **pipelined** (`AmrSim.pipelinedChecks`): a
check's re-mesh is applied at the next check, `REGRID_EVERY` steps after the state it measured,
and those steps run while its answer comes back. The run waits only if the answer is not back by
then; the re-mesh and the next check go in a submission of their own ahead of the steps that
follow, so that check's answer comes back while they run. A feature then has two check intervals
to stay inside its buffer block, some 5 of its 16 cells. Each re-mesh still lands at a fixed
step, whoever drives the run, so the run takes the same steps on the same meshes in the page,
through the API and in a recorded movie (issue 25); a run that reaches its end time
(`runToEnd`) applies the last check's re-mesh there. Waiting on each answer had cost a
6-level 2D Sedov run (a few hundred blocks) as much time as its steps: the readback takes 3 to
7 ms. Pipelined, the run took 37% less time, and a 3D Evrard collapse 30% less.

With per-block timesteps a check's re-mesh is applied before the next step, as a cycle of up to
32 substeps would carry a feature too far before a later one. The page's own loop queues a few steps behind
a check instead, as many as cover the readback: `amr/flag_hold.wgsl` decides on the GPU, right
after the check, whether `BlockTree.adapt` will change the mesh (from the leaves it could refine
and the parents it could merge, `BlockTree.adaptWatch`), and if so holds the clock (`Clock.hold`,
`hydro/clock.wgsl`), so those steps do nothing; the CPU makes the same decision from the
readback and takes their bookkeeping back. It does so only where a held step is an exact no-op
(no gravity, point masses, magnetic field, radiation, implicit pressure, species or burning) and
`adapt` reads indicators only through its thresholds (no obstacles, no refinement zones);
elsewhere the page waits too. Steps a movie's frame time holds are taken back the same way
(`AmrSim.held`), and so are those the page's own loop queues while the clock waits at a
checkpoint for the page to write it (issue 27): near a checkpoint, as the last readout tells
(`heldNear` in `ui/app.ts`), the loop steps as the API does, reading each batch's clock before
the next and leaving a check due at a batch's end for the next. The poll of how much work per-block timesteps save comes with a check, every
four cycles, and its answer is taken up at the next poll. When a
preset needs every block above a density at the finest level (the white dwarfs), that is
applied during the first construction too.

### Gravity on blocks

`amr/gravity.ts`, `amr/gravity/*.wgsl`. Every block, parents included, holds $`\Phi`$. A cycle
restricts the density upward, fills each level's ghosts from its neighbors or by interpolation
from the level above, and runs a multigrid V-cycle *inside* each block (16, 8, 4, 2, 1 cells).
Each step solves the levels in turn, each against its coarser level's finished potential. With
`physics.levelsInOrder` off all levels relax in the same dispatches (numerics.md section 13), and
a gate pass (`gate.wgsl`) skips later cycles once the residual stops falling. Prolongation reads the patch
of coarse cells a workgroup needs into workgroup memory once, and ghost fills launch threads
only for face ghosts. These two changes cut a 3D Evrard step from 3.88 to 3.55 ms of GPU time,
with identical results.

Relaxing every level against the boundary values its coarser level had a step before is a lag,
and a body moving across the mesh feels its own pull from where it was: a drag on its momentum.
A converged potential differenced across refinement boundaries pushes such a body too, a third
as much the other way. Neither is zero as the net force of an isolated body's gravity on itself
is, and in a frame turning with a binary the drag sent the center of mass off the axis on an
outward spiral. With isolated boundaries (3D Cartesian) a reduction (`amr/self_force.wgsl`)
therefore sums $`\rho\,\mathbf{g}`$ over the leaves of each step's field, a one-thread pass
(`amr/gravity/self_force.wgsl`) turns it into a uniform acceleration $`\mathbf{a}`$, and the
next field pass subtracts $`\mathbf{a}`$ from the field and adds $`\mathbf{a}\cdot\mathbf{x}`$ to
the potential it stores (`amr/gravity/fix_on.wgsl`). Not along a plane of mirror symmetry,
where the image's pull is real. A 0.6 $`M_\odot`$ white dwarf moving at 182 km/s lost 1.8% of
its momentum in 27 s before and 0.02% after; the step costs no measurable time more.

The net torque about the center of mass is taken off too. The same reduction sums
$`\rho\,\mathbf{x}\times\mathbf{g}`$ and the second moments of the mass, the torque over the inertia
tensor is an angular acceleration $`\boldsymbol\alpha`$, and the next field pass subtracts
$`\boldsymbol\alpha\times(\mathbf{x}-\mathbf{x}_c)`$, the acceleration of a rigid turn. That has a curl and
so no potential: it is in the kicks alone. With mirror symmetry only the torque about an axis that
every mirror is normal to is taken off, and with particles of mass none is. In a double white dwarf
(4096³ finest, 7 levels) the torque was 1e-4 of the stars' pull times their separation after 90 orbits,
two thirds of it from the refinement boundaries and the rest the lag's. It put in three times the
angular momentum that the gas leaving the box took away, and the orbit widened. With it taken off (it was 2.7e-5 a unit of time), the angular momentum of
that run still fell more slowly than gas carried it away, by some 1e-6 a unit of time of 4e-6 to 8e-6. Most of
that came from the Coriolis force, which acted on a cell's own momentum while mass moves by the faces' fluxes:
it added 1.2e-6 to 1.9e-6. The force now comes from the fluxes ([numerics.md](numerics.md), section 22), and its
error there is 0.02e-6 or less. Runs of two units of time from three checkpoints gained 1.5e-6 to 1.9e-6
a unit of time with the old force and -0.05e-6 to 0.3e-6 with the new one, outflow and gravity's torque
taken out. That torque, as applied, still wanders by 1e-6 to 3e-6 over a unit of time or two, and its mean over many orbits
with the new force was not measured. The difference between the fluxes of y momentum
along x and of x momentum along y took off 0.3e-6 to 0.6e-6 with the old force. Test
`amr-gravity-torque`.

## Per-block timesteps on the GPU

Per-block timesteps ([numerics.md](numerics.md#18-local-per-block-timesteps)) are scheduled
entirely on the GPU:

1. `bins_init.wgsl` gives each block a bin from its own signal speed.
2. `bins_relax.wgsl` runs relaxation sweeps that enforce the neighbor rules.
3. `bins_lists.wgsl` / `bins_args.wgsl` build, for each substep, the list of blocks that start
   or finish a step and write **indirect dispatch arguments**. The CPU encodes the same command
   sequence every cycle without knowing how many blocks each pass covers.
4. `bins_on.wgsl` gives the update the bin logic: a slower block takes a faster neighbor's
   fluxes, recomputed, at the start and midpoint of its own step. `mid_on.wgsl` lets a faster
   block read a neighbor that is part way through a longer step from that neighbor's stored
   half-step prediction. `*_off.wgsl` stubs compile all of this out when the feature is off.

Every few cycles (`BIN_POLL_CYCLES = 4`) the share of block updates actually made is read
back. Above 80% (65% with a gravity field) the run pauses local timesteps for 192 steps, and
longer each time the answer is the same, up to 1536.

## Rendering

`src/render/`. The renderer runs on the same `GPUDevice` and reads the simulation textures
directly. Nothing is copied to the CPU.

- **Field extraction** (`field.wgsl`, `field_value.wgsl`) computes the displayed quantity per
  cell into a texture. The quantities are density, temperature, pressure, scalar, speed and
  velocity components, Mach number, entropy $`p/\rho^\gamma`$, net heating, vorticity,
  divergence, $`|\nabla\rho|/\rho`$, potential, kinetic energy density, Jeans length in cells,
  timestep limit, mass fraction of each species, and refinement level, with others where the physics has them: a
  magnetic field's strength and plasma beta, the radiation's energy, the Lorentz factor, a
  metric's lapse, a wavefunction's phase. The color range follows
  the field, ignoring the most extreme 0.5% of cells for derived fields.
- **Ray-marcher** (`raymarch.wgsl`): front-to-back emission-absorption through the unit box with
  a 1D transfer function and a dithered start to hide banding. What it marches through comes
  from a slot:
  - On a uniform grid (and a 2D mesh), a display volume of at most $`256^3`$, sampled at a
    fixed step (`volume_uniform.wgsl`).
  - On a 3D adaptive mesh, the leaf blocks at their own resolution (`volume_atlas.wgsl`). The
    display pass's `atlas` entry (`amr/field.wgsl`) writes each leaf block's display values into
    an atlas laid out like the state's. Each block gets one ring of border cells holding the leaf
    there, at any level, so hardware trilinear filtering is continuous across blocks.
  - A sample finds its leaf through the leaf index and the block table. The ray then moves on by
    two thirds of that cell, so fine regions are sampled finely and the coarse rest cheaply.
  - The atlas costs 8 bytes per atlas texel: about 140 MB at the default block budget, the same
    as the $`256^3`$ volume it replaces. A volume at the finest resolution would be 1 GiB at
    $`512^3`$.
  - The color range comes from the same pass, each cell counted as the number of finest cells
    it covers.
- **Globe** (`globe.wgsl`): a run on a globe (`src/sphere/`) seen as one. Each pixel's ray meets the
  sphere, and the cell there is found by the halving that made the grid. After each batch a pass
  resamples the cells onto a map of longitude and latitude (those of the even grid, where the cells crowd
  around a place: `globe_map_place` in `sphere/find.wgsl` converts), which the slice view, the query tool
  and the color range read as any 2D run.
- **From space** (`earth.wgsl`): a planet with the Earth's land, or with water in its air, in its own colors. The first
  time it is shown, `src/render/earth_ground.ts` fetches the maps of the land and sea floor (`src/sphere/earth_map.ts`, 3.6 MB,
  made by `tools/earth_map.py`) and makes textures of them, and `src/sphere/sky.ts` compiles its passes. On each frame that is shown
  those give the humidity and rain of every column on the map of longitude and latitude, which the shader draws clouds from.
  Until all of that has come the globe shows its field; a screenshot or movie waits for it (`Renderer.viewReady`).
- **Atmosphere** (`air_volume.wgsl`): a globe's air in many layers seen in depth. On each frame it is
  shown, `src/sphere/air_volume.ts` takes the field at 40 even heights over every cell, then onto a
  texture of longitude, latitude and height, and records its range for the colors. Rays are marched
  through the shell of air, stretched in height, down to the ground or out past the edge. The texture
  is made when the view is first opened.
- **Slice** (`slice.wgsl`): an axis-aligned slice with zoom up to 1024× (65,536× in 1D) and a color bar.
- **Lines** (`lines.wgsl`): block outlines of the adaptive mesh and tool guides over the volume
  view.
- **Picking** (`pick.wgsl`): the query tool reads one cell's state (and its block, level and
  indicator) through a tiny readback. Its depth pick marches a ray through the same volume slot
  as the ray-marcher.
- **Brushes** (`edit/brush*.wgsl`, `amr/brush.wgsl`) write mass, velocity, heat, obstacles,
  sources and stars straight into the state textures. The field brushes (`edit/field_brush*.wgsl`,
  `amr/field_brush.wgsl`) change the face field through a vector potential (strength) or the
  induction equation (pull), then the total energy by the field's change (numerics.md section
  21).

## Frame loop and pacing

`ui/app.ts`. Each frame encodes $`N`$ steps and a render pass into command buffers. $`N`$ adapts to
how long the GPU takes. The loop measures completed work with `queue.onSubmittedWorkDone()`.
Firefox reports finished GPU work only about every 100 ms, so there the loop instead submits a
frame every display refresh up to a small backlog and steers by the backlog. Results agree
across browsers to round-off. Axis-permuted runs are bit-identical in Chrome and differ in the
last bit in Firefox.

## GPU memory budget

`gpu/memory.ts`. No browser reports how much video memory there is. A desktop GPU raises an
out-of-memory error, which the adaptive mesh answers with a smaller atlas. iOS does not: memory
is shared, and the system kills the page before WebGPU reports anything. Shaderous therefore
guesses a budget (2.5 GB for a discrete desktop GPU, 2 GB for shared memory, 1 GB on phones),
lets the user override it in the Performance panel, and writes a note to `localStorage` before
each large allocation. If a note is still there when the page loads, the page died holding that
much, and the automatic budget drops below it for good. A run that is replaced is torn down
before the next one allocates, so memory never spikes during a rebuild.

The adaptive mesh sizes its atlas from the budget and its bytes per block
(`AmrSim.blockBytesFor`): the state, primitive, predictor and gravity textures, a magnetic
field's textures and flux register, and species' four atlas textures per group of four, their
composition moments and face mass fluxes. For the 13 network species those are more than the
rest of a block together; left out, a white dwarf with burning asked Firefox for twice its
budget, which Firefox refuses where Chrome lets it spill into shared memory. Resource errors are
checked once everything is made, before the initial conditions are set up, so an atlas the GPU
cannot make is retried smaller within seconds.

## Setups: one document, compiled

Every setting of a simulation is a field of one JSON document, a `SetupSpec`
(`setup/spec.ts`; [setups.md](setups.md) describes the format). The presets are 196 such files
in `src/presets/`, and a setup made in the Setup dialog is the same kind of file. A document
holds numbers and names and no code, so one from a stranger is safe to open; `setup/codec.ts`
reads it as untrusted input.

`compileSetup` (`setup/compile.ts`) turns a document into what the solvers have always taken:
a `Problem` (its `init`, `masses`, `settle` and `mhd` functions close over the document) and
the overrides of a `SimConfig`. Nothing downstream knows about documents: the solvers, the
mesh, settling, the renderer and the diagnostics see a `Problem`. The compiler is free of the
DOM and deterministic, so the page, the workers that build an adaptive run's initial state
(`amr/init_worker.ts`, which gets the document and compiles it again) and Node get the same run
from the same document. The initial state is painted in layers: a whole-box flow or the
background, then disks, then stars, then regions, obstacles and inflows in the order of the
parts. What shapes cannot say is a `flow`: a named function of this build with parameters
(`setup/parts/flows/`), so a file never carries a formula.

The option table (`setup/options.ts`) lists every option once: its place in the document, its
control and range, what changing it costs a running simulation (`live`, `shaders` or
`restart`), its key in a link, and the rules that say what it requires and excludes. The
dialog's forms, the greying of options that cannot be combined (with the reason as the
tooltip), the reader's ranges, the link codec and the scripting interface's `controls()` are
all read from it.

A run stands for a document: `runningSpec` (`setup/running.ts`) is the one its problem was
compiled from, with its grid, its parameter values and every setting changed since.
`changeBetween` compares two documents and says what getting from one to the other takes. The
dialog edits a copy and hands it back; the page (`applySpec` in `ui/app.ts`) then does the
least that is needed: a uniform write, a rebuild of the shaders, or a fresh start. The side
bar keeps what concerns choosing and watching a run, and shows a setup's featured options from
the same table.

### One table, read everywhere

What a setup, the view or a call of the scripting API accepts is written once, and every place
that repeats it is made from that place:

- A list of choices (`RIEMANN_KINDS`, `GRAVITY_MODES`, `STAR_TYPES`, ...) is a constant array
  from which its type is made. The option table's menus must name exactly its list, and the
  document codec takes its choices from the option table.
- The view's settings are a table, `src/render/view_options.ts`: key, link key, type, limits
  and a line of documentation. The link codec loops over it and `shaderous.view()` reads its
  keys from it. The renderer's `ViewState` must match it or the build stops.
- The scripting API's methods are a table, `src/ui/api_schema.ts`: what each does and its
  arguments as JSON Schema.
- The MCP server's tools are a table, `src/ui/mcp_schema.ts`: the API method each wraps, the
  arguments it passes on (described as the API describes them) and what it adds of its own.
- The command-line runner's flags are a table, `tools/headless/flags.mjs`, which makes its
  parser's options and its help.

The headless tools cannot import the page's TypeScript, so `npm run gen` writes what they need
to files that are committed:

- `tools/headless/schema.json`: link keys, view settings, variables, choices, API methods and
  the finished definitions of the MCP tools. The server serves those definitions as they are
  and holds only what each tool does when called.
- The tables of the docs that restate one of these tables, between `<!-- gen:NAME -->`
  markers: the link keys and view settings of [api.md](api.md); every key of a setup document,
  every part's fields and every flow's parameters in [setups.md](setups.md); the runner's
  options and the MCP tools in [headless.md](headless.md); and the lists of keys, tools and
  flags in the agent skill (`.claude/skills/shaderous-sim/SKILL.md`).
- `public/shaderous-setup.schema.json`, the format of a setup document as JSON Schema.

The generator is the unit test `tests/unit/generated.test.ts` run with a flag: run plainly, as
`npm test` does, it fails when a generated file is out of date. After changing one of the
tables above, run `npm run gen` and commit what it changes. A new generated block is a
function in `src/schema/docs.ts` and a pair of markers where it should appear.

The presets were hand-written TypeScript objects until November 2026. Every preset file was
held bit for bit to the object it replaced before those objects were retired.

## Input, output and links

- **Snapshots** (`io/athdf.ts`) are HDF5 files in the Athena++ `.athdf` layout: primitive
  variables block by block, with levels and logical locations. [yt](https://yt-project.org/)
  opens them directly (`yt.load("file.athdf")`). Files written by Shaderous carry a JSON
  `Shaderous` attribute with the run's settings, time, step count and point masses, so importing
  one continues the same run on the same mesh. Species are written as variables named after
  them (`he4`, `c12`). A file from another code is sampled onto the nearest available
  resolution.
- **Viewing a checkpoint too large to run** (`io/view.ts`, `io/view_worker.ts`).
  The file is opened in a worker through Emscripten's WORKERFS, which reads the `File` in place, and read 1024 blocks at a time (`openAthdf`'s ranged reads). Blocks
  finer than the level that fits the budget are merged into their ancestors as they are read
  (`readForView`), and the merged snapshot is loaded like any restart by an `AmrSim` with
  `viewOnly`: every atlas only the step uses (the second parity, the predictor, gravity, a
  field's compensation, half-step, assembly and impulse textures) is one texel, so the bind
  groups stay valid while it never steps. The atlas is sized to the merged tree exactly
  (`amrBudget`). Merged blocks are handed on as soon as the last of the file's blocks inside
  them is read (`streamForView`), so only the blocks still being filled are held. A uniform
  grid's file is read as blocks of 16 at one level below a coarser root (`blocksOfUniform`), so
  merging downsamples it.
- **Holding one field** (`viewBaked`): not even the state is kept. A second atlas of slots of
  16^3 cells without ghosts (rg32float: the field shown and the density) is filled on the GPU by
  `amr/field.wgsl`'s `bake` entry from batches of the file's primitives, and the display passes,
  compiled with the override `BAKED`, read it in `leaf_value` in place of the state, so the
  volume, slice and projection views and the automatic color range work unchanged. Another field
  is baked by reading the file again; the reader's worker keeps it open. Field lines need the
  face field (`viewFaces`), loaded with the bake, and sample the baked density
  (`amr/bsample.wgsl`).
- **Checkpoints** (`io/checkpoints.ts`) write the same file every $`\Delta t`$. In Chrome and Edge
  they go to a folder chosen once through the File System Access API; other browsers download
  them. The cell data is gzip-compressed at level 1. Uncompressed, a state is 24 bytes per cell (about 400 MB at
  $`256^3`$); compressed files measured 8% (an early Sedov blast) to 86% (tidal debris) of that.
- **Links** (`ui/link.ts`): the address bar holds the preset, dimension, resolution, refinement
  and *only what differs from the preset's defaults*, for example
  `?problem=tidal-disruption&dim=3&n=256&amr=3&p.beta=2&mode=slice`. Anything unrecognized or out
  of range in a link is ignored rather than trusted.
- **Snapshots in memory** (`io/capture.ts`) save a running simulation and start runs from it; Reset returns to the loaded state.
- **Session logs** (`ui/session.ts`) record what was done to a run as it ran: what the tools
  and settings changed (as it reached the simulation, not the pointer's path), the changes of
  the clock's stop, and the adaptive mesh's re-meshes as the steps the tree took (each block
  refined or merged, in order: `BlockTree.lastSteps`, about a hundred bytes a re-mesh). Each entry is stamped with the step it was applied at, from a copy of the GPU clock
  submitted at the moment it is applied. `replay()` (ui/api.ts) loads the setup, steps to each
  entry and applies it, with the mesh's own refinement checks off. The logged re-meshes
  are applied in place of the checks' answers (`BlockTree.replayAdapt`), which gives the same mesh slot
  for slot and makes the run repeat to the
  bit. The page saves the log (Save session log), and the API and the MCP server read and
  replay it.

## Testing

- **Unit tests** (`npm test`, Vitest in Node): the preprocessor, the equations of state against
  their float64 mirrors and analytic limits, white dwarf structure and the collision orbit, the
  exact Riemann solver, the float64 reference scheme, the AMR tree, links, units and checkpoints.
- **GPU tests** (`npm run test:gpu`): Playwright drives an installed Chrome (or Edge with
  `PW_CHANNEL=msedge`) through the 427-test validation suite on the real GPU. Each test closes
  its page, bounded to 30 s, before its result is judged, and a global timeout (180 minutes,
  `PW_GLOBAL_TIMEOUT`) runs in the runner process, so a failed test cannot hold the suite. The
  specs take `test` from `tests/gpu/fixtures.ts`, whose browser fixture closes Chrome through
  `tools/headless/close.mjs` (as the headless session does): on macOS Chrome's crash handler can
  outlive Chrome while holding the pipe that Playwright's `Browser.close` waits on, and every
  full run then passed its tests and never exited.
- **In the browser**: [validate.html](https://guillochon.github.io/shaderous/validate.html) runs
  the same suite on the visitor's GPU, with each test's pass criterion next to its result.
- **Float64 mirrors**: every WGSL equation of state and cooling function has a TypeScript
  twin, and `src/reference/hydro.ts` implements the whole hydro scheme in double precision.
  This separates shader bugs from limits of the scheme.

## Performance notes

- Where memory bandwidth is scarce (the GPU of the measurement above) the flux update is bound
  by texture fetches, not arithmetic. This is why the uniform grid stores no primitives by
  default and why a slope-storage pass was never added. On an A100 it is bound by arithmetic,
  which is what stored primitives and the Koren limiter's early return in smooth cells address.
- Textures beat storage buffers for the stencil by about 1.4×.
- Nearly all of the update's cost is face work (reconstruction and Riemann solves), which the
  gather form does twice per face. On the uniform grid the update therefore computes each face
  of its workgroup's box once, into workgroup memory, and each cell reads its six
  (`hydro/tile.wgsl`); faces on the box's edge are computed again by the neighboring workgroup,
  so no flux leaves the pass. On an Apple M4 Pro in Chrome this made the largest uniform grids
  1.3 to 1.5 times faster (256^3 and 2048^2; adaptive meshes use their own update). Caching the
  stencil's cell states in workgroup memory instead was slower than the texture loads it
  replaced, and the shape of the workgroup made no difference within a few percent.
- Bit-identical faces cannot rest on two copies of the same arithmetic. WGSL allows a compiler
  to fuse and reassociate floating-point operations (WGSL 15.7.5), and Dawn compiles Metal
  shaders in relaxed math mode: on an Apple M4 Pro the gather's two call sites for a face (a
  cell's lower face and its neighbor's upper face) disagreed in the last bit on thousands of
  faces, and the flux checks of the validation suite failed. The tiled update instead computes
  every shared face with the same code in one compiled pipeline, and every face agrees. The
  predictor is one pipeline for the same reason. Symmetry needs more: a mirror image swaps the
  two sides of a face, so a sum that weighs the sides (HLL's $`s_R F_L - s_L F_R`$, a cell's
  difference across its faces) must not be fused or regrouped, and each side's arithmetic must
  be the same instructions. The relativistic predictor and HLLE solver form both sides from one
  call site in a loop the compiler keeps, and pass those sums' terms through `opaque()`; the
  update's net inflow passes each axis's difference through it. Without them, from Chrome 159
  on, the relativistic 2D blast lost its mirror symmetry by $`5\times10^{-5}`$ of its density.
- Viscosity makes the flux update 1.6× (2D) to 1.8× (3D) as long, because of the extra diagonal
  loads. Conduction alone is not measurable.
- Throughput (cell updates per second) on named GPUs is in the paper, from
  [performance-baseline.md](../paper/research/performance-baseline.md) and
  [performance-unity.md](../paper/research/performance-unity.md).

## Limitations and lessons that carry over

Shaderous runs on one GPU, inside the memory the browser grants. Its radiation transport (gray,
M1: [numerics.md](numerics.md#24-radiation-transport)) and its implicit pressure take one
timestep for all blocks, and its diffusion is explicit. Single precision is enough for the shipped
problems. Round-off is biased, though, when a uniform background sits exactly on a power of two
(see `setup/parts/flows/advection.ts`), and long integrations accumulate errors that double precision
would not.

The main choices came from WebGPU's restrictions, but they do not depend on it.
Gathering fluxes and recomputing them across refinement and time-bin boundaries trades extra
arithmetic for less storage and memory traffic, which suits any processor limited by memory
bandwidth. Computing ghost cells on load removes a synchronization step from every AMR cycle.
Keeping the timestep and scheduling on the GPU, with indirect dispatch, removes every
CPU round trip from the step.
