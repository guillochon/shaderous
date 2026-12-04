# Plan: groups of sinks and sources, and particles that move with the gas

Status: not started. Written 2026-12-03. Revised the same day with the user's answers: Spread is
the radius of the circle (a ball in 3D), each member gets the tool's full Flux and Mass, and Move
w/ gas applies the full force a fluid parcel feels there (2.1).

Two additions to the sink and source tools (`src/ui/app.ts`, the tool panel built around
`toolParams` and placed by `placeMass` / `placeSource`):

1. **Count, Spread, Random**: one click places a group of sinks or sources. A Count of 1 (the
   default and the minimum) works as the tools do now.
2. **Move w/ gas**: a sink or source that is not Fixed also feels the gas pushing on it, besides
   the gravity it feels now. The query tool's pinned tracer gets the same option.

## 1. Count, Spread and Random

### 1.1 Controls

- **Count**, an integer slider in the sink and source tools' panel (`tp-count-row`). It runs from
  1 to the most the run can still take (1.3). At 1, Spread and Random are hidden.
- **Spread**, shown when Count > 1 (`tp-spread-row`): the radius of the circle the group is
  placed in, as a share of the box, as Size is.
  - The readout uses Size's units (`toolReadout`'s `size` case: a length in physical units,
    otherwise a percentage of the box).
  - The slider is **logarithmic**, unlike Size's linear one, so it can reach from a few cells to
    most of the box. Use the `massPos`/`massAt` pattern, from 1 cell to 0.5 of the box.
  - `ToolSlider` gains `'spread'`, and `logSlider` covers it.
  - Spread is the radius of the region the group fills (decided). The mean spacing follows from
    Count; the tooltip says roughly what it is.
- **Random**, a toggle button shown when Count > 1 (`tool-random`, like `tool-fixed`).
  - **On:** the Count centres are drawn uniformly in the disk (2D), the ball (3D) or the span
    (1D) of radius Spread around the click point.
  - **Off:** they sit on a regular grid clipped to that circle (1.2).
- Each tool (sink and source) keeps its own Count, Spread and Random in `toolParams`, as each now
  keeps its own Fixed.

### 1.2 Regular layout

A square (2D) or cubic (3D) lattice with spacing h, centred on the click point and clipped to
the disk (2D) or ball (3D).
- Pick h by bisection, so that exactly Count lattice points fall inside the circle. Where no h
  gives exactly Count, take the h that gives the nearest count at or above it, and drop the
  points farthest from the centre.
- 1D: Count evenly spaced points across the span.
- In 3D the group fills a ball (decided), centred on the 3D point `locate` gives for the click.
  Align the lattice with the box's axes, not the view, so the same click from another angle
  places the same group.
- Random draws come from a seeded generator, but the session log records the **positions
  placed** (1.4), not the seed, so a replay doesn't depend on the generator.

### 1.3 Limits

- The run holds `MAX_MASSES` = 32 point masses in all (`src/sim.ts`; the light-pull buffer `LP`
  is `array<vec4<f32>, 32>`). Sinks and moving sources each take one.
- `MAX_SOURCES` = 8. Today the oldest source is dropped when a ninth is placed.
- A group must not quietly evict earlier placements:
  - Count's maximum is what is free: for sinks, `MAX_MASSES` − masses in the run; for sources,
    the same, and also `MAX_SOURCES` − sources.
  - A click that wouldn't fit places nothing and sets the notice.
- Stage C raises `MAX_SOURCES`, probably to 32.
  - Each source is a loop iteration per cell in the hydro update, so measure the update's cost
    at 8, 16 and 32 sources on the 256³ uniform grid and on blocks before choosing.
  - The sources' uniform/storage buffer and `SourceSpec` packing must grow with it.
- Larger groups (hundreds of sinks) would need sinks as light particles. Those are already
  `PF_SINK` stars from the gas (3.8 of `plans/hybrid-particles.md`). That is out of scope here,
  but the Count control shouldn't rule it out.

### 1.4 Placing, the session log and the API

- `placeMass` and `placeSource` take one position. Add `placeGroup(kind, centre, vel, q)`: it
  computes the positions (1.2) and calls the existing function for each, at the shared drag
  velocity.
- Each member gets the tool's full Flux and, for a sink with mass, its full Mass (decided). Count
  members take or feed Count times as much, and weigh Count times as much. The Flux and Mass
  tooltips say "each".
- Session log (`src/ui/session.ts`): one `place` action per member, as now, so replay and
  `removePlaced` need no change.
  - Check that a group placed in one click is one undo step, if the tools have undo. Otherwise
    nothing changes.
- **API** (`app.tool('sink' | 'source', opts)`, `src/ui/api_schema.ts`, `src/ui/mcp_schema.ts`):
  - Add `count`, `spread`, `random`, with the same defaults and limits.
  - Add `seed` for random layouts, so an API call is reproducible.
  - Regenerate `docs/api.md` and the schema if they are generated (check `npm test`'s
    generated-file checks).

### 1.5 Preview

The brush preview (`drawBrush`) now draws one circle of radius Size. With Count > 1 it draws:
- the **spread circle**, dashed, radius Spread. In 3D this is the ball's outline as seen;
- **each member's Size circle**, at the positions the click would place. In 3D these are
  projected onto the screen, so members in front of and behind one another overlap. Draw members
  nearer the viewer more strongly if that reads better.
  - For Random, draw a fresh random layout per pointer move? That flickers. Instead draw one
    layout from a seed held until the click; the click places that same layout, then draws a new
    seed.
- The drag path preview (the path a moving sink or source would take) stays one path, from the
  centre.

## 2. Move with the gas

### 2.1 What it means

A sink or source that is not Fixed should feel the full force a tracer particle would feel in
that flow (decided): the acceleration of the gas parcel it sits in, on top of the gravity it
already feels.
- **The force:** every non-gravitational acceleration the gas there has, per unit mass:
  `a_fluid = −∇p / ρ` plus, where the run has them, the magnetic force `(J × B) / ρ`, viscosity
  and any other body forces the hydro update applies to the gas (rotating-frame terms, the
  pull tool, the wind tunnel's driving). Gravity isn't added again; the kick already applies it.
  A member with this on therefore accelerates exactly as the gas parcel around it does.
- **No drag.** A member keeps any velocity of its own that differs from the gas's (the velocity a
  mouse drag gave it at placement) and changes it by the same acceleration as the gas. Placed at rest in
  gas at rest in balance, it stays at rest. Placed in a flow, it is carried as a parcel launched
  at that velocity would be.
- **The same for every member,** with or without a mass: a sink with mass doesn't push back on
  the gas through this force (the gas's own force doesn't change). Its gravity still pulls on
  the gas as it does now.
- **The cleanest way to get every term:** the update's own per-cell momentum change, divided by
  the density and minus its gravity term, read at the particle's position. If the passes don't
  give that in one place, sum ∇p and the Lorentz force in the gather (2.2) and list the terms
  left out.
- No new slider.

### 2.2 Where it goes

- **Heavy masses** (sinks; moving sources' massless carriers), in `src/gravity/bh_kick.wgsl`:
  - The kick adds `dt × a_fluid` for masses with a new flag, `mass_with_gas(b)`, packed beside
    `fixed` / `onOrbit` / `massless` in the masses' flag word.
  - Never on a fixed mass. Allowed with `onOrbit`? No: on-orbit means the gas doesn't move it.
    Refuse the combination.
  - It needs the gas's non-gravitational acceleration (2.1) at each mass's position.
    - The light particles already gather the gas (`particles/gather_uniform.wgsl`,
      `gather_blocks.wgsl`). Add a small gather for the heavy masses: one thread per mass, CIC
      over its cells, written to a per-mass vec4 beside `LP`.
    - On blocks, reuse the block lookup the light gather uses.
    - Rule from memory: no run-time-indexed function-scope arrays in WGSL.
- **Light particles** (the query tool's pinned tracer, and any tool particle on the mesh), in
  `particles/kick.wgsl`: a new flag `PF_WITH_GAS` (64; check it's free beside `PF_STAR` = 32)
  applies the same acceleration, read through the gather it already does.
- `PointMass` (`src/problems/types.ts`) gains `withGas?: boolean`. It is saved in snapshots and
  restarts, and read back in `Diagnostics['masses']`.
- The acceleration is the gas's own, which the run's timestep already resolves, so the timestep
  doesn't need to change.

### 2.3 UI

- Sink and source tools: a **Move w/ gas** toggle (`tool-with-gas`) shown when Fixed is off, set
  per tool like Fixed.
  - A placed moving source's carrier gets the flag.
  - The tool tooltips, and the Fixed tooltip ("Off: it moves as gravity takes it"), mention it.
- Query tool: the pinned readout's Fixed checkbox (`cell-fixed`, `#cell-fixed-row`) gains a
  sibling **Move w/ gas**, shown when Fixed is unchecked and the pin can be fixed (the same
  `canFix` rule).
  - Setting it calls `sim.setTracerWithGas(index, on)` or
    `particles.setToolWithGas(slot, on)`, as Fixed does.
  - It is logged as `{ kind: 'withGas', ... }` (and `tracerWithGas`) in the session.
  - A tracer pinned by a click could default to Move w/ gas on: that is what a tracer usually
    means. Decide with the user; the default stays off until then.
- API: `withGas` on the sink and source tools and on the query tool's pin.

## 3. Stages

A. **Count and layout, sinks only.**
   - Count, Spread (log), Random; the regular and random layouts; the preview; `placeGroup`.
   - Unit tests for the layout:
     - exactly Count points, all within Spread;
     - the regular grid is symmetric;
     - the seeded random layout is reproducible.
   - API options.
B. **Sources too**, with the limits of 1.3 enforced and the eviction rule changed.
C. **More sources.** Measure the hydro update with 8, 16 and 32 sources; raise `MAX_SOURCES` if
   the cost is acceptable; update the buffer packing.
D. **Move w/ gas for heavy masses.**
   - The flag, the gather, the gas-force kick and the tool toggle.
   - GPU tests:
     - placed at rest in a hydrostatic atmosphere, it stays put (pressure balances gravity);
       without Move w/ gas, it falls;
     - with Fixed it stays put;
     - placed on a circular orbit in a pressure-supported disk, it orbits at the gas's speed,
       not the Keplerian one;
     - released at the gas's speed in a Sod tube, it tracks the contact, to within a cell or
       two;
     - with a magnetic field: placed in a magnetically supported layer, it stays put.
E. **Move w/ gas for light particles and the query pin.**
   - `PF_WITH_GAS` in `kick.wgsl`, the query popup's checkbox, session actions, API.
   - A GPU test that a pinned tracer with the option follows the gas of the Sod tube's contact.
F. **Docs**: `docs/numerics.md` (the force and which terms it includes), `docs/api.md`, and the
   tool tooltips.

## 4. Open questions

- Should a tracer pinned by the query tool move with the gas by default? Off until decided.
