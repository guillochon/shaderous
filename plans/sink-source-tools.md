# Plan: groups of sinks and sources, and particles that move with the gas

Status: not started. Written 2026-12-03.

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
  - The user said "the average distance between particles". As specified it is the circle's
    radius; the mean spacing then follows from Count. If the slider should set the spacing
    instead, the circle's radius would be spacing × √Count (2D) or ∛Count (3D). Decide this
    before stage A.
- **Random**, a toggle button shown when Count > 1 (`tool-random`, like `tool-fixed`).
  - **On:** the Count centres are drawn uniformly in the disk (2D), the ball (3D) or the span
    (1D) of radius Spread around the click.
  - **Off:** they sit on a regular grid clipped to that circle (1.2).
- Each tool (sink and source) keeps its own Count, Spread and Random in `toolParams`, as each now
  keeps its own Fixed.

### 1.2 Regular layout

A square (2D) or cubic (3D) lattice with spacing h, centred on the click and clipped to the
circle.
- Pick h by bisection, so that exactly Count lattice points fall inside the circle. Where no h
  gives exactly Count, take the h that gives the nearest count at or above it, and drop the
  points farthest from the centre.
- 1D: Count evenly spaced points across the span.
- In the 3D view, the circle lies in the plane facing the viewer through the click point (as
  `strokeAim` already uses `at.right` / `at.up`). Lay the grid out in that plane's axes, so the
  preview matches what is placed.
  - Open question: whether 3D wants a ball rather than a flat disk. The preview can only show a
    disk, so start with the disk.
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
- Each member's flux is the tool's flux, unchanged: Count members take or feed Count times as
  much.
  - Alternatively, the flux could be split between members. Splitting would make Count a pure
    layout change. Not splitting is simpler to explain, and Flux's readout already says "per
    sink". Pick one and say so in the Flux tooltip.
- A sink with mass: each member gets the tool's Mass (not Mass / Count), for the same reason.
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
- the **spread circle**, dashed, radius Spread;
- **each member's Size circle**, at the positions the click would place.
  - For Random, draw a fresh random layout per pointer move? That flickers. Instead draw one
    layout from a seed held until the click; the click places that same layout, then draws a new
    seed.
- The drag path preview (the path a moving sink or source would take) stays one path, from the
  centre.

## 2. Move with the gas

### 2.1 What it means

The user asked that a sink or source that is not Fixed "feel forces applied by the fluid", on
top of the gravity it feels now. A point particle in a gas feels:
- **drag** toward the local gas velocity, `(u_gas − v) / t_s`, with stopping time t_s;
- the **pressure-gradient** (buoyancy) force, `−∇p / ρ_p`. For a particle as dense as the gas,
  that is the gas's own pressure acceleration.

Proposal:
- Drag with a stopping time set by the particle's Size: t_s = Size / c_s,local, the time sound
  takes to cross it. That makes a small particle in hot gas follow the flow closely and a large
  one lag.
  - A fixed t_s in units of the local cell-crossing time is the simpler alternative.
- Add the pressure term for massless particles, so that with t_s → 0 a particle is a tracer.
  - Open question: should a sink with mass feel buoyancy? Not at first; drag only.
- No new slider at first. If the coupling needs tuning, add a "Drag" slider (t_s as a multiple
  of the default, logarithmic) in a later stage.

### 2.2 Where it goes

- **Heavy masses** (sinks; moving sources' massless carriers), in `src/gravity/bh_kick.wgsl`:
  - The kick adds `dt × a_fluid` for masses with a new flag, `mass_with_gas(b)`, packed beside
    `fixed` / `onOrbit` / `massless` in the masses' flag word.
  - Never on a fixed mass. Allowed with `onOrbit`? No: on-orbit means the gas doesn't move it.
    Refuse the combination.
  - It needs the gas velocity, sound speed and pressure gradient at each mass's position.
    - The light particles already gather the gas (`particles/gather_uniform.wgsl`,
      `gather_blocks.wgsl`). Add a small gather for the heavy masses: one thread per mass, CIC
      over its cells, written to a per-mass vec4 beside `LP`.
    - On blocks, reuse the block lookup the light gather uses.
    - Rule from memory: no run-time-indexed function-scope arrays in WGSL.
  - Momentum: a sink with mass that is dragged should push back on the gas, equal and opposite,
    deposited the way the sink's accretion already returns momentum. A massless particle doesn't
    push back. Do the massive case only if stage D shows it matters; otherwise document that the
    drag doesn't push back.
- **Light particles** (the query tool's pinned tracer, and any tool particle on the mesh), in
  `particles/kick.wgsl`: a new flag `PF_WITH_GAS` (64; check it's free beside `PF_STAR` = 32)
  applies the same drag from the gather it already does.
- `PointMass` (`src/problems/types.ts`) gains `withGas?: boolean`. It is saved in snapshots and
  restarts, and read back in `Diagnostics['masses']`.
- Implicit drag: a small t_s against a large dt would overshoot.
  - Use the exact update `v ← u + (v − u) e^(−dt/t_s)` for the drag part.
  - The timestep doesn't need to change.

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
   - The flag, the gather, the drag kick and the tool toggle.
   - GPU tests:
     - a massless particle with Move w/ gas in a uniform flow reaches the flow's speed on its
       stopping time;
     - with Fixed it stays put;
     - one in a Keplerian disk co-rotates;
     - one released in a Sod tube follows the contact.
E. **Move w/ gas for light particles and the query pin.**
   - `PF_WITH_GAS` in `kick.wgsl`, the query popup's checkbox, session actions, API.
   - A GPU test that a pinned tracer with the option follows a uniform flow.
F. **Docs**: `docs/numerics.md` (the drag law and its exact update), `docs/api.md`, and the tool
   tooltips.

## 4. Open questions for the user

- Spread: the radius of the circle (as written here), or the mean spacing between members?
- In 3D, a flat disk facing the viewer, or a ball?
- Flux and Mass per member, or split across the group?
- Move w/ gas: drag only, or drag plus buoyancy? And should a dragged sink with mass push back on
  the gas?
- Should a tracer pinned by the query tool move with the gas by default?
