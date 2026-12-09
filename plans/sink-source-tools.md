# Plan: more sources for the source tool's groups

Status (2026-12-09): **what is left of the sink and source tools' plan.** Built and documented:
groups of sinks and sources (Count, Spread, Random; `src/ui/group_layout.ts`) and Move w/ gas for
sinks, sources and the query tool's pinned tracer. They are described in `docs/numerics.md` §15
(Groups, Moving with the gas), `docs/api.md` (`tool`) and the changelog, and tested by
`tests/unit/group_layout.test.ts` and the `with-gas-*` validation tests. Two things remain.

## 1. More sources (Stage C, not started)

A run holds `MAX_SOURCES` = 8 sources (`src/sim.ts`), against 32 point masses, so a source group
is at most 8. A group the run has no room for places nothing and says why; the source tool no
longer drops its oldest source to make room.

- Each source is a loop iteration per cell in the hydro update (`hydro/sources.wgsl`). Measure
  the update's cost with 8, 16 and 32 sources on the 256³ uniform grid and on blocks before
  choosing; raise `MAX_SOURCES` (probably to 32) if the cost is acceptable.
- The sources' uniform/storage buffer and the `SourceSpec` packing grow with it; the tool's
  `groupRoom` and the API schema's `count` maximum follow `MAX_SOURCES` already.
- Larger groups (hundreds of sinks) would need sinks as light particles (the `PF_SINK` stars of
  `plans/hybrid-particles.md` 3.8). Out of scope; Count does not rule it out.

## 2. Open question

Should a tracer pinned by the query tool move with the gas by default? That is what a tracer
usually means. Off until the user decides.
