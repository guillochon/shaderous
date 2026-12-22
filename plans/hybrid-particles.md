# Plan: particles on the mesh, and a spiral galaxy

Status (2026-12-21): mostly built. Part 1's steps 1 to 10 are done (step 3 in part), and the galaxy's
stages 1 to 4; what is left is listed below and in the "Not built" notes of each section. Two plans
merged 2026-11-18, both written 2026-11-15: thousands of gravitating particles, and a spiral galaxy,
whose last stage was the same machinery.

**Built 2026-11-28: part 1's steps 1 to 10** (step 10 with the galaxy's stage 3; `docs/numerics.md` section 27 is the description
as built; GPU tests `tracer-*`, `particles-*`, `sink-collapse`, `cloud-sfe`). Step 3 in part: the
query tool's pinned tracer is a light particle wherever the run carries particles (every Cartesian
2D or 3D run carries a set of 4096 for the tools; on blocks, not with local timesteps), but a moving
source still rides a heavy massless particle (hydro/sources.wgsl reads it in the update, which
would need the particles' buffers bound), and the sink tool stays heavy as planned. Not built:
step 11 (preview lumps, drawing by age), the cluster tool (step 5's;
the `cluster` setup part is built), the block sort of 3.6, and ambipolar diffusion for the
magnetized cloud (section 9.5; the magnetized cloud itself is built). Departures:

- **No block sort yet** (3.6): the deposit uses global 64-bit atomics on the uniform grid and per
  leaf cell on blocks (32 kB a block, a few percent of a block's memory), and sinks find their
  cells by a claim word per cell instead of block lists (3.8 as built: a claim pass per sink, the
  gas taken in the second gravity kick). **Gate C is met** (2026-11-28, `particles-throughput`,
  numerics section 27): four million particles add 24 to 38 ms to steps of 37 ms (256^3) and 62 ms
  (the galaxy disk at 78 pc), packed or spread, so the block sort is not needed for throughput.
- **Solves with particles of mass** take two V-cycles on the uniform grid and solve level by level
  on blocks: otherwise a particle feels its own lagging potential and a pair spirals in
  (numerics section 27).
- **Local timesteps are off with particles** (3.3's every-substep deposit is not built).
- **Sinks are made by one thread after the kick**, in the order of their cells, so a run makes the
  same sinks every time; the second kick only records candidates.
- **The molecular cloud** (section 9) has no Jeans floor (at four cells it held gas at exactly the
  sink threshold, and a smooth collapse never made a sink) and outflow-only faces.

**Revised 2026-11-28: part 1 comes first, and its scope grows.** Large particle counts are
wanted before the galaxy, and for more than the galaxy: star-forming regions, where stars are
made from collapsing gas and keep accreting. So part 1 now also covers particles made from the
gas (3.7) and accreting light particles in the thousands (3.8), on a shared step that sorts
the particles by block (3.6). Section 1.1 records what in the code changed since the first
draft and what that changes here. Part 2 waits for part 1's step 9, the molecular cloud preset (sections 6 and 9).

- **Part 1** (sections 1 to 8): two populations of particles in one run, the point masses
  there are and light particles on the mesh, from a few tracers to millions of stars, made at
  the start or from the gas as it runs. It ends in a star-forming molecular cloud preset
  (section 9), the intermediate target before the galaxy.
- **Part 2** (sections G1 to G10): an isolated disk galaxy in four stages. Stages 1 to 3 need
  no particles; stage 4, a live stellar disk, is part 1's light population at four million.

Section 6 gives part 1's order of work, G8 part 2's.

# Part 1: thousands of gravitating particles

## 1. Goal

Two populations of particles in one run:

- **Heavy** (what exists): up to 32 point masses (`MAX_MASSES`). Each has its own softening
  length, however small against the grid, a sink that takes gas, and exact diagnostics. They
  cost a pass over the grid per four masses per step (`gravity/mass_sums.ts`).
- **Light** (new): thousands to millions of particles that live on the mesh. They feel gravity
  by reading the field where they are, and the gas feels them through the Poisson solve. Their
  cost per step hardly depends on how many there are.

The light population also takes over the jobs that today spend heavy slots on particles that
pull on nothing: tracers, the particles moving sources ride, and pinned queries.

Light particles may also be **made from the gas** as the run goes (3.7), with two rules over
one mechanism: stochastic star particles from a Schmidt law (a galaxy's stars, G6.2), and sink
particles formed where gas collapses past what the mesh resolves (a star-forming cloud). A
sink particle keeps **accreting** (3.8). A star-forming region at 2048 sinks, or a galaxy at
four million stars, has to run with these on the GPU, not through the 32 heavy slots.

### Non-goals

- Particle-particle forces sharper than the mesh (section 3.5 says why). Light particles,
  sinks included, pull on one another through the mesh alone, softened at about two finest
  cells. (Checked 2026-11-28: nothing found says RAMSES's sinks do so, as this line first had it;
  Bleuler & Teyssier 2014, MNRAS 445, 4015, describe RAMSES's sinks.)
  Encounters closer than that, binaries and cluster dynamics, need heavy masses or P3M.
- Light particles that gravitate in 2D runs or with self-gravity off: there they are tracers.
- Feedback from particles (winds, radiation, supernovae): a source term reading particle ages,
  which 3.7 makes possible; written up in G6.2 for the galaxy, and its own plan for clouds.
- Sink mergers, and the sub-grid models of protostars inside a sink.

### 1.1 What changed in the code since the first draft (checked 2026-11-28)

| Change | Effect on this plan |
|---|---|
| Local timesteps are on by default, except with self-gravity, where they are asked for by number (`docs/numerics.md` §18). Within a cycle the potential is solved only on blocks finishing a step | The deposit must be current at every partial solve, not only at the end of a cycle (3.3) |
| The flux form's half-step correction (`gravity/correct.wgsl`, §14) on the uniform grid; extrapolated potential with curvature on blocks | Unchanged by particles: the work is still the mass flux times the potential difference, and the potential is the total one. Only the energy diagnostics gain terms (3.3) |
| AMR self-gravity removes the net self-force on the gas (`amr/gravity/self_force.wgsl`) | With particles that net force is not zero: the sums must cover particles as well as gas (3.3) |
| `leaf_at` in `amr/field.wgsl` finds a point's leaf block on the GPU from the index texture | The gather on blocks (3.2) has its lookup already; no CPU side |
| The device asks for the adapter's own `maxStorageBufferBindingSize` and `maxBufferSize` (`gpu/device.ts`) | Four million particles in one binding is no longer a question on desktop GPUs (3.1) |
| Atomic storage buffers are used every step now (time bins, refinement flags, MHD lists) | The risk that atomics fail on some browser (section 8) is retired; contention is not |
| Setups are JSON documents of parts (`setup/spec.ts`, `setup/parts/`), with a random-test option table | Particles enter setups as a part (`cluster`, section 4), with rules in `setup/check.ts` and entries in the option table |
| Tracers today are heavy, massless point masses, and can be held in place (`setTracerFixed`) | Step 3 must keep that behavior when they move to the light population |

## 2. Key design decisions

| Decision | Choice | Reason |
|---|---|---|
| How light particles pull on the gas | Their mass is deposited on the grid and added to the Poisson source | One solve the run already does; no pass per particle |
| How they are pulled | Gather the field at the particle with the deposit's weights, plus the heavy masses and the frame analytically (`gravity/ext.wgsl`) | Same weights for deposit and gather: no self-force within a level. The heavy masses keep their true softening |
| How heavy masses feel light ones | A direct sum over the light particles in `gravity/bh_kick.wgsl` | 32 × N terms, trivial; the heavy masses read no potential, so the mesh cannot tell them |
| Light on light | The mesh alone (collisionless, softened at about two cells) | A direct pair sum on top would count the long-range force twice (section 3.5) |
| Two stages | Tracers first (gather only), gravitating second (deposit) | The first stage is small, works in every preset, and frees the heavy slots at once |
| Storage | Structure-of-arrays storage buffers, a capacity fixed per run, a live count | No fixed-size struct array, no 32-bit mask; it has to reach millions (G7) |
| Removal | A dead flag, compacted by a pass when a fraction is dead | Order does not matter to anything but ids, which ride along |
| Finding the particles in a block | A counting sort by leaf block each step (3.6) | Accretion and creation need it; it also takes the contention out of the deposit |
| New particles | Written by the gas pass that makes them, through an atomic slot counter (3.7) | No CPU round trip; ids from the counter |
| Accretion at scale | A pass per block over its own particles and its cells (3.8) | The heavy masses' pass over every cell per four masses does not scale past 32 |
| Which kind a tool places | By what it needs: a sink or a softening below two cells is heavy; everything else is light | The user should not have to choose a population |
| Drawing | GPU point splats; SVG markers only for the few the tools placed | SVG does not scale to thousands |

## 3. The physics

### 3.1 State

Per particle, 32 bytes:

- `pos`: xyz relative to the box center, mass in w (0 for a tracer);
- `vel`: xyz, and a word of flags and id in w (dead, fixed, tool-placed, what rides it).

Capacity 65,536 to start (2 MB), a run setting later. The galaxy of G7 needs four million
(10^4 M_sun each for the reference disk), which is 128 MB. The device already asks for the
adapter's own binding limit (1.1); positions and velocities in separate buffers keep each
binding at 64 MB for a device that offers only the default. A made particle (3.7) and a sink
(3.8) need more than 32 bytes: formation time, accreted mass and momentum, and Kahan
compensations as the heavy masses keep. These go in a second, smaller buffer indexed by a
sink slot, so the common case stays at 32 bytes. Float32 positions resolve 0.005 pc in an
80 kpc box.

### 3.2 Stage A: tracers (gather only)

A compute pass over the particles, once per step, kick-drift-kick as `gravity/bh_drift.wgsl`
and `bh_kick.wgsl` do for the heavy masses:

```
a(x) = g_self(x)                (the field texture, cloud-in-cell; zero without a potential)
     + ext_accel(x)             (heavy masses, softened by the larger of the two lengths; the frame)
     + P.gext                   (a uniform field, if the run has one)
```

- Works in 2D and with self-gravity off: `g_self` is then zero, and the particle feels the
  heavy masses and the frame. This differs from a heavy massless particle, which also feels
  the gas by direct sum; say so in the tool's tooltip.
- Leaving the box: flagged dead, its mass added to a ledger (masses do not wrap today either;
  a periodic box wraps them, to decide when building).
- A regrid does not touch the particles (the block sort of 3.6 is redone after one).
- On an adaptive mesh the gather needs position → leaf block: `leaf_at` in `amr/field.wgsl`
  does it from the index texture (a leaf slot per finest-level block) and gives the cell and
  the atlas texel. The cloud's eight cells may straddle two blocks or two levels; the gather
  reads each through `leaf_at`, so it needs no ghost cells.
- With local timesteps, particles step on the finest substep, reading the field of the block
  they are in as it stands (a slower block's field is carried forward at its last rate, as
  the gas's is).

### 3.3 Stage B: gravitating (deposit)

1. **Deposit.** Cloud-in-cell scatter of each particle's mass into a grid of `atomic<u32>` in
   fixed point (`debris/` tallies this way: exact and independent of order). The scale is set
   per run from the largest particle mass, so that a cell can hold every particle.
2. **Source.** `gravity/rhs.wgsl` and `amr/gravity/rhs.wgsl` add the deposited density to the
   gas's. A periodic box subtracts the mean of both (`P.rho_mean`), and the isolated
   boundary's multipole reduction (`gravity/multipole.ts`) includes both.
3. **Timing.** Deposit at the particles' new positions, before the solve that follows the
   drift, so the gas and the particles see one potential. With local timesteps the
   potential is solved on the blocks finishing a step at every substep (1.1), so the deposit
   is redone every substep, with all particles on the finest substep. A deposit of four
   million particles should take a few milliseconds; whether that is small against a
   substep of the mesh is gate C (section 6). If it is not, the fallback is to deposit only
   the particles in blocks that finish a step, which the block sort (3.6) gives. Particle time
   bins are not needed.
4. **Adaptive mesh.** Deposit into the leaf the particle is in; parents receive it by the
   restriction the gas density uses. A particle beside a refinement boundary feels a small
   self-force, as in every code of this kind. Measure it (section 7) before deciding whether
   to deposit at the coarser level within a cell of a boundary.
5. **Momentum.** The gas feels the particles through the same field they gather from, so the
   pair is conserved to the deposit's rounding on a uniform grid.
6. **Net force on blocks.** AMR self-gravity takes the net self-force off the gas's field
   (`amr/gravity/self_force.wgsl`), which is right only when the gas is all the mass. Its sums
   gain the particles' mass and momentum change, so what it removes is the net force on gas
   and particles together.
7. **Boundary potential.** The isolated boundary is built from the source's moments once per
   solve; to check that it reads the source after the deposit, so the particles' mass is in
   the monopole and quadrupole.

Energy. The gas's work stays in flux form with the total potential: mass flux times the
potential difference is the work of the true force whatever made the potential, and the
half-step correction is unchanged. The diagnostics gain the particles' kinetic energy and
half their potential energy, `½ Σ m Φ(x)` with the deposit's weights; then gas, particles and
`½ Σ ρΦ` over the gas add to the conserved total.

### 3.4 Heavy and light together

- Light feels heavy: `ext_accel` (already what the gas uses).
- Heavy feels light: in `bh_kick.wgsl`, each heavy mass adds
  `sum_j G m_j d / (d² + ε²)^(3/2)` over the light particles with mass, `ε` the heavy mass's
  softening or two cells, whichever is larger. A pass over the light particles writes the 32
  sums into the heavy masses' accelerations; no reduction over the grid.
- The frame (`Problem.frame`): 'masses' and 'gas' keep their meanings; light particles are
  carried along as the gas is. To decide: whether their mass counts toward the gas's frame.

### 3.5 Why not direct sums between light particles

On a GPU a few thousand particles can sum their pulls on one another directly (4,096 particles
is 16 million pairs a step). But they already feel each other through the mesh, so the direct
sum would count the long-range force twice. Doing it properly is a P3M split: subtract from
each pair the force the mesh gives it, which needs the mesh's pair force as a function of
separation and position within a cell. That is a project of its own, and only matters for
clusters whose members pass within two cells of one another. Left out; the option, if wanted,
is a short-range correction for particles flagged "collisional" in the same cell or its
neighbors.

A cluster whose two-body encounters matter can instead be made of heavy masses, up to 32.

### 3.6 Particles sorted by block

A counting sort by leaf block (on the uniform grid, by 16^3 tile) once per substep, after the
drift:

1. count: each particle finds its block (`leaf_at`) and adds one to that block's count
   (atomic), keeping its rank within the block from the add's return value;
2. scan: a prefix sum over the blocks gives each block's start (`gpu/reduce.ts` has the
   reduction; a scan is the one new primitive);
3. scatter: each particle writes its index at start + rank.

The result is an index list, not a reordering of the particles, so ids and the tools'
references stay put. It gives, at a few passes over the particles:

- a **deposit without global contention**: a workgroup per block accumulates its particles
  in workgroup memory and writes the block's cells once, which is also the remedy section 8
  names for a slow scatter. A block and the one-cell halo the clouds spill into are 18^3 =
  5,832 cells: one 32-bit word each is 23 kB of workgroup memory, over WebGPU's default limit
  of 16 kB but within what desktop adapters offer. Otherwise the block is done in two halves.
  The halo's share goes to the neighbors by global atomics, which few particles touch;
- **accretion and creation** that find a block's particles in its own list (3.7, 3.8);
- a **refinement criterion** on particle count or mass per block (`refineParticles`), which
  a star-forming cloud and the stellar disk need;
- **per-block deposit** for local timesteps (3.3, fallback).

The rank from the atomic add makes the order within a block depend on scheduling; nothing
may depend on that order. The fixed-point deposit is order-free, and accretion sums in fixed
point too (3.8).

### 3.7 Particles made from the gas

A pass over the leaf cells at the end of the step (after the second kick) decides which
cells make a particle, and writes it through an atomic slot counter: position the cell's
center of mass, velocity the cell's, mass taken from the cell with its momentum and energy in
proportion, formation time in the extra buffer (3.1). A run at capacity stops making
particles and says so in the status line. Two rules:

- **Stochastic stars** (galaxies, G6.2): a Schmidt law, `ρ̇_* = ε_ff ρ / t_ff`, where gas is
  dense, cold and converging. A cell makes one particle of a set mass with the probability
  that gives the mean rate, from a hash of the cell's position and the step count, so a run
  is reproducible and independent of dispatch order.
- **Sinks** (star-forming clouds): where the gas passes the Jeans density at the finest
  level, is at a local minimum of the potential, converges and is bound, as Federrath et al.
  (2010, ApJ 713, 269) test (checked: their checks are a bound state, a potential minimum, Jeans
  instability and converging flow). The new sink takes the gas above the
  threshold within its radius (2 to 2.5 finest cells) and accretes from then on (3.8). No sink
  forms within the radius of another, which the block lists answer.

Mass, momentum and energy taken from the gas go to the particle exactly, so the totals hold
to the fixed-point rounding.

### 3.8 Accreting light particles

A pass with a workgroup per block that holds sinks (and its face neighbors, as a sink's
radius can cross a block face): for each cell within a sink's radius, the gas above the
threshold density, or the share a Bondi-Hoyle rate allows (Krumholz, McKee & Klein 2004,
ApJ 611, 399), goes to the nearest sink. Mass, momentum and angular momentum are summed in
64-bit fixed point (as `debris/debris.wgsl` does) into the sink's extra buffer, then added to
the particle in a pass over the sinks. Taking from the cell and giving to the sink use the
same amounts, so mass and momentum are conserved exactly.

A cell is near at most a few sinks, so the cost is set by the cells within sink radii, not
by the number of sinks: thousands cost about what tens do.

## 4. The tools

- **Tracer** and **pinned query**: light. The query tool's pin stops using a heavy slot.
- **Moving source**: rides a light particle (`SourceSpec.carrier` becomes a light index;
  `hydro/sources.wgsl` reads the light buffers).
- **Sink**: stays heavy, with or without a mass (its sink needs the per-cell loop the heavy
  masses have). So the 32 slots are for sinks and point masses only.
- **Point mass without a sink** (Flux 0): light if its softening is at least two cells,
  otherwise heavy. The Soft slider shows where that line is.
- **A cluster tool** (new): a ball of N particles (count, total mass, radius; a Plummer
  sphere at rest or in virial equilibrium, drag to set it moving). This is how a user gets
  thousands. The same thing is a `cluster` part in a setup document, with its rules in
  `setup/check.ts` and its entries in the random-test option table.
- **Star formation** in the Physics panel and in setups (`physics.starFormation`: off, stars
  or sinks, with the rule's parameters); a status line count of particles made.
- Clear, Remove and the status line count each population apart.

## 5. Preview, drawing, files

- **Orbit preview** (`gravity/preview.ts`): the gas lumps gain the light particles' mass (the
  lump pass reads the deposit grid), so a previewed orbit feels them. Light particles are not
  integrated in the preview.
- **Drawing**: additive point splats in a pass composed with the gas view, by the off-canvas
  path screenshots and movies already use; the tools' own particles keep their SVG markers and
  velocity arrows.
- **Diagnostics**: totals for the light population (count, mass, momentum, energies), not a
  panel block each.
- **Files**: `.athdf` gains particle datasets; snapshots and restarts carry them; the API,
  headless runner and MCP tools report counts and totals.

## 6. Order of work

Revised 2026-11-28. Each step ends with its tests (section 7) passing and a section of
`docs/numerics.md`.

1. Storage, the tracer pass on the uniform grid (3.2), point drawing, API and MCP counts.
2. The gather on an adaptive mesh (`leaf_at`), with local timesteps.
3. Move tracers (holding in place included), pinned queries and source carriers to the light
   population (section 4). First point at which the 32 slots are freed.
4. Deposit and source term on the uniform grid, periodic and isolated (3.3), by global
   atomics at first. **Gate C:** step time against particle count, 1e3 to 4e6, at 256^3.
5. Heavy feels light (3.4); energy diagnostics; the cluster tool and `cluster` part, so the
   Plummer test can be run by hand.
6. The block sort (3.6), the deposit through it, and the deposit on an adaptive mesh with
   local timesteps, the net-force sums and `refineParticles`. Files (`.athdf` particle
   datasets, restarts). **Gate D:** the Plummer sphere across refinement levels, and the
   self-force beside a level boundary.
7. Sinks made from the gas (3.7, the sink rule), with `sink-collapse`'s formation half.
8. Accretion onto light particles (3.8), `sink-collapse` and `sink-many`.
9. **The star-forming molecular cloud preset** (section 9), with its diagnostics and tests.
   This is the intermediate target between the particle machinery and the galaxy: it uses
   every step above at thousands of particles, where the galaxy needs millions.
10. Stochastic stars (3.7's other rule), with `sf-uniform`: wanted by the galaxy's stage 3,
    not by the cloud, so built with it.
11. Preview lumps; drawing by age; the cluster tool's virial option.

Steps 1 to 3 are useful alone and carry no risk to the gravity solver. After step 9 the
galaxy's stages start (G8); its star formation (G6.2) uses step 10's stochastic rule
instead of a ledger, so G7.1 is no longer a separate step.

## 7. Tests

- Unit: cloud-in-cell weights sum to 1; the fixed-point deposit returns the mass exactly.
- GPU `tracer-orbit`: a tracer about a heavy mass keeps a circular orbit (as `binary-orbit`),
  uniform and adaptive, 2D and 3D.
- GPU `tracer-in-star`: a tracer released in a polytrope oscillates with the period the
  star's potential gives; compare with a heavy massless particle (they should agree to the
  mesh's softening).
- GPU `particles-two-body`: two particles on a Kepler orbit several cells apart; period and
  energy drift.
- GPU `particles-plummer`: a Plummer sphere of particles stays in equilibrium (Lagrangian
  radii over ten crossing times), on the uniform grid and across refinement levels.
- GPU `particles-momentum`: gas and particles together conserve momentum to round-off of the
  deposit (a gas blob and a particle cluster orbiting one another).
- GPU `particles-heavy-light`: a heavy mass and a light particle of equal mass orbit their
  common center; momentum conserved, the orbit closes.
- GPU `particles-self-force`: one particle at rest beside a refinement boundary stays put to
  a stated tolerance over many steps.
- GPU `particles-tbins`: the Plummer sphere with local timesteps against one timestep;
  Lagrangian radii and energy agree to a stated tolerance.
- Unit: the block sort lists every live particle once (counts and a scatter checked on the
  CPU); the block deposit equals the global-atomic deposit bit for bit.
- GPU `sf-uniform`: a uniform box above the threshold makes stars at the Schmidt rate, and
  gas plus particles keep mass and momentum exactly.
- GPU `sink-collapse`: a Bonnor-Ebert sphere or singular isothermal sphere collapses to one
  sink, whose accretion rate approaches the Shu (1977, ApJ 214, 488) value of 0.975 cs^3 / G (the paper checked, the number from memory;
  check before quoting); mass and momentum conserved.
- GPU `sink-many`: a turbulent cloud makes sinks no closer than their radius; mass and
  momentum of gas plus sinks conserved; the same seed gives the same sinks.
- Timing: step time against particle count (1e3 to 4e6) on the uniform grid. Gate C of G8 is
  the deposit's throughput at four million.

## 8. Risks and open questions

- **Atomics** (retired, 1.1): atomic storage buffers are used every step now. Check Firefox
  and Safari on the first deposit all the same, for speed.
- **Scatter throughput**: atomic adds from millions of particles into a few dense cells
  contend: the center of a cluster, a sink's neighborhood, the disk's midplane. Step 6's
  block sort is the remedy (3.6); gate C says whether step 4 can live without it meanwhile.
- **Reproducibility**: the rank within a block, and which of two eligible cells makes a
  particle first, depend on scheduling. Every sum is fixed point and every choice must be
  decided by position, not order, or the same run gives different sinks.
- **Sinks through the mesh alone**: two sinks closer than two cells feel a softened pull, so
  binaries do not form. Accepted (non-goals); a sink that must orbit another closely can be
  made heavy.

## 9. A star-forming molecular cloud

Added 2026-11-28: the preset between the particle machinery and the galaxy. A turbulent,
self-gravitating cloud of cold molecular gas collapses into filaments and cores, and the
cores turn into sinks that keep accreting: a young star cluster forming. It is the first
preset that needs sinks in the hundreds to thousands, so it tests steps 1 to 8 together at a
size a desktop GPU runs in minutes.

### 9.1 The model

Units (`gravityUnits`): length 1 pc, velocity 1 km/s, G = 1, which makes the mass unit
232 M_sun and the time unit 0.98 Myr. All of the following are parameters of the preset.

| Quantity | Default | Notes |
|---|---|---|
| Cloud | Uniform sphere, M = 1000 M_sun (4.3), R = 2 pc | ρ = 0.128 (n_H2 about 430 cm^-3), free-fall time t_ff = 1.52 (1.5 Myr) |
| Gas | Isothermal, cs = 0.2 km/s (10 K) | `barotropic`, gamma = 1 |
| Turbulence | Velocity field with power P(k) ∝ k^-4, k = 2 to 16 across the cloud, solenoidal, seeded | Virial parameter α = 5σ²R/(GM) = 1 sets σ (about 0.66 km/s, Mach 3.3) |
| Ambient gas | 1% of the cloud's density, at rest | Light enough that its pressure hardly matters over a few t_ff |
| Box | 8 pc, isolated gravity, outflow faces | The cloud fills the middle half |
| Mesh | 64³ root, refined on the Jeans length (`jeansRefine` 8) to the level the GPU holds; 1024 finest is 0.008 pc (1600 au) | `refineParticles` keeps sinks at the finest level |
| Sinks | Formed at the finest level where the Jeans length falls under 4 cells, ρ_thr = π cs² / (16 G Δx²); radius 2.5 Δx | 3.7's tests; accretion as 3.8 |

Without sinks an isothermal collapse never stops and the timestep falls without bound; the
Jeans floor that `isothermal-collapse` uses instead holds cores up artificially. Here the
sinks take that role, and the floor stays as a backstop below the sink threshold only.

The turbulent velocity field is new: `isothermal-collapse` sums a dozen plane waves. A field
with a power spectrum needs more modes: a sum of up to 256 modes with amplitudes from the
spectrum on the CPU, in a new flow (`setup/parts/flows/molecular_cloud.ts`), is enough at
these resolutions and keeps the setup a plain document.

### 9.2 What the run shows and reports

- The volume view of density, with sinks drawn as points sized by mass.
- Diagnostics: the number of sinks, their total mass, the star formation efficiency
  SFE(t) = M_sinks / M_cloud, and the free-fall time in the run's clock.
- A sink mass function readout (a histogram in the panel and from the API): the analysis a
  cloud is run for.
- The MCP tools and headless runner report the same.

### 9.3 Validation

- `sink-collapse` and `sink-many` (section 7) are the machinery's tests.
- GPU `cloud-hold`: the cloud with the turbulence and gravity off holds its mass to the
  outflow through the box's faces; with gravity on and no turbulence it collapses at the
  uniform sphere's free-fall time to within 10%.
- GPU `cloud-sfe`, the preset at a small mesh (256 finest): sinks form within one t_ff, the
  SFE reaches a few tens of percent within two t_ff, and gas plus sinks keep mass and momentum
  to the outflow through the faces. Without feedback or fields much of a cloud ends in sinks
  within a few free-fall times; observed clouds turn a few percent of their mass into stars per
  free-fall time, which simulations reach with feedback (Federrath & Klessen 2012, ApJ 761, 156:
  checked, though the earlier "10 to 50% per free-fall time" this line gave is not in their
  abstract and was dropped). The test checks a range, not a value.
- The same seed gives the same sinks, run to run.

### 9.4 Cost

A 64³ root with four levels of Jeans refinement holds the dense filaments at the finest
level only: some 10 to 30 million cells at most once collapse is under way (an estimate).
The timestep is set by the turbulent speed on the finest cells and by the sinks' orbits about
one another, softened at two cells. Measure the cost per t_ff at 512 and 1024 finest on the
desktop before choosing the default.
- **Per-block timesteps**: the rule of 3.3 (particles on the finest substep, potential
  extrapolated) must be shown to conserve energy as well as the gas does; if it does not, runs
  with particles fall back to a single timestep.
- **Fixed-point range**: one scale must hold both a single light particle and a cell with
  thousands. Two words per cell if one is not enough.
- **Force quality at the cell scale**: cloud-in-cell forces are anisotropic within about two
  cells; a triangular-shaped cloud is the next step up if orbits near a dense clump look wrong.
- **2D**: no Poisson solver, so no gravitating light particles there. A 2D solver would lift
  that and give 2D gas self-gravity too; out of scope here.
- **Which population a point mass is in** can change what a user sees for the same slider
  settings (direct sum against mesh). Keep the rule in section 4 visible in the tooltip.

## 9.5 The magnetized cloud and ambipolar diffusion

Added 2026-11-28. Built: `molecular-cloud-magnetized`, the cloud with a tangled field of a
Kolmogorov spectrum confined to it (the `cloud-field` part, 13 μG rms, plasma beta 0.1, no net
flux) and an optional uniform field for a net flux (numerics section 27's results). The field
stays frozen into the gas. Not built: ambipolar diffusion, below.

### What removes flux, and what does not need building

The sinks already decouple the field from the gas they take: accretion takes mass out of the
cells and leaves the field (constrained transport cannot move it). That is the sink treatment
Zhao et al. (2011, ApJ 742, 10) used to study flux decoupling. The flux left behind piles up
around the sink and is carried out along low-density channels by a magnetic interchange
instability (Krasnopolsky et al. 2012, ApJ 757, 77). Realistic ambipolar diffusion makes the same
pile-up in a small region around the star (Li, Krasnopolsky & Shang 2011, ApJ 738, 180): the field
leaves the stellar material at densities far above the finest level's. So the pile-up is expected
physics, not a defect.

Two attempts were made and dropped (2026-11-28): a diffusivity that rose near the sink threshold
(magnetic Reynolds number about 2 across the sink radius: no effect; a strong enough one would
cost six or more times shorter steps), and taking -v × B out of the edges' electric field in gas
near the threshold (no measurable effect, since the sinks already leave the flux behind). A test
asking for the field at a sink to drop was asking for the wrong thing.

### Ambipolar diffusion in the strong-coupling limit

What ambipolar diffusion adds is the drift of the field through the neutral gas in the cloud and
its envelope, where most of the mass is. The single-fluid, strong-coupling form, as in grid codes
(Choi, Kim & Wiita 2009, ApJS 181, 413; Oishi & Mac Low 2006, doi:10.1086/498818), in Heaviside-Lorentz
units:

- An electric field added at the cell edges, E_AD = [(J × B) × B] / (γ ρ_i ρ), J = ∇ × B. It acts
  across the field lines only, and as an edge field it keeps ∇·B = 0 and the flux through any
  surface changed only by the field along its rim.
- Ion density from cosmic-ray ionization balance, ρ_i = C ρ^(1/2) (Elmegreen 1979, doi:10.1086/157333),
  with C ≈ 3e-16 cm^-3/2 g^1/2, and the ion-neutral drag coefficient γ ≈ 3.5e13 cm^3 g^-1 s^-1
  (Draine, Roberge & Dalgarno 1983, ApJ 264, 485). These two constants are as commonly quoted;
  check them against the papers when building. The diffusivity is η_AD = B² / (γ C ρ^(3/2)).
- Physical units are needed to set C and γ in code units; a setting scales them (the cosmic-ray
  rate enters C as ζ^(1/2)), and off is the default.

For the cloud (estimates, not measured): at the mean density (n about 500 cm^-3, 13 μG),
η_AD ≈ 1.4e22 cm²/s, 0.045 in code units (pc km/s). The ambipolar Reynolds number
R_AD = L σ / η_AD is about 30 at the cloud's scale, against 17 for observed clumps (McKee, Li &
Klein 2010, ApJ 720, 1612), and about 1 at the finest cell of 256 (0.03 pc): the drift acts at
scales the mesh resolves. Near the sinks, at some 60 times the mean density with B ∝ ρ^(1/2),
η_AD is several times weaker: the decoupling at the sinks stays theirs.

Expected effect: modest in a cloud that starts supercritical (the random field has no net flux).
Vázquez-Semadeni et al. (2011, MNRAS 414, 2511) find ambipolar diffusion does not change which
clouds form stars at reasonable rates; it matters most where the field could hold the cloud up,
where turbulent shocks speed the drift (Li & Nakamura 2004, doi:10.1086/422839). The variant to show it
on is the uniform field near or above critical (0.6 code units and up).

### The timestep

The explicit limit is Δt ≤ Δx² / (2 d η_AD) in d dimensions: about 0.0036 at the cloud's mean,
against a step of about 0.005 now. In thin gas that keeps its field, η_AD grows as ρ^(-3/2), so the
limit falls some 30 times. Step the term with RKL2 super-time-stepping (Meyer, Balsara & Aslam
2012, MNRAS 422, 2102): an s-stage step covers about s² explicit limits, so s about 6 covers that
range; the number of stages is chosen per step from the largest η_AD, read back like the
timestep. A robust alternative for strong anisotropy is the Runge-Kutta-Gegenbauer scheme of
Mattia et al. (2026, A&A, arXiv:2606.13398). A ceiling on η_AD (as a fraction of Δx² / Δt) is the
fallback, reported when it acts.

### Work

1. `mhd/ambipolar.wgsl`: E_AD at the edges from the cell-centred J and B averaged to the edge, in
   `mhd/emf.wgsl` and `mhd/amr_emf.wgsl` (blocks: the edge fields already match across levels).
2. RKL2 stages applied to the field alone after the ideal update, on both grids; on blocks with
   local timesteps, per bin.
3. Options: `physics.ambipolar` (off, or on with the ionization scale), and the readout of
   R_AD at the finest cell and the stage count.
4. Tests: oblique C-type shock (Choi et al. 2009's steady state), Alfvén-wave damping at the
   rate k² η_AD / 2, both grids; RKL2 against explicit sub-steps; ∇·B at round-off.
5. The magnetized cloud with a uniform field at 0.6: sinks and the mass-to-flux ratio in the
   cores with and without, in numerics section 27's results.


## 9.6 The radiating cloud

**Built 2026-11-28** (numerics section 27's results), as below but for two changes: the sinks'
threshold takes the isothermal sound speed with radiation, and the test is one step's heat. At
this mesh the light warms the gas to 100-200 K but changes the sinks by one (the cloud is
optically thin).

Added 2026-11-28, after radiation transport was made to run with a magnetic field (numerics
section 24). The cloud of section 9 with an energy equation, gray radiation transport through
dust, and sinks that shine with their accretion luminosity: the feedback that, in clouds of this
mass, heats the gas around the forming stars and suppresses further fragmentation (Offner et al.
2009, ApJ 703, 131; Krumholz, Klein & McKee 2011, ApJ 740, 74; Jones & Bate 2018, MNRAS 478,
2650).

### The model

- **Gas**: ideal, γ = 5/3 (H2's rotational levels are not excited below about 100 K), solar
  molecular composition (μ ≈ 2.3: a new composition whose hydrogen is H2), at the cloud's 10 K.
- **Radiation**: gray M1 (section 24), one temperature for gas and dust. The ambient gas and the
  radiation start in equilibrium at 10 K; the open faces copy the radiation outward, so a uniform
  10 K field is steady and the sinks' light leaves through them.
- **Opacity**: dust, κ_P = κ_R = κ0 (T / 10 K)², κ0 = 0.02 cm²/g, the ice-grain branch of Bell
  & Lin (1994, ApJ 427, 987: 2e-4 T² cm²/g), held at its value at 167 K above that (where the
  ice evaporates; the next branches are not modelled). The κ ∝ T² law overstates the radiation's
  force at high temperature (Menon, Federrath & Krumholz 2022, MNRAS 517, 1313); here the
  heating is what matters and the cloud is optically thin (τ ~ 1e-3 across a cell at the sink
  threshold).
- **Sink luminosity**: a sink that takes mass Δm from a cell in a step releases
  f_acc G M Δm / R_* there, as heat in the gas the cell keeps; the gas radiates it within the
  step's sweeps. f_acc = 0.75 and R_* = 2.5 R_sun are settings (a typical protostellar radius;
  check both against Offner et al. 2009 when building). Released in the cell it comes from, the
  energy is local and needs no new bindings in the kick. Not modelled: the stars' own
  (nuclear) luminosity, ionizing light, outflows.
- **Reduced speed of light**: ĉ = 40 km/s, 16 sweeps a step (|v| + c_s reaches a few km/s; the
  light crosses the 8 pc box in 0.2 Myr against a free-fall time of 1.5). The gas's heating and
  cooling go at the true c (section 24's exchange); only the transport is slowed.

### Work

1. The `dust` opacity law (WGSL module and float64 mirror), its parameters from the units.
2. The `solarMolecular` composition (species `h2`).
3. Sink luminosity: `physics.sinks.luminosity` (f_acc; 0 is off) and `physics.sinks.starRadius`,
   packed into the sinks' parameters, applied in `particles/sinks_on.wgsl`.
4. The preset `molecular-cloud-radiating` (a variant of the cloud): the above, sinks shining.
5. Runs at 256 finest with 4 levels (16³ root) to two free-fall times, against the isothermal
   cloud at the same mesh: sinks, their mass, the gas temperature near them.
6. GPU test `sink-luminosity`: a sink accreting at a known rate in a closed box of gas and
   radiation; the energy gained over a time equals f_acc G M ΔM / R_* to 1%.

# Part 2: a spiral galaxy

**Stage 1 built 2026-11-28** (`docs/numerics.md` section 28; GPU tests `galaxy-field`,
`galaxy-hold`, `galaxy-shocks`; presets `galaxy-disk`, `galaxy-disk-3d`, `galaxy-shocks`,
`galaxy-shocks-3d`). Departures from G3 and G4:

- **The halo's core is 6 kpc, not 12**: with 12 the circular speed at 8 kpc was 191 km/s; with 6
  the curve is flat at 230 km/s from 6 to 20 kpc.
- **The potential is a `galaxy` part and the gas a `galaxy-gas` flow** (not a disk part orbiting the
  galaxy): the flow's gas is in exact equilibrium with the potential (vertical balance on a table of
  columns, rotation on cylinders) and brings its own damping zone beyond 13 kpc, which the rotating
  gas in a square box's corners needs. Parameters live in `P.gal` (four vec4 before the reference
  state).
- **The spiral runs in its pattern's frame**, as G8's revision proposed; its ramp's time is the
  clock's, copied into `P.gal[3].w` after every step (as the scale factor of comoving coordinates).
  The arms' amplitude is set from the circular speed at a reference radius (8 kpc), not the local one.
- **Gate A is met**: two orbits at 8 kpc keep the gas's angular momentum to 2e-4 in 2D at 59 and
  29 pc, and to 0.44% in 3D on blocks at 59 pc (surface density to 0.2% at 8 and 12 kpc, 7% at 4 kpc beside the gas's inner edge). The 3D disk at
  59 pc fills the default 2.5 GB block budget, and its gas is tapered away inside 2 kpc, where it
  would be thinner than a cell: gate B (memory per cell) is the binding one for stage 2.
- Not built: the 1D steady-shock reference (G4.4's stretch); `galaxy-shocks` checks the arms'
  m = 2 structure and contrast instead.

**Stage 2 built 2026-11-28** (numerics section 28; GPU tests `galaxy-sg-hold`, `galaxy-toomre`;
preset `galaxy-gas`). As G5 but: the box is 40 kpc, not 80; the disk is at 78 pc (512 finest,
four levels), refined on density alone (the gradient criterion asked for more blocks than 5 GB
hold); the ring diagnostics are on the CPU (`src/gravity/rings.ts`), used by the tests, not yet a
GPU reduction in the panel and the API; the Freeman potential check is folded into
`galaxy-sg-hold` (the rotation's balance against the solved field, kept to 0.9%). **Gate B**: 3424
blocks (5 GB of GPU memory) and 7.9 minutes for two orbits at 8 kpc on the desktop GPU; 39 pc
needs some eight times the blocks.

**Stage 3 built 2026-11-28** (numerics section 28's last part; GPU test `sf-uniform`; preset
`galaxy-ism`; part 1's step 10 with it). As G6 but:
- Cooling is its own module (`cooling: 'galaxy'`): Koyama & Inutsuka joined at 8000 K to the
  piecewise power law of Rosen & Bregman (1995) instead of a fit to Sutherland & Dopita (the two
  agree to a factor of two or so; no metallicity scale). Its coefficients come from the units and
  the composition; the mean molecular weight is fixed.
- The stars are particles at once (step 10's rule, made in the sinks' second-kick pass), not a
  ledger: they keep their mass in the simulation, orbit, and pull, so the mass loss G6.2 warned of
  is gone; they take no more gas. They are stellar populations of 10^4 M_sun at 156 pc.
- The thresholds are set by the resolution: density above 1.5 code (about 1 cm^-3; the Jeans floor
  holds denser gas off at 156 pc) and temperature below 0.1 code (1500 K: gas that has cooled; at
  10^4 K the whole initial disk qualified and made a starburst at once).
- Supernovae were released at birth at first; since 2026-11-28 they are delayed (G7.1's part,
  test `sf-delay`): an even rate from 3 to 40 Myr after the star's birth, in the cell the star is
  then in, its birth kept in the upper 24 bits of its flags word.
- The halo is hot (10^6 K) and hydrostatic in the static potential, and falls on the center,
  heating the inner kiloparsec to a few 10^7 K; tenuous gas is capped at 5 x 10^7 K.
- Not built: `sn-remnant` and `galaxy-ks` (the Kennicutt-Schmidt check; the production run's
  star formation rate is reported instead); the unit-level SFR test is `sf-uniform` on the GPU.

## G1. Goal

Simulate an isolated, Milky Way-like disk galaxy whose gas forms spiral arms, in four stages
that each end in a preset, validation tests and a section of `docs/numerics.md`:

| Stage | Result | New machinery | Size |
|---|---|---|---|
| 1 | Gas shocking in an imposed, rotating spiral potential (2D and 3D) | Static galactic potential, rotating spiral term | Small |
| 2 | A 3D self-gravitating gas disk on the adaptive mesh that grows its own flocculent arms | Disk initial conditions, ring diagnostics | Medium |
| 3 | A multiphase interstellar medium regulated by star formation and feedback | Cooling to 10^8 K, star formation, supernova heating | Medium |
| 4 | A live stellar disk: swing-amplified arms, bars, stars formed from gas | Part 1's light particles, at four million | Large |

Stages 1 and 2 need no new kind of data on the GPU. Stage 3 is useful alone but loses the mass
it turns into stars until stage 4 exists. Stage 4 stands on part 1, a new subsystem of about
the weight of the MHD work.

### Non-goals

A live dark halo (the halo stays an analytic potential), cosmological infall, radiation
transport, cosmic rays, chemistry beyond the cooling curve, and galaxy mergers. A magnetized
galaxy is not planned here, but nothing below blocks it: MHD already runs with gravity,
cooling and point masses.

## G2. What exists and what is missing

Already in the code and used as is:

- Isolated-boundary multigrid self-gravity on the uniform grid and on blocks
  (`src/gravity/`, `src/amr/gravity/`), Jeans refinement and the Truelove pressure floor.
- The external-field hook `gravity/ext.wgsl` (`ext_accel`, `ext_dphi`, `ext_phi`), called by
  every pass that needs a pull that is not self-gravity: the updates, predictors, half-kick
  corrections, well-balanced reconstruction, timestep, debris tally and display (13 shaders).
  Its work is taken in kick form, which is what a cold disk orbiting at Mach 20 to 30 needs.
- `refineDense` and `refineRho`, which keep a thin disk at the finest level and the halo
  coarse (as `problems/mri_disk.ts` does), per-block timesteps, damping zones
  (`hydro/damping.wgsl`), fluff limits, dual energy.
- Globally isothermal gas (`eos/barotropic.wgsl` with gamma = 1) and the Koyama & Inutsuka
  two-phase cooling curve (`cooling/ism.wgsl`), with a subcycled integrator.
- 64-bit fixed-point atomic sums (`debris/debris.wgsl`), the precedent for exact, order-free
  scatter that the particles' mass deposit needs (3.3).
- Physical units (`units/units.ts`), projections for a face-on view, movies, `.athdf` output.

Missing:

| Gap | Stage | Notes |
|---|---|---|
| Static potential of a halo, stellar disk and bulge | 1 | Today: at most 32 Plummer-softened point masses and a uniform field |
| Rotating spiral perturbation | 1 | Needs the run time inside `ext.wgsl` |
| Disk in vertical and rotational balance, own gravity included | 2 | Star settling (`problems/settle.ts`) handles gas at rest in a barotrope, not rotating disks |
| Ring diagnostics: Σ(R), v_φ(R), mode amplitudes | 2 | The MRI disk's stress diagnostics are the closest thing |
| Cooling above about 10^4 K | 3 | The current curve has only Lyman-alpha above that |
| Star formation and supernova heating | 3 | Sinks exist only around the point masses |
| Collisionless particles | 4 | Nothing exists: part 1 |

## G3. Units and the reference galaxy

Code units, chosen so the cooling curve needs no conversion and every number is near 1:

- length: 1 kpc;
- density: 1 hydrogen atom per cm^3, which makes the mass unit about 2.5e7 M_sun
  (3.5e7 with helium counted; fix this when the composition is chosen);
- G = 1 (`gravityUnits`), which makes the velocity unit about 10 km/s and the time unit
  about 95 Myr.

Then the warm gas's sound speed is about 0.8, the circular speed about 21, an orbit at
8 kpc takes about 2.35 time units (223 Myr), and code temperature 1 is about 1.3e4 K per unit
mean molecular weight.

Reference model (all of it parameters of the presets):

| Component | Form | Default |
|---|---|---|
| Halo | Logarithmic, Φ = ½ v0² ln(Rc² + R² + z²/q²) | v0 = 220 km/s, Rc = 12 kpc, q = 1 |
| Stellar disk | Miyamoto-Nagai | M = 4e10 M_sun, a = 3 kpc, b = 0.3 kpc |
| Bulge | Hernquist | M = 1e10 M_sun, a = 0.5 kpc |
| Gas disk | Exponential surface density, tapered at both ends | M = 1e10 M_sun, Rd = 6 kpc, out to 15 kpc |
| Spiral (stage 1) | Cox & Gómez (2002), m = 2 or 4 | pitch 15°, Ω_p = 22 km/s/kpc, 5% of the radial force |

Stage 1's 2D preset uses the halo alone with Rc = 1 kpc (a flat curve with a finite central
angular velocity), as the galactic-shock literature does.

## G4. Stage 1: the galactic potential and spiral shocks

### G4.1 The potential module

New `src/gravity/galaxy.wgsl`, included by `gravity/ext.wgsl`, and a float64 mirror
`src/gravity/galaxy.ts` for initial conditions and unit tests (the pattern of
`cooling/cooling.ts`). It adds to each of the three hook functions:

- `gal_accel(x, t)`: analytic acceleration of the three components and the spiral.
- `gal_dphi(x, d, t)`: Φ(x + d) − Φ(x) formed without subtracting two large numbers, as the
  point masses' is. Each component has a cancellation-free form:
  - Miyamoto-Nagai is a Plummer potential in q = R² + (a + √(z² + b²))², so the existing
    G M (q1 − q0) / (r0 r1 (r0 + r1)) applies;
  - Hernquist: G M (r1 − r0) / ((r0 + a)(r1 + a)) with r1 − r0 = (q1 − q0) / (r0 + r1);
  - logarithmic: ½ v0² ln(q1/q0) evaluated as v0² (u + u³/3 + u⁵/5), u = (q1 − q0)/(q1 + q0),
    which is exact to float32 for neighboring cells.
- `gal_phi(x, t)`: for the display and for `.athdf` output.

Parameters go in a new `gal: array<vec4<f32>, 4>` in `Params` (halo, disk, bulge, spiral), with
`PARAM_BYTES` and `packParams` updated, or in a small uniform of their own if `Params` has no
room. `ext_on()` must also be true when a galaxy is present without point masses, and
`grav_on` must be set so the field passes run in 2D with no Poisson solve (the 2D binary
already runs that way with masses only).

`Problem` gets `galaxy?: (params) => GalaxySpec`, and `SimConfig` carries the packed spec.

### G4.2 Time dependence

The spiral's phase is m(φ − Ω_p t) + the logarithmic winding term. Steps never wait for the
CPU, so the phase must come from the GPU clock (`Clock.t`, already Kahan-summed), read by the
passes that call the hook. `ext_dphi` already takes an `ahead` argument for the masses'
half-step position; the spiral uses the same offset. To check first: that every one of the 13
callers has the clock bound, and what time each should use (start of step for the first
half-kick, end of step for the second, half step for the predictor). With per-block timesteps
a block's own time is the bin's, not the global clock's: `amr/bins_*.wgsl` must supply it.

The spiral's amplitude ramps up over one rotation of the pattern so the gas is not shocked by
its sudden appearance.

An axisymmetric potential needs none of this, so G4.1 can land and be tested before G4.2.

### G4.3 Presets

`problems/galaxy.ts`:

- **`galaxy-shocks`** (2D and 3D, `supports2d`): isothermal gas, cs = 8 km/s, uniform or
  exponential surface density, on circular orbits with
  v_φ² = R ∂Φ/∂R + cs² dlnΣ/dlnR. Box 30 kpc, 1024² by default (29 pc cells), outflow
  boundaries with a damping zone beyond 13 kpc, as the binary disk has. In 3D the gas has a
  vertical profile in balance with the potential, ρ = ρ_mid exp(−(Φ(R, z) − Φ(R, 0))/cs²),
  which is exact for an isothermal gas with no self-gravity.
  Parameters: arm number, pitch angle, pattern speed, arm strength, sound speed.
  Expected: shocks along the arms inside corotation, spurs downstream of them, branches at
  the 4:1 resonance.
- **`galaxy-disk`** (no spiral): the same gas in the axisymmetric potential. It should do
  nothing, and is the test of the potential and of the mesh.

### G4.4 Validation

- Unit (vitest): the mirror's acceleration against a numerical gradient of its potential;
  `gal_dphi` against float64 differences; circular speed and epicyclic frequency against
  closed forms.
- GPU `galaxy-field`: the field texture and potential differences against the mirror at
  sampled cells, on the uniform grid and on blocks.
- GPU `galaxy-hold`: `galaxy-disk` for two orbits at 8 kpc. Measures the drift of Σ(R) and of
  the total angular momentum. **This is the gate for stage 2**: a Cartesian grid diffuses
  angular momentum in a cold disk, and the measured drift decides the resolution stage 2
  needs. If it is too high at 4 cells per scale height, options are a higher-order
  reconstruction for these presets or a thicker (warmer) disk.
- GPU `galaxy-shock` (stretch): the azimuthal density profile at one radius against the 1D
  steady solution for tightly wound arms (Roberts 1969; Shu, Milione & Roberts 1973), from a
  small ODE reference in `src/reference/`.

### G4.5 Risks

- Float32 phase error is not a concern (t is compensated), but the potential difference
  between neighboring cells is 1e-3 of the potential: G4.1's difference forms are required,
  not optional.
- The center: with Rc = 1 kpc the inner orbits take 30 Myr and cross few cells. The 2D preset
  may need an inner sink or damping disk if the center becomes noisy.

## G5. Stage 2: a self-gravitating gas disk

### G5.1 Initial conditions

A table in (R, z), built on the CPU in float64 when the preset loads, which `init()`
interpolates:

1. **Vertical structure.** At each radius, integrate cs² dlnρ/dz = −(∂Φ_ext/∂z + g_gas) with
   dg_gas/dz = 4πGρ (the thin-disk form of the gas's own pull), shooting on the midplane
   density until the column equals Σ(R).
2. **Rotation.** v_φ² = R ∂Φ_ext/∂R + R ∂Φ_gas/∂R + (R/ρ) ∂p/∂R, with the gas's radial pull
   from the razor-thin exponential disk (Freeman 1970, Bessel functions). The gas is about a
   tenth of the mass inside any radius, so the error of the thin form is well under 1% of
   v_φ. If `galaxy-hold` shows the disk ringing radially, replace this with a GPU pass that
   sets v_φ from the grid's own solved field after loading, in the spirit of star settling.
3. **Seeds.** Density perturbations of 1% from the deterministic generator the thermal
   instability uses, so every resolution starts from the same field.

The halo gas is tenuous and at rest; for isothermal runs the fluff limits keep it harmless,
as in the MRI disk.

### G5.2 Mesh and budget

- Box 80 kpc, so the isolated boundary (monopole and quadrupole of the gas) is well outside
  the 15 kpc disk; the extra root blocks cost almost nothing.
- Finest cells 39 pc (2048 across the box, five or six levels above a 64³ or 32³ root),
  held by `refineDense` within about two scale heights of the midplane out to 15 kpc: about
  12 million cells. 20 pc cells in the same slab would be about 90 million and do not fit;
  20 pc within 200 pc of the midplane inside 12 kpc is about 23 million and might.
- The step is set by orbital speed on the finest cells, about 0.04 Myr, so 500 Myr is of
  order 10^4 fine steps. Per-block timesteps help little, because the whole disk is at the
  finest level and moves at similar speeds. Measure the cost early; the MRI disk (24 million
  cells with a field) took 14 minutes per orbit on an RTX 4090.
- Jeans refinement stops at the finest level, where the Truelove floor then acts as the
  effective equation of state of the clumps. It, not physics, sets the smallest structure,
  and the plan accepts that until stage 3.

### G5.3 Presets and diagnostics

- **`galaxy-gas`**: isothermal, Toomre Q at 8 kpc as a parameter (through the surface
  density), gas fraction, sound speed, and the stage 1 spiral as an optional forcing.
  Default Q about 1.2: flocculent, sheared arms within two orbits.
- **Ring diagnostics** (`Problem.disk` generalized): a GPU reduction into radial bins of
  mass, angular momentum, radial and azimuthal velocity dispersion, and the cos and sin
  moments of the surface density for m = 1 to 6. From these come Σ(R), the rotation curve,
  Q(R) and the arm amplitudes over time, in the panel, the API and the headless runner.

### G5.4 Validation

- `galaxy-hold` again with self-gravity on and Q = 3: profile and angular momentum drift.
- `galaxy-toomre`: the same disk at Q = 0.7 and Q = 2 after one orbit. The low-Q disk's
  non-axisymmetric power must grow by a set factor and the high-Q disk's must not.
- Potential check: the solved gas potential in the midplane against Freeman's.

## G6. Stage 3: the interstellar medium

### G6.1 Cooling

`cooling/ism_hot.wgsl` (or an extension of `ism.wgsl` behind a flag): Koyama & Inutsuka
below about 10^4.2 K joined to a collisional-ionization curve above (Sutherland & Dopita
1993), the joint used by TIGRESS (Kim & Ostriker 2017). The hot branch is a short piecewise
power-law fit in log T, evaluated in the shader, with a float64 mirror and a unit test
against the tabulated curve. `P.cool.z` is unused by the current module and can carry the
metallicity scale. A fixed mean molecular weight is kept (the ionizing equation of state is
an alternative, at more cost).

The halo becomes hot gas in rough hydrostatic balance, ρ ∝ exp(−Φ/c_hot²) at about 10^6 K.

### G6.2 Star formation and feedback

A pass at the end of the update, in the manner of `hydro/sources.wgsl`:

- **Where:** gas denser than a threshold, colder than about 10^4 K, with converging flow.
- **Rate:** a Schmidt law, ρ̇_* = ε_ff ρ / t_ff with ε_ff about 0.01.
- **Mass:** removed from the cell and added to a ledger, as the sinks keep theirs. Until
  stage 4 it leaves the simulation; over 500 Myr at a few M_sun per year that is about a
  tenth of the gas, which is why this stage is honest only for short runs or with stage 4.
- **Energy:** 10^51 erg per 100 M_sun formed, as heat. Heat spread evenly at 40 pc
  resolution radiates away before it does work, so the heating is stochastic (Dalla Vecchia
  & Schaye 2012): a cell is heated by a fixed 10^7.5 K jump with the probability that makes
  the mean energy right. The random number is a hash of the cell's position and the step
  count, so a run is reproducible and independent of dispatch order.

Hot gas at 500 to 1000 km/s shortens the step severalfold. Most of it is in coarse halo
blocks, which is the case per-block timesteps were built for.

### G6.3 Preset and validation

- **`galaxy-ism`**: `galaxy-gas` with cooling, star formation and feedback.
- Unit: the cooling mirror against the table; the star formation rate of a uniform box
  against the Schmidt law; the mean injected energy against its expectation.
- GPU `sn-remnant`: one heated cell in a uniform cooling medium; shell radius and retained
  momentum against the fits of Kim & Ostriker (2015).
- GPU `galaxy-ks`: the disk's star formation rate surface density against gas surface
  density lies within a factor of a few of the Kennicutt-Schmidt relation, and the disk
  reaches a steady rate instead of collapsing or blowing out.

## G7. Stage 4: live stars

The stars are part 1's light population: storage, deposit, gather, time stepping, drawing and
files are sections 3 and 5, and the particle tests are section 7. What is the galaxy's own:

### G7.1 Coupling to stage 3

Star formation writes new particles through an atomic slot counter instead of the ledger,
restoring mass conservation, and feedback is delayed by the particle's age. The particle's
word of flags and id (3.1) carries its formation time. Stars are drawn colored by age.

Built 2026-11-28 but for the drawing: the slot counter came with stage 3, and the delay (an even
rate over 3 to 40 Myr, the birth in ticks of the window in the flags word's upper 24 bits, the
energy summed per cell in fixed point and turned into heat by the second kick) is checked by
`sf-delay`. Stars are not yet drawn by age.

Added after the six-hour `galaxy-live-ism` run on Unity (2026-11-29, 1 Gyr at 78 pc), whose
delayed supernovae heated cells in blown-out cavities to 10^10 K and set the step: the stars
return `snReturn` (0.1) of their mass with the energy, which caps the temperature at the ejecta's
own, about 2e8 K (test `sn-return`).

### G7.2 Initial conditions

**Built 2026-11-28** (numerics section 28's last part; GPU test `galaxy-live`; presets `galaxy`,
`galaxy-live-ism`), the built-in method only: the galaxy part's `live` draws the disk and bulge
from the static presets' Miyamoto-Nagai and Hernquist densities (not an exponential disk), so the
gas's balance and the damping zone keep their analytic model, with Hernquist's moments in the whole
potential, the gas's pull included. GADGET-style files are not read yet. The two tests are one
(`galaxy-live`: the Q = 2 run serves both), at 156 pc and 625,000 particles, one orbit, to keep the
suite short.

An equilibrium disk and bulge in the static halo:

- built in: Hernquist's (1993) moment method (local Maxwellians from the Jeans equations,
  with the epicyclic approximation and a chosen Q profile), in a worker (`amr/init_worker.ts`
  shows the pattern). Simple, and good enough once the disk relaxes for an orbit;
- loaded: a particle set in GADGET-style HDF5 through the existing HDF5 reader, for models
  made by dedicated tools (AGAMA, GalIC).

The static Miyamoto-Nagai disk and bulge of stages 1 to 3 are replaced by the particles;
the halo stays analytic. Note for the presets: a live disk in a rigid halo forms a bar more
readily than in a live one.

### G7.3 Presets and validation

- **`galaxy`**: live stellar disk and bulge, gas disk, static halo; with and without the
  stage 3 physics. This is the flagship.
- GPU `galaxy-live-hold`: the Q = 2 stellar disk keeps its surface density, scale height
  and dispersion profile for two orbits (measures heating by particle noise).
- GPU `galaxy-swing`: the Q = 1.2 disk grows arms whose amplitude and number are within
  the expected range for swing amplification (the ring diagnostics, extended to particles).

### G7.4 Risks

- **Noise.** 10^4 M_sun particles on 40 pc cells heat the disk and seed arms. `galaxy-live-hold`
  measures it; the remedy is more particles, which memory allows (16 million is 512 MB).
- **Self-force at level boundaries** in the thin disk, where the mesh is refined by height.
  Keeping the stellar disk's scale height inside the finest slab avoids most of it.

## G8. Order of work and gates

1. Stage 1, axisymmetric potential (G4.1), `galaxy-disk`, `galaxy-field`, `galaxy-hold`.
   **Gate A:** angular momentum drift at the planned resolution.
2. Stage 1, spiral term (G4.2), `galaxy-shocks` in 2D then 3D. First public preset and a
   teaching-guide activity.
3. Stage 2 initial conditions and ring diagnostics, `galaxy-gas` on a small mesh, then the
   full mesh on a 24 GB card (a Runpod pod if the desktop is short of memory).
   **Gate B:** cost per orbit and memory per cell, which fix the resolution of stages 3 and 4.
4. Stage 3 cooling, then star formation and feedback, each with its tests.
5. Stage 4: initial conditions (G7.2) on part 1's population, at four million particles.

Revised 2026-11-28: part 1 is built first, through the molecular cloud preset (its step 9,
section 9), so gate C is part 1's. Stage 3's star formation uses part 1's step 10
(stochastic stars) rather than a ledger. Two simplifications for stage 1, found the same day: a rotating frame now exists
(`gravity/rot.wgsl`, `physics.frame`), so the spiral can run in the frame of its pattern, where
its potential does not change with time and most of G4.2 (the clock in 13 shaders, a block's
own time with time bins) falls away, leaving only the amplitude's ramp. And presets are setup
documents of parts now, so the galaxy's potential is a part that a disk part orbits (its
`balanced` profile already sets `exp(-ΔΦ/cs²)` for a softened point mass), not
`problems/galaxy.ts` and `Problem.galaxy`.

## G9. Open decisions

| Decision | Options | Leaning |
|---|---|---|
| Halo form | Logarithmic, Hernquist, NFW | Logarithmic: one parameter for a flat curve, exact difference form |
| Where the galaxy parameters live | `Params`, or a uniform of their own | Decide on reading `packParams` and the bind groups of the 13 callers |
| Rotation of the stage 2 disk | Analytic thin-disk form, or set from the grid's solved field | Analytic first; switch if `galaxy-hold` rings |
| Stage 3 before stage 4, or after | Either | Part 1's step 4 in parallel with stage 3 |
| Mean molecular weight with cooling | Fixed, or the ionizing equation of state | Fixed |

## G10. References

- Cox & Gómez 2002, ApJS 142, 261: analytic spiral arm potential.
- Dalla Vecchia & Schaye 2012, MNRAS 426, 140: stochastic thermal feedback.
- Freeman 1970, ApJ 160, 811: potential of an exponential disk.
- Hernquist 1993, ApJS 86, 389: equilibrium disk initial conditions from moments.
- Kim & Ostriker 2002, ApJ 570, 132: spurs from spiral shocks.
- Kim & Ostriker 2015, ApJ 802, 99: supernova remnant momentum at finite resolution.
- Kim & Ostriker 2017, ApJ 846, 133: TIGRESS, cooling and feedback in a galactic disk.
- Koyama & Inutsuka 2002, ApJ 564, L97: the two-phase cooling function (in the code).
- Miyamoto & Nagai 1975, PASJ 27, 533: disk potential.
- Roberts 1969, ApJ 158, 123; Shu, Milione & Roberts 1973, ApJ 183, 819: galactic shocks.
- Sutherland & Dopita 1993, ApJS 88, 253: cooling of hot gas.
- Toomre 1964, ApJ 139, 1217: disk stability.
- Truelove et al. 1997, ApJ 489, L179: the Jeans condition (in the code).
- Wada & Koda 2004, MNRAS 349, 270: instability of spiral shocks.
- Wang et al. 2010, MNRAS 407, 705: equilibrium gas disks by the potential method.
