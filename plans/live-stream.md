# Plan: watching a cluster run live in the page

Status (2026-12-04): an idea, nothing built.

Goal: a large Shaderous run on a cluster GPU (Unity, a Runpod pod) is watched while it runs from
any number of browsers running Shaderous, through a relay on a public web server. Nothing goes
through files: the running job packs what viewers are looking at straight from its GPU and
streams it. Each viewer gets only what its own view needs, and the relay tells the job what is
being looked at, so the job packs only that. Other codes (Athena++ and the like) come later,
first through their files, then in situ.

Shaderous on both ends makes the first step simpler than a general tool would be: the viewer
receives the run's setup document, so it knows the problem, the equation of state, the species,
the point masses and the box exactly, and the field it is sent is what its own menus would show.
The viewer's display is view-only mode (`plans/view-only.md`: `SimConfig.viewOnly` and
`viewBaked`, one field baked per block, nothing stepped), fed from the network instead of a file.

### Non-goals

- Steering: viewers never change the physics, the refinement or the time step. They change only
  what the job packs for them.
- Images rendered on the cluster (what ParaView Web and trame do). Each viewer renders, slices
  and probes on its own GPU.
- Replacing the job's own outputs: screenshots, checkpoints and `diag.jsonl` go on as now.
- Exactness: a viewer sees the run at the cadence and resolution it asked for, in half
  precision. Numbers that matter come from the job's own diagnostics and checkpoints.

| Stage | What it adds |
|---|---|
| 0 | Live from a Shaderous job: the whole box, one field, to a level cap; job, relay and viewers |
| 1 | Regions: each viewer's view decides the blocks and levels; the relay serves and caches by the union of views |
| 2 | Fork: continue the run here from the latest frame, at lower resolution |
| 3 | Other codes through files (an `.athdf` watcher); AthenaK's format |
| 4 | Other codes in situ (ADIOS2, Ascent) |

Stage 0 is the first useful thing: watch a 2048^3 double white dwarf from a laptop. Stage 1 makes
the finest levels reachable and many viewers affordable.

## 1. Sizes

The double white dwarf at 2048^3 on Unity holds 23,000 to 28,000 blocks of 16^3 cells. One field
plus density in half precision (what view-only's baked atlas holds, rg32float there) is 16 kB a
block: 380 MB for every leaf, too much to send every frame. Merged to level 3 of 5 it is a few
thousand blocks, tens of MB, deflated perhaps by half. A step takes 0.6 to 1.9 s there, and a
viewer wants a frame every few seconds to a minute, so a frame of that size every 10 s is a few
MB/s: fine from a pod, to be checked from Unity (section 4). Stage 1 brings the finest levels in
only where someone looks: a slice across the whole box at full resolution is the blocks the plane
crosses, 2048^2 x 16 cells x 4 bytes, 270 MB at level 5, and a fraction of that at the level a
1920-pixel screen resolves.

## 2. Stage 0: live from a Shaderous job

### 2.1 Packing on the GPU (the job's page)

- **What**: for a frame, the leaves' field (any the field menu offers, the derived ones too) and
  density, at most at level L. Leaves finer than L are merged to their ancestor at L first. The
  running tree keeps nothing in parents (`amr/tree.ts`: coarse data is restricted on the fly), so
  the merge is a GPU pass into a scratch atlas of the ancestors needed, finest level first, with
  view-only's rules (density and pressure by volume, velocities and scalars by mass, species by
  mass), and the field is baked after merging, from the merged primitives (a temperature from
  averaged density and pressure, not an average of temperatures), as `readForView` then
  `amr/field.wgsl` `bake` do for a file.
- **Out**: half precision (log for positive fields, the choice view-only's atlas makes), packed
  block after block into one storage buffer, copied to a mappable one. The tree for the frame
  (level and position of each block sent) is small and comes from `BlockTree` on the CPU.
- **Never stalls the run**: the pack is encoded between steps, after the step's own work, and
  read back with `mapAsync` while stepping goes on, as the pipelined re-mesh checks are; while a
  frame is still being read or sent, the next one is skipped. Unlike `readLeaves`, it does not
  `closeCycle` or `flush`, so it does not end a batch of steps. With time bins on, a frame is
  taken only where all bins are in step.
- **Also in a frame**: time, step, the field's range, point masses and sinks, light particles
  (positions, decimated past a cap), the diagnostics line `diag.jsonl` gets.
- **Cost to measure**: the pack's GPU time and its copy against the step (target: under 1% at
  the frame cadence), and the scratch atlas's memory against the run's budget (target: taken
  from the headroom, never shrinking the blocks the run may hold; refused with a message when
  there is none).

### 2.2 The runner (on the cluster)

- `cli.mjs --stream <relay url>` with the token in an environment variable (not on the command
  line, where `ps` and Slurm show it). The page posts each packed frame as binary to the
  runner's own local HTTP server (the one that already serves files to the page,
  `session.mjs`), not through `page.evaluate` (whose base64 chunks are how `snapshotOut` moves a
  whole state, too slow for this).
- The runner keeps one outgoing WebSocket to the relay: sends the run's header once (setup
  document, build version, box, units) and then frames, deflated; receives what viewers want
  (section 2.4) and hands it to the page. If the relay is unreachable it retries with backoff and
  the run goes on; streaming never stops or slows the run.
- The chained Slurm jobs (`dwd.sbatch`) pass `--stream` on, so a viewer follows a run across its
  segments; a new segment sends its header again.

### 2.3 The relay (public server)

- Node, one process: the job connects with its token; viewers connect with a link token of their
  own (a run need not be public). Several runs at once, each by a name.
- Keeps the header and the latest frame (and the last few, so a viewer joining sees something at
  once and can scrub back a little), and forwards each new frame to the viewers that asked for
  that field and level.
- Keeps the viewers and what each wants, and sends the job the union: the fields asked for, the
  finest level cap any viewer can hold, the shortest cadence (bounded below by the job's own
  minimum). No viewers: the job packs nothing.

### 2.4 The viewer (the page)

- `?follow=<relay url>/<run>` (and the API and MCP: `follow(url)`): reads the header, builds a
  view-only `AmrSim` for the run's setup, and fills it from each frame. Run, Step and Reset are
  disabled as in view-only mode; the summary says "Following <run>, t = ..., to level L of M".
- What the viewer asks for: its field (changing the field menu asks for another), its level cap
  (the finest its budget holds, from `AmrSim.viewBlockBytes`, as view-only computes), its
  cadence (a paused viewer asks for none and keeps the frame it has).
- Needed in the client: replacing the whole tree and its blocks of a view-only `AmrSim` from a
  frame without rebuilding the device objects (today a view load builds the atlas once); blocks
  whose tree position did not change are written in place.
- Between frames the display may blend the two latest where the tree did not change, so
  playback is not a slideshow.

### 2.5 Where the cluster connects from

Runpod pods reach the internet: the first target. Whether Unity's compute nodes do is to be
checked (`curl` from a GPU job); if not, the runner connects through an SSH tunnel to a login
node opened by the job script, or the relay is reached through a proxy on the login node.

### 2.6 Testing

Locally first: a job run by `cli.mjs` on this GPU, the relay on localhost, viewers as pages on
another port (the shared dev server reloads pages on edits: GPU tests run on a static build).
Unit tests: the GPU merge against `readForView`'s CPU merge on the same state (mass, momentum,
scalar kept to 1e-4, as view-only's tests); a frame's blocks against `slice` of the run. Then a
pod, then Unity.

## 3. Stage 1: regions

What a viewer asks for, sent when its view changes (debounced) and renewed while it stays:

- **Region**: for a slice or projection, the blocks the visible area crosses; for the volume
  view, the blocks inside the view frustum (much more: it needs every line of sight). A margin
  around the view hides small pans.
- **Level**: the finest whose cells are at least about a screen pixel. Finer is wasted.
- **Field and cadence**, as in stage 0.

Requests name a region and a resolution, not block ids: the tree changes between frames as the
mesh refines. The relay rounds requests to blocks, takes the union across viewers and sends it to
the job, which packs those blocks at those levels (the stage 0 merge, by region). The coarse
whole box at a low cadence stays in the set while anyone watches, so a viewer that moves
somewhere new has something to show at once and refines when its blocks come. Several viewers
asking for the same block get the same cached piece. Viewers that stop renewing expire.

In the client this is view-only stage 4's "region at full resolution" (issue #22), fed from the
network: blocks added and replaced inside a coarse whole, and dropped when they leave the view
and the budget is full. Building that for local files first is a natural way in.

A cap in the job: at most so many MB a frame; past it, the lowest-priority requests (finest
levels first, then the least-watched regions) are dropped.

## 4. Stage 2: fork

The latest frames are the run's state, so "Run from here" applies: continue it in this page at
the resolution that fits, for what-if tests while the big run goes on. That needs the primitives,
not one baked field: a fork asks the job for a frame with all of them (once, at the level cap
that fits here), as a snapshot `loadSnapshot` takes.

## 5. Stage 3: other codes, through files

The relay and the viewer stay; the job side is replaced by an uploader on the cluster that
watches a run's output folder for new `.athdf` files and sends them (a login or data-transfer
node; only outgoing connections). The relay merges each file (`readForView`, in Node) into the
frames stage 0 defines, for the fields viewers ask, and with stage 1, by region. The header is
built from the file's metadata. AthenaK writes its own binary format, so a reader for it.

## 6. Stage 4: other codes, in situ

A hook in the other code: every N steps rank 0 fetches the union of views from the relay and
broadcasts it; each rank packs its blocks in the region at the level asked and sends them.
Rather than a new transport, write through ADIOS2 (SST within the site, DataMan over the wide
area, with ZFP compression) or Ascent's Conduit model, so codes that already speak one of these
(AMReX codes such as Nyx and Castro build with Ascent; PIConGPU streams through openPMD and
ADIOS2) feed the relay through one consumer on the login node. Athena++ has none of these: a
user output in its problem generator, or a small patch.

## 7. Security and cost

- The job's and the viewers' tokens are separate; the job's never reaches a page.
- Viewers influence what the job packs, so requests are capped per viewer and the relay, not a
  viewer, decides the union; the job bounds the cadence and frame size whatever it is asked.
- The relay's egress is the running cost; it scales with what viewers look at, not with the
  run's size.

## 8. Precedents

In situ tools exist but none serves raw, view-driven data to many browsers that render it:

- ParaView Catalyst and VisIt libsim: an adapter in the code; pipelines run in the code's
  processes; a desktop client can attach to the running job. Mostly engineering and lab codes;
  VisIt is used on Enzo and FLASH files after the run.
- Ascent (LLNL, ALPINE): light, GPU-native in situ rendering and extracts; used with Nyx on
  Summit (sampling that keeps halos).
- ADIOS2 (ORNL): I/O with file or streaming engines; SST within a site, DataMan across sites
  (KSTAR fusion data from Korea to US analysis).
- libyt: yt and Jupyter inside GAMER and Enzo; data stays in the simulation's memory and a
  remote client asks for what it wants, the closest in spirit.
- ParaView Web and trame: ParaView in a browser, by streamed images.

## 9. Open decisions

1. Whether the page talks to the relay itself (a WebSocket from Chromium) instead of through the
   runner: one hop fewer, but the token would be in the page, and the runner already handles
   retries, the cluster's network and the chained jobs.
2. Frames to viewers over the WebSocket, or announced on it and fetched by HTTP (which caches
   and proxies more easily, and suits stage 1's shared pieces).
3. Deflate in the runner (Node's zlib, CPU the job does not use) or in the page
   (`CompressionStream`); or no compression of half floats at all, if it gains little.
4. Whether the viewer must run the job's build: the field arrives baked, so a different build
   mostly works; the header carries the version and the viewer says when it differs.

## 10. Order of work

1. The GPU merge and pack in `AmrSim`, with its unit test against `readForView`; its cost on the
   2048^3 double white dwarf locally (fewer levels) and on a pod.
2. The relay, the runner's `--stream`, the follow mode, all on localhost.
3. A run on a pod watched from here; then Unity, with whatever section 2.5 finds.
4. View-only's region at full resolution (issue #22) for local files, then stage 1.
5. Stage 2, then stages 3 and 4 as other codes are wanted.
6. `docs/` and the CHANGELOG at each stage that ships.
