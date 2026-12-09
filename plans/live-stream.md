# Plan: watching a cluster run live in the page

Status (2026-12-04): stages 0 and 1 built end to end; the relay runs at stream.astrocrash.net (job and viewer
tested from this machine). Every run's frames are made on the GPU while the run goes on (below): merged and
quantized there, so the page reads back only the records and posts them.

**As built, frames on the GPU (section 2.1).** Adaptive runs (`AmrSim.streamPack`) and uniform
grids (`Sim.streamPack`, sides multiples of 16), in 1D, 2D and 3D, with special relativity, a
magnetic field (Bcc1-3) and species (mass fractions) alike; only a view holding one field
(`viewBaked`) has no frames. A request is planned (`framePlan`, `src/stream/gpu_pack.ts`: the
same leaves, regions and blocks over them as `packFrame`, each with the levels from it down to
its finest leaf) from the mesh the GPU holds when it is packed: on blocks at the end of the
cycle being encoded or at once between cycles (the CPU's tree runs ahead while a re-mesh
waits), on a uniform grid in a submission of its own between the page's batches.

- Pack (`src/stream/pack.wgsl`, included by `amr/field.wgsl` and `render/field.wgsl`, each
  giving the texel of a sample and the cell-centered field): one thread a cell, sampling the
  cells under it at the finest level beneath the block, so a coarser leaf counts by its volume.
  Density, pressure and B by volume; velocity, the passive scalar and mass fractions by mass;
  special relativity's primitives from `sr_prim`. Float32 into a scratch buffer.
- Quantize (`src/stream/quant.wgsl`, `GpuQuantizer` in `src/stream/gpu_encode.ts`): three
  passes, a block's range (a workgroup per block and variable), the frame's range per variable
  (log2 for density and pressure when positive, the error allowed), then each record: SAME
  against what the viewers hold, UNIFORM, QUANT byte planes, RAW. What the viewers hold (in the
  transform) stays on the GPU from frame to frame, matched by block and variable through an
  index the page writes; a record has a slot of its largest size, so the readback is the
  records plus their padding (1 or 2 bytes a value, 12 for SAME). A value not finite in a
  quantized frame: its block goes out RAW, read in a second readback. The records are those
  `FrameEncoder` makes for the same values but for float32 rounding (the held values are
  rebuilt in float32 on the GPU, in double in the viewer: an ulp apart).
- The page assembles the JSON and the records (`GpuFrameEncoder`); it shares the frame count
  with the CPU encoder, and a frame from one clears the other's memory of what was sent.
  `streamFrame` made this way is not in turn with other API calls, so the runner asks for frames
  beside one uncut run call (`runStreaming`); `cpu: true` packs from the snapshot instead.

Checked against the snapshot (the CPU path at 32 bits, exact float32) on 11 setups: adaptive
2D, 3D and 1D; uniform 2D, 3D and 1D; special relativity adaptive and uniform; MHD adaptive and
uniform; species adaptive 2D and uniform 3D. A frame, at once a second (every record SAME, 2 to
8 kB), ten steps, a third (the decoder carried on): the decoded values within 0.5 of the error
allowed everywhere (12 bits), float32 frames from the GPU within 5e-6 of the variable's range of
the snapshot's, the same blocks (an adaptive 1D run once showed the GPU's mesh a re-mesh behind,
as it is until the re-mesh is applied). A frame takes 4 to 13 ms from the request between runs
(3 MB in 3D). End to end, a 1024^2 uniform grid to t = 1.5 with a viewer: frames every 5 s at 64
to 73 ms each, the run never cut (it was stopped for a snapshot each frame before). Its cost to
the run is not measured: wall times of the same run without streaming varied threefold on this
machine (7.7 to 23.6 s) meanwhile. Earlier, merging on the GPU and quantizing on the CPU, the 3D
run of stage 0 (256^3, 2 levels) to t = 2 took 102.2 s with a viewer against 96.9 s without
(5%).

**As built, stage 0.**

- Wire format (`src/stream/wire.js`, plain JavaScript so the relay reads it as it is): a JSON
  part (time, the merged mesh, the variables, counts of blocks at each level) and one record per
  block and variable, of four kinds: SAME, UNIFORM, QUANT (byte planes of 8- or 16-bit integers
  over the block's range, log2 for density and pressure), RAW (float32, for bits above 16 or
  non-finite values). Codec in `src/stream/codec.ts` (section 2.2's steps 1 to 3; the error
  allowed is the variable's range over the frame over 2^bits), with unit tests
  (`tests/unit/stream.test.ts`).
- Job (`src/stream/job.ts`, API `streamHeader`, `streamFrame`, `streamReset`): the frame is
  made from `app.snapshot()` (every leaf read back, the step pipeline drained) merged by
  `streamForView` as a file is, a uniform grid cut into blocks of 16 (`blocksOfUniform`). It
  stops the run while it packs: about 0.5 s for 645 blocks of a 3D run (all five variables).
  Frames made on the GPU (above) replaced this; it remains the check (`cpu: true`).
- Runner (`--stream URL`, token in `SHADEROUS_STREAM_TOKEN`; `tools/stream/streamer.mjs`): run
  calls are cut where a frame falls due (`runStreaming` in `cli.mjs`); the page posts the frame
  to the runner's own server (`/__shaderous-stream/frame`), which deflates it and posts it on.
  No viewers: it asks every 3 s and packs nothing. A failed send waits 2, 5, 15, 60 s; a relay
  that lost the run (409) or a block (400) gets the header again and a whole frame.
- Relay (`tools/stream/relay.mjs`): no dependencies; server-sent events for announcements and
  plain HTTP for frames (open decision 2), gzipped per viewer with SAME for what changed at or
  before the viewer's `since`. The level sent is the least any viewer asks for (each asks the
  finest its own budget holds); the variables the union; the bits the most.
- Viewer (`?follow=URL`, API `follow`, `unfollow`, and "Follow a live run…" at the top of the
  preset menu and the Setup dialog's presets, `src/ui/follow_live.ts`, which turns into "Stop
  following NAME"; picking a preset or applying a setup stops following too; while it follows,
  the address bar holds `?follow=`; a key the relay refuses fails at once;
  `src/stream/follow.ts`): waits for the run
  to appear; builds a one-field view-only mesh from the header and the frame's blocks; bakes
  only the blocks that changed; a field whose variables are held is baked at once, another is
  asked for. A frame whose mesh differs from the one built changes the mesh in place (stage 1,
  below), or rebuilds it (importSnapshot) keeping the viewer's own view settings.
- Found on the way: one-field view-only mode was broken on main since cf8fd88 (the field
  shader's View struct grew to 80 bytes, the bake's uniform stayed 64): fixed in `AmrSim.bake`.

Measured locally (this machine's Ampere GPU, all three at below-normal priority): Kelvin-Helmholtz in
3D at 256^3 with 2 levels, 645 blocks: a frame of all five variables at 12 bits is 26.5 MB
packed, 15 to 18 MB deflated (deflate gains little on the low byte plane); a frame with nothing
changed 44 kB packed, 2 kB deflated; frames every 5 s with one viewer, 18 in a row without a
failure once the relay's keep-alive outlasted the cadence. The viewer followed the run in the
slice and volume views, switched density to pressure without waiting for a frame, and found a
relay restarted under it on its own.

**As built, stage 1 (regions).**

- Viewer (`viewRegion` in `src/stream/follow.ts`): a flat view (slice, projection, 2D) asks for
  the part of the box on the screen, a slab at the slice plane in 3D, down to the level whose
  cells are about a pixel; the volume view asks for the whole box at that level. Rounded out to
  1/64 of the box, sent once the view has held still for two ticks (half a second). The base
  level is now the finest whose tree fits half the device's atlas; the region's level is the
  finest whose blocks, by the region's share of the box, fit the other half. The counts it
  picks by come with the relay's header reply (`caps`, from its last frame), so a viewer that
  joins a run going on asks for that level from the start. Before, it asked for level 0 until
  a frame came, and the first frame shown was the root blocks alone for a whole frame interval
  (10 s at one frame in 10 s). The first viewer of a run has no counts yet, and still starts at
  level 0.
- Relay: takes up to 4 regions a viewer, checked; the job is asked for the union (the same box
  once, at its finest level; at most 16, finest first). Each viewer is served its own mesh: the
  job's leaves graded again to the frame's level and that viewer's regions alone (`regionCaps`
  and `cappedMesh` run in the relay: `src/stream/regions.js` is plain JavaScript, as `wire.js`).
  The relay merges nothing: besides its leaves the job sends the blocks over every finer leaf
  down to the base level (`inner`, the last blocks of its frame; about 1/7 more in 3D), and the
  relay picks each viewer's blocks among them. SAME goes to a viewer for a block it was sent in
  the frame it names as `since`, which the relay remembers per viewer (`?viewer=<id>`).
- Job (`regionCaps` in `src/stream/regions.js`, `capOf` in `streamForView`): each leaf is merged
  to the base level, or to a region's level where its ancestor meets a region, then graded so
  the mesh sent keeps 2:1 balance across faces, edges and corners, around a periodic box (the
  viewer's tree builder would refine to keep it otherwise). Only the children touching a leaf
  count; never finer than the run's own leaves. The frame carries `nodes` (the tree the viewer
  builds, for its atlas budget) and `regions`. Unit tests in `tests/unit/stream_regions.test.ts`.

Run locally (3D Kelvin-Helmholtz, 256^3, 2 levels; the viewer held to base level 0 to make the
regions do the work): the unzoomed slice asked for the slab at z = 0.5 to level 2 and frames
went from 64 blocks to 288; zoomed 4x on a corner, the region shrank to the screen's part of the
slab and frames fell to 106 to 113 blocks (4.3 to 4.6 MB packed, against 11.8 MB).

Mesh changes in place (`AmrSim.setViewMesh`): a frame of another mesh merges and splits the
viewer's tree to it (merging finest first, then splitting coarsest first: the coarser of two
balanced meshes is balanced, so every step is), a leaf in both meshes keeping its slot and baked
field, and only new leaves are baked. The viewer is built with the run's every level and an atlas
half as large again as its first mesh (plus 64 blocks, within the device); a mesh past that, or a
step balance refuses, builds the view again. The decoder and the relay hold records by block
across meshes, so a block unchanged since the viewer's frame goes as SAME whatever else changed.
Run locally as above: 2 builds (the first, and the first region frame, past the first atlas),
then every mesh change in place (5 in 12 frames, the run's own re-meshing and a zoom), drawn
right. The status line now reads the run's levels, not the base level.

**As built, the variables a field reads, and the run's end.** A viewer asks for the variables
its field reads (`fieldVariables`, `src/io/view.ts`): the density alone for density or the
refinement level, with the pressure for temperature, pressure or entropy, one velocity for a
component, B with the pressure for the magnetic fields, and so on; every variable for special
relativity (its fields go through its primitives) and before the run's settings are known. The
job sends the union of what its viewers ask for. A frame made before the job heard of a viewer's
new field lacks what the field reads: the viewer holds it, not shown (`status.waiting`), until
one that has it. When a run ends the runner sends a last frame of where it stopped at once, then
`POST end` with the time, step and why (`Streamer.finish`); the relay announces `end` (and to a
viewer that comes later) and clears it with the next header (a chained job); the viewer has it
in `status.ended`. While the runner writes outputs the steps stop, and the frames with them (a
checkpoint of the double white dwarf, 21,900 blocks and 1.8 GB, took about 12 minutes, the page
saying only "last frame 9 min ago"): before each output it sends `POST status` `{ busy: "writing
a checkpoint at t = 68", t }` (`Streamer.busy`, after the frames queued, a 3 s limit, never
failing the run), and `{ busy: null }` after. The relay announces `busy` (with how long so far,
and to a viewer that comes later) and clears it on null, a header, the end, or a frame of a
later time than `t` (one sent before, arriving late, does not). The page's status bar then says
`following NAME: writing a checkpoint at t = 68, 4 min so far, last frame 4 min ago`, once it has
lasted a second (outputs without a checkpoint take less). Run locally (2D Kelvin-Helmholtz, 512^2, to t = 40, a page following and
switching density, pressure, velocity x): the job asked for rho, then rho and press, then rho
and vel1, never the five; frames of 1024 blocks 547 kB with one variable, 1083 kB with two (five
would be some 2.7 MB); one frame held at a switch; the last frame at t = 40 exactly, step 115895,
and the viewer's status `ended` there.

**As built, the relay on a server.** The relay runs at `https://stream.astrocrash.net/runs/NAME`, behind nginx with a Let's Encrypt certificate, as a systemd service. Its tokens are in a root-only env file. `tools/stream/deploy/README.md` has the files, the setup and how to update it.

The server has one core and 2 GB of memory. The service is capped at 400 MB, which leaves room for about 30 MB frames at the rule of thumb above.

Test (2026-12-04): a local job (2D Kelvin-Helmholtz, 512^2, to t = 20) streamed over the internet to the server, with a headless page on this machine following through the server. Results:
- The page showed the first frame 5.2 s after it began to follow.
- The relay received 197 kB gzipped for a 547 kB frame with one variable, and about 390 kB for a 1083 kB frame with two.
- The page switched fields as before.
- The last frame came at t = 20, and the page's status read `ended` there.
- The relay's memory peaked at 36 MB.

**As built, frames up to 30 a second, over a WebSocket, shared between viewers.**
- **Rate:** the page chooses from 30 fps down to one frame a minute, beside "Follow a live run…". The default is 5 fps (`src/stream/cadence.ts`), and the relay's floor is 33 ms.
- **Job:** it queues its frames to the relay, in order and at most two in flight, instead of waiting for each. It asks what viewers want at most once a second, and skips a frame packed before the run stepped again.
- **Socket:** a page follows over `GET /runs/NAME/socket` (`tools/stream/ws.mjs`, RFC 6455 with no dependency). It says what it wants, asks for "the first frame after N", and gets the gzipped frame the moment the relay has one. That replaces an event, then a fetch, for each frame. Without the socket (an older relay, or a proxy that will not upgrade), the page uses events and fetches as before.
- **Shared replies:** the relay builds each frame's reply once for each set of variables, viewer mesh and frame the viewer holds, and sends the same bytes to every viewer that asks the same.

Measured through stream.astrocrash.net (2D Kelvin-Helmholtz, 512^2, three levels, two pages at 10 fps on sockets):
- The job made 6.3 frames a second, and each page showed 5.1.
- The relay built 155 replies and shared 150 more.

The limit is now the run's own batches. A frame is packed between batches, and an adaptive mesh steps one batch of about 100 ms of GPU time at a time (`src/ui/api.ts` BATCH_MS). Shorter batches while someone watches would move the re-mesh checks, so a watched run would differ from an unwatched one.

At 30 fps the measured limit was the job's upload instead: 2048^2 with four levels gave 7.6 frames a second, about 545 kB each, roughly 4 MB/s.

**As built, frames taken from inside a batch.** The page no longer waits for a batch to end to pack a frame.
- **Tap:** `streamTap({ request, everyMs })` sets a standing request on the run (`src/stream/tap.ts`). As the batch is encoded, the run packs a frame every `everyMs` worth of steps (by the run's measured pace), after a step or at a cycle's end, where every block stands at the same time. Steps that may be taken back (behind an unanswered refinement check, or where the clock may hold) are skipped. Packing only reads the state: runs of 400 to 6000 steps took the same steps and ended with the same diagnostics with and without it.
- **Chained encodes:** `GpuQuantizer` updates what the viewers hold when a frame is encoded, not when it is read back. Several frames in one submission each build on the one before; the last frame's transforms stay on the GPU (`quant.wgsl` `FRAME_PREV`). Packs are read back in the order encoded. A frame that fails resets the stream, and frames packed after it are dropped.
- **Back-pressure:** the page posts frames in order. The runner answers each post once its queue to the relay has room, and the page packs no more while two frames are on their way. The runner asks for the tap again each time it asks the relay what viewers want (once a second), and stops it when no one is watching, at the run's end and before sending a header again.
- **Viewer:** on the socket, the page asks for the next frame as soon as one arrives, before decoding it. It holds at most two frames and shows them spaced by the mean time between arrivals.

Checked (`tapcheck` in the session's scratchpad: 2D Kelvin-Helmholtz, frames at 12 bits decoded one after another as a viewer does): frames came in order with times rising. What a viewer held at the end matched a float32 snapshot of the state to within 0.6 of a quantization step, on a uniform grid (with blocks sent as unchanged) and on three levels.

Measured on an idle GPU, the job alone, 6000 steps per run:
- 256^2 with three levels (160 blocks, 337 kB a frame): a frame costs the run 0.6 ms. The tap gave 28.6 frames a second when asked for 30, and 93 when asked for 100.
- 512^2 uniform (1024 blocks, every one changed each frame, 2 MB for four variables): about 7 to 14 frames a second whatever is asked for. The page's post of each frame takes about 17 ms of its main thread, and at most two frames are on their way. In some runs a frame cost the run about 100 ms rather than 11, unexplained so far.

With a relay on the same machine, two viewers at 30 fps (one with the viewer code before this change, for comparison):
- 512^2 uniform: the job sent 14.2 frames a second, and each page showed 13.1 to 13.2.
- 256^2 with three levels: the job sent 28.0, and each page showed 26.0 to 26.1.

Locally the new viewer only matches the old one: with next to no delay on the link, asking ahead gains nothing. A first version spaced frames by their mean arrival gap with no cap. Arrivals follow the page's own asks, so a slow first frame (the mesh being built) held every later frame back by about half a second. The gap is now capped at the interval the viewer asked for.

**The uniform grid's slow frames.** Two causes, both on the job's page:
- **Posting:** Chrome's `fetch` uploads slowly: a 2 MB frame took 56 to 81 ms from the page to the runner on the same machine, against 11 ms from Node. The run's batch readbacks resolved only after the post, so the run waited on it. A session could also fall into a loop: the slower steps looked, the more often the tap packed (it spaces frames by the measured time per step), and the smaller batches became. In that state 3000 steps took 40 s instead of 1, a frame costing the run 100 to 375 ms.
- **Frames in flight:** at most two, and each spends a batch and its trip to the runner on its way. That held 2 MB frames to 13 a second.

Now frames go from the page to the runner over a WebSocket (`/__shaderous-stream/socket` on the runner's server, `tools/stream/ws.mjs`), with a post as the fallback. A 2 MB frame takes 19 ms. Up to four frames may be on their way, and no more than 32 MB going by the last frame's size. `ws.mjs` now takes binary messages up to a size the server sets. It joins a message's chunks once, not once per chunk, and unmasks a word at a time.

Measured after (512^2 uniform, 2 MB frames, the job alone): over 12 runs a frame cost the run 0 to 11 ms, and no session fell into the loop. Four in flight gave 18 to 25 frames a second when asked for 30.

With a relay on the same machine, two viewers at 30 fps:
- 512^2 uniform (546 kB frames, density only): the job sent 26.5 frames a second, and each page showed 24.0, in two runs out of three. One run gave 13, unexplained.
- 256^2 with three levels: the job sent 31, and each page showed 28.8.
- On the runner, a 546 kB frame took 4 ms to deflate and 9 ms to post, and the relay took 5 to 7 ms on it.

### zstd from the runner to the relay

Codecs on six real frames (KH 512^2, four variables, 2.16 MB packed), Node 22, per frame:

| Codec | Size | Compress | Decompress |
|---|---|---|---|
| deflate 3 (the runner's before) | 1350 kB | 29 ms | 5.1 ms |
| deflate 1 (the relay's gzip for viewers) | 1392 kB | 24 ms | 5.3 ms |
| zstd 1 | 670 kB | 3.7 ms | 2.4 ms |
| zstd 3 | 618 kB | 6.0 ms | 2.7 ms |
| brotli 1 | 675 kB | 4.6 ms | 6.2 ms |

Those sizes flatter zstd: in this KH setup the right half of the box is an exact copy of the left (two whole waves across x), and only zstd's large window (deflate's is 32 kB) finds the copy. On the left half alone (1073 kB packed; times scaled to a whole frame):

| Coding | Size | Compress |
|---|---|---|
| gzip 1 | 694 kB | 25 ms |
| gzip, Huffman only | 919 kB | 13 ms |
| zstd 1 | 665 kB | 7 ms |
| 2D prediction (MED), then gzip 1 | 503 kB | 22 ms |
| 2D prediction, then gzip RLE | 567 kB | 11 ms |
| 2D prediction, then zstd 1 | 518 kB | 6 ms |

So on data without copies zstd is about as small as gzip, only faster. The low byte plane is noise to a byte-wise coder (8.00 bits a byte) until each cell is predicted from its neighbours: with the median predictor of LOCO-I (left, up, up-left) inside each block, 28% smaller.

The runner sends zstd at level 1 (for the speed) when the relay names it in its reply to the header (`encodings`; Node 22.15 or later at both ends), and deflate otherwise, so old relays and old runners still work. Locally at 512^2 and 30 fps (density only): the job sent 27.5 frames a second, each page showed 24.7, and the relay received 192 kB a frame.

Chrome 158's `DecompressionStream` takes gzip and deflate only (no zstd, no brotli), so the relay still gzips what it serves. zstd there would need a decoder in the page (fzstd in plain JavaScript, zstddec in WebAssembly) for speed alone, not size.

### Predicted integers (PRED records)

A PRED record is a QUANT record whose integers are each replaced by the difference from the median predictor of LOCO-I (left, up, up-left within the block; rows run on across a 3D block's slices), modulo 2^bits and zigzagged, so it fits the same planes. Its head's u16 holds bits | row << 8, so the record says its own row length. The GPU makes them in a pass after qcode (`qpred`, the block's integers in workgroup memory: blocks of up to 4096 cells); the CPU encoder with `predictRecord`. What the viewer holds is unchanged: the same integers, decoded.

The job predicts only when every viewer says it can undo it (`pred` in its wants; the relay's interest says `pred` when all do). An older relay never says it, and an older page watching turns it off for all.

Checked on the GPU, the same state packed with and without: identical values decoded, for 2D at 8 and 12 bits, 3D (16^3 blocks) and three levels. Sizes of whole frames (four variables):

| Run | Plain, gzip 1 | Predicted, gzip 1 | Plain, zstd 1 | Predicted, zstd 1 |
|---|---|---|---|---|
| KH 512^2, 12 bits | 1268 kB | 864 kB | 605 kB | 460 kB |
| KH 64^3, 12 bits | 1131 kB | 946 kB | 435 kB | 461 kB |
| KH 256^2, three levels | 183 kB | 149 kB | 85 kB | 83 kB |
| KH 256^2, 8 bits | 102 kB | 63 kB | 95 kB | 59 kB |

(zstd's figures again include the copied half of the box, which prediction can make it miss.) Undoing it costs the viewer about 5.5 ms more per million cells (a 2 MB frame decodes in 31 ms instead of 25, warm). Locally at 512^2 and 30 fps (density only), the relay received 153 kB a frame instead of 192 kB, and each page showed 25.8 frames a second; with a page of the older build watching too, frames went plain (191 kB), and both showed 26.2.

### Precision from the frame and the viewers' colour ranges

Sending only the bits that changed since the last frame (temporal deltas) was measured first, and is useless at the live cadence: KH 512^2 frames 0.2 s apart change in nearly every cell by more than a step of 12 bits, so the differences cost as much as the values.

What does help is not quantizing a quiet block finer than the rest of the frame. A block's 12 bits of its own range give a block whose values span 1e-4 of the frame's range steps 1e-4 times finer than any other block, which no display can show. Now each variable has a frame-wide error allowed, eps = (frame's range) / 2^bits, in the transform (log2 for density and pressure when positive). A block is quantized with step max(blockRange / L, 2 eps), its record's hi widened to lo + step L, so decoders are unchanged. Tests for SAME and UNIFORM use the same eps.

To avoid banding where a viewer's colour range is narrower than the frame's, each viewer tells the job the range it shows (`ranges` in its wants: `{var: [lo, hi, log]}`), for a field that shows one variable as it is (density, pressure, the velocity components; not relativistic runs, not the projection view). A variable a field computes from is sent as `null`: the block's own precision, as before. A variable the field does not read is left out: the frame's eps. The page snaps its range to a grid of a quarter of its width or less, so wants change only when the range does by that much. The relay merges per variable: any `null` wins, otherwise the lists are joined (16 at most), and a viewer that sends no `ranges` makes all its variables `null`. The job uses eps = min(frame eps, the finest any range needs), and never refines past the block's own 12 bits. Without `ranges` at all (an older relay or job), every block keeps its own precision.

Measured at KH 512^2, 12 bits, the GPU and CPU encoders agreeing: frames shrank by 53 to 57% (582 to 271 kB after zstd, four variables), and the worst errors matched the theory: 3.7e-4 in log2 with no ranges, 1.8e-4 with density shown over the middle half of its range on a log scale, 20/4096 on a linear scale [0, 20]. On the wire, with a page showing density, about 750 kbit a frame instead of 1275 (41% less). A manual colour range reaches the relay 0.1 to 0.2 s after it is set, and a range 0.01 wide around density 1.5 shades smoothly, without bands.

### The page while following

- Run turns into Pause while a run is followed, and into Follow once paused. Paused, the page asks the relay for nothing: its socket (or events) closed, its wants no longer renewed, so the relay forgets the viewer at once. Its field can still change, baked from what is held. Follow loads the header again (the run may have started afresh) and goes on from what is held. Step and Reset stay off.
- The status bar says `following NAME: last frame 0.2 s ago, 5.2 frames/s, 1.6 Mbit/s` (over the last 3 s, bytes as they came on the wire, gzipped), `paused, last frame N s ago`, `connecting to NAME`, what holds the run up (`writing a checkpoint at t = 68, 4 min so far`), the run's end, and the relay's error, if any. Never "paused" for the page's own run.
- A link with `?follow=` no longer builds its preset's run first (it waits, as with Autoload off, until the first frame builds the view). Before, a page compiled the preset's 51 compute and 13 render pipelines, then the view's.
- The preset menu says `Following NAME` (an entry under Your setups), not the first preset; picking it again goes on following, any other stops.
- A chip under the status line says `Waiting for the first frame from NAME…`, or `Waiting for pressure from NAME…` after the field changes and until a frame with its variables has been baked (`Follower.waiting()`); paused, that the field comes when following goes on. The range moved at once before: only the picture waited.
- Changing the field took 1.3 to 2.2 s to show (run locally, KH 512², a frame each 200 ms), now 0.3 to 0.9 s:
  - The page noticed the menu only between frames being baked, and every 250 ms: up to 1.3 s. It now asks within 100 ms, even mid-bake.
  - The job asked the relay what the viewers want once a second. The relay's reply to each frame now carries a hash of the wants (`wants`); when it changes the job asks at once (`Streamer.wake()`, which also ends the sleep of the loop that ticks).
  - The run that was going when the first frame said the frames are packed on the GPU stayed in pieces cut a second long for the whole run (the rest of a 120 s `--wall` here): the tap's request changed only between pieces. That run now goes on uncut, ticked beside (`runBeside`).
  - A tick waiting for room in the relay's queue no longer puts off asking for the wants.
  - Left: the frames already packed for the old request (up to four in flight) and the frame cadence. The first switch, 5 s after a viewer opens on the same machine as the job, could still take 2 to 5 s: the job's Node stalled for up to 2 s while the viewer compiled its pipelines (a CPU profile: the process not scheduled, not busy).
- The view asked for the solver's pipelines it never runs: 44 compute pipelines, 2.4 s of compiling on a cold cache, the slowest the update (1.6 s), the point-mass sums (1.1 s) and the prediction (0.6 s). A view (`viewOnly`, so also a checkpoint opened for viewing) now builds no prediction or update, no time bins, and no point-mass passes unless the run has point masses (or a frame following a binary): 15 compute pipelines, 0.77 s (KH 256², following). The slowest left is the assembly (0.64 s), which fields with derivatives need; the correction, brush, clock and refinement flag are still built (bound in many places) and never run.
- The header (`streamHeader`) no longer captures the run's state. It took the whole snapshot (every leaf read back, every cell's primitives and pressure worked out on the CPU) and kept only its grid, time and metadata. On the 4096^3 white dwarf run (20,280 blocks, Helmholtz equation of state) the job sent it again after the relay restarted, and the run stood still 6.75 minutes. It now comes from the mesh tree and the clock (`captureHead`, io/capture.ts): the same header, field for field, in 5-17 ms where the snapshot took 5.5-5.9 s (the binary, 512^3 with 3 levels, 428 blocks, on this machine). Checkpoints written through the reshaped `capture()` are unchanged but for the build.
- The relay held about six times a frame: frames of 100 MB unpacked (50,176 blocks, four variables) kept it at 580-590 MB, peaks of 870 MB, against a cap of 400 MB on its 2 GB server, and on dwd-run7 it swapped. Each record was copied out of the frame on its own (200,000 small buffers, their keys, and some 250 MB freed but not given back), and each reply was built whole before it was gzipped. Now records stay in the frame they came in (`RecordStore`, tools/stream/store.mjs), keyed by block; what is left of a frame less than half still current is copied together, so the store holds at most about twice its records. Replies are gzipped from their parts 4 MB at a time (`gzipParts`: deflate runs flushed to a byte boundary, the CRC-32 carried along), the same size as before. Measured with the same frames: 330-340 MB steady, peaks of 560 MB.

Next: a job on a pod streaming to it.

Per viewer, run locally (the same job, the page zoomed on one corner of the slice, a second
viewer in Node asking for the opposite corner): the job sent the union, 144 blocks with the
blocks over them; the page was served 120, the second viewer 78 (641 kB at 12 bits for density),
and a frame with nothing changed 1.9 kB to each.

Goal: a large Shaderous run on a cluster GPU (Unity, a Runpod pod) is watched while it runs from
any number of browsers running Shaderous, through a relay on a public web server. Nothing goes
through files: the running job packs what viewers are looking at straight from its GPU and
streams it. Each viewer gets only what its own view needs, and the relay tells the job what is
being looked at, so the job packs only that. Other codes (Athena++ and the like) come later,
first through their files, then in situ.

Shaderous on both ends makes the first step simpler than a general tool would be: the viewer
receives the run's setup document, so it knows the problem, the equation of state, the species,
the point masses and the box exactly, and the field it is sent is what its own menus would show.
The viewer's display is view-only mode (docs/architecture.md, "Viewing a checkpoint too large to run": `SimConfig.viewOnly` and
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
thousand blocks, tens of MB before the savings of section 2.2. A step takes 0.6 to 1.9 s there, and a
viewer wants a frame every few seconds to a minute, so a frame of that size every 10 s is a few
MB/s: fine from a pod, and Unity reaches the internet too and uploads 20 to 30 MB/s on one connection (section 2.6). Stage 1 brings the finest levels in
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
- **Out**: each block quantized as section 2.2 says, packed block after block into one storage
  buffer, copied to a mappable one. The tree for the frame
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

### 2.2 Compression

The level cap is the largest saving. After it, in order of what each gives for its work:

1. **Blocks that carry nothing new** (lossless). A block whose values are all the same to within
   the precision sent (the low-density background around the double white dwarf, most of its
   box) goes out as one number. A block unchanged since the last frame sent for the same request,
   to within that precision, goes out as "same" (most blocks far from the action, at a cadence of
   seconds). Both are found in the pack pass, so they shrink the readback too, not only the
   network. Unchanged blocks need the job to keep, per request, the last frame sent: one coarse
   frame's worth of GPU memory, taken from the headroom with the merge's scratch atlas.
2. **Reduced precision with a chosen error** (lossy). Each block sends its minimum and maximum
   (in log for positive fields, as view-only's atlas does) and N-bit integers between them. A
   colour map has 256 levels, so 10 to 12 bits of a block's own range are invisible in a slice
   or a volume render; the error is exactly half a quantization step, and known. Precision is
   part of what a viewer asks for, with field and level: a display asks for 12 bits (the
   default), a viewer probing values or plotting a profile for more, up to half or single
   precision. Half precision alone (about three significant digits) is the fallback for a block
   whose range is too wide for the bits asked (a shock inside it), so no block loses more than
   half precision would.
3. **Lossless coding of what is left**. Raw floats deflate poorly (10 to 30%: their low mantissa
   bits look like noise); small integers from step 2 deflate much better, and better still after
   a byte shuffle (all high bytes, then all low bytes, as Blosc does) or a difference from the
   neighbouring cell (as fpzip does). The runner does this with Node's zlib, on CPU the job
   leaves idle; the viewer undoes it with the browser's own `DecompressionStream` (gzip and
   deflate everywhere; zstd or a predictive coder would need a WebAssembly decoder).
4. **A float compressor, later: ZFP**. It codes floats in cubes of 4^3 cells, exactly 64 to a
   block, with fixed-rate and fixed-accuracy modes and a CUDA version; at the errors a display
   allows, published ratios are 10 to 50. SZ (prediction and error-bounded quantization, cuSZ on
   GPUs) is the alternative. It needs a WGSL port, or coding on the CPU after readback, and a
   WebAssembly decoder in the viewer: worth it if 1 to 3 measured on a real frame fall short.

Stage 0 does 1 and 2 in the pack and 3 in the runner. The first measurement after it works: the
ratio on a double white dwarf frame, by step, and what each costs in GPU time.

### 2.3 The runner (on the cluster)

- `cli.mjs --stream <relay url>` with the token in an environment variable (not on the command
  line, where `ps` and Slurm show it). The page posts each packed frame as binary to the
  runner's own local HTTP server (the one that already serves files to the page,
  `session.mjs`), not through `page.evaluate` (whose base64 chunks are how `snapshotOut` moves a
  whole state, too slow for this).
- The runner keeps one outgoing WebSocket to the relay: sends the run's header once (setup
  document, build version, box, units) and then frames, compressed (section 2.2); receives what viewers want
  (section 2.5) and hands it to the page. If the relay is unreachable it retries with backoff and
  the run goes on; streaming never stops or slows the run.
- The chained Slurm jobs (`dwd.sbatch`) pass `--stream` on, so a viewer follows a run across its
  segments; a new segment sends its header again.

### 2.4 The relay (public server)

- Node, one process: the job connects with its token; viewers connect with a link token of their
  own (a run need not be public). Several runs at once, each by a name.
- Keeps the header and the latest frame (and the last few, so a viewer joining sees something at
  once and can scrub back a little), and forwards each new frame to the viewers that asked for
  that field and level.
- Keeps the viewers and what each wants, and sends the job the union: the fields asked for, the
  finest level cap any viewer can hold, the most bits any asks for, the shortest cadence (bounded below by the job's own
  minimum). No viewers: the job packs nothing.

### 2.5 The viewer (the page)

- `?follow=<relay url>/<run>` (and the API and MCP: `follow(url)`): reads the header, builds a
  view-only `AmrSim` for the run's setup, and fills it from each frame. Run, Step and Reset are
  disabled as in view-only mode; the summary says "Following <run>, t = ..., to level L of M".
- What the viewer asks for: its field (changing the field menu asks for another), its level cap
  (the finest its budget holds, from `AmrSim.viewBlockBytes`, as view-only computes), its
  precision (section 2.2), its
  cadence (a paused viewer asks for none and keeps the frame it has).
- Needed in the client: replacing the whole tree and its blocks of a view-only `AmrSim` from a
  frame without rebuilding the device objects (today a view load builds the atlas once); blocks
  whose tree position did not change are written in place.
- Between frames the display may blend the two latest where the tree did not change, so
  playback is not a slideshow.

### 2.6 Where the cluster connects from

Runpod pods reach the internet. So do Unity's compute nodes, checked 2026-12-04 with `curl`
from short `srun` jobs on login8, `umd-cscdr-cpu001`, `uri-cpu075` (`cpu`), `gypsum-gpu002`
(`gpu-preempt`, M40) and `uri-gpu006` (`gpu-preempt-highvram`, A100 80 GB): HTTPS and plain
TCP on arbitrary ports (8080, 9443, through portquiz.net) answer, with no proxy set and none
needed. Compute nodes leave through NAT, all from one public address (205.172.168.145); Unity's
security statement puts every node that does not serve the world behind NAT. So the runner
connects to the relay directly, and nothing on Unity's side has to change; inbound connections
to a job are not possible, which this design never needs (the job always dials out). Apptainer
shares the host's network by default, so the container changes nothing; to confirm on the first
streamed run. Upload, measured the same day by POSTing 100 MB of random bytes to
speed.cloudflare.com (a nearby edge, so this is the campus's way out, not the path to a relay
far away): login8 24 and 31 MB/s on one connection; `gpu058` (`gpu-preempt-highvram`) 29, 22
and 14 MB/s on one, 81 MB/s on four together; `gypsum-gpu074` (`gpu-preempt`) 38, 29 and 32
MB/s on one, 72 MB/s on four. So one connection carries about 20 to 30 MB/s, and varies with
the load from others: a compressed frame of tens of MB takes one or two seconds, and a frame
every 10 s uses a tenth of one connection. Several connections would help only if frames grow
past that; a relay far from Massachusetts will see less. Unity's acceptable-use policy forbids jobs that scrape the internet or trip
malicious-traffic detectors; one long-lived connection to our own server is neither, but if the
stream grows large, a note to hpc@umass.edu is courteous.

### 2.7 Testing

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
3. ~~Whether the default precision is 12 bits of each block's range or a fixed error relative to
   the viewer's colour range.~~ Decided: no finer than the frame's error, or than the viewers'
   colour ranges need ("Precision from the frame and the viewers' colour ranges", above).
4. Whether the viewer must run the job's build: the field arrives baked, so a different build
   mostly works; the header carries the version and the viewer says when it differs.

## 10. Order of work

1. The GPU merge and pack in `AmrSim`, with its unit test against `readForView`; its cost on the
   2048^3 double white dwarf locally (fewer levels) and on a pod.
2. The relay, the runner's `--stream`, the follow mode, all on localhost.
3. A run on a pod watched from here; then Unity (it reaches the relay directly: section 2.6).
4. View-only's region at full resolution (issue #22) for local files, then stage 1.
5. Stage 2, then stages 3 and 4 as other codes are wanted.
6. `docs/` and the CHANGELOG at each stage that ships.
