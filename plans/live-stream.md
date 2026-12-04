# Plan: watching a cluster run live in the page

Status (2026-12-04): an idea, nothing built.

Goal: a simulation running on a cluster (Athena++, or another code that writes the same blocks)
is watched while it runs from any number of browsers running Shaderous, through a relay on a
public web server. Each viewer gets only the data its own view needs, and the relay tells the
simulation what is being looked at, so that the simulation writes only that.

The client half mostly exists: `io/athdf.ts` reads Athena++ checkpoints, and view-only mode
(`plans/view-only.md`, `SimConfig.viewOnly` and `viewBaked`, API `viewAthdf(url?)`) shows a file
too large for this device by merging its fine blocks to a level that fits, holding one field.
Following a run is, at first, that loader applied to each new frame.

### Non-goals

- Steering: viewers never change the physics, the refinement or the time step. They change only
  what the simulation writes out for them.
- Images rendered on the cluster (what ParaView Web and trame do). The point is that each viewer
  renders, slices and probes on its own GPU.
- Replacing the simulation's own outputs and checkpoints: those go on unchanged.

| Stage | What it adds |
|---|---|
| 0 | Prototype: whole frames from a folder watcher, a relay that stores them, a follow mode |
| 1 | Tiles: the relay cuts frames into blocks; viewers fetch a coarse whole and the blocks in view |
| 2 | Interest: viewers say what they show; the relay serves and caches by the union of views |
| 3 | The simulation hook: the code writes only the blocks in the interest set |
| 4 | Fork: continue the run here from the latest frame, at lower resolution |

Stage 0 is the first useful thing (watch a run, coarse). Stage 1 makes it affordable for many
viewers. Stage 3 removes the cost of whole dumps on the cluster's side.

## 1. Why not whole frames

A 512^3 dump of five float32 variables is 2.7 GB; a 1024^3 one, 21 GB. The 3.5 GB magnetized
checkpoint in `plans/view-only.md` opens at level 3 of 5 in the default 2.5 GB budget, so most of
what would be sent is merged away on arrival. Whole frames serve one viewer on a fast link, at a
cadence of minutes. Sending only what the view shows, at the resolution its pixels resolve,
divides that by tens to thousands: a slice across the whole of a 1024^3 run needs the finest
level (1024 cells across fewer than 1920 pixels), but only the blocks the plane crosses, 16
cells thick: one field of it in half precision is 1024^2 x 16 x 2 bytes, 32 MB, against 21 GB.
Zoomed out in a 3D view, coarse levels suffice and it is less again.

## 2. Pieces

1. **Uploader** (on the cluster). Compute nodes usually cannot reach the internet, so it runs on
   a login or data-transfer node and only opens outgoing connections (no firewall changes). In
   stages 0 to 2 it watches the run's output folder for new `.athdf` files and sends them; no
   change to the simulation. Cluster rules on long-lived processes on login nodes vary: a cron
   job running the upload, or a data-transfer node, is the fallback.
2. **Relay** (public server; Node, like the rest of the tooling). Accepts frames with a token;
   keeps the latest few; tells connected viewers when a frame arrives (WebSocket, or server-sent
   events with plain HTTP fetches for the data); from stage 1 serves blocks; from stage 2 keeps
   the viewers and their views, and publishes the interest set.
3. **Follow mode** (the page). `?follow=<relay url>`, an API call and an MCP tool: loads each new
   frame through the view-only path, with the time slider over the frames received.

## 3. Stage 0: prototype

- Uploader: a shell loop (`inotifywait` or polling, then `curl` of each new file) or a short
  Python script.
- Relay: one upload endpoint, one announce channel, files served whole (with HTTP range support,
  which the view-only reader can use later).
- Page: on each announcement, `viewAthdf(url)` of the new frame, keeping the camera, field and
  colour range. Frames arrive minutes apart, so a full reload is acceptable here.
- Between frames, the display may blend the two latest (same tree only), so playback is not a
  slideshow.

## 4. Stage 1: tiles

- The relay reads each frame once and writes it as tiles: one per block (level and logical
  position, as `BlockTree` keys them) and variable, in half precision (log for positive fields,
  as decided for view-only's atlas), compressed. Plus the tree and the metadata as a small JSON.
- A viewer first fetches the tree and a coarse version of the whole domain (merged to a level
  chosen from its budget: what view-only computes today), then the blocks of the region in view
  at the level its pixels need, replacing their ancestors. This is view-only stage 4's "region at
  full resolution" (issue #22), fed from the network instead of an open file; building that
  first, for local files, is the natural way in.
- Needed in the client: adding and replacing blocks in a view-only `AmrSim` without rebuilding
  it (today a view load builds the atlas once), and dropping blocks that left the view when the
  budget is full.
- Several viewers asking for the same block get the same cached tile.

## 5. Stage 2: the interest set

What a viewer asks for, sent when its view changes (debounced) and renewed while it stays:

- **Region**: for a slice or projection, the blocks the visible area crosses; for the volume
  view, the blocks inside the view frustum (much more: the volume view needs every line of
  sight). A margin around the view hides small pans.
- **Level**: the finest whose cells are at least about a screen pixel. Finer is wasted.
- **Variables**: the field shown and what it is derived from (temperature needs density and
  pressure; the volume view's density cut needs density, as view-only's baked atlas has).
- **Cadence**: how often it wants a new frame (a paused viewer wants none).

Requests name a region and a resolution, not block ids: the tree changes between frames as the
mesh refines, and a block asked for may no longer exist.

The relay rounds requests to blocks, takes the union across viewers, and publishes it as the
interest set (an endpoint the simulation polls). Viewers that stop renewing expire after a
timeout. The coarse whole domain at a low cadence is always in the set while anyone watches, so a
viewer that moves somewhere new has something to show at once and refines when its blocks come.

## 6. Stage 3: the simulation hook

- Every N steps (or every so much simulated or wall time), rank 0 fetches the interest set from
  the relay (outgoing, so the firewall story stays simple; through a proxy on the login node if
  compute nodes have no outbound access at all) and broadcasts it.
- Each rank turns the regions into its own current blocks at the asked level (restricting finer
  ones to it, as view-only's merge does: density and pressure by volume, velocities by mass) and
  sends them.
- Transport: rather than a new one, write through ADIOS2 (its SST engine to a gatherer on the
  login node, its DataMan engine over the wide area, which compresses with ZFP), or through
  Ascent's Conduit data model, so codes that already speak one of these (AMReX codes such as
  Nyx and Castro build with Ascent; PIConGPU streams through openPMD and ADIOS2) feed the relay
  without changes of their own. libyt (GAMER, Enzo) is the closest existing thing in spirit: data
  stays in the simulation's memory and a remote client asks for what it wants.
- A cap: at most so many MB an output, or a share of wall time; past it, the lowest-priority
  requests (finest levels first, then least-watched regions) are dropped. With no viewers the
  interest set is empty and the code writes nothing extra.
- Athena++ has none of these libraries; the hook would be a user output in its problem
  generator interface, or a small patch. AthenaK writes its own binary format, so for stages 0
  to 2 the relay needs a reader for it.

## 7. Stage 4: fork

The latest frame is a snapshot like any restart, so "Run from here" (view-only stage 5) applies:
continue the cluster run's state in this page at the resolution that fits, for what-if tests
while the big run goes on. The setup comes from the file's metadata; whatever the remote code
does that Shaderous does not is a mismatch to report, not to hide.

## 8. Security and cost

- Uploads and the simulation's polling need a token; viewers a link with its own token (a run
  may not be public).
- Viewers influence the cluster job's I/O, so requests are rate-limited and capped per viewer,
  and the relay, not a viewer, decides the interest set.
- The relay's egress is the running cost; it scales with what viewers look at, not with the
  run's size, once stage 1 is in.

## 9. Precedents

In situ tools exist but none serves raw, view-driven data to many browsers that render it:

- ParaView Catalyst and VisIt libsim: an adapter in the code; pipelines run in the code's
  processes; a desktop client can attach to the running job. Mostly engineering and lab codes;
  VisIt is used on Enzo and FLASH files after the run.
- Ascent (LLNL, ALPINE): light, GPU-native in situ rendering and extracts; used with Nyx on
  Summit (sampling that keeps halos).
- ADIOS2 (ORNL): I/O with file or streaming engines; SST within a site, DataMan across sites
  (KSTAR fusion data from Korea to US analysis).
- libyt: yt and Jupyter inside GAMER and Enzo.
- ParaView Web and trame: ParaView in a browser, by streamed images.

## 10. Open decisions

1. WebSocket or server-sent events plus HTTP for tiles: SSE and plain fetches cache and proxy
   more easily; WebSocket carries the viewers' requests on the same connection.
2. Tile format: our own (tree JSON plus compressed half-precision blocks) or a standard one
   (Zarr shards, which browsers can read by HTTP ranges).
3. Whether the relay re-tiles `.athdf` files (stages 0 to 2) in Node with the existing reader,
   or the uploader does it on the cluster side (less to upload, more to install there).
4. How the simulation side is written: an ADIOS2 or Ascent consumer on the login node that
   forwards to the relay (works for any code that speaks them), or a small library linked into
   the code that talks to the relay directly.

## 11. Order of work

1. Stage 0: relay, folder-watching uploader, follow mode over whole files. Try it on a Unity or
   Runpod run.
2. View-only's region at full resolution (issue #22) for local files, with blocks added and
   replaced in a view-only `AmrSim`.
3. Stage 1 tiles in the relay; the follow mode fetches a coarse whole and the blocks in view.
4. Stage 2 interest set; measure egress against stage 0 with a few viewers.
5. Stage 3 hook in one code (Athena++ through a user output, or an AMReX code through Ascent).
6. Stage 4, then `docs/` and the CHANGELOG.
