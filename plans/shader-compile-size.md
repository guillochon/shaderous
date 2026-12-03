# Notes: why the big shaders take long to compile

Status (2026-12-03): the galaxy potential is now compiled out of a run that has none (a `galaxy`
slot, gravity/galaxy_off.wgsl): the amr update's cold compile on Bondi-Hoyle fell from about 2.1 s
to 1.6 s (medians of three alternating builds), step time unchanged (3.4 vs 3.1 ms). Tried and
not kept: one `axis_fluxes` call in a `loop_count` loop in amr/update.wgsl (as hydro/update.wgsl
does): no gain in the minimum of seven cold compiles (1.64 s against 1.42 s without), so DXC's time
is not proportional to the inlined statements. Not tried: unsigned `%` and `/` (2-3% of the
shader, below the noise: other sessions' load moves a cold compile by 2-3x, so compare minima of
many alternating runs), the raymarch and bh_moment dedups, rotation and tidal out of the text.

Earlier status (2026-12-02): measured, nothing changed. The self-gravity solver is already built only for a
run that uses it (47d85a2), which took Bondi-Hoyle's cold load from 9.2 s to about 6.3 s. What is
left is mostly the AMR update pipeline: about 4.4-5.7 s on a cold shader cache (RTX, Chrome,
Direct3D 12), compiled alongside the check decide/hold (about 2.8 s), the display atlas and the
volume raymarch (about 2.3 s).

## What sets the compile time

The page has no compile flags to turn: WebGPU has no optimization level, and Chrome ignores
compilation hints. Chrome's own switches (`--enable-dawn-features=disable_robustness`, a Vulkan
backend) are for one machine, never for users. Compiled pipelines cannot be stored and served
either: WebGPU has no way to export or import a pipeline binary, and Chrome's shader cache is per
site and out of the page's reach. What is left is the WGSL itself.

On Direct3D 12, Chrome turns WGSL into HLSL (Tint, which drops functions nothing calls) and DXC
compiles that, **inlining every call**: a function called from k places is compiled k times, its
callees too. Loops are not the problem: the compiled code keeps every loop (as many loop headers
as the inlined HLSL has), so constant-bound unrolling costs little here.

## Measured on Bondi-Hoyle (3D, 512, 3 levels)

Sizes of the largest pipelines, from Dawn's dump (see below):

| pipeline | WGSL | HLSL | DXIL instructions |
|---|---|---|---|
| amr update | 195 kB | 109 kB | 14,350 |
| volume raymarch | 28 kB | 22 kB | 12,772 |
| reduce + amr/bh_moment (two) | 81 kB | 25 kB | about 7,850 each |
| amr predict | 132 kB | 58 kB | 6,159 |
| amr assemble | 118 kB | 51 kB | 4,004 |

**amr update.** Inlining makes 2,207 HLSL statements into 18,937 (8.6x). Where they come from:

- `axis_fluxes`, called from three lines (`amr/update.wgsl`, `ox`, `oy`, `oz`): about 18% of the
  inlined shader per copy, 53% for the three. One call in a loop over the axes would keep one copy
  (about a third of the shader less). But `axis` is then not a constant, so indexing a vector by it
  is dynamic: check the step time too (dynamic indexing can push arrays to local memory, as it
  did for the function arrays that crashed Firefox).
- `flux_between`, called from `tile_fluxes` and from `match_faces`: about 16% per copy.
- The external potentials. The well-balanced reconstruction's potential differences
  (`dphi_step` x4 in `axis_fluxes`, `dphi_face` x3 and `wall_step` in `flux_between`, each through
  `dphi_blk`) call `ext_dphi` about 46 times per cell. `ext_dphi` holds the galaxy, rotating-frame
  and tidal potentials and the point masses' loop, each switched by a uniform, so none is compiled
  out. Galaxy, rotation and tidal are 18% of the inlined shader (galaxy alone 16.7%) and Bondi-Hoyle
  uses none of them. Assembling them out of the text when the run has none (as the slots already do
  for other features) costs nothing at run time: the cheapest change to try first.
- Tint's guarded integer `%` and `/` (`tint_mod_i32`, `tint_div_i32`), about 300 inlined copies,
  2-3%: unsigned operands or shifts and masks where the values allow.
- The rest is spread thinly over block indexing, boundaries and fluxes.

**Volume raymarch.** `vol_block` is inlined 63 times, `lin_smooth` (8 taps) 20 times: 11 of them
from `ball_lines`, 4 from `smooth_normal` through `iso_smooth`.

**bh_moment reduction.** `bh_pull` has 4 copies (110 statements each), and calls `rc_face` from
four places: 16 copies.

The shares are statements after inlining. How they turn into compile time was not measured: DXC's
time grows with the code, not necessarily in proportion. To measure a change, time the cold
compile of the pipeline (`tools/compile_times.mjs`, or a nonce comment added to every module so the
caches miss).

## How the dump was made

Chrome (Playwright, channel `chrome`, headless) with `--enable-unsafe-webgpu --enable-gpu
--ignore-gpu-blocklist --use-angle=d3d11 --enable-webgpu-developer-features
--enable-dawn-features=dump_shaders,disable_symbol_renaming --disable-gpu-shader-disk-cache`,
loading the setup on a static build served from `localhost` (WebGPU needs a secure origin; a
`page.route` serving the files works with no server). Dawn writes each module's WGSL, then each
pipeline's generated HLSL and disassembled DXIL, as console info messages: collect them with
`page.on('console')` (about 9 MB for Bondi-Hoyle). Entry points are renamed
(`dawn_entry_point_...`), so match a pipeline to its source by the functions its HLSL defines.
Count inlined copies by walking the HLSL call graph from the entry point.
