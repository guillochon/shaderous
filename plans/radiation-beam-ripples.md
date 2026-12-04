# Notes: grid-scale ripples where scattered light meets a beam

Status (2026-12-03): found and measured, not fixed. Nothing in the code has changed.

Background: `docs/numerics.md` section 24 (the M1 transport). The face flux is
`src/radiation/face_flux.wgsl`, shared by the uniform grid (`radiation/sweep.wgsl`) and blocks
(`amr/rad_sweep.wgsl`), with its float64 twin `RefRad1D.faceFlux` in `src/reference/radiation.ts`.

## 1. What is seen

In the preset `radiation-shadow` (a beam from the left onto a clump of optical depth about 20),
the radiation energy behind the curved bright front ahead of the clump, and in the shadow, is
covered in fine diagonal ripples a few cells apart. Two things are in the picture:

- **The curved front is the M1 closure, and expected.** Light the clump scatters back runs
  upstream into the beam. Real radiation would pass through it; M1 has one flux direction per
  cell, so the two collide in a standing "radiation shock". Every M1 code has it. The preset's
  blurb could say so.
- **The ripples are numerical.** They are what this note is about.

## 2. Measurements

Rms of the high-pass (box filter of 1/40 of the image) of the radiation energy's gray levels
(log scale, 0.003 to 0.3), in the lit region behind the front (x from 0.7 to 0.95 of the box,
0.15 to 0.4 of it from the axis). Relative numbers only.

| Run | Ripple rms |
|---|---|
| n = 256, t = 0.2 (the preset) | 2.3 |
| n = 256, t = 0.5 | 1.6 |
| n = 256, t = 1 | 1.8 |
| n = 512, t = 0.2 | 9.6 |
| n = 256, `radflux=glf` | 1.1 |
| n = 256, `riemann=hll` (gas solver) | 2.7 |

- A standing pattern: they neither grow nor die away by t = 1.
- **They do not converge away.** The spacing stays a few cells, and at 512 cells they are
  stronger. A truncation error would shrink; this is grid-scale noise the scheme does not damp.
- Global Lax-Friedrichs (dissipation at c everywhere) halves them.
- The gas's Riemann solver does not matter (HLLC is the default; HLL is the same). The gas barely
  moves here (background density 0.092 to 0.1), so it is the radiation transport alone.

## 3. Suspects, in the face flux

1. **Little transverse dissipation in a beam.** `S = c max(sqrt(D_nn), |f_n|)` over the two
   states. In light streaming along x, a face normal to y has `D_yy` and `f_y` near 0, so the
   Rusanov term across the beam nearly vanishes. That is right for an exact beam but leaves
   nothing to damp grid-scale noise where the scattered light bends the flux. GLF halving the
   ripples fits.
2. **The per-face fallback to first order.** A face whose reconstructed states have
   `|f| > 1` (or `E <= 0`) takes the cells' own states. In a beam `|f|` is close to 1, so the
   limited slope of `f` (theta = 2, monotonized central) pushes some faces over 1 and not their
   neighbors. Faces switching between second and first order cell by cell is a classic source of
   odd-even noise.
3. **Sharp limiter, one forward-Euler stage.** theta = 2 on `f` with a single stage is at the edge
   of what damps; `docs/numerics.md` already records pulses from theta = 2 on `E`, cured by 1.2.

## 4. Possible fixes, to try in this order

- **Scale the reconstructed `f` back instead of dropping the face to first order**: limit the
  slope so that `|f_L|, |f_R| <= 1` (shrink the slope of `f`, keep the face second order). Cheap,
  local, keeps the beam sharp; addresses suspect 2 directly.
- **A floor on the wave speed**: `S = max(S, alpha c)` with `alpha` of order 0.1 to 0.3, or
  blend toward GLF where `|f|` is near 1 and the flux turns. Addresses suspect 1; costs some
  shadow sharpness (GLF fills shadows more, as its tip says).
- **A gentler limiter on `f`** (theta 1.2 to 1.5, as for `E`), or a second (Heun) stage at the
  same Courant number. Addresses suspect 3.

Try each in the float64 reference first on a 2D beam-on-clump layout if one can be made there,
else on the GPU with the preset at n = 256 and 512, measuring as in section 2. Done when the
ripples shrink with resolution. The radiation suite in `src/validation/radiation.ts` must still
pass, chiefly `rad-shadow` (the shadow's sharp edge), `rad-streaming`, `rad-diffusion`,
`rad-star` and `rad-cooling-sphere` (the opaque surface's steady luminosity, the 3% figure in
section 24 of the numerics doc) and `rad-shock`.
