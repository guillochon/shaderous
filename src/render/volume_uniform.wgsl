// Volume lookup for the ray-marcher and the depth pick (the <volume> slot): the uniform display
// volume VOL, which spans the box. Requires render/camera.wgsl.
struct Look {
  s: vec4<f32>,   // the display volume's texel, filtered (render/field.wgsl, amr/field.wgsl)
  cell: f32,      // size of a cell there, in units of the box side
}

// An (R, z) run revolved about its axis (C.cy.x == 2; renderer.ts revolvedPoint): the view's
// box is the cylinder's bounding cube, 2 R_max across, the axis vertical through its middle and
// the run's z the middle half of its height. The display volume (one layer) is read at
// R = sqrt(x^2 + y^2): each field as the half-plane holds it (v_R, v_phi, B_R, B_phi are the
// cylindrical components, the same at every azimuth). Outside the cylinder the gas nearest is
// read, so nothing changes across its surface (no isosurface drawn there), and hidden.
fn vol_revolved(p: vec3<f32>) -> vec4<f32> {
  let r = 2.0 * length(p.xy);
  let z = 2.0 * p.z + 0.5;
  var s = textureSampleLevel(VOL, S, vec3<f32>(min(r, 1.0), clamp(z, 0.0, 1.0), 0.5), 0.0);
  if (!(r < 1.0 && z >= 0.0 && z < 1.0)) { s.g = 0.0; }
  return s;
}

// Size of a cell of the view's box, in units of its side.
fn vol_cell() -> f32 {
  // (Mirror images shown, or an (R, z) run revolved: the view's box is twice the computed part.)
  return select(1.0, 0.5, C.mir.x != 0.0 || C.cy.x == 2.0) / C.q.z;
}

// At p, in the box [-0.5, 0.5]^3.
fn vol_look(p: vec3<f32>) -> Look {
  if (C.cy.x == 2.0) { return Look(vol_revolved(p), vol_cell()); }
  // (Mirror images shown: the view's box is the whole configuration, its cells half as wide.)
  let q = mirror_fold(p);
  return Look(textureSampleLevel(VOL, S, q + 0.5, 0.0), vol_cell());
}

// The edges of an adaptive mesh's blocks (render/volume_atlas.wgsl): none here.
fn vol_edge(p: vec3<f32>, w: f32) -> f32 {
  return 0.0;
}
fn vol_edge_seg(a: vec3<f32>, b: vec3<f32>, at: vec3<f32>, w: f32, smin: f32, smax: f32) -> f32 {
  return 0.0;
}

// Lookups near one another (a smoothing kernel's taps), as render/volume_atlas.wgsl has them:
// here every tap is one texture read.
struct Near {
  cell: f32,
}

fn vol_near(p: vec3<f32>) -> Near {
  return Near(vol_cell());
}

fn vol_tap(n: Near, q: vec3<f32>) -> vec4<f32> {
  if (C.cy.x == 2.0) { return vol_revolved(q); }
  return textureSampleLevel(VOL, S, mirror_fold(q) + 0.5, 0.0);
}

// How far the ray moves past a sample: C.p.w samples across the box.
fn vol_step(l: Look) -> f32 {
  return 1.0 / C.p.w;
}

// Most samples along a ray: enough to cross the box diagonally at the step above.
const VOL_MAX_SAMPLES = 1024;
