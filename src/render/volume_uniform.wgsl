// Volume lookup for the ray-marcher and the depth pick (the <volume> slot): the uniform display
// volume VOL, which spans the box. Requires render/camera.wgsl.
struct Look {
  s: vec4<f32>,   // the display volume's texel, filtered (render/field.wgsl, amr/field.wgsl)
  cell: f32,      // size of a cell there, in units of the box side
}

// At p, in the box [-0.5, 0.5]^3.
fn vol_look(p: vec3<f32>) -> Look {
  // (Mirror images shown: the view's box is the whole configuration, its cells half as wide.)
  let q = mirror_fold(p);
  return Look(textureSampleLevel(VOL, S, q + 0.5, 0.0), select(1.0, 0.5, C.mir.x != 0.0) / C.q.z);
}

// Lookups near one another (a smoothing kernel's taps), as render/volume_atlas.wgsl has them:
// here every tap is one texture read.
struct Near {
  cell: f32,
}

fn vol_near(p: vec3<f32>) -> Near {
  return Near(select(1.0, 0.5, C.mir.x != 0.0) / C.q.z);
}

fn vol_tap(n: Near, q: vec3<f32>) -> vec4<f32> {
  return textureSampleLevel(VOL, S, mirror_fold(q) + 0.5, 0.0);
}

// How far the ray moves past a sample: C.p.w samples across the box.
fn vol_step(l: Look) -> f32 {
  return 1.0 / C.p.w;
}

// Most samples along a ray: enough to cross the box diagonally at the step above.
const VOL_MAX_SAMPLES = 1024;
