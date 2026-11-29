// Light particles drawn over the gas (src/render/renderer.ts drawParticles): a small round point
// per particle, added to what is there. In the volume view each is projected with the
// ray-marcher's camera (as render/lines.wgsl projects the block outlines) and hidden behind the
// field lines' tubes in front of it; in the slice and projection views (and a 2D run) it is put
// where the slice view's square shows its place along the map's two axes (render/slice.wgsl),
// whatever its depth. Read straight from the particles' buffers: nothing is copied per frame.
//
// A large set (more than renderer.ts PARTICLES_DRAWN of the setup's own particles: a galaxy's
// millions) is drawn as starlight instead: each of its particles a single pixel (pt_vs, a point
// list: one vertex, one fragment) adding its mass over the pixel's area to a float buffer, so the
// buffer holds the stars' surface density as projected, the same at any zoom, every particle
// counted; light_fs then lays it over the frame as 1 - exp(-L) of the stars' color, L in units of
// the set's mass over the box's face. What the run adds after the setup's own (sinks, stars made
// since, the tools' tracers) is still drawn as points of their own.
#include "render/camera.wgsl"

struct PartView {
  lo: vec4<f32>,     // the domain's lower corner relative to the box center; w: the view box's side
  hi: vec4<f32>,     // its upper corner
  mode: vec4<f32>,   // (1 volume view, 0 a map; point radius in pixels; canvas width and height in pixels)
  samp: vec4<f32>,   // (1, n1, base, 0): instances below n1 draw the first slots (all base of them, or none when they are starlight); the rest the slots from base on
  lt: vec4<f32>,     // starlight: (1 / the surface density that is one unit of light, the mass a massless particle counts as, 0, 0)
}

@group(0) @binding(5) var<storage, read> PPOS: array<vec4<f32>>;
@group(0) @binding(6) var<storage, read> PACC: array<vec4<f32>>;
@group(0) @binding(7) var<storage, read> PHEAD: array<u32>;
@group(0) @binding(8) var<uniform> PV: PartView;

struct POut {
  @builtin(position) pos: vec4<f32>,
  @location(0) corner: vec2<f32>,   // [-1, 1] across the point
  @location(1) color: vec4<f32>,
  @location(2) w: f32,              // distance in front of the eye (volume view)
}

fn map_axes_p() -> vec2<i32> {
  let axis = i32(C.q.x);
  if (C.q.w <= 1.0 || axis == 2) { return vec2<i32>(0, 1); }
  return select(vec2<i32>(1, 2), vec2<i32>(0, 2), axis == 1);
}

@vertex
fn part_vs(@builtin(vertex_index) k: u32, @builtin(instance_index) inst: u32) -> POut {
  var out: POut;
  // Off screen unless drawn: past the slots in use, or dead.
  out.pos = vec4<f32>(0.0, 0.0, 2.0, 1.0);
  out.corner = vec2<f32>(0.0);
  out.color = vec4<f32>(0.0);
  out.w = 1.0;
  let n1 = u32(PV.samp.y);
  let i = select(u32(PV.samp.z) + inst - n1, inst, inst < n1);
  if (i >= PHEAD[3]) { return out; }
  let flags = bitcast<u32>(PACC[i].w);
  if ((flags & 1u) != 0u) { return out; }
  let p = PPOS[i];
  // Two triangles: corners (-1,-1) (1,-1) (-1,1) (-1,1) (1,-1) (1,1).
  let cx = select(-1.0, 1.0, k == 1u || k == 4u || k == 5u);
  let cy = select(-1.0, 1.0, k == 2u || k == 3u || k == 5u);
  let corner = vec2<f32>(cx, cy);
  // Bigger for a sink and for a heavier particle; tracers the smallest.
  var radius = PV.mode.y;
  var col = vec4<f32>(0.55, 0.8, 1.0, 0.55);
  // Particles of mass, fainter the more there are: drawn added, a galaxy's millions would make
  // its disk one white blot over the gas. Each takes 1 / N of 20,000 points' light, so where they
  // crowd (a disk's center) they still add up to bright and where they thin out they fade.
  // (With the setup's own as starlight, n1 = 0, the points are what came after them: counted alone.)
  let shown = select(PHEAD[3], PHEAD[3] - min(PHEAD[3], u32(PV.samp.z)), n1 == 0u);
  if (p.w > 0.0) { col = vec4<f32>(1.0, 0.86, 0.55, 0.6 * min(1.0, 20000.0 / f32(max(shown, 1u)))); }
  if ((flags & 4u) != 0u) {
    col = vec4<f32>(1.0, 0.55, 0.2, 0.9);
    radius *= 2.0;
  }
  // A tool's tracer (the query tool's pin): white, and larger, to be found among the rest.
  if ((flags & 8u) != 0u) {
    col = vec4<f32>(1.0, 1.0, 1.0, 1.0);
    radius *= 2.5;
  }
  let px = 2.0 * radius / PV.mode.zw;   // the point's half size in clip units
  if (PV.mode.x > 0.5) {
    let b = p.xyz / PV.lo.w;
    let d = b - C.eye.xyz;
    let w = dot(d, C.fwd.xyz);
    if (w <= 0.0) { return out; }
    let c = vec2<f32>(dot(d, C.right.xyz) / (C.p.x * C.p.y), dot(d, C.up.xyz) / C.p.x);
    out.pos = vec4<f32>((c / w + corner * px) * w, 0.0, w);
    out.w = w;
  } else {
    let f = (p.xyz - PV.lo.xyz) / max(PV.hi.xyz - PV.lo.xyz, vec3<f32>(1.0e-30));
    let ax = map_axes_p();
    let sd = vec2<f32>(f[ax.x], f[ax.y]);
    let st0 = (sd - C.r.zw) * C.r.y;
    let uv = vec2<f32>((st0.x - C.eye.w) / C.right.w, st0.y / C.up.w);
    out.pos = vec4<f32>(uv + corner * px, 0.5, 1.0);
  }
  out.corner = corner;
  out.color = col;
  return out;
}

struct PFrag {
  @location(0) color: vec4<f32>,
  @builtin(frag_depth) depth: f32,
}

fn part_color(in: POut) -> vec4<f32> {
  let r2 = dot(in.corner, in.corner);
  if (r2 > 1.0) { discard; }
  let a = in.color.a * (1.0 - 0.6 * r2);
  return vec4<f32>(in.color.rgb * a, a);
}

// The volume view, whose pass has the tubes' depth.
@fragment
fn part_fs_depth(in: POut) -> PFrag {
  return PFrag(part_color(in), clamp(in.w / (in.w + 1.0), 0.0, 1.0));
}

// The slice and projection views, whose pass has no depth.
@fragment
fn part_fs(in: POut) -> @location(0) vec4<f32> {
  return part_color(in);
}

// Starlight, first pass: each of the setup's own particles a pixel, adding its mass over the
// pixel's area (at its depth in the volume view) in units of PV.lt.x's surface density. A sink or
// a tool's tracer is left to the points (part_vs).
struct PtOut {
  @builtin(position) pos: vec4<f32>,
  @location(0) light: f32,
}

@vertex
fn pt_vs(@builtin(vertex_index) i: u32) -> PtOut {
  var out: PtOut;
  out.pos = vec4<f32>(0.0, 0.0, 2.0, 1.0);
  out.light = 0.0;
  if (i >= min(PHEAD[3], u32(PV.samp.z))) { return out; }
  let flags = bitcast<u32>(PACC[i].w);
  if ((flags & (1u | 4u | 8u)) != 0u) { return out; }
  let p = PPOS[i];
  let m = select(PV.lt.y, p.w, p.w > 0.0);
  var px: f32;
  if (PV.mode.x > 0.5) {
    let b = p.xyz / PV.lo.w;
    let d = b - C.eye.xyz;
    let w = dot(d, C.fwd.xyz);
    if (w <= 0.0) { return out; }
    let c = vec2<f32>(dot(d, C.right.xyz) / (C.p.x * C.p.y), dot(d, C.up.xyz) / C.p.x);
    out.pos = vec4<f32>(c, 0.0, w);
    // (C.o.y: a pixel's height over its distance, in the view box's units.)
    px = C.o.y * w * PV.lo.w;
  } else {
    let f = (p.xyz - PV.lo.xyz) / max(PV.hi.xyz - PV.lo.xyz, vec3<f32>(1.0e-30));
    let ax = map_axes_p();
    let sd = vec2<f32>(f[ax.x], f[ax.y]);
    let st0 = (sd - C.r.zw) * C.r.y;
    out.pos = vec4<f32>((st0.x - C.eye.w) / C.right.w, st0.y / C.up.w, 0.5, 1.0);
    // (The map's side over the pixels it spans: 2 up.w / zoom of the canvas's height.)
    px = (PV.hi[ax.y] - PV.lo[ax.y]) * 2.0 * C.up.w / (C.r.y * PV.mode.w);
  }
  // (Held where one particle alone would light its pixel fully, which a float16 sum could overflow.)
  out.light = min(m * PV.lt.x / max(px * px, 1.0e-30), 16.0);
  return out;
}

@fragment
fn pt_fs(in: PtOut) -> @location(0) vec4<f32> {
  return vec4<f32>(in.light, 0.0, 0.0, 0.0);
}

// Starlight, second pass: the summed light over the frame, added, as 1 - exp(-L) of the stars' color.
@group(0) @binding(9) var LIGHT: texture_2d<f32>;

@fragment
fn light_fs(in: VOut) -> @location(0) vec4<f32> {
  let L = textureLoad(LIGHT, vec2<i32>(in.pos.xy), 0).r;
  let a = 1.0 - exp(-L);
  return vec4<f32>(vec3<f32>(1.0, 0.86, 0.55) * a, a);
}

