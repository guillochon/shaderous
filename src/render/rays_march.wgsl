// What the lensed ray-marchers share (render/rays_kerr.wgsl, render/rays_box.wgsl): the limits
// of a step, the gas along the chord of a step, and the sky. Requires render/camera.wgsl, the
// <volume> slot, and hash and edge (render/raymarch.wgsl).
// The most p may turn in a step, |dp| / |p|. (With it and Kerr's own limit the shadow's edge is within 0.001 M of its place and a ray that
// passes at 100 M within 5e-5 radians of its direction: tests/unit/lensing.test.ts.)
const RAY_TURN = 0.1;
// The most steps: a ray that circles the hole takes some 140, any other far fewer.
const RAY_STEPS = 256;


// A ray's picture so far: the color and opacity gathered; how far into the next chord its
// first sample lies (negative while the ray is outside the box: the first sample after it
// enters is placed a random part of a step in, against banding); the samples taken; the box's
// outline, where the ray enters or leaves at an edge; and whether the last piece of the path
// drew a block's edge (ray_block_line); and its isosurfaces (render/raymarch.wgsl, iso_step).
struct RayMarch {
  col: vec3<f32>,
  alpha: f32,
  owed: f32,
  count: i32,
  line: f32,
  on_edge: bool,
  iso: IsoMarch,
}

// The gas along the chord from x to x1, where it lies in the box, sampled as the straight
// march samples its ray; with the blocks of an adaptive mesh outlined (C.r.x), their edges
// where the path meets them, behind the fog in front.
// The blocks' outline along the piece of a path from a to b, both in the box: a line a pixel
// or two wide where the piece passes an edge (vol_edge_seg). `open`: the piece starts on a
// face of the box (-1), ends on one (1), both (2) or neither (0).
fn ray_block_line(a: vec3<f32>, b: vec3<f32>, open: i32, m: ptr<function, RayMarch>) {
  let at = 0.5 * (a + b);
  // (After a piece that drew nothing, what lies a little before this one too: where the
  // path bends, or the block changes, the nearest point can fall between two pieces.)
  let smin = select(select(-0.5, 0.0, (*m).on_edge), -1.0e9, open == -1 || open == 2);
  let smax = select(1.0, 1.0e9, open >= 1);
  let w = C.o.y * length(at - C.eye.xyz);
  // (The metric's blocks in their own color, and the gas's where no edge of the metric's is:
  // an edge of both does not change color as the gas's mesh changes. metric_edge_seg.)
  let em = 0.6 * metric_edge_seg(a, b, at, w, smin, smax);
  let e = select(0.5 * vol_edge_seg(a, b, at, w, smin, smax), 0.0, em > 0.0);
  let ink = (e * vec3<f32>(0.75, 0.8, 0.9) + em * vec3<f32>(0.35, 0.9, 0.85));
  (*m).col += (1.0 - (*m).alpha) * ink;
  (*m).alpha += (1.0 - (*m).alpha) * (e + em);
  (*m).on_edge = e > 0.0 || em > 0.0;
}

fn ray_chord(x: vec3<f32>, x1: vec3<f32>, jitter: f32, m: ptr<function, RayMarch>) {
  let ew = 0.004;
  let blocks = C.r.x != 0.0;
let len = length(x1 - x);
  let d = (x1 - x) / max(len, 1.0e-30);
  let inv = 1.0 / d;
  let ta = (vec3<f32>(-0.5) - x) * inv;
  let tb = (vec3<f32>(0.5) - x) * inv;
  let tlo = min(ta, tb);
  let thi = max(ta, tb);
  let t0 = max(max(tlo.x, max(tlo.y, tlo.z)), 0.0);
  let t1 = min(min(thi.x, min(thi.y, thi.z)), len);
  if (t1 > t0) {
    var t = t0 + (*m).owed;
    // (The pieces the blocks' outline is drawn by: from the chord's start, or the face the
    // path enters by, to the first sample; from each sample to the next; the last to the
    // chord's end, or the face the path leaves by.)
    let leaves = t1 < len;
    var enters = false;
    if ((*m).owed < 0.0 || t0 > 0.0) {
      enters = true;
      // (No surface between the last sample before the ray left the box and the first back in it.)
      (*m).iso.have = false;
      (*m).line = max((*m).line, edge(x + d * t0, ew) * (1.0 - (*m).alpha) * step(1.0e-6, t0));
      t = t0 + jitter * vol_step(vol_look(x + d * t0));
    }
    if (blocks && (t > t0 || enters)) {
      let past = t >= t1;
      // (A first sample on the face itself: a piece too short to have a direction; a hair in.)
      let te = min(max(t, t0 + 1.0e-5), t1);
      ray_block_line(x + d * t0, x + d * te, select(select(0, 1, past && leaves), select(-1, 2, past && leaves), enters), m);
    }
    for (; t < t1 && (*m).count < VOL_MAX_SAMPLES; (*m).count++) {
      let look = vol_look(x + d * t);
      let s = look.s;
      let ds = vol_step(look);
      if (blocks) {
        // (From this sample to the next: a line a pixel or two wide where the path passes an edge.)
        ray_block_line(x + d * t, x + d * min(t + ds, t1), select(0, 1, t + ds >= t1 && leaves), m);
      }
      if (s.r < -0.5) {
        // The surface of an obstacle: opaque.
        (*m).col += (1.0 - (*m).alpha) * SOLID * 0.85;
        (*m).alpha = 1.0;
        break;
      }
      if (C.k.x > 0.0) {
        // The isosurfaces crossed since the last sample, in front of this one's fog.
        var im = (*m).iso;
        let r = iso_step(&im, x + d * t, s, d, (*m).alpha);
        (*m).iso = im;
        (*m).col += r.rgb;
        (*m).alpha = r.a;
      }
      if (C.sc.w != 0.0) {
        let tf = textureSampleLevel(TF, S, vec2<f32>(s.r, 0.5), 0.0);
        let a = (1.0 - exp(-tf.a * C.p.z * ds)) * s.g;
        (*m).col += (1.0 - (*m).alpha) * a * tf.rgb;
        (*m).alpha += (1.0 - (*m).alpha) * a;
      }
      if ((*m).alpha > 0.995) { break; }
      t += ds;
    }
    if (t1 < len) {
      (*m).line = max((*m).line, edge(x + d * t1, ew) * (1.0 - (*m).alpha));
      (*m).owed = -1.0;
    } else {
      (*m).owed = max(t - len, 0.0);
    }
  } else {
    (*m).owed = -1.0;
  }
}

// The picture of a ray that is done: the box's outline over it.
fn ray_done(m: RayMarch) -> vec4<f32> {
  let ink = select(vec3<f32>(0.45, 0.5, 0.6), vec3<f32>(0.35, 0.38, 0.45), dot(C.bg.rgb, vec3<f32>(1.0)) > 1.5);
  return vec4<f32>(mix(m.col, ink, 0.6 * m.line * C.bg.w), 1.0);
}

// The sky in the direction d (a unit vector; z is up, the hole's spin), which a ray that leaves
// shows (C.gl.y): the background; lines of latitude and longitude 15 degrees apart, each
// quadrant of each hemisphere its own tint, so that an image turned or mirrored by the hole
// reads as one; or stars. `turned`: how far the ray turned on its way, in radians: past a
// turn and a half about the hole the images are packed closer than pixels, and the lines and
// stars fade out of them rather than speckle.
fn sky_color(d: vec3<f32>, turned: f32) -> vec3<f32> {
  let bg = C.bg.rgb;
  if (C.gl.y == 0.0) { return bg; }
  let light = dot(bg, vec3<f32>(1.0)) > 1.5;
  let lat = asin(clamp(d.z, -1.0, 1.0));
  let lon = atan2(d.y, d.x);
  // (A line or a star no thinner than a pixel and a half.)
  let px = 1.5 * C.o.y;
  let fine = 1.0 - smoothstep(3.0, 4.7, turned);
  if (C.gl.y == 1.0) {
    let quad = min(floor((lon + 3.14159265) / 1.57079633), 3.0);
    let tint = 0.5 + 0.5 * cos(6.2831853 * (quad / 4.0 + vec3<f32>(0.0, 0.33, 0.67)));
    let north = d.z >= 0.0;
    var base = tint * select(0.09, 0.2, north) + 0.02;
    if (light) { base = mix(vec3<f32>(1.0), tint, select(0.4, 0.2, north)); }
    let st = 0.261799388;
    let w = max(0.0022, px);
    let dlat = abs(lat / st - round(lat / st)) * st;
    let dlon = abs(lon / st - round(lon / st)) * st * cos(lat);
    let g = 1.0 - smoothstep(0.5 * w, w, min(dlat, dlon));
    // (Amber: the blocks' outline and the box's are gray-blue, and these are not to be taken for them.)
    return mix(base, select(vec3<f32>(0.9, 0.66, 0.28), vec3<f32>(0.62, 0.4, 0.08), light), 0.7 * g * fine);
  }
  // Stars: cells of equal area (longitude by sin latitude), under half of them with a star.
  let cells = vec2<f32>(192.0, 96.0);
  let u = vec2<f32>(lon / 6.2831853 + 0.5, 0.5 * d.z + 0.5) * cells;
  let cell = floor(u);
  let ra = hash(cell + vec2<f32>(3.1, 7.7));
  if (ra > 0.4) { return bg; }
  let us = (cell + 0.15 + 0.7 * vec2<f32>(hash(cell), hash(cell + vec2<f32>(17.3, 41.9)))) / cells;
  let z = 2.0 * us.y - 1.0;
  let ls = (us.x - 0.5) * 6.2831853;
  let ds = vec3<f32>(sqrt(max(1.0 - z * z, 0.0)) * vec2<f32>(cos(ls), sin(ls)), z);
  let size = max(0.003, px);
  let b = (1.0 - smoothstep(0.5 * size, size, length(d - ds))) * (0.35 + 0.65 * ra / 0.4) * fine;
  return mix(bg, select(vec3<f32>(1.0, 0.97, 0.9), vec3<f32>(0.1, 0.1, 0.15), light), b);
}

