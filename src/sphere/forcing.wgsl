// What drives the layer (src/sphere/forcing.ts, term by term): needs common.wgsl.

// The depth that heating relaxes to, in units of the mean depth.
fn balanced_depth(r: vec3<f32>, t: f32) -> f32 {
  let k = u32(G.heat.z);
  if (k == 2u) { return 1.0 + G.heat.y * r.x; }
  if (k == 3u) {
    let a = G.omega * t;
    return 1.0 + G.heat.y * (r.x * cos(a) - r.y * sin(a));
  }
  if (k == 4u) { return 1.0 + G.heat.y * (1.0 / 3.0 - r.z * r.z); }
  return 1.0;
}

// The depth a layer of depth h is really pulled toward: one nearly gone is not cooled to nothing (heatingGoal).
const THIN_LAYER = 0.01;
fn heating_goal(r: vec3<f32>, t: f32, h: f32, bed: f32) -> f32 {
  let goal = balanced_depth(r, t) - bed;
  return mix(max(goal, THIN_LAYER), goal, smoothstep(THIN_LAYER, 5.0 * THIN_LAYER, h));
}

// The push per unit mass of the steady deep wind under the layer.
fn deep_push(r: vec3<f32>) -> vec3<f32> {
  if (G.deep.x == 0.0) { return vec3<f32>(0.0); }
  let lat = asin(clamp(r.z, -1.0, 1.0));
  let w = G.deep.x * cos(G.deep.y * lat);
  // (And the slope of the depth that a faster deep wind holds up about one latitude.)
  let q = (lat - G.deep.w) / G.stir.w;
  let s = r.z * w * (2.0 * G.omega + w) + G.g * G.deep.z / (G.radius * G.stir.w * max(length(r.xy), 1.0e-6)) * (1.0 - q * q) * exp(-0.5 * q * q);
  return s * (vec3<f32>(0.0, 0.0, 1.0) - r.z * r);
}

fn pcg(v: u32) -> u32 {
  let s = v * 747796405u + 2891336453u;
  let w = ((s >> ((s >> 28u) + 4u)) ^ s) * 277803737u;
  return (w >> 22u) ^ w;
}

// The random eddies of a step: a wind without divergence, of unit rms speed.
const EDDY_POLES = 8u;
fn eddies(r: vec3<f32>, step: u32) -> vec3<f32> {
  var v = vec3<f32>(0.0);
  for (var i = 0u; i < EDDY_POLES; i++) {
    let a = pcg(step * EDDY_POLES + i + u32(G.stir.z) * 7919u);
    let b = pcg(a);
    let c = pcg(b);
    let pz = 2.0 * (f32(a >> 8u) / 16777216.0) - 1.0;
    let ph = 6.28318530718 * (f32(b >> 8u) / 16777216.0);
    let s = sqrt(max(0.0, 1.0 - pz * pz));
    let p = vec3<f32>(s * cos(ph), s * sin(ph), pz);
    let n = u32(max(1, i32(G.stir.y) - 2 + i32(c % 5u)));
    let fn_ = f32(n);
    let size = sqrt((2.0 * fn_ + 1.0) / (fn_ * (fn_ + 1.0) * f32(EDDY_POLES))) * select(-1.0, 1.0, ((c >> 16u) & 1u) == 1u);
    let m = clamp(dot(r, p), -1.0, 1.0);
    var p0 = 1.0;
    var p1 = m;
    var d0 = 0.0;
    var d1 = 1.0;
    for (var k = 1u; k < n; k++) {
      let q = 2.0 * f32(k) + 1.0;
      let p2 = (q * m * p1 - f32(k) * p0) / f32(k + 1u);
      let d2 = d0 + q * p1;
      p0 = p1;
      p1 = p2;
      d0 = d1;
      d1 = d2;
    }
    v += size * d1 * cross(r, p);
  }
  return v;
}
