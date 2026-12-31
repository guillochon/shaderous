// The air in many layers (src/sphere/air_run.ts; src/reference/atmosphere.ts is the same on the CPU): what
// its passes share. Layers are listed from the top, and each layer's cells and sides one after another.
struct Air {
  cells: u32,
  sides: u32,
  layers: u32,
  row: u32,        // cells an x row of workgroups covers, where there are more than a dispatch takes
  first: u32,      // the group of layers whose sides are in hand, and how many
  count: u32,
  every: u32,      // steps between two hand-overs across the standard surfaces
  bands: u32,      // bands of latitude of the mean over longitude
  radius: f32,
  omega: f32,
  kappa: f32,      // R / cp
  wave: f32,       // the speed of the fastest wave, where two cells meet
  cp: f32,         // per kelvin
  gravity: f32,    // times a kilometer of height
  pvu: f32,        // potential vorticity: units of 1e-6 K m^2 / (kg s) in the code's
  rise: f32,       // how fast a potential grows at an upward speed of 1 (g)
  map: vec4<u32>,  // the map's width and height
  level: vec4<f32>, // what the map shows: 0 the pressure y, 1 the height y (as a potential); the view in depth (lift.wgsl): the potential at its top, and how many heights
}
// The standard column: each layer's mass, the pressure and Pi = p^kappa at its bottom, Pi's mean in it, its heat, and its potential.
struct Std { d: f32, p: f32, e: f32, pi: f32, h: f32, phi: f32, fade: f32, _pad: f32 }
struct Cell {
  geom: vec4<f32>,           // centroid, 1 / area
  nbr: array<u32, 6>,
  side: array<u32, 6>,       // 2 e, plus 1 where the normal points in
  grad: array<f32, 18>,
  face: array<f32, 36>,
  _pad: vec2<u32>,
}
struct Side {
  normal: vec4<f32>,         // and its length
  mid: vec3<f32>,
  a: u32,                    // 6 cell + side, of the cell the normal points out of
  b: u32,                    // and of the other
  _p0: u32, _p1: u32, _p2: u32,
}
@group(0) @binding(0) var<uniform> A: Air;
const NONE = 0xffffffffu;
// Moist air (src/sphere/moist.ts): HEAT is cp times the virtual potential temperature, and the temperature it gives is divided by this.
override MOIST: bool = false;
// Whether the air may speed up and down (rise.wgsl), or every column is in hydrostatic balance.
override VERTICAL: bool = false;
// Whether the air has clouds and drops of its own that fall (drops.wgsl).
override CLOUDS: bool = false;
fn wet(vapor: f32) -> f32 { return select(1.0, 1.0 + 0.608 * vapor, MOIST); }
fn item(gid: vec3<u32>) -> u32 { return gid.x + gid.y * A.row; }
