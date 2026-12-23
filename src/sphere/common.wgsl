// The globe's solver (src/sphere/sphere_run.ts; plans/planet-weather.md): what its passes share.
// Cells and sides are listed one after another (src/sphere/grid.ts), and found by tables.
struct Globe {
  cells: u32,
  sides: u32,
  row: u32,      // cells an x row of workgroups covers, where there are more than a dispatch takes
  row_side: u32,
  radius: f32,
  omega: f32,    // the planet's spin about z
  g: f32,
  h0: f32,       // the mean depth at the start, which pressures are taken from
  map: vec4<u32>, // the map's width and height
  // What drives the layer (src/sphere/forcing.ts packForcing):
  heat: vec4<f32>, // the relaxation's rate, its pattern's size and kind, and the drag's rate
  stir: vec4<f32>, // the random eddies' energy per mass and time, their degree, the seed, and the bank's width
  deep: vec4<f32>, // the deep wind's angular speed at the equator, its jets, and the bank's size and latitude
}
@group(0) @binding(0) var<uniform> G: Globe;
const NONE = 0xffffffffu;

fn cell_of(gid: vec3<u32>) -> u32 { return gid.x + gid.y * G.row; }
fn side_of(gid: vec3<u32>) -> u32 { return gid.x + gid.y * G.row_side; }

// Over uneven ground (GlobeSpec.ground), NBR holds the ground's height under each cell after the neighbors.
override GROUND: bool = false;

// The pressure g h^2 / 2 less that of the mean depth, from the difference, so that it keeps its digits.
fn press(h: f32) -> f32 { return 0.5 * G.g * (h - G.h0) * (h + G.h0); }
