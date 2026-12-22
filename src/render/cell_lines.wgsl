// The boundaries of the grid's cells (ViewState.showCells), for the slice and the globe.

// How strongly a pixel lies on a boundary `away` pixels from it, of a cell `wide` pixels across:
// a line a pixel wide, which fades out where cells are too small on the screen to tell apart.
fn cell_line(away: f32, wide: f32) -> f32 {
  return (1.0 - smoothstep(0.4, 1.1, away)) * smoothstep(4.0, 9.0, wide);
}

// How strongly a pixel lies on the outline of a block of cells, as cell_line has it: more than twice as
// thick, so that the two are told apart where both are drawn, and thinner around blocks small on the screen.
fn block_line(away: f32, wide: f32) -> f32 {
  let half = clamp(wide / 20.0, 0.5, 1.5);
  return (1.0 - smoothstep(half, half + 0.7, away)) * smoothstep(4.0, 9.0, wide);
}

// The same as cell_line between two cells of a globe, a the nearer to the unit vector p: a point is on the
// boundary where the two are as near. p changes by px and py from a pixel to the next.
fn globe_line(p: vec3<f32>, px: vec3<f32>, py: vec3<f32>, a: vec3<f32>, b: vec3<f32>) -> f32 {
  let ab = a - b;
  let slope = max(length(vec2<f32>(dot(ab, px), dot(ab, py))), 1.0e-12);
  return cell_line(dot(p, ab) / slope, dot(ab, ab) / slope);
}

// A color with a cell line over it: darker on a light color, lighter on a dark one.
fn cell_inked(col: vec3<f32>, line: f32) -> vec3<f32> { return inked(col, 0.45 * line); }
fn inked(col: vec3<f32>, a: f32) -> vec3<f32> {
  let light = dot(col, vec3<f32>(0.299, 0.587, 0.114));
  return mix(col, vec3<f32>(select(1.0, 0.0, light > 0.45)), a);
}
