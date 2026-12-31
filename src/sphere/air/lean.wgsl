// What rise_stand.wgsl keeps after the layers' own in PHI, two numbers to an entry, where the air may speed up and down.
fn after(first: u32, q: u32) -> f32 {
  let x = PHI[first + (q >> 1u)];
  return select(x.x, x.y, (q & 1u) == 1u);
}
// A layer's dp'/dpi, by which the air's own speeding up and down adds to the push along a slope.
fn lean(q: u32) -> f32 { return after(A.cells * A.layers, q); }
// The speed up at a layer's middle.
fn climb(q: u32) -> f32 { return after(A.cells * A.layers + ((A.cells * A.layers + 1u) >> 1u), q); }
