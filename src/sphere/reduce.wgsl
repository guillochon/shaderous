// The largest of the workgroups' rates, for the clock (hydro/clock.wgsl). Doubled: the page's Courant
// number is of a square cell's step split over two axes; here one signal crosses half as much of
// the spacing, with all six sides taken at once.
@group(0) @binding(2) var<storage, read> RATES: array<f32>;
@group(0) @binding(3) var<storage, read_write> RED: array<f32>;

@compute @workgroup_size(1)
fn main() {
  var s = 0.0;
  for (var i = 0u; i < arrayLength(&RATES); i++) { s = max(s, RATES[i]); }
  RED[0] = 2.0 * s;
  RED[1] = 0.0;
}
