// The largest of the workgroups' rates, for the clock (hydro/clock.wgsl). Doubled: the page's Courant
// number is of a square cell's step split over two axes; here one signal crosses half as much of
// the spacing, with all six sides taken at once.
@group(0) @binding(2) var<storage, read> RATES: array<f32>;
@group(0) @binding(3) var<storage, read_write> RED: array<f32>;

var<workgroup> LARGEST: array<f32, 256>;

@compute @workgroup_size(256)
fn main(@builtin(local_invocation_index) l: u32) {
  var s = 0.0;
  for (var i = l; i < arrayLength(&RATES); i += 256u) { s = max(s, RATES[i]); }
  LARGEST[l] = s;
  workgroupBarrier();
  for (var half = 128u; half > 0u; half /= 2u) {
    if (l < half) { LARGEST[l] = max(LARGEST[l], LARGEST[l + half]); }
    workgroupBarrier();
  }
  if (l == 0u) {
    RED[0] = 2.0 * LARGEST[0];
    RED[1] = 0.0;
  }
}
