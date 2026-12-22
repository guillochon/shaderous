// Requires a storage buffer RANGE: array<atomic<u32>, 132>.
// Running range of what the pass draws, for the automatic color range: a minimum, a maximum
// and the smallest positive value (for a log scale), as order-preserving integers (range_key),
// and a histogram of |value|, so that a few extreme cells (inside a sink, at a corner) need not
// set the range. Reduced in each workgroup, then once per workgroup into RANGE.
const HIST_BINS = 128u;
const HIST_LOG_LO = -20.0;          // log10 |value| at the lower edge of the first bin
const HIST_PER_DECADE = 3.2;        // bins per decade: 128 bins span 1e-20 to 1e20
var<workgroup> w_lo: atomic<u32>;
var<workgroup> w_hi: atomic<u32>;
var<workgroup> w_pos: atomic<u32>;
var<workgroup> w_hist: array<atomic<u32>, 128>;

// A float's bits, rearranged so that integer order is float order (negative values too).
fn range_key(x: f32) -> u32 {
  let b = bitcast<u32>(x);
  return select(b ^ 0x80000000u, ~b, (b & 0x80000000u) != 0u);
}

fn range_begin(lix: u32) {
  if (lix < HIST_BINS) { atomicStore(&w_hist[lix], 0u); }
  if (lix == 0u) {
    atomicStore(&w_lo, 0xffffffffu);
    atomicStore(&w_hi, 0u);
    atomicStore(&w_pos, 0xffffffffu);
  }
  workgroupBarrier();
}

fn range_add(x: f32) {
  range_add_w(x, 1u);
}

// As range_add, counting the value w times in the histogram (a cell as large as w others).
fn range_add_w(x: f32, w: u32) {
  if (x != x || abs(x) > 3.0e38) { return; }
  let k = range_key(x);
  atomicMin(&w_lo, k);
  atomicMax(&w_hi, k);
  if (x > 0.0) { atomicMin(&w_pos, k); }
  let a = abs(x);
  var bin = 0u;
  if (a > 0.0) { bin = u32(clamp(floor((log(a) * 0.4342944819 - HIST_LOG_LO) * HIST_PER_DECADE), 0.0, f32(HIST_BINS - 1u))); }
  atomicAdd(&w_hist[bin], w);
}

fn range_end(lix: u32) {
  workgroupBarrier();
  if (lix < HIST_BINS) {
    let n = atomicLoad(&w_hist[lix]);
    if (n > 0u) { atomicAdd(&RANGE[4u + lix], n); }
  }
  if (lix == 0u) {
    let lo = atomicLoad(&w_lo);
    if (lo != 0xffffffffu) {
      atomicMin(&RANGE[0], lo);
      atomicMax(&RANGE[1], atomicLoad(&w_hi));
      atomicMin(&RANGE[2], atomicLoad(&w_pos));
    }
  }
}
