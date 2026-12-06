// The live stream's frame encoded on the GPU (stream/gpu_quant.ts): the records stream/codec.ts
// FrameEncoder makes, from the values the pack left (stream/pack.wgsl), with what the viewers
// hold of the last frame kept on the GPU, so only the records come back. Three passes:
//   qrange (a workgroup per block and variable): the block's range of its finite values, and
//     whether all are finite
//   qframe (a workgroup per variable): the frame's range; log2 if the variable may be sent so
//     and is positive everywhere; the error allowed, the range over 2^bits in the transform, or
//     what the viewers' colours allow when that is less (stored negated when the integers'
//     step is each block's own: viewers show a field computed from the variable)
//   qcode (a workgroup per block and variable): SAME when every value is within the error
//     allowed of what the viewer holds, UNIFORM when the block's range is within it, RAW when a
//     value is not finite (or bits say float32), else QUANT, its step no finer than twice the
//     error allowed (the record's top widened to say so); and what the viewer holds after
// and, when asked (QIN[5], the row length), a fourth:
//   qpred (a workgroup per block and variable): a QUANT record made PRED, as codec.ts
//     predictRecord does (what the viewer holds is unchanged: the same integers)
//
// QIN: [0] blocks, [1] variables, [2] cells per block, [3] bits (0: float32), [4] words per
// record slot, [5] the blocks' rows to predict along (0: no prediction; at most 4096 cells), then per variable (from 8) 1 if it may go out in log2, and (from 8 + nv) its place
// in the last frame's FRAME_PREV (NONE: not in it), then (from 8 + 2 nv) per block and variable
// the index of what the viewer holds in HELD_PREV (NONE: nothing), then per variable two f32s:
// the error the viewers' colours allow in log2 and as it is (codec.ts displayStep: -1, the
// block's own step; 3e38, none shows it). HELD_PREV and FRAME_PREV are
// the HELD_NEW and FRAME of the frame encoded before, read back or not.
// OUT: per block and variable a slot of QIN[4] words: the record's head (codec.ts head(): kind,
// planes, bits; lo; hi) and its byte planes; a RAW record that does not fit (a value not
// finite in a quantized frame) has its head alone, its values in HELD_NEW. Then per variable
// (from blocks * variables * slot) 1 if it went out in log2.
@group(0) @binding(0) var<storage, read> QIN: array<u32>;
@group(0) @binding(1) var<storage, read> VALS: array<f32>;
@group(0) @binding(2) var<storage, read> HELD_PREV: array<f32>;
@group(0) @binding(3) var<storage, read_write> HELD_NEW: array<f32>;
@group(0) @binding(4) var<storage, read_write> BLK: array<f32>;
@group(0) @binding(5) var<storage, read_write> FRAME: array<f32>;
@group(0) @binding(6) var<storage, read_write> OUT: array<u32>;
@group(0) @binding(7) var<storage, read> FRAME_PREV: array<f32>;

const NONE = 0xffffffffu;
const SAME = 0u;
const UNIFORM = 1u;
const QUANT = 2u;
const RAW = 3u;
const PRED = 4u;
const BIG = 3.0e38;
const WG = 256u;

var<workgroup> r_lo: array<f32, 256>;
var<workgroup> r_hi: array<f32, 256>;
var<workgroup> r_w: array<f32, 256>;
var<workgroup> r_ok: array<u32, 256>;

fn finite(x: f32) -> bool {
  // (Not NaN, not infinite: bit patterns, which no optimizer folds away.)
  return (bitcast<u32>(x) & 0x7f800000u) != 0x7f800000u;
}

// Reduce r_lo (min), r_hi (max), r_w (max) and r_ok (and) over the workgroup.
fn reduce(i: u32) {
  for (var s = WG / 2u; s > 0u; s >>= 1u) {
    workgroupBarrier();
    if (i < s) {
      r_lo[i] = min(r_lo[i], r_lo[i + s]);
      r_hi[i] = max(r_hi[i], r_hi[i + s]);
      r_w[i] = max(r_w[i], r_w[i + s]);
      r_ok[i] = r_ok[i] & r_ok[i + s];
    }
  }
  workgroupBarrier();
}

@compute @workgroup_size(256)
fn qrange(@builtin(workgroup_id) wg: vec3<u32>, @builtin(local_invocation_index) i: u32) {
  let nv = QIN[1];
  let cells = QIN[2];
  let rec = wg.x * nv + wg.y;
  var lo = BIG;
  var hi = -BIG;
  var ok = 1u;
  for (var c = i; c < cells; c += WG) {
    let x = VALS[rec * cells + c];
    if (finite(x)) {
      lo = min(lo, x);
      hi = max(hi, x);
    } else {
      ok = 0u;
    }
  }
  r_lo[i] = lo;
  r_hi[i] = hi;
  r_w[i] = 0.0;
  r_ok[i] = ok;
  reduce(i);
  if (i == 0u) {
    BLK[3u * rec] = r_lo[0];
    BLK[3u * rec + 1u] = r_hi[0];
    BLK[3u * rec + 2u] = f32(r_ok[0]);
  }
}

@compute @workgroup_size(256)
fn qframe(@builtin(workgroup_id) wg: vec3<u32>, @builtin(local_invocation_index) i: u32) {
  let n = QIN[0];
  let nv = QIN[1];
  let v = wg.x;
  var lo = BIG;
  var hi = -BIG;
  for (var b = i; b < n; b += WG) {
    lo = min(lo, BLK[3u * (b * nv + v)]);
    hi = max(hi, BLK[3u * (b * nv + v) + 1u]);
  }
  r_lo[i] = lo;
  r_hi[i] = hi;
  r_w[i] = 0.0;
  r_ok[i] = 1u;
  reduce(i);
  if (i == 0u) {
    let log = QIN[8u + v] != 0u && r_lo[0] > 0.0 && r_lo[0] < BIG;
    var g0 = r_lo[0];
    var g1 = r_hi[0];
    if (log) {
      g0 = log2(g0);
      g1 = log2(g1);
    }
    let bits = QIN[3];
    var eps = select(0.0, (g1 - g0) / exp2(f32(bits)), bits != 0u && g1 > g0);
    let shown = bitcast<f32>(QIN[8u + 2u * nv + n * nv + 2u * v + select(1u, 0u, log)]);
    if (shown < 0.0) {
      eps = -eps;
    } else {
      eps = min(eps, shown);
    }
    FRAME[4u * v] = select(0.0, 1.0, log);
    FRAME[4u * v + 1u] = g0;
    FRAME[4u * v + 2u] = g1;
    FRAME[4u * v + 3u] = eps;
  }
}

fn head(kind: u32, planes: u32, bits: u32) -> u32 {
  return kind | (planes << 8u) | (bits << 16u);
}

@compute @workgroup_size(256)
fn qcode(@builtin(workgroup_id) wg: vec3<u32>, @builtin(local_invocation_index) i: u32) {
  let n = QIN[0];
  let nv = QIN[1];
  let cells = QIN[2];
  let bits = QIN[3];
  let slot = QIN[4];
  let v = wg.y;
  let rec = wg.x * nv + v;
  let log = FRAME[4u * v] != 0.0;
  let own = FRAME[4u * v + 3u] < 0.0;
  let eps = abs(FRAME[4u * v + 3u]);
  let raw = bits == 0u;
  let prev = QIN[8u + 2u * nv + rec];
  // Held in the same transform as this frame's (log2 or not), to compare with.
  let wk = QIN[8u + nv + v];
  var held = false;
  if (prev != NONE && wk != NONE) { held = (FRAME_PREV[4u * wk] != 0.0) == log; }
  let ok = BLK[3u * rec + 2u] != 0.0;
  let base = rec * cells;
  // The block in the transform: its range, and how far it is from what the viewer holds.
  var lo = BIG;
  var hi = -BIG;
  var worst = 0.0;
  for (var c = i; c < cells; c += WG) {
    var x = VALS[base + c];
    if (log) { x = log2(x); }
    lo = min(lo, x);
    hi = max(hi, x);
    if (held) { worst = max(worst, abs(x - HELD_PREV[prev * cells + c])); }
  }
  r_lo[i] = lo;
  r_hi[i] = hi;
  r_w[i] = worst;
  r_ok[i] = 1u;
  reduce(i);
  lo = r_lo[0];
  hi = r_hi[0];
  var kind = QUANT;
  if (held && ok && !raw && r_w[0] <= eps) {
    kind = SAME;
  } else if (!ok || raw) {
    kind = RAW;
  } else if (hi - lo <= eps) {
    kind = UNIFORM;
  }
  let o = rec * slot;
  let L = f32((1u << bits) - 1u);
  let planes = select(1u, 2u, bits > 8u);
  if (kind == SAME) {
    if (i == 0u) { OUT[o] = head(SAME, 0u, 0u); OUT[o + 1u] = 0u; OUT[o + 2u] = 0u; }
    for (var c = i; c < cells; c += WG) { HELD_NEW[base + c] = HELD_PREV[prev * cells + c]; }
    return;
  }
  if (kind == RAW) {
    if (i == 0u) { OUT[o] = head(RAW, 4u, 32u); OUT[o + 1u] = 0u; OUT[o + 2u] = 0u; }
    for (var c = i; c < cells; c += WG) {
      var x = VALS[base + c];
      if (log) { x = log2(x); }
      HELD_NEW[base + c] = x;
    }
    // (Four planes when the slot has room for them: bits say float32.)
    if (raw) {
      let words = cells / 4u;
      for (var w = i; w < words; w += WG) {
        var pl = vec4<u32>(0u);
        for (var j = 0u; j < 4u; j++) {
          var x = VALS[base + 4u * w + j];
          if (log) { x = log2(x); }
          let u = bitcast<u32>(x);
          pl |= ((vec4<u32>(u) >> vec4<u32>(0u, 8u, 16u, 24u)) & vec4<u32>(255u)) << vec4<u32>(8u * j);
        }
        OUT[o + 3u + w] = pl.x;
        OUT[o + 3u + words + w] = pl.y;
        OUT[o + 3u + 2u * words + w] = pl.z;
        OUT[o + 3u + 3u * words + w] = pl.w;
      }
    }
    return;
  }
  if (kind == UNIFORM) {
    let mid = (lo + hi) * 0.5;
    if (i == 0u) { OUT[o] = head(UNIFORM, 0u, bits); OUT[o + 1u] = bitcast<u32>(mid); OUT[o + 2u] = bitcast<u32>(mid); }
    for (var c = i; c < cells; c += WG) { HELD_NEW[base + c] = mid; }
    return;
  }
  // (No finer than twice the error allowed: the record's top widened to say so.)
  if (!own) { hi = lo + max((hi - lo) / L, 2.0 * eps) * L; }
  if (i == 0u) { OUT[o] = head(QUANT, planes, bits); OUT[o + 1u] = bitcast<u32>(lo); OUT[o + 2u] = bitcast<u32>(hi); }
  let scale = L / (hi - lo);
  let step = (hi - lo) / L;
  let words = cells / 4u;
  for (var w = i; w < words; w += WG) {
    var lo8 = 0u;
    var hi8 = 0u;
    for (var j = 0u; j < 4u; j++) {
      let c = 4u * w + j;
      var x = VALS[base + c];
      if (log) { x = log2(x); }
      let q = u32(clamp(floor((x - lo) * scale + 0.5), 0.0, L));
      HELD_NEW[base + c] = lo + f32(q) * step;
      lo8 |= (q & 255u) << (8u * j);
      hi8 |= (q >> 8u) << (8u * j);
    }
    OUT[o + 3u + w] = lo8;
    if (planes == 2u) { OUT[o + 3u + words + w] = hi8; }
  }
}

// Each variable's transform, after the records: what the frame's JSON says (`log`).
@compute @workgroup_size(1)
fn qlogs() {
  let nv = QIN[1];
  let at = QIN[0] * nv * QIN[4];
  for (var v = 0u; v < nv; v++) { OUT[at + v] = u32(FRAME[4u * v]); }
}

// A QUANT record made PRED in place (codec.ts predictRecord): the integers to workgroup memory,
// two to a word, then each one's difference from the median predictor of LOCO-I, modulo 2^bits,
// zigzagged. The prediction reads integers other threads wrote: hence workgroup memory, and
// blocks of at most 4096 cells (the caller predicts no larger ones).
var<workgroup> p_q: array<u32, 2048>;
var<workgroup> p_head: u32;

fn pq(c: u32) -> u32 {
  return (p_q[c >> 1u] >> (16u * (c & 1u))) & 0xffffu;
}

fn med(c: u32, row: u32) -> u32 {
  let x = c % row;
  if (c < row) {
    if (x == 0u) { return 0u; }
    return pq(c - 1u);
  }
  if (x == 0u) { return pq(c - row); }
  let a = pq(c - 1u);
  let b = pq(c - row);
  let d = pq(c - row - 1u);
  if (d >= max(a, b)) { return min(a, b); }
  if (d <= min(a, b)) { return max(a, b); }
  return a + b - d;
}

@compute @workgroup_size(256)
fn qpred(@builtin(workgroup_id) wg: vec3<u32>, @builtin(local_invocation_index) i: u32) {
  let nv = QIN[1];
  let cells = QIN[2];
  let slot = QIN[4];
  let row = QIN[5];
  let o = (wg.x * nv + wg.y) * slot;
  if (i == 0u) { p_head = OUT[o]; }
  let h = workgroupUniformLoad(&p_head);
  if ((h & 255u) != QUANT) { return; }
  let planes = (h >> 8u) & 255u;
  let bits = (h >> 16u) & 255u;
  let words = cells / 4u;
  for (var w = i; w < words; w += WG) {
    let a = OUT[o + 3u + w];
    var b = 0u;
    if (planes == 2u) { b = OUT[o + 3u + words + w]; }
    let q0 = (a & 255u) | ((b & 255u) << 8u);
    let q1 = ((a >> 8u) & 255u) | (((b >> 8u) & 255u) << 8u);
    let q2 = ((a >> 16u) & 255u) | (((b >> 16u) & 255u) << 8u);
    let q3 = (a >> 24u) | ((b >> 24u) << 8u);
    p_q[2u * w] = q0 | (q1 << 16u);
    p_q[2u * w + 1u] = q2 | (q3 << 16u);
  }
  workgroupBarrier();
  let mask = (1u << bits) - 1u;
  let half = 1u << (bits - 1u);
  for (var w = i; w < words; w += WG) {
    var lo8 = 0u;
    var hi8 = 0u;
    for (var j = 0u; j < 4u; j++) {
      let c = 4u * w + j;
      let d = (pq(c) - med(c, row)) & mask;
      let z = select(2u * (mask + 1u - d) - 1u, 2u * d, d < half);
      lo8 |= (z & 255u) << (8u * j);
      hi8 |= ((z >> 8u) & 255u) << (8u * j);
    }
    OUT[o + 3u + w] = lo8;
    if (planes == 2u) { OUT[o + 3u + words + w] = hi8; }
  }
  if (i == 0u) { OUT[o] = PRED | (planes << 8u) | (bits << 16u) | (row << 24u); }
}
