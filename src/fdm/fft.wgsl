// One axis of a 3D FFT, in place: each workgroup reads whole lines of the grid along AXIS into
// workgroup memory, transforms them (iterative radix-2, decimation in time, loaded in
// bit-reversed order) and writes them back. A 3D transform is three such passes, one per axis;
// the inverse scales by 1 / n on each. What a pass also does is set by override constants:
//
//   FIELD  0: transform psi; 1: the auxiliary field
//   OP     0: forward; 1: inverse; 2: forward, multiply by the step's factor, inverse (the last
//          axis, where every wavenumber is known): exp(-i dt k^2 / (2 m / hbar)) for psi (the
//          drift), -1 / k^2 for the auxiliary field (the source becomes the potential)
//   KICK   psi only, on loading: psi *= exp(-i (m / hbar) V kick) (V in the auxiliary field)
//   SOURCE psi only, on storing: the auxiliary field becomes 4 pi G (|psi|^2 - mean)
#include "fdm/common.wgsl"

@group(0) @binding(1) var<storage, read_write> PSI: array<vec2<f32>>;
@group(0) @binding(2) var<storage, read_write> AUX: array<vec2<f32>>;
// exp(-2 pi i m / n) for m < n / 2, worked out in float64 and rounded once (fdm/fdm_run.ts).
@group(0) @binding(3) var<storage, read> TW: array<vec2<f32>>;

override AXIS: u32 = 0u;
override FIELD: u32 = 0u;
override OP: u32 = 0u;
override KICK: bool = false;
override SOURCE: bool = false;

// A workgroup holds TOTAL complex values: TOTAL / n lines. Each of its THREADS invocations does
// one butterfly per stage, and loads and stores two values.
const TOTAL = 512u;
const THREADS = 256u;
var<workgroup> buf: array<vec2<f32>, 512>;
// TW, held by the workgroup
var<workgroup> tw: array<vec2<f32>, 256>;

fn bitrev(s: u32) -> u32 {
  return reverseBits(s) >> (32u - F.log2n);
}

// Grid index of position s along line `line` (which numbers the other two coordinates, the
// lower axis fastest).
fn cell(line: u32, s: u32) -> u32 {
  let n = F.n;
  let u = line % n;
  let v = line / n;
  if (AXIS == 0u) { return s + n * (u + n * v); }
  if (AXIS == 1u) { return u + n * (s + n * v); }
  return u + n * (v + n * s);
}

// Line (within the workgroup) and position along it of the e-th value a workgroup moves. Along
// x a line is contiguous in memory; along y and z neighboring invocations take neighboring lines,
// so that their reads are as close in memory as they can be.
fn split(e: u32, lines: u32) -> vec2<u32> {
  if (AXIS == 0u) { return vec2<u32>(e / F.n, e % F.n); }
  return vec2<u32>(e % lines, e / lines);
}

fn load(idx: u32) -> vec2<f32> {
  if (FIELD == 0u) { return PSI[idx]; }
  return AUX[idx];
}

fn store(idx: u32, z: vec2<f32>) {
  if (FIELD == 0u) { PSI[idx] = z; } else { AUX[idx] = z; }
}

// log2(n) stages of butterflies over every line in buf (in bit-reversed order on entry, natural
// order on exit). `inverse` conjugates the twiddles.
fn butterflies(t: u32, inverse: bool) {
  let n = F.n;
  let half = n / 2u;
  let l = t / half;
  let b = t % half;
  for (var h = 1u; h < n; h = h << 1u) {
    workgroupBarrier();
    let pos = b % h;
    let i0 = l * n + (b / h) * 2u * h + pos;
    let i1 = i0 + h;
    var w = tw[pos * (half / h)];
    if (inverse) { w.y = -w.y; }
    let a = buf[i0];
    let c = cmul(w, buf[i1]);
    buf[i0] = a + c;
    buf[i1] = a - c;
  }
  workgroupBarrier();
}

@compute @workgroup_size(256)
fn main(@builtin(workgroup_id) wg: vec3<u32>, @builtin(num_workgroups) nwg: vec3<u32>, @builtin(local_invocation_index) t: u32) {
  let n = F.n;
  let lines = TOTAL / n;
  let first = (wg.x + wg.y * nwg.x) * lines;
  for (var m = t; m < n / 2u; m += THREADS) {
    tw[m] = TW[m];
  }

  for (var e = t; e < TOTAL; e += THREADS) {
    let q = split(e, lines);
    let idx = cell(first + q.x, q.y);
    var z = load(idx);
    if (KICK) { z = cmul(z, cis(-F.m_hbar * F.kick * AUX[idx].x)); }
    buf[q.x * n + bitrev(q.y)] = z;
  }
  butterflies(t, OP == 1u);

  if (OP == 2u) {
    // Multiply each mode by the step's factor, and put the line back in bit-reversed order for
    // the inverse transform. Memory holds the two other axes in natural order: this is the last
    // axis transformed.
    var keep: array<vec2<f32>, 2>;
    var at: array<u32, 2>;
    for (var r = 0u; r < 2u; r++) {
      let e = t + r * THREADS;
      let l = e / n;
      let s = e % n;
      let line = first + l;
      let kx = kindex(line % n);
      let ky = kindex(line / n);
      let kz = kindex(s);
      let k2 = F.dk * F.dk * (kx * kx + ky * ky + kz * kz);
      var z = buf[e];
      if (FIELD == 0u) {
        z = cmul(z, cis(-F.dt * k2 / (2.0 * F.m_hbar)));
      } else {
        z = select(-z / k2, vec2<f32>(0.0), k2 == 0.0);
      }
      keep[r] = z;
      at[r] = l * n + bitrev(s);
    }
    workgroupBarrier();
    for (var r = 0u; r < 2u; r++) { buf[at[r]] = keep[r]; }
    butterflies(t, true);
  }

  let scale = select(1.0, 1.0 / f32(n), OP != 0u);
  for (var e = t; e < TOTAL; e += THREADS) {
    let q = split(e, lines);
    let idx = cell(first + q.x, q.y);
    let z = buf[q.x * n + q.y] * scale;
    store(idx, z);
    if (SOURCE) { AUX[idx] = vec2<f32>(F.src * (dot(z, z) - F.rho_mean), 0.0); }
  }
}
