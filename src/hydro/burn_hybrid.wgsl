// The hybrid burning step (burn/hybrid.ts; float64 prototype tools/burn/qse_proto.py, _blend): the
// reference network's own paths, tabulated, where they describe the state, blended smoothly with
// the trained network (hydro/burn_net_core.wgsl) everywhere else. Three tables, tried in turn,
// each taking a weight w of what is left of the step and passing 1 - w on:
//   frozen   states that do not burn over the step (cool carbon-free ash): no change;
//   oxygen   stage 2 (Townsley et al. 2016): carbon gone, oxygen burning, along self-heated
//            paths at the cell's density, matched by the cell's temperature and silicon group at
//            its oxygen (eight paths, blended). X_O is the clock. A cell that reaches the stage's
//            end within the step goes on along the same paths into silicon burning; where those
//            are not tabulated, the time left starts the hybrid again from the stage's end;
//   silicon  stage 3 at constant temperature (the mean of the temperatures before and after its
//            step: predictor-corrector), the iron group the clock: the path's change over the
//            step added to the cell's composition, and the cell pulled toward the path's
//            composition by 1 - exp(-dt / tau), tau = H_SI_RELAX.
// What is left goes to the network. Every gate's weight falls smoothly to 0 (ramp), so the step
// is continuous where a gate flips. Stage 1 (carbon) and the self-heated stage 3 are off, as in
// the prototype by default.
//
// The including pass supplies hyb_temp(dq, X1): the temperature (K) after the composition goes
// from the step's start to X1 at fixed density, releasing dq erg/g into the gas (its equation of
// state; train.heat in the prototype).
//
// Tables: HT (binding 13), laid out as tools/burn/export_hybrid.py writes them; constants (H_*)
// from the <burn_hybrid> slot (burn/hybrid.ts hybridSlot). No function-local array is indexed by
// a value known only at run time (the eight paths are two vec4s and explicit calls).

@group(0) @binding(13) var<storage, read> HT: array<u32>;

fn hf(k: u32) -> f32 { return bitcast<f32>(HT[k]); }

// 13 mass fractions stored as 16-bit fractions of 1, two to a word, from word k.
fn hx(k: u32) -> array<f32, 13> {
  let a = unpack2x16unorm(HT[k]);
  let b = unpack2x16unorm(HT[k + 1u]);
  let c = unpack2x16unorm(HT[k + 2u]);
  let d = unpack2x16unorm(HT[k + 3u]);
  let e = unpack2x16unorm(HT[k + 4u]);
  let f = unpack2x16unorm(HT[k + 5u]);
  let g = unpack2x16unorm(HT[k + 6u]);
  return array<f32, 13>(a.x, a.y, b.x, b.y, c.x, c.y, d.x, d.y, e.x, e.y, f.x, f.y, g.x);
}

// Smoothstep weight, 0 at x = zero and 1 at x = one (either order).
fn ramp(x: f32, zero: f32, one: f32) -> f32 {
  let s = clamp((x - zero) / (one - zero), 0.0, 1.0);
  return s * s * (3.0 - 2.0 * s);
}

// Weight for a fractional grid index f on n nodes: 0 at and past either edge, 1 from H_EDGE_1 in.
fn hyb_edge(f: f32, n: f32) -> f32 { return ramp(min(f, n - 1.0 - f), 0.0, H_EDGE_1); }

// 1 - exp(-x), accurate for small x.
fn one_minus_exp(x: f32) -> f32 {
  if (x < 1e-3) { return x * (1.0 - x * (0.5 - x / 6.0)); }
  return 1.0 - exp(-x);
}

// log(1 + x), accurate for small x.
fn log_1p(x: f32) -> f32 {
  if (x < 1e-3) { return x * (1.0 - x * (0.5 - x / 3.0)); }
  return log(1.0 + x);
}

fn hyb_sum(X: array<f32, 13>) -> f32 {
  var s = 0.0;
  for (var i = 0u; i < 13u; i++) { s += X[i]; }
  return s;
}

// Nuclear energy released (erg/g) going from X0 to X1.
fn hyb_dq(X0: array<f32, 13>, X1: array<f32, 13>) -> f32 {
  var s = 0.0;
  for (var i = 0u; i < 13u; i++) { s += NET_Q[i] * (X1[i] - X0[i]); }
  return s * 1e18;
}

// ---- Frozen: states that do not burn over dt ----

fn hyb_frozen(lr: f32, T: f32, X: array<f32, 13>, dt: f32) -> f32 {
  let t9 = T * 1e-9;
  let cool = max(ramp(t9, 1.0, 0.95), ramp(t9, 1.5, 1.45) * ramp(lr, 9.0, 8.9));
  return ramp(X[0], H_HE_MAX, H_HE_MAX_1) * cool * hyb_edge((lr - H_O_LR0) / H_O_DLR, f32(H_O_NR))
    * ramp(log(dt), log(H_FROZEN_DT), log(0.5 * H_FROZEN_DT)) * ramp(X[1], H_C_OFF, 0.5 * H_C_OFF);
}

// ---- Silicon: the constant-temperature path table (qse_proto.path_step) ----

// A cell's square of the table: corner weights (renormalized over the corners with a path) and
// node indices, and the weight for how much of the square is valid times the grid-edge ramps.
struct SiSquare { c: vec4<f32>, n: vec4<u32>, wv: f32 }

fn si_square(lr: f32, t9: f32) -> SiSquare {
  let fi0 = (lr - H_SI_LR0) / H_SI_DLR;
  let fj0 = (t9 - H_SI_T90) / H_SI_DT9;
  let fi = clamp(fi0, 0.0, f32(H_SI_NR) - 1.000001);
  let fj = clamp(fj0, 0.0, f32(H_SI_NT) - 1.000001);
  let i = u32(fi);
  let j = u32(fj);
  let u = fi - f32(i);
  let v = fj - f32(j);
  let n = vec4<u32>(i * H_SI_NT + j, (i + 1u) * H_SI_NT + j, i * H_SI_NT + j + 1u, (i + 1u) * H_SI_NT + j + 1u);
  let valid = vec4<f32>(hf(H_SI_VALID + n.x), hf(H_SI_VALID + n.y), hf(H_SI_VALID + n.z), hf(H_SI_VALID + n.w));
  let c = vec4<f32>((1.0 - u) * (1.0 - v), u * (1.0 - v), (1.0 - u) * v, u * v) * valid;
  let s = c.x + c.y + c.z + c.w;
  return SiSquare(c / select(1.0, s, s > 0.0), n, s * hyb_edge(fi0, f32(H_SI_NR)) * hyb_edge(fj0, f32(H_SI_NT)));
}

// The square's value of a per-node quantity: word base + node * stride + k.
fn si_at(q: SiSquare, base: u32, stride: u32, k: u32) -> f32 {
  return q.c.x * hf(base + q.n.x * stride + k) + q.c.y * hf(base + q.n.y * stride + k)
    + q.c.z * hf(base + q.n.z * stride + k) + q.c.w * hf(base + q.n.w * stride + k);
}

fn si_X(q: SiSquare, k: u32) -> array<f32, 13> {
  var X: array<f32, 13>;
  for (var s = 0u; s < 13u; s++) { X[s] = si_at(q, H_SI_X, H_SI_P * 13u, k * 13u + s); }
  return X;
}

// Where v falls on a nondecreasing sequence (the running maximum of its points): the segment
// k - 1, k of the first point at or past v (clamped to the ends), and the sequence's values there.
struct Seg { k: u32, a: f32, b: f32 }

// The path's progress at each of its points (running maximum), located at p.
fn si_find_p(q: SiSquare, g0: f32, inv: f32, p: f32) -> Seg {
  var m = -1e30;
  var prev = -1e30;
  var k = 0u;
  loop {
    prev = m;
    m = max(m, (si_at(q, H_SI_GFE, H_SI_P, k) - g0) * inv);
    if ((m >= p && k >= 1u) || k == H_SI_P - 1u) { break; }
    k++;
  }
  return Seg(max(k, 1u), prev, m);
}

// log(t + t1) at each point (running maximum), located at v.
fn si_find_t(q: SiSquare, t1: f32, v: f32) -> Seg {
  var m = -1e30;
  var prev = -1e30;
  var k = 0u;
  loop {
    prev = m;
    m = max(m, log(si_at(q, H_SI_T, H_SI_P, k) + t1));
    if ((m >= v && k >= 1u) || k == H_SI_P - 1u) { break; }
    k++;
  }
  return Seg(max(k, 1u), prev, m);
}

// The running maximum of log(t + t1) at points k - 1 and k.
fn si_lt_at(q: SiSquare, t1: f32, k: u32) -> vec2<f32> {
  var m = -1e30;
  var prev = -1e30;
  for (var j = 0u; j <= k; j++) {
    prev = m;
    m = max(m, log(si_at(q, H_SI_T, H_SI_P, j) + t1));
  }
  return vec2<f32>(prev, m);
}

struct HybStep { w: f32, X: array<f32, 13> }

// One step of dt along the silicon path at temperature T: its weight (0 off the path) and the
// composition after it.
fn si_step(lr: f32, T: f32, X: array<f32, 13>, dt: f32) -> HybStep {
  var out = HybStep(0.0, X);
  let q = si_square(lr, T * 1e-9);
  let g0 = q.c.x * hf(H_SI_G0 + q.n.x) + q.c.y * hf(H_SI_G0 + q.n.y) + q.c.z * hf(H_SI_G0 + q.n.z) + q.c.w * hf(H_SI_G0 + q.n.w);
  let ge = q.c.x * hf(H_SI_GE + q.n.x) + q.c.y * hf(H_SI_GE + q.n.y) + q.c.z * hf(H_SI_GE + q.n.z) + q.c.w * hf(H_SI_GE + q.n.w);
  if (!(ge > g0)) { return out; }
  let inv = 1.0 / (ge - g0);
  let p = (X[9] + X[10] + X[11] + X[12] - g0) * inv;
  var wt = q.wv * ramp(p, H_P_OFF, 0.0) * ramp(X[1] + X[2], H_CO_ON, H_CO_ON_1);
  if (!(wt > 0.0)) { return out; }
  // where the cell is on the path: point i + f by progress, l* in log(t + t1)
  let sp = si_find_p(q, g0, inv, p);
  let i = sp.k - 1u;
  let span = sp.b - sp.a;
  let f = select(1.0, clamp((p - sp.a) / span, 0.0, 1.0), span > 0.0);
  let t1 = max(si_at(q, H_SI_T, H_SI_P, 1u), 1e-12);
  let lti = si_lt_at(q, t1, i + 1u);
  let lspan = lti.y - lti.x;
  let l_star = lti.x + f * lspan;
  // dt later: log(exp(l*) + dt) = l* + delta, delta taken directly (l* + dt in single precision
  // would lose a small step against the time already on the path)
  let delta = log_1p(dt * exp(-l_star));
  let Xi = si_X(q, i);
  let Xi1 = si_X(q, i + 1u);
  var Xhere: array<f32, 13>;
  for (var s = 0u; s < 13u; s++) { Xhere[s] = Xi[s] + f * (Xi1[s] - Xi[s]); }
  var dX: array<f32, 13>;
  if (lspan > 0.0 && l_star + delta <= lti.y) {
    // within the same segment: the change is the share of it the step covers
    let g = delta / lspan;
    for (var s = 0u; s < 13u; s++) { dX[s] = g * (Xi1[s] - Xi[s]); }
  } else {
    let st = si_find_t(q, t1, l_star + delta);
    let j = st.k - 1u;
    let tspan = st.b - st.a;
    let g = select(1.0, clamp((l_star + delta - st.a) / tspan, 0.0, 1.0), tspan > 0.0);
    let Xj = si_X(q, j);
    let Xj1 = si_X(q, j + 1u);
    for (var s = 0u; s < 13u; s++) { dX[s] = Xj[s] + g * (Xj1[s] - Xj[s]) - Xhere[s]; }
  }
  // the path's change added to the cell's own composition, and the cell pulled toward the path's
  let lam = one_minus_exp(dt / H_SI_RELAX);
  var Xn: array<f32, 13>;
  var sn = 0.0;
  for (var s = 0u; s < 13u; s++) {
    Xn[s] = max(X[s] + dX[s] + lam * (Xhere[s] - X[s]), 0.0);
    sn += Xn[s];
  }
  // a cell whose helium differs from the path's is not on it
  wt *= ramp(abs(X[0] - Xhere[0]), H_HE_SLACK_SI, H_SLACK_1 * H_HE_SLACK_SI);
  // clipping adds mass: scaled back to the cell's
  let k = hyb_sum(X) / max(sn, 1e-30);
  for (var s = 0u; s < 13u; s++) { Xn[s] *= k; }
  return HybStep(wt, Xn);
}

// The silicon table (qse_proto.silicon_table): the path at the cell's temperature, then again at
// the mean of that and the temperature after it; the smaller of the two weights. X0: the network
// step's start, from which hyb_temp counts the energy released.
fn si_table(lr: f32, T: f32, X: array<f32, 13>, dt: f32, X0: array<f32, 13>) -> HybStep {
  let a = si_step(lr, T, X, dt);
  if (!(a.w > 0.0)) { return HybStep(0.0, X); }
  let Ta = hyb_temp(hyb_dq(X0, a.X), a.X);
  var b = si_step(lr, 0.5 * (T + Ta), X, dt);
  b.w = min(a.w, b.w);
  return b;
}

// ---- Oxygen: stage 2 along self-heated paths (qse_proto._stage2, oxygen_table) ----

// A path's (temperature, silicon group) at oxygen level l: density row r, start C c, start T t.
fn ox_sel(r: u32, c: u32, l: u32, t: u32) -> vec2<f32> {
  let k = H_O_SEL + 2u * (((r * H_O_NC + c) * H_O_LEND + l) * H_O_NT + t);
  return vec2<f32>(hf(k), hf(k + 1u));
}

// For one density row and start C: the two start temperatures whose paths bracket the cell's
// temperature at its oxygen (level i + f): the first such pair (qse_proto._bracket), the weight
// toward the hotter, whether there is one, and the silicon group there.
struct TBracket { k: u32, v: f32, ok: bool, g: f32 }

fn ox_bracket(r: u32, c: u32, i: u32, f: f32, T: f32) -> TBracket {
  var a0 = ox_sel(r, c, i, 0u);
  var a1 = ox_sel(r, c, i + 1u, 0u);
  for (var t = 0u; t + 1u < H_O_NT; t++) {
    let b0 = ox_sel(r, c, i, t + 1u);
    let b1 = ox_sel(r, c, i + 1u, t + 1u);
    // present at both levels (T >= 0) on both paths
    if (a0.x >= 0.0 && a1.x >= 0.0 && b0.x >= 0.0 && b1.x >= 0.0) {
      let Ta = a0.x + f * (a1.x - a0.x);
      let Tb = b0.x + f * (b1.x - b0.x);
      if (Ta <= T && T <= Tb && Tb > Ta) {
        let v = clamp((T - Ta) / (Tb - Ta), 0.0, 1.0);
        let Ga = a0.y + f * (a1.y - a0.y);
        let Gb = b0.y + f * (b1.y - b0.y);
        return TBracket(t, v, true, (1.0 - v) * Ga + v * Gb);
      }
    }
    a0 = b0;
    a1 = b1;
  }
  return TBracket(0u, 0.0, false, 0.0);
}

// One density row's four paths (start C k and k + 1, two start temperatures each): their table
// cells and weights (times the row's), whether the row matches, and its share of the blend band.
struct OxRow { ids: vec4<u32>, w: vec4<f32>, ok: bool, soft: f32 }

fn ox_row(r: u32, wr: f32, i: u32, f: f32, T: f32, gcell: f32) -> OxRow {
  // qse_proto._pick over the start C: the first adjacent pair whose silicon groups bracket the
  // cell's; failing that, the nearest within G_SLACK. And _gap for the blend band.
  var has = false;
  var k = 0u;
  var w = 0.0;
  var dmin = 1e30;
  var near = 0u;
  var pg = 0.0;
  var pok = false;
  for (var c = 0u; c < H_O_NC; c++) {
    let b = ox_bracket(r, c, i, f, T);
    if (b.ok) {
      let d = abs(b.g - gcell);
      if (d < dmin) { dmin = d; near = c; }
      if (!has && pok && c > 0u && (pg - gcell) * (b.g - gcell) <= 0.0 && pg != b.g) {
        has = true;
        k = c - 1u;
        w = clamp((gcell - pg) / (b.g - pg), 0.0, 1.0);
      }
    }
    pg = b.g;
    pok = b.ok;
  }
  if (!has) {
    k = min(near, H_O_NC - 2u);
    w = select(0.0, 1.0, near == H_O_NC - 1u);
  }
  var ok = has || dmin <= H_G_SLACK;
  let gap = select(dmin, 0.0, has);
  let b0 = ox_bracket(r, k, i, f, T);
  let b1 = ox_bracket(r, k + 1u, i, f, T);
  ok = ok && (b0.ok || 1.0 - w <= 0.0) && (b1.ok || w <= 0.0);
  let cell = (r * H_O_NT) * H_O_NC;
  let ids = vec4<u32>(cell + b0.k * H_O_NC + k, cell + (b0.k + 1u) * H_O_NC + k,
                      cell + b1.k * H_O_NC + k + 1u, cell + (b1.k + 1u) * H_O_NC + k + 1u);
  let wv = wr * vec4<f32>((1.0 - w) * (1.0 - b0.v), (1.0 - w) * b0.v, w * (1.0 - b1.v), w * b1.v);
  let soft = select(0.0, wr * ramp(gap, H_G_SLACK, H_SLACK_1 * H_G_SLACK), ok);
  return OxRow(ids, select(vec4<f32>(0.0), wv, ok), ok, soft);
}

// A path's record: its first level and its rows' offsets (O_DUR, O_X, O_XPO); ok false where it
// has none that runs to the stage's end from level i.
struct OxPath { a: u32, d: u32, x: u32, po: u32, ok: bool }

fn ox_path(id: u32, w: f32, i: u32) -> OxPath {
  if (!(w > 0.0)) { return OxPath(0u, 0u, 0u, 0xffffffffu, true); }
  let rec = HT[H_O_ID + id];
  if (rec == 0xffffffffu) { return OxPath(0u, 0u, 0u, 0xffffffffu, false); }
  let m = H_O_PATH + 4u * rec;
  let a = HT[m];
  return OxPath(a, H_O_DUR + HT[m + 1u], H_O_X + HT[m + 2u], HT[m + 3u], a <= i);
}

// A path's composition at level l (l >= its first).
fn ox_X(p: OxPath, l: u32) -> array<f32, 13> { return hx(p.x + 7u * (l - p.a)); }
// Time from level l to l + 1.
fn ox_dur(p: OxPath, l: u32) -> f32 { return hf(p.d + l - p.a); }

// sum over paths of w X(l), for the four paths of a row.
fn ox_blend4(p0: OxPath, p1: OxPath, p2: OxPath, p3: OxPath, w: vec4<f32>, l: u32, acc: ptr<function, array<f32, 13>>) {
  if (w.x > 0.0) { let X = ox_X(p0, l); for (var s = 0u; s < 13u; s++) { (*acc)[s] += w.x * X[s]; } }
  if (w.y > 0.0) { let X = ox_X(p1, l); for (var s = 0u; s < 13u; s++) { (*acc)[s] += w.y * X[s]; } }
  if (w.z > 0.0) { let X = ox_X(p2, l); for (var s = 0u; s < 13u; s++) { (*acc)[s] += w.z * X[s]; } }
  if (w.w > 0.0) { let X = ox_X(p3, l); for (var s = 0u; s < 13u; s++) { (*acc)[s] += w.w * X[s]; } }
}

// sum over paths of w (X(i + 1) - X(i)), for the four paths of a row.
fn ox_seg4(p0: OxPath, p1: OxPath, p2: OxPath, p3: OxPath, w: vec4<f32>, i: u32, acc: ptr<function, array<f32, 13>>) {
  if (w.x > 0.0) { let A = ox_X(p0, i); let B = ox_X(p0, i + 1u); for (var s = 0u; s < 13u; s++) { (*acc)[s] += w.x * (B[s] - A[s]); } }
  if (w.y > 0.0) { let A = ox_X(p1, i); let B = ox_X(p1, i + 1u); for (var s = 0u; s < 13u; s++) { (*acc)[s] += w.y * (B[s] - A[s]); } }
  if (w.z > 0.0) { let A = ox_X(p2, i); let B = ox_X(p2, i + 1u); for (var s = 0u; s < 13u; s++) { (*acc)[s] += w.z * (B[s] - A[s]); } }
  if (w.w > 0.0) { let A = ox_X(p3, i); let B = ox_X(p3, i + 1u); for (var s = 0u; s < 13u; s++) { (*acc)[s] += w.w * (B[s] - A[s]); } }
}

// A path's composition at time q + g of the continuation past the stage's end, less its state at
// the end, times w.
fn ox_post(p: OxPath, w: f32, q: u32, g: f32, acc: ptr<function, array<f32, 13>>) {
  if (!(w > 0.0)) { return; }
  let base = H_O_XPO + p.po;
  let A = hx(base + 7u * q);
  let B = hx(base + 7u * (q + 1u));
  let E = hx(base);
  for (var s = 0u; s < 13u; s++) { (*acc)[s] += w * (A[s] + g * (B[s] - A[s]) - E[s]); }
}

// sum of w log(time from where the cell is to level l), for four paths; acc holds each path's
// time to level l - 1 and is advanced to l.
fn ox_lt4(p0: OxPath, p1: OxPath, p2: OxPath, p3: OxPath, w: vec4<f32>, l: u32, acc: ptr<function, vec4<f32>>) -> f32 {
  var s = 0.0;
  if (w.x > 0.0) { (*acc).x += ox_dur(p0, l - 1u); s += w.x * log(max((*acc).x, 1e-30)); }
  if (w.y > 0.0) { (*acc).y += ox_dur(p1, l - 1u); s += w.y * log(max((*acc).y, 1e-30)); }
  if (w.z > 0.0) { (*acc).z += ox_dur(p2, l - 1u); s += w.z * log(max((*acc).z, 1e-30)); }
  if (w.w > 0.0) { (*acc).w += ox_dur(p3, l - 1u); s += w.w * log(max((*acc).w, 1e-30)); }
  return s;
}

struct OxStep { w: f32, X: array<f32, 13>, left: f32 }

// The oxygen table's step of dt: its weight (0 where it does not apply), the composition after it
// and the time left past the stage's end that its paths do not cover.
fn ox_table(lr: f32, T: f32, X: array<f32, 13>, dt: f32) -> OxStep {
  var out = OxStep(0.0, X, 0.0);
  let wsel = ramp(X[0], H_HE_MAX2, H_HE_MAX2_1) * ramp(X[1], H_C_OFF, 0.5 * H_C_OFF) * ramp(X[2], H_O_OFF, 1.5 * H_O_OFF);
  if (!(wsel > 0.0)) { return out; }
  // the cell's oxygen level i + f (levels geometric: log lv_k = H_O_L0 + k H_O_DL)
  let rl = (log(max(X[2], 1e-30)) - H_O_L0) / H_O_DL;
  let cnt = clamp(floor(rl) + 1.0, 0.0, f32(H_O_NL));
  let i = u32(clamp(cnt - 1.0, 0.0, f32(H_O_NL - 2u)));
  let f = clamp(rl - f32(i), 0.0, 1.0);
  if (i >= H_O_END) { return out; }
  // the density rows around the cell's
  let fr0 = (lr - H_O_LR0) / H_O_DLR;
  if (fr0 < 0.0 || fr0 > f32(H_O_NR - 1u)) { return out; }
  let fr = min(fr0, f32(H_O_NR) - 1.000001);
  let ir = u32(fr);
  let u = fr - f32(ir);
  let gcell = X[5] + X[6] + X[7] + X[8];
  let ra = ox_row(ir, 1.0 - u, i, f, T, gcell);
  let rb = ox_row(ir + 1u, u, i, f, T, gcell);
  var soft = ra.soft + rb.soft;
  let tot = dot(ra.w + rb.w, vec4<f32>(1.0));
  if (!((ra.ok || rb.ok) && tot > 0.0)) { return out; }
  let wa = ra.w / tot;
  let wb = rb.w / tot;
  let p0 = ox_path(ra.ids.x, wa.x, i);
  let p1 = ox_path(ra.ids.y, wa.y, i);
  let p2 = ox_path(ra.ids.z, wa.z, i);
  let p3 = ox_path(ra.ids.w, wa.w, i);
  let p4 = ox_path(rb.ids.x, wb.x, i);
  let p5 = ox_path(rb.ids.y, wb.y, i);
  let p6 = ox_path(rb.ids.z, wb.z, i);
  let p7 = ox_path(rb.ids.w, wb.w, i);
  if (!(p0.ok && p1.ok && p2.ok && p3.ok && p4.ok && p5.ok && p6.ok && p7.ok)) { return out; }
  // qse_proto._follow: each path's time from where the cell is to each later level, blended in
  // log; the first level past dt
  var ta = (1.0 - f) * vec4<f32>(select(0.0, ox_dur(p0, i), wa.x > 0.0), select(0.0, ox_dur(p1, i), wa.y > 0.0),
                                 select(0.0, ox_dur(p2, i), wa.z > 0.0), select(0.0, ox_dur(p3, i), wa.w > 0.0));
  var tb = (1.0 - f) * vec4<f32>(select(0.0, ox_dur(p4, i), wb.x > 0.0), select(0.0, ox_dur(p5, i), wb.y > 0.0),
                                 select(0.0, ox_dur(p6, i), wb.z > 0.0), select(0.0, ox_dur(p7, i), wb.w > 0.0));
  // acc holds the time to level l - 1; the level-i durations are taken once, above
  var tz_prev = 0.0;
  var tz = 0.0;
  var l = i + 1u;
  var found = false;
  loop {
    var s = 0.0;
    if (l == i + 1u) {
      s = dot(wa, log(max(ta, vec4<f32>(1e-30)))) + dot(wb, log(max(tb, vec4<f32>(1e-30))));
      // (zero weights times a finite log)
    } else {
      s = ox_lt4(p0, p1, p2, p3, wa, l, &ta) + ox_lt4(p4, p5, p6, p7, wb, l, &tb);
    }
    tz_prev = tz;
    tz = max(tz, exp(s));
    if (tz > dt) { found = true; break; }
    if (l == H_O_END) { break; }
    l++;
  }
  var D: array<f32, 13>;
  var left = 0.0;
  if (!found) {
    // through the stage's end: the paths' blend there
    left = max(dt - tz, 0.0);
    var XB: array<f32, 13>;
    ox_blend4(p0, p1, p2, p3, wa, H_O_END, &XB);
    ox_blend4(p4, p5, p6, p7, wb, H_O_END, &XB);
    var Xc: array<f32, 13>;
    ox_blend4(p0, p1, p2, p3, wa, i, &Xc);
    ox_blend4(p4, p5, p6, p7, wb, i, &Xc);
    var dseg: array<f32, 13>;
    ox_seg4(p0, p1, p2, p3, wa, i, &dseg);
    ox_seg4(p4, p5, p6, p7, wb, i, &dseg);
    for (var s = 0u; s < 13u; s++) { D[s] = XB[s] - (Xc[s] + f * dseg[s]); }
  } else {
    let g = clamp((dt - tz_prev) / (tz - tz_prev), 0.0, 1.0);
    var dseg: array<f32, 13>;
    ox_seg4(p0, p1, p2, p3, wa, i, &dseg);
    ox_seg4(p4, p5, p6, p7, wb, i, &dseg);
    if (l == i + 1u) {
      // within the cell's own segment: g of the way from where it is to level i + 1
      for (var s = 0u; s < 13u; s++) { D[s] = g * (1.0 - f) * dseg[s]; }
    } else {
      var Xj: array<f32, 13>;
      ox_blend4(p0, p1, p2, p3, wa, l - 1u, &Xj);
      ox_blend4(p4, p5, p6, p7, wb, l - 1u, &Xj);
      var Xl: array<f32, 13>;
      ox_blend4(p0, p1, p2, p3, wa, l, &Xl);
      ox_blend4(p4, p5, p6, p7, wb, l, &Xl);
      var Xc: array<f32, 13>;
      ox_blend4(p0, p1, p2, p3, wa, i, &Xc);
      ox_blend4(p4, p5, p6, p7, wb, i, &Xc);
      for (var s = 0u; s < 13u; s++) { D[s] = Xj[s] + g * (Xl[s] - Xj[s]) - (Xc[s] + f * dseg[s]); }
    }
  }
  if (left > 0.0) {
    // past the stage's end within the step: the same paths on into silicon burning, by time
    let cover = (wa.x <= 0.0 || p0.po != 0xffffffffu) && (wa.y <= 0.0 || p1.po != 0xffffffffu)
      && (wa.z <= 0.0 || p2.po != 0xffffffffu) && (wa.w <= 0.0 || p3.po != 0xffffffffu)
      && (wb.x <= 0.0 || p4.po != 0xffffffffu) && (wb.y <= 0.0 || p5.po != 0xffffffffu)
      && (wb.z <= 0.0 || p6.po != 0xffffffffu) && (wb.w <= 0.0 || p7.po != 0xffffffffu)
      && left <= hf(H_O_TAU + H_O_TAUN - 1u);
    if (cover) {
      // q: the last tabulated time below left (qse_proto: searchsorted - 1)
      var q = 0u;
      for (var k = 1u; k < H_O_TAUN - 1u; k++) {
        if (hf(H_O_TAU + k) < left) { q = k; }
      }
      let t0 = max(hf(H_O_TAU + q), 1e-30);
      let t1 = hf(H_O_TAU + q + 1u);
      let g = clamp(select((log(left) - log(t0)) / (log(t1) - log(t0)), left / t1, q == 0u), 0.0, 1.0);
      var post: array<f32, 13>;
      ox_post(p0, wa.x, q, g, &post);
      ox_post(p1, wa.y, q, g, &post);
      ox_post(p2, wa.z, q, g, &post);
      ox_post(p3, wa.w, q, g, &post);
      ox_post(p4, wb.x, q, g, &post);
      ox_post(p5, wb.y, q, g, &post);
      ox_post(p6, wb.z, q, g, &post);
      ox_post(p7, wb.w, q, g, &post);
      for (var s = 0u; s < 13u; s++) { D[s] += post[s]; }
      left = 0.0;
    }
  }
  // only steps through most of the stage
  soft *= hyb_edge(fr0, f32(H_O_NR)) * ramp(-D[2] / max(X[2], 1e-30), H_BIG_STEP, H_BIG_STEP_1);
  // X plus the change, nonnegative and normalized (qse_proto._apply)
  var Xn: array<f32, 13>;
  var sn = 0.0;
  for (var s = 0u; s < 13u; s++) {
    Xn[s] = max(X[s] + D[s], 0.0);
    sn += Xn[s];
  }
  for (var s = 0u; s < 13u; s++) { Xn[s] /= sn; }
  return OxStep(wsel * soft, Xn, left);
}

// ---- The blend (qse_proto._blend) ----

// The tables' part of one hybrid step of dt from (X, T): their change, weighted (base); the
// network's weight from this state (wnet); and the hand-off where the oxygen stage ends within
// the step with time left: its weight wb, the state it starts from (XB, TB) and its time hB.
struct HybPart {
  base: array<f32, 13>,
  wnet: f32,
  wb: f32,
  XB: array<f32, 13>,
  TB: f32,
  hB: f32,
}

fn hyb_tables(lr: f32, T: f32, X: array<f32, 13>, dt: f32) -> HybPart {
  var out: HybPart;
  out.XB = X;
  out.TB = T;
  let wf = hyb_frozen(lr, T, X, dt);
  out.wnet = 1.0 - wf;
  if (!(wf < 1.0)) { return out; }
  let ox = ox_table(lr, T, X, dt);
  if (ox.w > 0.0) {
    let k = (1.0 - wf) * ox.w;
    if (ox.left > 0.0) {
      // the time left goes through the hybrid again from the stage's end (hyb_handoff)
      out.wb = k;
      out.XB = ox.X;
      out.TB = hyb_temp(hyb_dq(X, ox.X), ox.X);
      out.hB = ox.left;
    } else {
      for (var s = 0u; s < 13u; s++) { out.base[s] = k * (ox.X[s] - X[s]); }
    }
  }
  let rest = (1.0 - wf) * (1.0 - ox.w);
  out.wnet = rest;
  if (!(ox.w < 1.0)) { return out; }
  let si = si_table(lr, T, X, dt, X);
  if (si.w > 0.0) {
    for (var s = 0u; s < 13u; s++) { out.base[s] += rest * si.w * (si.X[s] - X[s]); }
  }
  out.wnet = rest * (1.0 - si.w);
  return out;
}

// The hybrid again for the time left at the oxygen stage's end (qse_proto._blend's next pass),
// from (XB, TB) over hB: frozen, then silicon, then the network. The oxygen table is not tried:
// its paths end at an oxygen level below O_OFF, where its weight is 0. X0: the network step's
// start. Returns base (the tables' change from XB, weighted) and wnet; XB, TB, hB are kept.
fn hyb_handoff(lr: f32, a: HybPart, X0: array<f32, 13>) -> HybPart {
  var out = a;
  out.wb = 0.0;
  var zero: array<f32, 13>;
  out.base = zero;
  let wf = hyb_frozen(lr, a.TB, a.XB, a.hB);
  out.wnet = 1.0 - wf;
  if (!(wf < 1.0)) { return out; }
  let si = si_table(lr, a.TB, a.XB, a.hB, X0);
  if (si.w > 0.0) {
    for (var s = 0u; s < 13u; s++) { out.base[s] = (1.0 - wf) * si.w * (si.X[s] - a.XB[s]); }
  }
  out.wnet = (1.0 - wf) * (1.0 - si.w);
  return out;
}

// The step's change of composition from its parts: a (from the step's start X), b (the hand-off
// from a.XB, if a.wb > 0), and the network's changes from each state (nA, nB; where wnet > 0).
fn hyb_combine(X: array<f32, 13>, a: HybPart, nA: array<f32, 13>, b: HybPart, nB: array<f32, 13>) -> array<f32, 13> {
  var D: array<f32, 13>;
  for (var s = 0u; s < 13u; s++) { D[s] = a.base[s] + a.wnet * nA[s]; }
  if (a.wb > 0.0) {
    for (var s = 0u; s < 13u; s++) {
      let xg = max(a.XB[s] + b.base[s] + b.wnet * nB[s], 0.0);
      D[s] += a.wb * (xg - X[s]);
    }
  }
  return D;
}
