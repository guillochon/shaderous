// ANEOS materials for planetary impacts: rock, iron and water, tabulated (eos/aneos.ts, which
// says what the table holds; tools/eos/aneos_table.py builds it). On a grid uniform in
// x = log10 rho (g/cm^3) and y = log10 T (K), with slopes for bicubic Hermite interpolation:
//   psi = asinh(p / AN_PS)      the pressure
//   lam = ln(e - E_c(rho))      the energy per gram above the cold curve
// The hydro holds the energy (or the pressure), so the temperature comes first: lam (or psi)
// rises along y, so the node rows on either side of the answer are found by bisection (8 steps
// for the 173 rows), and the place between them by Newton's method on the cubic through them.
// The other quantity and the sound speed are then read at that place. Inside, everything is in
// cgs and kelvin; the code's units are converted on the way in and out.
//
// Two materials: the table then holds the mixture at five mass fractions of the second
// (eos/aneos.ts buildPair), stacked along the rows. A cell at one of them reads it alone; a cell
// between two reads both, each at its own density, the two sharing the cell's volume at one
// pressure (an_mix_state). The fraction is g_comp.y (species/mixture.ts).
//
// The texture is EOS_TAB and the Hermite basis tab_hb, tab_comb (eos/table_tex.wgsl), as the
// free energies' of eos/table.wgsl. That module's lookup and solve are not used: they take the
// table for one free energy h, whose pressure and energy are its derivatives, at one column per
// temperature; here two quantities sit side by side along a row, with the cold curve after
// them, the rows of a pair are blended, and the solve is for a value, not a derivative.
//
// P.eos = (g/cm^3, erg/g, kelvin per code unit of density, specific energy, temperature; unused)
// Float64 mirror: src/eos/aneos.ts.
const EOS_HAS_ENERGY = true;
// E - KE below the cold curve is no reason to rebuild E (as eos/degenerate.wgsl).
const EOS_KEEP_TOTAL = true;

#include "eos/aneos_consts.wgsl"

#include "eos/table_tex.wgsl"

const AN_LN10: f32 = TAB_LN10;
// The least c^2, (cm/s)^2: inside the vapor dome it nearly vanishes. And the most: 100 km/s,
// several times any sound speed of the tables.
const AN_C2_MIN: f32 = 1e7;
const AN_C2_MAX: f32 = 1e14;
// The most (dp/dT) / (rho de/dT), the Grueneisen parameter, may be: it is 1 to 3 in the
// condensed phases and below 1 in the gas. Where the energy's slope along T is next to nothing
// (the lowest isotherm of a cold, pressed solid, whose heat the table does not resolve) the
// ratio of the two slopes is noise, and a sound speed made from it, of 1e3 km/s, wrecked the
// fluxes of the cells it was in.
const AN_GRUN_MAX: f32 = 5.0;
// Newton steps inside a cell of the table (ANEOS_NEWTON in eos/aneos.ts).
const AN_NEWTON: i32 = 8;

// Steps of the pressure balance of a mixed cell (ANEOS_MIX_STEPS), steps of false
// position for its temperature (ANEOS_MIX_Y).
const AN_MIX_STEPS: i32 = 20;
const AN_MIX_Y: i32 = 6;
// The least dp/dln rho the balance divides by, its stopping rule (relative and dyn/cm^2), the
// scale of the asinh its false position works on, dyn/cm^2, and the widest logit of a share
// (MIX_K_MIN, ANEOS_MIX_TOL, MIX_P_ABS, MIX_PS, MIX_U_MAX in eos/aneos.ts).
const AN_MIX_K_MIN: f32 = 1e3;
const AN_MIX_TOL: f32 = 1e-4;
const AN_MIX_P_ABS: f32 = 1e6;
const AN_MIX_PS: f32 = 1e6;
const AN_MIX_U_MAX: f32 = 40.0;
// Where in the cold curve's texel of a level's first row its reference density is (eos/aneos.ts markReferenceDensities).
const AN_REF_LANE: i32 = 2;

// For the few uses outside the module (the entropy the view shows).
fn eos_gamma() -> f32 { return 5.0 / 3.0; }
fn eos_gm1() -> f32 { return 2.0 / 3.0; }

// Which rows a cell reads. A material alone, or a cell at an end of a pair, reads one level; a
// cell between two levels of a pair reads both, each at its own density (an_mix_state).
var<private> g_an_lo: i32 = 0;
var<private> g_an_hi: i32 = 0;
var<private> g_an_w: f32 = 0.0;
// The level the reads below are of (its first row).
var<private> g_an_row: i32 = 0;
// Returns whether the cell is between two levels; if not, g_an_row is its one level.
fn an_view() -> bool {
  g_an_lo = 0;
  g_an_hi = 0;
  g_an_w = 0.0;
  g_an_row = 0;
  if (COMP) {
    let levels = i32(textureDimensions(EOS_TAB).y) / AN_NR;
    if (levels > 1) {
      let f = clamp(g_comp.y, 0.0, 1.0) * f32(levels - 1);
      let l = min(i32(floor(f)), levels - 2);
      g_an_lo = l * AN_NR;
      g_an_hi = g_an_lo + AN_NR;
      g_an_w = f - f32(l);
    }
  }
  if (g_an_w > 1e-6 && g_an_w < 1.0 - 1e-6) { return true; }
  g_an_row = g_an_lo;
  if (g_an_w >= 1.0 - 1e-6) { g_an_row = g_an_hi; }
  return false;
}
fn an_tex(col: i32, row: i32) -> vec4<f32> {
  return textureLoad(EOS_TAB, vec2<i32>(col, g_an_row + row), 0);
}

// Where a density (g/cm^3) lies along x: the row below, the place between rows, rho over the
// table's least density where it is below that (1 otherwise), and what turns a slope per row
// into one per ln rho (the rows are not evenly spaced: an_grid, src/eos/aneos_grid.ts).
struct AnX { i: i32, u: f32, thin: f32, sx: f32 }
fn an_x(rho: f32) -> AnX {
  let lx = log(rho) / AN_LN10;
  var thin = 1.0;
  if (lx < AN_X0) { thin = exp((lx - AN_X0) * AN_LN10); }
  let g = an_grid(clamp(lx, AN_X0, 3.0));
  let xc = clamp(g.x, 0.0, f32(AN_NR) - 1.0001);
  let i = i32(floor(xc));
  return AnX(i, xc - f32(i), thin, 1.0 / (g.y * AN_LN10));
}
// A column of the table at a place along x: (value, slope along y per grid step).
fn an_column(col: i32, a: AnX) -> vec2<f32> {
  let A = tab_hb(a.u);
  let t0 = an_tex(col, a.i);
  let t1 = an_tex(col, a.i + 1);
  return vec2<f32>(A.x * t0.x + A.y * t0.y + A.z * t1.x + A.w * t1.y, A.x * t0.z + A.y * t0.w + A.z * t1.z + A.w * t1.w);
}
// The place along y (grid steps) at which the block of columns from `off` (0: psi, AN_NT: lam)
// has the value `goal`.
fn an_solve(off: i32, a: AnX, goal: f32) -> f32 {
  // The two ends, then bisection, reading the table at one place in the code (an_eval says why).
  var lo = 0;
  var hi = AN_NT - 1;
  var glo = vec2<f32>(0.0);
  var ghi = vec2<f32>(0.0);
  var j = 0;
  for (var k = 0; k < 2 + 8; k++) {
    let g = an_column(off + j, a);
    if (k == 0) {
      if (!(goal > g.x)) { return 0.0; }
      glo = g;
      j = hi;
      continue;
    }
    if (k == 1) {
      if (!(goal < g.x)) { return f32(AN_NT - 1); }
      ghi = g;
    } else if (g.x <= goal) {
      lo = j;
      glo = g;
    } else {
      hi = j;
      ghi = g;
    }
    if (hi - lo <= 1) { break; }
    j = (lo + hi) / 2;
  }
  // Newton's method on the cubic through the two rows, kept in its bracket by false position
  // (the Illinois rule), as solveY in eos/aneos.ts.
  var a0 = 0.0;
  var a1 = 1.0;
  var f0 = glo.x - goal;
  var f1 = ghi.x - goal;
  var side = 0;
  var t = 0.0;
  if (ghi.x > glo.x) { t = (goal - glo.x) / (ghi.x - glo.x); }
  for (var k = 0; k < AN_NEWTON; k++) {
    let B = tab_hb(t);
    let B1 = tab_hb1(t);
    let f = B.x * glo.x + B.y * glo.y + B.z * ghi.x + B.w * ghi.y - goal;
    if (f > 0.0) {
      a1 = t;
      f1 = f;
      if (side == 1) { f0 *= 0.5; }
      side = 1;
    } else {
      a0 = t;
      f0 = f;
      if (side == -1) { f1 *= 0.5; }
      side = -1;
    }
    let df = B1.x * glo.x + B1.y * glo.y + B1.z * ghi.x + B1.w * ghi.y;
    var next = t - f / df;
    if (!(next > a0 && next < a1)) {
      next = 0.5 * (a0 + a1);
      if (f1 > f0) { next = a0 - f0 * (a1 - a0) / (f1 - f0); }
    }
    t = next;
  }
  return f32(lo) + clamp(t, 0.0, 1.0);
}

// The cold curve at a place along x: (E_c, dE_c/dln rho), erg/g. Thinner than the table it is
// flat, as a gas's.
fn an_cold(a: AnX) -> vec2<f32> {
  let c0 = an_tex(2 * AN_NT, a.i);
  if (a.thin < 1.0) { return vec2<f32>(c0.x, 0.0); }
  let c1 = an_tex(2 * AN_NT, a.i + 1);
  let A = tab_hb(a.u);
  let A1 = tab_hb1(a.u);
  return vec2<f32>(A.x * c0.x + A.y * c0.y + A.z * c1.x + A.w * c1.y, (A1.x * c0.x + A1.y * c0.y + A1.z * c1.x + A1.w * c1.y) * a.sx);
}

// One block of the table at a place: (value, d/dln rho, d/dln T).
fn an_block(off: i32, a: AnX, j: i32, t: f32) -> vec3<f32> {
  let c = TabCell(an_tex(off + j, a.i), an_tex(off + j + 1, a.i), an_tex(off + j, a.i + 1), an_tex(off + j + 1, a.i + 1));
  let A = tab_hb(a.u);
  let B = tab_hb(t);
  return vec3<f32>(tab_comb(c, A, B), tab_comb(c, tab_hb1(a.u), B) * a.sx, tab_comb(c, A, tab_hb1(t)) / (AN_D * AN_LN10));
}

// The state at a place of the table, cgs: s = (pressure, energy per gram, temperature, c^2), and
// pR = dp/dln rho, which a mixed cell's balance needs.
// c^2 = (dp/drho)_T + (dp/dT)_rho^2 T / (rho^2 c_v), every term of it positive. (The speed of the
// system the hydro solves is (dp/drho)_e + (p / rho^2) (dp/de)_rho, which is the same where the
// table is consistent with a free energy; it holds the energy's slope along the density, which
// in the vapor dome is the latent heat's and large, times a ratio of two slopes along T that in
// cold gas are both next to nothing. Cold dust at 100 K came out at 26 km/s and set the timestep
// of a whole run.)
struct AnFull { s: vec4<f32>, pR: f32 }
fn an_full(a: AnX, y: f32, rho: f32) -> AnFull {
  let j = min(i32(floor(y)), AN_NT - 2);
  let t = y - f32(j);
  let ps = an_block(0, a, j, t);
  let lm = an_block(AN_NT, a, j, t);
  let ec = an_cold(a);
  // sinh and cosh of psi from one exponential. The tables' pressures are positive: so is what
  // is read between their nodes.
  let ex = exp(max(ps.x, 0.0));
  let sh = 0.5 * (ex - 1.0 / ex);
  let ch = 0.5 * (ex + 1.0 / ex);
  let p = AN_PS * sh * a.thin;
  let eth = exp(lm.x);
  let pT = AN_PS * ch * ps.z * a.thin;
  var pR = AN_PS * ch * ps.y;
  if (a.thin < 1.0) { pR = p; }
  let eT = eth * lm.z;
  var c2 = max(pR, 0.0) / rho;
  if (eT > 0.0 && pT > 0.0) { c2 += clamp(pT / (eT * rho), 0.0, AN_GRUN_MAX) * pT / rho; }
  c2 = clamp(c2, AN_C2_MIN, AN_C2_MAX);
  return AnFull(vec4<f32>(p, ec.x + eth, exp((AN_Y0 + AN_D * y) * AN_LN10), c2), pR);
}

// ---- A cell between two levels of a pair (eos/aneos.ts, "A cell between two levels", says why
// and how) ----
// The two levels by mass (1 - w) and w share the cell's volume at one temperature and one
// pressure: each is read at its own density, set by how the volume is shared, which is moved
// until the two pressures agree; the pressure is Reuss's mean, the sound speed Wood's and the
// energy the two's by mass.

// A level's state at density r (g/cm^3) and temperature place y.
fn an_level(row: i32, r: f32, y: f32) -> AnFull {
  g_an_row = row;
  return an_full(an_x(r), y, r);
}
// ln(1 + e^x), without overflow.
fn an_softplus(x: f32) -> f32 {
  if (x > 0.0) { return x + log(1.0 + exp(-x)); }
  return log(1.0 + exp(x));
}
// The two levels' ln rho at the cell's density rho (g/cm^3) when the first holds the share
// 1 / (1 + e^-u) of the volume.
fn an_mix_lnr(rho: f32, u: f32) -> vec2<f32> {
  return vec2<f32>(log((1.0 - g_an_w) * rho) + an_softplus(-u), log(g_an_w * rho) + an_softplus(u));
}
// The logit u at which a level of mass share m holds the table's top density (its bound).
fn an_mix_span(rho: f32, m: f32) -> f32 {
  let q = AN_X_TOP * AN_LN10 - log(m * rho);
  if (q > 1e-4) { return log(exp(q) - 1.0); }
  return -AN_MIX_U_MAX;
}
// The state of a mixed cell (s) at temperature place y, and its levels' ln rho, as mixState in
// eos/aneos.ts, which says why: u, the logit of the first level's share of the volume, is moved
// inside its bracket by Newton's step on the pressures, else false position on their asinh (the
// Illinois rule), else bisection, until the two pressures agree. `one`: the cell is one level
// (g_an_row), read at its own density: its state, without a balance.
struct AnMix { s: vec4<f32>, lnr: vec2<f32>, y: f32 }
fn an_mix_state(rho: f32, y: f32, one: bool) -> AnMix {
  let row1 = g_an_row;
  var ul = 0.0;
  var uh = 0.0;
  var u = 0.0;
  if (!one) {
    g_an_row = g_an_lo;
    let r0 = an_tex(2 * AN_NT, 0)[AN_REF_LANE];
    g_an_row = g_an_hi;
    let r1 = an_tex(2 * AN_NT, 0)[AN_REF_LANE];
    let rm = 1.0 / ((1.0 - g_an_w) / r0 + g_an_w / r1);
    ul = max(-an_mix_span(rho, 1.0 - g_an_w), -AN_MIX_U_MAX);
    uh = max(min(an_mix_span(rho, g_an_w), AN_MIX_U_MAX), ul);
    // Start where the two share the volume as they would at P_REF.
    let share = clamp((1.0 - g_an_w) * rm / r0, 1e-12, 1.0 - 1e-7);
    u = clamp(log(share / (1.0 - share)), ul, uh);
  }
  var lnr = an_mix_lnr(rho, u);
  var f0: AnFull;
  var f1: AnFull;
  var gl = 0.0;
  var gh = 0.0;
  var have_l = false;
  var have_h = false;
  var side = 0;
  for (var it = 0; it <= AN_MIX_STEPS; it++) {
    for (var l = 0; l < select(2, 1, one); l++) {
      var r = exp(select(lnr.x, lnr.y, l == 1));
      var row = select(g_an_lo, g_an_hi, l == 1);
      if (one) {
        r = rho;
        row = row1;
      }
      let f = an_level(row, r, y);
      if (l == 0) { f0 = f; } else { f1 = f; }
    }
    if (one || it == AN_MIX_STEPS) { break; }
    if (abs(f0.s.x - f1.s.x) < AN_MIX_TOL * (abs(f0.s.x) + abs(f1.s.x)) + AN_MIX_P_ABS) { break; }
    let phi0 = (1.0 - g_an_w) * rho * exp(-lnr.x);
    let phi1 = g_an_w * rho * exp(-lnr.y);
    let k0 = max(f0.pR, AN_MIX_K_MIN);
    let k1 = max(f1.pR, AN_MIX_K_MIN);
    let g = asinh(f1.s.x / AN_MIX_PS) - asinh(f0.s.x / AN_MIX_PS);
    if (g < 0.0) {
      if (side == -1) { gh *= 0.5; }
      ul = u;
      gl = g;
      have_l = true;
      side = -1;
    } else {
      if (side == 1) { gl *= 0.5; }
      uh = u;
      gh = g;
      have_h = true;
      side = 1;
    }
    // d ln rho_0 / du = -phi_1, d ln rho_1 / du = phi_0.
    var next = u - (f1.s.x - f0.s.x) / (k1 * phi0 + k0 * phi1);
    if (!(next > ul && next < uh)) {
      next = 0.5 * (ul + uh);
      if (have_l && have_h && gh > gl) { next = ul - gl * (uh - ul) / (gh - gl); }
    }
    u = next;
    lnr = an_mix_lnr(rho, u);
  }
  if (one) { return AnMix(f0.s, vec2<f32>(0.0), y); }
  let phi0 = (1.0 - g_an_w) * rho * exp(-lnr.x);
  let phi1 = g_an_w * rho * exp(-lnr.y);
  let k0 = max(f0.pR, AN_MIX_K_MIN);
  let k1 = max(f1.pR, AN_MIX_K_MIN);
  let p = (phi0 * f0.s.x / k0 + phi1 * f1.s.x / k1) / (phi0 / k0 + phi1 / k1);
  let wood = phi0 / (exp(lnr.x) * f0.s.w) + phi1 / (exp(lnr.y) * f1.s.w);
  let e = (1.0 - g_an_w) * f0.s.y + g_an_w * f1.s.y;
  let c2 = clamp(1.0 / (rho * wood), AN_C2_MIN, AN_C2_MAX);
  return AnMix(vec4<f32>(p, e, f0.s.z, c2), lnr, y);
}

// The state of a cell of density rho (g/cm^3): of energy per gram `goal` (mode 0), of pressure
// `goal` (mode 1), or at temperature place y0 (mode 2).
//
// Every way into the module comes through here, and the table's state is read at one place in it
// (an_full, in an_mix_state's loop), as are its columns in the search along y (an_solve): the
// compiler inlines every call, and a shader calls the equation of state from many places. Written
// out at each, the four reads of the levels in the balance, the five mixed states of the solve and
// the separate path of a cell of one level made shaders that took 30 to 70 s to compile each (a
// planet with stored primitives off: 300 s to load), for the same arithmetic as now.
//
// A cell of one level: y from the table's columns (an_solve), then its state there. A mixed cell
// (eos/aneos.ts mixSolve): its levels balanced at each temperature tried, bisection on the nodes,
// then false position inside the cell (the Illinois rule). One loop through the phases: the two
// ends of the table, up to 8 steps of bisection, AN_MIX_Y of false position, the answer.
fn an_eval(rho: f32, mode: i32, goal: f32, y0: f32) -> AnMix {
  let mixed = an_view();
  var y = y0;
  if (!mixed && mode != 2) {
    let a = an_x(rho);
    var off = 0;
    var want = asinh(goal / (AN_PS * a.thin));
    var known = true;
    if (mode == 0) {
      off = AN_NT;
      let eth = goal - an_cold(a).x;
      want = log(eth);
      known = eth > 0.0;
    }
    y = 0.0;
    if (known) { y = an_solve(off, a, want); }
  }
  var lo = 0;
  var hi = AN_NT - 1;
  var mid = 0;
  var glo = 0.0;
  var ghi = 0.0;
  var a0 = 0.0;
  var a1 = 0.0;
  var side = 0;
  // 0: the low end, 1: the high end, 2: bisection, 3: false position, 4: the answer.
  var phase = 0;
  if (!mixed || mode == 2) { phase = 4; }
  var k = 0;
  var m: AnMix;
  for (var it = 0; it < 2 + 8 + AN_MIX_Y + 1; it++) {
    m = an_mix_state(rho, y, !mixed);
    if (phase == 4) { break; }
    let g = select(m.s.x, m.s.y, mode == 0) - goal;
    if (phase == 0) {
      if (!(g < 0.0)) { break; }
      glo = g;
      phase = 1;
      y = f32(hi);
      continue;
    }
    if (phase == 3) {
      if (g > 0.0) {
        a1 = y;
        ghi = g;
        if (side == 1) { glo *= 0.5; }
        side = 1;
      } else {
        a0 = y;
        glo = g;
        if (side == -1) { ghi *= 0.5; }
        side = -1;
      }
      y = 0.5 * (a0 + a1);
      if (ghi > glo) { y = a0 - glo * (a1 - a0) / (ghi - glo); }
      k++;
      if (k >= AN_MIX_Y) {
        phase = 4;
        y = clamp(y, 0.0, f32(AN_NT - 1));
      }
      continue;
    }
    if (phase == 1) {
      if (!(g > 0.0)) { break; }
      ghi = g;
      phase = 2;
    } else {
      if (g <= 0.0) { lo = mid; glo = g; } else { hi = mid; ghi = g; }
      k++;
    }
    // The next step of bisection, or false position once the bracket is one cell.
    if (k < 8 && hi - lo > 1) {
      mid = (lo + hi) / 2;
      y = f32(mid);
      continue;
    }
    phase = 3;
    k = 0;
    a0 = f32(lo);
    a1 = f32(hi);
    side = 0;
    y = 0.5 * (a0 + a1);
    if (ghi > glo) { y = a0 - glo / (ghi - glo); }
  }
  return m;
}

// By the energy: rho and eint in code units.
fn an_from_e(rho: f32, eint: f32) -> vec4<f32> { return an_eval(rho * P.eos.x, 0, eint / rho * P.eos.y, 0.0).s; }
// By the pressure.
fn an_from_p(rho: f32, p: f32) -> vec4<f32> { return an_eval(rho * P.eos.x, 1, p * P.eos.x * P.eos.y, 0.0).s; }
fn an_p(s: vec4<f32>) -> f32 { return s.x / (P.eos.x * P.eos.y); }
fn an_eint(s: vec4<f32>, rho: f32) -> f32 { return rho * s.y / P.eos.y; }
fn an_cs(s: vec4<f32>) -> f32 { return sqrt(s.w / P.eos.y); }

fn eos_pressure(rho: f32, eint: f32) -> f32 { return an_p(an_from_e(rho, eint)); }
fn eos_temperature(rho: f32, eint: f32) -> f32 { return an_from_e(rho, eint).z / P.eos.z; }
fn eos_sound_speed(rho: f32, p: f32) -> f32 { return an_cs(an_from_p(rho, p)); }
fn eos_eint_from_p(rho: f32, p: f32) -> f32 { return an_eint(an_from_p(rho, p), rho); }
// A face state's sound speed and internal energy density, from one solve (hydro/flux.wgsl).
fn eos_face(rho: f32, p: f32) -> vec2<f32> {
  let s = an_from_p(rho, p);
  return vec2<f32>(an_cs(s), an_eint(s, rho));
}
// A cell's pressure and sound speed from its internal energy density, from one solve (hydro/prim.wgsl).
fn eos_prim(rho: f32, eint: f32) -> vec2<f32> {
  let s = an_from_e(rho, eint);
  return vec2<f32>(an_p(s), an_cs(s));
}
fn eos_eint_from_T(rho: f32, T: f32) -> f32 {
  let y = clamp((log(max(T * P.eos.z, 1e-30)) / AN_LN10 - AN_Y0) / AN_D, 0.0, f32(AN_NT - 1));
  return an_eint(an_eval(rho * P.eos.x, 2, 0.0, y).s, rho);
}
// What the view shows besides the state (eos/aneos_diag.ts): at a place of the table, the
// specific entropy (erg/g/K) and the vapor fraction, read between the four nodes about it.
fn an_diag(a: AnX, y: f32) -> vec2<f32> {
  let j = min(i32(floor(y)), AN_NT - 2);
  let t = y - f32(j);
  let c = 2 * AN_NT + 1 + j;
  let r0 = mix(an_tex(c, a.i), an_tex(c + 1, a.i), t);
  let r1 = mix(an_tex(c, a.i + 1), an_tex(c + 1, a.i + 1), t);
  return mix(r0, r1, a.u).xy;
}
fn an_diag_e(rho: f32, eint: f32) -> vec2<f32> {
  let rc = rho * P.eos.x;
  let q = an_eval(rc, 0, eint / rho * P.eos.y, 0.0);
  if (g_an_w > 1e-6 && g_an_w < 1.0 - 1e-6) {
    // A mixed cell: its two levels at the densities its balance gives them, by mass.
    let y = clamp((log(q.s.z) / AN_LN10 - AN_Y0) / AN_D, 0.0, f32(AN_NT - 1));
    g_an_row = g_an_lo;
    let d0 = an_diag(an_x(exp(q.lnr.x)), y);
    g_an_row = g_an_hi;
    let d1 = an_diag(an_x(exp(q.lnr.y)), y);
    return (1.0 - g_an_w) * d0 + g_an_w * d1;
  }
  return an_diag(an_x(rc), q.y);
}
// Specific entropy in J/(kg K), and the mass fraction in vapor (view field values).
fn eos_entropy_si(rho: f32, eint: f32) -> f32 { return an_diag_e(rho, eint).x * 1.0e-4; }
fn eos_vapor_fraction(rho: f32, eint: f32) -> f32 { return an_diag_e(rho, eint).y; }
// The least energy a state may have: that of the table's lowest isotherm. A state below it is
// read as that isotherm's, whose pressure then gives a face more energy than the cell holds:
// the cell would hand on energy it does not have, step after step (a planet's surface, where gas
// expanding into near-vacuum lands on the isotherm, lost all it had in half a dynamical time).
fn eos_eint_floor(rho: f32) -> f32 {
  let rc = rho * P.eos.x;
  if (an_view()) { return rho * an_eval(rc, 2, 0.0, 0.0).s.y / P.eos.y; }
  let a = an_x(rc);
  return rho * (an_cold(a).x + exp(an_column(AN_NT, a).x)) / P.eos.y;
}
