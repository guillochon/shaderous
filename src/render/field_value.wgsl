// The quantities the view can show, in the order of FIELDS in src/problems/types.ts. Shared by
// the display passes of the uniform grid (render/field.wgsl) and the block grid
// (amr/field.wgsl), which supply the derivatives the last few need from neighboring cells.
// Requires P, g_dx, the equation of state, the <cooling> slot and, for range_end(), a storage
// buffer RANGE: array<atomic<u32>, 132>: min, max, smallest positive, unused, then a histogram
// of |value| in HIST_BINS bins of log10 |value| (render/renderer.ts reads it).
#include <cooling>
#include "hydro/diff_rate.wgsl"

// Acceleration at the cell, for the timestep limit: set by the display pass beside g_dx.
var<private> g_acc: vec3<f32>;
// A box of more than three dimensions (src/hyper/): the velocity along its axes past z, w, v and
// u, set by the uniform grid's display pass (render/field.wgsl) from the cut; zero elsewhere. The
// speed, the Mach number and the kinetic energy count it.
var<private> g_vx: vec3<f32>;

// Gradients at a cell: of each velocity component and of the density (zero along an axis the
// grid does not have).
struct Grad {
  dvx: vec3<f32>,
  dvy: vec3<f32>,
  dvz: vec3<f32>,
  drho: vec3<f32>,
}

const F_DENSITY = 0u;
const F_VORTICITY = 11u;
const F_DIVERGENCE = 12u;
const F_DENSITY_GRADIENT = 13u;
const F_LEVEL = 14u;
const F_MASS_FRACTION = 19u;
const F_SHOCK = 20u;
const F_TIME_BIN = 21u;   // set by the block grid's display pass (amr/field.wgsl); 0 elsewhere
const F_MAGNETIC = 22u;   // B_x, B_y, B_z, |B|, plasma beta, |div B| dx / |B|, MRI Q_z, Q_phi: render/field.wgsl, with a field
const N_MAGNETIC = 8u;
const F_NUCLEAR_HEATING = 30u;   // burning's heating rate: read by the display passes
const F_RADIATION = 31u;   // E, T_rad, |F|, |F| / (c E), kappa_R rho dx, r: render/field.wgsl, with radiation
const N_RADIATION = 6u;
const F_ENTROPY = 38u;   // the specific entropy of an ANEOS material, J/(kg K); 0 for other equations of state
const F_VAPOR = 39u;     // the mass fraction of an ANEOS material in vapor
const F_SIGMA = 40u;       // relativity with a field: the magnetization b^2 / rho of the gas's frame
const F_ENERGY = 41u;      // relativity: -u_t, the energy per unit rest mass as seen from far away (W without a metric)
const F_ANGMOM = 42u;      // general relativity: u_phi about the hole's axis, per unit rest mass
const F_SPACETIME = 43u;   // an evolving metric (gr/z4c_blocks_show.wgsl wrote the state): lapse, chi, K, |shift|, r Re psi4, r Im psi4, the Hamiltonian constraint
const F_HYPER_VELOCITY = 50u;   // a box past three dimensions: the velocity along w, v, u (g_vx)
const F_LORENTZ = 37u;     // special relativity (hydro/sr.wgsl): the Lorentz factor; 1 in a Newtonian run
const F_POTENTIAL_VORTICITY = 54u; // a globe (src/sphere/): its absolute vorticity over its depth, set by render/field.wgsl
const F_LEVEL_HEIGHT = 55u; // a planet's air in many layers: the height (or pressure) of the level shown, set by render/field.wgsl
const F_PHASE = 53u;       // fuzzy dark matter (fdm/derive.wgsl): the phase of the wavefunction, kept in U2.z

// Mass fraction of species V.sp.x at texel c of the state: its rho X over the sum of all of
// them (species/species.ts), read from S, the groups of four V.sp.y texels apart along z.
// Requires S and V; 0 without species.
fn mass_fraction(c: vec3<i32>) -> f32 {
  if (V.sp.z == 0u) { return 0.0; }
  var sum = 0.0;
  var mine = 0.0;
  for (var g = 0u; g < V.sp.z; g++) {
    let u = textureLoad(S, c + species_group(i32(g), i32(V.sp.y)), 0);
    sum += dot(u, vec4<f32>(1.0));
    if (g == V.sp.x / 4u) { mine = u[V.sp.x % 4u]; }
  }
  return mine / max(sum, 1.0e-30);
}

fn field_needs_grad(f: u32) -> bool {
  return f == F_VORTICITY || f == F_DIVERGENCE || f == F_DENSITY_GRADIENT;
}

// The value of field f at a cell with conserved state u1, u2, gradients g, refinement level and
// gravitational potential phi (self-gravity, point masses, an accelerating frame and a uniform
// field together). g_dx is the cell size.
fn field_value(f: u32, u1: vec4<f32>, u2: vec4<f32>, g: Grad, level: f32, phi: f32) -> f32 {
  if (f >= F_HYPER_VELOCITY && f < F_PHASE) { return g_vx[min(f - F_HYPER_VELOCITY, 2u)]; }
  if (f >= F_SPACETIME && f < F_HYPER_VELOCITY) {
    // (A star whose metric evolves beside it: the metric the gas is on, which gr_at set for
    // this cell. The lapse, chi = gamma^(-1/3) and the shift; the others are not formed.)
    if (GR_STORED) {
      switch (f - F_SPACETIME) {
        case 0u { return g_m_al; }
        case 1u { return pow(max(g_m_sg / g_m_al, 1.0e-30), -2.0 / 3.0); }
        case 3u { return length(g_m_b); }
        default { return 0.0; }
      }
    }
    switch (f - F_SPACETIME) {
      case 0u { return u1.x; }
      case 1u { return u1.y; }
      case 2u { return u1.z; }
      case 3u { return u2.z; }
      case 4u { return u2.x; }
      case 5u { return u2.y; }
      default { return u1.w; }
    }
  }
  var rho = max(u1.x, P.rho_floor);
  var v = u1.yzw / rho;
  var eint = u2.y;
  // Special relativity (hydro/sr.wgsl): the proper density, the velocity v = u / W, the proper
  // internal energy; the scalar is per unit rest mass, D.
  var W = 1.0;
  var uu = vec3<f32>(0.0);
  if (SR) {
    let w = view_prim(u1, u2);
    rho = w.rho;
    uu = w.u;
    W = sqrt(1.0 + dot(w.u, w.u));
    v = w.u / W;
    eint = w.e;
  }
  switch (f) {
    case 1u { return eos_temperature(rho, eint); }
    case 2u { return u2.z / max(u1.x, P.rho_floor); }
    case 3u { return eos_pressure(rho, eint); }
    case 4u { return sqrt(dot(v, v) + dot(g_vx, g_vx)); }
    case 5u { return v.x; }
    case 6u { return v.y; }
    case 7u { return v.z; }
    case 8u {
      let p = max(eos_pressure(rho, eint), P.p_floor);
      // (Relativistic: W v / (W_s c_s), with W_s the sound speed's own Lorentz factor.)
      if (SR) {
        let cs = sr_cs(rho, p);
        return W * length(v) * sqrt(max(1.0 - cs * cs, 0.0)) / max(cs, 1.0e-30);
      }
      return sqrt(dot(v, v) + dot(g_vx, g_vx)) / max(eos_sound_speed(rho, p), 1.0e-30);
    }
    // The entropy function p / rho^gamma: constant along a flow line away from shocks.
    case 9u { return eos_pressure(rho, eint) / pow(rho, eos_gamma()); }
    // Heating minus cooling, per unit volume (the rate of change of rho e).
    case 10u {
      if (!COOLING || !EOS_HAS_ENERGY) { return 0.0; }
      return cool_rate(rho, eos_temperature(rho, eint));
    }
    // In 2D the one component of the vorticity, with its sign; in 3D its magnitude.
    case 11u {
      let w = vec3<f32>(g.dvz.y - g.dvy.z, g.dvx.z - g.dvz.x, g.dvy.x - g.dvx.y);
      return select(length(w), w.z, P.dims.z == 1u);
    }
    case 12u { return g.dvx.x + g.dvy.y + g.dvz.z; }
    case 13u { return length(g.drho) / rho; }
    case F_LEVEL { return level; }
    case 15u { return phi; }
    // (Relativistic: tau - e, the energy above the rest mass and the heat, as the diagnostics take it.)
    case 16u { return select(0.5 * rho * (dot(v, v) + dot(g_vx, g_vx)), u2.x - eint, SR); }
    // The Jeans length in cells: Truelove et al. ask for at least four.
    case 17u {
      if (!(P.G > 0.0)) { return 0.0; }
      let p = max(eos_pressure(rho, eint), P.p_floor);
      return eos_sound_speed(rho, p) * sqrt(3.14159265 / (P.G * rho)) / g_dx;
    }
    // The step this cell allows, as hydro/rates.wgsl and amr/assemble.wgsl reduce it and
    // hydro/clock.wgsl turns it into dt: the signal speed summed over the axes, and gravity.
    case 18u {
      let p = max(eos_pressure(rho, eint), P.p_floor);
      var rate = abs(v.x) + abs(v.y) + abs(v.z) + P.geom.y * eos_sound_speed(rho, p) + diff_speed(rho, eint);
      if (SR) { rate = sr_rate(rho, W * v, p); }
      var dt = g_dx / max(rate, 1.0e-30);
      let a = length(g_acc);
      if (a > 0.0) { dt = min(dt, sqrt(g_dx / a)); }
      return P.cfl * dt;
    }
    // Time bin, the magnetic fields and the nuclear heating: set by the display passes that have them.
    case 21u, 22u, 23u, 24u, 25u, 26u, 27u, 28u, 29u, 30u { return 0.0; }
    case F_LORENTZ { return W; }
    // (The display passes set the cell's metric, its field g_rel_B and its place g_gr_x.)
    case F_SIGMA {
      if (!SR) { return 0.0; }
      return rel_kin(uu, g_rel_B).b2 / rho;
    }
    case F_ENERGY {
      if (GR) { return gr_kin(uu).en; }
      return W;
    }
    case F_ANGMOM {
      if (!GR) { return 0.0; }
      let k = gr_kin(uu);
      // (In (R, z) the third component is the one about the axis.)
      if (cylindrical()) { return g_gr_x.x * k.ul.z; }
      return g_gr_x.x * k.ul.y - g_gr_x.y * k.ul.x;
    }
    case F_ENTROPY { return eos_entropy_si(rho, eint); }
    case F_VAPOR { return eos_vapor_fraction(rho, eint); }
    // Fuzzy dark matter keeps the phase of its wavefunction where a gas keeps its dye (fdm/derive.wgsl).
    case F_PHASE { return u2.z; }
    case F_POTENTIAL_VORTICITY, F_LEVEL_HEIGHT { return 0.0; }
    default { return rho; }
  }
}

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
