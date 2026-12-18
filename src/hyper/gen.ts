// The WGSL of the D-dimensional solver (src/hyper/sim_n.ts), written for one number of
// dimensions D and one grid. Everything that runs over the axes is unrolled here, in
// TypeScript: the state is never an array indexed at run time in the shader (such arrays go to
// local memory: slow everywhere, and one crashed Firefox).
//
// The scheme is the uniform grid's own for a barotropic gas (src/sim.ts, docs/numerics.md
// sections 4 to 6): Hancock's predictor (hydro/predictor.wgsl) and one update gathering each
// cell's 2D face fluxes (hydro/update.wgsl, hydro/flux.wgsl), the third-order edge
// reconstruction (hydro/limiters/koren.wgsl) or a classic limiter, HLL, the same floors. At
// D = 3 each operation is the one the uniform grid does, in the same order, so the two runs
// agree to rounding (src/validation/hyper.ts). The passes include hydro/common.wgsl and bind the
// uniform grid's parameter block (packParams in src/sim.ts) for the floors, the equation of
// state and the cell size; the clock is hydro/clock.wgsl itself.
//
// An ideal gas (EosOpts.energy) also stores its total energy, and the scheme is then the uniform
// grid's for a gas with energy: the face pressure reconstructed, HLLC blended to HLL next to the
// cells the predictor flags as shocked (hydro/riemann/hllc.wgsl), the floors and the tenuous-gas
// limits. It keeps no separate internal energy: the uniform grid's dual-energy switch, which
// takes an advected internal energy where E - KE is too small a part of E to trust, is left out
// to save a field in every cell (a 128^4 box at half precision fits in 12 GB only so), and E - KE
// is held at the pressure floor's internal energy instead. Where the switch would not act, the two
// agree to rounding.
//
// The state may be stored at half precision (StoreOpts.half, the device's shader-f16): every
// field an f16, read into f32 and computed in f32, and rounded to f16 when written. Half the
// memory and traffic, at a relative rounding of up to 5e-4 per step in every cell. The update
// rounds stochastically (to either neighbor, with the chance of each its nearness, from a hash of
// the cell, the field and the step): rounded to nearest, the increments of gas near rest, smaller
// than half a step of f16, fell one way more than the other, and a 128^4 box stirred from rest
// lost 2e-4 of its mass in 45 steps. The half-step state, made anew each step, is rounded to
// nearest.
//
// The quantities a cell's primitives hold are numbered 0 (density), 1 to D (the velocity along
// each axis) and D + 1 (the pressure), and kept in groups of four lanes (vec4): quantity i is
// lane i % 4 of group i / 4. A limiter works lane by lane, so the grouping does not change what
// it gives (koren.wgsl's shortcut where every lane is smooth returns what the blend would).

/** Invocations per workgroup of the passes over cells. */
export const WG = 256;
/** Cells each invocation of the diagnostics pass sums before the workgroup's reduction. */
export const DIAG_CHUNK = 16;
/** Largest number of dimensions. */
export const MAX_DIMS = 6;

/** A field set split over storage buffers: so many fields to a buffer. */
export interface Packing {
  fields: number;
  perBuffer: number;
  buffers: number;
}

/** How `fields` fields of `cells` values of `bytes` bytes each fit in buffers of at most `maxBinding` bytes. */
export function packing(fields: number, cells: number, maxBinding: number, bytes = 4): Packing {
  const perBuffer = Math.min(fields, Math.floor(maxBinding / (bytes * cells)));
  if (perBuffer < 1) throw new Error(`a field of ${cells} cells (${(bytes * cells / 2 ** 30).toFixed(2)} GiB) is larger than this GPU binds at once (${(maxBinding / 2 ** 30).toFixed(2)} GiB)`);
  return { fields, perBuffer, buffers: Math.ceil(fields / perBuffer) };
}

/** The grid: cells along each axis (x fastest), and the strides between neighbors. */
export interface HyperGrid {
  D: number;
  sides: number[];
  strides: number[];
  cells: number;
}

export function hyperGrid(sides: number[]): HyperGrid {
  const strides: number[] = [];
  let s = 1;
  for (const n of sides) {
    strides.push(s);
    s *= n;
  }
  return { D: sides.length, sides: [...sides], strides, cells: s };
}

/** Workgroups along x and y for `groups` workgroups (no dimension may pass 65535). */
export function groups2(groups: number): [number, number] {
  const x = Math.min(groups, 65535);
  return [x, Math.ceil(groups / x)];
}

/**
 * The state: rho, the momentum along each axis, and with energy the total energy (D + 1 fields,
 * D + 2 with energy). The half-step state: rho, v, with energy p, and the flags (D + 2, D + 3 with
 * energy): the first-order flag plus twice the shock flag, in one field. (A barotropic gas has no
 * use for its half-step pressure: its face pressure is that of the face density.)
 */
export const stateFields = (D: number, energy = false) => D + 1 + (energy ? 1 : 0);
export const predFields = (D: number, energy = false) => D + 2 + (energy ? 1 : 0);

/** How a run's state is kept: an energy equation (an ideal gas) or not, and the bytes of a stored value. */
export interface StoreOpts {
  energy: boolean;
  half: boolean;
  /** With energy: HLL at every face (SimConfig.riemann 'hll'), not HLLC. */
  hll?: boolean;
}
/** Bytes of one stored value. */
export const valueBytes = (half: boolean) => (half ? 2 : 4);

/** Sums the diagnostics pass reduces (mass, kinetic and internal energy, the Mach number squared, then the momenta), and maxima. */
export const diagSums = (D: number) => 4 + D;
/** Maxima: largest Mach number, -least and largest density, -least and largest pressure, -least and largest temperature, largest speed. */
export const DIAG_MAXES = 8;

/** Bindings of the generated passes. */
export const BIND = {
  clock: 1,
  /** the state read: 10 onward, one per buffer */
  u: 10,
  /** the half-step state: 20 onward */
  r: 20,
  /** the state written: 30 onward */
  o: 30,
  /** the rate pass's maxima, one per workgroup */
  rates: 40,
  /** the reduced rate (hydro/clock.wgsl RED) */
  red: 41,
  /** the diagnostics' partial sums, one record per workgroup */
  diag: 42,
  /** the cut's two textures (in the uniform grid's layout) and its uniform */
  cut1: 43,
  cut2: 44,
  cutAt: 45,
  cut3: 46,
  /** the turbulence driving's modes (src/hyper/drive.ts): uniform in the update, written by the drive pass */
  drive: 47,
} as const;

/** Most driving modes (src/hyper/drive.ts HYPER_DRIVE_MODES): six vec4 each. */
const DRIVE_MODES = 256;

const LANES = 'xyzw';

export interface HyperCode {
  rates: string;
  reduce: string;
  predict: string;
  update: string;
  diag: string;
  cut: string;
  /** the driving's Ornstein-Uhlenbeck step, once per step after the clock */
  drive: string;
}

/**
 * The passes' code, before slots and includes are resolved (gpu/shaders.ts assembleCode).
 * `u` and `r` are the packings of the state and of the half-step state.
 */
export function hyperCode(g: HyperGrid, u: Packing, r: Packing, display: [number, number, number], opts: StoreOpts = { energy: false, half: false }): HyperCode {
  const { D, sides, strides, cells } = g;
  const { energy, half } = opts;
  if (D < 1 || D > MAX_DIMS) throw new Error(`the solver takes 1 to ${MAX_DIMS} dimensions, not ${D}`);
  if (sides.some((n) => n < 4)) throw new Error('every axis needs at least 4 cells (the stencil reaches two each way)');
  const NQ = D + 2;
  const G = Math.ceil(NQ / 4);
  const RHO = 0;
  const V = (a: number) => 1 + a;
  const PQ = D + 1;
  // The state's total energy, and the half-step state's fields: lane i is field i, but for a
  // barotropic gas's pressure, which is not kept; the flags come last.
  const EF = D + 1;
  const RF = predFields(D, energy) - 1;
  const lane = (i: number) => `g${i >> 2}.${LANES[i & 3]}`;
  const groups = [...Array(G).keys()];
  const axes = [...Array(D).keys()];
  const f = (x: number) => (Number.isInteger(x) ? `${x}.0` : `${x}`);
  const sum = (terms: string[]) => terms.join(' + ');
  const [gx] = groups2(Math.ceil(cells / WG));

  // Buffers and their fields.
  const T = half ? 'f16' : 'f32';
  const decl = (set: string, p: Packing, base: number, mode: 'read' | 'read_write') =>
    [...Array(p.buffers).keys()].map((b) => `@group(0) @binding(${base + b}) var<storage, ${mode}> ${set}${b}: array<${T}>;`).join('\n');
  const at = (set: string, p: Packing, field: number, i: string) => {
    const b = Math.floor(field / p.perBuffer);
    const off = (field % p.perBuffer) * cells;
    return `${set}${b}[${i}${off ? ` + ${off}u` : ''}]`;
  };
  // Reads give an f32, writes take one (`set = value`).
  const rd = (x: string) => (half ? `f32(${x})` : x);
  const wr = (x: string, v: string) => (half ? `${x} = f16(${v})` : `${x} = ${v}`);
  const U = (field: number, i: string) => rd(at('U', u, field, i));
  const R = (field: number, i: string) => rd(at('R', r, field, i));
  const Rw = (field: number, i: string, v: string) => wr(at('R', r, field, i), v);
  // (The update's writes at half precision round stochastically: sr16, with the cell's draw.)
  const Ow = (field: number, i: string, v: string) => (half ? `${at('O', u, field, i)} = sr16(${v}, rnd_ ^ ${(0x9e3779b9 * (field + 1)) >>> 0}u)` : wr(at('O', u, field, i), v));
  const vec = (lanes: (i: number) => string, k: number) => `vec4<f32>(${[0, 1, 2, 3].map((j) => lanes(4 * k + j)).join(', ')})`;
  const pad = (i: number) => i >= NQ;

  const head = `${half ? 'enable f16;\n' : ''}#include "hydro/common.wgsl"
#include <eos>
#include <limiter>
#include "hydro/pfloor.wgsl"

// ${D} dimensions, ${sides.join(' x ')} cells.
const CELLS: u32 = ${cells}u;
const GX: u32 = ${gx}u;
fn cell_id(wid: vec3<u32>, lix: u32) -> u32 {
  return (wid.y * GX + wid.x) * ${WG}u + lix;
}

// Primitives as the reconstruction sees them: density, velocities, pressure in lanes of
// four (src/hyper/gen.ts), and the sound speed. Slopes and increments take the same form.
struct Q { ${groups.map((k) => `g${k}: vec4<f32>`).join(', ')}, cs: f32 }
// The half-step state: the same lanes, the first-order flag and the shock flag (hydro/predictor.wgsl).
struct R { ${groups.map((k) => `g${k}: vec4<f32>`).join(', ')}, flag: f32, shock: f32 }
`;

  const coords = `  var r_ = id;
${axes.map((a) => (a < D - 1 ? `  let c${a} = r_ % ${sides[a]}u;\n  r_ = r_ / ${sides[a]}u;` : `  let c${a} = r_;`)).join('\n')}`;
  // The cell k along axis a from the cell `id` at coordinate c{a}, periodic.
  const nb = (a: number, k: number) => `id + ((((c${a} + ${sides[a] + k}u) % ${sides[a]}u) - c${a}) * ${strides[a]}u)`;

  const momSqOf = (m: (a: number) => string) => sum(axes.map((a) => `${m(a)} * ${m(a)}`));
  const loadQ = energy
    ? `fn load_q(i: u32) -> Q {
  // (hydro/prim.wgsl prim_from_cons, a gas with energy: the internal energy E - KE.)
  let rho = max(${U(0, 'i')}, P.rho_floor);
${axes.map((a) => `  let m${a}_ = ${U(1 + a, 'i')};`).join('\n')}
  let eint = ${U(EF, 'i')} - 0.5 * (${momSqOf((a) => `m${a}_`)}) / rho;
  let pc = eos_prim(rho, eint);
  var p = pc.x;
  var cs = pc.y;
  let pmin = pressure_floor(rho);
  if (!(p >= pmin)) {
    p = pmin;
    cs = eos_sound_speed(rho, p);
  }
  return Q(${groups.map((k) => vec((i) => (i === RHO ? 'rho' : i === PQ ? 'p' : pad(i) ? '0.0' : `m${i - 1}_ / rho`), k)).join(', ')}, cs);
}
`
    : `fn load_q(i: u32) -> Q {
  // (hydro/prim.wgsl prim_from_cons, a barotropic gas.)
  let rho = max(${U(0, 'i')}, P.rho_floor);
  let st = baro_state(rho);
  return Q(${groups.map((k) => vec((i) => (i === RHO ? 'rho' : i === PQ ? 'st.x' : pad(i) ? '0.0' : `${U(i, 'i')} / rho`), k)).join(', ')}, st.y);
}
`;
  const stateDecl = decl('U', u, BIND.u, 'read');

  // The limiter's scale for each lane (hydro/q.wgsl edge_up): the density itself, the sound speed
  // for the velocities, the pressure itself.
  const scale = (k: number) => vec((i) => (i === RHO ? `c.${lane(RHO)}` : i === PQ ? `c.${lane(PQ)}` : pad(i) ? '0.0' : 'c.cs'), k);
  const edges = `// Twice the increment from a cell's center to its upper face (edge_up) and from its lower face
// to its center (edge_dn), from the cell and its two neighbors (hydro/q.wgsl).
fn edge_up(l: Q, c: Q, r: Q) -> Q {
  return Q(${groups.map((k) => `edge4(c.g${k} - l.g${k}, r.g${k} - c.g${k}, ${scale(k)})`).join(', ')}, 0.0);
}
fn edge_dn(l: Q, c: Q, r: Q) -> Q {
  if (LIMITER_SYMMETRIC) { return edge_up(l, c, r); }
  return Q(${groups.map((k) => `edge4(r.g${k} - c.g${k}, c.g${k} - l.g${k}, ${scale(k)})`).join(', ')}, 0.0);
}
`;

  // --- The predictor (hydro/predictor.wgsl, Newtonian, no gravity) ---
  const predArgs = axes.map((a) => `m${a}: Q, p${a}: Q`).join(', ');
  const predBody = axes
    .map(
      (a) => `  let u${a} = edge_up(m${a}, q, p${a});
  var s${a} = u${a};
  big = max(big, abs(u${a}.${lane(PQ)}));
  if (LIMITER_SYMMETRIC) {
    fall = min(fall, -0.5 * abs(u${a}.${lane(RHO)}));
  } else {
    let d${a} = edge_dn(m${a}, q, p${a});
    s${a} = Q(${groups.map((k) => `0.5 * (u${a}.g${k} + d${a}.g${k})`).join(', ')}, 0.0);
    big = max(big, abs(d${a}.${lane(PQ)}));
    fall = min(fall, min(0.5 * u${a}.${lane(RHO)}, -0.5 * d${a}.${lane(RHO)}));
  }`,
    )
    .join('\n');
  const predictor = `// Hancock's half step of a cell from its limited slopes, and the first-order flag where a face
// state would not be positive.
fn predictor(q: Q, ${predArgs}) -> R {
  var big = 0.0;
  var fall = 0.0;
${predBody}
  let h = 0.5 * g_dt / g_dx;
  let rho = q.${lane(RHO)};
  let cs = q.cs;
  let dv = ${sum(axes.map((a) => `s${a}.${lane(V(a))}`))};
${groups.map((k) => `  let da${k} = ${sum(axes.map((a) => `q.${lane(V(a))} * s${a}.g${k}`))};`).join('\n')}
  let rho_h = rho - h * (da${RHO >> 2}.${LANES[RHO & 3]} + rho * dv);
${axes.map((a) => `  let v${a}_h = q.${lane(V(a))} - h * (da${V(a) >> 2}.${LANES[V(a) & 3]} + s${a}.${lane(PQ)} / rho);`).join('\n')}
  let p_h = q.${lane(PQ)} - h * (da${PQ >> 2}.${LANES[PQ & 3]} + rho * cs * cs * dv);
  if (!(rho_h + fall > 0.0 && p_h - 0.5 * big > 0.0)) {
    return R(${groups.map((k) => `q.g${k}`).join(', ')}, 1.0, 0.0);
  }
  return R(${groups.map((k) => vec((i) => (i === RHO ? 'rho_h' : i === PQ ? 'p_h' : pad(i) ? '0.0' : `v${i - 1}_h`), k)).join(', ')}, 0.0, 0.0);
}
`;

  // Lanes the half-step state keeps (a barotropic gas's pressure it does not).
  const kept = (i: number) => energy || i !== PQ;
  // Shock detector (hydro/predictor.wgsl): converging flow with a large relative pressure jump
  // across the cell; it chooses HLL over HLLC at the cell's faces. A barotropic gas takes HLL
  // everywhere and has no use for it.
  const shockFlag = energy
    ? `  // (The shock detector, hydro/predictor.wgsl.)
  let conv = ${sum(axes.map((a) => `(p${a}.${lane(V(a))} - m${a}.${lane(V(a))})`))};
  let jump = ${axes.map((a) => `abs(p${a}.${lane(PQ)} - m${a}.${lane(PQ)}) / min(p${a}.${lane(PQ)}, m${a}.${lane(PQ)})`).reduceRight((acc, x) => `max(${x}, ${acc})`)};
  let shock = select(0.0, 1.0, conv < 0.0 && jump > P.shock_thresh);`
    : '  let shock = 0.0;';
  const predict = `${head}
@group(0) @binding(${BIND.clock}) var<storage, read> clock: Clock;
${stateDecl}
${decl('R', r, BIND.r, 'read_write')}
${loadQ}
${edges}
${predictor}
@compute @workgroup_size(${WG})
fn main(@builtin(workgroup_id) wid: vec3<u32>, @builtin(local_invocation_index) lix: u32) {
  let id = cell_id(wid, lix);
  if (id >= CELLS) { return; }
  set_proper_dx(P.dx, clock.ah);
  g_dt = clock.dt;
${coords}
  let q = load_q(id);
${axes.map((a) => `  let m${a} = load_q(${nb(a, -1)});\n  let p${a} = load_q(${nb(a, 1)});`).join('\n')}
  let pr = predictor(q, ${axes.map((a) => `m${a}, p${a}`).join(', ')});
${shockFlag}
${[...Array(NQ).keys()].filter(kept).map((i) => `  ${Rw(i, 'id', `pr.${lane(i)}`)};`).join('\n')}
  ${Rw(RF, 'id', 'pr.flag + 2.0 * shock')};
}
`;

  // --- The update (hydro/update.wgsl, hydro/flux.wgsl, hydro/riemann/hll.wgsl) ---
  const loadR = `fn load_pred(i: u32) -> R {
  // (The flags: the first-order flag plus twice the shock flag.)
  let fl = ${R(RF, 'i')};
  let sh = select(0.0, 1.0, fl > 1.5);
  return R(${groups.map((k) => vec((j) => (pad(j) || !kept(j) ? '0.0' : R(j, 'i')), k)).join(', ')}, fl - 2.0 * sh, sh);
}
`;
  const side = `// One side of a face: the half-step state plus half the increment toward the face (none for a
// first-order cell), its density held above \`lo\`, and the barotropic pressure and sound speed of
// that density (hydro/flux.wgsl to_side).
struct Side { ${groups.map((k) => `g${k}: vec4<f32>`).join(', ')}, p: f32, cs: f32, eint: f32 }
// \`lo\` = (density, pressure): the least a side may have, half the smaller of the two cells'.
// With energy the face pressure is reconstructed and held above it and the floor, and the sound
// speed and internal energy are the equation of state's for it (hydro/flux.wgsl to_side).
fn to_side(pr: R, s: Q, sgn: f32, lo: vec2<f32>) -> Side {
  let hs = 0.5 * sgn * (1.0 - pr.flag);
  var o: Side;
${groups.map((k) => `  o.g${k} = pr.g${k} + hs * s.g${k};`).join('\n')}
  o.${lane(RHO)} = max(o.${lane(RHO)}, max(lo.x, P.rho_floor));
${energy
    ? `  o.p = max(o.${lane(PQ)}, max(lo.y, P.p_floor));
  let f = eos_face(o.${lane(RHO)}, o.p);
  o.cs = f.x;
  o.eint = f.y;`
    : `  let st = baro_state(o.${lane(RHO)});
  o.p = st.x;
  o.cs = st.y;
  o.eint = 0.0;`}
  return o;
}
// The flux through a face in the lanes of the state: the mass in lane 0, the momentum along
// each axis in its velocity's lane.
struct Fx { ${groups.map((k) => `g${k}: vec4<f32>`).join(', ')} }
`;
  // A side's conserved lanes: rho, rho v, and with energy E in the pressure's lane (0 elsewhere).
  const v2Of = (sd: string) => sum(axes.map((b) => `${sd}.${lane(V(b))} * ${sd}.${lane(V(b))}`));
  const cons = (sd: string, e: string) =>
    groups.map((k) => vec((i) => (i === RHO ? `${sd}.${lane(RHO)}` : i === PQ ? (energy ? e : '0.0') : pad(i) ? '0.0' : `${sd}.${lane(RHO)} * ${sd}.${lane(i)}`), k));
  const flux = (a: number) => {
    const vn = lane(V(a));
    const N = (k: string, i: number) => `${k}${i >> 2}.${LANES[i & 3]}`;
    // (Each side's outer flux: its conserved lanes times the normal speed, the pressure on its
    // normal momentum and, with energy, (E + p) vn in the energy's lane.)
    const outer = (sd: string, x: string) => `${cons(sd, `e${x}`).map((v, k) => `  let u${x}${k} = ${v};`).join('\n')}
${groups.map((k) => `  var f${x}${k} = u${x}${k} * ${sd}.${vn};`).join('\n')}
  ${N(`f${x}`, V(a))} += ${sd}.p;${energy ? `\n  ${N(`f${x}`, PQ)} = (e${x} + ${sd}.p) * ${sd}.${vn};` : ''}`;
    const all = (x: string) => `Fx(${groups.map((k) => `${x}${k}`).join(', ')})`;
    const hllc = (sd: string, x: string, sw: string) => {
      // (hydro/riemann/hllc.wgsl: the star state's differences from the outer state, written so
      // that nothing large cancels.)
      const star = groups.map((k) => vec((i) => (i === RHO ? 'dr' : i === V(a) ? `sm * dr + ${sd}.${lane(RHO)} * (sm - ${sd}.${vn})` : i === PQ ? `e${x} * k_ + f_ * (sm - ${sd}.${vn}) * (sm + ${sd}.p / q${x})` : pad(i) ? '0.0' : `dr * ${sd}.${lane(i)}`), k));
      return `    let k_ = (sm - ${sd}.${vn}) / (${sw} - sm);
    let dr = ${sd}.${lane(RHO)} * k_;
    let f_ = ${sd}.${lane(RHO)} + dr;
${groups.map((k) => `    c${k} = f${x}${k} + ${sw} * ${star[k]};`).join('\n')}`;
    };
    const fn = energy
      ? `// HLLC (hydro/riemann/hllc.wgsl) along axis ${a}, blended toward HLL by w.
fn flux_${a}(l: Side, r: Side, w: f32) -> Fx {
  let sl = min(l.${vn} - l.cs, r.${vn} - r.cs);
  let sr = max(l.${vn} + l.cs, r.${vn} + r.cs);
  let el = l.eint + 0.5 * l.${lane(RHO)} * (${v2Of('l')});
  let er = r.eint + 0.5 * r.${lane(RHO)} * (${v2Of('r')});
${outer('l', 'l')}
${outer('r', 'r')}
  if (sl >= 0.0) { return ${all('fl')}; }
  if (sr <= 0.0) { return ${all('fr')}; }
  let ql = l.${lane(RHO)} * (sl - l.${vn});
  let qr = r.${lane(RHO)} * (sr - r.${vn});
  let inv = 1.0 / (sr - sl);
${groups.map((k) => `  let h${k} = (sr * fl${k} - sl * fr${k} + sl * sr * (ur${k} - ul${k})) * inv;`).join('\n')}
  // (Gas so cold that the star region is a vacuum: HLL carries it.)
  if (!(ql < 0.0 && qr > 0.0)) { return ${all('h')}; }
  let sm = (r.p - l.p + l.${vn} * ql - r.${vn} * qr) / (ql - qr);
${groups.map((k) => `  var c${k}: vec4<f32>;`).join('\n')}
  if (sm >= 0.0) {
${hllc('l', 'l', 'sl')}
  } else {
${hllc('r', 'r', 'sr')}
  }
  return Fx(${groups.map((k) => `mix(c${k}, h${k}, w)`).join(', ')});
}`
      : `fn flux_${a}(l: Side, r: Side, w: f32) -> Fx {
  let sl = min(l.${vn} - l.cs, r.${vn} - r.cs);
  let sr = max(l.${vn} + l.cs, r.${vn} + r.cs);
${outer('l', 'l')}
${outer('r', 'r')}
  if (sl >= 0.0) { return ${all('fl')}; }
  if (sr <= 0.0) { return ${all('fr')}; }
  let inv = 1.0 / (sr - sl);
  return Fx(${groups.map((k) => `(sr * fl${k} - sl * fr${k} + sl * sr * (ur${k} - ul${k})) * inv`).join(', ')});
}`;
    return `${fn}
// The face between the half-step states l and r, with the increments ls (l's toward its upper
// face) and rs (r's from its lower face). (HLL next to a flagged shock: the carbuncle fix.)
fn face_${a}(l: R, ls: Q, r: R, rs: Q) -> Fx {
  let lo = 0.5 * vec2<f32>(min(l.${lane(RHO)}, r.${lane(RHO)}), ${energy ? `min(l.${lane(PQ)}, r.${lane(PQ)})` : '0.0'});
  return flux_${a}(to_side(l, ls, 1.0, lo), to_side(r, rs, -1.0, lo), ${opts.hll ? '1.0' : 'max(l.shock, r.shock)'});
}
`;
  };
  const opaque4 = `fn opaque4(x: vec4<f32>) -> vec4<f32> {
  return bitcast<vec4<f32>>(bitcast<vec4<u32>>(x) ^ vec4<u32>(bitcast<u32>(P.refine.w)));
}
`;
  const axisFluxes = axes
    .map(
      (a) => `  // Axis ${a}.
  let wm2_${a} = load_q(${nb(a, -2)});
  let wm1_${a} = load_q(${nb(a, -1)});
  let wp1_${a} = load_q(${nb(a, 1)});
  let wp2_${a} = load_q(${nb(a, 2)});
  let pm1_${a} = load_pred(${nb(a, -1)});
  let pp1_${a} = load_pred(${nb(a, 1)});
  let flo_${a} = face_${a}(pm1_${a}, edge_up(wm2_${a}, wm1_${a}, w0), p0, edge_dn(wm1_${a}, w0, wp1_${a}));
  let fhi_${a} = face_${a}(p0, edge_up(wm1_${a}, w0, wp1_${a}), pp1_${a}, edge_dn(w0, wp1_${a}, wp2_${a}));`,
    )
    .join('\n');
  const net = groups.map((k) => `  let net${k} = ${sum(axes.map((a) => `opaque4(flo_${a}.g${k} - fhi_${a}.g${k})`))};`).join('\n');
  const momSq = sum(axes.map((a) => `m${a} * m${a}`));
  // Turbulence driving (src/hyper/drive.ts): a whole step's kick dt rho a(x), with the density at
  // the start of the step (hydro/update.wgsl, in kick form), a(x) the sum over the modes of
  // ar cos(k . x) - ai sin(k . x), x from the box's middle.
  const comp = (a: number) => (a < D ? `(f32(c${a}) + ${f(0.5 - sides[a] / 2)}) * P.dx` : '0.0');
  const hv = (lanes: (a: number) => string) => [`vec4<f32>(${[0, 1, 2, 3].map(lanes).join(', ')})`, `vec4<f32>(${[4, 5, 6, 7].map(lanes).join(', ')})`];
  const [xLo, xHi] = hv(comp);
  const aComp = (a: number) => `a_${a < 4 ? 'lo' : 'hi'}.${LANES[a & 3]}`;
  const kick = `  if (HD.n.x > 0u) {
    let x_lo = ${xLo};
    let x_hi = ${xHi};
    var a_lo = vec4<f32>(0.0);
    var a_hi = vec4<f32>(0.0);
    for (var j_ = 0u; j_ < HD.n.x; j_++) {
      let b = 6u * j_;
      let ph = dot(HD.mode[b], x_lo) + dot(HD.mode[b + 1u], x_hi);
      let cp = cos(ph);
      let sp = sin(ph);
      a_lo += HD.mode[b + 2u] * cp - HD.mode[b + 4u] * sp;
      a_hi += HD.mode[b + 3u] * cp - HD.mode[b + 5u] * sp;
    }
    let kd = g_dt * max(${U(0, 'id')}, P.rho_floor);
${axes.map((a) => `    m${a} += kd * ${aComp(a)};`).join('\n')}${energy ? `
    // (Its work, from the momentum at the start of the step: hydro/drive.wgsl drive_kick.)
    ek = (${sum(axes.map((a) => `kd * ${aComp(a)} * (${U(1 + a, 'id')} + 0.5 * kd * ${aComp(a)})`))}) / max(${U(0, 'id')}, P.rho_floor);` : ''}
  }`;
  const driveStruct = `// The driving's modes (src/hyper/drive.ts): (count, steps so far, seed, D), (tau, sigma, zeta, 0),
// then six vec4 a mode: k, ar, ai, each as two vec4 (components 0-3, 4-5).
struct HDrive { n: vec4<u32>, par: vec4<f32>, mode: array<vec4<f32>, ${6 * DRIVE_MODES}> }`;
  // Stochastic rounding to f16: v rounded to one of its two neighbors at half precision, the
  // farther with the chance of its share of the gap, so that on average nothing is lost; `r` the
  // draw. (The two neighbors are found by their bits, whatever rounding f16() does.)
  const sr16 = `fn sr_hash(x: u32) -> u32 {
  // PCG output permutation (Jarzynski & Olano 2020).
  let s = x * 747796405u + 2891336453u;
  let w = ((s >> ((s >> 28u) + 4u)) ^ s) * 277803737u;
  return (w >> 22u) ^ w;
}
fn sr16(v: f32, r: u32) -> f16 {
  let a = f16(v);
  let fa = f32(a);
  if (fa == v || !(abs(fa) < 65504.0)) { return a; }
  // The other neighbor: one step of the bits away from a, toward v.
  let bits = bitcast<u32>(vec2<f16>(a, 0.0h)) & 0xffffu;
  var nb: u32;
  if (fa == 0.0) {
    nb = select(0x8001u, 0x0001u, v > 0.0);
  } else {
    nb = select(bits - 1u, bits + 1u, (v > fa) == (fa > 0.0));
  }
  let b = bitcast<vec2<f16>>(nb)[0];
  let p = (v - fa) / (f32(b) - fa);
  let u = f32(sr_hash(r) >> 8u) * (1.0 / 16777216.0);
  return select(a, b, u < p);
}
`;
  // (The cell's draw for this step: its index, the step's time and its count.)
  const rndLine = '\n  let rnd_ = sr_hash(id ^ sr_hash(bitcast<u32>(clock.t) ^ bitcast<u32>(clock.steps)));';
  const update = `${head}
${driveStruct}
@group(0) @binding(${BIND.drive}) var<uniform> HD: HDrive;
@group(0) @binding(${BIND.clock}) var<storage, read> clock: Clock;
${stateDecl}
${decl('R', r, BIND.r, 'read')}
${decl('O', u, BIND.o, 'read_write')}
${loadQ}
${loadR}
${edges}
${side}
${axes.map(flux).join('\n')}
${opaque4}
${half ? sr16 : ''}
@compute @workgroup_size(${WG})
fn main(@builtin(workgroup_id) wid: vec3<u32>, @builtin(local_invocation_index) lix: u32) {
  let id = cell_id(wid, lix);
  if (id >= CELLS) { return; }
  set_proper_dx(P.dx, clock.ah);
  g_dt = clock.dt;
${coords}${half ? rndLine : ''}
  let w0 = load_q(id);
  let p0 = load_pred(id);
${axisFluxes}
${net}
  // The conservative update (hydro/advance.wgsl).
  let dtdx = g_dt / g_dx;
  let rho = max(${U(0, 'id')} + dtdx * net0.x, P.rho_floor);
${axes.map((a) => `  var m${a} = ${U(1 + a, 'id')} + dtdx * net${V(a) >> 2}.${LANES[V(a) & 3]};`).join('\n')}
  var ek = 0.0;
${kick}
${energy ? `  // The total energy (hydro/advance.wgsl), its internal part held at the pressure floor's
  // (src/hyper/gen.ts: no dual energy).
  var E = ${U(EF, 'id')} + ek + dtdx * net${PQ >> 2}.${LANES[PQ & 3]};
  let ke = 0.5 * (${momSq}) / rho;
  let emin = eos_eint_floor(rho);
  if (!(E - ke >= emin)) { E = ke + emin; }` : ''}
  // The tenuous-gas limits on the speed${energy ? ' and the heat' : ''} (hydro/fluff.wgsl tame_fluff).
  if (rho < P.fluff.x) {${energy ? `
    let e_old = E - ke;
    var ei = e_old;
    var tamed = false;
    let emax = rho * P.fluff.y;
    if (ei > emax) {
      ei = emax;
      tamed = true;
    }` : ''}
    let pm = sqrt(${momSq});
    let pmax = rho * P.fluff.z;
    if (pm > pmax) {
${axes.map((a) => `      m${a} = m${a} * (pmax / pm);`).join('\n')}${energy ? '\n      tamed = true;' : ''}
    }${energy ? `
    if (tamed) { E = 0.5 * (${momSq}) / rho + min(e_old, ei); }` : ''}
  }
  ${Ow(0, 'id', 'rho')};
${axes.map((a) => `  ${Ow(1 + a, 'id', `m${a}`)};`).join('\n')}${energy ? `\n  ${Ow(EF, 'id', 'E')};` : ''}
}
`;

  // --- The step's rate (hydro/rates.wgsl) and its reduction ---
  const rates = `${head}
${stateDecl}
@group(0) @binding(${BIND.rates}) var<storage, read_write> W: array<f32>;
${loadQ}
var<workgroup> wg: array<f32, ${WG}>;
@compute @workgroup_size(${WG})
fn main(@builtin(workgroup_id) wid: vec3<u32>, @builtin(local_invocation_index) lix: u32) {
  let id = cell_id(wid, lix);
  var rate = 0.0;
  if (id < CELLS) {
    let q = load_q(id);
    // Unsplit: the sum of the signal speeds along the axes.
    let signal = sqrt(q.cs * q.cs);
    rate = ${sum(axes.map((a) => `abs(q.${lane(V(a))})`))} + ${f(D)} * signal;
  }
  wg[lix] = rate;
  workgroupBarrier();
  for (var s = ${WG / 2}u; s > 0u; s = s >> 1u) {
    if (lix < s) { wg[lix] = max(wg[lix], wg[lix + s]); }
    workgroupBarrier();
  }
  if (lix == 0u) { W[wid.y * GX + wid.x] = wg[0]; }
}
`;
  const nRates = Math.ceil(cells / WG);
  const reduce = `@group(0) @binding(${BIND.rates}) var<storage, read> W: array<f32>;
@group(0) @binding(${BIND.red}) var<storage, read_write> RED: array<f32>;
var<workgroup> wg: array<f32, ${WG}>;
@compute @workgroup_size(${WG})
fn main(@builtin(local_invocation_index) lix: u32) {
  var m = 0.0;
  for (var i = lix; i < ${nRates}u; i += ${WG}u) { m = max(m, W[i]); }
  wg[lix] = m;
  workgroupBarrier();
  for (var s = ${WG / 2}u; s > 0u; s = s >> 1u) {
    if (lix < s) { wg[lix] = max(wg[lix], wg[lix + s]); }
    workgroupBarrier();
  }
  if (lix == 0u) {
    RED[0] = wg[0];
    RED[1] = 0.0;
  }
}
`;

  // --- Diagnostics: partial sums and maxima per workgroup, summed on the CPU in double ---
  const nSum = diagSums(D);
  const nRec = nSum + DIAG_MAXES;
  const [dgx] = groups2(Math.ceil(cells / (WG * DIAG_CHUNK)));
  // (In this order: diagSums, then DIAG_MAXES; the least values as the largest of their negatives.)
  const channels: [string, 'sum' | 'max'][] = [
    ['d_mass', 'sum'],
    ['d_ekin', 'sum'],
    ['d_eint', 'sum'],
    ['d_mach2', 'sum'],
    ...axes.map((a) => [`d_mom${a}`, 'sum'] as [string, 'sum']),
    ['d_mach', 'max'],
    ['d_rho_lo', 'max'],
    ['d_rho_hi', 'max'],
    ['d_p_lo', 'max'],
    ['d_p_hi', 'max'],
    ['d_t_lo', 'max'],
    ['d_t_hi', 'max'],
    ['d_v_hi', 'max'],
  ];
  const diag = `${head}
${stateDecl}
@group(0) @binding(${BIND.diag}) var<storage, read_write> DG: array<f32>;
${loadQ}
var<workgroup> wg: array<f32, ${WG}>;
fn wg_reduce(v: f32, lix: u32, is_max: bool) -> f32 {
  wg[lix] = v;
  workgroupBarrier();
  for (var s = ${WG / 2}u; s > 0u; s = s >> 1u) {
    if (lix < s) { wg[lix] = select(wg[lix] + wg[lix + s], max(wg[lix], wg[lix + s]), is_max); }
    workgroupBarrier();
  }
  let r = wg[0];
  workgroupBarrier();
  return r;
}
@compute @workgroup_size(${WG})
fn main(@builtin(workgroup_id) wid: vec3<u32>, @builtin(local_invocation_index) lix: u32) {
  let w = wid.y * ${dgx}u + wid.x;
${channels.map(([c, op]) => `  var ${c} = ${op === 'sum' ? '0.0' : '-3.0e38'};`).join('\n')}
  for (var k = 0u; k < ${DIAG_CHUNK}u; k++) {
    let id = (w * ${DIAG_CHUNK}u + k) * ${WG}u + lix;
    if (id >= CELLS) { break; }
    let q = load_q(id);
    let rho = q.${lane(RHO)};
    let p = q.${lane(PQ)};
    let v2 = ${sum(axes.map((a) => `q.${lane(V(a))} * q.${lane(V(a))}`))};
    d_mass += ${U(0, 'id')};
${axes.map((a) => `    d_mom${a} += ${U(1 + a, 'id')};`).join('\n')}
    d_ekin += 0.5 * rho * v2;
    let ei = eos_eint_from_p(rho, p);
    d_eint += ei;
    let m2 = v2 / (q.cs * q.cs);
    d_mach2 += m2;
    d_mach = max(d_mach, sqrt(m2));
    d_rho_lo = max(d_rho_lo, -rho);
    d_rho_hi = max(d_rho_hi, rho);
    d_p_lo = max(d_p_lo, -p);
    d_p_hi = max(d_p_hi, p);
    let t = eos_temperature(rho, ei);
    d_t_lo = max(d_t_lo, -t);
    d_t_hi = max(d_t_hi, t);
    d_v_hi = max(d_v_hi, sqrt(v2));
  }
${channels.map(([c, op], i) => `  let r${i} = wg_reduce(${c}, lix, ${op === 'max'});\n  if (lix == 0u) { DG[w * ${nRec}u + ${i}u] = r${i}; }`).join('\n')}
}
`;

  // --- The 3D cut the page shows, in the uniform grid's layout (u1 = (rho, rho v), u2 = (E, rho e, 0, 0)) ---
  // CUT[0]: the cut's cell along each axis past z. CUT[1].xy: the tilt's cosine and sine, as bits:
  // x turned toward w about the middle cell along x. A tilted cut samples bilinearly in the (x, w) plane,
  // wrapping periodically, and gives the momenta along its own x and w; untilted, it is the cells.
  const extra = axes.slice(3);
  const rest = sum([
    ...(D > 1 ? [`c.y * ${strides[1]}u`] : []),
    ...(D > 2 ? [`c.z * ${strides[2]}u`] : []),
    ...extra.slice(D > 3 ? 1 : 0).map((a) => { const j = a - 3; return `CUT[${j >> 2}].${LANES[j & 3]} * ${strides[a]}u`; }),
  ].concat(D > 3 ? [] : ['0u']));
  const nf = stateFields(D, energy);
  const corners = ['00', '10', '01', '11'];
  const gather = D > 3
    ? `  let ct = bitcast<f32>(CUT[1].x);
  let st = bitcast<f32>(CUT[1].y);
  // (About the middle cell along x, so that at 0 and 90 degrees the samples are cells.)
  let s = f32(c.x) - ${f(Math.floor(sides[0] / 2))};
  let a0 = ${f(Math.floor(sides[0] / 2))} + s * ct;
  let a3 = f32(CUT[0].x) + s * st;
  let i0 = floor(a0);
  let i3 = floor(a3);
  let f0 = a0 - i0;
  let f3 = a3 - i3;
  let base = ${rest};
  let x0 = wrap_i(i32(i0), ${sides[0]});
  let x1 = wrap_i(i32(i0) + 1, ${sides[0]});
  let w0 = wrap_i(i32(i3), ${sides[3]}) * ${strides[3]}u;
  let w1 = wrap_i(i32(i3) + 1, ${sides[3]}) * ${strides[3]}u;
  let i00 = base + x0 + w0;
  let i10 = base + x1 + w0;
  let i01 = base + x0 + w1;
  let i11 = base + x1 + w1;
  let k00 = (1.0 - f0) * (1.0 - f3);
  let k10 = f0 * (1.0 - f3);
  let k01 = (1.0 - f0) * f3;
  let k11 = f0 * f3;
${[...Array(nf).keys()].map((q) => `  var u${q} = ${corners.map((k) => `k${k} * ${U(q, `i${k}`)}`).join(' + ')};`).join('\n')}
  // (The momenta along the cut's own x and w.)
  let mx = ct * u1 + st * u4;
  u4 = -st * u1 + ct * u4;
  u1 = mx;`
    : `  let id = c.x + ${rest};
${[...Array(nf).keys()].map((q) => `  let u${q} = ${U(q, 'id')};`).join('\n')}`;
  const cut = `${head}
${stateDecl}
@group(0) @binding(${BIND.cut1}) var C1: texture_storage_3d<rgba32float, write>;
@group(0) @binding(${BIND.cut2}) var C2: texture_storage_3d<rgba32float, write>;
// The momenta along w, v and u (render/field.wgsl binding 17).
@group(0) @binding(${BIND.cut3}) var C3: texture_storage_3d<rgba32float, write>;
@group(0) @binding(${BIND.cutAt}) var<uniform> CUT: array<vec4<u32>, 2>;
fn wrap_i(i: i32, n: i32) -> u32 { return u32(((i % n) + n) % n); }
@compute @workgroup_size(8, 8, 4)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
  if (any(gid >= vec3<u32>(${display.join('u, ')}u))) { return; }
  let c = gid;
${gather}
  let rho = u0;
  let ke = 0.5 * (${sum(axes.map((a) => `u${1 + a} * u${1 + a}`))}) / rho;
${energy
    ? `  let ei = max(u${EF} - ke, eos_eint_floor(max(rho, P.rho_floor)));`
    : '  let ei = eos_eint_from_p(rho, eos_pressure(rho, 0.0));'}
  textureStore(C1, c, vec4<f32>(rho, ${[0, 1, 2].map((a) => (a < D ? `u${1 + a}` : '0.0')).join(', ')}));
  textureStore(C2, c, vec4<f32>(ke + ei, ei, 0.0, 0.0));
  textureStore(C3, c, vec4<f32>(${[3, 4, 5].map((a) => (a < D ? `u${1 + a}` : '0.0')).join(', ')}, 0.0));
}
`;
  // --- The driving's Ornstein-Uhlenbeck step (hydro/drive_ou.wgsl, in D dimensions) ---
  // Over the step's time h each amplitude becomes a f + sigma sqrt(1 - f^2) P xi, f = exp(-h / tau),
  // xi D unit normal deviates and P the projection zeta P_perp + (1 - zeta) P_par about k. The
  // deviates come from a counter-based hash of (seed, step, mode, draw): a run is the same from
  // the same seed.
  const normal = (i: number) => `g${i >> 1}.${i & 1 ? 'y' : 'x'}`;
  const [rLo, rHi] = hv((a) => (a < D ? normal(a) : '0.0'));
  const [iLo, iHi] = hv((a) => (a < D ? normal(D + a) : '0.0'));
  const drive = `${head}
${driveStruct}
@group(0) @binding(${BIND.clock}) var<storage, read> clock: Clock;
@group(0) @binding(${BIND.drive}) var<storage, read_write> HD: HDrive;

fn hd_hash(x: u32) -> u32 {
  // PCG output permutation (Jarzynski & Olano 2020).
  let s = x * 747796405u + 2891336453u;
  let w = ((s >> ((s >> 28u) + 4u)) ^ s) * 277803737u;
  return (w >> 22u) ^ w;
}
// A uniform deviate in (0, 1].
fn hd_uniform(a: u32, b: u32, c: u32) -> f32 {
  let h = hd_hash(hd_hash(hd_hash(a) ^ b) ^ c);
  return (f32(h >> 8u) + 1.0) * (1.0 / 16777216.0);
}
// Two unit normal deviates (Box-Muller): mode m's draw j of step t.
fn hd_normal2(seed: u32, t: u32, m: u32, j: u32) -> vec2<f32> {
  let u1 = hd_uniform(seed, t, 16u * m + 2u * j);
  let u2 = hd_uniform(seed, t, 16u * m + 2u * j + 1u);
  let r = sqrt(-2.0 * log(u1));
  return r * vec2<f32>(cos(6.28318531 * u2), sin(6.28318531 * u2));
}
// zeta times the part of (lo, hi) across k plus (1 - zeta) times the part along it, k = (kl, kh).
fn hd_project(lo: vec4<f32>, hi: vec4<f32>, kl: vec4<f32>, kh: vec4<f32>, zeta: f32) -> array<vec4<f32>, 2> {
  let along = (dot(lo, kl) + dot(hi, kh)) / (dot(kl, kl) + dot(kh, kh));
  return array<vec4<f32>, 2>(zeta * (lo - along * kl) + (1.0 - zeta) * along * kl, zeta * (hi - along * kh) + (1.0 - zeta) * along * kh);
}

@compute @workgroup_size(64)
fn main(@builtin(local_invocation_index) lix: u32) {
  let n = HD.n.x;
  let t = HD.n.y;
  let seed = HD.n.z;
  let h = clock.dt;
  // (Every thread has read the counter before the first moves it on.)
  storageBarrier();
  if (n == 0u || h <= 0.0) { return; }
  let f = exp(-h / HD.par.x);
  let s = HD.par.y * sqrt(max(1.0 - f * f, 0.0));
  let zeta = HD.par.z;
  for (var m = lix; m < n; m += 64u) {
    let b = 6u * m;
${[...Array(D).keys()].map((j) => `    let g${j} = hd_normal2(seed, t, m, ${j}u);`).join('\n')}
    let pr = hd_project(${rLo}, ${rHi}, HD.mode[b], HD.mode[b + 1u], zeta);
    let pq = hd_project(${iLo}, ${iHi}, HD.mode[b], HD.mode[b + 1u], zeta);
    HD.mode[b + 2u] = f * HD.mode[b + 2u] + s * pr[0];
    HD.mode[b + 3u] = f * HD.mode[b + 3u] + s * pr[1];
    HD.mode[b + 4u] = f * HD.mode[b + 4u] + s * pq[0];
    HD.mode[b + 5u] = f * HD.mode[b + 5u] + s * pq[1];
  }
  if (lix == 0u) { HD.n.y = t + 1u; }
}
`;
  return { rates, reduce, predict, update, diag, cut, drive };
}
