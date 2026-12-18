// Registry of every .wgsl file under src/, keyed by path relative to src/ ("hydro/update.wgsl").
import { preprocess, type Slots } from './preprocess';

const raw = import.meta.glob('../**/*.wgsl', { query: '?raw', import: 'default', eager: true }) as Record<
  string,
  string
>;

export const shaderFiles: Record<string, string> = {};
// Glob keys are relative to this file: "../hydro/x.wgsl", but "./x.wgsl" for files in gpu/.
for (const [k, v] of Object.entries(raw)) shaderFiles[k.replace(/^\.\.\//, '').replace(/^\.\//, 'gpu/')] = v;

const f32s = (v: number): string => (Number.isFinite(v) ? Math.fround(v).toExponential(9) : '1.0e30');
/** A hole's metric as the shaders take it (gr/metric.wgsl): its mass and spin, its place from the grid's lower corner, and the radii inside and beyond which cells are held. */
export interface MetricSlot { mass: number; spin: number; x0: readonly [number, number, number]; excise: number; outer: number; stored?: boolean; lapseMin?: number; air?: readonly [number, number, number]; evolving?: boolean; mirror?: readonly boolean[] }
/** Where a stored metric's three textures are bound (gr/stored.ts; shared bindings, gpu/device.ts). */
export const GR_STORED_BINDING = 90;
/** And the three that hold how fast those change, where the metric evolves (gr/coupled.ts). */
export const GR_RATE_BINDING = 93;
/**
 * The stored metric's part of the <relativity> slot (gr/metric.wgsl): whether the run has one,
 * and its cell c: (alpha - 1, beta^i), (gamma_xx - 1, gamma_yy - 1, gamma_zz - 1) and
 * (gamma_xy, gamma_xz, gamma_yz). Cells whose lapse is below lapseMin are held.
 */
export function storedSlot(on: boolean, lapseMin: number, evolving = false, mirror: readonly boolean[] = [false, false, false], air: readonly number[] = [0, 0, 0]): string {
  const head = `const GR_STORED = ${on};
const GR_EVOLVING = ${on && evolving};
const GR_LAPSE_MIN: f32 = ${f32s(lapseMin)};
// The air about a star (SimConfig.metric.air): its density, its pressure, and the density under which gas is made air.
const GR_AIR = vec3<f32>(${f32s(air[0])}, ${f32s(air[1])}, ${f32s(air[2])});
struct GrSt { a: vec4<f32>, d: vec3<f32>, o: vec3<f32> }
// On refined blocks (amr/gr.wgsl gr_block_at): the texels that hold the stored fields of the
// block a pass works on, its lowest one and how many a side. None: the whole texture, a grid.
var<private> g_st_lo: vec3<i32> = vec3<i32>(0);
var<private> g_st_n: vec3<i32> = vec3<i32>(0);
`;
  if (!on) return `${head}fn gr_st(c: vec3<i32>) -> GrSt { return GrSt(vec4<f32>(0.0), vec3<f32>(0.0), vec3<f32>(0.0)); }
fn gr_st_rate(c: vec3<i32>) -> GrSt { return GrSt(vec4<f32>(0.0), vec3<f32>(0.0), vec3<f32>(0.0)); }
`;
  const b = GR_STORED_BINDING;
  const r = GR_RATE_BINDING;
  // A cell below a plane of symmetry (the low face of a mirrored axis) is its image above it:
  // the shift's component along the axis and the metric's mixed components change sign.
  const read = (t: string) => `  var q = c;
  var s = vec3<f32>(1.0);
  let m = vec3<bool>(${mirror.map((v) => !!v).join(', ')});
  if (g_st_n.x == 0) {
    if (m.x && q.x < 0) { q.x = -1 - q.x; s.x = -1.0; }
    if (m.y && q.y < 0) { q.y = -1 - q.y; s.y = -1.0; }
    if (m.z && q.z < 0) { q.z = -1 - q.z; s.z = -1.0; }
    q = clamp(q, vec3<i32>(0), vec3<i32>(textureDimensions(${t}0)) - vec3<i32>(1));
  } else {
    q = clamp(q, g_st_lo, g_st_lo + g_st_n - vec3<i32>(1));
  }
  let a = textureLoad(${t}0, q, 0);
  return GrSt(vec4<f32>(a.x, a.yzw * s), textureLoad(${t}1, q, 0).xyz, textureLoad(${t}2, q, 0).xyz * vec3<f32>(s.x * s.y, s.x * s.z, s.y * s.z));
`;
  const rate = evolving
    ? `@group(0) @binding(${r}) var GRR0: texture_3d<f32>;
@group(0) @binding(${r + 1}) var GRR1: texture_3d<f32>;
@group(0) @binding(${r + 2}) var GRR2: texture_3d<f32>;
fn gr_st_rate(c: vec3<i32>) -> GrSt {
${read('GRR')}}
`
    : `fn gr_st_rate(c: vec3<i32>) -> GrSt { return GrSt(vec4<f32>(0.0), vec3<f32>(0.0), vec3<f32>(0.0)); }
`;
  return `${head}${rate}@group(0) @binding(${b}) var GRS0: texture_3d<f32>;
@group(0) @binding(${b + 1}) var GRS1: texture_3d<f32>;
@group(0) @binding(${b + 2}) var GRS2: texture_3d<f32>;
fn gr_st(c: vec3<i32>) -> GrSt {
${read('GRS')}}
`;
}
/** Where an evolving metric reads what gas weighs in its equations (gr/z4c.wgsl; three textures). */
export const METRIC_MATTER_BINDING = 30;
/** What a pass over some levels' leaves is told: which levels (a bit each), the atlas layer of slots it starts at, and a sum's coefficients. */
export const METRIC_BINS_CONTROL = `struct MbBins { mask: u32, layer0: i32, enforce: u32, pad: u32, ca: f32, cb: f32, p0: f32, p1: f32 }
@group(0) @binding(19) var<uniform> MB: MbBins;`;

/**
 * The <metric_source> slot of an evolving metric on blocks (gr/z4c_blocks.wgsl): where a leaf's
 * cells are read from. With per-block timesteps (`bins`), a leaf whose level is being stepped
 * (a bit of MB.mask) is read from the stage's own textures and any other from W, which holds its
 * state brought to the stage's time (gr/z4c_blocks.ts stepBins).
 */
export function metricSource(bins: boolean): string {
  const read = (t: string) => `Z4cSet(${[0, 1, 2, 3, 4, 5].map((q) => `textureLoad(${t}${q}, c, 0)`).join(', ')})`;
  if (!bins) return `fn mb_direct(slot: i32, l: vec3i) -> Z4cSet {
  let c = mb_slot_origin(slot) * BS + l;
  return ${read('IN')};
}
`;
  return `${METRIC_BINS_CONTROL}
${[0, 1, 2, 3, 4, 5].map((q) => `@group(0) @binding(${20 + q}) var W${q}: texture_3d<f32>;`).join('\n')}
fn mb_direct(slot: i32, l: vec3i) -> Z4cSet {
  let c = mb_slot_origin(slot) * BS + l;
  if (((MB.mask >> u32(LEAF[slot].x)) & 1u) == 1u) { return ${read('IN')}; }
  return ${read('W')};
}
`;
}

/**
 * The <metric_span> slot: the atlas layer a pass over the leaves starts at and whether a level
 * is being stepped. Every leaf, or with per-block timesteps those of MB.
 */
export function metricSpan(bins: boolean): string {
  if (!bins) return 'fn mb_layer0() -> i32 { return ZP.win; }\nfn mb_stepped(level: i32) -> bool { return true; }\n';
  return 'fn mb_layer0() -> i32 { return MB.layer0; }\nfn mb_stepped(level: i32) -> bool { return ((MB.mask >> u32(level)) & 1u) == 1u; }\n';
}

/** The <metric_matter> slot of an evolving metric's shaders: with gas or without. */
export function matterSlot(on: boolean): string {
  const head = `const Z4C_MATTER = ${on};\nstruct Z4cT { a: vec4f, b: vec4f, c: vec4f }\n`;
  if (!on) return `${head}fn z4c_t(c: vec3i) -> Z4cT { return Z4cT(vec4f(0.0), vec4f(0.0), vec4f(0.0)); }\n`;
  const b = METRIC_MATTER_BINDING;
  return `${head}@group(0) @binding(${b}) var ZT0: texture_3d<f32>;
@group(0) @binding(${b + 1}) var ZT1: texture_3d<f32>;
@group(0) @binding(${b + 2}) var ZT2: texture_3d<f32>;
fn z4c_t(c: vec3i) -> Z4cT { return Z4cT(textureLoad(ZT0, c, 0), textureLoad(ZT1, c, 0), textureLoad(ZT2, c, 0)); }
`;
}
/** The <relativity> slot: Newtonian gas, special-relativistic (hydro/sr.wgsl), or that on a fixed Kerr-Schild metric (gr/metric.wgsl). */
/** `field`: relativity with a magnetic field (mhd/rel.wgsl), whose stored energy holds the field's. */
export function relativitySlot(sr: boolean, gr?: MetricSlot | null, field = false): string {
  const g = gr ?? { mass: 0, spin: 0, x0: [0, 0, 0], excise: 0, outer: Infinity };
  return `${storedSlot(!!gr?.stored, gr?.lapseMin ?? 0, !!gr?.evolving, gr?.mirror, gr?.air)}const SR = ${sr};\nconst REL_B = ${sr && field};\nconst GR = ${!!gr};\nconst GR_M: f32 = ${f32s(g.mass)};\nconst GR_A: f32 = ${f32s(g.spin)};\nconst GR_X0 = vec3<f32>(${g.x0.map(f32s).join(', ')});\nconst GR_RX: f32 = ${f32s(g.excise)};\nconst GR_ROUT: f32 = ${f32s(g.outer)};\n`;
}

// Slots most shaders never set: the composition (species/mixture.ts) is uniform unless a run's
// species say otherwise.
const DEFAULT_SLOTS: Slots = {
  // No light particles to hold the clock (particles/clock_on.wgsl) unless a run has them.
  pclock: 'fn particle_dt(dt: f32) -> f32 { return dt; }\n',
  // No light particles' mass in the Poisson source (particles/rho_uniform.wgsl) unless a run has them.
  prho: 'fn particle_rho(c: vec3<i32>) -> f32 { return 0.0; }\n',
  // No light particles' pull on the point masses (particles/light_pull_on.wgsl) unless a run has them.
  plight: 'fn light_pull(i: u32) -> vec3<f32> { return vec3<f32>(0.0); }\n',
  // The same on the block grid (particles/rho_blocks.wgsl).
  prhob: 'fn particle_rho_blk(slot: i32, l: vec3<i32>) -> f32 { return 0.0; }\n',
  // No light particles in self-gravity's net force on the block grid (particles/self_force_on.wgsl) unless a run has them.
  pself: 'fn particle_mg() -> vec4<f32> { return vec4<f32>(0.0); }\n',
  // No sink particles in the second kick (particles/sinks_on.wgsl) unless a run has them.
  psink: 'struct SinkLeft { u1: vec4<f32>, u2: vec4<f32>, }\nfn light_sinks(u1: vec4<f32>, u2: vec4<f32>, c: vec3<i32>, slot: i32, l: vec3<i32>, x: vec3<f32>, h: f32, dt: f32, ga: vec3<f32>) -> SinkLeft { return SinkLeft(u1, u2); }\n',
  // An evolving metric's blocks (gr/z4c_blocks.ts): 16 cells a side unless a run says.
  metric_matter: matterSlot(false),
  metric_block: 'const BS = 16;\nconst PADW = 20;\n',
  metric_source: metricSource(false),
  metric_span: metricSpan(false),
  metric_bins_control: METRIC_BINS_CONTROL,
  comp: 'eos/comp_off.wgsl',
  // The gas stored as it is, unless hydroSlots says as its deviation from a reference (hydro/ref_on.wgsl).
  refdev: 'hydro/ref_off.wgsl',
  // A spherical run's geometry is compiled in only where it is one (hydroSlots), so that every
  // other run's shaders are what they were before it, bit for bit (hydro/common.wgsl). A
  // shearing box is left to the run's parameters unless hydroSlots knows there is none.
  geometry: 'const SPHERICAL = false;\nconst SHEAR_BOX = true;\n',
  // Newtonian gas unless hydroSlots says special-relativistic (hydro/sr.wgsl).
  // (And no metric: gr/metric.wgsl's constants, which sim.ts relativitySlot sets for a run on one.)
  relativity: relativitySlot(false),
  comp_src: 'amr/comp_src_off.wgsl',
  debris: 'debris/debris_off.wgsl',
  // A galaxy's static potential (gravity/galaxy.wgsl) unless hydroSlots says the run has none.
  galaxy: 'gravity/galaxy.wgsl',
  // An inertial frame (gravity/frame_off.wgsl) unless hydroSlots says otherwise.
  frame: 'gravity/frame_off.wgsl',
  // The pressure in the explicit fluxes unless hydroSlots says implicit (hydro/predictor.wgsl).
  psplit: 'const PSPLIT = false;\nconst PSPLIT_LAG = false;\nconst PSPLIT_CENTER = false;\n',
  psplit_grad: 'pressure/predict_off.wgsl',
  psplit_store: 'pressure/store_off.wgsl',
  // Forces on bodies (plans/wind-tunnel.md 4.2): summed only where a run has bodies (walls_on).
  walls: 'hydro/walls_off.wgsl',
  amr_walls: 'amr/walls_off.wgsl',
  pwalls: 'pressure/pwalls_off.wgsl',
  // Moving bodies (hydro/moving.ts): none unless a run has them.
  moving: 'const MOVING = false;\nconst MOVING_FRACTIONS = false;\nfn moving_mark(m: f32) -> bool { return false; }\nfn gas_fractions(c: vec3<i32>) -> vec4<f32> { return vec4<f32>(1.0); }\n',
  // Stored primitives on the uniform grid (hydro/prim_load_on.wgsl): off unless hydroSlots says so.
  prim_load: 'const PRIM_STORED = false;\nfn prim_a(c: vec3<i32>) -> vec4<f32> { return vec4<f32>(0.0); }\nfn prim_b(c: vec3<i32>) -> vec4<f32> { return vec4<f32>(0.0); }\n',
  prim_store: 'fn prim_store(c: vec3<i32>, a: vec4<f32>, b: vec4<f32>) {}\n',
  // Partly filled cells (hydro/cut.ts): none unless a run asks.
  cut: 'const CUT = false;\nfn cut_at(c: vec3<i32>) -> vec4<f32> { return vec4<f32>(1.0); }\nfn cut_wall(c: vec3<i32>) -> vec4<f32> { return vec4<f32>(0.0); }\n',
  moving_body: 'const N_MOVING = 0u;\nfn body_pose(i: u32, t: f32) -> Pose { return pose_id(); }\nfn moving_at(x: vec3<f32>, thr: f32) -> vec4<f32> { return vec4<f32>(0.0); }\nfn moving_dist(x: vec3<f32>) -> f32 { return 1.0e30; }\n',
  ap_walls: 'amr/pressure/pwalls_off.wgsl',
  ap_store: 'amr/pressure/store_off.wgsl',
  ap_lag: 'amr/pressure/lag_liquid.wgsl',
  // No limit on the block grid's step from the solved pressure, unless AmrSim says a gas has one.
  ap_acc: 'const AP_ACC = false;\nfn ap_pressure_accel(c: vec3<i32>, rho: f32, dx: f32) -> vec3<f32> { return vec3<f32>(0.0); }\n',
  volume: 'render/volume_uniform.wgsl',
  // The volume view's rays are straight unless the renderer asks for light's paths (render/rays_kerr.wgsl).
  rays: 'render/rays_off.wgsl',
  flag_species: 'fn species_indicator(c: vec3<i32>) -> f32 { return 0.0; }\n',
  flag_burn: 'fn burn_indicator(c: vec3<i32>, dx: f32) -> f32 { return 0.0; }\n',
  // Face mass flux records in one window (amr/species_index.wgsl) unless AmrSim splits them.
  mf_load: 'fn mf_load(i: u32) -> f32 { return MF[i]; }\n',
  mf_store: 'fn mf_store(i: u32, v: f32) { MF[i] = v; }\n',
  mf_add: 'fn mf_add(i: u32, v: f32) { MF[i] = MF[i] + v; }\n',
};

/**
 * The same for code made at run time (src/hyper/gen.ts) rather than read from a file: its
 * #include lines and slots are resolved as a file's are.
 */
export function assembleCode(code: string, slots: Slots = {}): string {
  const entry = '<generated>.wgsl';
  return preprocess(entry, { ...shaderFiles, [entry]: code }, { ...DEFAULT_SLOTS, ...slots });
}

export function assemble(entry: string, slots: Slots = {}): string {
  return preprocess(entry, shaderFiles, { ...DEFAULT_SLOTS, ...slots });
}
