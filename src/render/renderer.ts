// Volume, slice and projection rendering on the simulation's own device.
import type { ParticleSet } from '../particles/particles';
import { domainLo, domainSide, gridDims, rectangular, type GridShape } from '../domain';
import { assemble } from '../gpu/shaders';
import { bindGroup, bindGroupUsed, computePipeline, type Gpu } from '../gpu/device';
import { countCompile } from '../gpu/progress';
import { COOLING_MODULES } from '../cooling/cooling';
import { LINEAR_FIELDS, MAGNETIC_FIELDS, SIGNED_FIELDS } from '../problems/types';
import { hydroSlots, metricOf, type DisplayAtlas, type SimConfig, type Simulation } from '../sim';
import { FieldLines } from './fieldlines';
import { LENS_MAX, LensBox, lensStride } from './lens_box';
import type { ViewFromOptions, ViewMode } from './view_options';
import { PathTube } from './pathtube';
import { EarthGround } from './earth_ground';
import { padded3d } from '../amr/dispatch';
import { halfToFloat } from '../io/arrays';
import { sphViewParam } from '../spherical';
import { zoomAt } from '../sphere/grid';

/** The display pass's range record (render/field_value.wgsl): four words, then a histogram. */
const HIST_BINS = 128;
const RANGE_WORDS = 4 + HIST_BINS;
/** Most color-range readbacks a second in the slice view, each of which costs a pass over the whole box. */
const RANGE_HZ = 30;
/** Edge of histogram bin i, as a value of |field| (HIST_LOG_LO and HIST_PER_DECADE there). */
const binEdge = (i: number) => 10 ** (i / 3.2 - 20);

/** Inverse of range_key() in render/field_value.wgsl: the float whose ordered bits are k. */
function fromKey(k: number): number {
  const bits = k & 0x80000000 ? k ^ 0x80000000 : ~k >>> 0;
  return new Float32Array(new Uint32Array([bits >>> 0]).buffer)[0];
}

export interface ViewState {
  /**
   * Projection: along the slice axis, density summed into a column density and any other field
   * averaged, weighted by mass.
   */
  mode: ViewMode;
  field: number;
  /** Mass fraction field: which species (in the order of Problem.species) */
  species: number;
  log: boolean;
  lo: number; // displayed range in field units
  hi: number;
  sliceAxis: number;
  slicePos: number; // [0, 1)
  /**
   * Volume view: the least density drawn, as a fraction of the way from the smallest density in
   * the box to the largest, on a log scale. 0 draws all the gas.
   */
  minRho: number;
  opacity: number;
  yaw: number;
  pitch: number;
  dist: number;
  /** Volume view: the point the camera orbits and looks at, in fractions of the box. */
  tx: number;
  ty: number;
  tz: number;
  /** Slice view: magnification (1 fits the box) and the point of the slice at the view center. */
  zoom: number;
  cx: number;
  cy: number;
  /** Outline the blocks of an adaptive mesh, in the slice view and the volume view. */
  showBlocks: boolean;
  /** Draw the boundaries of the grid's cells, in the slice view and on a globe, where they are large enough on the screen. */
  showCells: boolean;
  /** A planet's air in many layers: the pressure (hPa) the view is cut at, or with atHeight the height (km). */
  level: number;
  atHeight: boolean;
  /** A planet: arrows of the wind, its heights shaded, and its night side dark (render/globe_look.wgsl). */
  arrows: boolean;
  relief: boolean;
  night: boolean;
  /** ... or, on the globe, the planet as it looks from space (render/earth.wgsl). */
  fromSpace: boolean;
  /** The globe's camera leans over the place in the middle of the view, by this angle (radians), toward the horizon. */
  tilt: number;
  /** ... or, on the globe, the air in depth (render/air_volume.wgsl), drawn airHeight times taller than it is. */
  airVolume: boolean;
  airHeight: number;
  /** Draw the light particles over the gas (render/particles.wgsl), where the run has any. */
  showParticles: boolean;
  /**
   * Contour lines in the slice and projection views, isosurfaces in the volume view: nContours
   * of them, evenly spaced in log10 |field| inside the displayed range (contourRange()).
   */
  contours: boolean;
  nContours: number;
  /** Volume view: draw the gas as fog (off, the isosurfaces show alone), and the surfaces' opacity. */
  fog: boolean;
  surfaceOpacity: number;
  /**
   * Volume view: draw the isosurfaces of the field's log interpolated between cell centers
   * (exact), or (off, the default) of the value itself smoothed by a cubic B-spline, which
   * places a surface within the cells it crosses and takes away their terraces.
   */
  exact: boolean;
  /** A white background instead of the dark one, in every view (for figures on a page). */
  light: boolean;
  /** Volume view: outline the box. */
  box: boolean;
  /**
   * A run with a magnetic field: draw field lines (render/fieldlines.ts), as tubes in the volume
   * view and in the plane over a slice or a 2D run; and how many.
   */
  fieldLines: boolean;
  fieldLineCount: number;
  /** Where the lines end: |B| below this fraction of the largest. New seeds go only where it is above twice that. */
  fieldLineFloor: number;
  /**
   * A run computing an octant (or a 2D quadrant) of a mirror-symmetric configuration: draw the
   * whole of it, the computed part and its images (mirrorShown()).
   */
  mirrorImages: boolean;
  /**
   * Volume view of a run in a rotating frame: turn the box at the frame's rate (the camera
   * turns the other way about the frame's axis through the box's center), so the picture is the
   * one a camera at rest sees. The turn is the frame's angular velocity times the time
   * (setFrameTurn).
   */
  turnWithFrame: boolean;
  /**
   * Volume view of a run in general relativity: the rays are light's paths (lensKind:
   * render/rays_kerr.wgsl about a fixed Kerr hole, render/rays_box.wgsl through a metric that is
   * stored or evolves; plans/lensed-view.md), and what one that leaves shows: 0 the background,
   * 1 a grid, 2 stars.
   */
  lensed: boolean;
  sky: number;
}
// The table of the view's settings (view_options.ts) names each of these, with its type, and nothing else.
const _viewTable: ViewFromOptions extends ViewState ? (ViewState extends ViewFromOptions ? true : never) : never = true;
void _viewTable;

/** The fields drawn from derivatives (render/field_value.wgsl field_needs_grad): vorticity, divergence, density gradient. */
const DERIVATIVE_FIELDS = new Set([11, 12, 13]);

/** The background behind the box: dark, or white with `light`. */
const BG_DARK = [0.05, 0.058, 0.078];
const BG_LIGHT = [1, 1, 1];
/** The view's background as a CSS color, to paint around a picture of it. */
export const backgroundCss = (light: boolean) => `rgb(${(light ? BG_LIGHT : BG_DARK).map((c) => Math.round(c * 255)).join(',')})`;

/** Floats per line vertex: position (box units, centered), color with alpha. */
const LINE_FLOATS = 7;
/**
 * The volume view's pass has the tubes' depth (render/fieldlines.ts): the ray-marcher leaves it
 * as it is, the block outline is tested against it, the guides are drawn over it.
 */
const tubeDepth = (compare: GPUCompareFunction): GPUDepthStencilState => ({ format: 'depth32float', depthWriteEnabled: false, depthCompare: compare });
const BLOCK_COLOR = [0.75, 0.8, 0.9, 0.22];
/** The metric's blocks (Simulation.blockBoxes), which are drawn before the gas's: as render/rays_march.wgsl ray_block_line has it. */
const METRIC_BLOCK_COLOR = [0.35, 0.9, 0.85, 0.3];
/** Guides through a tool, one color per axis. */
const GUIDE_COLORS = [
  [1, 0.42, 0.42, 0.85],
  [0.45, 0.9, 0.5, 0.85],
  [0.45, 0.65, 1, 0.85],
];

/**
 * Edges of a set of axis-aligned boxes (lo xyz and size, in fractions of the box), as line
 * vertices; an edge two blocks share is drawn once.
 */
export function boxEdges(boxes: Float32Array, color: readonly number[] = BLOCK_COLOR, seen = new Set<string>()): Float32Array<ArrayBuffer> {
  const out: number[] = [];
  for (let i = 0; i + 3 < boxes.length; i += 4) {
    const [x, y, z, s] = [boxes[i], boxes[i + 1], boxes[i + 2], boxes[i + 3]];
    for (let a = 0; a < 3; a++) {
      const b = (a + 1) % 3;
      const c = (a + 2) % 3;
      for (let k = 0; k < 4; k++) {
        const lo = [x, y, z];
        lo[b] += k & 1 ? s : 0;
        lo[c] += k & 2 ? s : 0;
        const hi = lo.slice();
        hi[a] += s;
        const key = `${a}:${lo.map((v) => Math.round(v * 65536)).join(',')}:${Math.round(s * 65536)}`;
        if (seen.has(key)) continue;
        seen.add(key);
        out.push(lo[0] - 0.5, lo[1] - 0.5, lo[2] - 0.5, ...color, hi[0] - 0.5, hi[1] - 0.5, hi[2] - 0.5, ...color);
      }
    }
  }
  return new Float32Array(out);
}

/**
 * Guides through a point (in fractions of the box): a line along each axis from face to face,
 * and a small square where it meets each face.
 */
export function guideLines(p: [number, number, number]): Float32Array<ArrayBuffer> {
  const out: number[] = [];
  const push = (q: number[], col: number[]) => out.push(q[0] - 0.5, q[1] - 0.5, q[2] - 0.5, ...col);
  const h = 0.015;
  for (let a = 0; a < 3; a++) {
    const col = GUIDE_COLORS[a];
    const ends = [0, 1].map((f) => {
      const q = p.slice();
      q[a] = f;
      return q;
    });
    push(ends[0], col);
    push(ends[1], col);
    const b = (a + 1) % 3;
    const c = (a + 2) % 3;
    for (const e of ends) {
      const corner = (i: number) => {
        const q = e.slice();
        q[b] += i === 1 || i === 2 ? h : -h;
        q[c] += i >= 2 ? h : -h;
        return q;
      };
      for (let i = 0; i < 4; i++) {
        push(corner(i), col);
        push(corner((i + 1) % 4), col);
      }
    }
  }
  return new Float32Array(out);
}

export const defaultView = (): ViewState => ({
  mode: 'volume',
  field: 0,
  species: 0,
  log: true,
  lo: 0,
  hi: 1,
  sliceAxis: 2,
  slicePos: 0.5,
  minRho: 0,
  opacity: 100,
  yaw: 0.7,
  pitch: 0.45,
  dist: 2.6,
  tx: 0.5,
  ty: 0.5,
  tz: 0.5,
  zoom: 1,
  cx: 0.5,
  cy: 0.5,
  // (Off: on a 3D mesh the outline of every block hides the gas; the checkbox puts it back.)
  showBlocks: false,
  showCells: false,
  level: 850,
  atHeight: false,
  airVolume: false,
  airHeight: 40,
  arrows: false,
  relief: false,
  night: false,
  fromSpace: false,
  tilt: 0,
  showParticles: true,
  contours: false,
  nContours: 8,
  fog: false,
  surfaceOpacity: 0.5,
  exact: false,
  light: false,
  box: true,
  fieldLines: false,
  fieldLineCount: 160,
  fieldLineFloor: 0.01,
  mirrorImages: true,
  turnWithFrame: false,
  lensed: false,
  sky: 1,
});

/**
 * The rotating frame the volume view may turn with (ViewState.turnWithFrame): its angular
 * velocity (in the box's axes) and the run's time, as whoever draws last set them. Null, or a
 * zero velocity: no turn.
 */
/** The run's time, as last set with it. */
let drawTime = 0;
let frameTurn: { omega: [number, number, number]; t: number } | null = null;
export function setFrameTurn(omega: readonly number[] | null, t: number): void {
  drawTime = t;
  frameTurn = omega && omega.some((w) => w !== 0) ? { omega: [omega[0], omega[1], omega[2]], t } : null;
}
/** The view turns with a frame: it asks to, and the run is in one. */
export const turningWithFrame = (v: { mode: ViewMode; turnWithFrame: boolean }): boolean => v.mode === 'volume' && v.turnWithFrame && frameTurn !== null;

/** v turned by `angle` radians about the unit axis k (Rodrigues). */
function turned(v: number[], k: number[], angle: number): number[] {
  const c = Math.cos(angle), s = Math.sin(angle);
  const kv = k[0] * v[0] + k[1] * v[1] + k[2] * v[2];
  const x = [k[1] * v[2] - k[2] * v[1], k[2] * v[0] - k[0] * v[2], k[0] * v[1] - k[1] * v[0]];
  return [0, 1, 2].map((i) => v[i] * c + x[i] * s + k[i] * kv * (1 - c));
}

/**
 * The mirrored axes the view shows images across: with mirrorImages, when every axis the run
 * uses is mirrored (an octant, or a 2D quadrant), so the whole configuration is a cube again;
 * and always on a rectangular grid (a half or quadrant run, src/domain.ts gridDims), whose
 * computed part is half the box along its mirrored axes, so that with the images the view is
 * the cube of the box (without them the part would be drawn stretched to a cube).
 * The view's box is then the whole configuration, and a fraction f of the computed box is at
 * 0.5 + f / 2 of it; the shaders fold the view's positions back, |2 d - 1|.
 */
export function mirrorShown(cfg: { ndim: 1 | 2 | 3; symmetry?: readonly boolean[]; n?: number; problem?: { mhd?: unknown } }, v: { mirrorImages: boolean }): [boolean, boolean, boolean] {
  const s = cfg.symmetry ?? [];
  const axes = [0, 1, 2].slice(0, cfg.ndim);
  const all = v.mirrorImages && axes.every((a) => s[a]);
  const rect = cfg.n !== undefined && cfg.problem !== undefined && rectangular(cfg as GridShape);
  return [0, 1, 2].map((a) => (all || rect) && !!s[a]) as [boolean, boolean, boolean];
}
/** Bytes of the field passes' View uniform (render/field.wgsl, amr/field.wgsl). */
const VIEW_BYTES = 80;

/**
 * A 1D run with more cells than its map has texels (docs/numerics.md section 30): the window of its
 * grid along x (fractions, as the map's texels take them: r's cell fraction in a curved run) in
 * view, a little wider, for the map to cover alone, so that zoomed in far enough every cell is a
 * texel. Null where the map covers the whole box: a run of other dimensions, one that fits, or
 * a view that sees most of it. `lay` is the slice's layout (camera.wgsl: half the canvas's width
 * and height and the shift of its middle, in units of the slice's width at zoom 1).
 */
export function mapWindow(cfg: SimConfig, v: Pick<ViewState, 'zoom' | 'cx' | 'cy' | 'mirrorImages'>, side: number, lay: { hw: number; hh: number; shift: number }): [number, number] | null {
  if (cfg.ndim !== 1 || cfg.n <= side) return null;
  const xa = v.cx + (lay.shift - lay.hw) / v.zoom;
  const xb = v.cx + (lay.shift + lay.hw) / v.zoom;
  const ya = v.cy - lay.hh / v.zoom;
  const yb = v.cy + lay.hh / v.zoom;
  let lo: number;
  let hi: number;
  const f = sphViewParam(cfg);
  if (f !== 0) {
    // The half-disk (render/slice.wgsl sph_code): r from the middle of the left edge.
    if (xb < 0) return null;
    const rho = (x: number, y: number) => Math.hypot(2 * x, 2 * y - 1);
    const near = rho(Math.min(Math.max(0, xa), xb), Math.min(Math.max(0.5, ya), yb));
    const far = Math.max(rho(xa, ya), rho(xa, yb), rho(xb, ya), rho(xb, yb));
    const g = Math.abs(f);
    const fx = (r: number) => (f < 0 ? Math.log(Math.max(r, 1e-30) / g) / Math.log(1 / g) : (r - g) / (1 - g));
    [lo, hi] = [fx(near), fx(far)];
  } else if (mirrorShown(cfg, v)[0]) {
    // Folded across the mirror plane at the view's middle (mirrorComputed).
    const fold = (d: number) => Math.abs(2 * d - 1);
    [lo, hi] = xa <= 0.5 && xb >= 0.5 ? [0, Math.max(fold(xa), fold(xb))] : [Math.min(fold(xa), fold(xb)), Math.max(fold(xa), fold(xb))];
  } else [lo, hi] = [xa, xb];
  const pad = 0.02 * (hi - lo) + 2 / cfg.n;
  lo = Math.max(0, lo - pad);
  hi = Math.min(1, hi + pad);
  return hi - lo > 0.9 || !(hi > lo) ? null : [lo, hi];
}

/** A fraction of the view's box (mirrorShown) as a fraction of the computed box. */
export const mirrorComputed = (d: number, shown: boolean): number => (shown ? Math.abs(2 * d - 1) : d);

/**
 * An axisymmetric (R, z) run (2D, code x is R from the axis, y is z): its half-plane is a
 * meridian of a body of revolution, which the view can show whole (plans/coordinate-systems-plan.md E7).
 */
export const revolvable = (cfg: { ndim: 1 | 2 | 3; problem: { geometry?: string } }): boolean => cfg.ndim === 2 && cfg.problem.geometry === 'cylindrical';
/**
 * The view ray-marches a volume: a 3D run's volume view, or an (R, z) run's, which revolves the
 * half-plane about the axis (render/volume_uniform.wgsl): the view's box is then the cylinder's
 * bounding cube, 2 R_max across, the run's z the middle half of its height.
 */
export const marchedView = (cfg: { ndim: 1 | 2 | 3; problem: { geometry?: string } }, v: { mode: ViewMode }): boolean =>
  v.mode === 'volume' && (cfg.ndim === 3 || revolvable(cfg));
/** Whether the view can draw the cells' boundaries: a slice (a 1D or 2D run's plane) or a globe (not its air in depth). */
export const cellsDrawable = (cfg: SimConfig, v: ViewState): boolean => !airInDepth(cfg, v) && (globeView(cfg, v) || !(marchedView(cfg, v) || (v.mode === 'projection' && cfg.ndim === 3)));
/**
 * What the shaders outline (camera.wgsl C.r.x): 1 the blocks of an adaptive mesh; and in a slice or on a globe, 2 the
 * cells, with 4 and 8 where the slice's first and second axis have half the cells (a mirrored one, gridDims).
 */
function lineFlags(cfg: SimConfig, v: ViewState): number {
  const blocks = v.showBlocks && cfg.amrLevels > 0 ? 1 : 0;
  if (marchedView(cfg, v)) return blocks;
  if (!cellsDrawable(cfg, v)) return 0;
  const dims = gridDims(cfg);
  const [a, b] = cfg.ndim < 3 || v.sliceAxis === 2 ? [0, 1] : v.sliceAxis === 1 ? [0, 2] : [1, 2];
  const half = (k: number) => k < cfg.ndim && 2 * dims[k] === cfg.n;
  return blocks + (v.showCells ? 2 : 0) + (cfg.problem.globe ? 0 : (half(a) ? 4 : 0) + (half(b) ? 8 : 0));
}
/**
 * About how many pixels wide the largest cells are on the screen (seen from above, on a globe):
 * under 6 or so their boundaries are not drawn (render/cell_lines.wgsl). `span`: the slice's width at
 * zoom 1, `height`: the canvas's, in pixels.
 */
export function cellPixels(cfg: SimConfig, v: ViewState, span: number, height: number): number {
  // (An icosahedron's edge, 1.107 of the radius, holds n cells.)
  if (cfg.problem.globe) {
    // (Where cells crowd around a place: those in the middle of the view.)
    const zoom = cfg.problem.globe.zoom?.(cfg.params) ?? null;
    const [a, b] = [2 * Math.PI * (v.cx - 0.5), Math.PI * (v.cy - 0.5)];
    const on = globeView(cfg, v);
    const eye = cameraFrame({ ...v, tilt: 0 }, 1).fwd.map((c) => -c);
    const cell = 1.107 / cfg.n / zoomAt(zoom, on ? eye : [Math.cos(b) * Math.cos(a), Math.cos(b) * Math.sin(a), Math.sin(b)]);
    return on ? (cell * 0.5 * height) / (2 * cameraFrame(v, 1).tan * Math.max(v.dist - 0.5, 1e-3)) : (cell * span * v.zoom) / (2 * Math.PI);
  }
  return (span * v.zoom * 2 ** cfg.amrLevels) / cfg.n;
}

/** A layer of fluid on a planet (Problem.globe) drawn as a globe (render/globe.wgsl): its volume view. Its other view is the map, flat. */
export const globeView = (cfg: { problem: { globe?: unknown } }, v: { mode: ViewMode }): boolean => !!cfg.problem.globe && v.mode === 'volume';
/** A globe's air in many layers seen in depth (render/air_volume.wgsl). */
export const airInDepth = (cfg: { problem: { globe?: { air?: unknown } } }, v: { mode: ViewMode; airVolume: boolean }): boolean => !!cfg.problem.globe?.air && v.mode === 'volume' && v.airVolume;
/** A planet as it looks from space (render/earth.wgsl), in the place of its colors. */
export const spaceView = (cfg: { problem: { globe?: { space?: unknown } } }, v: { mode: ViewMode; airVolume: boolean; fromSpace: boolean }): boolean => !!cfg.problem.globe?.space && v.mode === 'volume' && v.fromSpace && !v.airVolume;
/**
 * Where the line of sight through a point of the canvas (ux, uy in [-1, 1], y up) meets the globe, as
 * fractions of its map (longitude from -180 degrees, latitude from the south pole); null beside it.
 */
export function globePoint(v: ViewState, aspect: number, ux: number, uy: number): [number, number] | null {
  const f = cameraFrame(v, aspect);
  const d = f.fwd.map((c, i) => c + ux * aspect * f.tan * f.right[i] + uy * f.tan * f.up[i]);
  const l = Math.hypot(d[0], d[1], d[2]);
  const b = f.eye.reduce((s, c, i) => s + (c * d[i]) / l, 0);
  const q = b * b - (f.eye.reduce((s, c) => s + c * c, 0) - 0.25);
  if (q < 0 || b >= 0) return null;
  const t = -b - Math.sqrt(q);
  const p = f.eye.map((c, i) => 2 * (c + (t * d[i]) / l));
  return [Math.min(0.9999999, Math.atan2(p[1], p[0]) / (2 * Math.PI) + 0.5), Math.min(0.9999999, Math.asin(Math.max(-1, Math.min(1, p[2]))) / Math.PI + 0.5)];
}
/**
 * A slice of an (R, z) run shown across the axis (mirrorImages): the whole meridional plane, R
 * from -R_max to R_max, in a square as wide, the run's z the middle half of its height. The
 * side at negative R is the plane's other half (azimuth pi): the components that turn with the
 * azimuth (v_R, v_phi, B_R, B_phi, the vorticity's phi component) are drawn with their sign
 * flipped there, as the Cartesian components in the plane (AXIS_ODD_FIELDS).
 */
export const axisMirrored = (cfg: { ndim: 1 | 2 | 3; problem: { geometry?: string } }, v: { mode: ViewMode; mirrorImages: boolean }): boolean =>
  revolvable(cfg) && v.mirrorImages && !marchedView(cfg, v);
/** The fields that change sign across the axis of an (R, z) run: v_R, v_phi, the vorticity (its phi component), B_R, B_phi. */
export const AXIS_ODD_FIELDS: ReadonlySet<number> = new Set([5, 7, 11, MAGNETIC_FIELDS[0], MAGNETIC_FIELDS[2]]);
/**
 * A point (a, b) of the mirrored slice's square (axisMirrored), in fractions of it, as fractions
 * of the computed half-plane (R, z), and the side of the axis it lies on (-1 at negative R).
 * Null off the grid (above or below the run's z, or outside the square). As render/slice.wgsl
 * cyl_fold() maps a pixel.
 */
export function axisFold(a: number, b: number): { r: number; z: number; side: 1 | -1 } | null {
  const z = 2 * b - 0.5;
  if (!(a >= 0 && a < 1 && z >= 0 && z < 1)) return null;
  return { r: Math.abs(2 * a - 1), z, side: a < 0.5 ? -1 : 1 };
}
/** The inverse: the point of the computed half-plane (r, z), on the side `side` of the axis, as fractions of the mirrored square. */
export const axisUnfold = (r: number, z: number, side: 1 | -1 = 1): [number, number] => [0.5 + (side * r) / 2, (z + 0.5) / 2];
/**
 * A point of the revolved volume's box (marchedView of an (R, z) run), in fractions of it, as
 * fractions of the computed half-plane: R = sqrt(x^2 + y^2) from the box's vertical axis, z the
 * middle half of its height; null outside the cylinder. As render/volume_uniform.wgsl samples.
 */
export function revolvedPoint(p: readonly number[]): { r: number; z: number; phi: number } | null {
  const x = p[0] - 0.5, y = p[1] - 0.5;
  const r = 2 * Math.hypot(x, y);
  const z = 2 * p[2] - 0.5;
  if (!(r < 1 && z >= 0 && z < 1)) return null;
  return { r, z, phi: Math.atan2(y, x) };
}
/** Cam.cy (render/camera.wgsl): the (R, z) view, 1 mirrored slice and 2 revolved volume (0 neither), and 1 for a field odd across the axis. */
function cylCam(cfg: SimConfig, v: ViewState): [number, number, number, number] {
  if (cfg.problem.globe) return [3, 0, 0, 0];
  const kind = revolvable(cfg) ? (marchedView(cfg, v) ? 2 : axisMirrored(cfg, v) ? 1 : 0) : 0;
  return [kind, kind && AXIS_ODD_FIELDS.has(v.field) ? 1 : 0, 0, 0];
}

/**
 * The hole a lensed volume view bends its rays about (ViewState.lensed; Cam.gh, Cam.gl): its
 * place in the view's box ([-0.5, 0.5]^3) and its mass and spin in the box's units, or null
 * where the view cannot be lensed: no fixed Kerr metric in closed form (a stored or evolving
 * metric: plans/lensed-view.md stages 3 and 4), a view that is not ray-marched, or a view's box
 * that is not a cube of the run's lengths.
 */
export function lensOf(cfg: SimConfig, v: Pick<ViewState, 'mode' | 'mirrorImages'>): { center: [number, number, number]; mass: number; spin: number } | null {
  if (!marchedView(cfg, v)) return null;
  const m = metricOf(cfg);
  if (!m || m.stored || !(m.mass > 0)) return null;
  // An (R, z) run revolved: the view's box is 2 R_max across, the axis through its middle, the
  // hole on it at its z (the run's second coordinate).
  if (revolvable(cfg)) {
    const side = 2 * cfg.problem.box;
    return { center: [0, 0, m.pos[1] / side], mass: m.mass / side, spin: m.spin / side };
  }
  // Along a mirrored axis shown with its image the view's box is twice the computed part, the
  // mirror plane (the origin) at its middle.
  const mir = mirrorShown(cfg, v);
  const lo = domainLo(cfg);
  const sides = [0, 1, 2].map((a) => (mir[a] ? 2 : 1) * domainSide(cfg, a));
  if (Math.abs(sides[1] - sides[0]) > 1e-9 * sides[0] || Math.abs(sides[2] - sides[0]) > 1e-9 * sides[0]) return null;
  const side = sides[0];
  const center = [0, 1, 2].map((a) => (mir[a] ? m.pos[a] / side : (m.pos[a] - lo[a]) / side - 0.5)) as [number, number, number];
  return { center, mass: m.mass / side, spin: m.spin / side };
}

/**
 * How a lensed volume view (ViewState.lensed) gets light's paths in a run: 'kerr', the closed
 * form about the run's fixed hole (lensOf; render/rays_kerr.wgsl); 'box', through a metric
 * that is stored or evolves, resampled over the view's box (render/lens_box.ts,
 * render/rays_box.wgsl); or null where the view cannot be lensed.
 */
export function lensKind(cfg: SimConfig, v: Pick<ViewState, 'mode' | 'mirrorImages'>): 'kerr' | 'box' | null {
  if (!marchedView(cfg, v)) return null;
  if (lensOf(cfg, v)) return 'kerr';
  // A cube: the whole of a run, or the octant of a uniform grid above three planes of symmetry
  // with its images shown (the box is then the whole configuration).
  if (cfg.ndim !== 3) return null;
  const side = domainSide(cfg, 0);
  if (Math.abs(domainSide(cfg, 1) - side) > 1e-9 * side || Math.abs(domainSide(cfg, 2) - side) > 1e-9 * side) return null;
  if (cfg.spacetime) return 'box';
  if (!metricOf(cfg)?.stored) return null;
  // (An adaptive mesh's is lensed where a metric evolves beside the gas, on blocks of its own.)
  if (cfg.amrLevels > 0 && !cfg.metric?.together) return null;
  const sym = cfg.symmetry ?? [false, false, false];
  if (!sym.some((s) => s)) return 'box';
  return cfg.amrLevels === 0 && sym.every((s) => s) && mirrorShown(cfg, v).every((m) => m) ? 'box' : null;
}

/**
 * The color scale as the shaders take it: logarithmic or not (a field of either sign is always
 * shown on a linear scale), and its ends, in log10 when logarithmic.
 */
export function colorScale(v: ViewState): { log: boolean; lo: number; hi: number } {
  const log = v.log && !LINEAR_FIELDS.has(v.field);
  const tiny = 1e-30;
  return { log, lo: log ? Math.log10(Math.max(v.lo, tiny)) : v.lo, hi: log ? Math.log10(Math.max(v.hi, tiny)) : v.hi };
}

/**
 * The range of |field|, in log10, that the contour levels divide evenly: the displayed range
 * when it is positive, else (a range reaching zero or below) the four decades under its largest
 * magnitude.
 */
export function contourRange(lo: number, hi: number): [number, number] {
  const top = Math.max(Math.abs(lo), Math.abs(hi), 1e-30);
  const bottom = lo > 0 ? Math.min(lo, hi) : top * 1e-4;
  return [Math.log10(bottom), Math.log10(lo > 0 ? Math.max(lo, hi) : top)];
}

/** The orbit camera: around its target, the box center unless panned (the box is [-0.5, 0.5]^3), z up. */
export function cameraFrame(v: ViewState, aspect: number) {
  const cp = Math.cos(v.pitch);
  const out = [cp * Math.cos(v.yaw), cp * Math.sin(v.yaw), Math.sin(v.pitch)];
  const target = [v.tx - 0.5, v.ty - 0.5, v.tz - 0.5];
  const eye = out.map((c, i) => target[i] + v.dist * c);
  const fwd = out.map((c) => -c);
  const right = [fwd[1], -fwd[0], 0];
  const rl = Math.hypot(right[0], right[1]) || 1;
  right[0] /= rl;
  right[1] /= rl;
  const up = [
    right[1] * fwd[2] - right[2] * fwd[1],
    right[2] * fwd[0] - right[0] * fwd[2],
    right[0] * fwd[1] - right[1] * fwd[0],
  ];
  // Leaning over a globe: about the place on it that the camera looked straight down on, as far from it as before.
  if (v.tilt) {
    const [c, s] = [Math.cos(v.tilt), Math.sin(v.tilt)];
    const far = v.dist - 0.5;
    for (let i = 0; i < 3; i++) {
      const [o, u] = [out[i], up[i]];
      eye[i] = target[i] + 0.5 * o + far * (c * o - s * u);
      fwd[i] = s * u - c * o;
      up[i] = c * u + s * o;
    }
  }
  // The field of view applies to the shorter side, so the box always fits.
  const tan = Math.tan(0.35) / Math.min(aspect, 1);
  // Turning with a rotating frame: the frame has turned by Omega t since t = 0, about its axis
  // through the box's center; a camera at rest is, in the frame's axes, turned back by as much.
  if (frameTurn && turningWithFrame(v)) {
    const w = frameTurn.omega;
    const wl = Math.hypot(w[0], w[1], w[2]);
    const k = w.map((c) => c / wl);
    const a = -wl * frameTurn.t;
    return { eye: turned(eye, k, a), fwd: turned(fwd, k, a), right: turned(right, k, a), up: turned(up, k, a), tan };
  }
  return { eye, fwd, right, up, tan };
}

/** What the profile pass samples: a field (and for a mass fraction, its species), or its projection along an axis. */
export interface ProfileFieldOptions {
  field: number;
  species?: number;
  projection?: number | null;
}
/** What it reads: each point's value, the refinement level of its cell, and whether it is solid. */
export interface ProfileValues {
  values: Float32Array;
  levels: Float32Array;
  solid: Uint8Array;
}

/** The most of a run's own particles drawn as round points: beyond it they are starlight, a pixel each (particleView). */
const PARTICLES_DRAWN = 250_000;
/** Slots past the count last read that are drawn too: the particles made since (8192 stars a step at most). */
const PARTICLE_MARGIN = 65_536;

export class Renderer {
  private device: GPUDevice;
  private ctx: GPUCanvasContext;
  private format: GPUTextureFormat;
  private cam: GPUBuffer;
  private viewBuf: GPUBuffer;
  private noSpecies?: GPUTexture;
  /** Volume view: the least density drawn (0 draws all the gas). */
  densityCut = 0;
  /**
   * Slice view at zoom 1, in CSS pixels: the width of the slice, and how far its middle sits
   * left of the canvas's middle. Unset, it is centered with a small margin.
   */
  slice: { span: number; shift: number } | null = null;
  private tf: GPUTexture;
  private sampler: GPUSampler;
  private pSlice!: GPURenderPipeline;
  private gSlice?: GPUBindGroup;
  /** What the slice binds for a globe's lookup (sphere/sphere_run.ts FIND_BYTES) when the run is not on one. */
  private noFind?: GPUBuffer;
  /** The globe's own pipeline (globeView), compiled with the first such run, and its bindings to the run's map. */
  private pGlobe?: GPURenderPipeline;
  private gGlobe?: GPUBindGroup;
  /** The view from space: its pipeline and textures, made when it is first shown. */
  private pSpace?: GPURenderPipeline;
  private spaceComing: Promise<void> | null = null;
  private earth?: EarthGround;
  private gSpace: { group: GPUBindGroup; sim: Simulation; version: number; clouds: unknown } | null = null;
  private spaceSampler?: GPUSampler;
  /** Told once when the view from space could not be made. */
  onSpaceError?: (e: unknown) => void;
  private noMap?: GPUTexture;
  private noWind?: GPUTexture;
  /** The same, of its air in depth (airInDepth): the bindings are made when it is first drawn, as its texture is. */
  private pAir?: GPURenderPipeline;
  private gAir?: GPUBindGroup;
  private airSampler?: GPUSampler;
  /** The run attached has air to see in depth. */
  private airy = false;
  /**
   * Slice and projection views: the 2D map they draw, one texel per cell of the finest level
   * (render/project.wgsl), and the passes that fill it.
   */
  private map?: GPUTexture;
  private pPlane?: GPUComputePipeline;
  private gPlane: GPUBindGroup[] = [];
  private pProject?: GPUComputePipeline;
  private gProject: GPUBindGroup[] = [];
  /** Volume view's lines: the block outline, behind the tubes in front of it; the guides, over everything. */
  private pLines!: GPURenderPipeline;
  private gLines!: GPUBindGroup;
  private pGuides!: GPURenderPipeline;
  private gGuides!: GPUBindGroup;
  /** Light particles (render/particles.wgsl): the volume view's pipeline (with the tubes' depth) and the maps', their uniform, and their bind groups for the particles last drawn. */
  private pParticles!: GPURenderPipeline;
  private pParticlesDepth!: GPURenderPipeline;
  /** Starlight (render/particles.wgsl pt_vs, light_fs): the points into the light buffer, and the buffer over the frame. */
  private pStarPoints!: GPURenderPipeline;
  private pStarlight!: GPURenderPipeline;
  private pStarlightDepth!: GPURenderPipeline;
  private starTex?: GPUTexture;
  private gStar?: { set: ParticleSet; tex: GPUTexture; points: GPUBindGroup; flat: GPUBindGroup; depth: GPUBindGroup };
  private partView: GPUBuffer;
  private gParticles: { set: object; flat: GPUBindGroup; depth: GPUBindGroup } | null = null;
  private lineBuf: GPUBuffer | null = null;
  /** Block outline last uploaded: the simulation and the version of its mesh. */
  private blocksOf: { sim: Simulation; version: number; count: number } | null = null;
  /** The contour drawn highlighted (its level, counted from 1), or 0 for none. */
  hoverLevel = 0;
  /** Where the guides through a tool cross (in fractions of the box), or null for none. */
  guides: [number, number, number] | null = null;
  /** Volume view: the ball of the tool in hand (center in fractions of the box, radius as a share of it), with the contour levels drawn on its surface; null for none. */
  ball: { pos: [number, number, number]; radius: number } | null = null;
  /**
   * Volume view: the path of a point mass being placed (gravity/preview.ts), drawn as a tube
   * with an arrowhead among the gas, and where the run's other masses go meanwhile, as
   * thinner, dimmer tubes. `points`, and each of `others`: xyz each, relative to the box
   * center, in a box of side `box`; `version` changes whenever they do. Null for none.
   */
  orbit: { points: Float32Array; others: Float32Array[]; box: number; version: number } | null = null;
  private pathTube: PathTube;
  private gVolume?: GPUBindGroup;
  /** The volume view's resources but the field lines' tubes, its pipeline, and its bind group with the tubes as of FieldLines.version. */
  private volumeRes: Record<number, GPUBuffer | GPUTextureView | GPUSampler> = {};
  private volumePipe?: GPURenderPipeline;
  private gVolumeTubes: { version: number; group: GPUBindGroup } | null = null;
  /** No tubes: one texel at distance 0. */
  private noTube: GPUTexture;
  readonly fieldLines: FieldLines;
  private vol?: GPUTexture;
  /**
   * A 3D adaptive mesh's volume view ray-marches its leaf blocks at their own resolution
   * (render/volume_atlas.wgsl): the display pass's `atlas` entry fills the display atlas, and
   * the uniform display volume above is a 1-texel stand-in. Null on other grids.
   */
  private atlas: { sim: Simulation; tex: GPUTexture; info: DisplayAtlas } | null = null;
  private atlasUni: GPUBuffer;
  private pPickAtlas!: GPUComputePipeline;
  private pAtlas?: GPUComputePipeline;
  private gAtlas: GPUBindGroup[] = [];
  private pField?: GPUComputePipeline;
  private gField: GPUBindGroup[] = [];
  private dims: number[] = [0, 0, 0];
  private pPick!: GPUComputePipeline;
  private gPick?: GPUBindGroup;
  private pickIn: GPUBuffer;
  private pickOut: GPUBuffer;
  /** Range of the field last drawn (render/field_value.wgsl), and its readback. */
  private rangeBuf: GPUBuffer;
  private rangeStage: GPUBuffer;
  private rangeCopied: string | null = null;
  private rangeBusy = false;
  private rangeRead: Promise<void> = Promise.resolve();
  /**
   * The range of the field drawn in a recent frame: its least and greatest values and its
   * smallest positive value (null if none), for what it was drawn for (rangeKey()).
   */
  range: { key: string; lo: number; hi: number; pos: number | null; hist: Uint32Array } | null = null;

  constructor(
    gpu: Gpu,
    private canvas: HTMLCanvasElement,
  ) {
    this.device = gpu.device;
    this.ctx = canvas.getContext('webgpu')!;
    this.format = navigator.gpu.getPreferredCanvasFormat();
    this.ctx.configure({ device: this.device, format: this.format, alphaMode: 'opaque' });
    this.cam = this.device.createBuffer({ size: 256, usage: GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST });
    this.viewBuf = this.device.createBuffer({ size: VIEW_BYTES, usage: GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST });
    this.tf = this.device.createTexture({
      size: [256, 1],
      format: 'rgba8unorm',
      usage: GPUTextureUsage.TEXTURE_BINDING | GPUTextureUsage.COPY_DST,
    });
    this.sampler = this.device.createSampler({ magFilter: 'linear', minFilter: 'linear' });
    this.pickIn = this.device.createBuffer({ size: 16, usage: GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST });
    this.pickOut = this.device.createBuffer({ size: 16, usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_SRC });
    this.rangeBuf = this.device.createBuffer({ size: RANGE_WORDS * 4, usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_SRC | GPUBufferUsage.COPY_DST });
    this.rangeStage = this.device.createBuffer({ size: RANGE_WORDS * 4, usage: GPUBufferUsage.COPY_DST | GPUBufferUsage.MAP_READ });
    this.atlasUni = this.device.createBuffer({ size: 32, usage: GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST });
    this.partView = this.device.createBuffer({ size: 80, usage: GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST });
    this.noTube = this.device.createTexture({ label: 'no tubes', size: [1, 1], format: 'rgba16float', usage: GPUTextureUsage.TEXTURE_BINDING });
    this.fieldLines = new FieldLines(this.device, this.format);
    this.pathTube = new PathTube(this.device);
  }

  /** A full-screen pass (entry points vs and fs), with the tubes' depth attached if `withDepth`. */
  private fullScreen(file: string, slots = {}, withDepth = false) {
    const module = this.device.createShaderModule({ code: assemble(file, slots), label: file });
    return this.device.createRenderPipelineAsync({
      label: file,
      layout: 'auto',
      vertex: { module, entryPoint: 'vs' },
      fragment: { module, entryPoint: 'fs', targets: [{ format: this.format }] },
      primitive: { topology: 'triangle-list' },
      ...(withDepth ? { depthStencil: tubeDepth('always') } : {}),
    });
  }

  /** The volume view's ray-marchers, by whether they march a 3D adaptive mesh's atlas and whether their rays are light's paths. */
  private volumePipes = new Map<string, Promise<GPURenderPipeline>>();

  /**
   * The volume view's ray-marcher for a uniform grid or (`atlas`) a 3D adaptive mesh, compiled
   * the first time a run of that kind asks for it: the slowest of the display's shaders (cold,
   * 0.5 s for the grid's and 1.2 s for the atlas's), which a 2D run never draws. Asked for at the
   * start of a load, it compiles alongside the run's own pipelines.
   */
  volumePipeline(atlas: boolean, lensed: false | 'kerr' | 'box' = false): Promise<GPURenderPipeline> {
    const key = `${atlas}|${lensed}`;
    let p = this.volumePipes.get(key);
    if (!p) {
      p = this.fullScreen('render/raymarch.wgsl', { ...(atlas ? { volume: 'render/volume_atlas.wgsl' } : {}), ...(lensed ? { rays: `render/rays_${lensed}.wgsl` } : {}) }, true);
      this.volumePipes.set(key, p);
      p.catch(() => this.volumePipes.delete(key));
    }
    countCompile(p);
    return p;
  }

  /** The lensed ray-marcher bound to the volume view's resources (ViewState.lensed), once it is compiled. */
  private lens: { res: Renderer['volumeRes']; kind: string; box: LensBox | null; spans: GPUTexture | null; pipe: GPURenderPipeline; group: GPUBindGroup } | null = null;
  /** The metric of a run whose metric is stored or evolves, for the lensed view's rays. */
  private lensBox: LensBox | null = null;
  private lensVersion = 0;
  /**
   * The lens box filled from `sim`'s metric as it is now, or null where it has none or while
   * the passes that fill it compile (the frame is then owed again).
   */
  private lensBoxOf(sim: Simulation, v: ViewState): LensBox | null {
    const src = sim.lensSource?.();
    if (!src) return null;
    const mirrored = !!src.stored && mirrorShown(sim.cfg, v).every((m) => m);
    const { stride, n } = src.stored ? lensStride(src.stored.dims[0], mirrored) : { stride: 1, n: LENS_MAX };
    const holes = !!src.fill && !!src.holes?.length;
    if (this.lensBox?.n !== n || this.lensBox.stride !== stride || this.lensBox.mirrored !== mirrored || this.lensBox.holes !== holes) {
      this.lensBox?.destroy();
      this.lensBox = new LensBox(this.device, n, stride, mirrored, holes);
    }
    this.lensVersion = src.version;
    return this.lensBox.fill(sim, src) ? this.lensBox : null;
  }
  private lensWait: Promise<void> | null = null;
  /**
   * The lensed volume view's pipeline and bind group (no tubes: they are not drawn bent), or
   * null while it compiles, which the first lensed frame of a kind of run starts: until then
   * the straight picture is drawn, and the frame after it is ready is drawn anew.
   */
  /**
   * The metric's blocks for a lensed march to outline (render/rays_box.wgsl MSPAN): the grid
   * of Simulation.blockBoxes' `metric`, or one cell of 0 (none).
   */
  private metricSpans: { tex: GPUTexture; sim: Simulation | null; version: number } | null = null;
  private metricSpansOf(sim: Simulation): GPUTexture {
    const mesh = sim.blockBoxes?.();
    const m = mesh?.metric ?? null;
    const version = mesh?.version ?? -1;
    const have = this.metricSpans;
    if (have && have.sim === sim && have.version === version) return have.tex;
    const n = m?.n ?? [1, 1, 1];
    let tex = have?.tex;
    if (!tex || tex.width !== n[0] || tex.height !== n[1] || tex.depthOrArrayLayers !== n[2]) {
      // (The old one may be bound in a frame not yet drawn: destroyed once that has gone.)
      const old = tex;
      if (old) this.device.queue.onSubmittedWorkDone().then(() => old.destroy());
      tex = this.device.createTexture({ label: 'metric blocks', size: n, dimension: '3d', format: 'r8uint', usage: GPUTextureUsage.TEXTURE_BINDING | GPUTextureUsage.COPY_DST });
    }
    this.device.queue.writeTexture({ texture: tex }, m?.spans ?? new Uint8Array(1), { bytesPerRow: n[0], rowsPerImage: n[1] }, n);
    this.metricSpans = { tex, sim, version };
    return tex;
  }

  private lensVolume(kind: 'kerr' | 'box', box: LensBox | null = null, spans: GPUTexture | null = null): { pipe: GPURenderPipeline; group: GPUBindGroup } | null {
    if (this.lens?.res === this.volumeRes && this.lens.kind === kind && this.lens.box === box && this.lens.spans === spans) return this.lens;
    if (!this.lensWait) {
      const res = this.volumeRes;
      this.lensWait = this.volumePipeline(this.atlas !== null, kind)
        .then((pipe) => {
          if (res !== this.volumeRes) return;
          const none = this.noTube.createView();
          this.lens = { res, kind, box, spans, pipe, group: bindGroup(this.device, pipe, box ? { ...res, 9: none, 10: none, 11: box.texture.createView(), 12: box.fine.createView(), 13: box.fineAt, 14: spans!.createView() } : { ...res, 9: none, 10: none }) };
        })
        .catch((e) => console.warn('lensed view:', e))
        .finally(() => {
          this.lensWait = null;
          this.stale = true;
        });
    }
    return null;
  }

  /**
   * What a run of `cfg` draws with, asked for before it is built so that it compiles alongside
   * the run's own pipelines and `attach` finds it ready: its field passes and, in 3D, its
   * ray-marcher.
   */
  prefetch(fieldShader: string, cfg: SimConfig) {
    const atlas = cfg.amrLevels > 0 && cfg.ndim === 3;
    this.fieldPipelines(fieldShader, cfg, atlas).catch(() => {});
    if (cfg.ndim === 3 || revolvable(cfg)) this.volumePipeline(atlas).catch(() => {});
    if (cfg.problem.globe) this.planetPipelines(!!cfg.problem.globe.air).catch(() => {});
  }

  /** What draws a planet: its globe, and its air in depth where it has any. */
  private planetPipelines(air: boolean) {
    this.globeReady ??= this.fullScreen('render/globe.wgsl');
    if (air) this.airReady ??= this.fullScreen('render/air_volume.wgsl');
    return Promise.all([this.globeReady, air ? this.airReady : undefined]);
  }
  private globeReady?: Promise<GPURenderPipeline>;
  private airReady?: Promise<GPURenderPipeline>;

  /** Start compiling what draws any run; `attach` waits for it, so a run's own pipelines need not. */
  init() {
    this.inited = this.compileCommon();
    this.inited.catch(() => {}); // reported by attach
  }
  private inited?: Promise<void>;

  private async compileCommon() {
    const atlas = { volume: 'render/volume_atlas.wgsl' };
    const depth = tubeDepth;
    const lines = this.device.createShaderModule({ code: assemble('render/lines.wgsl'), label: 'lines' });
    const linePipe = (label: string, compare: GPUCompareFunction) =>
      this.device.createRenderPipelineAsync({
        label,
        layout: 'auto',
        depthStencil: depth(compare),
        vertex: {
          module: lines,
          entryPoint: 'line_vs',
          buffers: [{
            arrayStride: LINE_FLOATS * 4,
            attributes: [{ shaderLocation: 0, offset: 0, format: 'float32x3' }, { shaderLocation: 1, offset: 12, format: 'float32x4' }],
          }],
        },
        fragment: {
          module: lines,
          entryPoint: 'line_fs',
          targets: [{
            format: this.format,
            blend: {
              color: { srcFactor: 'src-alpha', dstFactor: 'one-minus-src-alpha', operation: 'add' },
              alpha: { srcFactor: 'one', dstFactor: 'one-minus-src-alpha', operation: 'add' },
            },
          }],
        },
        primitive: { topology: 'line-list' },
      });
    const parts = this.device.createShaderModule({ code: assemble('render/particles.wgsl'), label: 'particles' });
    const partPipe = (label: string, withDepth: boolean) =>
      this.device.createRenderPipelineAsync({
        label,
        layout: 'auto',
        ...(withDepth ? { depthStencil: depth('less-equal') } : {}),
        vertex: { module: parts, entryPoint: 'part_vs' },
        fragment: {
          module: parts,
          entryPoint: withDepth ? 'part_fs_depth' : 'part_fs',
          // Added to what is there: a dense cluster glows.
          targets: [{ format: this.format, blend: { color: { srcFactor: 'one', dstFactor: 'one', operation: 'add' }, alpha: { srcFactor: 'one', dstFactor: 'one', operation: 'add' } } }],
        },
        primitive: { topology: 'triangle-list' },
      });
    // Starlight (a large set): each particle a pixel added into a float buffer, then that buffer
    // laid over the frame (with the volume view's depth attachment, which it ignores).
    const lightPipe = (withDepth: boolean) =>
      this.device.createRenderPipelineAsync({
        label: withDepth ? 'starlight (volume)' : 'starlight',
        layout: 'auto',
        ...(withDepth ? { depthStencil: depth('always') } : {}),
        vertex: { module: parts, entryPoint: 'vs' },
        fragment: { module: parts, entryPoint: 'light_fs', targets: [{ format: this.format, blend: { color: { srcFactor: 'one', dstFactor: 'one', operation: 'add' }, alpha: { srcFactor: 'one', dstFactor: 'one', operation: 'add' } } }] },
        primitive: { topology: 'triangle-list' },
      });
    [this.pParticles, this.pParticlesDepth, this.pStarPoints, this.pStarlight, this.pStarlightDepth] = await Promise.all([
      partPipe('particles', false),
      partPipe('particles (volume)', true),
      this.device.createRenderPipelineAsync({
        label: 'starlight points',
        layout: 'auto',
        vertex: { module: parts, entryPoint: 'pt_vs' },
        fragment: { module: parts, entryPoint: 'pt_fs', targets: [{ format: 'r16float', blend: { color: { srcFactor: 'one', dstFactor: 'one', operation: 'add' }, alpha: { srcFactor: 'one', dstFactor: 'one', operation: 'add' } } }] },
        primitive: { topology: 'point-list' },
      }),
      lightPipe(false),
      lightPipe(true),
    ]);
    // (The volume view's ray-marchers are compiled when a 3D run asks for one: volumePipeline.)
    [this.pSlice, this.pPick, this.pPickAtlas, this.pLines, this.pGuides] = await Promise.all([
      this.fullScreen('render/slice.wgsl'),
      computePipeline(this.device, assemble('render/pick.wgsl'), 'pick'),
      computePipeline(this.device, assemble('render/pick.wgsl', atlas), 'pick (adaptive mesh)'),
      linePipe('block outline', 'less-equal'),
      linePipe('tool guides', 'always'),
    ]);
    this.gLines = bindGroup(this.device, this.pLines, { 0: this.cam });
    this.gGuides = bindGroup(this.device, this.pGuides, { 0: this.cam });
    await Promise.all([this.fieldLines.init(), this.pathTube.init(this.cam)]);
  }

  /** The volume view's hue (render/raymarch.wgsl HUE): the run's, or a placeholder. */
  private hueOf(sim: Simulation): GPUTextureView {
    this.noHue ??= this.device.createTexture({ label: 'no hue', size: [1, 1, 1], dimension: '3d', format: 'rgba16float', usage: GPUTextureUsage.TEXTURE_BINDING });
    return (sim.hue ?? this.noHue).createView();
  }
  private noHue?: GPUTexture;

  /** Bind the volume view: its pipeline and resources, without tubes (9, 10) and with the field lines' when drawn. */
  private setVolume(pipe: GPURenderPipeline, res: Record<number, GPUBuffer | GPUTextureView | GPUSampler>) {
    this.volumePipe = pipe;
    this.volumeRes = res;
    const none = this.noTube.createView();
    this.gVolume = bindGroup(this.device, pipe, { ...res, 9: none, 10: none });
    this.gVolumeTubes = null;
  }

  /** The volume view's bind group with this frame's tubes. */
  private volumeWithTubes(): GPUBindGroup {
    const t = this.fieldLines.tubeViews!;
    const version = this.fieldLines.version;
    if (this.gVolumeTubes?.version !== version) {
      const group = bindGroup(this.device, this.volumePipe!, { ...this.volumeRes, 9: t.color.createView(), 10: t.dist.createView() });
      this.gVolumeTubes = { version, group };
    }
    return this.gVolumeTubes.group;
  }

  /** Draw again on the next frame though no input changed (a view that holds one field baked anew), field lines seeded anew. */
  invalidate() {
    this.stale = true;
    this.fieldLines.reseed();
  }

  setTransfer(rgba: Uint8Array<ArrayBuffer>) {
    this.device.queue.writeTexture({ texture: this.tf }, rgba, { bytesPerRow: 1024 }, [256, 1]);
    this.stale = true;
  }

  /**
   * The passes that turn a run's state into what is shown: compiled once per shader and
   * settings (gpu/device.ts), so asking for them before the run is built has them compiling
   * alongside its own pipelines, and `attach` then finds them ready.
   */
  private fieldPipelines(fieldShader: string, cfg: SimConfig, atlas: boolean) {
    const d = this.device;
    const { code, k } = this.fieldCode(fieldShader, cfg);
    return Promise.all([
      computePipeline(d, code, 'field', k),
      computePipeline(d, code, 'slice', k, 'slice'),
      computePipeline(d, code, 'projection', k, 'project'),
      atlas ? computePipeline(d, code, 'display atlas', k, 'atlas') : Promise.resolve(undefined),
    ]);
  }

  /** The field passes' code for a run, and their constants: a view that holds one field reads it in place of the state (amr/field.wgsl BAKED). */
  private fieldCode(fieldShader: string, cfg: SimConfig): { code: string; k?: Record<string, number> } {
    const code = assemble(fieldShader, { eos: hydroSlots(cfg).eos, cooling: COOLING_MODULES[cfg.cooling], diffusion: hydroSlots(cfg).diffusion, comp: hydroSlots(cfg).comp, opacity: hydroSlots(cfg).opacity, refdev: hydroSlots(cfg).refdev, relativity: hydroSlots(cfg).relativity });
    return { code, k: cfg.viewBaked ? { BAKED: 1 } : undefined };
  }

  /** Attach to a simulation (new grid, or a rebuilt equation of state). */
  async attach(sim: Simulation) {
    await this.inited;
    const d = this.device;
    const dims = sim.displayDims;
    const info = sim.displayAtlas?.() ?? null;
    // On a 3D adaptive mesh the uniform volume is only a stand-in (see `atlas`).
    const volDims = info ? [1, 1, 1] : dims;
    const have = this.vol ? [this.vol.width, this.vol.height, this.vol.depthOrArrayLayers] : null;
    if (!have || volDims.some((v, i) => v !== have[i])) {
      this.vol?.destroy();
      this.vol = d.createTexture({
        label: 'display volume',
        size: volDims,
        dimension: '3d',
        format: 'rgba16float',
        usage: GPUTextureUsage.STORAGE_BINDING | GPUTextureUsage.TEXTURE_BINDING,
      });
    }
    this.dims = dims.slice();
    // A 2D run has nothing to ray-march (encode) but an (R, z) run, revolved: no volume view to bind.
    const marched = dims[2] > 1 || revolvable(sim.cfg);
    const volumePipe = marched ? this.volumePipeline(!!info) : null;
    let volumeRes: Record<number, GPUBuffer | GPUTextureView | GPUSampler> = {};
    if (info) {
      if (!this.atlas || this.atlas.tex.width !== info.side) {
        this.atlas?.tex.destroy();
        const tex = d.createTexture({
          label: 'display atlas',
          size: [info.side, info.side, info.side],
          dimension: '3d',
          format: 'rgba16float',
          usage: GPUTextureUsage.STORAGE_BINDING | GPUTextureUsage.TEXTURE_BINDING,
        });
        this.atlas = { sim, tex, info };
      }
      this.atlas = { ...this.atlas, sim, info };
      const a = new ArrayBuffer(32);
      new Uint32Array(a, 0, 4).set([info.slotsPerSide, info.roots, info.levels, info.halved ?? 0]);
      new Float32Array(a, 16, 4).set([info.side, info.side, info.side, 0]);
      d.queue.writeBuffer(this.atlasUni, 0, a);
      const bt = sim.fieldResources(0, 0)[30] as GPUBuffer;
      const res = { 0: this.cam, 1: this.atlas.tex.createView(), 2: this.tf.createView(), 3: this.sampler, 7: info.idx.createView(), 8: this.atlasUni, 30: bt };
      volumeRes = { ...res, 20: this.hueOf(sim) };
      this.gPick = bindGroup(d, this.pPickAtlas, { ...res, 4: this.pickIn, 5: this.pickOut });
    } else {
      this.atlas?.tex.destroy();
      this.atlas = null;
      const res = { 0: this.cam, 1: this.vol!.createView(), 2: this.tf.createView(), 3: this.sampler };
      volumeRes = { ...res, 20: this.hueOf(sim) };
      this.gPick = bindGroup(d, this.pPick, { ...res, 4: this.pickIn, 5: this.pickOut });
    }
    // The slice's and the projection's map: one texel per cell of the finest level, on either
    // kind of grid, whatever the display volume is capped at.
    // A 1D run's map is one texel tall: the slice shader repeats it across the axis the run does
    // not resolve (docs/numerics.md section 30).
    const side = Math.min(sim.n, d.limits.maxTextureDimension2D);
    const tall = sim.cfg.ndim === 1 ? 1 : side;
    if (!this.map || this.map.width !== side || this.map.height !== tall) {
      this.map?.destroy();
      this.map = d.createTexture({
        label: 'slice and projection map',
        size: [side, tall],
        format: 'rgba16float',
        usage: GPUTextureUsage.STORAGE_BINDING | GPUTextureUsage.TEXTURE_BINDING | GPUTextureUsage.COPY_SRC,
      });
    }
    this.noFind ??= d.createBuffer({ label: 'no globe', size: 16 * 62, usage: GPUBufferUsage.UNIFORM });
    this.noMap ??= d.createTexture({ label: 'no ground', size: [1, 1], format: 'r32float', usage: GPUTextureUsage.TEXTURE_BINDING });
    this.noWind ??= d.createTexture({ label: 'no wind', size: [1, 1, 1], dimension: '3d', format: 'rgba32float', usage: GPUTextureUsage.TEXTURE_BINDING });
    const look = { 6: (sim.globeLook?.wind ?? this.noWind).createView(), 7: (sim.globeLook?.ground ?? this.noMap).createView() };
    this.gSlice = bindGroup(d, this.pSlice, { 0: this.cam, 2: this.tf.createView(), 3: this.sampler, 4: this.map.createView(), 5: sim.globeFind ?? this.noFind, ...look });
    const [fieldPipes, pipe, [globe, airPipe]] = await Promise.all([this.fieldPipelines(sim.fieldShader, sim.cfg, !!info), volumePipe, sim.globeFind ? this.planetPipelines(!!sim.airVolume) : []]);
    if (airPipe) this.pAir = airPipe;
    this.gAir = undefined;
    this.airy = !!sim.airVolume;
    if (globe) this.pGlobe = globe;
    this.gGlobe = globe && sim.globeFind ? bindGroup(d, globe, { 0: this.cam, 2: this.tf.createView(), 3: this.sampler, 4: this.map.createView(), 5: sim.globeFind, ...look }) : undefined;
    [this.pField, this.pPlane, this.pProject, this.pAtlas] = fieldPipes;
    if (pipe) this.setVolume(pipe, volumeRes);
    else {
      this.volumePipe = undefined;
      this.gVolume = undefined;
      this.gVolumeTubes = null;
    }
    // One per parity of the state, of the species and of the radiation (a run without species
    // binds a stand-in).
    this.noSpecies ??= d.createTexture({ label: 'no species', size: [1, 1, 1], dimension: '3d', format: 'rgba32float', usage: GPUTextureUsage.TEXTURE_BINDING });
    const common = (k: number) => ({ 0: sim.paramBuffer, 1: this.viewBuf, 9: this.noSpecies!.createView(), ...sim.fieldResources((k >> 1) & 1, k & 1, k >> 2) });
    const all8 = [0, 1, 2, 3, 4, 5, 6, 7];
    this.gField = all8.map((k) => bindGroup(d, this.pField!, { ...common(k), 4: this.vol!.createView(), 8: this.rangeBuf }));
    // The slice pass records no range: the display pass does, over the whole box.
    this.gPlane = all8.map((k) => bindGroup(d, this.pPlane!, { ...common(k), 11: this.map!.createView() }));
    this.gProject = all8.map((k) => bindGroup(d, this.pProject!, { ...common(k), 8: this.rangeBuf, 11: this.map!.createView() }));
    this.gAtlas = info ? all8.map((k) => bindGroup(d, this.pAtlas!, { ...common(k), 8: this.rangeBuf, 12: this.atlas!.tex.createView(), 31: info.list })) : [];
    this.range = null;
    this.stale = true;
    this.profilePass = null;
    this.profileBufs?.groups.clear();
    // (The code of the run attached, not of the last one asked for: fieldPipelines runs ahead of a load.)
    this.profileRes = { sim, common, ...this.fieldCode(sim.fieldShader, sim.cfg) };
    await this.fieldLines.attach(sim, this.cam);
  }

  /** Call after submitting an encoder that encode() wrote to: reads the range back. */
  submitted() {
    const key = this.rangeCopied;
    if (key === null || this.rangeBusy) return;
    this.rangeCopied = null;
    this.rangeBusy = true;
    this.rangeRead = this.rangeStage
      .mapAsync(GPUMapMode.READ)
      .then(() => {
        const k = new Uint32Array(this.rangeStage.getMappedRange().slice(0));
        this.rangeStage.unmap();
        if (k[0] === 0xffffffff) return; // nothing drawn but obstacles
        this.range = { key, lo: fromKey(k[0]), hi: fromKey(k[1]), pos: k[2] === 0xffffffff ? null : fromKey(k[2]), hist: k.slice(4) };
      })
      .catch(() => {})
      .finally(() => (this.rangeBusy = false));
  }

  /** Resolves once the range readback under way, if any, has been taken up. */
  rangeSettled(): Promise<void> {
    return this.rangeRead;
  }

  /** Projection view (a 2D run has nothing to project): the axis summed along, or null. */
  projectionAxis(v: ViewState): number | null {
    return v.mode === 'projection' && this.dims[2] > 1 ? v.sliceAxis : null;
  }

  /** What a range is drawn for: the field, and in the projection view the axis it is summed along, or a planet's air in depth. */
  rangeKey(v: ViewState): string {
    const axis = this.projectionAxis(v);
    if (this.airy && v.airVolume && v.mode === 'volume') return `${v.field}#depth`;
    return axis === null ? String(v.field) : `${v.field}@${axis}`;
  }

  /**
   * From the last range read back for `key` (rangeKey()): the value of |field| below which the
   * share `q` of the cells (or columns) drawn lies, to within one histogram bin (a factor of
   * about 2), or null.
   */
  quantile(key: string, q: number): number | null {
    const r = this.range;
    if (!r || r.key !== key) return null;
    let total = 0;
    for (const n of r.hist) total += n;
    if (!total) return null;
    // Within the bin it falls in, interpolated in log by the bin's count: a bin is a factor of
    // two wide, and its edge alone held still, then jumped by that factor (a range capped there
    // moved every contour level at once).
    const want = q * total;
    let sum = 0;
    for (let i = 0; i < HIST_BINS; i++) {
      const n = r.hist[i];
      if (sum + n >= want) {
        const f = n > 0 ? Math.min(1, Math.max(0, (want - sum) / n)) : 1;
        return binEdge(i + f);
      }
      sum += n;
    }
    return null;
  }

  get aspect(): number {
    return this.canvas.width / this.canvas.height;
  }

  /**
   * Volume view: how far along the ray through a point of the canvas (x, y in [-1, 1], y up)
   * the gas seen there lies, or null if the ray shows next to nothing. Uses the frame last drawn.
   */
  async pick(x: number, y: number): Promise<number | null> {
    if (!this.gPick) return null;
    const d = this.device;
    d.queue.writeBuffer(this.pickIn, 0, new Float32Array([x, y, 0, 0]));
    const out = d.createBuffer({ size: 16, usage: GPUBufferUsage.COPY_DST | GPUBufferUsage.MAP_READ });
    const enc = d.createCommandEncoder();
    const pass = enc.beginComputePass();
    pass.setPipeline(this.atlas ? this.pPickAtlas : this.pPick);
    pass.setBindGroup(0, this.gPick);
    pass.dispatchWorkgroups(1);
    pass.end();
    enc.copyBufferToBuffer(this.pickOut, 0, out, 0, 16);
    d.queue.submit([enc.finish()]);
    await out.mapAsync(GPUMapMode.READ);
    const t = new Float32Array(out.getMappedRange())[0];
    out.unmap();
    out.destroy();
    return t > 0 ? t : null;
  }

  /** The profile pass, compiled the first time a profile is asked for, and its View uniform. */
  /** The pass, and a uniform buffer for each field encoded into one frame (`slot` of encodeProfile). */
  private profilePass: { pipe: GPUComputePipeline; views: GPUBuffer[] } | null = null;
  /** Compiling it, for the run attached. */
  private profileCompiling: Promise<void> | null = null;
  /** The resources the passes of the attached run bind (attach), for the profile pass's bind groups. */
  private profileRes: { sim: Simulation; common: (k: number) => Record<number, GPUBuffer | GPUTextureView>; code: string; k?: Record<string, number> } | null = null;
  /**
   * The points and values of the profile pass, kept from one profile to the next (grown when a
   * line needs more samples), with what the points buffer holds and the bind groups made for it.
   */
  private profileBufs: { cap: number; points: GPUBuffer; values: GPUBuffer; key: string; groups: Map<number, GPUBindGroup> } | null = null;
  /** Buffers the values are read back through: a few, so one frame's can be read while the next is drawn. */
  private profileStages: { buf: GPUBuffer; busy: boolean }[] = [];
  /** API profiles, one at a time. */
  private profileChain: Promise<unknown> = Promise.resolve();
  private profileCalls = 0;

  /** Compile the profile pass for the run attached, if it is not already. */
  private ensureProfilePass(): Promise<void> {
    if (this.profilePass) return Promise.resolve();
    const res = this.profileRes;
    if (!res) return Promise.reject(new Error('the view is not attached to a run'));
    this.profileCompiling ??= computePipeline(this.device, res.code, 'profile', res.k, 'profile')
      .then((pipe) => {
        // (A run attached meanwhile compiles its own.)
        if (this.profileRes !== res) return;
        this.profilePass = { pipe, views: [] };
      })
      .finally(() => (this.profileCompiling = null));
    return this.profileCompiling;
  }

  /**
   * Encode the profile pass into `enc` (render/project.wgsl profile): the field, raw (not
   * normalized), at `points` (x, y, z and a spare, each in fractions of the computed box), as the
   * state stands when `enc` runs: the cell under each point (the finest leaf on an adaptive mesh),
   * or, with `projection` set to an axis, the projection along it through the point, as the
   * projection view draws it. `key` names the points: they are uploaded again only when it
   * changes. Returns what reads the values back once `enc` is submitted; or null if the pass is
   * not compiled yet (it is then started), or if every readback buffer is still being read
   * (unless `spare`: the call then takes one of its own). Passes encoded into one encoder (two
   * fields along the same points) each take a `slot` of their own: their settings are written to
   * the queue before any of them runs.
   */
  encodeProfile(enc: GPUCommandEncoder, sim: Simulation, points: Float32Array<ArrayBuffer>, key: string, opts: ProfileFieldOptions, spare = false, slot = 0): (() => Promise<ProfileValues>) | null {
    const d = this.device;
    const res = this.profileRes;
    if (!res || res.sim !== sim || !this.map) throw new Error('the view is not attached to this run');
    const n = points.length / 4;
    if (n < 1) throw new Error('a profile needs at least one point');
    const pass = this.profilePass;
    if (!pass) {
      void this.ensureProfilePass().catch(() => {});
      return null;
    }
    const bytes = points.byteLength;
    // Readbacks kept between frames: three frames' worth of each field read in one (its slot).
    const most = 3 * Math.max(2, slot + 1, pass.views.length);
    let stage = this.profileStages.find((q) => !q.busy && q.buf.size >= bytes);
    if (!stage) {
      // A free one too small is let go. With three being read, a frame goes without; an API call takes one of its own.
      const small = this.profileStages.findIndex((q) => !q.busy);
      if (small >= 0) this.profileStages.splice(small, 1)[0].buf.destroy();
      if (this.profileStages.length >= most && !spare) return null;
      stage = { buf: d.createBuffer({ label: 'profile readback', size: bytes, usage: GPUBufferUsage.COPY_DST | GPUBufferUsage.MAP_READ }), busy: false };
      if (this.profileStages.length < most) this.profileStages.push(stage);
    }
    let bufs = this.profileBufs;
    if (!bufs || bufs.cap < n) {
      bufs?.points.destroy();
      bufs?.values.destroy();
      const cap = Math.max(n, 2 * (bufs?.cap ?? 0));
      bufs = this.profileBufs = {
        cap,
        points: d.createBuffer({ label: 'profile points', size: 16 * cap, usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST }),
        values: d.createBuffer({ label: 'profile values', size: 16 * cap, usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_SRC }),
        key: '',
        groups: new Map(),
      };
    }
    const [nx, ny, nz] = this.dims;
    const projection = opts.projection ?? null;
    const axis = projection ?? (nz > 1 ? 0 : 2);
    const vb = new ArrayBuffer(64);
    new Uint32Array(vb, 0, 2).set([opts.field, 0]);
    new Float32Array(vb, 8, 2).set([0, 1]);
    new Uint32Array(vb, 16, 4).set([nx, ny, nz, this.map.width]);
    new Float32Array(vb, 32, 4).set([-1e30, 0, 0, projection !== null && nz > 1 ? 1 : 0]);
    new Uint32Array(vb, 48, 4).set([opts.species ?? 0, sim.speciesStride, Math.ceil((sim.cfg.problem.species?.length ?? 0) / 4), axis]);
    while (pass.views.length <= slot) pass.views.push(d.createBuffer({ label: `profile view ${pass.views.length}`, size: VIEW_BYTES, usage: GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST }));
    const viewBuf = pass.views[slot];
    d.queue.writeBuffer(viewBuf, 0, vb);
    if (bufs.key !== key) {
      d.queue.writeBuffer(bufs.points, 0, points);
      bufs.key = key;
    }
    // The buffers are bound at the line's own length: the pass takes its count from the binding.
    const parity = 4 * (sim.radCur ?? 0) + 2 * sim.cur + sim.speciesCur;
    const gkey = (parity * 65536 + n) * 8 + slot;
    let group = bufs.groups.get(gkey);
    if (!group) {
      group = bindGroupUsed(d, pass.pipe, { ...res.common(parity), 1: viewBuf, 24: { buffer: bufs.points, size: bytes }, 25: { buffer: bufs.values, size: bytes } }, 'profile');
      if (bufs.groups.size > 64) bufs.groups.clear();
      bufs.groups.set(gkey, group);
    }
    if (DERIVATIVE_FIELDS.has(opts.field)) sim.encodeDisplayPrimitives?.(enc);
    const cp = enc.beginComputePass();
    if (opts.field === MAGNETIC_FIELDS[4] || opts.field === MAGNETIC_FIELDS[5]) sim.encodeMagnetic?.(cp, sim.cur);
    cp.setPipeline(pass.pipe);
    cp.setBindGroup(0, group);
    cp.dispatchWorkgroups(Math.ceil(n / 64));
    cp.end();
    enc.copyBufferToBuffer(bufs.values, 0, stage.buf, 0, bytes);
    const st = stage;
    st.busy = true;
    const own = !this.profileStages.includes(st);
    return async () => {
      try {
        await st.buf.mapAsync(GPUMapMode.READ, 0, bytes);
        const out = new Float32Array(st.buf.getMappedRange(0, bytes).slice(0));
        st.buf.unmap();
        const values = new Float32Array(n);
        const levels = new Float32Array(n);
        const solid = new Uint8Array(n);
        for (let i = 0; i < n; i++) {
          values[i] = out[4 * i];
          levels[i] = out[4 * i + 1];
          solid[i] = out[4 * i + 2] > 0.5 ? 1 : 0;
        }
        return { values, levels, solid };
      } finally {
        st.busy = false;
        if (own) st.buf.destroy();
      }
    };
  }

  /**
   * The profile pass on its own (encodeProfile), for the API: the state as it stands when the call
   * is made. `points` in fractions of the computed box ([x, y] or [x, y, z]).
   */
  profile(sim: Simulation, points: ArrayLike<number>[], opts: ProfileFieldOptions): Promise<ProfileValues> {
    const job = this.profileChain.then(async () => {
      await this.ensureProfilePass();
      const input = new Float32Array(4 * points.length);
      points.forEach((p, i) => input.set([p[0], p[1], p.length > 2 ? p[2] : 0, 0], 4 * i));
      const enc = this.device.createCommandEncoder();
      const read = this.encodeProfile(enc, sim, input, `api:${++this.profileCalls}`, opts, true);
      if (!read) throw new Error('the run changed during the profile');
      this.device.queue.submit([enc.finish()]);
      return read();
    });
    this.profileChain = job.catch(() => {});
    return job;
  }

  /**
   * Draw at this size in pixels instead of the canvas's size on the page (a screenshot asked for
   * at a given size, or taken while the page is not laid out, as in a hidden tab).
   */
  fixedSize: [number, number] | null = null;

  /**
   * The map over the whole box, whatever is in view (drawNative's pictures at a texel a pixel),
   * not over a 1D run's window (mapWindow).
   */
  fullMap = false;
  /** The window of a 1D run's map last drawn, as fractions of its grid along x, or null for the whole (mapWindow). */
  mapWin: [number, number] | null = null;

  /** Texels a side of the slice's and the projection's map: the grid's finest cells, capped at the largest texture. */
  get mapSide(): number {
    return this.map?.width ?? 0;
  }

  /**
   * Draw into a texture of the renderer's own instead of the canvas, for captured() to read back.
   * For pages whose browser composites without the GPU (the headless runner's
   * SHADEROUS_NO_GPU_COMPOSITING, on data-center cards whose Vulkan compositor loses the device):
   * there a WebGPU canvas cannot be read, but a texture copied back is as any other readback.
   */
  capture = false;
  private captureTex: GPUTexture | null = null;

  /** The capture texture, at the canvas's size in pixels. */
  private captureTarget(): GPUTexture {
    const [w, h] = [this.canvas.width, this.canvas.height];
    const t = this.captureTex;
    if (t && t.width === w && t.height === h) return t;
    t?.destroy();
    this.captureTex = this.device.createTexture({
      label: 'capture',
      size: [w, h],
      format: this.format,
      usage: GPUTextureUsage.RENDER_ATTACHMENT | GPUTextureUsage.COPY_SRC,
    });
    return this.captureTex;
  }

  /** The frame last drawn with `capture` set, as a 2D canvas of the same size. */
  async captured(): Promise<HTMLCanvasElement> {
    const t = this.captureTex;
    if (!t) throw new Error('nothing was drawn for capture');
    const [w, h] = [t.width, t.height];
    const bytesPerRow = Math.ceil((w * 4) / 256) * 256;
    const buf = this.device.createBuffer({ label: 'capture readback', size: bytesPerRow * h, usage: GPUBufferUsage.COPY_DST | GPUBufferUsage.MAP_READ });
    const enc = this.device.createCommandEncoder();
    enc.copyTextureToBuffer({ texture: t }, { buffer: buf, bytesPerRow }, [w, h]);
    this.device.queue.submit([enc.finish()]);
    try {
      await buf.mapAsync(GPUMapMode.READ);
      const src = new Uint8Array(buf.getMappedRange());
      const img = new ImageData(w, h);
      const px = img.data;
      // The canvas format is bgra8unorm or rgba8unorm; the frame is opaque.
      const [r, b] = this.format === 'bgra8unorm' ? [2, 0] : [0, 2];
      for (let y = 0; y < h; y++) {
        let i = y * bytesPerRow;
        let o = y * w * 4;
        for (let x = 0; x < w; x++, i += 4, o += 4) {
          px[o] = src[i + r];
          px[o + 1] = src[i + 1];
          px[o + 2] = src[i + b];
          px[o + 3] = 255;
        }
      }
      buf.unmap();
      const c = document.createElement('canvas');
      c.width = w;
      c.height = h;
      c.getContext('2d')!.putImageData(img, 0, 0);
      return c;
    } finally {
      buf.destroy();
    }
  }

  resize() {
    const dpr = Math.min(window.devicePixelRatio || 1, 1.5);
    const w = this.fixedSize ? this.fixedSize[0] : Math.max(1, Math.floor(this.canvas.clientWidth * dpr));
    const h = this.fixedSize ? this.fixedSize[1] : Math.max(1, Math.floor(this.canvas.clientHeight * dpr));
    if (this.canvas.width !== w || this.canvas.height !== h) {
      this.canvas.width = w;
      this.canvas.height = h;
    }
  }

  /** The view from space's bindings to a run, once all it draws has come (until then the globe's colors show, and frames are owed). */
  private spaceGroup(sim: Simulation): GPUBindGroup | null {
    const d = this.device;
    const failed = (e: unknown) => this.onSpaceError?.(e);
    this.spaceComing ??= this.fullScreen('render/earth.wgsl').then((p) => void (this.pSpace = p)).catch(failed);
    const earth = (this.earth ??= new EarthGround(d));
    const land = !!sim.cfg.problem.globe!.space!.earth;
    if (land) earth.fetch(failed);
    const sky = sim.sky?.textures ?? null;
    if (!this.pSpace || (sim.sky && !sky) || (land && !earth.maps.globe)) return null;
    const g = this.gSpace;
    if (g && g.sim === sim && g.version === earth.version && g.clouds === sky?.clouds) return g.group;
    this.spaceSampler ??= d.createSampler({ magFilter: 'linear', minFilter: 'linear', mipmapFilter: 'linear', addressModeU: 'repeat', addressModeV: 'repeat', addressModeW: 'repeat' });
    this.noSky ??= d.createTexture({ label: 'no clouds', size: [1, 1, 1], dimension: '3d', format: 'rgba16float', usage: GPUTextureUsage.TEXTURE_BINDING });
    const group = bindGroup(d, this.pSpace, {
      0: this.cam, 4: ((land && earth.maps.globe) || earth.sea).createView(), 5: sim.globeFind!, 6: sim.globeLook!.wind.createView(), 8: this.spaceSampler,
      9: (sky?.clouds ?? this.noSky).createView(), 10: (sky?.wind ?? earth.sea).createView(), 11: earth.noise.createView(), 12: ((land && earth.maps.atlantic) || earth.sea).createView(),
    });
    this.gSpace = { group, sim, version: earth.version, clouds: sky?.clouds };
    return group;
  }
  private noSky?: GPUTexture;
  /** Whether the finer map of a planet shown from space is still on its way: the picture changes once more when it comes. */
  private spaceOwed(sim: Simulation): boolean {
    return !!sim.cfg.problem.globe!.space!.earth && !this.earth?.maps.atlantic;
  }
  /** Wait until the view from space can be drawn in full, where the view is that one (else nothing). */
  async viewReady(sim: Simulation, v: ViewState): Promise<void> {
    if (!spaceView(sim.cfg, v)) return;
    const until = performance.now() + 30000;
    while ((!this.spaceGroup(sim) || this.spaceOwed(sim)) && performance.now() < until) await new Promise((r) => setTimeout(r, 30));
  }

  /** What the frame last drawn was drawn from (see encode()). */
  private drawn: { sim: Simulation; inputs: string } | null = null;
  /** Something the picture shows changed outside encode()'s sight (the colors, the passes). */
  private stale = true;
  /** The frame last drawn could not copy its range for reading back. */
  private rangeOwed = false;
  /**
   * Whether the range of what is drawn is wanted (the page's Auto range). Not while the user has
   * fixed it: the plane views then skip the pass over the whole box that only finds it, and no
   * view reads it back.
   */
  wantRange = true;
  /** When (performance.now()) a frame last copied its range for reading back. */
  private rangeAt = -Infinity;

  /**
   * Draw a frame. Without `force`, only if it would differ from the one last drawn: the caller
   * passes `force` whenever the state may have changed, which is not seen from here. Returns
   * whether a frame was drawn.
   */
  encode(enc: GPUCommandEncoder, sim: Simulation, v: ViewState, force = true): boolean {
    if (!this.pField || !this.vol) return false;
    this.resize();
    const d = this.device;
    sim.setLevel?.({ by: v.atHeight ? 'height' : 'pressure', at: v.level });

    const [nx, ny, nz] = this.dims;
    const vb = new ArrayBuffer(VIEW_BYTES);
    // Mass fraction: which species, the texels between groups of four, and how many groups.
    // Slice and projection: the axis (a 2D run shows its plane), the slice's position along it,
    // and the side of their map.
    const projAxis = this.projectionAxis(v);
    const axis = nz > 1 ? v.sliceAxis : 2;
    const side = this.map!.width;
    new Uint32Array(vb, 48, 4).set([v.species, sim.speciesStride, Math.ceil((sim.cfg.problem.species?.length ?? 0) / 4), axis]);
    new Uint32Array(vb, 16, 4).set([nx, ny, nz, side]);
    // Volume view: gas thinner than densityCut is not drawn, whatever the field (0: all of it).
    const marched = marchedView(sim.cfg, v) && !!this.volumePipe;
    // Light's paths for rays (lensOf), once their ray-marcher is compiled.
    const kind = marched && v.lensed ? lensKind(sim.cfg, v) : null;
    const hole = kind === 'kerr' ? lensOf(sim.cfg, v) : null;
    const box = kind === 'box' ? this.lensBoxOf(sim, v) : null;
    const lens = hole ? this.lensVolume('kerr') : box ? this.lensVolume('box', box, this.metricSpansOf(sim)) : null;
    // With isosurfaces on, the block grid's pass smooths log10 |field| across coarse cells.
    // With mirror images shown, the slice's position along a mirrored axis is a fraction of the
    // whole configuration: the plane of the computed part it shows is its fold.
    const mir = mirrorShown(sim.cfg, v);
    const slicePos = nz > 1 ? mirrorComputed(v.slicePos, mir[axis]) : 0;
    new Float32Array(vb, 32, 4).set([this.densityCut > 0 ? Math.log10(this.densityCut) : -1e30, marched ? 1 : 0, Math.min(slicePos, 0.999999), marched && v.contours ? 1 : 0]);
    const { log, lo, hi } = colorScale(v);
    new Uint32Array(vb, 0, 2).set([v.field, log ? 1 : 0]);
    new Float32Array(vb, 8, 2).set([lo, hi]);

    const aspect = this.aspect;
    const { eye, fwd, right, up, tan } = cameraFrame(v, aspect);
    // (An (R, z) run revolved: its cells are half as wide in the view's box, which is 2 R_max across.)
    const revolved = marched && nz === 1;
    const samples = revolved ? Math.min(3 * nx, 576) : Math.min(1.5 * nx, 384);
    const cw = Math.max(1, this.fixedSize ? this.fixedSize[0] : this.canvas.clientWidth);
    const ch = Math.max(1, this.fixedSize ? this.fixedSize[1] : this.canvas.clientHeight);
    const slice = this.slice ?? { span: 0.94 * Math.min(cw, ch), shift: 0 };
    // A 1D run finer than its map: the map over what is in view, at up to a texel a cell.
    const win = this.fullMap || v.mode === 'volume' ? null : mapWindow(sim.cfg, v, side, { hw: cw / (2 * slice.span), hh: ch / (2 * slice.span), shift: slice.shift / slice.span });
    this.mapWin = win;
    new Float32Array(vb, 64, 4).set(win ? [win[0], win[1], 0, 0] : [0, 0, 0, 0]);
    const cam = new Float32Array([
        // The slice view's layout (see camera.wgsl) in the spare fourth components.
        ...eye, slice.shift / slice.span,
        ...right, cw / (2 * slice.span),
        ...up, ch / (2 * slice.span),
        ...fwd, v.surfaceOpacity,
        tan, aspect, v.opacity, samples,
        v.sliceAxis, v.slicePos, nx, nz,
        lineFlags(sim.cfg, v), v.zoom, v.cx, v.cy,
        v.contours ? Math.max(1, Math.round(v.nContours)) : 0, ...contourRange(v.lo, v.hi), v.contours ? this.hoverLevel : 0,
        // The color scale, for the color of each contour's level (as in the View uniform).
        // Without isosurfaces the fog is all there is to see.
        log ? 1 : 0, lo, hi, v.fog || !v.contours ? 1 : 0,
        ...(v.light ? BG_LIGHT : BG_DARK), v.box ? 1 : 0,
        // The axes shown with their mirror images (mirrorShown); a spherical run's r_min / r_max,
        // negative if r is logarithmic (the slice draws the (R, z) half-plane, src/spherical.ts).
        ...mir.map((m) => (m ? 1 : 0)), sphViewParam(sim.cfg, v.sliceAxis),
        v.exact ? 1 : 0, (2 * tan) / Math.max(1, this.canvas.height), win ? win[0] : 0, win ? win[1] : 0,
        // The tool's ball, the contour levels drawn on its surface.
        ...(this.ball && v.contours ? [...this.ball.pos.map((c) => c - 0.5), this.ball.radius] : [0, 0, 0, 0]),
        // An (R, z) run: mirrored across the axis, or revolved about it.
        ...cylCam(sim.cfg, v),
        // The hole a lensed view bends its rays about, and the sky behind.
        ...(lens ? (hole ? [...hole.center, hole.mass, hole.spin, v.sky, 1, 0] : [0, 0, 0, 0, 0, v.sky, 1, 0]) : [0, 0, 0, 0, 0, 0, 0, 0]),
    ]);
    // (gl.w: the gas hued by the run's hue texture, a box past three dimensions' hypervolume.)
    cam[cam.length - 1] = marched && !lens && sim.hyperHue ? 1 : 0;
    // (A planet's air in depth: how thick its shell is drawn, and zero's place on the scale of a field of either sign: gh.)
    const air = airInDepth(sim.cfg, v) && this.pAir ? sim.airVolume : undefined;
    if (air) cam.set([0.5 * v.airHeight * air.thickness, SIGNED_FIELDS.has(v.field) && lo < 0 && hi > 0 ? -lo / (hi - lo) : -1], cam.length - 8);
    // (What a planet's views draw over their colors: render/globe_look.wgsl. It shares the lensed view's numbers.)
    if (sim.globeLook) {
      const { relief, star, fastest } = sim.globeLook.at(drawTime);
      cam.set([v.relief ? relief[0] : 0, relief[1], ...star, v.night ? 1 : 0, v.arrows ? fastest : 0], cam.length - 6);
    }
    // (From space: the clock the clouds drift by, the planet's radius, and whether it has clouds.)
    const spaced = spaceView(sim.cfg, v);
    const space = spaced ? this.spaceGroup(sim) : null;
    if (space) cam.set([drawTime, sim.cfg.problem.globe!.space!.km, sim.sky ? 1 : 0, 0], cam.length - 8);
    const parity = 4 * (sim.radCur ?? 0) + 2 * sim.cur + sim.speciesCur;

    // Everything the picture is drawn from but the state itself. Field lines move with the gas,
    // by the run's clock: while it stands still so do they, and only their number is an input.
    // A range not yet copied for reading back is owed another frame.
    // (Not drawn in a lensed view, with the particles: straight geometry. The blocks' outline is the march's own there.)
    const vl = lens ? { ...v, fieldLines: false } : v;
    const lines = this.fieldLines.active(sim, vl) ? v.fieldLineCount : 0;
    const inputs = [new Uint32Array(vb).join(), cam.join(), this.canvas.width, this.canvas.height, parity, this.capture, this.guides?.join(), this.orbit?.version, lines, box ? this.lensVersion : ''].join('|');
    const same = this.drawn?.sim === sim && this.drawn.inputs === inputs;
    if (!force && same && !this.stale && !this.rangeOwed) return false;
    this.drawn = { sim, inputs };
    // (A lensed view whose box or ray-marcher is not ready yet: drawn straight, and owed again.)
    // (The view from space, too, until its land and its shaders have come.)
    this.stale = (kind !== null && !lens) || (spaced && (!space || this.spaceOwed(sim)));
    d.queue.writeBuffer(this.viewBuf, 0, vb);
    d.queue.writeBuffer(this.cam, 0, cam);

    // The range starts empty: min and smallest positive at the top, max at the bottom.
    const empty = new Uint32Array(RANGE_WORDS);
    empty.set([0xffffffff, 0, 0xffffffff, 0]);
    d.queue.writeBuffer(this.rangeBuf, 0, empty);
    // The plane (a slice, or a 2D run) is drawn by the plane pass alone. The pass over the whole
    // box then only finds the range, so it runs on the frames that read the range back: at most
    // RANGE_HZ a second, as on a 3D adaptive mesh it costs some ten times the plane's own pass.
    const plane = !marched && !air;
    const now = performance.now();
    // Whether this frame's range can be read back: not while the last one is still on its way.
    // Between substeps of a cycle the play loop split (Simulation.midCycle) the blocks stand at
    // different times: nothing is read from the state, and the frame is drawn from the map or
    // display atlas made at the cycle's last end (the mesh does not change within a cycle).
    const mid = !!sim.midCycle;
    const copyRange = this.wantRange && !mid && !this.rangeBusy && this.rangeCopied === null && (!plane || now - this.rangeAt >= 1000 / RANGE_HZ);
    // A field with derivatives, on the block grid: the primitives they come from, of the state shown.
    if (!mid && DERIVATIVE_FIELDS.has(v.field)) sim.encodeDisplayPrimitives?.(enc);
    const cp2 = enc.beginComputePass();
    // The plasma beta and the field's divergence read the largest |B| (render/field.wgsl).
    if (!mid && (v.field === MAGNETIC_FIELDS[4] || v.field === MAGNETIC_FIELDS[5])) sim.encodeMagnetic?.(cp2, sim.cur);
    if (air) {
      air.encode(cp2, sim.cur, this.viewBuf, this.rangeBuf);
    } else if (mid) {
      // (Drawn from what the last frame at a cycle's end made.)
    } else if (projAxis !== null) {
      cp2.setPipeline(this.pProject!);
      cp2.setBindGroup(0, this.gProject[parity]);
      cp2.dispatchWorkgroups(Math.ceil(side / 16), Math.ceil(side / 8));
    } else {
      const boxPass = !plane || copyRange;
      if (boxPass && this.atlas?.sim === sim) {
        // Every leaf cell and its border, as the padded passes are dispatched (amr/list.wgsl).
        const leaves = sim.displayAtlas!()!.leaves;
        cp2.setPipeline(this.pAtlas!);
        cp2.setBindGroup(0, this.gAtlas[parity]);
        if (leaves > 0) {
          const [x, y, z] = sim.cfg.ndim === 3 ? padded3d(leaves) : [leaves * 3, 3, 5];
          cp2.dispatchWorkgroups(x, y, z);
        }
      } else if (boxPass) {
        cp2.setPipeline(this.pField);
        cp2.setBindGroup(0, this.gField[parity]);
        cp2.dispatchWorkgroups(Math.ceil(nx / 8), Math.ceil(ny / 8), Math.ceil(nz / 4));
      }
      if (plane) {
        cp2.setPipeline(this.pPlane!);
        cp2.setBindGroup(0, this.gPlane[parity]);
        cp2.dispatchWorkgroups(Math.ceil(side / 16), Math.ceil(this.map!.height / 8));
      }
    }
    if (space && !mid) sim.sky?.encode(cp2, sim.cur);
    cp2.end();
    if (copyRange) {
      enc.copyBufferToBuffer(this.rangeBuf, 0, this.rangeStage, 0, RANGE_WORDS * 4);
      this.rangeCopied = this.rangeKey(v);
      this.rangeOwed = false;
      this.rangeAt = now;
    } else {
      this.rangeOwed = this.wantRange;
    }

    // A 2D run has nothing to ray-march but an (R, z) run revolved: otherwise it shows the plane.
    const volume = marched;
    // Field lines: traced, and in the volume view drawn as tubes the ray-marcher composites.
    const dpr = this.fixedSize ? 1 : this.canvas.width / Math.max(1, this.canvas.clientWidth);
    this.fieldLines.encode(enc, sim, vl, this.canvas.width, this.canvas.height, dpr, volume);
    // The path of a mass being placed: into the same targets, among the field lines' tubes.
    const tubes = !lens && (volume && !!this.orbit && this.pathTube.encode(enc, this.orbit, this.fieldLines.tubeTargets(this.canvas.width, this.canvas.height), !this.fieldLines.tubesDrawn)) || this.fieldLines.tubesDrawn;
    const target = this.capture ? this.captureTarget() : this.ctx.getCurrentTexture();
    // (The particles of an (R, z) run are not revolved with it.)
    const particles = v.showParticles && !!sim.particles && !revolved && !lens;
    const starlight = particles && this.starlightPass(enc, sim, volume, target.width, target.height);
    const rp = enc.beginRenderPass({
      colorAttachments: [
        { view: target.createView(), loadOp: 'clear', storeOp: 'store', clearValue: [0, 0, 0, 1] },
      ],
      // The volume view: the tubes' depth, for the lines drawn after the gas (cleared where none were drawn).
      ...(volume
        ? {
          depthStencilAttachment: {
            view: this.fieldLines.tubeTargets(this.canvas.width, this.canvas.height).depth.createView(),
            depthLoadOp: tubes ? ('load' as const) : ('clear' as const), depthStoreOp: 'store' as const, depthClearValue: 1,
          },
        }
        : {}),
    });
    const globe = globeView(sim.cfg, v) && this.pGlobe && this.gGlobe;
    if (air && !this.gAir) {
      this.airSampler ??= d.createSampler({ magFilter: 'linear', minFilter: 'linear', addressModeU: 'repeat' });
      this.gAir = bindGroup(d, this.pAir!, { 0: this.cam, 2: this.tf.createView(), 3: this.sampler, 4: air.texture.createView(), 5: this.airSampler, 6: sim.globeFind!, 7: sim.globeLook!.wind.createView(), 8: sim.globeLook!.ground.createView() });
    }
    rp.setPipeline(air ? this.pAir! : volume ? (lens?.pipe ?? this.volumePipe!) : space ? this.pSpace! : globe ? this.pGlobe! : this.pSlice);
    rp.setBindGroup(0, air ? this.gAir! : volume ? (lens ? lens.group : tubes ? this.volumeWithTubes() : this.gVolume!) : space ?? (globe ? this.gGlobe! : this.gSlice!));
    rp.draw(3);
    // (The blocks of an (R, z) run's half-plane are not outlined in its revolved volume.)
    if (volume) this.drawLines(rp, sim, v.showBlocks && !revolved && !lens);
    else if (v.mode !== 'projection' || nz === 1) this.fieldLines.drawFlat(rp);
    if (particles) this.drawParticles(rp, sim, volume, starlight);
    rp.end();
    return true;
  }

  /**
   * Slice and projection views, from the map last drawn: the contour line within `tolPx` screen
   * pixels of the point (a, b) of the map (in fractions of its side), as its level (counted from
   * 1, as the shader counts them) and the value it marks, or null. `pxPerSide`: screen pixels
   * across the whole map. Mirrors contour() in render/slice.wgsl.
   */
  async contourAt(a: number, b: number, v: ViewState, pxPerSide: number, tolPx = 5): Promise<{ level: number; value: number } | null> {
    const map = this.map;
    if (!map || !v.contours) return null;
    // (A 1D run's map over its window: mapWindow.)
    const mw = this.mapWin;
    if (mw) {
      a = (a - mw[0]) / (mw[1] - mw[0]);
      pxPerSide *= mw[1] - mw[0];
    }
    const side = map.width;
    const clampi = (i: number) => Math.min(side - 1, Math.max(0, i));
    // (A 1D run's map is one texel tall: every row is its row.)
    const clampj = (j: number) => Math.min(map.height - 1, Math.max(0, j));
    // The side of the cell under the point, in texels, then the 4 x 4 cell centers around it.
    const here = await this.readMapTexels(map, [[clampi(Math.floor(a * side)), clampj(Math.floor(b * side))]]);
    if (!here || map !== this.map) return null;
    const cell = Math.max(here[3], 1);
    const gx = (a * side) / cell - 0.5;
    const gy = (b * side) / cell - 0.5;
    const [ix, iy] = [Math.floor(gx), Math.floor(gy)];
    const [fx, fy] = [gx - ix, gy - iy];
    const spots: [number, number][] = [];
    for (let j = 0; j < 4; j++) for (let i = 0; i < 4; i++) spots.push([clampi(Math.floor((ix + i - 0.5) * cell)), clampj(Math.floor((iy + j - 0.5) * cell))]);
    const texels = await this.readMapTexels(map, spots);
    if (!texels || map !== this.map) return null;
    // The cubic B-spline's weights and their derivatives, as in bspline() in the shader.
    const w = (t: number) => [(1 - t) ** 3, 3 * t ** 3 - 6 * t ** 2 + 4, -3 * t ** 3 + 3 * t ** 2 + 3 * t + 1, t ** 3].map((q) => q / 6);
    const dw = (t: number) => [-((1 - t) ** 2) / 2, (3 * t ** 2 - 4 * t) / 2, (-3 * t ** 2 + 2 * t + 1) / 2, t ** 2 / 2];
    const [wx, wy, dwx, dwy] = [w(fx), w(fy), dw(fx), dw(fy)];
    let lg = 0;
    let t = 0;
    let gxl = 0;
    let gyl = 0;
    for (let j = 0; j < 4; j++) {
      for (let i = 0; i < 4; i++) {
        const m = texels.subarray(4 * (4 * j + i), 4 * (4 * j + i) + 4);
        if (m[0] < -0.5) return null; // within two cells of a solid
        lg += wx[i] * wy[j] * m[2];
        t += wx[i] * wy[j] * m[0];
        gxl += dwx[i] * wy[j] * m[2];
        gyl += wx[i] * dwy[j] * m[2];
      }
    }
    const n = Math.max(1, Math.round(v.nContours));
    const [l0, l1] = contourRange(v.lo, v.hi);
    const per = (n + 1) / Math.max(l1 - l0, 1e-6); // levels per unit of log10 |value|
    const f = (lg - l0) * per;
    // Gradient of f per cell, then per screen pixel.
    const perPx = (Math.hypot(gxl, gyl) * per * side) / (cell * pxPerSide);
    const k = Math.round(f);
    if (k < 1 || k > n || Math.abs(f - k) > tolPx * perPx) return null;
    // The line is where the value is minus the level when it lies below zero on a linear scale.
    const { log, lo, hi } = colorScale(v);
    const neg = !log && t < -lo / Math.max(hi - lo, 1e-20);
    const value = 10 ** (l0 + k / per);
    return { level: k, value: neg ? -value : value };
  }

  /** Texels of the map, as rgba floats, four per texel in the order given. */
  private async readMapTexels(map: GPUTexture, at: [number, number][]): Promise<Float32Array | null> {
    const d = this.device;
    // One texel per 256 bytes of the buffer, where a copy may start.
    const buf = d.createBuffer({ size: 256 * at.length, usage: GPUBufferUsage.COPY_DST | GPUBufferUsage.MAP_READ });
    try {
      const enc = d.createCommandEncoder();
      at.forEach(([x, y], i) => enc.copyTextureToBuffer({ texture: map, origin: [x, y] }, { buffer: buf, offset: 256 * i }, [1, 1]));
      d.queue.submit([enc.finish()]);
      await buf.mapAsync(GPUMapMode.READ);
      const raw = new Uint16Array(buf.getMappedRange().slice(0));
      const out = new Float32Array(4 * at.length);
      for (let i = 0; i < at.length; i++) for (let c = 0; c < 4; c++) out[4 * i + c] = halfToFloat(raw[128 * i + c]);
      return out;
    } catch {
      return null;
    } finally {
      buf.destroy();
    }
  }

  /**
   * The particles' view uniform (render/particles.wgsl PartView): what is drawn as points and, for
   * a large set (more than PARTICLES_DRAWN of the setup's own particles), as starlight.
   */
  private particleView(sim: Simulation, volume: boolean): { starlight: boolean; n1: number; tail: number } {
    const set = sim.particles!;
    const c = sim.cfg;
    const box = c.problem.box;
    const lo = [0, 1, 2].map((a) => (a === 2 && c.ndim === 2 ? -box / 2 : -box / 2));
    const hi = lo.map((l) => l + box);
    const dpr = this.fixedSize ? 1 : this.canvas.width / Math.max(1, this.canvas.clientWidth);
    // A galaxy's millions as round points cost as much to draw as its gas (2.5 million took 80 ms
    // of a 220 ms step): past PARTICLES_DRAWN the setup's own are starlight, a pixel each. What
    // comes after them (sinks, stars made since, the tools' tracers) is drawn as points, up to a
    // margin past the slots last counted.
    const base = set.base;
    const starlight = base > PARTICLES_DRAWN;
    const n1 = starlight ? 0 : base;
    const tail = Math.max(0, Math.min(set.capacity, Math.max(set.slotsSeen, base) + PARTICLE_MARGIN) - base);
    // One unit of light: four times the set's mass spread over the box's face (a disk is many times
    // denser than that: at the mean itself its whole face saturated); a massless particle counts
    // as the mean.
    const area = box * box;
    const unit = (4 * (set.baseMass > 0 ? set.baseMass : base)) / area;
    const mean = set.baseMass > 0 ? set.baseMass / Math.max(1, base) : 1;
    const view = new Float32Array([...lo, box, ...hi, 0, volume ? 1 : 0, 1.5 * dpr, this.canvas.width, this.canvas.height, 1, n1, base, 0, 1 / unit, mean, 0, 0]);
    this.device.queue.writeBuffer(this.partView, 0, view);
    return { starlight, n1, tail };
  }

  /** A large set's starlight, summed into its float buffer before the frame's pass; false for a set drawn as points. */
  private starlightPass(enc: GPUCommandEncoder, sim: Simulation, volume: boolean, w: number, h: number): boolean {
    const set = sim.particles!;
    if (!this.particleView(sim, volume).starlight) return false;
    if (!this.starTex || this.starTex.width !== w || this.starTex.height !== h) {
      this.starTex?.destroy();
      this.starTex = this.device.createTexture({ label: 'starlight', size: [w, h], format: 'r16float', usage: GPUTextureUsage.RENDER_ATTACHMENT | GPUTextureUsage.TEXTURE_BINDING });
    }
    if (this.gStar?.set !== set || this.gStar.tex !== this.starTex) {
      const res = { 0: this.cam, 5: set.pos, 6: set.acc, 7: set.head, 8: this.partView };
      const lit = { 9: this.starTex.createView() };
      this.gStar = { set, tex: this.starTex, points: bindGroup(this.device, this.pStarPoints, res), flat: bindGroup(this.device, this.pStarlight, lit), depth: bindGroup(this.device, this.pStarlightDepth, lit) };
    }
    const rp = enc.beginRenderPass({ colorAttachments: [{ view: this.starTex.createView(), loadOp: 'clear', storeOp: 'store', clearValue: [0, 0, 0, 0] }] });
    rp.setPipeline(this.pStarPoints);
    rp.setBindGroup(0, this.gStar.points);
    rp.draw(Math.min(set.base, set.capacity));
    rp.end();
    return true;
  }

  /** The light particles over the gas, read straight from their buffers (render/particles.wgsl): starlight for a large set, round points for the rest. */
  private drawParticles(rp: GPURenderPassEncoder, sim: Simulation, volume: boolean, starlight: boolean) {
    const set = sim.particles!;
    const { n1, tail } = this.particleView(sim, volume);
    if (starlight && this.gStar) {
      rp.setPipeline(volume ? this.pStarlightDepth : this.pStarlight);
      rp.setBindGroup(0, volume ? this.gStar.depth : this.gStar.flat);
      rp.draw(3);
    }
    if (this.gParticles?.set !== set) {
      const res = { 0: this.cam, 5: set.pos, 6: set.acc, 7: set.head, 8: this.partView };
      this.gParticles = { set, flat: bindGroup(this.device, this.pParticles, res), depth: bindGroup(this.device, this.pParticlesDepth, res) };
    }
    rp.setPipeline(volume ? this.pParticlesDepth : this.pParticles);
    rp.setBindGroup(0, volume ? this.gParticles.depth : this.gParticles.flat);
    rp.draw(6, n1 + tail);
  }

  /** Volume view: the outline of the mesh's blocks, then the guides through a tool. */
  private drawLines(rp: GPURenderPassEncoder, sim: Simulation, blocks: boolean) {
    const mesh = blocks ? sim.blockBoxes?.() : null;
    if (mesh && (this.blocksOf?.sim !== sim || this.blocksOf.version !== mesh.version)) {
      // (An edge of both meshes is the metric's: its color does not change as the gas's mesh does.)
      const seen = new Set<string>();
      const metric = mesh.metric ? boxEdges(mesh.metric.boxes, METRIC_BLOCK_COLOR, seen) : null;
      const gas = boxEdges(mesh.boxes, BLOCK_COLOR, seen);
      const edges = new Float32Array(gas.length + (metric?.length ?? 0));
      edges.set(gas);
      if (metric) edges.set(metric, gas.length);
      this.reserveLines(edges.length + guideLines([0, 0, 0]).length);
      this.device.queue.writeBuffer(this.lineBuf!, 0, edges);
      this.blocksOf = { sim, version: mesh.version, count: edges.length / LINE_FLOATS };
    }
    // The guides go after the block outline, which stays in the buffer while it is hidden.
    const base = this.blocksOf?.sim === sim ? this.blocksOf.count : 0;
    const guides = this.guides ? guideLines(this.guides) : null;
    if (guides) {
      this.reserveLines(base * LINE_FLOATS + guides.length);
      this.device.queue.writeBuffer(this.lineBuf!, base * LINE_FLOATS * 4, guides);
    }
    if (!(mesh && base) && !guides) return;
    rp.setVertexBuffer(0, this.lineBuf!);
    if (mesh && base) {
      rp.setPipeline(this.pLines);
      rp.setBindGroup(0, this.gLines);
      rp.draw(base);
    }
    if (guides) {
      rp.setPipeline(this.pGuides);
      rp.setBindGroup(0, this.gGuides);
      rp.draw(guides.length / LINE_FLOATS, 1, base);
    }
  }

  /** Room for `floats` floats of line vertices, keeping what the buffer holds. */
  private reserveLines(floats: number) {
    const bytes = floats * 4;
    if (this.lineBuf && this.lineBuf.size >= bytes) return;
    const next = this.device.createBuffer({ size: Math.max(4096, 2 * bytes), usage: GPUBufferUsage.VERTEX | GPUBufferUsage.COPY_DST | GPUBufferUsage.COPY_SRC });
    if (this.lineBuf) {
      const enc = this.device.createCommandEncoder();
      enc.copyBufferToBuffer(this.lineBuf, 0, next, 0, this.lineBuf.size);
      this.device.queue.submit([enc.finish()]);
      this.lineBuf.destroy();
    }
    this.lineBuf = next;
  }
}
