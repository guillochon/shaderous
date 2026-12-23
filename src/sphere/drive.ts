// What drives a planet's air in many layers (AirSpec.drive; plans/planet-weather.md stage 8, docs/numerics.md
// section 33): heating toward a temperature that a star would set, drag near the ground, and the mixing of
// columns that are warm below and cold above. src/sphere/air/drive.wgsl is the same on the GPU.
import { meanExner, type AirSpec } from './air';

/** How the temperature that heating asks for changes over the globe: not at all, with the square of the sine of the latitude, or with the height of a star that stands still over longitude 0 or goes around once a turn. */
export type AirPattern = 'even' | 'poles' | 'locked' | 'sun';
const PATTERNS: readonly AirPattern[] = ['even', 'poles', 'locked', 'sun'];

/** Rates are per day. */
export interface AirDrive {
  /** The temperature (K) asked for is base(Pi) + swing(Pi) times the pattern, and at least `floor`; Pi = p^kappa. */
  base: (pi: number) => number;
  swing: (pi: number) => number;
  pattern: AirPattern;
  floor: number;
  /** The rate at which the air follows it: `rate`, and near the ground at the equator `ground`. */
  rate: number;
  ground: number;
  /** The drag's rate at the ground. Both fall to nothing (or to `rate`) at the share `depth` of the ground's pressure. */
  drag: number;
  depth: number;
}

/** What drives the air. Rain makes columns top-heavy, so moist air is mixed even where nothing heats it. */
export const driveOf = (air: AirSpec): AirDrive | undefined => air.drive ?? (air.moist && { base: () => 0, swing: () => 0, pattern: 'even', floor: 0, rate: 0, ground: 0, drag: 0, depth: 0.5 });

/** Points of the tables of base and swing over Pi, from 0 to PI_TOP. */
export const DRIVE_POINTS = 512;
export const PI_TOP = 1.1;
export interface DriveTable {
  /** Pairs (base, swing). */
  table: Float32Array<ArrayBuffer>;
  /** src/sphere/air/drive.wgsl Drive. */
  uniform: ArrayBuffer;
}
export function driveTable(d: AirDrive): DriveTable {
  const table = new Float32Array(2 * DRIVE_POINTS);
  for (let i = 0; i < DRIVE_POINTS; i++) {
    const pi = (PI_TOP * i) / (DRIVE_POINTS - 1);
    table[2 * i] = d.base(pi);
    table[2 * i + 1] = d.swing(pi);
  }
  const uniform = new ArrayBuffer(32);
  new Uint32Array(uniform, 0, 1)[0] = PATTERNS.indexOf(d.pattern);
  new Float32Array(uniform, 4, 5).set([d.floor, d.rate, d.ground, d.drag, d.depth]);
  return { table, uniform };
}

/** The pattern's value over a point of the unit sphere at time t. */
export function drivePattern(p: AirPattern, omega: number, t: number, x: number, y: number, z: number): number {
  switch (p) {
    case 'poles': return z * z;
    case 'locked': return x;
    case 'sun': return x * Math.cos(omega * t) - y * Math.sin(omega * t);
    default: return 0;
  }
}

/** The temperature asked for, from the table. */
export function driveGoal(table: ArrayLike<number>, pi: number, pattern: number, floor: number): number {
  const f = Math.min(DRIVE_POINTS - 1.001, Math.max(0, (pi / PI_TOP) * (DRIVE_POINTS - 1)));
  const i = Math.floor(f);
  const at = (a: number) => table[2 * i + a] + (f - i) * (table[2 * i + 2 + a] - table[2 * i + a]);
  return Math.max(floor, at(0) + at(1) * pattern);
}

/** One column: masses and momenta (four a layer) and heat, from the top. */
export interface Column {
  u: Float64Array;
  h: Float64Array;
}

/** The heating and the drag of a step on a column: both taken at the step's end, so that a short time scale does not overshoot. */
export function driveColumn(c: Column, a: { kappa: number; cp: number; omega: number }, d: AirDrive, table: ArrayLike<number>, r: readonly [number, number, number], t: number, dt: number) {
  const K = c.h.length;
  let ps = 0;
  for (let k = 0; k < K; k++) ps += c.u[4 * k];
  const pattern = drivePattern(d.pattern, a.omega, t, ...r);
  const cos4 = (1 - r[2] * r[2]) ** 2;
  let p = 0;
  for (let k = 0; k < K; k++) {
    const m = c.u[4 * k];
    const pi = meanExner(p, p + m, a.kappa);
    const near = Math.max(0, ((p + 0.5 * m) / ps - d.depth) / (1 - d.depth));
    const w = dt * (d.rate + (d.ground - d.rate) * near * cos4);
    const T = (c.h[k] * pi) / a.cp;
    c.h[k] += (((w / (1 + w)) * (driveGoal(table, pi, pattern, d.floor) - T)) * a.cp) / pi;
    const s = 1 / (1 + dt * d.drag * near);
    for (let i = 1; i < 4; i++) c.u[4 * k + i] *= s;
    p += m;
  }
}

/**
 * Where a layer holds less heat a unit of mass than the one below, the air is top-heavy and turns over: such
 * layers, and those next to them that the mix would leave top-heavy, are mixed to one potential temperature. The energy
 * of heat and height (the sum of H Pi) is kept. The winds are left as they are: mixed too, they would jump
 * wherever a column crosses from just stable to just not, and the end of a run would hang on the last digit there.
 */
export function mixColumn(c: Column, kappa: number): boolean {
  const { u, h } = c;
  const K = h.length;
  const pi = new Float64Array(K);
  let p = 0;
  for (let k = 0; k < K; k++) {
    pi[k] = u[4 * k] * meanExner(p, p + u[4 * k], kappa);
    p += u[4 * k];
  }
  let any = false;
  for (let k = 0; k < K - 1; k++) {
    if (h[k] >= h[k + 1]) continue;
    any = true;
    let [a, b] = [k, k + 1];
    let [w, s] = [pi[a] + pi[b], pi[a] * h[a] + pi[b] * h[b]];
    for (let more = true; more; ) {
      more = false;
      if (b + 1 < K && s < w * h[b + 1]) {
        b++;
        w += pi[b];
        s += pi[b] * h[b];
        more = true;
      }
      if (a > 0 && h[a - 1] * w < s) {
        a--;
        w += pi[a];
        s += pi[a] * h[a];
        more = true;
      }
    }
    for (let j = a; j <= b; j++) h[j] = s / w;
    k = b - 1;
  }
  return any;
}

/** Held & Suarez (1994): an Earth warm at the equator and cold at the poles, whose air follows in 40 days, or 4 near the ground, with a day's drag there. */
export function heldSuarez(kappa: number, o: { warm?: number; contrast?: number; days?: number; dragDays?: number } = {}): AirDrive {
  const { warm = 315, contrast = 60, days = 40, dragDays = 1 } = o;
  const log = (pi: number) => (10 / kappa) * Math.log(Math.max(pi, 1e-6));
  return {
    base: (pi) => (warm - log(pi)) * pi, swing: (pi) => (log(pi) - contrast) * pi, pattern: 'poles',
    floor: 200, rate: 1 / days, ground: 10 / days, drag: dragDays > 0 ? 1 / dragDays : 0, depth: 0.7,
  };
}
