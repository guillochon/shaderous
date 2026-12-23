// A planet's air in many layers, seen from the side (sphere/air_run.ts): the mean over longitude of the wind
// and the temperature against latitude and height, in a panel of its own, and the air over one place, in
// the query tool's readout. The drawing is plain canvas, in the colors of the page.
import { sampleColormap } from '../render/transfer';
import type { AirColumn, AirSection } from '../sphere/air_run';

export interface AirColors {
  text: string;
  dim: string;
  line: string;
}
const FONT = '10px ui-monospace, Consolas, monospace';
/** The top of both plots, km. */
export const AIR_TOP = 25;
const TEMP_STEP = 20;
/** The colors of the column's two curves: the temperature and the wind. */
export const COLUMN_COLORS = { temperature: '#ff9d5c', wind: '#5cb8ff' };

/** A canvas made ready to draw on at the screen's own resolution, or null where it has no size. */
export function readyCanvas(c: HTMLCanvasElement): { g: CanvasRenderingContext2D; w: number; h: number } | null {
  const [w, h] = [c.clientWidth, c.clientHeight];
  const g = c.getContext('2d');
  if (!w || !h || !g) return null;
  const dpr = window.devicePixelRatio || 1;
  if (c.width !== Math.round(w * dpr) || c.height !== Math.round(h * dpr)) {
    c.width = Math.round(w * dpr);
    c.height = Math.round(h * dpr);
  }
  g.setTransform(dpr, 0, 0, dpr, 0, 0);
  g.clearRect(0, 0, w, h);
  g.font = FONT;
  return { g, w, h };
}

/** A round number of at least v, for the end of a scale. */
export const roundUp = (v: number): number => {
  const e = 10 ** Math.floor(Math.log10(Math.max(v, 1e-9)));
  return [1, 2, 3, 4, 5, 6, 8, 10].map((m) => m * e).find((x) => x >= v * (1 - 1e-9))!;
};

/**
 * The section on a grid of `nx` latitudes and `ny` heights (from the top): the wind east (code units), and
 * the temperature. NaN under the lowest layer's middle and above the highest's, where the layers say nothing.
 */
export function sectionGrid(s: AirSection, nx: number, ny: number, top = AIR_TOP): { wind: Float32Array; temperature: Float32Array } {
  const wind = new Float32Array(nx * ny).fill(NaN);
  const temperature = new Float32Array(nx * ny).fill(NaN);
  const at = (b: number, k: number, i: number) => s.mean[4 * (b + k * s.bands) + i];
  // (A band that holds no cell, by a pole on a coarse grid, is all zero: the nearest that has some stands in.)
  const full = (b: number) => {
    for (let d = 0; d < s.bands; d++) for (const q of [b + d, b - d]) if (q >= 0 && q < s.bands && at(q, s.layers - 1, 1) > 0) return q;
    return b;
  };
  for (let i = 0; i < nx; i++) {
    const f = Math.min(s.bands - 1, Math.max(0, ((i + 0.5) / nx) * s.bands - 0.5));
    const b0 = full(Math.floor(f));
    const b1 = full(Math.min(s.bands - 1, Math.floor(f) + 1));
    const w = f - Math.floor(f);
    const mix = (k: number, a: number) => (1 - w) * at(b0, k, a) + w * at(b1, k, a);
    let k = 1;
    for (let j = 0; j < ny; j++) {
      const z = top * (1 - (j + 0.5) / ny);
      while (k < s.layers - 1 && mix(k, 2) > z) k++;
      const [z0, z1] = [mix(k - 1, 2), mix(k, 2)];
      if (z > z0 || z < z1 - 0.5) continue;
      const t = Math.min(1, (z0 - z) / (z0 - z1));
      wind[i + nx * j] = (1 - t) * mix(k - 1, 0) + t * mix(k, 0);
      temperature[i + nx * j] = (1 - t) * mix(k - 1, 1) + t * mix(k, 1);
    }
  }
  return { wind, temperature };
}

/** The wind east in color, and the temperature in lines every 20 K. `speed`: m/s to a code unit. */
export function drawAirSection(canvas: HTMLCanvasElement, s: AirSection, speed: number, colors: AirColors) {
  const r = readyCanvas(canvas);
  if (!r) return;
  const { g, w, h } = r;
  const [x0, y0, x1, y1] = [30, 6, w - 58, h - 18];
  const [nx, ny] = [Math.max(2, Math.round(x1 - x0)), Math.max(2, Math.round(y1 - y0))];
  const { wind, temperature: T } = sectionGrid(s, nx, ny);
  let most = 0;
  for (const v of wind) if (Math.abs(v) > most) most = Math.abs(v);
  most = roundUp(Math.max(most * speed, 1));
  const img = new ImageData(nx, ny);
  for (let i = 0; i < nx * ny; i++) {
    if (Number.isNaN(wind[i])) continue;
    const c = sampleColormap('coolwarm', 0.5 + (0.5 * wind[i] * speed) / most);
    // A line where the temperature passes a multiple of 20 K.
    const b = Math.floor(T[i] / TEMP_STEP);
    const line = (i % nx > 0 && Math.floor(T[i - 1] / TEMP_STEP) !== b && !Number.isNaN(T[i - 1])) || (i >= nx && Math.floor(T[i - nx] / TEMP_STEP) !== b && !Number.isNaN(T[i - nx]));
    for (let a = 0; a < 3; a++) img.data[4 * i + a] = line ? 30 : c[a];
    img.data[4 * i + 3] = 255;
  }
  const buf = document.createElement('canvas');
  buf.width = nx;
  buf.height = ny;
  buf.getContext('2d')!.putImageData(img, 0, 0);
  g.drawImage(buf, x0, y0, x1 - x0, y1 - y0);
  // Each line's temperature, where it crosses 35 degrees south.
  g.textAlign = 'center';
  g.textBaseline = 'middle';
  const i0 = Math.round(nx * (0.5 - 35 / 180));
  let last = -99;
  for (let j = 1; j < ny; j++) {
    const [a, b] = [T[i0 + nx * (j - 1)], T[i0 + nx * j]];
    if (Number.isNaN(a) || Number.isNaN(b) || Math.floor(a / TEMP_STEP) === Math.floor(b / TEMP_STEP) || j - last < 14) continue;
    last = j;
    const text = `${TEMP_STEP * Math.max(Math.floor(a / TEMP_STEP), Math.floor(b / TEMP_STEP))} K`;
    g.lineWidth = 3;
    g.strokeStyle = 'rgba(255,255,255,0.75)';
    g.strokeText(text, x0 + i0, y0 + j);
    g.fillStyle = '#1a1d26';
    g.fillText(text, x0 + i0, y0 + j);
  }
  g.strokeStyle = colors.line;
  g.lineWidth = 1;
  g.strokeRect(x0 + 0.5, y0 + 0.5, x1 - x0 - 1, y1 - y0 - 1);
  g.fillStyle = colors.dim;
  heightAxis(g, x0, y0, y1);
  g.textBaseline = 'top';
  for (const [deg, name] of [[-60, '60°S'], [-30, '30°S'], [0, '0°'], [30, '30°N'], [60, '60°N']] as const) g.fillText(name, x0 + (x1 - x0) * (deg / 180 + 0.5), y1 + 4);
  // The color scale.
  const cx = x1 + 8;
  for (let j = 0; j < ny; j++) {
    const c = sampleColormap('coolwarm', 1 - j / (ny - 1));
    g.fillStyle = `rgb(${c.map(Math.round).join(',')})`;
    g.fillRect(cx, y0 + j, 8, 1.5);
  }
  g.fillStyle = colors.dim;
  g.textAlign = 'left';
  g.textBaseline = 'middle';
  for (const [t, v] of [[0, most], [0.5, 0], [1, -most]] as const) g.fillText(`${v}`, cx + 12, y0 + 4 + t * (y1 - y0 - 8));
  g.fillText('m/s', cx + 12, y0 + 16);
}

/** The mean wind east of one layer of fluid against latitude, north up. `speed`: m/s to a code unit. */
export function drawZonalWind(canvas: HTMLCanvasElement, wind: Float32Array, speed: number, colors: AirColors) {
  const r = readyCanvas(canvas);
  if (!r) return;
  const { g, w, h } = r;
  const [x0, y0, x1, y1] = [34, 6, w - 12, h - 18];
  let [lo, hi] = [0, 0];
  for (const v of wind) if (!Number.isNaN(v)) [lo, hi] = [Math.min(lo, v * speed), Math.max(hi, v * speed)];
  // (Ends of the scale that hold the wind both ways, and always zero.)
  const end = roundUp(Math.max(hi, -lo, 1));
  lo = lo < -0.02 * end ? -roundUp(-lo) : 0;
  hi = hi > 0.02 * end ? roundUp(hi) : 0;
  const x = (v: number) => x0 + ((x1 - x0) * (v - lo)) / (hi - lo);
  const y = (lat: number) => y1 - (y1 - y0) * (lat / 180 + 0.5);
  const rule = (a: [number, number], b: [number, number]) => {
    g.beginPath();
    g.moveTo(...a);
    g.lineTo(...b);
    g.stroke();
  };
  g.strokeStyle = colors.line;
  g.lineWidth = 1;
  g.strokeRect(x0 + 0.5, y0 + 0.5, x1 - x0 - 1, y1 - y0 - 1);
  g.fillStyle = colors.dim;
  g.textAlign = 'right';
  g.textBaseline = 'middle';
  for (const [lat, name] of [[60, '60°N'], [30, '30°N'], [0, '0°'], [-30, '30°S'], [-60, '60°S']] as const) {
    rule([x0, y(lat)], [x1, y(lat)]);
    g.fillText(name, x0 - 3, y(lat));
  }
  g.textBaseline = 'top';
  if (lo <= 0) {
    g.textAlign = 'left';
    g.fillText(`${lo}`, x0, y1 + 4);
  }
  g.textAlign = 'right';
  g.fillText(`${hi} m/s`, x1, y1 + 4);
  g.textAlign = 'center';
  if (x(0) > x0 + 30 && x(0) < x1 - 50) g.fillText('0', x(0), y1 + 4);
  g.strokeStyle = colors.dim;
  rule([x(0), y0], [x(0), y1]);
  g.strokeStyle = COLUMN_COLORS.wind;
  g.lineWidth = 1.5;
  g.beginPath();
  let on = false;
  wind.forEach((v, b) => {
    if (Number.isNaN(v)) return;
    const at: [number, number] = [x(v * speed), y(((b + 0.5) / wind.length - 0.5) * 180)];
    if (on) g.lineTo(...at);
    else g.moveTo(...at);
    on = true;
  });
  g.stroke();
}

function heightAxis(g: CanvasRenderingContext2D, x0: number, y0: number, y1: number) {
  g.textAlign = 'right';
  g.textBaseline = 'middle';
  for (let z = 0; z <= 20; z += 5) g.fillText(z === 20 ? '20 km' : String(z), x0 - 3, Math.min(y1 - 4, y1 - (y1 - y0) * (z / AIR_TOP)));
}

/** The air over one place against height: its temperature and its wind speed, with an arrow for where each wind blows. */
export function drawAirColumn(canvas: HTMLCanvasElement, c: AirColumn, speed: number, level: { by: 'pressure' | 'height'; at: number }, colors: AirColors) {
  const r = readyCanvas(canvas);
  if (!r) return;
  const { g, w, h } = r;
  const [x0, y0, x1, y1] = [32, 16, w - 26, h - 16];
  const y = (z: number) => y1 - ((y1 - y0) * z) / AIR_TOP;
  const wind = c.east.map((e, k) => Math.hypot(e, c.north[k]) * speed);
  const shown = c.height.map((z, k) => k).filter((k) => c.height[k] <= AIR_TOP);
  const most = roundUp(Math.max(10, ...shown.map((k) => wind[k])));
  const Ts = shown.map((k) => c.temperature[k]);
  const lo = Math.floor(Math.min(...Ts) / 20) * 20;
  const hi = Math.max(lo + 20, Math.ceil(Math.max(...Ts) / 20) * 20);
  g.strokeStyle = colors.line;
  g.strokeRect(x0 + 0.5, y0 + 0.5, x1 - x0 - 1, y1 - y0 - 1);
  g.fillStyle = colors.dim;
  heightAxis(g, x0, y0, y1);
  // The level the view is cut at.
  let z = level.at;
  if (level.by === 'pressure') {
    const k = c.pressure.findIndex((p) => p >= level.at);
    z = k < 0 ? c.height[c.height.length - 1] : k === 0 ? c.height[0] : c.height[k - 1] + ((c.height[k] - c.height[k - 1]) * Math.log(level.at / c.pressure[k - 1])) / Math.log(c.pressure[k] / c.pressure[k - 1]);
  }
  if (z >= 0 && z <= AIR_TOP) {
    g.setLineDash([3, 3]);
    g.beginPath();
    g.moveTo(x0, y(z));
    g.lineTo(x1, y(z));
    g.stroke();
    g.setLineDash([]);
  }
  const curve = (v: (k: number) => number, color: string) => {
    g.strokeStyle = color;
    g.lineWidth = 1.5;
    g.beginPath();
    shown.forEach((k, i) => (i ? g.lineTo(x0 + (x1 - x0) * v(k), y(c.height[k])) : g.moveTo(x0 + (x1 - x0) * v(k), y(c.height[k]))));
    g.stroke();
  };
  curve((k) => (c.temperature[k] - lo) / (hi - lo), COLUMN_COLORS.temperature);
  curve((k) => wind[k] / most, COLUMN_COLORS.wind);
  // Arrows at the right, one each 2.5 km: up is north.
  g.strokeStyle = COLUMN_COLORS.wind;
  g.lineWidth = 1.2;
  let next = 0.5;
  for (const k of [...shown].reverse()) {
    if (c.height[k] < next) continue;
    next = c.height[k] + 2.5;
    const s = Math.hypot(c.east[k], c.north[k]);
    if (!(s * speed > 0.5)) continue;
    const [dx, dy] = [(7 * c.east[k]) / s, (-7 * c.north[k]) / s];
    const [px, py] = [x1 + 13, y(c.height[k])];
    g.beginPath();
    g.moveTo(px - dx, py - dy);
    g.lineTo(px + dx, py + dy);
    g.moveTo(px + dx - 0.5 * dx + 0.35 * dy, py + dy - 0.5 * dy - 0.35 * dx);
    g.lineTo(px + dx, py + dy);
    g.lineTo(px + dx - 0.5 * dx - 0.35 * dy, py + dy - 0.5 * dy + 0.35 * dx);
    g.stroke();
  }
  // Each curve's own scale: temperature along the bottom, wind along the top.
  const scale = (yy: number, base: CanvasTextBaseline, a: string, b: string, color: string) => {
    g.fillStyle = color;
    g.textBaseline = base;
    g.textAlign = 'left';
    g.fillText(a, x0, yy);
    g.textAlign = 'right';
    g.fillText(b, x1, yy);
  };
  scale(y1 + 4, 'top', `${lo} K`, `${hi} K`, COLUMN_COLORS.temperature);
  scale(y0 - 4, 'bottom', 'wind 0', `${most} m/s`, COLUMN_COLORS.wind);
}
