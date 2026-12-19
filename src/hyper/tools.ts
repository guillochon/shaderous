// The page's tools in a box of more than three dimensions (src/hyper/sim_n.ts): the brush that
// adds or removes gas, sets its velocity or scales its temperature, the obstacle drawn on the
// screen, and the query tool's tracers. The page works in the 3D box it draws, the cut through
// the grid; these turn its points and velocities into the grid's D axes and back. A point of the
// cut is the point of the grid the cut samples there: x and w turned about the middle cell by the
// cut's tilt, the cut's own place along every other axis past z. A drawn obstacle runs through
// every axis past z (src/hyper/gen.ts, the brush pass).
import { MAX_OUTLINE_VERTICES, type BrushOp } from '../sim';
import { PF_DEAD, PF_FIXED, PF_GONE, PF_TOOL, PF_WITH_GAS } from '../particles/particles';
import { HYPER_BRUSH_BYTES, HYPER_TRACERS, TRACER_BYTES } from './gen';

/** Where the cut lies in the grid. */
export interface CutGeometry {
  D: number;
  sides: readonly number[];
  /** the cut's cell along each axis past z */
  cutAt: readonly number[];
  /** the cut's x turned toward w, in degrees */
  tilt: number;
  /** cell side, and the drawn box's low corner (code units) */
  dx: number;
  lo: readonly number[];
}

const BRUSH_KINDS = ['mass', 'velocity', 'temperature', 'obstacle'] as const;
/** Whether a brush is one the box takes. */
export const hyperBrushes = (op: BrushOp): boolean => (BRUSH_KINDS as readonly string[]).includes(op.kind);

const cosSin = (tilt: number): [number, number] => {
  const t = (tilt * Math.PI) / 180;
  // (Exact at 0 and 90 degrees, as the cut pass has them.)
  return tilt === 0 ? [1, 0] : tilt === 90 ? [0, 1] : [Math.cos(t), Math.sin(t)];
};

/** A point of the cut, as a cell index along each drawn axis (centers at whole numbers), to the grid's, in cells from its low corner. */
function cutToGrid(g: CutGeometry, idx: readonly number[]): number[] {
  const [ct, st] = cosSin(g.tilt);
  const mid = Math.floor(g.sides[0] / 2);
  const s = idx[0] - mid;
  return [...Array(g.D).keys()].map((a) => {
    if (a === 0) return g.D > 3 ? mid + s * ct + 0.5 : idx[0] + 0.5;
    if (a < 3) return idx[a] + 0.5;
    if (a === 3) return g.cutAt[0] + s * st + 0.5;
    return g.cutAt[a - 3] + 0.5;
  });
}

/** A point of the grid, in cells from its low corner, to the cut's drawn axes, as cell indices: along x where the cut crosses its x (or, turned all the way to w, its w). */
function gridToCut(g: CutGeometry, x: readonly number[]): number[] {
  const [ct, st] = cosSin(g.tilt);
  const mid = Math.floor(g.sides[0] / 2);
  const out = [0, 1, 2].map((a) => (a < g.D ? x[a] - 0.5 : 0));
  if (g.D > 3 && g.tilt) {
    const s = ct > 0.05 ? (x[0] - 0.5 - mid) / ct : (x[3] - 0.5 - g.cutAt[0]) / st;
    out[0] = mid + s;
  }
  return out;
}

/** A velocity along the drawn axes to the grid's, and back. */
const velToGrid = (g: CutGeometry, v: readonly number[]): number[] => {
  const [ct, st] = cosSin(g.tilt);
  return [...Array(g.D).keys()].map((a) => (a === 0 ? (g.D > 3 ? v[0] * ct : v[0]) : a < 3 ? v[a] ?? 0 : a === 3 ? v[0] * st : 0));
};
const velToCut = (g: CutGeometry, v: readonly number[]): number[] => {
  const [ct, st] = cosSin(g.tilt);
  return [g.D > 3 ? v[0] * ct + v[3] * st : v[0], v[1] ?? 0, v[2] ?? 0];
};

/** The brush pass's uniform (src/hyper/gen.ts HBrush) for one of the page's brushes. */
export function packHyperBrush(op: BrushOp, g: CutGeometry): ArrayBuffer {
  const buf = new ArrayBuffer(HYPER_BRUSH_BYTES);
  const f = new Float32Array(buf);
  const u = new Uint32Array(buf);
  const n0 = g.sides[0];
  // (The brush's center in fractions of the drawn box: its cells, then the grid's.)
  const center = cutToGrid(g, op.pos.map((p, a) => p * (a < g.D ? g.sides[a] : 1) - 0.5));
  f.set(center, 0);
  f.set(velToGrid(g, op.vel), 8);
  f[16] = op.radius * n0;
  f[17] = op.softness;
  u[18] = BRUSH_KINDS.indexOf(op.kind as (typeof BRUSH_KINDS)[number]);
  f[19] = op.amount;
  u[20] = op.atRest ? 1 : 0;
  const [ct, st] = cosSin(g.tilt);
  f[22] = ct;
  f[23] = st;
  if (op.outline) {
    const poly = (op.outline.polygon ?? []).slice(0, 2 * MAX_OUTLINE_VERTICES);
    u[21] = poly.length / 2;
    f.set(op.outline.matrix, 24);
    f.set(op.outline.ellipse ?? [0, 0, 1, 1], 40);
    f.set(poly, 44);
  }
  return buf;
}

/**
 * The query tool's tracers (Simulation.tools): up to HYPER_TRACERS points of the grid, each held,
 * carried by the gas or moved by the uniform field alone (the tracers' pass in src/hyper/gen.ts).
 * Slots are not used again until the run is reset, as the uniform grid's.
 */
export class HyperTracers {
  readonly buffer: GPUBuffer;
  /** Slots used since the last reset. */
  count = 0;
  constructor(
    private readonly device: GPUDevice,
    private readonly geometry: () => CutGeometry,
  ) {
    this.buffer = device.createBuffer({ label: 'D-dim tracers', size: HYPER_TRACERS * TRACER_BYTES, usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST | GPUBufferUsage.COPY_SRC });
  }

  /** Take every tracer out. */
  clear() {
    this.count = 0;
    this.device.queue.writeBuffer(this.buffer, 0, new Uint8Array(HYPER_TRACERS * TRACER_BYTES));
  }

  /** A tracer held at `pos` (code units of the drawn box): its slot, or -1 if the run holds no more. */
  async addTool(pos: readonly number[]): Promise<number> {
    if (this.count >= HYPER_TRACERS) return -1;
    const g = this.geometry();
    const slot = this.count++;
    const f = new Float32Array(TRACER_BYTES / 4);
    const u = new Uint32Array(f.buffer);
    f.set(cutToGrid(g, [0, 1, 2].map((a) => (a < g.D ? ((pos[a] ?? 0) - g.lo[a]) / g.dx - 0.5 : 0))), 0);
    u[16] = PF_TOOL | PF_FIXED;
    this.device.queue.writeBuffer(this.buffer, slot * TRACER_BYTES, f);
    return slot;
  }

  private setFlags(slot: number, flags: number) {
    if (slot < 0 || slot >= this.count) return;
    this.device.queue.writeBuffer(this.buffer, slot * TRACER_BYTES + 64, new Uint32Array([flags]));
  }

  /** Hold a tracer, or let it go: carried by the gas (`withGas`) or moved by the field alone. */
  setToolFixed(slot: number, fixed: boolean, withGas = false) {
    this.setFlags(slot, PF_TOOL | (fixed ? PF_FIXED : 0) | (withGas && !fixed ? PF_WITH_GAS : 0));
  }

  /** A tracer taken out of the run. */
  removeTool(slot: number) {
    this.setFlags(slot, PF_TOOL | PF_DEAD | PF_GONE);
  }

  /** A tracer as it is now, on the drawn axes: position (code units), velocity, flags; and its place along the axes past z. */
  async readSlot(slot: number): Promise<{ pos: number[]; vel: number[]; mass: number; flags: number; past: number[] } | null> {
    if (slot < 0 || slot >= this.count) return null;
    const d = this.device;
    const buf = d.createBuffer({ size: TRACER_BYTES, usage: GPUBufferUsage.COPY_DST | GPUBufferUsage.MAP_READ });
    try {
      const enc = d.createCommandEncoder();
      enc.copyBufferToBuffer(this.buffer, slot * TRACER_BYTES, buf, 0, TRACER_BYTES);
      d.queue.submit([enc.finish()]);
      await buf.mapAsync(GPUMapMode.READ);
      const f = new Float32Array(buf.getMappedRange().slice(0));
      const flags = new Uint32Array(f.buffer)[16];
      const g = this.geometry();
      const x = [...f.subarray(0, g.D)];
      const idx = gridToCut(g, x);
      return {
        pos: idx.map((i, a) => (a < Math.min(g.D, 3) ? (i + 0.5) * g.dx + g.lo[a] : 0)),
        vel: velToCut(g, [...f.subarray(8, 8 + g.D)]),
        mass: 0,
        flags,
        past: x.slice(3).map((xi, j) => (xi - g.sides[3 + j] / 2) * g.dx),
      };
    } catch {
      return null;
    } finally {
      buf.destroy();
    }
  }

  destroy() {
    this.buffer.destroy();
  }
}
