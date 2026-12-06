// Packing and unpacking the live stream's frames (plans/live-stream.md, section 2.2): a block's
// variable goes out as SAME when the viewer's copy is still within the error allowed, as one
// number when the block is uniform to within it, and otherwise as integers of `bits` bits
// spanning the block's own range, in log2 for positive variables. The error allowed, for each
// variable of a frame, is its range over the whole frame over 2^bits (in the transform), or less
// where a viewer's colour range needs less (displayStep), so every value a viewer holds is
// within that of the run's, whichever kind of record brought it. The integers' step is the
// block's range over 2^bits - 1, but no finer than twice the error allowed (a smooth block's
// integers then span less than `bits` bits, and compress to less): unless the viewers show a
// field computed from the variable, where it is the block's own (StreamRequest.ranges).
import { blockKey, HEAD, joinFrame, PRED, QUANT, RAW, SAME, splitFrame, UNIFORM, type FrameJson } from './wire.js';

/** Variables sent as log2 of the value when positive everywhere in a frame. */
const LOG_VARS = new Set(['rho', 'press']);

/**
 * Per variable, the colour ranges viewers show it in, as [lo, hi, log] (log 1: a log scale), in
 * the variable's own units; null where a viewer shows a field computed from it. A variable not
 * listed may go out to the frame's error allowed; with no ranges at all, every variable goes out
 * as precisely as its block's range allows (a relay or viewer from before ranges).
 */
export type ShowRanges = Record<string, [number, number, number][] | null>;

/**
 * The error allowed in variable `v` (in its transform: log2 when `log`) for the viewers to see no
 * steps in their colours: `levels` levels across each one's colour range, at the end of the range
 * where the transform is coarsest. -1: as precisely as each block's range allows (a computed
 * field, or a range that says nothing); Infinity: no viewer shows it (the frame's error allowed).
 */
export function displayStep(ranges: ShowRanges | undefined, v: string, log: boolean, levels: number): number {
  if (!ranges) return -1;
  if (!(v in ranges)) return Infinity;
  const list = ranges[v];
  if (!list) return -1;
  let e = Infinity;
  for (const [a, b, d] of list) {
    const shown = !!d;
    if (!(b > a) || (shown && !(a > 0))) return -1;
    const width = shown ? Math.log2(b) - Math.log2(a) : b - a;
    if (!(width > 0) || !Number.isFinite(width)) return -1;
    const step = width / levels;
    // A log scale of a variable sent as it is: finest at the bottom of the range; a linear
    // scale of one sent in log2: at the top.
    const x = shown === log ? step : log ? (b > 0 ? step / (b * Math.LN2) : -1) : step * a * Math.LN2;
    if (!(x > 0)) return -1;
    e = Math.min(e, x);
  }
  return e;
}

/** Blocks of a merged mesh with their variables (io/view.ts ViewBatch). */
export interface FrameBlocks {
  levels: Int32Array;
  locations: Int32Array;
  data: Record<string, Float32Array>;
}

/** What a frame says besides its blocks. */
export type FrameInfo = Pick<FrameJson, 'time' | 'steps' | 'level' | 'fileLevel' | 'caps' | 'nodes' | 'regions' | 'inner'>;

const keyOf = (b: FrameBlocks, i: number) => blockKey(b.levels[i], b.locations[3 * i], b.locations[3 * i + 1], b.locations[3 * i + 2]);

/** The job's side: frames from merged blocks, remembering what was sent so unchanged blocks go out as SAME. */
export class FrameEncoder {
  /** per block and variable ("key|var"), the values (in the transform) a viewer holds */
  private held = new Map<string, Float32Array>();
  /** per variable, whether it went out in log2 last */
  private wasLog = new Map<string, boolean>();
  /** what the last frame held, by kind: for the runner's log */
  last = { same: 0, uniform: 0, quant: 0, raw: 0, bytes: 0 };

  /** Forget what was sent: the next frame is all explicit (a new relay, a new mesh). */
  reset() {
    this.held.clear();
    this.wasLog.clear();
  }

  /** `counter`: the frames' sequence, shared with another encoder of the same stream (stream/gpu_pack.ts). */
  constructor(private counter = { seq: 0 }) {}

  /**
   * `predict`: the blocks' rows (cells across x) to send integers predicted (PRED records), or 0
   * (QUANT). `ranges`: the colour ranges viewers show the variables in (ShowRanges).
   */
  encode(blocks: FrameBlocks, vars: string[], bits: number, info: FrameInfo, predict = 0, ranges?: ShowRanges): Uint8Array {
    const n = blocks.levels.length;
    const cells = n ? blocks.data[vars[0]].length / n : 0;
    const keys = Array.from({ length: n }, (_, i) => keyOf(blocks, i));
    const raw = !(bits >= 1 && bits <= 16);
    const L = raw ? 0 : 2 ** bits - 1;
    const planes = bits <= 8 ? 1 : 2;
    const counts = { same: 0, uniform: 0, quant: 0, raw: 0, bytes: 0 };
    const logs: boolean[] = [];
    // Records per variable, then laid out block by block.
    const perVar: Uint8Array[][] = [];
    for (const v of vars) {
      const src = blocks.data[v];
      if (!src || src.length !== n * cells) throw new Error(`the frame's "${v}" does not have ${n} blocks of ${cells} cells`);
      let min = Infinity;
      for (let c = 0; c < src.length; c++) if (src[c] < min) min = src[c];
      const log = LOG_VARS.has(v) && min > 0;
      logs.push(log);
      if (this.wasLog.get(v) !== log) for (const k of keys) this.held.delete(`${k}|${v}`);
      this.wasLog.set(v, log);
      const x = log ? src.map(Math.log2) : src;
      let gmin = Infinity;
      let gmax = -Infinity;
      for (let c = 0; c < x.length; c++) {
        if (x[c] < gmin) gmin = x[c];
        if (x[c] > gmax) gmax = x[c];
      }
      const frameEps = raw || !(gmax > gmin) ? 0 : (gmax - gmin) / (L + 1);
      // The viewers' colours: as precisely as each block allows (own), or to the error allowed.
      const shown = raw ? -1 : displayStep(ranges, v, log, L + 1);
      const own = shown < 0;
      const eps = own ? frameEps : Math.min(frameEps, shown);
      const recs: Uint8Array[] = [];
      for (let i = 0; i < n; i++) {
        const cur = x.subarray(i * cells, (i + 1) * cells);
        const hk = `${keys[i]}|${v}`;
        const held = this.held.get(hk);
        let lo = Infinity;
        let hi = -Infinity;
        let finite = true;
        for (let c = 0; c < cells; c++) {
          const a = cur[c];
          if (!Number.isFinite(a)) finite = false;
          if (a < lo) lo = a;
          if (a > hi) hi = a;
        }
        if (held && finite && !raw) {
          let worst = 0;
          for (let c = 0; c < cells && worst <= eps; c++) worst = Math.max(worst, Math.abs(cur[c] - held[c]));
          if (worst <= eps) {
            recs.push(head(SAME, 0, 0, 0, 0));
            counts.same++;
            continue;
          }
        }
        if (!finite || raw) {
          const r = new Uint8Array(HEAD + 4 * cells);
          r.set(head(RAW, 4, 32, 0, 0));
          const b = new Uint8Array(cur.slice().buffer);
          for (let c = 0; c < cells; c++) for (let p = 0; p < 4; p++) r[HEAD + p * cells + c] = b[4 * c + p];
          recs.push(r);
          this.held.set(hk, cur.slice());
          counts.raw++;
          continue;
        }
        if (hi - lo <= eps) {
          const mid = Math.fround((lo + hi) / 2);
          recs.push(head(UNIFORM, 0, bits, mid, mid));
          this.held.set(hk, new Float32Array(cells).fill(mid));
          counts.uniform++;
          continue;
        }
        // (No finer than twice the error allowed: the record's top widened to say so.)
        const flo = Math.fround(lo);
        const fhi = own ? Math.fround(hi) : Math.fround(flo + Math.max((hi - lo) / L, 2 * eps) * L);
        const r = new Uint8Array(HEAD + planes * cells);
        r.set(head(QUANT, planes, bits, flo, fhi));
        const keep = new Float32Array(cells);
        const scale = L / (fhi - flo);
        const step = (fhi - flo) / L;
        for (let c = 0; c < cells; c++) {
          const q = Math.max(0, Math.min(L, Math.round((cur[c] - flo) * scale)));
          r[HEAD + c] = q & 255;
          if (planes === 2) r[HEAD + cells + c] = q >> 8;
          keep[c] = flo + q * step;
        }
        if (predict) predictRecord(r, cells, predict);
        recs.push(r);
        this.held.set(hk, keep);
        counts.quant++;
      }
      perVar.push(recs);
    }
    // What a viewer holds of blocks no longer in the mesh is gone.
    const live = new Set(keys);
    for (const hk of this.held.keys()) if (!live.has(hk.slice(0, hk.lastIndexOf('|')))) this.held.delete(hk);
    const records: Uint8Array[] = [];
    for (let i = 0; i < n; i++) for (let k = 0; k < vars.length; k++) records.push(perVar[k][i]);
    const json: FrameJson = {
      ...info,
      seq: ++this.counter.seq,
      cells,
      vars,
      log: logs,
      bits,
      levels: Array.from(blocks.levels),
      locations: Array.from(blocks.locations),
    };
    const out = joinFrame(json, records);
    counts.bytes = out.length;
    this.last = counts;
    return out;
  }
}

function head(kind: number, planes: number, bits: number, lo: number, hi: number): Uint8Array {
  const r = new Uint8Array(HEAD);
  const dv = new DataView(r.buffer);
  r[0] = kind;
  r[1] = planes;
  dv.setUint16(2, bits, true);
  dv.setFloat32(4, lo, true);
  dv.setFloat32(8, hi, true);
  return r;
}

/**
 * The median predictor of LOCO-I for cell `c` of a block whose rows are `row` cells long, from
 * the integers before it: the left cell on the first row, the cell above at a row's start, else
 * the median of left, up and left + up - up-left. (In 3D a slice's first row predicts from the
 * last row of the slice before: rows run on across slices.)
 */
function med(q: Uint16Array, c: number, row: number): number {
  const x = c % row;
  if (c < row) return x ? q[c - 1] : 0;
  if (!x) return q[c - row];
  const a = q[c - 1];
  const b = q[c - row];
  const d = q[c - row - 1];
  if (d >= Math.max(a, b)) return Math.min(a, b);
  if (d <= Math.min(a, b)) return Math.max(a, b);
  return a + b - d;
}

/**
 * A QUANT record (`cells` cells, rows `row` long) made PRED in place: each integer replaced by
 * its difference from med() modulo 2^bits, zigzagged so that small differences either way are
 * small numbers (0, -1, 1, -2 as 0, 1, 2, 3), which still fit in `bits` bits. As stream/quant.wgsl
 * qpred does on the GPU.
 */
export function predictRecord(r: Uint8Array, cells: number, row: number) {
  const planes = r[1];
  const bits = r[2] | (r[3] << 8);
  const q = new Uint16Array(cells);
  for (let c = 0; c < cells; c++) q[c] = planes === 2 ? r[HEAD + c] | (r[HEAD + cells + c] << 8) : r[HEAD + c];
  const mask = 2 ** bits - 1;
  const half = 2 ** (bits - 1);
  for (let c = 0; c < cells; c++) {
    const d = (q[c] - med(q, c, row)) & mask;
    const z = d < half ? 2 * d : 2 * (mask + 1 - d) - 1;
    r[HEAD + c] = z & 255;
    if (planes === 2) r[HEAD + cells + c] = z >> 8;
  }
  r[0] = PRED;
  r[2] = bits;
  r[3] = row;
}

/** One record's values in the transform, into `out`; false for SAME (out untouched). */
export function decodeRecord(bytes: Uint8Array, cells: number, out: Float32Array): boolean {
  const dv = new DataView(bytes.buffer, bytes.byteOffset, bytes.byteLength);
  const kind = bytes[0];
  if (kind === SAME) return false;
  const lo = dv.getFloat32(4, true);
  if (kind === UNIFORM) {
    out.fill(lo);
    return true;
  }
  if (kind === RAW) {
    const b = new Uint8Array(4 * cells);
    for (let c = 0; c < cells; c++) for (let p = 0; p < 4; p++) b[4 * c + p] = bytes[HEAD + p * cells + c];
    out.set(new Float32Array(b.buffer));
    return true;
  }
  if (kind !== QUANT && kind !== PRED) throw new Error(`a stream record of unknown kind ${kind}`);
  const planes = bytes[1];
  const bits = bytes[2];
  const L = 2 ** bits - 1;
  const step = (dv.getFloat32(8, true) - lo) / L;
  if (kind === QUANT) {
    for (let c = 0; c < cells; c++) {
      const q = planes === 2 ? bytes[HEAD + c] | (bytes[HEAD + cells + c] << 8) : bytes[HEAD + c];
      out[c] = lo + q * step;
    }
    return true;
  }
  // Undo predictRecord, cell by cell (each prediction needs the integers before it).
  const row = bytes[3];
  if (!row) throw new Error('a predicted stream record without its row length');
  // (med() inlined, row by row, the neighbours carried along: this runs for every cell of every
  // frame a viewer is sent.)
  const q = new Uint16Array(cells);
  const hiAt = planes === 2 ? HEAD + cells : -1;
  const M = L + 1;
  for (let c0 = 0; c0 < cells; c0 += row) {
    let a = 0; // the cell to the left (decoded)
    let e = 0; // the cell up-left
    for (let x = 0; x < row; x++) {
      const c = c0 + x;
      const z = hiAt < 0 ? bytes[HEAD + c] : bytes[HEAD + c] | (bytes[hiAt + c] << 8);
      const d = z & 1 ? M - ((z + 1) >> 1) : z >> 1;
      let p: number;
      if (c0 === 0) p = a;
      else {
        const b = q[c - row];
        if (x === 0) p = b;
        else if (a < b) p = e >= b ? a : e <= a ? b : a + b - e;
        else p = e >= a ? b : e <= b ? a : a + b - e;
        e = b;
      }
      a = (p + d) & L;
      q[c] = a;
      out[c] = lo + a * step;
    }
  }
  return true;
}

/**
 * The viewer's side: the values of every block and variable it holds, updated frame by frame,
 * and from each frame the blocks that changed with all their variables (to bake: AmrSim.bake
 * needs every variable of a block it bakes).
 */
export class FrameDecoder {
  /** per block key, per variable, the values (the variable's own, not the transform) */
  private held = new Map<string, Map<string, Float32Array>>();
  /** the frame the values are of (0: none) */
  seq = 0;
  /** the variables held */
  vars: string[] = [];
  /** the mesh held (meshKey) */
  mesh = '';
  /** the mesh's blocks in order, as the last frame listed them */
  private order: { levels: number[]; locations: number[] } = { levels: [], locations: [] };

  /** Every block held, with every variable held: to bake another field from. */
  all(): FrameBlocks {
    const n = this.order.levels.length;
    let cells = 0;
    const out: FrameBlocks = { levels: Int32Array.from(this.order.levels), locations: Int32Array.from(this.order.locations), data: {} };
    for (let i = 0; i < n; i++) {
      const blk = this.held.get(blockKey(this.order.levels[i], this.order.locations[3 * i], this.order.locations[3 * i + 1], this.order.locations[3 * i + 2]))!;
      for (const v of this.vars) {
        const a = blk.get(v)!;
        cells = a.length;
        (out.data[v] ??= new Float32Array(n * cells)).set(a, i * cells);
      }
    }
    return out;
  }

  reset() {
    this.held.clear();
    this.seq = 0;
    this.vars = [];
    this.mesh = '';
    this.order = { levels: [], locations: [] };
  }

  /**
   * Take a frame: returns its JSON and the blocks with any variable changed, every variable
   * given. A frame whose SAME records refer to what is not held (another mesh, a variable not
   * held) is refused: fetch it whole.
   */
  decode(bytes: Uint8Array): { json: FrameJson; changed: FrameBlocks } {
    const { json, records } = splitFrame(bytes);
    const n = json.levels.length;
    const cells = json.cells;
    // (Another mesh keeps the blocks it shares with the one held: SAME refers to them.)
    this.mesh = meshKey(json);
    const changed: number[] = [];
    const tmp = new Float32Array(cells);
    for (let i = 0; i < n; i++) {
      const key = blockKey(json.levels[i], json.locations[3 * i], json.locations[3 * i + 1], json.locations[3 * i + 2]);
      let blk = this.held.get(key);
      if (!blk) this.held.set(key, (blk = new Map()));
      let any = false;
      json.vars.forEach((v, k) => {
        const rec = records[i * json.vars.length + k];
        if (!decodeRecord(rec.bytes, cells, tmp)) {
          if (!blk.has(v)) throw new Error(`a frame's block ${key} says "${v}" is unchanged, but none is held: fetch it whole`);
          return;
        }
        const a = blk.get(v) ?? new Float32Array(cells);
        if (json.log[k]) for (let c = 0; c < cells; c++) a[c] = 2 ** tmp[c];
        else a.set(tmp);
        blk.set(v, a);
        any = true;
      });
      if (any) changed.push(i);
    }
    // Blocks of the last mesh not in this one; variables no longer sent.
    const live = new Set(json.levels.map((_, i) => blockKey(json.levels[i], json.locations[3 * i], json.locations[3 * i + 1], json.locations[3 * i + 2])));
    for (const [k, blk] of this.held) {
      if (!live.has(k)) this.held.delete(k);
      else for (const v of blk.keys()) if (!json.vars.includes(v)) blk.delete(v);
    }
    this.seq = json.seq;
    this.vars = json.vars.slice();
    this.order = { levels: json.levels, locations: json.locations };
    const m = changed.length;
    const out: FrameBlocks = { levels: new Int32Array(m), locations: new Int32Array(3 * m), data: {} };
    for (const v of json.vars) out.data[v] = new Float32Array(m * cells);
    changed.forEach((i, j) => {
      out.levels[j] = json.levels[i];
      out.locations.set(json.locations.slice(3 * i, 3 * i + 3), 3 * j);
      const blk = this.held.get(blockKey(json.levels[i], json.locations[3 * i], json.locations[3 * i + 1], json.locations[3 * i + 2]))!;
      for (const v of json.vars) out.data[v].set(blk.get(v)!, j * cells);
    });
    return { json, changed: out };
  }
}

/** A mesh as a string: what a frame's SAME records need the viewer to hold. */
export const meshKey = (j: Pick<FrameJson, 'levels' | 'locations'>) => `${j.levels.join(',')};${j.locations.join(',')}`;
