// Packing and unpacking the live stream's frames (plans/live-stream.md, section 2.2): a block's
// variable goes out as SAME when the viewer's copy is still within the error allowed, as one
// number when the block is uniform to within it, and otherwise as integers of `bits` bits
// spanning the block's own range, in log2 for positive variables. The error allowed, for each
// variable of a frame, is its range over the whole frame over 2^bits (in the transform), so
// every value a viewer holds is within that of the run's, whichever kind of record brought it.
import { blockKey, HEAD, joinFrame, QUANT, RAW, SAME, splitFrame, UNIFORM, type FrameJson } from './wire.js';

/** Variables sent as log2 of the value when positive everywhere in a frame. */
const LOG_VARS = new Set(['rho', 'press']);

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

  encode(blocks: FrameBlocks, vars: string[], bits: number, info: FrameInfo): Uint8Array {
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
      const eps = raw || !(gmax > gmin) ? 0 : (gmax - gmin) / (L + 1);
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
        const flo = Math.fround(lo);
        const fhi = Math.fround(hi);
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
  if (kind !== QUANT) throw new Error(`a stream record of unknown kind ${kind}`);
  const planes = bytes[1];
  const L = 2 ** dv.getUint16(2, true) - 1;
  const step = (dv.getFloat32(8, true) - lo) / L;
  for (let c = 0; c < cells; c++) {
    const q = planes === 2 ? bytes[HEAD + c] | (bytes[HEAD + cells + c] << 8) : bytes[HEAD + c];
    out[c] = lo + q * step;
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
