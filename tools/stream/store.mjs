// The relay's memory of a run (relay.mjs): the newest record of every block and variable, and
// the gzipped replies built from them.
//
// Records stay where they came, in the frame the job sent (unpacked), rather than each copied
// out on its own: a frame of 50,000 blocks of four variables made 200,000 small copies, and the
// relay held some six times the frame (the copies, their keys, and memory freed but not given
// back). A frame stays held while records of it are the newest; once less than half of it is,
// what is left of it is copied together into one buffer, so what the store holds is at most about
// twice its records.
import zlib, { gzipSync } from 'node:zlib';
import { blockKey, SAME, splitFrame } from '../../src/stream/wire.js';

const keyAt = (j, i) => blockKey(j.levels[i], j.locations[3 * i], j.locations[3 * i + 1], j.locations[3 * i + 2]);
/** A held buffer smaller than this is never copied out (not worth a pass over the store). */
const COMPACT_MIN = 1 << 20;

export class RecordStore {
  constructor() {
    /** Block key -> { var -> { bytes, changed, chunk } }: bytes a view into chunk.buf. */
    this.blocks = new Map();
    /** Buffers records point into, with how many of their bytes are still the newest. */
    this.chunks = new Set();
    this.records = 0;
    /** The last frame taken: its records not SAME, and their bytes (the relay sizes frames by them). */
    this.lastNew = { records: 0, bytes: 0 };
  }

  clear() {
    this.blocks.clear();
    this.chunks.clear();
    this.records = 0;
  }

  /** The newest record of a block's variable (its bytes and the frame it changed in), or undefined. */
  get(key, v) {
    return this.blocks.get(key)?.[v];
  }

  has(key, v) {
    return this.get(key, v) !== undefined;
  }

  /** Bytes the store holds: its buffers whole, and the records in them. */
  held() {
    let buffers = 0;
    let live = 0;
    for (const c of this.chunks) {
      buffers += c.size;
      live += c.live;
    }
    return { buffers, live, chunks: this.chunks.size, records: this.records };
  }

  /**
   * Take a frame (unpacked bytes, held as they are: not to be changed after) of `seq`: the newest
   * record of every block and variable it lists, those it does not list dropped. Returns its JSON.
   */
  take(bytes) {
    const { json, records } = splitFrame(bytes);
    const seq = json.seq;
    const V = json.vars.length;
    const chunk = { buf: bytes, size: bytes.byteLength, live: 0 };
    // SAME for what is not held: checked first, so a frame refused changes nothing.
    for (let i = 0; i < json.levels.length; i++)
      for (let j = 0; j < V; j++)
        if (records[i * V + j].kind === SAME && !this.has(keyAt(json, i), json.vars[j]))
          throw new Error(`frame ${seq}: block ${keyAt(json, i)}|${json.vars[j]} is SAME, but the relay holds none (the job must start afresh)`);
    const next = new Map();
    let count = 0;
    let fresh = 0;
    for (let i = 0; i < json.levels.length; i++) {
      const k = keyAt(json, i);
      const old = this.blocks.get(k);
      const b = {};
      for (let j = 0; j < V; j++) {
        const v = json.vars[j];
        const rec = records[i * V + j];
        if (rec.kind === SAME) b[v] = old[v];
        else {
          b[v] = { bytes: rec.bytes, changed: seq, chunk };
          chunk.live += rec.bytes.length;
          fresh++;
          if (old?.[v]) old[v].chunk.live -= old[v].bytes.length;
        }
        count++;
      }
      // (A variable this frame does not list is dropped.)
      if (old) for (const v in old) if (!(v in b)) old[v].chunk.live -= old[v].bytes.length;
      next.set(k, b);
      this.blocks.delete(k);
    }
    // Blocks this frame does not list are dropped.
    for (const old of this.blocks.values()) for (const v in old) old[v].chunk.live -= old[v].bytes.length;
    this.blocks = next;
    this.records = count;
    this.lastNew = { records: fresh, bytes: chunk.live };
    if (chunk.live > 0) this.chunks.add(chunk);
    this.compact();
    return json;
  }

  /** Let go of buffers nothing points into, and copy out what is left of those less than half used. */
  compact() {
    const sparse = new Set();
    for (const c of this.chunks) {
      if (c.live <= 0) this.chunks.delete(c);
      else if (c.size >= COMPACT_MIN && c.live < c.size / 2) sparse.add(c);
    }
    if (!sparse.size) return;
    let size = 0;
    for (const c of sparse) size += c.live;
    const buf = new Uint8Array(size);
    const chunk = { buf, size, live: size };
    let o = 0;
    for (const b of this.blocks.values())
      for (const v in b) {
        const e = b[v];
        if (!sparse.has(e.chunk)) continue;
        buf.set(e.bytes, o);
        e.bytes = buf.subarray(o, o + e.bytes.length);
        e.chunk = chunk;
        o += e.bytes.length;
      }
    for (const c of sparse) this.chunks.delete(c);
    this.chunks.add(chunk);
  }
}

/** Pieces deflated together at most this big (each its own deflate run: the reply's raw bytes are never all in memory at once). */
const GZIP_PIECE = 4 << 20;

/**
 * The gzip of `parts` (Uint8Arrays) joined, without joining them: they are deflated a few MB at
 * a time, each run flushed to a byte boundary and not the last, then an empty last block, with
 * the CRC-32 of them all worked out as they go. Node without zlib.crc32 (before 22.2): joined
 * and gzipped whole.
 */
export function gzipParts(parts) {
  if (!zlib.crc32) {
    let n = 0;
    for (const p of parts) n += p.length;
    const all = new Uint8Array(n);
    let o = 0;
    for (const p of parts) all.set(p, o), (o += p.length);
    return gzipSync(all, { level: 1 });
  }
  const out = [Buffer.from([0x1f, 0x8b, 8, 0, 0, 0, 0, 0, 0, 0xff])];
  let crc = 0;
  let total = 0;
  let batch = [];
  let size = 0;
  const flush = () => {
    if (!size) return;
    const raw = batch.length === 1 ? batch[0] : Buffer.concat(batch, size);
    crc = zlib.crc32(raw, crc);
    total += size;
    out.push(zlib.deflateRawSync(raw, { level: 1, finishFlush: zlib.constants.Z_SYNC_FLUSH }));
    batch = [];
    size = 0;
  };
  for (const p of parts) {
    batch.push(p);
    size += p.length;
    if (size >= GZIP_PIECE) flush();
  }
  flush();
  const tail = Buffer.alloc(10);
  // The last block (fixed Huffman, empty), then CRC-32 and the length mod 2^32.
  tail[0] = 3;
  tail[1] = 0;
  tail.writeUInt32LE(crc >>> 0, 2);
  tail.writeUInt32LE(total % 2 ** 32, 6);
  out.push(tail);
  return Buffer.concat(out);
}
