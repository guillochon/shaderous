// The live stream's frame container (plans/live-stream.md), shared by the job's page that packs
// frames (stream/codec.ts), the relay that stores and serves them (tools/stream/relay.mjs, plain
// Node, hence plain JavaScript here) and the viewer that unpacks them.
//
// A frame: the magic "SHF1", the length of a JSON part in bytes (u32), the JSON (UTF-8), zero
// bytes to a multiple of 4, then one record per block and variable, blocks in the order the
// JSON's `levels` lists them and, within a block, variables in the order of its `vars`. The JSON
// says how many cells a block has (`cells`). A record is a head of 12 bytes,
//   u8 kind, u8 planes, u16 bits, f32 lo, f32 hi,
// and a payload whose length the head says:
//   SAME (0)     nothing: the value the viewer holds from the frame before still stands
//   UNIFORM (1)  nothing: every cell is `lo`
//   QUANT (2)    `planes` byte planes of `cells` bytes each (the low bytes of every cell's
//                integer, then the high bytes), integers 0 to 2^bits - 1 spanning lo to hi
//   RAW (3)      four byte planes of the cells' float32s (the same shuffle)
//   PRED (4)     as QUANT, but each integer replaced by its difference from a prediction from
//                the cells before it (stream/codec.ts predictRecord: the median predictor of
//                LOCO-I, from the left, up and up-left cells, rows `row` cells long), modulo
//                2^bits, zigzagged (0, -1, 1, -2, ...); the head's u16 says bits | row << 8
// Values are in the variable's transform (the JSON's `log`: log2 of the value, or the value).
// Byte planes compress far better than interleaved bytes (deflate, by the runner and relay), and
// predicted integers better still (the low byte of a quantized value is noise to a byte coder).

export const MAGIC = 0x31464853; // "SHF1", little-endian
export const SAME = 0;
export const UNIFORM = 1;
export const QUANT = 2;
export const RAW = 3;
export const PRED = 4;
export const HEAD = 12;

/** Bytes of a record's payload, from its kind and planes. */
export function payloadBytes(kind, planes, cells) {
  return kind === QUANT || kind === PRED ? planes * cells : kind === RAW ? 4 * cells : 0;
}

/** The part of a frame before its records: the magic, the JSON's length, the JSON, zeros to a multiple of 4. */
export function frameHead(json) {
  const text = new TextEncoder().encode(JSON.stringify(json));
  const out = new Uint8Array(8 + Math.ceil(text.length / 4) * 4);
  const dv = new DataView(out.buffer);
  dv.setUint32(0, MAGIC, true);
  dv.setUint32(4, text.length, true);
  out.set(text, 8);
  return out;
}

/** A frame from its JSON part and its records (Uint8Arrays, heads included), in order. */
export function joinFrame(json, records) {
  const head = frameHead(json);
  let size = head.length;
  for (const r of records) size += r.length;
  const out = new Uint8Array(size);
  out.set(head, 0);
  let o = head.length;
  for (const r of records) {
    out.set(r, o);
    o += r.length;
  }
  return out;
}

/**
 * A frame's JSON and its records: for each, its kind, and its bytes (head and payload, a view
 * into `bytes`), blocks in order, variables in order within each.
 */
export function splitFrame(bytes) {
  const dv = new DataView(bytes.buffer, bytes.byteOffset, bytes.byteLength);
  if (bytes.length < 8 || dv.getUint32(0, true) !== MAGIC) throw new Error('not a stream frame');
  const n = dv.getUint32(4, true);
  const json = JSON.parse(new TextDecoder().decode(bytes.subarray(8, 8 + n)));
  let o = 8 + Math.ceil(n / 4) * 4;
  const count = json.levels.length * json.vars.length;
  const records = new Array(count);
  for (let i = 0; i < count; i++) {
    if (o + HEAD > bytes.length) throw new Error('a stream frame ends inside a record');
    const kind = bytes[o];
    const size = HEAD + payloadBytes(kind, bytes[o + 1], json.cells);
    if (o + size > bytes.length) throw new Error('a stream frame ends inside a record');
    records[i] = { kind, bytes: bytes.subarray(o, o + size) };
    o += size;
  }
  return { json, records };
}

/** A block's key, from its level and position: what records of the same block share between frames. */
export const blockKey = (level, x, y, z) => `${level}/${x}/${y}/${z}`;
