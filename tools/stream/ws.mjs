// The least of a WebSocket server (RFC 6455) the relay needs, with no dependency: the opening
// handshake, frames read from a client (masked, possibly fragmented) and frames written to it
// (unmasked), ping, pong and close. No extensions: frames go out as they are (the relay sends
// them gzipped already).
import { createHash } from 'node:crypto';

const GUID = '258EAFA5-E914-47DA-95CA-C5AB0DC85B11';

/** The Sec-WebSocket-Accept value for a client's Sec-WebSocket-Key. */
export const acceptKey = (key) => createHash('sha1').update(key + GUID).digest('base64');

/** A frame as the server writes it: FIN, no mask. */
export function encodeFrame(opcode, payload) {
  const n = payload.length;
  const head = n < 126 ? Buffer.alloc(2) : n < 65536 ? Buffer.alloc(4) : Buffer.alloc(10);
  head[0] = 0x80 | opcode;
  if (n < 126) head[1] = n;
  else if (n < 65536) {
    head[1] = 126;
    head.writeUInt16BE(n, 2);
  } else {
    head[1] = 127;
    head.writeBigUInt64BE(BigInt(n), 2);
  }
  return Buffer.concat([head, payload]);
}

/**
 * Reads frames from the bytes a client sends: `push` them as they come; `onFrame(opcode,
 * payload)` gets each whole message (continuations joined) and each control frame.
 */
/** XOR `p` with the 4-byte `mask` repeated, a word at a time where the bytes are aligned. */
function unmask(p, mask) {
  let i = 0;
  if (p.byteOffset % 4 === 0 && p.length >= 16) {
    const words = p.length >> 2;
    const w = new Uint32Array(p.buffer, p.byteOffset, words);
    const m = new Uint32Array(new Uint8Array(mask).buffer)[0];
    for (let k = 0; k < words; k++) w[k] ^= m;
    i = words << 2;
  }
  for (; i < p.length; i++) p[i] ^= mask[i & 3];
}

export class FrameReader {
  constructor(onFrame, maxMessage = 1 << 20) {
    this.onFrame = onFrame;
    this.maxMessage = maxMessage;
    // Bytes not yet parsed, kept as chunks until there are enough for the frame they start (a large
    // message comes in many chunks: joined once, not once per chunk).
    this.pending = [];
    this.pendingLen = 0;
    this.need = 0;
    this.parts = [];
    this.partOp = 0;
    this.partLen = 0;
  }

  push(chunk) {
    const c = Buffer.isBuffer(chunk) ? chunk : Buffer.from(chunk.buffer, chunk.byteOffset, chunk.byteLength);
    this.pending.push(c);
    this.pendingLen += c.length;
    if (this.pendingLen < this.need) return;
    let b = this.pending.length === 1 ? this.pending[0] : Buffer.concat(this.pending);
    this.pending = [];
    this.pendingLen = 0;
    this.need = 0;
    // Too few bytes for the frame they start: kept until `need` have come.
    const wait = (need) => {
      if (b.length) {
        this.pending = [b];
        this.pendingLen = b.length;
      }
      this.need = need;
    };
    for (;;) {
      if (b.length < 2) return wait(2);
      const fin = (b[0] & 0x80) !== 0;
      const op = b[0] & 0x0f;
      const masked = (b[1] & 0x80) !== 0;
      let n = b[1] & 0x7f;
      let at = 2;
      if (n === 126) {
        if (b.length < 4) return wait(4);
        n = b.readUInt16BE(2);
        at = 4;
      } else if (n === 127) {
        if (b.length < 10) return wait(10);
        const big = b.readBigUInt64BE(2);
        if (big > BigInt(this.maxMessage)) throw new Error('message too large');
        n = Number(big);
        at = 10;
      }
      if (n > this.maxMessage) throw new Error('message too large');
      const maskAt = at;
      if (masked) at += 4;
      if (b.length < at + n) return wait(at + n);
      const payload = Buffer.from(b.subarray(at, at + n));
      if (masked) unmask(payload, b.subarray(maskAt, maskAt + 4));
      b = b.subarray(at + n);
      if (op >= 8) {
        this.onFrame(op, payload);
        continue;
      }
      // A message in pieces: the first names its kind, the rest are continuations (0).
      if (op !== 0) {
        this.partOp = op;
        this.parts = [];
        this.partLen = 0;
      }
      this.parts.push(payload);
      this.partLen += n;
      if (this.partLen > this.maxMessage) throw new Error('message too large');
      if (fin) {
        const whole = this.parts.length === 1 ? this.parts[0] : Buffer.concat(this.parts);
        this.parts = [];
        this.partLen = 0;
        this.onFrame(this.partOp, whole);
      }
    }
  }
}

/**
 * Take an HTTP upgrade request as a WebSocket. Returns the connection: `text(s)`, `binary(buf)`,
 * `close()`, `buffered()` (bytes not yet handed to the network), and handlers `onText`,
 * `onBinary` and `onClose` to set. A ping goes out every `pingMs` so proxies keep the
 * connection; a message over `maxMessage` bytes closes it.
 */
export function acceptSocket(req, socket, { pingMs = 20_000, maxMessage = 1 << 20 } = {}) {
  const key = req.headers['sec-websocket-key'];
  if (!key || (req.headers.upgrade ?? '').toLowerCase() !== 'websocket') {
    socket.end('HTTP/1.1 400 Bad Request\r\n\r\n');
    return null;
  }
  socket.write(`HTTP/1.1 101 Switching Protocols\r\nUpgrade: websocket\r\nConnection: Upgrade\r\nSec-WebSocket-Accept: ${acceptKey(key)}\r\n\r\n`);
  socket.setNoDelay(true);
  let open = true;
  const conn = {
    onText: () => {},
    onBinary: () => {},
    onClose: () => {},
    get open() {
      return open;
    },
    text: (s) => open && socket.write(encodeFrame(1, Buffer.from(s, 'utf8'))),
    binary: (buf) => open && socket.write(encodeFrame(2, Buffer.isBuffer(buf) ? buf : Buffer.from(buf.buffer, buf.byteOffset, buf.byteLength))),
    buffered: () => socket.writableLength,
    close: () => {
      if (!open) return;
      open = false;
      socket.end(encodeFrame(8, Buffer.alloc(0)));
    },
  };
  // Once, when the connection is gone whichever side closed it (the socket's own 'close').
  let closed = false;
  const gone = () => {
    if (closed) return;
    closed = true;
    open = false;
    clearInterval(ping);
    conn.onClose();
  };
  const reader = new FrameReader((op, payload) => {
    if (op === 1) conn.onText(payload.toString('utf8'));
    else if (op === 2) conn.onBinary(payload);
    else if (op === 9) socket.write(encodeFrame(10, payload));
    else if (op === 8) {
      // The client closes: answered, and the connection ends ('close' follows).
      if (open) socket.end(encodeFrame(8, Buffer.alloc(0)));
      open = false;
    }
  }, maxMessage);
  socket.on('data', (chunk) => {
    try {
      reader.push(chunk);
    } catch {
      socket.destroy();
    }
  });
  socket.on('close', gone);
  socket.on('error', () => socket.destroy());
  const ping = setInterval(() => open && socket.write(encodeFrame(9, Buffer.alloc(0))), pingMs);
  return conn;
}
