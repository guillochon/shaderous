// Types of ws.mjs, for the unit tests (the project has no Node types: bytes are Uint8Array).
export function acceptKey(key: string): string;
export function encodeFrame(opcode: number, payload: Uint8Array): Uint8Array;
export class FrameReader {
  constructor(onFrame: (opcode: number, payload: Uint8Array) => void, maxMessage?: number);
  push(chunk: Uint8Array): void;
}
