// Types of stream/wire.js (plain JavaScript, so the relay in Node reads it as it is).

export declare const MAGIC: number;
export declare const SAME: 0;
export declare const UNIFORM: 1;
export declare const QUANT: 2;
export declare const RAW: 3;
export declare const PRED: 4;
export declare const HEAD: 12;
/** The part of a frame before its records. */
export declare function frameHead(json: object): Uint8Array;

/** The JSON part of a frame (plans/live-stream.md). */
export interface FrameJson {
  /** the frame's number in its run, from 1 */
  seq: number;
  time: number;
  steps: number;
  /** the level its blocks are merged to, and the run's own finest level */
  level: number;
  fileLevel: number;
  /** cells per block */
  cells: number;
  /** the variables, in record order, and for each whether its values are log2 of the variable */
  vars: string[];
  log: boolean[];
  bits: number;
  /** the merged mesh's blocks: level, and position (3 per block) */
  levels: number[];
  locations: number[];
  /** leaves and tree blocks (with ancestors) the mesh would have merged to each level, 0 to fileLevel */
  caps: { leaves: number; nodes: number }[];
  /** leaves and tree blocks (with ancestors) of the mesh sent: what the viewer's atlas must hold */
  nodes?: number;
  /** the boxes sent finer than `level` (stream/regions.ts), each with its level */
  regions?: { lo: number[]; hi: number[]; level: number }[];
  /** for a job's frame: how many of the blocks listed, the last, are not leaves but the blocks over the regions' leaves down to `level` (the relay picks each viewer's mesh from them) */
  inner?: number;
  /** for a frame the relay serves: the frame its SAME records refer to (0: none, every record explicit) */
  since?: number;
  [k: string]: unknown;
}

export interface WireRecord {
  kind: number;
  bytes: Uint8Array;
}

export declare function payloadBytes(kind: number, planes: number, cells: number): number;
export declare function joinFrame(json: FrameJson, records: Uint8Array[]): Uint8Array;
export declare function splitFrame(bytes: Uint8Array): { json: FrameJson; records: WireRecord[] };
export declare function blockKey(level: number, x: number, y: number, z: number): string;
