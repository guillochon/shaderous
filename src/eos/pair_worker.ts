// A worker of eos/aneos.ts buildPairInWorkers: columns of a pair's tables, a few per message.
import { pairColumn } from './aneos';

let a: Float32Array;
let b: Float32Array;

self.onmessage = (e: MessageEvent<{ tables?: [Float32Array, Float32Array]; columns: number[] }>) => {
  if (e.data.tables) [a, b] = e.data.tables;
  (self as unknown as Worker).postMessage(e.data.columns.map((k) => pairColumn(a, b, k)));
};
