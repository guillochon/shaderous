// .athdf files written off Node's main thread, so a run carries on stepping (and streaming)
// while its checkpoint is assembled and compressed.
//
// HDF5 here is h5wasm: synchronous WebAssembly. On the main thread a checkpoint of 1.8 GB (a
// 21,900-block 3D run) held the runner for 12 minutes, the GPU idle and the live stream silent.
// Here each file is written by a worker thread of its own, given the snapshot's arrays (moved,
// not copied) and the writer of src/io/athdf.ts bundled into one module (rolldown, which Vite
// brings: a tenth of a second, once). The worker ends with its file, and with it the
// WebAssembly memory HDF5 grew to write it, which never shrinks while the thread lives.
//
// The file is written as NAME.part and renamed when whole, so no reader (nor --from) ever
// takes a half-written checkpoint for one.
import { renameSync, rmSync, statSync } from 'node:fs';
import path from 'node:path';
import { fileURLToPath, pathToFileURL } from 'node:url';
import { Worker } from 'node:worker_threads';

const REPO = path.resolve(path.dirname(fileURLToPath(import.meta.url)), '../..');
const ENTRY = path.join(REPO, 'src/io/athdf.ts');
const WORKER = new URL('./athdf_worker.mjs', import.meta.url);

let bundled = null;
/** src/io/athdf.ts and what it imports as one ES module's source, built once. */
export function writerSource() {
  bundled ??= (async () => {
    const { rolldown } = await import('rolldown');
    const b = await rolldown({ input: ENTRY, platform: 'node', external: ['h5wasm', /^h5wasm\//], logLevel: 'silent' });
    try {
      const { output } = await b.generate({ format: 'esm', codeSplitting: false });
      if (output.length !== 1) throw new Error(`the .athdf writer bundled to ${output.length} files, not one`);
      // Run from a data: URL, the module's own URL is the source file's: what it imports
      // through new URL(..., import.meta.url) (the EOS tables, never fetched here) still resolves.
      return output[0].code.replaceAll('import.meta.url', JSON.stringify(pathToFileURL(ENTRY).href));
    } finally {
      await b.close();
    }
  })();
  bundled.catch(() => (bundled = null));
  return bundled;
}

/** The arrays of a snapshot, whose buffers a worker can be given. */
function buffersOf(snap) {
  const out = new Set();
  const add = (a) => {
    if (ArrayBuffer.isView(a) && a.buffer instanceof ArrayBuffer) out.add(a.buffer);
  };
  add(snap.levels);
  add(snap.locations);
  add(snap.faces);
  for (const a of Object.values(snap.data ?? {})) add(a);
  for (const a of Object.values(snap.particles ?? {})) add(a);
  return [...out];
}

/**
 * Write the snapshot `snap` to the .athdf file `file` (gzip level `gzip`) in a worker thread.
 * The snapshot's arrays are moved to the worker: `snap` must not be used after. Resolves to the
 * file's size in bytes once it is whole and in its place.
 */
export async function writeAthdfInWorker(file, snap, gzip = 1) {
  const code = await writerSource();
  const part = `${file}.part`;
  const worker = new Worker(WORKER, { workerData: { code, file: part, snap, gzip }, transferList: buffersOf(snap) });
  try {
    await new Promise((resolve, reject) => {
      worker.once('message', (m) => (m.ok ? resolve() : reject(new Error(`writing ${path.basename(file)}: ${m.error}`))));
      worker.once('error', (e) => reject(new Error(`writing ${path.basename(file)}: ${e?.message ?? e}`)));
      worker.once('exit', (c) => reject(new Error(`writing ${path.basename(file)}: the writer ended (code ${c}) before the file was written`)));
    });
  } catch (e) {
    rmSync(part, { force: true });
    throw e;
  } finally {
    await worker.terminate();
  }
  renameSync(part, file);
  return statSync(file).size;
}
