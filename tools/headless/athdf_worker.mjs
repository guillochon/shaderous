// The worker thread of athdf_writer.mjs: writes one .athdf file and says whether it did.
import { parentPort, workerData } from 'node:worker_threads';

const { code, file, snap, gzip } = workerData;
try {
  const [{ writeAthdfFile }, { default: h5 }] = await Promise.all([
    import(`data:text/javascript;base64,${Buffer.from(code).toString('base64')}`),
    import('h5wasm/node'),
  ]);
  await h5.ready;
  await writeAthdfFile(file, snap, h5, gzip);
  parentPort.postMessage({ ok: true });
} catch (e) {
  parentPort.postMessage({ ok: false, error: e?.stack ?? String(e) });
}
