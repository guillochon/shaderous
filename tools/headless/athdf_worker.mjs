// The worker thread of athdf_writer.mjs: writes one .athdf file and says whether it did.
import { parentPort, workerData } from 'node:worker_threads';

const { code, file, snap, gzip } = workerData;
try {
  const [{ writeAthdfFile, fillPressure, loadEosTable }, { default: h5 }] = await Promise.all([
    import(`data:text/javascript;base64,${Buffer.from(code).toString('base64')}`),
    import('h5wasm/node'),
  ]);
  await h5.ready;
  // A snapshot taken without its pressure (deferPressure): worked out here, off the page.
  if (snap.pressureSource) {
    await loadEosTable(snap.pressureSource.eos, snap.pressureSource.eosParams);
    fillPressure(snap);
  }
  await writeAthdfFile(file, snap, h5, gzip);
  parentPort.postMessage({ ok: true });
} catch (e) {
  parentPort.postMessage({ ok: false, error: e?.stack ?? String(e) });
}
