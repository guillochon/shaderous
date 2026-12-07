// The relay as a process, for tests (relay_size.test.ts): in plain JavaScript, since the tests are
// type-checked without Node's types.
import { spawn } from 'node:child_process';
import { deflateSync } from 'node:zlib';

/** Start tools/stream/relay.mjs on a port the system picks, with `env`; resolves to { base, stop }. */
export async function startRelay(env) {
  const relay = spawn(process.execPath, ['tools/stream/relay.mjs', '--port', '0'], { env: { ...process.env, ...env }, stdio: ['ignore', 'ignore', 'pipe'] });
  let said = '';
  relay.stderr.on('data', (d) => (said += d));
  for (let i = 0; i < 100; i++) {
    const m = /listening on (http:\/\/[\d.]+:\d+)/.exec(said);
    if (m) return { base: m[1], stop: () => relay.kill() };
    await new Promise((r) => setTimeout(r, 50));
  }
  relay.kill();
  throw new Error(`the relay did not start; it said: ${said}`);
}

export const deflate = (bytes) => new Uint8Array(deflateSync(bytes));
