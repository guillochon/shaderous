// Print what a focused batch's documents are: dimensions, geometry, relativity, grid.
// node tools/random-test/peek.mjs SEED COUNT FOCUS [MODE]
import path from 'node:path';
import { fileURLToPath } from 'node:url';

const REPO = path.resolve(path.dirname(fileURLToPath(import.meta.url)), '../..');
const [seed0, count, focus, mode] = process.argv.slice(2);
const { createServer } = await import('vite');
const vite = await createServer({ configFile: path.join(REPO, 'vite.config.ts'), server: { middlewareMode: true, hmr: false, watch: null }, appType: 'custom', logLevel: 'error' });
const gen = await vite.ssrLoadModule('/tools/random-test/generate.ts');
const tally = {};
for (let i = 0; i < Number(count); i++) {
  const g = gen.generate(Number(seed0) + i, { focus: focus.split(','), ...(mode ? { mode } : {}) });
  const d = g.doc.domain ?? {};
  const key = `${d.ndim ?? 3}D ${d.geometry ?? 'cartesian'}${g.doc.physics?.relativity === 'special' ? ' SR' : ''}${(d.amr ?? 0) > 0 ? ' blocks' : ''}`;
  tally[key] = (tally[key] ?? 0) + 1;
}
console.log(tally);
await vite.close();
