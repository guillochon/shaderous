// Print what a focused batch's documents are: dimensions, geometry, relativity, grid.
// node tools/random-test/peek.mjs SEED COUNT FOCUS [MODE]   (FOCUS '-' for none)
// node tools/random-test/peek.mjs SEED doc [FOCUS] [MODE]     prints the one seed's document
import path from 'node:path';
import { fileURLToPath } from 'node:url';

const REPO = path.resolve(path.dirname(fileURLToPath(import.meta.url)), '../..');
const [seed0, count, focusArg, mode] = process.argv.slice(2);
const focus = !focusArg || focusArg === '-' ? undefined : focusArg.split(',');
const { createServer } = await import('vite');
const vite = await createServer({ configFile: path.join(REPO, 'vite.config.ts'), server: { middlewareMode: true, hmr: false, watch: null }, appType: 'custom', logLevel: 'error' });
const gen = await vite.ssrLoadModule('/tools/random-test/generate.ts');
if (count === 'doc') {
  const g = gen.generate(Number(seed0), { ...(focus ? { focus } : {}), ...(mode ? { mode } : {}) });
  console.log(JSON.stringify({ seed: g.seed, mode: g.mode, preset: g.preset, features: g.features, doc: g.doc }, null, 1));
  await vite.close();
  process.exit(0);
}
const tally = {};
for (let i = 0; i < Number(count); i++) {
  const g = gen.generate(Number(seed0) + i, { ...(focus ? { focus } : {}), ...(mode ? { mode } : {}) });
  const d = g.doc.domain ?? {};
  const key = `${d.ndim ?? 3}D ${d.geometry ?? 'cartesian'}${g.doc.physics?.relativity === 'special' ? ' SR' : ''}${(d.amr ?? 0) > 0 ? ' blocks' : ''}`;
  tally[key] = (tally[key] ?? 0) + 1;
}
console.log(tally);
await vite.close();
