// The small fixtures tests/unit/hhe.test.ts compares the model with, cut from the full data files
// in tools/eos/data/ (gitignored: Model S from http://users-phys.au.dk/jcd/solar_models/, and the
// CMS points of tools/eos/cms_points.mjs), so the tests run where those are not.
//   node tools/eos/make_fixtures.mjs
//   tests/unit/fixtures/model_s.json    [T, P, rho, X, Gamma_1] of every 20th shell of Model S
//   tests/unit/fixtures/cms_points.json a copy of tools/eos/data/cms_points.json
import { copyFileSync, mkdirSync, readFileSync, writeFileSync } from 'node:fs';

const out = new URL('../../tests/unit/fixtures/', import.meta.url);
mkdirSync(out, { recursive: true });
const t = readFileSync(new URL('./data/fgong.l5bi.d.15', import.meta.url), 'utf8')
  .split(/\r?\n/).slice(5).join(' ').replace(/(\d)([+-]\d)/g, '$1 $2').trim().split(/\s+/).map(Number).slice(15);
const rows = [];
for (let i = 1; i < 2482; i += 20) {
  const v = t.slice(i * 25, i * 25 + 25);
  rows.push([v[2], v[3], v[4], v[5], v[9]]);
}
writeFileSync(new URL('model_s.json', out), JSON.stringify(rows));
copyFileSync(new URL('./data/cms_points.json', import.meta.url), new URL('cms_points.json', out));
console.log(`model_s.json: ${rows.length} shells`);
