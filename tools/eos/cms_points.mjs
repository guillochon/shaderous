// Writes tools/eos/data/cms_points.json: the nodes of the Chabrier et al. (2019) hydrogen-helium
// tables (the MESA copy, eosCMS_data.tar.xz, Z = 0; X = 0, 0.7 and 1) that tests/unit/hhe.test.ts
// compares the model with: gas pressure and Gamma_1 where the gas is not too cold and dense for
// the model (cms_compare.mjs prints the whole plane).   node tools/eos/cms_points.mjs <dir>
import { writeFileSync } from 'node:fs';
import { loadCms } from './cms_compare.mjs';

const out = [];
for (const X of [0, 0.7, 1]) {
  const t = loadCms(process.argv[2], X);
  for (const r of t.values()) {
    const ok = r.lr >= -4 && ((r.lr <= -1 && r.lt >= 3.5) || (r.lr <= 2 && r.lt >= 6));
    if (!ok || Math.round(r.lr * 20) % 20 || Math.round(r.lt * 20) % 10) continue; // whole decades in rho, half in T
    out.push({ X, lr: +r.lr.toFixed(2), lt: +r.lt.toFixed(2), lp: +r.lp.toFixed(4), g1: +r.gamma1.toFixed(4) });
  }
}
writeFileSync(new URL('./data/cms_points.json', import.meta.url), JSON.stringify(out));
console.log(out.length, 'points');
