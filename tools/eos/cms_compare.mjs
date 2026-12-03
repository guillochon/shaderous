// The Chabrier et al. (2019) hydrogen-helium equation of state (the CMS tables as MESA ships
// them, mesa/eos/eosCMS_data.tar.xz, Z = 0, X from 0 to 1 in steps of 0.1) against the model of
// src/eos/hhe_model.ts: pressure and Gamma_1 of the gas.
//   node tools/eos/cms_compare.mjs <dir with mesa-CMS_<XXX>x.data> [X] [--scan]
// (Gamma_1 is chi_rho Cp / Cv: the table's own gamma1 column is not that, e.g. 1.40 for ionized hydrogen.)
// CMS has atomic masses (H 1.00794 u, He 4.0026 u) where the code has nucleon numbers, so the
// density is converted to the code's nucleon density first, as solar_compare.mjs does.
import { readFileSync } from 'node:fs';
import { hheSecond, hheState } from '../../src/eos/hhe_model.ts';

export function loadCms(dir, X) {
  const f = `${dir}/mesa-CMS_${String(Math.round(X * 100)).padStart(3, '0')}x.data`;
  const lines = readFileSync(f, 'utf8').split('\n');
  const rows = new Map();
  for (const l of lines.slice(5)) {
    const v = l.trim().split(/\s+/).map(Number);
    if (v.length < 20) continue;
    rows.set(`${v[0].toFixed(2)},${v[1].toFixed(2)}`, { lt: v[0], lr: v[1], lp: v[2], lu: v[3], gamma1: (v[5] * v[7]) / v[8], cv: v[8] });
  }
  return rows;
}

export const nucleon = (rho, X) => rho / (X * 1.00794 + (1 - X) * 1.00065);

/** Model's pressure and Gamma_1 at a CMS node. */
export function modelAt(r, X, o) {
  const s = hheSecond(nucleon(10 ** r.lr, X), 10 ** r.lt, { ...o, X });
  const p = s.pr * nucleon(10 ** r.lr, X);
  return { lp: p > 0 ? Math.log10(p) : r.lp - 1, gamma1: s.gamma1 > 0 ? s.gamma1 : 0.1 };
}

if (process.argv[1].endsWith('cms_compare.mjs')) {
  const dir = process.argv[2];
  const Xs = process.argv[3] && !process.argv[3].startsWith('--') ? [Number(process.argv[3])] : [1, 0.7];
  for (const X of Xs) {
    const t = loadCms(dir, X);
    console.log(`X = ${X}: ln(P model / CMS) in percent, / Gamma_1 model / CMS - 1 in percent; rows log T, columns log rho`);
    const lrs = [-6, -4, -3, -2, -1, 0, 1, 2];
    console.log('logT   ' + lrs.map((x) => String(x).padStart(12)).join(''));
    for (let lt = 3; lt <= 7.5; lt += 0.5) {
      let line = lt.toFixed(1).padStart(4) + '  ';
      for (const lr of lrs) {
        const r = t.get(`${lt.toFixed(2)},${lr.toFixed(2)}`);
        if (!r) { line += ' '.repeat(12); continue; }
        const m = modelAt(r, X, {});
        line += `${((m.lp - r.lp) * Math.LN10 * 100).toFixed(1).padStart(6)}/${((m.gamma1 / r.gamma1 - 1) * 100).toFixed(1).padStart(5)}`;
      }
      console.log(line);
    }
  }
}
