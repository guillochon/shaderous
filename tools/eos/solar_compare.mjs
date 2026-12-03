// Model S (Christensen-Dalsgaard et al. 1996; OPAL equation of state, with helium and heavy
// element settling) against the hydrogen and helium model in src/eos/hhe_model.ts: pressure
// and Gamma_1 at each of the model's (rho, T, X), the metals counted as helium as the tables
// have them.   node tools/eos/solar_compare.mjs [--rhoPi 0.334] [--n 40]
// Data: tools/eos/data/fgong.l5bi.d.15 from http://users-phys.au.dk/jcd/solar_models/
import { readFileSync } from 'node:fs';
import { HHE, hheSecond } from '../../src/eos/hhe_model.ts';

export function modelS() {
  const t = readFileSync(new URL('./data/fgong.l5bi.d.15', import.meta.url), 'utf8').split('\n').slice(5).join(' ').replace(/(\d)([+-]\d)/g, '$1 $2').trim().split(/\s+/).map(Number).slice(15);
  const pts = [];
  for (let i = 0; i < 2482; i++) {
    const v = t.slice(i * 25, i * 25 + 25);
    if (!(v[4] > 0) || !(v[2] > 0) || i === 0) continue;
    pts.push({ r: v[0] / 6.9599e10, T: v[2], P: v[3], rho: v[4], X: v[5], Gamma1: v[9], Z: v[16] });
  }
  return pts;
}

/**
 * Total pressure and Gamma_1 of the model with radiation. Model S has atomic masses (H 1.00794
 * u) where the code has nucleon numbers (m_u each), which at the same mass density is 0.8% more
 * nuclei in hydrogen: rho is converted to the code's nucleon density first.
 */
export function total(rho0, T, o) {
  const rho = rho0 / (o.X * 1.00794 + (1 - o.X) * 1.00065);
  const s = hheSecond(rho, T, o);
  const ar = (HHE.arad * T ** 4) / rho;
  const pr = s.pr + ar / 3;
  const dpr = s.dpr + (4 * ar) / 3;
  const de = s.de + 4 * ar;
  const cs2 = s.dprho + (dpr * dpr) / de;
  return { P: pr * rho, gamma1: cs2 / pr, s };
}

if (process.argv[1].endsWith('solar_compare.mjs')) {
  const a = (k, d) => (process.argv.includes(k) ? Number(process.argv[process.argv.indexOf(k) + 1]) : d);
  const pts = modelS();
  const stride = Math.max(1, Math.floor(pts.length / a('--n', 40)));
  console.log('   r/R    log rho  log T   X      P_model/P_S  G1_model/G1_S');
  for (let i = 0; i < pts.length; i += stride) {
    const p = pts[i];
    const x = total(p.rho, p.T, { X: p.X, rhoPi: a('--rhoPi', HHE.rhoPi) });
    console.log(`${p.r.toFixed(4)} ${Math.log10(p.rho).toFixed(2).padStart(7)} ${Math.log10(p.T).toFixed(2)} ${p.X.toFixed(3)} ${(x.P / p.P).toFixed(4).padStart(10)} ${(x.gamma1 / p.Gamma1).toFixed(4).padStart(10)}`);
  }
}

/** rms and worst of ln(P_model / P_S) and ln(Gamma_1 model / S) over the profile, from its stride. */
export function misfit(o, stride = 12) {
  const pts = modelS();
  let sp = 0, sg = 0, n = 0, wp = 0, wg = 0;
  for (let i = 0; i < pts.length; i += stride) {
    const p = pts[i];
    const x = total(p.rho, p.T, { ...o, X: p.X });
    const a = Math.log(x.P / p.P), b = Math.log(x.gamma1 / p.Gamma1);
    sp += a * a; sg += b * b; n++;
    wp = Math.max(wp, Math.abs(a)); wg = Math.max(wg, Math.abs(b));
  }
  return { P: Math.sqrt(sp / n), G1: Math.sqrt(sg / n), worstP: wp, worstG1: wg };
}
if (process.argv[1].endsWith('solar_compare.mjs') && process.argv.includes('--scan')) {
  for (const A of [0.3, 0.5, 1, 2, 4])
    for (const c of [0, 1]) {
      const m = misfit({ coulomb: c, coulombA: A });
      console.log(`a=${A} coulomb=${c}: P rms ${m.P.toExponential(2)} worst ${m.worstP.toExponential(2)}; G1 rms ${m.G1.toExponential(2)} worst ${m.worstG1.toExponential(2)}`);
    }
}
