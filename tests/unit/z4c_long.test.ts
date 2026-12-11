// The long runs of plans/evolving-metric.md stage 1: the standard testbeds for 1000 crossing
// times and a puncture for 1000 M, in float64 and with every operation rounded to float32.
// Minutes to hours each, so they run only when asked:
//   Z4C_CASE=<name> Z4C_OUT=<directory> node node_modules/vitest/vitest.mjs run tests/unit/z4c_long.test.ts
// writes <directory>/<name>.json (rewritten at every output, so a run can be watched).
// Z4C_CASE=list prints the names.
import { describe, expect, it } from 'vitest';
import { AL, AXX, CHI, HXX, KH, NF, Z4c, gaugeWave, linearWave, noise, puncture, type Edge, type Params } from '../../src/reference/z4c';

declare const process: { env: Record<string, string | undefined> };
const { writeFileSync }: { writeFileSync(p: string, text: string): void } = await import(/* @vite-ignore */ 'node:fs' as string);
const CASE = process.env.Z4C_CASE;
const OUT = process.env.Z4C_OUT ?? '.';

const PERIODIC: [Edge, Edge, Edge, Edge, Edge, Edge] = ['periodic', 'periodic', 'periodic', 'periodic', 'periodic', 'periodic'];
const OCTANT: [Edge, Edge, Edge, Edge, Edge, Edge] = ['mirror', 'outgoing', 'mirror', 'outgoing', 'mirror', 'outgoing'];

interface Run {
  kind: 'robust' | 'gauge' | 'linear' | 'puncture';
  f32: boolean;
  z4: number;
  /** Testbeds: the resolution factor (50 rho cells a wavelength). Puncture: cells a side. */
  n: number;
  dx?: number;
  amp?: number;
  params?: Partial<Params>;
  compensated?: boolean;
  /** Puncture: how long, in M (1000 unless given). */
  tEnd?: number;
}

const CASES: Record<string, Run> = {};
for (const f32 of [false, true]) {
  const p = f32 ? 'f32' : 'f64';
  for (const z4 of [1, 0]) {
    const s = z4 ? 'z4c' : 'bssn';
    CASES[`robust1-${s}-${p}`] = { kind: 'robust', f32, z4, n: 1 };
    CASES[`gauge1-${s}-${p}`] = { kind: 'gauge', f32, z4, n: 1, amp: 0.01 };
    CASES[`punct-${s}-${p}`] = { kind: 'puncture', f32, z4, n: 32, dx: 0.25 };
  }
  CASES[`robust2-z4c-${p}`] = { kind: 'robust', f32, z4: 1, n: 2 };
  CASES[`gauge2-z4c-${p}`] = { kind: 'gauge', f32, z4: 1, n: 2, amp: 0.01 };
  CASES[`gaugebig1-z4c-${p}`] = { kind: 'gauge', f32, z4: 1, n: 1, amp: 0.1 };
  CASES[`linear1-z4c-${p}`] = { kind: 'linear', f32, z4: 1, n: 1, amp: 1e-8 };
  CASES[`linear2-z4c-${p}`] = { kind: 'linear', f32, z4: 1, n: 2, amp: 1e-8 };
  // The puncture with the stencils that reach three cells, at second order, and on a finer grid.
  CASES[`punct-wide-${p}`] = { kind: 'puncture', f32, z4: 1, n: 32, dx: 0.25, params: { upwind: 1, koOrder: 6, sigma: 0.1 } };
  CASES[`punct-second-${p}`] = { kind: 'puncture', f32, z4: 1, n: 32, dx: 0.25, params: { order: 2 }, tEnd: 300 };
  CASES[`punct-fine-${p}`] = { kind: 'puncture', f32, z4: 1, n: 40, dx: 0.1875, tEnd: 300 };
}
CASES['punct-z4c-f32-kahan'] = { kind: 'puncture', f32: true, z4: 1, n: 32, dx: 0.25, compensated: true, tEnd: 300 };
CASES['punct-nodamp-f32'] = { kind: 'puncture', f32: true, z4: 1, n: 32, dx: 0.25, params: { kappa1: 0 }, tEnd: 300 };
CASES['punct-nodamp-f64'] = { kind: 'puncture', f32: false, z4: 1, n: 32, dx: 0.25, params: { kappa1: 0 }, tEnd: 300 };

function run(name: string, c: Run): void {
  const series: Record<string, number>[] = [];
  const profiles: { t: number; x: number[]; fields: number[][] }[] = [];
  const t0 = Date.now();
  const save = (done: boolean) => writeFileSync(`${OUT}/${name}.json`, JSON.stringify({ name, case: c, done, wall: (Date.now() - t0) / 1000, series, profiles }));

  if (c.kind === 'puncture') {
    const dx = c.dx!;
    const s = new Z4c({ n: [c.n, c.n, c.n], dx, origin: [0, 0, 0], edges: OCTANT, float32: c.f32, compensated: c.compensated, params: { z4: c.z4, sigma: 0.2, ...c.params } });
    s.set(puncture(1));
    const dt = 0.5 * dx;
    const per = Math.round(10 / dt);
    const outs = Math.round((c.tEnd ?? 1000) / 10);
    for (let out = 0; out <= outs; out++) {
      if (out > 0) for (let q = 0; q < per; q++) s.step(dt);
      const far = s.norms(2);
      const all = s.norms(0);
      let amin = Infinity;
      for (let i = 0; i < c.n; i++) amin = Math.min(amin, 1 + s.get(AL, i, 0, 0));
      series.push({ t: s.t, steps: s.steps, alpha0: 1 + s.get(AL, 0, 0, 0), alphaMin: amin, chi0: 1 + s.get(CHI, 0, 0, 0), ham: far.ham, mom: far.mom, z: far.z, theta: far.theta, hamAll: all.ham, finite: s.finite() ? 1 : 0 });
      if (out % 5 === 0) {
        const x: number[] = [];
        const fields: number[][] = [];
        for (let i = 0; i < c.n; i++) {
          x.push(s.position(i, 0, 0)[0]);
          const row: number[] = [];
          for (let f = 0; f < NF; f++) row.push(s.get(f, i, 0, 0));
          fields.push(row);
        }
        profiles.push({ t: s.t, x, fields });
      }
      save(out === outs);
      if (!s.finite()) break;
    }
    return;
  }

  // The testbeds: 50 rho cells along x, three along y and z, periodic, 1000 crossing times.
  const n = 50 * c.n;
  const gauge = c.kind === 'gauge';
  const s = new Z4c({
    n: [n, 3, 3], dx: 1 / n, origin: [0, 0, 0], edges: PERIODIC, float32: c.f32,
    params: { z4: c.z4, sigma: 0.02, ...(gauge ? { slicing: 1, shift: 0 } : c.kind === 'linear' ? { slicing: 0, shift: 0 } : {}), ...c.params },
  });
  const amp = c.amp ?? 1e-10 / (c.n * c.n);
  const exact = c.kind === 'gauge' ? gaugeWave : linearWave;
  s.set(c.kind === 'robust' ? noise(amp) : exact(amp, 1, 0));
  const dt = 0.5 / n;
  const per = Math.round(10 / dt);
  const ex = new Float64Array(NF);
  const field = gauge ? HXX : HXX + 3;
  for (let out = 0; out <= 100; out++) {
    if (out > 0) for (let q = 0; q < per; q++) s.step(dt);
    const c0 = s.norms(0);
    let err = 0;
    let big = 0;
    for (let i = 0; i < n; i++) {
      if (c.kind !== 'robust') {
        ex.fill(0);
        exact(amp, 1, s.t)(s.position(i, 0, 0)[0], 0, 0, ex);
        err = Math.max(err, Math.abs(s.get(field, i, 1, 1) - ex[field]) / amp);
      }
      for (const f of [CHI, HXX, HXX + 3, KH, AXX, AL]) big = Math.max(big, Math.abs(s.get(f, i, 1, 1)));
    }
    series.push({ t: s.t, steps: s.steps, err, big, ham: c0.ham, mom: c0.mom, z: c0.z, theta: c0.theta, finite: s.finite() ? 1 : 0 });
    save(out === 100);
    if (!s.finite()) break;
  }
}

describe.skipIf(!CASE)('the long runs of the evolving metric (Z4C_CASE)', () => {
  it(`runs ${CASE}`, () => {
    if (CASE === 'list') {
      console.log(Object.keys(CASES).join('\n'));
      return;
    }
    const c = CASES[CASE!];
    expect(c, `no case named ${CASE}`).toBeDefined();
    run(CASE!, c);
  }, 48 * 3600 * 1000);
});
