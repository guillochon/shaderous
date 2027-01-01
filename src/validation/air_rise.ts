// Validation tests of the air's vertical motion where it is not in hydrostatic balance (src/reference/rise.ts,
// src/sphere/air/rise*.wgsl; docs/numerics.md section 33).
import type { Gpu } from '../gpu/device';
import { RefAtmosphere } from '../reference/atmosphere';
import { configFor } from '../sim';
import { airLevels, type AirSpec } from '../sphere/air';
import { AirRun } from '../sphere/air_run';
import { cyclone } from '../sphere/cyclone';
import type { GlobeZoom } from '../sphere/grid';
import { airProblem } from './air';
import { bubbleAir, HS, P4, small, waveAir, waveSpeeds, ZC } from './air_rise_states';
import type { TestDef } from './tests';

const DAY = 86400;

async function withAir<T>(gpu: Gpu, air: AirSpec, n: number, fn: (s: AirRun) => Promise<T>, zoom?: GlobeZoom): Promise<T> {
  const problem = airProblem(air);
  if (zoom) problem.globe = { ...problem.globe!, zoom: () => zoom };
  const sim = await AirRun.create(gpu, configFor(problem, n, { ndim: 2 }));
  try {
    return await fn(sim);
  } finally {
    sim.destroy();
  }
}
const steps = (gpu: Gpu, sim: AirRun, count: number) => {
  const enc = gpu.device.createCommandEncoder();
  sim.encodeSteps(enc, count);
  gpu.device.queue.submit([enc.finish()]);
};
const runTo = async (sim: AirRun, t: number) => {
  sim.cfg = { ...sim.cfg, tEnd: t };
  sim.writeParams();
  await sim.runToEnd();
};

/** How far the GPU's state lies from the reference's after the same steps, over the largest of each quantity. */
async function apart(gpu: Gpu, air: AirSpec, n: number, count: number) {
  return withAir(gpu, air, n, async (sim) => {
    steps(gpu, sim, count);
    const [s, r, w] = [await sim.readState(), (await sim.readRise())!, await sim.readWater()];
    const ref = new RefAtmosphere(sim.grid, air);
    for (let i = 0; i < count; i++) ref.step();
    const worst = (a: ArrayLike<number>, b: ArrayLike<number>, use = (_i: number) => true) => {
      let [e, top] = [0, 0];
      for (let i = 0; i < a.length; i++) if (use(i)) [e, top] = [Math.max(e, Math.abs(a[i] - b[i])), Math.max(top, Math.abs(b[i]))];
      return e / top;
    };
    return {
      s, r,
      m: {
        mass: worst(s.u, ref.u, (i) => i % 4 === 0), momentum: worst(s.u, ref.u, (i) => i % 4 > 0), heat: worst(s.h, ref.h), rising: worst(r.w, ref.rise!.w), zeta: worst(r.zeta, ref.rise!.zeta),
        ...(w ? { vapor: worst(w.q, ref.q) } : {}), fastest_up_m_s: ref.rise!.w.reduce((a, b) => Math.max(a, b)) / air.speed,
      },
    };
  });
}

export const AIR_RISE_TESTS: TestDef[] = [
  {
    id: 'air-rise-reference',
    name: 'Air that speeds up and down: the GPU takes the steps of the CPU reference',
    criterion: 'A warm bubble beside a hill 300 m high on a planet 20 km in radius, at n = 16 with 10 layers, 48 steps, and a moist storm on one of 100 km, 48 steps: mass within 3e-5, momentum within 1e-3 and the speed up within 1e-3 and, in the gentler motion of the storm, 1e-2 (of the largest) of the float64 reference. The same to the bit with the layers in hand three at a time, and one at a time',
    async run(gpu) {
      const air = bubbleAir(10, 20000, 300);
      const { s, r, m } = await apart(gpu, air, 16, 48);
      const storm = cyclone(10, { size: 30, depth: 20 }, { ...small(1e5), omega: 7.292e-5 });
      const wet = (await apart(gpu, { ...storm, vertical: true }, 16, 48)).m;
      const before = AirRun.scratch;
      let differ = 0;
      try {
        for (const hand of [3, 1]) {
          AirRun.scratch = 264 * 2562 * hand;
          await withAir(gpu, air, 16, async (sim) => {
            steps(gpu, sim, 48);
            const [t, q] = [await sim.readState(), (await sim.readRise())!];
            for (const [a, b] of [[t.u, s.u], [t.h, s.h], [q.w, r.w], [q.zeta, r.zeta]]) for (let i = 0; i < a.length; i++) if (a[i] !== b[i]) differ++;
          });
        }
      } finally {
        AirRun.scratch = before;
      }
      const good = (x: typeof m, up: number) => x.mass < 3e-5 && x.momentum < 1e-3 && x.heat < 3e-5 && x.rising < up && x.fastest_up_m_s > 0.1;
      return { pass: good(m, 1e-3) && good(wet, 1e-2) && differ === 0, metrics: { ...m, ...Object.fromEntries(Object.entries(wet).map(([k, v]) => [`moist_${k}`, v])), differ_by_groups: differ } };
    },
  },
  {
    id: 'air-rise-wave',
    name: 'Air that speeds up and down: a gravity wave as long as it is high',
    criterion: 'Still air of 250 K, 0.1 K warmer in a zonal pattern of degree 4 around 5 km up, on a planet 10 km in radius (waves 14 km long), at n = 32: the speed up 5 km above the crest follows the linear equations, solved in height, over 600 s to 2% of its largest in the rms with 60 layers, and with 120 to less than 0.6 of the error with 30',
    async run(gpu) {
      const times = Array.from({ length: 10 }, (_, i) => 60 * (i + 1));
      const exact = waveSpeeds(10000, 0.1, times);
      const top = Math.max(...exact.map(Math.abs));
      const m: Record<string, number> = {};
      const run = async (n: number, layers: number) => {
        const air = waveAir(layers, 10000, 0.1, true);
        const s = airLevels(layers);
        let k = 1;
        while (-HS * Math.log(s[k + 1]) > ZC) k++;
        const [a, b] = [k, k + 1].map((i) => -HS * Math.log(s[i]));
        const f = (a - ZC) / (a - b);
        return withAir(gpu, air, n, async (sim) => {
          let e = 0;
          for (let i = 0; i < times.length; i++) {
            await runTo(sim, times[i] / DAY);
            const { w } = (await sim.readRise())!;
            let [sum, weight] = [0, 0];
            const N = sim.grid.cells;
            for (let c = 0; c < N; c++) {
              const p = P4(sim.grid.center[3 * c + 2]) * sim.grid.area[c];
              weight += p * P4(sim.grid.center[3 * c + 2]);
              sum += p * ((1 - f) * w[N * k + c] + f * w[N * (k + 1) + c]);
            }
            const v = sum / weight / air.speed;
            if (layers === 120) m[`up_${times[i]}_s`] = v;
            e += (v - exact[i]) ** 2;
          }
          return Math.sqrt(e / times.length) / top;
        });
      };
      m.error_8_30 = await run(8, 30);
      m.error_32_30 = await run(32, 30);
      m.error_32_60 = await run(32, 60);
      m.error_32_120 = await run(32, 120);
      return { pass: m.error_32_60 < 0.02 && m.error_32_120 < 0.6 * m.error_32_30, metrics: { ...m, exact_120_s: exact[1], exact_600_s: exact[9] } };
    },
  },
  {
    id: 'air-rise-bubble',
    name: 'Air that speeds up and down: a warm bubble rises',
    criterion: 'Stirred air of 300 K with a bubble 2 K warmer, on a planet 20 km in radius whose cells crowd around it, over 1000 s at n = 32 with 40 layers: it rises to between 6 and 10 km, no air gets warmer than it started by 0.3 K or cooler than the air around by 0.5, and energy is kept to 1e-5',
    async run(gpu) {
      const air = bubbleAir(40, 20000);
      return withAir(gpu, air, 32, async (sim) => {
        const first = await sim.diagnostics();
        const m: Record<string, number> = { spacing_m: sim.dx * 20000 };
        const N = sim.grid.cells;
        for (const t of [200, 400, 600, 800, 1000]) {
          await runTo(sim, t / DAY);
          const [{ h }, { w }] = [await sim.readState(), (await sim.readRise())!];
          m[`up_${t}`] = w.reduce((a, b) => Math.max(a, b)) / air.speed;
          let [warm, cold, at] = [0, 0, 0];
          for (let q = 0; q < h.length; q++) {
            const x = h[q] / air.cp - 300;
            if (x > warm) [warm, at] = [x, q];
            cold = Math.min(cold, x);
          }
          const s = airLevels(40);
          const k = Math.floor(at / N);
          Object.assign(m, { [`warmest_${t}`]: warm, [`height_${t}`]: ((1004.5 * 300) / 9.80616) * (1 - (0.5 * (s[k] + s[k + 1])) ** air.kappa), [`coldest_${t}`]: cold });
        }
        const last = await sim.diagnostics();
        m.energy = (last.eKin + last.eInt) / (first.eKin + first.eInt) - 1;
        m.steps = last.steps;
        const pass = m.height_1000 > 6000 && m.height_1000 < 10000 && m.warmest_1000 < 2.3 && m.coldest_1000 > -0.5 && Math.abs(m.energy) < 1e-5;
        return { pass, metrics: m };
      }, { at: [0, 0, 1], by: 3 });
    },
  },
];
