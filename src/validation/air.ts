// Validation tests of a planet's air in many layers (src/sphere/air_run.ts; docs/numerics.md section 33).
import type { Gpu } from '../gpu/device';
import type { Problem } from '../problems/types';
import { RefAtmosphere } from '../reference/atmosphere';
import { configFor, readTexels, type SimConfig } from '../sim';
import { jablonowski, restingAir, ullrich, type AirSpec } from '../sphere/air';
import { airColumn, AirRun } from '../sphere/air_run';
import type { GlobeGrid } from '../sphere/grid';
import { layer } from './globe';
import type { TestDef } from './tests';

export function airProblem(air: AirSpec, tEnd = Infinity): Problem {
  return layer({ id: 'air-test', box: 2 * Math.PI * air.radius, tEnd, globe: { radius: air.radius, omega: air.omega, g: 1, init: () => () => ({ h: 1, v: [0, 0, 0] }), air: () => air } });
}

async function withAir<T>(gpu: Gpu, air: AirSpec, n: number, over: Partial<SimConfig> & { tEnd?: number }, fn: (s: AirRun) => Promise<T>): Promise<T> {
  const sim = await AirRun.create(gpu, configFor(airProblem(air, over.tEnd), n, { ndim: 2, ...over }));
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

/** The ground's pressure (hPa) cell by cell, and the largest wind north (m/s). */
function look(g: GlobeGrid, air: AirSpec, u: ArrayLike<number>) {
  const ps = new Float64Array(g.cells);
  let north = 0;
  for (let q = 0; q < g.cells * air.layers; q++) {
    const c = q % g.cells;
    ps[c] += 1000 * u[4 * q];
    const rc = Math.hypot(g.center[3 * c], g.center[3 * c + 1]);
    if (rc > 1e-3) north = Math.max(north, Math.abs(u[4 * q + 3] / u[4 * q] / rc / air.speed));
  }
  let [low, high] = [Infinity, -Infinity];
  for (const p of ps) [low, high] = [Math.min(low, p), Math.max(high, p)];
  return { ps, low, high, north };
}

export const AIR_TESTS: TestDef[] = [
  {
    id: 'air-gpu-reference',
    name: 'Air in layers: the GPU takes the steps of the CPU reference',
    criterion: 'Jablonowski & Williamson\'s jets with their push, over their hills, at n = 16 with 10 layers, 50 steps (6 of them with the hand-over across the standard surfaces): every layer\'s mass and momentum within 3e-5 (of the largest) of the float64 reference taking the same steps, the heat within 1e-5 of its own, the clocks to 1e-5 and the totals to 1e-5; and the same to the bit with the layers taken 3 at a time',
    async run(gpu) {
      const air = jablonowski(10, 1);
      const whole = await withAir(gpu, air, 16, {}, async (sim) => {
        steps(gpu, sim, 50);
        const s = await sim.readState();
        const d = await sim.diagnostics();
        const ref = new RefAtmosphere(sim.grid, air);
        for (let i = 0; i < 50; i++) ref.step();
        const top = [0, 0];
        const err = [0, 0];
        let heat = 0;
        for (let i = 0; i < s.u.length; i++) {
          const a = i % 4 ? 1 : 0;
          top[a] = Math.max(top[a], Math.abs(ref.u[i]));
          err[a] = Math.max(err[a], Math.abs(s.u[i] - ref.u[i]));
        }
        for (let i = 0; i < s.h.length; i++) heat = Math.max(heat, Math.abs(s.h[i] / ref.h[i] - 1));
        const t = ref.totals();
        const totals = Math.max(Math.abs(d.mass / t.mass - 1), Math.abs(d.eKin / t.kinetic - 1), Math.abs(d.eInt / t.heat - 1), Math.abs(d.globe!.angularMomentum / t.angular - 1));
        return { s, m: { mass: err[0] / top[0], momentum: err[1] / top[1], heat, clock: Math.abs(d.t / ref.t - 1), totals, t_days: d.t, steps: d.steps } };
      });
      const before = AirRun.scratch;
      AirRun.scratch = 264 * 2562 * 3;
      let differ = 0;
      try {
        await withAir(gpu, air, 16, {}, async (sim) => {
          steps(gpu, sim, 50);
          const s = await sim.readState();
          for (let i = 0; i < s.u.length; i++) if (s.u[i] !== whole.s.u[i]) differ++;
          for (let i = 0; i < s.h.length; i++) if (s.h[i] !== whole.s.h[i]) differ++;
        });
      } finally {
        AirRun.scratch = before;
      }
      const m = whole.m;
      return { pass: m.mass < 3e-5 && m.momentum < 3e-5 && m.heat < 1e-5 && m.clock < 1e-5 && m.totals < 1e-5 && m.steps === 50 && differ === 0, metrics: { ...m, differ_by_groups: differ } };
    },
  },
  {
    id: 'air-rest',
    name: 'Air in layers: still air stays still',
    criterion: 'Air at rest at n = 32 with 20 layers, a day: over level ground, colder with height, no wind above 1e-3 m/s; over a hill 2 km high, of one temperature, none above 0.1 m/s',
    async run(gpu) {
      const hill = (x: number, _y: number, z: number) => 2000 * Math.exp(-((Math.acos(Math.min(1, x * 0.7 + z * 0.714143)) / 0.3) ** 2));
      const m: Record<string, number> = {};
      for (const [name, air] of [['level', restingAir(20, 288, 0.0065)], ['hill', restingAir(20, 300, 0, hill)]] as const) {
        await withAir(gpu, air, 32, { tEnd: 1 }, async (sim) => {
          await sim.runToEnd();
          const d = await sim.diagnostics();
          m[`${name}_wind_m_s`] = d.globe!.maxWind / air.speed;
          m[`${name}_steps`] = d.steps;
        });
      }
      return { pass: m.level_wind_m_s < 1e-3 && m.hill_wind_m_s < 0.1, metrics: m };
    },
  },
  {
    id: 'air-balance',
    name: 'Air in layers: jets in balance keep their shape',
    criterion: 'The balanced jets of Ullrich et al. (2014) without a push, 20 layers, 5 days: at n = 32 the wind north stays under 0.6 m/s and the ground\'s pressure within 1 hPa of even; at n = 64 the pressure\'s spread is under half of that at n = 32; the energy of motion is kept to 2% and 1%, the mass to 1e-5 and all the energy to 1e-4',
    async run(gpu) {
      const air = ullrich(20);
      const m: Record<string, number> = {};
      let pass = true;
      for (const n of [32, 64]) {
        await withAir(gpu, air, n, { tEnd: 5 }, async (sim) => {
          const a = await sim.diagnostics();
          await sim.runToEnd();
          const b = await sim.diagnostics();
          const s = look(sim.grid, air, (await sim.readState()).u);
          m[`north_n${n}`] = s.north;
          m[`spread_n${n}_hpa`] = s.high - s.low;
          m[`kinetic_n${n}`] = b.eKin / a.eKin - 1;
          m[`mass_n${n}`] = b.mass / a.mass - 1;
          m[`energy_n${n}`] = b.eTot / a.eTot - 1;
          pass &&= Math.abs(m[`mass_n${n}`]) < 1e-5 && Math.abs(m[`energy_n${n}`]) < 1e-4 && Math.abs(m[`kinetic_n${n}`]) < 0.64 / n;
        });
      }
      return { pass: pass && m.north_n32 < 0.6 && m.spread_n32_hpa < 2 && m.spread_n64_hpa < 0.5 * m.spread_n32_hpa, metrics: m };
    },
  },
  {
    id: 'air-storm',
    name: 'Air in layers: a small push grows into a line of storms',
    criterion: 'The jets of Ullrich et al. (2014) with a push of 1 m/s, 20 layers: quiet for 4 days, then lows that deepen to under 960 hPa by day 10; the deepest low at n = 32 and 64 agree to 6 hPa on day 8; and the southern half, which had no push, keeps its pressure to 2 hPa at n = 64, and nearer than at n = 32',
    async run(gpu) {
      const air = ullrich(20, 1);
      const m: Record<string, number> = {};
      for (const n of [32, 64]) {
        await withAir(gpu, air, n, { tEnd: 4 }, async (sim) => {
          for (const day of [4, 8, 10]) {
            await runTo(sim, day);
            const s = look(sim.grid, air, (await sim.readState()).u);
            m[`low_day${day}_n${n}`] = s.low;
            let south = 0;
            for (let c = 0; c < sim.grid.cells; c++) if (sim.grid.center[3 * c + 2] < 0) south = Math.max(south, Math.abs(s.ps[c] - 1000));
            m[`south_day${day}_n${n}`] = south;
          }
        });
      }
      return { pass: m.low_day4_n64 > 996 && m.low_day10_n32 < 960 && m.low_day10_n64 < 960 && Math.abs(m.low_day8_n64 - m.low_day8_n32) < 6 && m.south_day10_n64 < Math.min(2, m.south_day10_n32), metrics: m };
    },
  },
  {
    id: 'air-storm-published',
    name: 'Air in layers: the storm is as deep as in published models',
    criterion: 'The jets and the push of Jablonowski & Williamson (2006), n = 64 and their 26 layers: the lowest pressure at the ground on day 9 is 940 to 950 hPa, the band of color that their Fig. 7 shows for all four of their models (they give no table), and on day 8 within 5 hPa of the 960 to 970 of their Fig. 5',
    async run(gpu) {
      const air = jablonowski(26, 1);
      return withAir(gpu, air, 64, { tEnd: 8 }, async (sim) => {
        const m: Record<string, number> = {};
        for (const day of [8, 9]) {
          await runTo(sim, day);
          m[`low_day${day}`] = look(sim.grid, air, (await sim.readState()).u).low;
        }
        return { pass: m.low_day9 > 940 && m.low_day9 < 950 && m.low_day8 > 955 && m.low_day8 < 975, metrics: m };
      });
    },
  },
  {
    id: 'air-views',
    name: 'Air in layers: the map, the column and the mean over longitude show the state',
    criterion: 'Jablonowski & Williamson\'s jets at n = 16 with 12 layers: on the map at 500 hPa and at 5 km, the wind and temperature are those between the two layers around the level, worked out from the state read back (to 1e-4 of the largest); a column read from the GPU is the state\'s own; the mean over longitude is the state\'s mean over each band, to 1e-4',
    async run(gpu) {
      const air = jablonowski(12, 1);
      return withAir(gpu, air, 16, {}, async (sim) => {
        steps(gpu, sim, 20);
        const { u, h } = await sim.readState();
        const g = sim.grid;
        const N = g.cells;
        const col = (c: number) => {
          const a = new Float64Array(4 * air.layers);
          const b = new Float64Array(air.layers);
          for (let k = 0; k < air.layers; k++) {
            for (let i = 0; i < 4; i++) a[4 * k + i] = u[4 * (N * k + c) + i];
            b[k] = h[N * k + c];
          }
          return airColumn(air, g.center.subarray(3 * c, 3 * c + 3), a, b);
        };
        const m: Record<string, number> = { wind: 0, temperature: 0, level: 0, column: 0, mean_wind: 0, mean_temperature: 0 };
        const [w, hh] = sim.displayDims;
        for (const [by, at] of [['pressure', 500], ['height', 5]] as const) {
          sim.setLevel({ by, at });
          for (const f of [[0.55, 0.72], [0.1, 0.3], [0.83, 0.5], [0.42, 0.9]] as [number, number][]) {
            const c = await sim.readColumn(f);
            const nearest = nearestCell(g, c!.lon, c!.lat);
            const own = col(nearest);
            for (let k = 0; k < air.layers; k++) m.column = Math.max(m.column, Math.abs(own.east[k] - c!.east[k]) / (35 * air.speed), Math.abs(own.temperature[k] / c!.temperature[k] - 1), Math.abs(own.height[k] - c!.height[k]) / 30);
            const x = by === 'pressure' ? own.pressure.map((p) => Math.log(p / at)) : own.height.map((z) => at - z);
            const k = x.findIndex((v) => v >= 0);
            const s = -x[k - 1] / (x[k] - x[k - 1]);
            const mix = (v: number[]) => v[k - 1] + s * (v[k] - v[k - 1]);
            const texel: [number, number, number] = [Math.floor(f[0] * w), Math.floor(f[1] * hh), 0];
            const [t1, t2] = await readTexels(gpu.device, sim.fieldTextures(), texel);
            m.wind = Math.max(m.wind, Math.abs(t1[1] / t1[0] - mix(own.east)) / (35 * air.speed), Math.abs(t1[2] / t1[0] - mix(own.north)) / (35 * air.speed));
            m.temperature = Math.max(m.temperature, Math.abs(t2[0] / mix(own.temperature) - 1));
            m.level = Math.max(m.level, by === 'pressure' ? Math.abs(t2[1] - mix(own.height)) / 5 : Math.abs(Math.log(t2[1] * 1000) - (Math.log(own.pressure[k - 1]) + s * Math.log(own.pressure[k] / own.pressure[k - 1]))));
          }
        }
        const sec = (await sim.readSection())!;
        for (let k = 0; k < air.layers; k++) {
          const sum = new Float64Array(3 * sec.bands);
          for (let c = 0; c < N; c++) {
            const b = Math.min(sec.bands - 1, Math.floor((Math.asin(g.center[3 * c + 2]) / Math.PI + 0.5) * sec.bands));
            const o = col(c);
            sum[3 * b] += g.area[c];
            sum[3 * b + 1] += g.area[c] * o.east[k];
            sum[3 * b + 2] += g.area[c] * o.temperature[k];
          }
          for (let b = 0; b < sec.bands; b++) {
            if (!sum[3 * b]) continue;
            const o = 4 * (b + k * sec.bands);
            m.mean_wind = Math.max(m.mean_wind, Math.abs(sec.mean[o] - sum[3 * b + 1] / sum[3 * b]) / (35 * air.speed));
            m.mean_temperature = Math.max(m.mean_temperature, Math.abs(sec.mean[o + 1] / (sum[3 * b + 2] / sum[3 * b]) - 1));
          }
        }
        return { pass: Object.values(m).every((v) => v < 1e-4), metrics: m };
      });
    },
  },
];

function nearestCell(g: GlobeGrid, lon: number, lat: number): number {
  const [a, b] = [(lon * Math.PI) / 180, (lat * Math.PI) / 180];
  const p = [Math.cos(b) * Math.cos(a), Math.cos(b) * Math.sin(a), Math.sin(b)];
  let [best, at] = [-2, 0];
  for (let c = 0; c < g.cells; c++) {
    const d = p[0] * g.center[3 * c] + p[1] * g.center[3 * c + 1] + p[2] * g.center[3 * c + 2];
    if (d > best) [best, at] = [d, c];
  }
  return at;
}
