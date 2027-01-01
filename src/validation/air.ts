// Validation tests of a planet's air in many layers (src/sphere/air_run.ts; docs/numerics.md section 33).
import type { Gpu } from '../gpu/device';
import type { Problem } from '../problems/types';
import { RefAtmosphere } from '../reference/atmosphere';
import { configFor, readTexels, type SimConfig } from '../sim';
import { cyclone } from '../sphere/cyclone';
import { airFlow, globeFlow, globeZoomOf } from '../sphere/flows';
import { NO_FORCING } from '../sphere/forcing';
import type { GlobeRun } from '../sphere/globe_run';
import { SphereRun } from '../sphere/sphere_run';
import { readAthdf, writeAthdf } from '../io/athdf';
import { capture, restartFrom } from '../io/capture';
import { airLevels, jablonowski, restingAir, ullrich, type AirSpec } from '../sphere/air';
import { saturation, VAPOR } from '../sphere/moist';
import { terrainHeights } from '../sphere/terrain';
import { airColumn, AirRun } from '../sphere/air_run';
import { globeCellAt, zoomedMap, type GlobeGrid } from '../sphere/grid';
import { airVolumeDims, globeUnsupported } from '../sphere/shape';
import { globeProblem, layer } from './globe';
import { small } from './air_rise_states';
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

/** The wind to the east averaged over longitude and over days `from` to `to`, sampled every `every`: m/s, by latitude band and layer, with the layers' pressures (hPa). */
async function climate(sim: AirRun, from: number, to: number, every: number, each?: () => Promise<void>) {
  const air = sim.air;
  await runTo(sim, from);
  let sum: Float64Array | null = null;
  let [count, bands] = [0, 0];
  for (let t = from; t <= to; t += every) {
    if (t > from) await runTo(sim, t);
    const s = (await sim.readSection())!;
    bands = s.bands;
    sum ??= new Float64Array(bands * air.layers);
    for (let i = 0; i < sum.length; i++) sum[i] += s.mean[4 * i] / air.speed;
    count++;
    await each?.();
  }
  const sigma = airLevels(air.layers);
  return { bands, wind: sum!.map((v) => v / count), pressure: Array.from({ length: air.layers }, (_, k) => 500 * (sigma[k] + sigma[k + 1])) };
}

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
    criterion: 'Jablonowski & Williamson\'s jets with their push, over their hills, at n = 16 with 10 layers, 50 steps (6 of them with the hand-over across the standard surfaces): every layer\'s mass and momentum within 3e-5 (of the largest) of the float64 reference taking the same steps, the heat within 1e-5 of its own, the clocks to 1e-5 and the totals to 1e-5; and the same to the bit with the layers taken 3 at a time, and with the wind and the vapor in passes of their own',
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
    id: 'air-water-reference',
    name: 'Air in layers: vapor, rain and the mixing over the sea on the GPU are the reference\'s',
    criterion: 'A broad storm over a warm sea with half as much vapor again than Reed & Jablonowski\'s, and over a hill 100 m high, at n = 16 with 10 layers, 50 steps: mass within 3e-5 and momentum within 1e-4 (of the largest) of the float64 reference taking the same steps, the heat within 3e-5 of its own, the vapor within 1e-4 of the most there is and the rain within 1% of the most; it rains; and the same to the bit with the layers taken 3 at a time, and with the wind and the vapor in passes of their own; the same limits on momentum, heat and vapor with a sea whose temperature is given cell by cell and rougher land',
    async run(gpu) {
      const wet = cyclone(10, { size: 1500, depth: 20 });
      const hill = terrainHeights('mountain', 0.05)!;
      const air: AirSpec = { ...wet, init: { ...wet.init, ground: (x, y, z) => wet.gravity * hill(x, y, z) }, moist: { ...wet.moist!, vapor: (x, y, z, out) => { wet.moist!.vapor(x, y, z, out); for (let k = 0; k < 10; k++) out[k] *= 1.5; } } };
      const run = (f: (sim: AirRun) => Promise<Record<string, number>>) => withAir(gpu, air, 16, {}, async (sim) => { steps(gpu, sim, 50); return f(sim); });
      let first: { u: Float32Array; h: Float32Array; q: Float32Array; rain: Float32Array };
      const m = await run(async (sim) => {
        const s = await sim.readState();
        const w = (await sim.readWater())!;
        first = { u: s.u, h: s.h, ...w };
        const ref = new RefAtmosphere(sim.grid, air);
        for (let i = 0; i < 50; i++) ref.step();
        const worst = (a: ArrayLike<number>, b: ArrayLike<number>, use = (_i: number) => true) => {
          let [e, top] = [0, 0];
          for (let i = 0; i < a.length; i++) if (use(i)) { e = Math.max(e, Math.abs(a[i] - b[i])); top = Math.max(top, Math.abs(b[i])); }
          return e / top;
        };
        let heat = 0;
        for (let i = 0; i < s.h.length; i++) heat = Math.max(heat, Math.abs(s.h[i] / ref.h[i] - 1));
        return { mass: worst(s.u, ref.u, (i) => i % 4 === 0), momentum: worst(s.u, ref.u, (i) => i % 4 > 0), heat, vapor: worst(w.q, ref.q), rain: worst(w.rain, ref.rain), most_rain_mm_day: ref.rain.reduce((a, b) => Math.max(a, b)), t_days: ref.t };
      });
      const again = (name: string) => run(async (sim) => {
        const [s, w] = [await sim.readState(), (await sim.readWater())!];
        let differ = 0;
        for (const [a, b] of [[s.u, first.u], [s.h, first.h], [w.q, first.q], [w.rain, first.rain]]) for (let i = 0; i < a.length; i++) if (a[i] !== b[i]) differ++;
        return { [name]: differ };
      });
      // A sea whose temperature is given cell by cell, with land that no height tells apart (a forecast's; AirMoist.surface).
      const patched: AirSpec = { ...air, moist: { ...air.moist!, surface: (x, y, z) => (x > 0.6 ? 0 : 299 + 4 * z + 2 * y), rough: 6e-3 } };
      Object.assign(m, await withAir(gpu, patched, 16, {}, async (sim) => {
        steps(gpu, sim, 50);
        const [s, w] = [await sim.readState(), (await sim.readWater())!];
        const ref = new RefAtmosphere(sim.grid, patched);
        for (let i = 0; i < 50; i++) ref.step();
        let [heat, vapor, most, other, wind, fastest] = [0, 0, 0, 0, 0, 0];
        for (let i = 0; i < s.u.length; i++) if (i % 4) { wind = Math.max(wind, Math.abs(s.u[i] - ref.u[i])); fastest = Math.max(fastest, Math.abs(ref.u[i])); }
        for (let i = 0; i < s.h.length; i++) heat = Math.max(heat, Math.abs(s.h[i] / ref.h[i] - 1));
        for (let i = 0; i < w.q.length; i++) {
          vapor = Math.max(vapor, Math.abs(w.q[i] - ref.q[i]));
          most = Math.max(most, Math.abs(ref.q[i]));
          other = Math.max(other, Math.abs(w.q[i] - first.q[i]));
        }
        return { mapped_momentum: wind / fastest, mapped_heat: heat, mapped_vapor: vapor / most, mapped_changes: other / most };
      }));
      const before = AirRun.scratch;
      try {
        AirRun.scratch = 264 * 2562 * 3;
        Object.assign(m, await again('differ_by_groups'));
        AirRun.scratch = before;
        // (As on a GPU whose passes may bind only 8 buffers: wind and vapor in passes of their own.)
        AirRun.join = false;
        Object.assign(m, await again('differ_apart'), { buffers: gpu.device.limits.maxStorageBuffersPerShaderStage });
      } finally {
        AirRun.scratch = before;
        AirRun.join = true;
      }
      return { pass: m.mass < 3e-5 && m.momentum < 1e-4 && m.heat < 3e-5 && m.vapor < 1e-4 && m.rain < 0.01 && m.mapped_heat < 3e-5 && m.mapped_momentum < 1e-4 && m.mapped_vapor < 1e-4 && m.mapped_changes > 1e-3 && m.most_rain_mm_day > 1 && m.differ_by_groups === 0 && m.differ_apart === 0, metrics: m };
    },
  },
  {
    id: 'air-clouds-reference',
    name: 'Air in layers: clouds and falling rain on the GPU are the reference\'s',
    criterion: 'The broad storm of air-water-reference with half as much vapor again, clouds and rain in the air at the start and a cooling of 5 K a day, at n = 16 with 10 layers, 5 steps of 8 minutes (rain sets in where a cloud passes a threshold, and from there the least difference grows: one of 1e-7 a thousandfold in 30 steps, in the reference alone); and a smaller one on a planet 100 km in radius whose air may speed up and down, 100 steps: mass within 3e-5, momentum within 1e-3, heat within 3e-5 and vapor within 2e-4 (of the most there is) of the float64 reference taking the same steps, cloud and drops within 1% and the rain within 1% of the most; there is cloud and rain in both; and the same to the bit with the layers taken 3 at a time, and with the passes of wind, vapor and drops apart',
    async run(gpu) {
      const cloudy = (a: AirSpec): AirSpec => ({ ...a, moist: { ...a.moist!, clouds: true, vapor: (x, y, z, out) => { a.moist!.vapor(x, y, z, out); for (let k = 0; k < 10; k++) out[k] *= 1.5; } } });
      const wide = cloudy(cyclone(10, { size: 1500, depth: 20 }));
      const large = { ...wide, moist: { ...wide.moist!, cooling: 5, drops: (x: number, _y: number, z: number, out: Float64Array) => { for (let k = 0; k < 10; k++) { out[2 * k] = k < 5 ? 0 : 3e-4 * (1 + x); out[2 * k + 1] = k < 7 ? 0 : 2e-4 * (1 + z); } } } };
      const little = { ...cloudy(cyclone(10, { size: 30, depth: 20 }, { ...small(1e5), omega: 7.292e-5 })), vertical: true };
      const m: Record<string, number> = {};
      const state = async (air: AirSpec, count: number) => withAir(gpu, air, 16, {}, async (sim) => { steps(gpu, sim, count); return { grid: sim.grid, ...(await sim.readState()), ...(await sim.readWater())! }; });
      let pass = true;
      for (const [name, air, count] of [['large', large, 5], ['small', little, 100]] as const) {
        const s = await state(air, count);
        const ref = new RefAtmosphere(s.grid, air);
        for (let i = 0; i < count; i++) ref.step();
        const worst = (a: ArrayLike<number>, b: ArrayLike<number>, use = (_i: number) => true) => {
          let [e, top] = [0, 0];
          for (let i = 0; i < b.length; i++) if (use(i)) { e = Math.max(e, Math.abs(a[i] - b[i])); top = Math.max(top, Math.abs(b[i])); }
          return e / top;
        };
        const e = { mass: worst(s.u, ref.u, (i) => i % 4 === 0), momentum: worst(s.u, ref.u, (i) => i % 4 > 0), heat: worst(s.h, ref.h), vapor: worst(s.q, ref.q), cloud: worst(s.drops!, ref.drops!, (i) => i % 2 === 0), drops: worst(s.drops!, ref.drops!, (i) => i % 2 === 1), rain: worst(s.rain, ref.rain) };
        const most = (i: number) => ref.drops!.reduce((a, b, j) => (j % 2 === i ? Math.max(a, b) : a), 0) * 1000;
        const [cloud, drops, rain] = [most(0), most(1), ref.rain.reduce((a, b) => Math.max(a, b))];
        for (const [k, v] of Object.entries({ ...e, cloud_g_kg: cloud, drops_g_kg: drops, rain_mm_day: rain, t_days: ref.t })) m[`${name}_${k}`] = v;
        pass &&= e.mass < 3e-5 && e.momentum < 1e-3 && e.heat < 3e-5 && e.vapor < 2e-4 && e.cloud < 0.01 && e.drops < 0.01 && e.rain < 0.01 && cloud > 0.01 && drops > 0.01 && rain > 0.1;
      }
      const [whole, before] = [await state(large, 50), AirRun.scratch];
      const differ = async () => {
        const other = await state(large, 50);
        let n = 0;
        for (const k of ['u', 'h', 'q', 'rain', 'drops'] as const) for (let i = 0; i < whole[k]!.length; i++) if (whole[k]![i] !== other[k]![i]) n++;
        return n;
      };
      try {
        AirRun.scratch = 264 * 2562 * 3;
        m.differ_by_groups = await differ();
        AirRun.scratch = before;
        // (As on a GPU whose passes may bind only 8 buffers: wind, vapor and drops in passes of their own.)
        AirRun.join = false;
        m.differ_apart = await differ();
      } finally {
        AirRun.scratch = before;
        AirRun.join = true;
      }
      return { pass: pass && m.differ_by_groups === 0 && m.differ_apart === 0, metrics: m };
    },
  },
  {
    id: 'air-zoom',
    name: 'Air in layers: a grid whose cells crowd around a place',
    criterion: 'The storm in the Atlantic at n = 16 with 10 layers on a grid crowded 4 times around 28 degrees north, 75.5 west, 30 steps: every layer\'s mass within 3e-5 and momentum within 1e-4 (of the largest) of the float64 reference on the same grid, the heat within 3e-5 of its own and the vapor within 1e-4; the page\'s map holds, at every one of 3000 places, the ground\'s pressure of the cell that the grid\'s own tables find there, and so do the probe and the file\'s map; and a state saved on it is not read back onto an even grid',
    async run(gpu) {
      const setup = { flow: 'atlantic', layers: 10, zoom: 4 } as const;
      const air = airFlow(setup);
      const zoom = globeZoomOf(setup)!;
      const problem = airProblem(air);
      problem.globe = { ...problem.globe!, layers: 10, moist: true, zoom: () => zoom };
      const cfg = configFor(problem, 16, { ndim: 2 });
      const sim = await AirRun.create(gpu, cfg);
      try {
        steps(gpu, sim, 30);
        const [s, w] = [await sim.readState(), (await sim.readWater())!];
        const ref = new RefAtmosphere(sim.grid, air);
        for (let i = 0; i < 30; i++) ref.step();
        const worst = (a: ArrayLike<number>, b: ArrayLike<number>, use = (_i: number) => true) => {
          let [e, top] = [0, 0];
          for (let i = 0; i < a.length; i++) if (use(i)) { e = Math.max(e, Math.abs(a[i] - b[i])); top = Math.max(top, Math.abs(b[i])); }
          return e / top;
        };
        let heat = 0;
        for (let i = 0; i < s.h.length; i++) heat = Math.max(heat, Math.abs(s.h[i] / ref.h[i] - 1));
        const { ps } = look(sim.grid, air, s.u);
        const snap = await capture(sim);
        const [W, H] = sim.displayDims;
        const map = (await sim.readMaps())[0];
        let [wrong, off] = [0, 0];
        for (let q = 0; q < 3000; q++) {
          // (The middles of texels of the file's map, spread evenly over the sphere.)
          const z = 1 - (2 * (q + 0.5)) / 3000;
          const f = [((2.399963 * q) / (2 * Math.PI)) % 1, Math.asin(z) / Math.PI + 0.5];
          const [i, j] = [Math.floor(f[0] * W), Math.floor(f[1] * H)];
          const texel = sim.texelAt([(i + 0.5) / W, (j + 0.5) / H]);
          const on = zoomedMap(zoom, [(texel[0] + 0.5) / W, (texel[1] + 0.5) / H]);
          const [a, b] = [2 * Math.PI * (on[0] - 0.5), Math.PI * (on[1] - 0.5)];
          const here = ps[globeCellAt(16, [Math.cos(b) * Math.cos(a), Math.cos(b) * Math.sin(a), Math.sin(b)], zoom)] / 1000;
          if (Math.abs(map[4 * (texel[1] * W + texel[0])] - here) > 1e-5) wrong++;
          if (Math.abs(snap.data.rho![j * W + i] - here) > 1e-5) wrong++;
          if (q % 100) continue;
          const p = (await sim.probe([f[0], f[1], 0.5]))!;
          if (Math.abs(p.u1[0] - ps[globeCellAt(16, [Math.cos((p.globe!.lat * Math.PI) / 180) * Math.cos((p.globe!.lon * Math.PI) / 180), Math.cos((p.globe!.lat * Math.PI) / 180) * Math.sin((p.globe!.lon * Math.PI) / 180), Math.sin((p.globe!.lat * Math.PI) / 180)], zoom)] / 1000) > 1e-5) wrong++;
          const d = Math.abs(p.globe!.lon - 360 * (f[0] - 0.5));
          off = Math.max(off, Math.min(d, 360 - d) * Math.cos((p.globe!.lat * Math.PI) / 180), Math.abs(p.globe!.lat - 180 * (f[1] - 0.5)));
        }
        const file = await readAthdf(await writeAthdf(snap, undefined, 1));
        const even = airProblem(air);
        even.globe = { ...even.globe!, layers: 10, moist: true };
        const saved = { ...cfg, ...restartFrom(file, problem, false, 16) };
        const m = {
          mass: worst(s.u, ref.u, (i) => i % 4 === 0), momentum: worst(s.u, ref.u, (i) => i % 4 > 0), heat, vapor: worst(w.q, ref.q),
          spacing_km: sim.grid.minSpacing * 6371.22, wrong_places: wrong, probe_off_degrees: off, taken_back: +!globeUnsupported(saved), taken_by_even: +!globeUnsupported({ ...saved, problem: even }),
        };
        return { pass: m.mass < 3e-5 && m.momentum < 1e-4 && m.heat < 3e-5 && m.vapor < 1e-4 && wrong === 0 && off < 8 && m.taken_back === 1 && m.taken_by_even === 0, metrics: m };
      } finally {
        sim.destroy();
      }
    },
  },
  {
    id: 'air-restart',
    name: 'Planet: saved, read back from its file and gone on with',
    criterion: 'Moist air driven over the Earth\'s land (n = 16, 10 layers), the same with clouds where it may speed up and down, a layer of fluid with dye and a mountain (n = 16), and one stirred by random eddies (n = 16), each saved after 21 steps to an .athdf file, read back and stepped 21 more: every number of the state is within 2e-6 of the largest of its kind in the run that went on, at the same time and step',
    async run(gpu) {
      const m: Record<string, number> = {};
      let pass = true;
      const water = globeFlow({ flow: 'mountain' });
      const air = airFlow({ flow: 'climate', moist: true, terrain: 'earth', layers: 10 });
      const problems = {
        air: airProblem(air, 5),
        rising: airProblem({ ...airFlow({ flow: 'climate', moist: true, clouds: true, terrain: 'earth', layers: 10 }), vertical: true }, 5),
        stirred: globeProblem({ ...water, forcing: { ...NO_FORCING, stir: 1e-3, eddies: 12 } }, 5),
        layer: globeProblem({ ...water, dye: (_x, _y, z) => (z > 0 ? 1 : 0) }, 5),
      };
      for (const [name, problem] of Object.entries(problems)) {
        const cfg = configFor(problem, 16, {});
        const make = (c: SimConfig): Promise<GlobeRun> => (problem.globe!.air ? AirRun.create(gpu, c) : SphereRun.create(gpu, c));
        const go = (s: GlobeRun, count: number) => {
          const enc = gpu.device.createCommandEncoder();
          s.encodeSteps(enc, count);
          gpu.device.queue.submit([enc.finish()]);
        };
        const whole = await make(cfg);
        go(whole, 21);
        const file = await readAthdf(await writeAthdf(await capture(whole), undefined, 1));
        go(whole, 21);
        const a = await whole.saveCells();
        whole.destroy();
        const again = await make({ ...cfg, ...restartFrom(file, problem, false, 16) });
        go(again, 21);
        const b = await again.saveCells();
        again.destroy();
        const { info, cells } = a.globe;
        const N = cells.length / info.rows.length;
        const most: Record<string, number> = {};
        const off: Record<string, number> = {};
        info.rows.forEach((row, r) => {
          const kind = row.split('.')[0].replace(/[XYZ]$/, '');
          for (let i = r * N; i < (r + 1) * N; i++) {
            most[kind] = Math.max(most[kind] ?? 0, Math.abs(cells[i]));
            off[kind] = Math.max(off[kind] ?? 0, Math.abs(cells[i] - b.globe.cells[i]));
          }
        });
        for (const k of Object.keys(most)) {
          m[`${name}_${k}`] = off[k] / Math.max(most[k], 1e-30);
          pass &&= m[`${name}_${k}`] < 2e-6;
        }
        m[`${name}_time`] = b.time / a.time - 1;
        m[`${name}_steps`] = b.steps - a.steps;
        pass &&= Math.abs(m[`${name}_time`]) < 1e-6 && b.steps === a.steps && a.steps === 42;
      }
      return { pass, metrics: m };
    },
  },
  {
    id: 'air-cyclone',
    name: 'Air in layers: a weak storm over a warm sea grows into a hurricane, and not without the water',
    criterion: 'Reed & Jablonowski\'s vortex (20 m/s) on a planet of half the Earth\'s radius, n = 64, 20 layers: with water, after 3 days the wind passes 40 m/s, the lowest pressure is under 980 hPa, the air over the storm at a height of about 400 hPa is at least 5 K warmer than far away, and the storm has moved north and west; the same air dry stays under 25 m/s and above 1000 hPa for a day; the mass is kept to 1e-5',
    async run(gpu) {
      const air = airFlow({ flow: 'cyclone', layers: 20 });
      const m: Record<string, number> = {};
      for (const [name, a, days] of [['wet', air, 3], ['dry', { ...air, moist: undefined }, 1]] as const) {
        await withAir(gpu, a, 64, { tEnd: days }, async (sim) => {
          const first = await sim.diagnostics();
          await sim.runToEnd();
          const d = await sim.diagnostics();
          m[`${name}_wind_m_s`] = d.globe!.maxWind / air.speed;
          m[`${name}_lowest_hpa`] = 1000 * d.globe!.air!.ground[0];
          m[`${name}_mass`] = d.mass / first.mass - 1;
          if (name === 'dry') return;
          const [s, w, N, K] = [await sim.readState(), (await sim.readWater())!, sim.grid.cells, air.layers];
          const { ps } = look(sim.grid, air, s.u);
          const eye = ps.indexOf(ps.reduce((x, y) => Math.min(x, y)));
          const [x, y, z] = sim.grid.center.subarray(3 * eye, 3 * eye + 3);
          m.eye_lat = (Math.asin(z) * 180) / Math.PI;
          m.eye_lon = (Math.atan2(y, x) * 180) / Math.PI;
          // The layer whose middle is nearest 400 hPa, there and on the far side.
          const sigma = airLevels(K);
          const k = Array.from({ length: K }, (_, i) => Math.abs(0.5 * (sigma[i] + sigma[i + 1]) - 0.4)).reduce((b, v, i, l) => (v < l[b] ? i : b), 0);
          const T = (c: number) => {
            const of = (b: ArrayLike<number>, n: number) => Float64Array.from({ length: n * K }, (_, i) => b[n * (N * Math.floor(i / n) + c) + (i % n)]);
            return airColumn(air, sim.grid.center.subarray(3 * c, 3 * c + 3), of(s.u, 4), of(s.h, 1), of(w.q, 1)).temperature[k];
          };
          m.warm_core_k = T(eye) - T(globeCellAt(sim.grid.n, [-x, -y, z]));
          m.most_rain_mm_day = w.rain.reduce((a, b) => Math.max(a, b));
        });
      }
      return { pass: m.wet_wind_m_s > 40 && m.wet_wind_m_s < 90 && m.wet_lowest_hpa < 980 && m.wet_lowest_hpa > 900 && m.warm_core_k > 5 && m.eye_lat > 12 && m.eye_lon < 49 && m.dry_wind_m_s < 25 && m.dry_lowest_hpa > 1000 && Math.abs(m.wet_mass) < 1e-5 && Math.abs(m.dry_mass) < 1e-5, metrics: m };
    },
  },
  {
    id: 'air-moist-climate',
    name: 'Air in layers: the jets and rain of the moist Held-Suarez test',
    criterion: 'Thatcher & Jablonowski (2016), n = 32, 20 layers, days 30 to 70: a jet of 50 to 75 m/s between 22 and 38 degrees in each half (published: about 65 at 30 degrees), 1.8 to 2.8 mm of rain a day over the globe (published: 2.1), at least 4 a day within 10 degrees of the equator and at most half the mean from 10 to 20 degrees',
    async run(gpu) {
      const air = airFlow({ flow: 'climate', moist: true, layers: 20, warm: 294, cold: 229 });
      return withAir(gpu, air, 32, {}, async (sim) => {
        const g = sim.grid;
        const [rain, area] = [new Float64Array(18), new Float64Array(18)];
        const c = await climate(sim, 30, 70, 2, async () => {
          const w = (await sim.readWater())!;
          for (let i = 0; i < g.cells; i++) {
            const b = Math.min(17, Math.floor((Math.asin(g.center[3 * i + 2]) * 18) / Math.PI + 9));
            rain[b] += w.rain[i] * g.area[i];
            area[b] += g.area[i];
          }
        });
        const m: Record<string, number> = {};
        for (const [name, south] of [['north', 0], ['south', 1]] as const) {
          let best = 0;
          c.wind.forEach((v, i) => {
            const b = i % c.bands;
            if (b < c.bands / 2 === !!south && v > c.wind[best]) best = i;
          });
          m[`jet_${name}_m_s`] = c.wind[best];
          m[`jet_${name}_lat`] = Math.abs((((best % c.bands) + 0.5) * 180) / c.bands - 90);
        }
        const over = (...b: number[]) => b.reduce((s, i) => s + rain[i], 0) / b.reduce((s, i) => s + area[i], 0);
        m.rain_mm_day = over(...Array.from({ length: 18 }, (_, i) => i));
        m.rain_equator = over(8, 9);
        m.rain_dry_belts = over(7, 10);
        const jet = (n: string) => m[`jet_${n}_m_s`] > 50 && m[`jet_${n}_m_s`] < 75 && m[`jet_${n}_lat`] > 22 && m[`jet_${n}_lat`] < 38;
        return { pass: jet('north') && jet('south') && m.rain_mm_day > 1.8 && m.rain_mm_day < 2.8 && m.rain_equator > 4 && m.rain_dry_belts < 0.5 * m.rain_mm_day, metrics: m };
      });
    },
  },
  {
    id: 'air-drive-reference',
    name: 'Air in layers: heating, drag and mixing on the GPU are the reference\'s',
    criterion: 'The heated Earth and the hot Jupiter at n = 16 with 10 layers, 50 steps from a state with top-heavy columns: mass and momentum within 3e-5 (of the largest) of the float64 reference taking the same steps, the heat within 1e-5 of its own; and no column is left top-heavy by more than 1e-5',
    async run(gpu) {
      const m: Record<string, number> = {};
      for (const flow of ['climate', 'hotair'] as const) {
        const base = airFlow({ flow, layers: 10, ...(flow === 'hotair' ? { radius: 1e5, day: 83.11 } : {}) });
        // (Every third or so stretch of longitude has its two middle layers the wrong way up.)
        const air: AirSpec = { ...base, init: { sample: (x, y, z, out) => {
          base.init.sample(x, y, z, out);
          const f = 1 + 0.15 * Math.max(0, x * y * 2);
          out[5 * 6 + 4] *= f;
          out[5 * 8 + 4] *= f;
        } } };
        await withAir(gpu, air, 16, {}, async (sim) => {
          steps(gpu, sim, 50);
          const s = await sim.readState();
          const ref = new RefAtmosphere(sim.grid, air);
          for (let i = 0; i < 50; i++) ref.step();
          const top = [0, 0];
          const err = [0, 0];
          let [heat, over] = [0, 0];
          for (let i = 0; i < s.u.length; i++) {
            const a = i % 4 ? 1 : 0;
            top[a] = Math.max(top[a], Math.abs(ref.u[i]));
            err[a] = Math.max(err[a], Math.abs(s.u[i] - ref.u[i]));
          }
          for (let i = 0; i < s.h.length; i++) {
            heat = Math.max(heat, Math.abs(s.h[i] / ref.h[i] - 1));
            if (i >= sim.grid.cells) over = Math.max(over, s.h[i] / s.h[i - sim.grid.cells] - 1);
          }
          Object.assign(m, { [`${flow}_mass`]: err[0] / top[0], [`${flow}_momentum`]: err[1] / top[1], [`${flow}_heat`]: heat, [`${flow}_top_heavy`]: over });
        });
      }
      return { pass: Object.entries(m).every(([k, v]) => v < (/mass|momentum/.test(k) ? 3e-5 : 1e-5)), metrics: m };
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
    id: 'air-mountains',
    name: 'Air in layers: still air over mountains nearly stays still',
    criterion: 'n = 64, 20 layers, a day: still air that is colder with height moves at no more than 8 m/s anywhere over the Earth\'s land and 0.25 m/s in the rms, and at 2 and 0.05 m/s over a lone mountain 2000 m high',
    async run(gpu) {
      const m: Record<string, number> = {};
      const ms = (k: 'earth' | 'mountain') => terrainHeights(k)!;
      for (const [name, air] of [['earth', restingAir(20, 288, 0.0065, ms('earth'))], ['mountain', restingAir(20, 288, 0.0065, ms('mountain'))]] as const) {
        await withAir(gpu, air, 64, { tEnd: 1 }, async (sim) => {
          await sim.runToEnd();
          const d = await sim.diagnostics();
          m[`${name}_wind_m_s`] = d.globe!.maxWind / air.speed;
          const { u } = await sim.readState();
          let [s, w] = [0, 0];
          for (let q = 0; q < u.length; q += 4) {
            const a = sim.grid.area[(q / 4) % sim.grid.cells] * u[q];
            s += a * (u[q + 1] ** 2 + u[q + 2] ** 2 + u[q + 3] ** 2) / u[q] ** 2 / air.speed ** 2;
            w += a;
          }
          m[`${name}_rms_m_s`] = Math.sqrt(s / w);
        });
      }
      return { pass: m.earth_wind_m_s < 8 && m.earth_rms_m_s < 0.25 && m.mountain_wind_m_s < 2 && m.mountain_rms_m_s < 0.05, metrics: m };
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
    id: 'air-spot',
    name: 'Air in layers: a great spot over a deep wind',
    criterion: 'Jupiter\'s air of the preset great-red-spot-layers, 20 layers. Without storms, the jets and the deep wind stay in balance for 3 days: the wind north is under 7 m/s at n = 32 (of winds up to 200), and under half of that at n = 64. With the spot at n = 64, after 3 days its high still has over 1.3 times the largest wind north with the deep wind than without it, and the mass is kept to 1e-5',
    async run(gpu) {
      const m: Record<string, number> = {};
      const planet = { flow: 'deepspot', radius: 71492, day: 9.925, layers: 20 } as const;
      for (const [name, n, over] of [['still_n32', 32, { spot: 0 }], ['still_n64', 64, { spot: 0 }], ['spot', 64, {}], ['spot_no_deep', 64, { deep: 0 }]] as const) {
        const air = airFlow({ ...planet, ...over });
        await withAir(gpu, air, n, { tEnd: 3 }, async (sim) => {
          const a = await sim.diagnostics();
          await sim.runToEnd();
          const b = await sim.diagnostics();
          m[`north_${name}`] = look(sim.grid, air, (await sim.readState()).u).north;
          m[`mass_${name}`] = b.mass / a.mass - 1;
        });
      }
      const mass = Object.entries(m).every(([k, v]) => !k.startsWith('mass') || Math.abs(v) < 1e-5);
      return { pass: mass && m.north_still_n32 < 7 && m.north_still_n64 < 0.5 * m.north_still_n32 && m.north_spot > 1.3 * m.north_spot_no_deep, metrics: m };
    },
  },
  {
    id: 'air-climate',
    name: 'Air in layers: the heated Earth has the jets of Held and Suarez',
    criterion: 'The heating and drag of Held & Suarez (1994) at n = 32 with 20 layers, averaged over longitude and days 100 to 300: in each half of the globe one jet of 24 to 36 m/s (theirs: roughly 30) at 35 to 55 degrees and 150 to 350 hPa; near the ground winds to the east of 5 to 11 m/s at middle latitudes (theirs: almost 8) and to the west in the tropics; the two halves agree to 4 m/s, and the mass is kept to 1e-5',
    async run(gpu) {
      const air = airFlow({ flow: 'climate', layers: 20 });
      return withAir(gpu, air, 32, { tEnd: 100 }, async (sim) => {
        const a = await sim.diagnostics();
        const mean = await climate(sim, 100, 300, 2);
        const b = await sim.diagnostics();
        const { bands, wind } = mean;
        const m: Record<string, number> = { mass: b.mass / a.mass - 1, tropics_ground: 0 };
        for (const [name, half] of [['south', 0], ['north', 1]] as const) {
          let [top, lat, hpa, ground] = [-Infinity, 0, 0, -Infinity];
          for (let j = 0; j < bands; j++) {
            const l = 180 * ((j + 0.5) / bands - 0.5);
            if (l > 0 !== !!half) continue;
            for (let k = 0; k < air.layers; k++) {
              const v = wind[j + k * bands];
              if (Math.abs(l) > 20 && mean.pressure[k] > 100 && v > top) [top, lat, hpa] = [v, l, mean.pressure[k]];
            }
            ground = Math.max(ground, wind[j + (air.layers - 1) * bands]);
            if (Math.abs(l) < 20) m.tropics_ground += (wind[j + (air.layers - 1) * bands] * 180) / bands / 40;
          }
          Object.assign(m, { [`${name}_jet`]: top, [`${name}_lat`]: lat, [`${name}_hpa`]: hpa, [`${name}_ground`]: ground });
        }
        const ok = (s: 'north' | 'south') => m[`${s}_jet`] > 24 && m[`${s}_jet`] < 36 && Math.abs(m[`${s}_lat`]) > 35 && Math.abs(m[`${s}_lat`]) < 55 && m[`${s}_hpa`] > 150 && m[`${s}_hpa`] < 350 && m[`${s}_ground`] > 5 && m[`${s}_ground`] < 11;
        return { pass: ok('north') && ok('south') && m.tropics_ground < -1 && Math.abs(m.north_jet - m.south_jet) < 4 && Math.abs(m.mass) < 1e-5, metrics: m };
      });
    },
  },
  {
    id: 'air-earth',
    name: 'Air in layers: the heated Earth with its mountains keeps its jets, bent into standing waves',
    criterion: 'As air-climate, over the Earth\'s land, days 100 to 260: a jet of 20 to 40 m/s in each half at 30 to 60 degrees; the wind north and south near 300 hPa, averaged over those days, is what waves that stand still leave, and its rms between 40 and 55 degrees is over 1.5 times larger in the north, where the great ranges are, than in the south; and the mass is kept to 1e-5',
    async run(gpu) {
      const air = airFlow({ flow: 'climate', layers: 20, terrain: 'earth' });
      return withAir(gpu, air, 32, { tEnd: 100 }, async (sim) => {
        const a = await sim.diagnostics();
        const g = sim.grid;
        const heights = new Float64Array(g.cells * air.layers);
        let count = 0;
        const mean = await climate(sim, 100, 260, 2, async () => {
          // The wind north at each layer: averaged over the days, what is left of it stands still.
          const { u } = await sim.readState();
          for (let q = 0; q < heights.length; q++) heights[q] += u[4 * q + 3] / u[4 * q] / Math.max(Math.hypot(g.center[3 * (q % g.cells)], g.center[3 * (q % g.cells) + 1]), 1e-3) / air.speed;
          count++;
        });
        const b = await sim.diagnostics();
        const m: Record<string, number> = { mass: b.mass / a.mass - 1 };
        for (const [name, half] of [['south', -1], ['north', 1]] as const) {
          let [top, lat, hpa] = [-Infinity, 0, 0];
          for (let j = 0; j < mean.bands; j++) {
            const l = 180 * ((j + 0.5) / mean.bands - 0.5);
            if (l * half < 20) continue;
            for (let k = 0; k < air.layers; k++) if (mean.pressure[k] > 100 && mean.wind[j + k * mean.bands] > top) [top, lat, hpa] = [mean.wind[j + k * mean.bands], l, mean.pressure[k]];
          }
          const jet = mean.pressure.reduce((i, p, k, p_) => (Math.abs(p - 300) < Math.abs(p_[i] - 300) ? k : i), 0);
          let [s, w] = [0, 0];
          for (let c = 0; c < g.cells; c++) {
            const l = (Math.asin(g.center[3 * c + 2]) * 180) / Math.PI;
            if (Math.abs(l - 47.5 * half) > 7.5) continue;
            s += g.area[c] * (heights[jet * g.cells + c] / count) ** 2;
            w += g.area[c];
          }
          Object.assign(m, { [`${name}_jet`]: top, [`${name}_lat`]: lat, [`${name}_hpa`]: hpa, [`${name}_standing`]: Math.sqrt(s / w) });
        }
        const ok = (s: 'north' | 'south') => m[`${s}_jet`] > 20 && m[`${s}_jet`] < 40 && Math.abs(m[`${s}_lat`]) > 30 && Math.abs(m[`${s}_lat`]) < 60;
        return { pass: ok('north') && ok('south') && m.north_standing > 1.5 * m.south_standing && Math.abs(m.mass) < 1e-5, metrics: m };
      });
    },
  },
  {
    id: 'air-hot-jupiter',
    name: 'Air in layers: a hot Jupiter\'s air streams around it to the east',
    criterion: 'The shallow hot Jupiter of Menou & Rauscher (2009) at n = 32 with 15 layers, averaged over longitude and days 100 to 200: the fastest wind to the east 1000 to 1350 m/s and to the west 500 to 750 (Heng et al. 2011: 1239 and 630 with a spectral code, 1096 and 554 with finite differences); the mass is kept to 1e-5',
    async run(gpu) {
      const air = airFlow({ flow: 'hotair', radius: 1e5, day: 83.11, layers: 15 });
      return withAir(gpu, air, 32, { tEnd: 100 }, async (sim) => {
        const a = await sim.diagnostics();
        const { wind } = await climate(sim, 100, 200, 2);
        const b = await sim.diagnostics();
        let [east, west] = [0, 0];
        for (const v of wind) [east, west] = [Math.max(east, v), Math.min(west, v)];
        const m = { east, west, mass: b.mass / a.mass - 1, fastest: b.globe!.maxWind / air.speed };
        return { pass: east > 1000 && east < 1350 && west < -500 && west > -750 && Math.abs(m.mass) < 1e-5, metrics: m };
      });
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
  {
    id: 'air-depth',
    name: 'Air in layers: the view in depth shows the state at every height',
    criterion: 'Jablonowski & Williamson\'s jets at n = 16 with 12 layers: over 60 places, at each of the 40 heights the view in depth holds, the temperature, wind speed and wind east are those worked out from the state read back: between the two layers around the height, blended between the three cells around the place (to 0.002 of the color range, the texture\'s own precision); its range for the colors is that of the columns over all cells, to 1e-4',
    async run(gpu) {
      const air = jablonowski(12, 1);
      const n = 16;
      return withAir(gpu, air, n, {}, async (sim) => {
        steps(gpu, sim, 20);
        const { u, h } = await sim.readState();
        const g = sim.grid;
        const N = g.cells;
        const [W, H, Z] = airVolumeDims(n);
        const depth = sim.airVolume!;
        const radiusKm = (86.4 * air.radius) / air.speed;
        const top = depth.thickness * radiusKm;
        const d = gpu.device;
        const view = d.createBuffer({ size: 80, usage: GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST });
        const range = d.createBuffer({ size: 132 * 4, usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST | GPUBufferUsage.COPY_SRC });
        const m: Record<string, number> = { top_km: top };
        let pass = top > 20 && top < 45;
        const key = (k: number) => {
          const b = new Uint32Array([k & 0x80000000 ? k ^ 0x80000000 : ~k]);
          return new Float32Array(b.buffer)[0];
        };
        // The columns at the view's heights, a field at a time.
        const fields: [string, number, number, number, (c: ReturnType<typeof airColumn>) => number[]][] = [
          ['temperature', 1, 150, 350, (c) => c.temperature],
          ['speed', 4, 0, 50 * air.speed, (c) => c.east.map((e, k) => Math.hypot(e, c.north[k]))],
          ['east', 5, -50 * air.speed, 50 * air.speed, (c) => c.east],
        ];
        for (const [name, id, lo, hi, of] of fields) {
          const at = new Float64Array(N * Z);
          for (let c = 0; c < N; c++) {
            const a = new Float64Array(4 * air.layers);
            const b = new Float64Array(air.layers);
            for (let k = 0; k < air.layers; k++) {
              for (let i = 0; i < 4; i++) a[4 * k + i] = u[4 * (N * k + c) + i];
              b[k] = h[N * k + c];
            }
            const col = airColumn(air, g.center.subarray(3 * c, 3 * c + 3), a, b);
            const v = of(col);
            for (let j = 0; j < Z; j++) {
              const z = ((j + 0.5) / Z) * top;
              const k = col.height.findIndex((x) => x <= z);
              at[N * j + c] = k === 0 ? v[0] : k < 0 ? v[air.layers - 1] : v[k] + ((z - col.height[k]) / (col.height[k - 1] - col.height[k])) * (v[k - 1] - v[k]);
            }
          }
          const vb = new ArrayBuffer(80);
          new Uint32Array(vb, 0, 2).set([id, 0]);
          new Float32Array(vb, 8, 2).set([lo, hi]);
          d.queue.writeBuffer(view, 0, vb);
          d.queue.writeBuffer(range, 0, new Uint32Array([0xffffffff, 0, 0xffffffff, 0]));
          const enc = d.createCommandEncoder();
          const p = enc.beginComputePass();
          depth.encode(p, sim.cur, view, range);
          p.end();
          d.queue.submit([enc.finish()]);
          const tex = await readHalf(d, depth.texture, W, H, Z);
          let off = 0;
          for (let s = 0; s < 60; s++) {
            const i = (s * 37 + 5) % W;
            const j = Math.floor(((s + 0.5) / 60) * H);
            const [lon, lat] = [2 * Math.PI * ((i + 0.5) / W - 0.5), Math.PI * ((j + 0.5) / H - 0.5)];
            const q = [Math.cos(lat) * Math.cos(lon), Math.cos(lat) * Math.sin(lon), Math.sin(lat)];
            const [cells, w] = around(g, q);
            for (let z = 0; z < Z; z++) {
              const x = cells.reduce((sum, c, k) => sum + w[k] * at[N * z + c], 0);
              off = Math.max(off, Math.abs(tex[i + W * (j + H * z)] - (x - lo) / (hi - lo)));
            }
          }
          const r = new Uint32Array((await sim.readBuffer(range)).buffer);
          let [least, most] = [Infinity, -Infinity];
          for (const x of at) [least, most] = [Math.min(least, x), Math.max(most, x)];
          const ends = Math.max(Math.abs(key(r[0]) - least), Math.abs(key(r[1]) - most)) / (hi - lo);
          m[name] = off;
          m[`${name}_range`] = ends;
          pass &&= off < 2e-3 && ends < 1e-4;
        }
        view.destroy();
        range.destroy();
        return { pass, metrics: m };
      });
    },
  },
  {
    id: 'air-sky',
    name: 'Air in layers: the view from space draws its clouds from the state',
    criterion: 'A broad storm over a warm sea, with half as much vapor again, at n = 16 with 10 layers, 20 steps: over 200 places, the relative humidity of the high, middle and low air and the root of the rain on the map that the clouds are drawn from are those worked out from the state read back and blended between the three cells around, within 2e-3 (the rain within 1e-3 of its largest); and the wind that carries the small clouds nowhere passes the 9 m/s that it is held to',
    async run(gpu) {
      const wet = cyclone(10, { size: 1500, depth: 20 });
      // (Half as much vapor again, so that it rains, as in air-water-reference.)
      const air: AirSpec = { ...wet, moist: { ...wet.moist!, vapor: (x, y, z, out) => { wet.moist!.vapor(x, y, z, out); for (let k = 0; k < 10; k++) out[k] *= 1.5; } } };
      const n = 16;
      return withAir(gpu, air, n, {}, async (sim) => {
        steps(gpu, sim, 20);
        const [{ u, h }, water] = await Promise.all([sim.readState(), sim.readWater()]);
        const { q, rain } = water!;
        const { cells: N } = sim.grid;
        const K = air.layers;
        const of = [0, 1, 2, 3].map(() => new Float64Array(N));
        for (let c = 0; c < N; c++) {
          let top = 0;
          const sum = [0, 0, 0];
          const mass = [0, 0, 0];
          for (let k = 0; k < K; k++) {
            const i = N * k + c;
            const p = top + 0.5 * u[4 * i];
            top += u[4 * i];
            const b = p > 0.12 && p <= 0.42 ? 0 : p > 0.42 && p <= 0.7 ? 1 : p > 0.7 && p < 0.93 ? 2 : -1;
            if (b < 0) continue;
            const T = (h[i] * p ** air.kappa) / air.cp / (1 + VAPOR.lighter * q[i]);
            sum[b] += (u[4 * i] * q[i]) / saturation(1e5 * p, T, air.moist!.R);
            mass[b] += u[4 * i];
          }
          for (let b = 0; b < 3; b++) of[b][c] = sum[b] / mass[b];
          of[3][c] = Math.sqrt(rain[c]);
        }
        const sky = sim.sky!;
        while (!sky.textures) await new Promise((r) => setTimeout(r, 10));
        const d = gpu.device;
        const enc = d.createCommandEncoder();
        const pass = enc.beginComputePass();
        sky.encode(pass, sim.cur);
        pass.end();
        d.queue.submit([enc.finish()]);
        const [W, H] = sim.displayDims;
        const m: Record<string, number> = {};
        for (const [b, name] of ['high', 'middle', 'low', 'rain'].entries()) {
          const tex = await readHalf(d, sky.textures.clouds, W, H, 1, b);
          const most = Math.max(...of[b]);
          let off = 0;
          for (let s = 0; s < 200; s++) {
            const [i, j] = [(s * 37 + 5) % W, Math.floor(((s + 0.5) / 200) * H)];
            const [lon, lat] = [2 * Math.PI * ((i + 0.5) / W - 0.5), Math.PI * ((j + 0.5) / H - 0.5)];
            const [cells, w] = around(sim.grid, [Math.cos(lat) * Math.cos(lon), Math.cos(lat) * Math.sin(lon), Math.sin(lat)]);
            off = Math.max(off, Math.abs(tex[i + W * j] - cells.reduce((a, c, k) => a + w[k] * of[b][c], 0)));
          }
          m[name] = b === 3 ? off / most : off;
          m[`${name}_most`] = most;
        }
        const [e, nn] = await Promise.all([0, 1].map((c) => readHalf(d, sky.textures!.wind, 72, 36, 1, c)));
        // (A meter a second, in radians a day on this planet.)
        m.carry_m_s = e.reduce((a, x, i) => Math.max(a, Math.hypot(x, nn[i])), 0) / air.speed;
        return { pass: m.high < 2e-3 && m.middle < 2e-3 && m.low < 2e-3 && m.rain < 1e-3 && m.rain_most > 0.1 && m.carry_m_s > 0.5 && m.carry_m_s < 9.01, metrics: m };
      });
    },
  },
];

/** A channel (the red one, unless told) of an rgba16float volume. */
async function readHalf(d: GPUDevice, texture: GPUTexture, w: number, h: number, z: number, channel = 0): Promise<Float32Array> {
  const row = Math.ceil((8 * w) / 256) * 256;
  const buf = d.createBuffer({ size: row * h * z, usage: GPUBufferUsage.COPY_DST | GPUBufferUsage.MAP_READ });
  const enc = d.createCommandEncoder();
  enc.copyTextureToBuffer({ texture }, { buffer: buf, bytesPerRow: row, rowsPerImage: h }, [w, h, z]);
  d.queue.submit([enc.finish()]);
  await buf.mapAsync(GPUMapMode.READ);
  const a = new Uint16Array(buf.getMappedRange());
  const out = new Float32Array(w * h * z);
  for (let q = 0; q < out.length; q++) {
    const b = a[(Math.floor(q / w) * row) / 2 + 4 * (q % w) + channel];
    const e = (b >> 10) & 31;
    out[q] = (b & 0x8000 ? -1 : 1) * (e ? 2 ** (e - 15) * (1 + (b & 1023) / 1024) : 2 ** -14 * ((b & 1023) / 1024));
  }
  buf.destroy();
  return out;
}

/** The three cells around a direction, and its place among them as shares: the nearest, and the two of its neighbors whose triangle holds it. */
function around(g: GlobeGrid, q: number[]): [number[], number[]] {
  const at = (c: number) => [0, 1, 2].map((a) => g.point[3 * c + a]);
  const cross = (a: number[], b: number[]) => [a[1] * b[2] - a[2] * b[1], a[2] * b[0] - a[0] * b[2], a[0] * b[1] - a[1] * b[0]];
  const dot = (a: number[], b: number[]) => a[0] * b[0] + a[1] * b[1] + a[2] * b[2];
  let [best, c] = [-2, 0];
  for (let i = 0; i < g.cells; i++) {
    const x = dot(q, at(i));
    if (x > best) [best, c] = [x, i];
  }
  const near = [...g.nbr.subarray(6 * c, 6 * c + 6)].filter((x) => x >= 0 && x < g.cells);
  let pick: [number, number[], number[]] = [-Infinity, [c], [1]];
  for (const a of near)
    for (const b of near) {
      if (a >= b || !g.nbr.subarray(6 * a, 6 * a + 6).includes(b)) continue;
      const [A, B, C] = [at(c), at(a), at(b)];

      const det = dot(A, cross(B, C));
      const w = [dot(q, cross(B, C)) / det, dot(A, cross(q, C)) / det, dot(A, cross(B, q)) / det];
      const least = Math.min(...w);
      const sum = w[0] + w[1] + w[2];
      if (least > pick[0]) pick = [least, [c, a, b], w.map((x) => x / sum)];
    }
  return [pick[1], pick[2]];
}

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
