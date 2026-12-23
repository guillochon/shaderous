// Validation tests of the shallow-water equations: a vortex in a flat box on the usual grid
// (plans/planet-weather.md stage 0), and the globe's solver (src/sphere/sphere_run.ts).
import type { Gpu } from '../gpu/device';
import { all, PERIODIC, type GlobeSpec, type Problem } from '../problems/types';
import { configFor, type SimConfig } from '../sim';
import { RefShallow, type ShallowState } from '../reference/shallow';
import { SphereRun } from '../sphere/sphere_run';
import { bandedJets, galewskyJet, globeFlow, rossbyHaurwitz, solidZonal, type GlobeSetup } from '../sphere/flows';
import { NO_FORCING, type GlobeForcing } from '../sphere/forcing';
import type { GlobeGrid } from '../sphere/grid';
import { withSim, type TestDef } from './tests';

export const layer = (over: Partial<Problem>): Problem => ({
  id: 'layer-test', label: 'Layer test', blurb: '', eos: 'barotropic', eosParams: { gamma: 2, K: 0.5 },
  bcLo: all(PERIODIC), bcHi: all(PERIODIC), gravity: 'off', G: 1, box: 1, tEnd: 1, supports2d: true,
  init: () => () => ({ rho: 1, vx: 0, vy: 0, vz: 0, p: 0.5, s: 0 }),
  ...over,
});

/** A vortex of peak wind `fr` times the wave speed 1 at radius R in an f-plane, its depth in balance with it. */
export function flatVortex(fr: number, f: number, R = 0.08, turns = 5): Problem {
  const wind = (r: number) => fr * (r / R) * Math.exp(0.5 * (1 - (r / R) ** 2));
  // h' = f v + v^2 / r, both integrals in closed form, from zero far away.
  const dep = (r: number) => {
    const e = Math.exp(0.5 * (1 - (r / R) ** 2));
    return -f * fr * R * e - 0.5 * fr * fr * e * e;
  };
  return layer({
    id: 'flat-vortex', tEnd: (turns * 2 * Math.PI * R) / fr,
    rotation: () => ({ omega: [0, 0, f / 2], centrifugal: false }),
    init: () => (x, y) => {
      const r = Math.hypot(x, y);
      const v = r > 0 ? wind(r) / r : 0;
      const rho = 1 + dep(r);
      return { rho, vx: -v * y, vy: v * x, vz: 0, p: 0.5 * rho * rho, s: 0 };
    },
  });
}

export function globeProblem(f: { init: ShallowState; units: { radius: number; omega: number; g: number }; forcing?: GlobeForcing; dye?: (x: number, y: number, z: number) => number; ground?: (x: number, y: number, z: number) => number }, tEnd = Infinity): Problem {
  const { forcing, dye, ground } = f;
  const globe: GlobeSpec = { ...f.units, init: () => f.init, forcing: forcing && (() => forcing), dye: dye && (() => dye), ground: ground && (() => ground) };
  return layer({ id: 'globe-test', eosParams: { gamma: 2, K: f.units.g / 2 }, box: 2 * Math.PI * f.units.radius, tEnd, globe });
}

async function withGlobe<T>(gpu: Gpu, p: Problem, n: number, over: Partial<SimConfig>, fn: (s: SphereRun) => Promise<T>): Promise<T> {
  const sim = await SphereRun.create(gpu, configFor(p, n, { ndim: 2, ...over }));
  try {
    return await fn(sim);
  } finally {
    sim.destroy();
  }
}

/** The hot Jupiter of Showman & Polvani (2011), section 3.2: 8.2e7 m, 3.2e-5 rad/s and gH = 4e6 m^2/s^2, one face to its star. */
export const HOT_JUPITER: GlobeSetup = { flow: 'rest', radius: 82000, day: (2 * Math.PI) / 3.2e-5 / 3600, wave: 2000, heat: 'locked' };

/** A run's end at n = 32, 64 and 128 against that at 256, at the cells' own points, which are points of the finer grids too. */
async function converge(gpu: Gpu, p: Problem, order: number, least: number, energy: number) {
  const m: Record<string, number> = {};
  const ends = new Map<number, { grid: GlobeGrid; u: Float32Array }>();
  for (const n of [256, 128, 64, 32]) {
    await withGlobe(gpu, p, n, {}, async (sim) => {
      const a = await sim.diagnostics();
      await sim.runToEnd();
      const b = await sim.diagnostics();
      ends.set(n, { grid: sim.grid, u: await sim.readState() });
      m[`mass_n${n}`] = b.mass / a.mass - 1;
      m[`energy_n${n}`] = b.eTot / a.eTot - 1;
    });
  }
  const fine = ends.get(256)!;
  // Where the finest grid's cells are, by boxes of a tenth of a radius.
  const boxes = new Map<number, number[]>();
  const key = (x: number, y: number, z: number) => Math.floor((x + 1.1) * 25) + 64 * (Math.floor((y + 1.1) * 25) + 64 * Math.floor((z + 1.1) * 25));
  const P = fine.grid.point;
  for (let c = 0; c < fine.grid.cells; c++) {
    const k = key(P[3 * c], P[3 * c + 1], P[3 * c + 2]);
    (boxes.get(k) ?? boxes.set(k, []).get(k)!).push(c);
  }
  let far = 0;
  const rms: number[] = [];
  for (const n of [32, 64, 128]) {
    const { grid, u } = ends.get(n)!;
    let [s, area] = [0, 0];
    for (let c = 0; c < grid.cells; c++) {
      const q = [grid.point[3 * c], grid.point[3 * c + 1], grid.point[3 * c + 2]];
      let [best, d2] = [-1, 1e-3];
      for (let i = -1; i < 2; i++) for (let j = -1; j < 2; j++) for (let k = -1; k < 2; k++) {
        for (const b of boxes.get(key(q[0] + i / 25, q[1] + j / 25, q[2] + k / 25)) ?? []) {
          const d = (P[3 * b] - q[0]) ** 2 + (P[3 * b + 1] - q[1]) ** 2 + (P[3 * b + 2] - q[2]) ** 2;
          if (d < d2) [best, d2] = [b, d];
        }
      }
      far = Math.max(far, Math.sqrt(d2) / fine.grid.minSpacing);
      s += grid.area[c] * (u[4 * c] - fine.u[4 * best]) ** 2;
      area += grid.area[c];
    }
    rms.push(Math.sqrt(s / area));
    m[`depth_n${n}`] = rms.at(-1)!;
  }
  m.order = Math.log2(rms[1] / rms[2]);
  m.points_apart = far;
  const kept = [32, 64, 128, 256].every((n) => Math.abs(m[`mass_n${n}`]) < 1e-6 && Math.abs(m[`energy_n${n}`]) < energy);
  return { pass: kept && rms[1] < rms[0] && rms[2] < rms[1] && m.order > order && rms[2] < least, metrics: m };
}

/** The mean wind eastward (code units) in `bands` of latitude, south to north, over the fluid's area. */
export function zonalWind(g: GlobeGrid, u: ArrayLike<number>, bands: number): number[] {
  const s = new Array<number>(bands).fill(0);
  const w = new Array<number>(bands).fill(0);
  for (let c = 0; c < g.cells; c++) {
    const [x, y, z] = [g.center[3 * c], g.center[3 * c + 1], g.center[3 * c + 2]];
    const b = Math.min(bands - 1, Math.floor((0.5 + Math.asin(Math.max(-1, Math.min(1, z))) / Math.PI) * bands));
    s[b] += (g.area[c] * (x * u[4 * c + 2] - y * u[4 * c + 1])) / (u[4 * c] * Math.hypot(x, y));
    w[b] += g.area[c];
  }
  return s.map((v, i) => v / w[i]);
}

/** A pattern's phase in longitude (radians) and size: its part with `m` lobes, over the northern middle latitudes. */
function lobes(g: GlobeGrid, u: ArrayLike<number>, m: number) {
  let [a, b, w] = [0, 0, 0];
  for (let c = 0; c < g.cells; c++) {
    const z = g.center[3 * c + 2];
    if (z < 0.4 || z > 0.85) continue;
    const lon = Math.atan2(g.center[3 * c + 1], g.center[3 * c]);
    a += g.area[c] * u[4 * c] * Math.cos(m * lon);
    b += g.area[c] * u[4 * c] * Math.sin(m * lon);
    w += g.area[c];
  }
  return { phase: Math.atan2(b, a) / m, size: (2 * Math.hypot(a, b)) / w };
}

/** How a state differs from another: the depth's relative rms error, and the wind north's largest and rms values. */
function compare(g: GlobeGrid, u: ArrayLike<number>, u0: ArrayLike<number>) {
  let [e, s, top, ms, area] = [0, 0, 0, 0, 0];
  for (let c = 0; c < g.cells; c++) {
    const w = g.area[c];
    e += w * (u[4 * c] - u0[4 * c]) ** 2;
    s += w * u0[4 * c] ** 2;
    const rc = Math.hypot(g.center[3 * c], g.center[3 * c + 1]);
    if (rc < 1e-9) continue;
    const north = u[4 * c + 3] / u[4 * c] / rc;
    top = Math.max(top, Math.abs(north));
    ms += w * north * north;
    area += w;
  }
  return { depth: Math.sqrt(e / s), north: top, northRms: Math.sqrt(ms / area) };
}

export const GLOBE_TESTS: TestDef[] = [
  {
    id: 'globe-flat-vortex',
    name: 'Shallow water in a flat box: a balanced vortex keeps its energy',
    criterion: 'A vortex in balance with the Coriolis force (2D, the usual grid with a barotropic gas of gamma = 2 and the low-Mach HLLC flux), at Froude numbers 0.05, 0.1 and 0.2: after 5 turns it has lost under 4% of its kinetic energy at 128^2 at every speed, and under a third of that at 256^2; with the plain HLLC, under 10% at 128^2 (HLL, which a barotropic gas took before, lost 26% at 0.05)',
    async run(gpu) {
      const m: Record<string, number> = {};
      let pass = true;
      for (const fr of [0.05, 0.1, 0.2]) {
        const loss: number[] = [];
        for (const n of [128, 256]) {
          for (const riemann of n === 128 ? (['hllclm', 'hllc'] as const) : (['hllclm'] as const)) {
            const l = await withSim(gpu, flatVortex(fr, 2), n, { ndim: 2, riemann }, async (sim) => {
              const a = await sim.diagnostics();
              await sim.runToEnd();
              return 1 - (await sim.diagnostics()).eKin / a.eKin;
            });
            m[`loss_${riemann}_fr${fr}_n${n}`] = l;
            if (riemann === 'hllc') pass &&= l < 0.1;
            else loss.push(l);
          }
        }
        pass &&= loss[0] < 0.04 && Math.abs(loss[1]) < loss[0] / 3;
      }
      return { pass, metrics: m };
    },
  },
  {
    id: 'globe-gpu-reference',
    name: 'Globe: the GPU takes the steps of the CPU reference',
    criterion: 'Galewsky\'s jet with its bump at n = 16, 50 steps: depth and momentum within 2e-5 (relative to the largest) of the float64 reference taking the same steps, and the clocks agree to 1e-5',
    async run(gpu) {
      const f = galewskyJet(true);
      return withGlobe(gpu, globeProblem(f), 16, {}, async (sim) => {
        const enc = gpu.device.createCommandEncoder();
        sim.encodeSteps(enc, 50);
        gpu.device.queue.submit([enc.finish()]);
        const u = await sim.readState();
        const t = (await sim.diagnostics()).t;
        const ref = new RefShallow(sim.grid, f.init, { ...f.units, limit: true });
        for (let i = 0; i < 50; i++) ref.step();
        const top = [0, 0];
        const err = [0, 0];
        for (let i = 0; i < u.length; i++) {
          const q = i % 4 ? 1 : 0;
          top[q] = Math.max(top[q], Math.abs(ref.u[i]));
          err[q] = Math.max(err[q], Math.abs(u[i] - ref.u[i]));
        }
        const metrics = { depth: err[0] / top[0], momentum: err[1] / top[1], clock: Math.abs(t / ref.t - 1), t_days: t };
        return { pass: metrics.depth < 2e-5 && metrics.momentum < 2e-5 && metrics.clock < 1e-5, metrics };
      });
    },
  },
  {
    id: 'globe-rest',
    name: 'Globe: a layer of even depth stays at rest',
    criterion: 'A uniform depth on a turning planet at n = 32, a day: no wind at all, and no change in depth, to the bit',
    async run(gpu) {
      const f = galewskyJet(false);
      return withGlobe(gpu, globeProblem({ units: f.units, init: () => ({ h: 1, v: [0, 0, 0] }) }, 1), 32, {}, async (sim) => {
        const a = await sim.readState();
        await sim.runToEnd();
        const b = await sim.readState();
        let changed = 0;
        for (let i = 0; i < a.length; i++) if (a[i] !== b[i]) changed++;
        const d = await sim.diagnostics();
        return { pass: changed === 0 && d.maxMach === 0, metrics: { values_changed: changed, froude: d.maxMach, steps: d.steps } };
      });
    },
  },
  {
    id: 'globe-zonal',
    name: 'Globe: a steady wind around the axis stays steady',
    criterion: 'Williamson\'s test 2, once around in 12 days: after 2 days the depth\'s error falls at order 1.8 or better from n = 32 to 128, and the mass is kept to 1e-6',
    async run(gpu) {
      const m: Record<string, number> = {};
      const errs: number[] = [];
      let mass = 0;
      for (const n of [32, 64, 128]) {
        await withGlobe(gpu, globeProblem(solidZonal(), 2), n, {}, async (sim) => {
          const a = await sim.readState();
          const da = await sim.diagnostics();
          await sim.runToEnd();
          const db = await sim.diagnostics();
          const c = compare(sim.grid, await sim.readState(), a);
          errs.push(c.depth);
          m[`depth_n${n}`] = c.depth;
          m[`north_max_ms_n${n}`] = c.north * (6.37122e6 / 86400);
          mass = Math.max(mass, Math.abs(db.mass / da.mass - 1));
          m[`energy_n${n}`] = db.eTot / da.eTot - 1;
        });
      }
      m.order = Math.log2(errs[0] / errs[2]) / 2;
      m.mass = mass;
      return { pass: m.order > 1.8 && mass < 1e-6, metrics: m };
    },
  },
  {
    id: 'globe-ground-reference',
    name: 'Globe: uneven ground on the GPU is the reference\'s, and still water over the Earth\'s mountains stays still',
    criterion: 'The wind over a mountain of Williamson\'s test 5 at n = 16, 50 steps: depth and momentum within 2e-5 (of the largest) of the float64 reference taking the same steps. A level layer 10 km deep over the Earth\'s land at n = 32, 15 days: no wind above 0.02 m/s',
    async run(gpu) {
      const f = globeFlow({ flow: 'mountain' });
      const m = await withGlobe(gpu, globeProblem(f), 16, {}, async (sim) => {
        const enc = gpu.device.createCommandEncoder();
        sim.encodeSteps(enc, 50);
        gpu.device.queue.submit([enc.finish()]);
        const u = await sim.readState();
        const ref = new RefShallow(sim.grid, f.init, { ...f.units, limit: true, ground: f.ground });
        for (let i = 0; i < 50; i++) ref.step();
        const top = [0, 0];
        const err = [0, 0];
        for (let i = 0; i < u.length; i++) {
          const q = i % 4 ? 1 : 0;
          top[q] = Math.max(top[q], Math.abs(ref.u[i]));
          err[q] = Math.max(err[q], Math.abs(u[i] - ref.u[i]));
        }
        const energy = ref.totals().energy;
        return { depth: err[0] / top[0], momentum: err[1] / top[1], energy: Math.abs((await sim.diagnostics()).eTot / energy - 1), still_wind_m_s: 0 } as Record<string, number>;
      });
      const still = globeFlow({ flow: 'rest', terrain: 'earth' });
      await withGlobe(gpu, globeProblem(still, 15), 32, {}, async (sim) => {
        await sim.runToEnd();
        m.still_wind_m_s = (await sim.diagnostics()).globe!.maxWind / still.units.speed;
      });
      return { pass: m.depth < 2e-5 && m.momentum < 2e-5 && m.energy < 1e-5 && m.still_wind_m_s < 0.02, metrics: m };
    },
  },
  {
    id: 'globe-mountain',
    name: 'Globe: the wind over a mountain approaches the finest grid\'s',
    criterion: 'Williamson\'s test 5 (a wind of 20 m/s that meets a mountain 2000 m high), 5 days: the depth\'s rms difference from a run at n = 256 falls from n = 32 to 64 to 128, the last at order 1.2 or better (the mountain has a sharp foot and top), and is under 1e-3 of the mean depth at n = 128; the mass is kept to 1e-6 and the energy to 2e-3',
    async run(gpu) {
      const f = globeFlow({ flow: 'mountain' });
      return converge(gpu, globeProblem(f, 5), 1.2, 1e-3, 2e-3);
    },
  },
  {
    id: 'globe-jet-hill',
    name: 'Globe: the jet with its hill approaches the finest grid\'s',
    criterion: 'Galewsky\'s jet with its hill, 6 days, when it has rolled up: the depth\'s rms difference from a run at n = 256 falls from n = 32 to 64 to 128, the last at order 1.7 or better, and is under 4e-3 of the mean depth at n = 128',
    async run(gpu) {
      return converge(gpu, globeProblem(galewskyJet(true), 6), 1.7, 4e-3, 1e-2);
    },
  },
  {
    id: 'globe-jet',
    name: 'Globe: an undisturbed jet does not feel the grid',
    criterion: 'Galewsky\'s jet without its bump at n = 128: after 5 days the jet has not broken up, with no wind to the north or south over 8 m/s (10% of the jet\'s 80), an rms of it under 1.2 m/s and a depth within 1.5e-3 of the start; and the largest such wind is under half that at n = 64',
    async run(gpu) {
      const m: Record<string, number> = {};
      let pass = false;
      const top: number[] = [];
      const ms = 6.37122e6 / 86400;
      for (const n of [64, 128]) {
        await withGlobe(gpu, globeProblem(galewskyJet(false), 5), n, {}, async (sim) => {
          const a = await sim.readState();
          const da = await sim.diagnostics();
          for (const day of [3, 4, 5]) {
            sim.cfg.tEnd = day;
            sim.writeParams();
            await sim.runToEnd();
            const c = compare(sim.grid, await sim.readState(), a);
            m[`north_max_n${n}_day${day}`] = c.north * ms;
            m[`north_rms_n${n}_day${day}`] = c.northRms * ms;
            m[`depth_n${n}_day${day}`] = c.depth;
            pass = c.north * ms < 8 && c.northRms * ms < 1.2 && c.depth < 1.5e-3;
            if (day === 5) top.push(c.north);
          }
          const db = await sim.diagnostics();
          m[`energy_n${n}`] = db.eTot / da.eTot - 1;
          m[`angular_n${n}`] = db.globe!.angularMomentum / da.globe!.angularMomentum - 1;
          m[`enstrophy_n${n}`] = db.globe!.enstrophy / da.globe!.enstrophy - 1;
        });
      }
      return { pass: pass && top[1] < top[0] / 2, metrics: m };
    },
  },
  {
    id: 'globe-rossby-haurwitz',
    name: 'Globe: a wave of four lobes turns at its rate',
    criterion: 'Williamson\'s test 6: over 5 days the wave turns eastward at 75 to 100% of the rate it would have in a layer of fixed depth (a free surface slows it), at n = 64 and 128 alike to 1%, and its lobes keep 90% of their size at 128',
    async run(gpu) {
      const f = rossbyHaurwitz();
      const m: Record<string, number> = { fixed_depth_deg_day: (f.rate * 180) / Math.PI };
      const rates: number[] = [];
      let kept = 0;
      for (const n of [64, 128]) {
        await withGlobe(gpu, globeProblem(f, 5), n, {}, async (sim) => {
          const a = lobes(sim.grid, await sim.readState(), 4);
          const da = await sim.diagnostics();
          let [last, turned] = [a.phase, 0];
          let b = a;
          for (let day = 1; day <= 5; day++) {
            sim.cfg.tEnd = day;
            sim.writeParams();
            await sim.runToEnd();
            b = lobes(sim.grid, await sim.readState(), 4);
            // (A day's turn is under half the 90 degrees between lobes.)
            turned += b.phase - last - (Math.PI / 2) * Math.round((b.phase - last) / (Math.PI / 2));
            last = b.phase;
          }
          const db = await sim.diagnostics();
          rates.push(turned / 5);
          kept = b.size / a.size;
          m[`deg_day_n${n}`] = (turned / 5) * (180 / Math.PI);
          m[`size_n${n}`] = kept;
          m[`energy_n${n}`] = db.eTot / da.eTot - 1;
          m[`angular_n${n}`] = db.globe!.angularMomentum / da.globe!.angularMomentum - 1;
          m[`enstrophy_n${n}`] = db.globe!.enstrophy / da.globe!.enstrophy - 1;
        });
      }
      const ratio = rates[1] / f.rate;
      m.of_fixed_depth = ratio;
      return { pass: ratio > 0.75 && ratio < 1 && Math.abs(rates[0] / rates[1] - 1) < 0.01 && kept > 0.9, metrics: m };
    },
  },
  {
    id: 'globe-forced-reference',
    name: 'Globe: heating, drag, eddies and a deep wind take the steps of the CPU reference',
    criterion: 'A layer at rest at n = 16 under each pattern of heating with drag, random eddies and a deep wind of 14 jets, 50 steps: depth and momentum within 2e-5 (relative to the largest) of the float64 reference taking the same steps',
    async run(gpu) {
      const m: Record<string, number> = {};
      let pass = true;
      for (const heat of ['locked', 'sun', 'equator'] as const) {
        const f = globeFlow({ ...HOT_JUPITER, heat, contrast: 0.5, tRad: 0.5, tDrag: 2, stir: 200, eddies: 12 });
        const forcing: GlobeForcing = { ...f.forcing, deep: 0.2, jets: 14, bank: { size: -0.2, lat: -0.3, width: 0.15 } };
        await withGlobe(gpu, globeProblem({ ...f, forcing }), 16, {}, async (sim) => {
          const enc = gpu.device.createCommandEncoder();
          sim.encodeSteps(enc, 50);
          gpu.device.queue.submit([enc.finish()]);
          const u = await sim.readState();
          const ref = new RefShallow(sim.grid, f.init, { ...f.units, limit: true, forcing });
          for (let i = 0; i < 50; i++) ref.step();
          const top = [0, 0];
          const err = [0, 0];
          for (let i = 0; i < u.length; i++) {
            const q = i % 4 ? 1 : 0;
            top[q] = Math.max(top[q], Math.abs(ref.u[i]));
            err[q] = Math.max(err[q], Math.abs(u[i] - ref.u[i]));
          }
          m[`depth_${heat}`] = err[0] / top[0];
          m[`momentum_${heat}`] = err[1] / top[1];
          pass &&= err[0] < 2e-5 * top[0] && err[1] < 2e-5 * top[1];
        });
      }
      return { pass, metrics: m };
    },
  },
  {
    id: 'globe-hot-jupiter',
    name: 'Globe: a planet locked to its star has the winds of Showman and Polvani (2011)',
    criterion: 'The two steady states of their Fig. 8 at n = 64: heating in 1 day with a contrast of 1.25 and drag in 1 day (mean eastward wind of 115 m/s at the equator and -215 m/s at 40 to 45 degrees; gH from 1.1 to 5.4e6 m^2/s^2), and heating in 0.1 days with a contrast of 0.2 and no drag (720 and -115 m/s; 3.3 to 4.6e6): winds within 15% of the values read off the figure and gH within 0.2e6',
    async run(gpu) {
      const m: Record<string, number> = {};
      let pass = true;
      const cases = [
        { name: 'drag', set: { contrast: 1.25, tRad: 1, tDrag: 1 }, days: 30, equator: 115, side: -215, range: [1.1, 5.4] },
        { name: 'free', set: { contrast: 0.2, tRad: 0.1 }, days: 100, equator: 720, side: -115, range: [3.3, 4.6] },
      ];
      for (const k of cases) {
        const f = globeFlow({ ...HOT_JUPITER, ...k.set });
        await withGlobe(gpu, globeProblem(f, k.days), 64, {}, async (sim) => {
          await sim.runToEnd();
          const v = zonalWind(sim.grid, await sim.readState(), 61).map((x) => x / f.units.speed);
          const d = await sim.diagnostics();
          const [eq, side] = [v[30], Math.min(...v)];
          const range = d.ranges[0].map((h) => h * 4);
          m[`equator_${k.name}`] = eq;
          m[`side_${k.name}`] = side;
          m[`gh_min_${k.name}`] = range[0];
          m[`gh_max_${k.name}`] = range[1];
          m[`steps_${k.name}`] = d.steps;
          pass &&= Math.abs(eq / k.equator - 1) < 0.15 && Math.abs(side / k.side - 1) < 0.15 && range.every((r, i) => Math.abs(r - k.range[i]) < 0.2);
        });
      }
      return { pass, metrics: m };
    },
  },
  {
    id: 'globe-advect',
    name: 'Globe: a bell of dye is carried alike in every direction',
    criterion: 'Williamson\'s test 1 with dye: a cosine bell a third of a radius in size, carried once around in 12 days by a solid wind about an axis at 0, 45 and 90 degrees to the planet\'s (which does not turn): back at its start the rms error falls at order 1.5 or better from n = 64 to 128, and at 128 is under 5% of the bell; the dye is kept to 1e-5; and the largest error of the three is under 1.5 times the least',
    async run(gpu) {
      const m: Record<string, number> = {};
      let ok = true;
      const units = { ...solidZonal().units, omega: 0 };
      const u0 = (2 * Math.PI) / 12;
      const last: number[] = [];
      for (const angle of [0, 45, 90]) {
        const a = [-Math.sin((angle * Math.PI) / 180), 0, Math.cos((angle * Math.PI) / 180)];
        // The bell's center is on the great circle a quarter turn from the axis, off the pentagons' line.
        const init: ShallowState = (x, y, z) => ({ h: 1 - ((u0 * u0) / (2 * units.g)) * (a[0] * x + a[2] * z) ** 2, v: [u0 * -a[2] * y, u0 * (a[2] * x - a[0] * z), u0 * a[0] * y] });
        const dye = (x: number, y: number, z: number) => {
          const d = Math.atan2(Math.hypot(x, z), y) * 3;
          return d < 1 ? 0.5 * (1 + Math.cos(Math.PI * d)) : 0;
        };
        const errs: number[] = [];
        for (const n of [64, 128]) {
          await withGlobe(gpu, globeProblem({ units, init, dye }, 12), n, {}, async (sim) => {
            const g = sim.grid;
            const read = async () => [(await sim.readDye())!, await sim.readState()] as const;
            const [c0, h0] = await read();
            await sim.runToEnd();
            const [c1, h1] = await read();
            let [e, s, m0, m1] = [0, 0, 0, 0];
            for (let i = 0; i < g.cells; i++) {
              e += g.area[i] * (c1[i] - c0[i]) ** 2;
              s += g.area[i] * c0[i] ** 2;
              m0 += g.area[i] * c0[i] * h0[4 * i];
              m1 += g.area[i] * c1[i] * h1[4 * i];
            }
            errs.push(Math.sqrt(e / s));
            m[`error_${angle}_n${n}`] = errs.at(-1)!;
            ok &&= Math.abs(m1 / m0 - 1) < 1e-5;
          });
        }
        m[`order_${angle}`] = Math.log2(errs[0] / errs[1]);
        ok &&= m[`order_${angle}`] > 1.5 && errs[1] < 0.05;
        last.push(errs[1]);
      }
      return { pass: ok && Math.max(...last) < 1.5 * Math.min(...last), metrics: m };
    },
  },
  {
    id: 'globe-dye',
    name: 'Globe: dye goes where the wind takes it',
    criterion: 'A round patch of dye (a cosine bell 0.35 radii in size, on the equator) in a steady solid wind that goes once around in 12 days: back at its start its rms error falls by more than 3 times from n = 32 to 64, all the dye is there to 1e-5, and its share stays between 0 and 1; and an even dye stays even to 1e-6',
    async run(gpu) {
      const m: Record<string, number> = {};
      const f = solidZonal();
      const bell = (x: number, y: number, z: number) => {
        const d = Math.atan2(Math.hypot(y, z), x) / 0.35;
        return d < 1 ? 0.5 * (1 + Math.cos(Math.PI * d)) : 0;
      };
      const errs: number[] = [];
      let ok = true;
      for (const n of [32, 64]) {
        await withGlobe(gpu, globeProblem({ ...f, dye: bell }, 12), n, {}, async (sim) => {
          const g = sim.grid;
          const total = async () => {
            const [c, u] = [(await sim.readDye())!, await sim.readState()];
            let s = 0;
            for (let i = 0; i < g.cells; i++) s += g.area[i] * u[4 * i] * c[i];
            return { c, s };
          };
          const a = await total();
          await sim.runToEnd();
          const b = await total();
          let [e, s] = [0, 0];
          for (let i = 0; i < g.cells; i++) {
            e += g.area[i] * (b.c[i] - a.c[i]) ** 2;
            s += g.area[i] * a.c[i] ** 2;
          }
          errs.push(Math.sqrt(e / s));
          m[`error_n${n}`] = errs[errs.length - 1];
          m[`kept_n${n}`] = b.s / a.s - 1;
          m[`least_n${n}`] = b.c.reduce((x, y) => Math.min(x, y), 1);
          m[`most_n${n}`] = b.c.reduce((x, y) => Math.max(x, y), 0);
          ok &&= Math.abs(b.s / a.s - 1) < 1e-5 && m[`least_n${n}`] > -1e-6 && m[`most_n${n}`] < 1 + 1e-6;
        });
      }
      const jet = galewskyJet(true);
      await withGlobe(gpu, globeProblem({ ...jet, dye: () => 0.7 }, 1), 32, {}, async (sim) => {
        await sim.runToEnd();
        m.even = (await sim.readDye())!.reduce((x, y) => Math.max(x, Math.abs(y - 0.7)), 0);
      });
      return { pass: ok && errs[1] < errs[0] / 3 && m.even < 1e-6, metrics: m };
    },
  },
  {
    id: 'globe-extremes',
    name: 'Globe: planets at the ends of the settings',
    criterion: 'Planets whose settings lie at the ends of their ranges (large, small, fast and slow ones, slow and fast waves, a heating contrast past the depth of the layer, heating and drag in a quarter of an hour): after 1500 steps at n = 16 every depth is above zero and every wind finite, the mass is kept to 1e-4, and the fastest wind stays under ten times the wave speed',
    async run(gpu) {
      const m: Record<string, number> = {};
      let pass = true;
      const cases: Record<string, GlobeSetup> = {
        large_zonal: { flow: 'zonal', radius: 200000 },
        fast_jet: { flow: 'jet', peak: 200, radius: 200000, day: 2, wave: 50 },
        slow_wave_spot: { flow: 'spot', spot: 300, peak: 200, radius: 1000, day: 5000, wave: 50 },
        dry_night: { flow: 'rest', heat: 'locked', contrast: 1.5, tRad: 0.1, wave: 2000, day: 50 },
        dry_poles: { flow: 'rest', heat: 'equator', contrast: 1.5, tRad: 0.01, radius: 200000, wave: 50 },
        fast_drag: { flow: 'jet', tDrag: 0.01, heat: 'sun', contrast: 1, tRad: 0.01, radius: 200000, wave: 50, stir: 100, eddies: 85 },
      };
      for (const [name, s] of Object.entries(cases)) {
        const f = globeFlow(s);
        await withGlobe(gpu, globeProblem(f), 16, {}, async (sim) => {
          const g = sim.grid;
          const look = async () => {
            const u = await sim.readState();
            let [mass, least, wind] = [0, Infinity, 0];
            for (let c = 0; c < g.cells; c++) {
              mass += g.area[c] * u[4 * c];
              least = u[4 * c] > least ? least : u[4 * c];
              const w = Math.hypot(u[4 * c + 1], u[4 * c + 2], u[4 * c + 3]) / u[4 * c];
              wind = w <= wind ? wind : w;
            }
            return { mass, least, froude: wind / Math.sqrt(f.units.g) };
          };
          const a = await look();
          for (let k = 0; k < 15; k++) {
            const enc = gpu.device.createCommandEncoder();
            sim.encodeSteps(enc, 100);
            gpu.device.queue.submit([enc.finish()]);
          }
          const b = await look();
          m[`least_${name}`] = b.least;
          m[`froude_${name}`] = b.froude;
          m[`mass_${name}`] = b.mass / a.mass - 1;
          pass &&= a.least > 0 && b.least > 0 && b.froude < 10 && Math.abs(b.mass / a.mass - 1) < 1e-4;
        });
      }
      return { pass, metrics: m };
    },
  },
  {
    id: 'globe-storm',
    name: 'Globe: a storm put in by hand starts in balance',
    criterion: 'The storm brush at 45 degrees north on an Earth at rest (30 m/s, 0.06 radii) at n = 128, as a cyclone and an anticyclone: a day later its strongest wind is within 15% of the start, and outside 0.6 radii of its center the wind of the waves it sent off stays under 1 m/s; and jets over a deep wind that moves with them keep their speeds to 2% for 20 days at n = 64',
    async run(gpu) {
      const m: Record<string, number> = {};
      let pass = true;
      const rest = globeFlow({ flow: 'rest' });
      const at = [Math.SQRT1_2, 0, Math.SQRT1_2];
      for (const sign of [1, -1]) {
        await withGlobe(gpu, globeProblem(rest, 1), 128, {}, async (sim) => {
          const enc = gpu.device.createCommandEncoder();
          sim.encodeBrush(enc, { kind: 'storm', pos: [0.5, 0.75, 0], radius: 0.06 / (2 * Math.PI), softness: 0, amount: sign * 30 * rest.units.speed, vel: [0, 0, 0] });
          gpu.device.queue.submit([enc.finish()]);
          const wind = async (far: boolean) => {
            const u = await sim.readState();
            let top = 0;
            for (let c = 0; c < sim.grid.cells; c++) {
              if (far && at[0] * sim.grid.center[3 * c] + at[2] * sim.grid.center[3 * c + 2] > Math.cos(0.6)) continue;
              top = Math.max(top, Math.hypot(u[4 * c + 1], u[4 * c + 2], u[4 * c + 3]) / u[4 * c]);
            }
            return top / rest.units.speed;
          };
          const a = await wind(false);
          await sim.runToEnd();
          const [b, waves] = [await wind(false), await wind(true)];
          const name = sign > 0 ? 'cyclone' : 'anticyclone';
          m[`${name}_start`] = a;
          m[`${name}_day`] = b;
          m[`${name}_waves`] = waves;
          pass &&= Math.abs(a / 30 - 1) < 0.02 && Math.abs(b / a - 1) < 0.15 && waves < 1;
        });
      }
      const spot = globeFlow({ flow: 'spot', radius: 71492, day: 9.925, wave: 400 });
      const jets = bandedJets(50, 14, spot.units, []);
      await withGlobe(gpu, globeProblem({ ...jets, forcing: { ...NO_FORCING, ...jets.deep } }, 20), 64, {}, async (sim) => {
        const a = zonalWind(sim.grid, await sim.readState(), 61);
        await sim.runToEnd();
        const b = zonalWind(sim.grid, await sim.readState(), 61);
        m.jets = Math.max(...b.map((v, i) => Math.abs(v - a[i]))) / Math.max(...a);
      });
      return { pass: pass && m.jets < 0.02, metrics: m };
    },
  },
];
