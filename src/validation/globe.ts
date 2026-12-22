// Validation tests of the shallow-water equations: a vortex in a flat box on the usual grid
// (plans/planet-weather.md stage 0), and the globe's solver (src/sphere/sphere_run.ts).
import type { Gpu } from '../gpu/device';
import { all, PERIODIC, type GlobeSpec, type Problem } from '../problems/types';
import { configFor, type SimConfig } from '../sim';
import { RefShallow, type ShallowState } from '../reference/shallow';
import { SphereRun } from '../sphere/sphere_run';
import { galewskyJet, rossbyHaurwitz, solidZonal } from '../sphere/flows';
import type { GlobeGrid } from '../sphere/grid';
import { withSim, type TestDef } from './tests';

const layer = (over: Partial<Problem>): Problem => ({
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

export function globeProblem(f: { init: ShallowState; units: { radius: number; omega: number; g: number } }, tEnd = Infinity): Problem {
  const globe: GlobeSpec = { ...f.units, init: () => f.init };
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
];
