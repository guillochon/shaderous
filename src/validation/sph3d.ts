// Spherical runs in 3D, (r, theta, phi) (plans/spherical-3d.md): theta from the cut theta_c to
// pi - theta_c, phi from -pi/2 to pi/2 between reflecting faces. Gas at rest, a blast at the
// origin against the 2D (r, theta) run, and a blast off the origin (its symmetry in phi, and
// conservation inside walls). Registered through validation/frames.ts.
import { REFLECT, type Prim, type Problem } from '../problems/types';
import type { Sim, SimConfig } from '../sim';
import { sphGrid } from '../spherical';
import { withAmr, withSim, type TestDef } from './tests';
import type { AmrSim } from '../amr/amr_sim';
import { problemById } from '../presets/index';
import { closedForm } from '../reference/sr';

const CUT = (10 * Math.PI) / 180;

/** A 3D spherical run from rMin to rMax, ideal gas, from init(r, theta, phi) with (v_r, v_theta, v_phi) as (vx, vy, vz). */
function ball(rMin: number, rMax: number, log: boolean, init: (r: number, th: number, ph: number) => Prim, over: Partial<Problem> = {}): Problem {
  return {
    id: 'spherical-3d', label: 'Spherical 3D', blurb: '', eos: 'ideal', eosParams: { gamma: 1.4 },
    bcLo: [REFLECT, REFLECT, REFLECT], bcHi: [REFLECT, REFLECT, REFLECT], gravity: 'off', G: 0, box: rMax - rMin, tEnd: 0.1, supports2d: true,
    geometry: 'spherical', sphere: { rMin, log, thetaCut: CUT }, init: () => (r, th, ph) => init(r, th, ph), ...over,
  } as Problem;
}
const at = (rho: number, p: number, vr = 0, vt = 0, vp = 0): Prim => ({ rho, vx: vr, vy: vt, vz: vp, p, s: 0 });
const OPEN: Partial<SimConfig> = { ndim: 3, limiter: 'mc' };

/** Step a run exactly n times. */
async function stepN(sim: Sim | AmrSim, n: number) {
  const enc = sim.device.createCommandEncoder();
  sim.encodeSteps(enc, n);
  sim.device.queue.submit([enc.finish()]);
  await sim.device.queue.onSubmittedWorkDone();
}

/** Totals of mass and energy over the cells, with their volumes. */
async function totals(sim: Sim) {
  const { u1, u2 } = await sim.readState();
  const g = sphGrid(sim.cfg);
  const n = g.n;
  let m = 0;
  let e = 0;
  for (let k = 0; k < n; k++)
    for (let j = 0; j < n; j++)
      for (let i = 0; i < n; i++) {
        const o = 4 * ((k * n + j) * n + i);
        const dv = g.volume(i, j);
        m += u1[o] * dv;
        e += u2[o] * dv;
      }
  return { m, e };
}

/** The radius of the density's peak along each (theta, phi) ray, and their spread. */
async function shellRays(sim: Sim, ndim: 2 | 3) {
  const { u1 } = await sim.readState();
  const g = sphGrid(sim.cfg);
  const n = g.n;
  const nk = ndim === 3 ? n : 1;
  const radii: number[] = [];
  for (let k = 0; k < nk; k++)
    for (let j = 0; j < n; j++) {
      let best = 0;
      for (let i = 0; i < n; i++) if (u1[4 * ((k * n + j) * n + i)] > u1[4 * ((k * n + j) * n + best)]) best = i;
      radii.push(g.r(best));
    }
  return { mean: radii.reduce((a, b) => a + b, 0) / radii.length, spread: Math.max(...radii) - Math.min(...radii) };
}

/** A 3D spherical block grid's leaves: each cell's level grid and (i, j, k) on it. */
async function leaves3(sim: AmrSim) {
  const c = await sim.readLeaves();
  const box = sim.cfg.problem.box;
  const rMin = sim.cfg.problem.sphere!.rMin;
  const grids = new Map<number, ReturnType<typeof sphGrid>>();
  const cells: { g: ReturnType<typeof sphGrid>; i: number; j: number; k: number; q: number }[] = [];
  for (let q = 0; q < c.count; q++) {
    const n = Math.round(box / c.dx[q]);
    let g = grids.get(n);
    if (!g) grids.set(n, (g = sphGrid({ problem: sim.cfg.problem, n, ndim: 3 })));
    const at = (x: number, lo: number) => Math.round((x - lo) / c.dx[q] - 0.5);
    cells.push({ g, i: at(c.x[q], rMin), j: at(c.y[q], 0), k: at(c.z[q], -box / 2), q });
  }
  return { c, cells };
}

/** Totals of mass and energy over the leaves. */
async function leafTotals(sim: AmrSim) {
  const { c, cells } = await leaves3(sim);
  let m = 0;
  let e = 0;
  for (const { g, i, j, q } of cells) {
    const dv = g.volume(i, j);
    m += c.u1[4 * q] * dv;
    e += c.u2[4 * q] * dv;
  }
  return { m, e };
}

export const SPH3D_TESTS: TestDef[] = [
  {
    id: 'sph3d-rest',
    name: 'Spherical 3D: gas at rest',
    criterion: 'Uniform gas at rest (rho 1, p 1) in (r, theta, phi) from r = 0.05 to 1.05, theta from 10 to 170 degrees, phi from -90 to 90, 64^3 cells, uniform and logarithmic in r, 100 steps: the largest speed stays below 1e-6 (the faces’ weighed pressures balance the sources; the phi faces weigh the same and cancel)',
    async run(gpu) {
      const metrics: Record<string, number> = {};
      let pass = true;
      for (const log of [false, true]) {
        await withSim(gpu, ball(0.05, 1.05, log, () => at(1, 1)), 64, OPEN, async (sim) => {
          await stepN(sim, 100);
          const { u1 } = await sim.readState();
          let vmax = 0;
          for (let o = 0; o < u1.length; o += 4) vmax = Math.max(vmax, Math.hypot(u1[o + 1], u1[o + 2], u1[o + 3]) / u1[o]);
          metrics[log ? 'max_v_logarithmic' : 'max_v_uniform'] = vmax;
          pass &&= vmax < 1e-6;
        });
      }
      return { pass, metrics };
    },
  },
  {
    id: 'sph3d-blast',
    name: 'Spherical 3D: a blast at the origin, against the 2D (r, theta) run',
    criterion: 'p = 100 inside r = 0.15 in gas at rho 1, p 0.01 (gamma 1.4), r from 0.05 to 1.05, to t = 0.03, at 64 cells per axis: the shell (the density’s peak) at one radius on every (theta, phi) ray of the 3D run, to half a cell; and within half a cell of the 2D (r, theta) run’s',
    async run(gpu) {
      const blast = (r: number) => at(1, r < 0.15 ? 100 : 0.01);
      const n = 64;
      const dr = 1 / n;
      const three = await withSim(gpu, ball(0.05, 1.05, false, (r) => blast(r), { tEnd: 0.03 }), n, OPEN, async (sim) => {
        await sim.runToEnd();
        return shellRays(sim, 3);
      });
      const two = await withSim(gpu, ball(0.05, 1.05, false, (r) => blast(r), { tEnd: 0.03, sphere: { rMin: 0.05, log: false } }), n, { ndim: 2, limiter: 'mc' }, async (sim) => {
        await sim.runToEnd();
        return shellRays(sim, 2);
      });
      return {
        pass: three.spread <= 0.5 * dr + 1e-9 && Math.abs(three.mean - two.mean) <= 0.5 * dr,
        metrics: { shell_3d: three.mean, shell_3d_spread_cells: three.spread / dr, shell_2d: two.mean, difference_cells: (three.mean - two.mean) / dr },
      };
    },
  },
  {
    id: 'sph3d-offcenter',
    name: 'Spherical 3D: a blast off the origin, its mirror symmetry in phi and conservation',
    criterion: 'p = 100 in a ball of radius 0.1 centered at r = 0.5 on the equator (phi = 0) in gas at rho 1, p 0.01, walls on every face, 64^3, 150 steps: mass and energy conserved to 1e-6; the same ball at phi = 0.4 conserves them too; and the state mirror-symmetric under phi -> -phi to within twice what the same ball keeps under y -> -y on a 3D Cartesian grid (1.8e-3 of the largest density: the Newtonian scheme does not hold a mirror image to rounding in 3D, Cartesian or not)',
    async run(gpu) {
      const metrics: Record<string, number> = {};
      let pass = true;
      for (const ph0 of [0, 0.4]) {
        const c = [0.5 * Math.cos(ph0), 0.5 * Math.sin(ph0), 0];
        const init = (r: number, th: number, ph: number) => {
          const x = r * Math.sin(th) * Math.cos(ph) - c[0];
          const y = r * Math.sin(th) * Math.sin(ph) - c[1];
          const z = r * Math.cos(th);
          return at(1, Math.hypot(x, y, z) < 0.1 ? 100 : 0.01);
        };
        await withSim(gpu, ball(0.05, 1.05, false, init), 64, OPEN, async (sim) => {
          const a = await totals(sim);
          await stepN(sim, 150);
          const b = await totals(sim);
          const tag = ph0 === 0 ? 'center' : 'off';
          metrics[`${tag}_mass_drift`] = Math.abs(b.m / a.m - 1);
          metrics[`${tag}_energy_drift`] = Math.abs(b.e / a.e - 1);
          pass &&= metrics[`${tag}_mass_drift`] < 1e-6 && metrics[`${tag}_energy_drift`] < 1e-6;
          if (ph0 === 0) {
            const { u1 } = await sim.readState();
            const n = 64;
            let worst = 0;
            let peak = 0;
            for (let k = 0; k < n; k++)
              for (let j = 0; j < n; j++)
                for (let i = 0; i < n; i++) {
                  const a1 = u1[4 * ((k * n + j) * n + i)];
                  const a2 = u1[4 * (((n - 1 - k) * n + j) * n + i)];
                  if (Math.abs(a1 - a2) > worst) {
                    worst = Math.abs(a1 - a2);
                    metrics.worst_i = i;
                    metrics.worst_j = j;
                    metrics.worst_k = k;
                  }
                  peak = Math.max(peak, a1);
                }
            metrics.phi_mirror_error = worst / peak;
          }
        });
      }
      // The reference: the same ball on a 3D Cartesian grid, its mirror y -> -y.
      const cart = { id: 'cart', label: 'cart', blurb: '', eos: 'ideal', eosParams: { gamma: 1.4 }, bcLo: [REFLECT, REFLECT, REFLECT], bcHi: [REFLECT, REFLECT, REFLECT], gravity: 'off', G: 0, box: 1, tEnd: 0.1, supports2d: true,
        init: () => (x: number, y: number, z: number) => at(1, Math.hypot(x - 0.2, y, z) < 0.1 ? 100 : 0.01) } as Problem;
      await withSim(gpu, cart, 64, OPEN, async (sim) => {
        await stepN(sim, 150);
        const { u1 } = await sim.readState();
        const n = 64;
        let worst = 0;
        let peak = 0;
        for (let k = 0; k < n; k++)
          for (let j = 0; j < n; j++)
            for (let i = 0; i < n; i++) {
              const a1 = u1[4 * ((k * n + j) * n + i)];
              const a2 = u1[4 * ((k * n + (n - 1 - j)) * n + i)];
              worst = Math.max(worst, Math.abs(a1 - a2));
              peak = Math.max(peak, a1);
            }
        metrics.cartesian_y_mirror_error = worst / peak;
      });
      pass &&= metrics.phi_mirror_error < 2 * metrics.cartesian_y_mirror_error;
      return { pass, metrics };
    },
  },
  {
    id: 'sph3d-blocks',
    name: 'Spherical 3D on blocks: a blast at the origin and one off it',
    criterion: 'The blast of sph3d-blast on two levels, 64 cells finest: its shell on every leaf ray (theta, phi) at the uniform grid’s radius, to a finest cell; the off-center ball of sph3d-offcenter (at phi = 0.4) on two levels to t = 0.05, with one timestep and with blocks stepping up to 4 times apart (some in a bin above 0): mass and energy over the leaves conserved to 1e-6',
    async run(gpu) {
      const metrics: Record<string, number> = {};
      let pass = true;
      const n = 64;
      const dr = 1 / n;
      const blast = (r: number) => at(1, r < 0.15 ? 100 : 0.01);
      await withAmr(gpu, ball(0.05, 1.05, false, (r) => blast(r), { tEnd: 0.03 }), n, { ...OPEN, amrLevels: 1 }, async (sim) => {
        await sim.runToEnd();
        const { c, cells } = await leaves3(sim);
        // The density's peak along each finest-level ray: leaves of the finest grid, by (j, k).
        const fine = cells.filter((x) => x.g.n === n);
        const best = new Map<number, { r: number; rho: number }>();
        for (const x of fine) {
          const key = x.k * n + x.j;
          const rho = c.u1[4 * x.q];
          const b = best.get(key);
          if (!b || rho > b.rho) best.set(key, { r: x.g.r(x.i), rho });
        }
        const radii = [...best.values()].map((b) => b.r);
        metrics.blocks_shell = radii.reduce((a, b) => a + b, 0) / radii.length;
        metrics.blocks_shell_spread_cells = (Math.max(...radii) - Math.min(...radii)) / dr;
        metrics.blocks_rays = radii.length;
        metrics.blocks_levels = new Set(Array.from(c.dx)).size;
        metrics.blast_regrids = sim.regrids;
      });
      // The uniform grid's, as sph3d-blast measures it: 0.30781.
      pass &&= Math.abs(metrics.blocks_shell - 0.3078125) <= dr && metrics.blocks_shell_spread_cells <= 1 && metrics.blocks_levels > 1;
      const c0 = [0.5 * Math.cos(0.4), 0.5 * Math.sin(0.4), 0];
      const off = (r: number, th: number, ph: number) => at(1, Math.hypot(r * Math.sin(th) * Math.cos(ph) - c0[0], r * Math.sin(th) * Math.sin(ph) - c0[1], r * Math.cos(th)) < 0.1 ? 100 : 0.01);
      for (const bins of [0, 2]) {
        await withAmr(gpu, ball(0.05, 1.05, false, off, { tEnd: 0.05 }), n, { ...OPEN, amrLevels: 1, timeBins: bins, timeBinsAlways: bins > 0 }, async (sim) => {
          const a = await leafTotals(sim);
          const steps = await sim.runToEnd();
          const b = await leafTotals(sim);
          const tag = bins ? 'bins' : 'one_step';
          metrics[`${tag}_mass_drift`] = Math.abs(b.m / a.m - 1);
          metrics[`${tag}_energy_drift`] = Math.abs(b.e / a.e - 1);
          metrics[`${tag}_regrids`] = sim.regrids;
          metrics[`${tag}_steps`] = steps;
          pass &&= metrics[`${tag}_mass_drift`] < 1e-6 && metrics[`${tag}_energy_drift`] < 1e-6;
          if (bins) {
            const b2 = await sim.readBins();
            metrics.bins_top = Math.max(...sim.tree.leaves().map((l) => b2[l.slot]));
            pass &&= metrics.bins_top > 0;
          }
        });
      }
      return { pass, metrics };
    },
  },
  {
    id: 'sph3d-sr-blast',
    name: 'Spherical 3D: a relativistic blast at the origin, against the 2D (r, theta) run',
    criterion: 'Special relativity: p = 100 inside r = 0.1 in gas at rho 1, p 0.01 (gamma 5/3), r from 0.005 to 0.505, to t = 0.2, at 64 cells per axis (the sr-sph-blast setup): the shell at one radius on every (theta, phi) ray of the 3D run, to half a cell, and within half a cell of the 2D run’s; no cell above the speed limit',
    async run(gpu) {
      const n = 64;
      const dr = 0.5 / n;
      const sr: Partial<SimConfig> = { relativity: 'special', riemann: 'hll', limiter: 'mc', cfl: 0.4, rhoFloor: 1e-10, pFloor: 1e-12 };
      const pr = ball(0.005, 0.505, false, (r) => at(1, r < 0.1 ? 100 : 0.01), { tEnd: 0.2, eosParams: { gamma: 5 / 3 } });
      const peak = async (sim: Sim, ndim: 2 | 3) => {
        const { u1, u2 } = await sim.readState();
        const g = sphGrid(sim.cfg);
        const nk = ndim === 3 ? n : 1;
        const radii: number[] = [];
        for (let k = 0; k < nk; k++)
          for (let j = 0; j < n; j++) {
            let best = -1;
            let bestRho = -1;
            for (let i = 0; i < n; i++) {
              const o = 4 * ((k * n + j) * n + i);
              const rho = closedForm({ D: u1[o], S: [u1[o + 1], u1[o + 2], u1[o + 3]], tau: u2[o] }, u2[o + 1], 5 / 3).rho;
              if (rho > bestRho) [best, bestRho] = [i, rho];
            }
            radii.push(g.r(best));
          }
        const d = await sim.diagnostics();
        return { mean: radii.reduce((a, b) => a + b, 0) / radii.length, spread: Math.max(...radii) - Math.min(...radii), w: d.maxMach };
      };
      const three = await withSim(gpu, pr, n, { ...sr, ndim: 3 }, async (sim) => {
        await sim.runToEnd();
        return peak(sim, 3);
      });
      const two = await withSim(gpu, { ...pr, sphere: { rMin: 0.005, log: false } } as Problem, n, { ...sr, ndim: 2 }, async (sim) => {
        await sim.runToEnd();
        return peak(sim, 2);
      });
      return {
        pass: three.spread <= 0.5 * dr + 1e-9 && Math.abs(three.mean - two.mean) <= 0.5 * dr && Math.max(three.w, two.w) <= 50.1,
        metrics: { shell_3d: three.mean, shell_3d_spread_cells: three.spread / dr, shell_2d: two.mean, difference_cells: (three.mean - two.mean) / dr, max_lorentz_3d: three.w, max_lorentz_2d: two.w },
      };
    },
  },
  {
    id: 'sph3d-jet-breakout',
    name: 'Spherical 3D: the jet breaking out of a star, and with a cooling cocoon and three species (presets)',
    criterion: 'The presets sr-jet-breakout-3d and sr-jet-breakout-cooling-3d on 128 cells finest, 2 levels, to t = 2: the jet’s gas (the passive scalar above 1/2) out of the star (r > 1) within 10 degrees of +x; no floored cell, none above the speed limit. With cooling: the species sum to 1 within 1e-5 and lie in [-1e-4, 1 + 1e-4], the medium’s mass kept to 1e-4 (none has reached the outer face), and the gas inside the star holding less heat than without cooling',
    async run(gpu) {
      const metrics: Record<string, number> = {};
      let pass = true;
      const over: Partial<SimConfig> = { relativity: 'special', limiter: 'mc', cfl: 0.4, ndim: 3, amrLevels: 2, tEnd: 2 };
      const heat: Record<string, number> = {};
      for (const id of ['sr-jet-breakout-3d', 'sr-jet-breakout-cooling-3d']) {
        const tag = id.includes('cooling') ? 'cooling' : 'plain';
        await withAmr(gpu, problemById(id), 128, over, async (sim) => {
          const species = async () => {
            const { c, cells } = await leaves3(sim);
            const X = await sim.readLeafSpecies();
            return { c, cells, X };
          };
          const before = tag === 'cooling' ? await species() : null;
          const steps = await sim.runToEnd();
          const d = await sim.diagnostics();
          const { c, cells } = await leaves3(sim);
          let reach = 0;
          let h = 0;
          for (const x of cells) {
            const r = x.g.r(x.i);
            const th = x.g.theta(x.j);
            const ph = x.g.phi(x.k);
            const ax = Math.acos(Math.sin(th) * Math.cos(ph));
            const D = c.u1[4 * x.q];
            if (ax < (10 * Math.PI) / 180 && c.u2[4 * x.q + 2] / D > 0.5) reach = Math.max(reach, r);
            if (r > 0.1 && r < 1) {
              const pr = closedForm({ D, S: [c.u1[4 * x.q + 1], c.u1[4 * x.q + 2], c.u1[4 * x.q + 3]], tau: c.u2[4 * x.q] }, c.u2[4 * x.q + 1], 4 / 3);
              h += c.u2[4 * x.q + 1] * Math.hypot(1, ...pr.u) * x.g.volume(x.i, x.j);
            }
          }
          heat[tag] = h;
          Object.assign(metrics, { [`${tag}_reach`]: reach, [`${tag}_floored`]: d.floored, [`${tag}_max_lorentz`]: d.maxMach, [`${tag}_steps`]: steps, [`${tag}_blocks`]: sim.tree.stats().leaves });
          pass &&= reach > 1 && d.floored === 0 && d.maxMach <= 50.1;
          if (before) {
            const X = await sim.readLeafSpecies();
            let sum = 0;
            let lo = Infinity;
            let hi = -Infinity;
            for (let q = 0; q < X[0].length; q++) {
              sum = Math.max(sum, Math.abs(X[0][q] + X[1][q] + X[2][q] - 1));
              for (const x of X) {
                lo = Math.min(lo, x[q]);
                hi = Math.max(hi, x[q]);
              }
            }
            const mass = (s: { c: typeof c; cells: typeof cells; X: Float32Array[] }, k: number) => s.cells.reduce((t, x) => t + s.X[k][x.q] * s.c.u1[4 * x.q] * x.g.volume(x.i, x.j), 0);
            const drift = Math.abs(mass({ c, cells, X }, 2) / mass(before, 2) - 1);
            Object.assign(metrics, { cooling_sum_error: sum, cooling_min: lo, cooling_max: hi, cooling_medium_mass_drift: drift });
            pass &&= sum < 1e-5 && lo > -1e-4 && hi < 1 + 1e-4 && drift < 1e-4;
          }
        });
      }
      metrics.heat_ratio = heat.cooling / heat.plain;
      pass &&= metrics.heat_ratio < 1;
      return { pass, metrics };
    },
  },
];
