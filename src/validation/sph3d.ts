// Spherical runs in 3D, (r, theta, phi) (plans/spherical-3d.md): theta from the cut theta_c to
// pi - theta_c, phi from -pi/2 to pi/2 between reflecting faces. Gas at rest, a blast at the
// origin against the 2D (r, theta) run, and a blast off the origin (its symmetry in phi, and
// conservation inside walls). Registered through validation/frames.ts.
import { REFLECT, type Prim, type Problem } from '../problems/types';
import type { Sim, SimConfig } from '../sim';
import { sphGrid } from '../spherical';
import { withSim, type TestDef } from './tests';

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
async function stepN(sim: Sim, n: number) {
  for (let k = 0; k < n; k++) {
    sim.writeParams();
    sim.step();
  }
  await sim.readState();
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
];
