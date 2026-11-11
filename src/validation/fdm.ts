// Fuzzy dark matter (fdm/fdm_run.ts): free plane waves against the exact solution, the GPU
// against the float64 CPU reference (reference/fdm.ts), and a lone soliton held together.
import type { Gpu } from '../gpu/device';
import { problemById } from '../presets/index';
import type { Problem } from '../problems/types';
import { RefFdm } from '../reference/fdm';
import { solitonDensity } from '../setup/parts/flows/soliton';
import { configFor, Sim, type SimConfig } from '../sim';
import type { FdmRun } from '../fdm/fdm_run';
import type { TestDef } from './tests';

const merger = () => problemById('soliton-merger');

/** A run of a wavefunction preset on a uniform grid, with its run (Sim.quantum). */
async function withFdm<T>(gpu: Gpu, problem: Problem, n: number, over: Partial<SimConfig>, fn: (s: Sim, q: FdmRun) => Promise<T>) {
  const sim = await Sim.create(gpu, configFor(problem, n, over));
  try {
    return await fn(sim, sim.quantum!);
  } finally {
    sim.destroy();
  }
}

/** Steps of the wavefunction, `count` at a time, submitted and finished. */
async function stepFdm(sim: Sim, count: number) {
  const enc = sim.device.createCommandEncoder();
  sim.encodeSteps(enc, count);
  sim.device.queue.submit([enc.finish()]);
  await sim.device.queue.onSubmittedWorkDone();
}

/** The soliton merger's parameters at their defaults, with some changed. */
const solitonParams = (over: Record<string, number> = {}) => ({ ...Object.fromEntries(merger().params!.map((q) => [q.id, q.value])), ...over });

/**
 * A wavefunction preset for the tests: the soliton merger's units and box, with its own
 * wavefunction and parameters.
 */
const quantumProblem = (psi: (x: number, y: number, z: number) => [number, number], over: Partial<Problem> = {}): Problem => {
  const m = merger().quantum!.mPerHbar(solitonParams());
  return { ...merger(), id: 'fdm-test', params: [], quantum: { mPerHbar: () => m, psi: () => psi }, ...over };
};

/** Relative L2 difference between a float32 wavefunction from the GPU and the float64 reference. */
function psiDifference(gpu: Float32Array, ref: RefFdm): number {
  let num = 0;
  let den = 0;
  for (let o = 0; o < ref.re.length; o++) {
    num += (gpu[2 * o] - ref.re[o]) ** 2 + (gpu[2 * o + 1] - ref.im[o]) ** 2;
    den += ref.re[o] ** 2 + ref.im[o] ** 2;
  }
  return Math.sqrt(num / den);
}

export const FDM_TESTS: TestDef[] = [
  {
    id: 'fdm-free-waves',
    name: 'Fuzzy dark matter: free plane waves (32^3, no gravity)',
    criterion: 'After 200 steps, three superposed plane waves match the exact solution, each turning at hbar k^2 / 2m, to 1e-4 (relative L2)',
    async run(gpu) {
      const n = 32;
      const box = merger().box;
      const m = merger().quantum!.mPerHbar(solitonParams());
      const modes = [[1, 0, 0, 1], [0, -2, 1, 0.5], [3, 1, -4, 0.25]].map(([a, b, c, amp]) => ({ k: [a, b, c].map((i) => (2 * Math.PI * i) / box), amp }));
      const exact = (x: number, y: number, z: number, t: number): [number, number] => {
        let re = 0;
        let im = 0;
        for (const { k, amp } of modes) {
          const ph = k[0] * x + k[1] * y + k[2] * z - ((k[0] ** 2 + k[1] ** 2 + k[2] ** 2) / (2 * m)) * t;
          re += amp * Math.cos(ph);
          im += amp * Math.sin(ph);
        }
        return [re, im];
      };
      const prob = quantumProblem((x, y, z) => exact(x, y, z, 0), { gravity: 'off' });
      return withFdm(gpu, prob, n, { tEnd: Infinity }, async (sim, q) => {
        await stepFdm(sim, 200);
        const psi = await q.readPsi();
        const dx = box / n;
        let num = 0;
        let den = 0;
        for (let k = 0, o = 0; k < n; k++)
          for (let j = 0; j < n; j++)
            for (let i = 0; i < n; i++, o += 2) {
              const [re, im] = exact((i + 0.5) * dx - box / 2, (j + 0.5) * dx - box / 2, (k + 0.5) * dx - box / 2, q.t);
              num += (psi[o] - re) ** 2 + (psi[o + 1] - im) ** 2;
              den += re * re + im * im;
            }
        const err = Math.sqrt(num / den);
        return { pass: err < 1e-4, metrics: { l2_error: err, t: q.t, dt: q.dt } };
      });
    },
  },
  {
    id: 'fdm-vs-cpu',
    name: 'Fuzzy dark matter: GPU against the float64 CPU reference (soliton merger, 32^3)',
    criterion: 'After 200 steps, the wavefunction matches the reference to 1e-4 and the initial potential to 1e-5 (relative L2)',
    async run(gpu) {
      const n = 32;
      // Cores resolved by three cells. At the preset's own core radius (0.64 cells at 32^3, as
      // in jaxion's example at its lowest resolution) any difference, round-off included, grows
      // tenfold every 25 steps or so.
      const p = solitonParams({ rc: 1 });
      const prob = merger();
      const m = prob.quantum!.mPerHbar(p);
      const ref = new RefFdm({ n, box: prob.box, m, G: prob.G });
      ref.init(prob.quantum!.psi(n, p));
      return withFdm(gpu, prob, n, { tEnd: Infinity, params: p }, async (sim, q) => {
        const metrics: Record<string, number> = { dt: q.dt };
        const phi0 = await q.readPotential();
        let pn = 0;
        let pd = 0;
        for (let o = 0; o < phi0.length; o++) {
          pn += (phi0[o] - ref.V[o]) ** 2;
          pd += ref.V[o] ** 2;
        }
        metrics.potential_l2 = Math.sqrt(pn / pd);
        // In batches of different sizes, so the kicks between batches are checked too.
        for (const k of [1, 9, 40, 50, 100]) await stepFdm(sim, k);
        for (let i = 0; i < 200; i++) ref.step(q.dt);
        metrics.psi_l2 = psiDifference(await q.readPsi(), ref);
        metrics.time_diff = Math.abs(q.t - ref.t) / ref.t;
        return { pass: metrics.psi_l2 < 1e-4 && metrics.potential_l2 < 1e-5, metrics };
      });
    },
  },
  {
    id: 'fdm-soliton',
    name: 'Fuzzy dark matter: a soliton holds together (64^3)',
    criterion: 'Over about three dynamical times, mass kept to 1e-4, total energy to 1% of the potential energy, the center of mass within a cell, and the central density within 25% of its start',
    async run(gpu) {
      const n = 64;
      // Three cells per core radius, in a box twenty across. The profile of Schive et al. is 5% more
      // compact than the ground state of its mass (half-mass radius 1.45 rc against
      // 3.925 hbar^2 / (G M m^2) = 1.52 rc), so the core breathes: its density falls by some
      // 20% in the first three dynamical times (1 / sqrt(G rho_c) = 0.028), the same at 128^3.
      const rc = 0.5;
      const prob = quantumProblem((x, y, z) => [Math.sqrt(solitonDensity(Math.hypot(x, y, z), rc, 1)), 0], { tEnd: 0.075 });
      return withFdm(gpu, prob, n, {}, async (sim) => {
        const d0 = await sim.diagnostics();
        const steps = await sim.runToEnd();
        const d1 = await sim.diagnostics();
        const peak = d1.ranges[0][1] / d0.ranges[0][1];
        const drift = Math.hypot(...d1.com) / (prob.box / n);
        const metrics = {
          steps,
          mass: d1.mass / d0.mass - 1,
          central_density: peak,
          com_cells: drift,
          // The total is a small difference of large terms: measured against one of them.
          energy: (d1.eTot - d0.eTot) / -d0.eGrav,
          e_kin0: d0.eKin, e_grad0: d0.eInt, e_grav0: d0.eGrav,
          e_kin1: d1.eKin, e_grad1: d1.eInt, e_grav1: d1.eGrav,
        };
        return { pass: Math.abs(metrics.mass) < 1e-4 && Math.abs(peak - 1) < 0.25 && drift < 1 && Math.abs(metrics.energy) < 0.01, metrics };
      });
    },
  },
];
