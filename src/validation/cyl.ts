// Validation tests for axisymmetric (R, z) runs (docs/numerics.md section 22).
// Registered through validation/frames.ts.
import { all, OUTFLOW, OUTFLOW_ONLY, PERIODIC, REFLECT, type Prim, type Problem } from '../problems/types';
import { SEDOV_XI0, SPHERE, spherePotential } from '../presets/names';
import type { Sim } from '../sim';
import { withAmr, withSim, type TestDef } from './tests';
import type { AmrSim } from '../amr/amr_sim';
import { compileSetup } from '../setup/compile';
import type { SetupSpec } from '../setup/spec';

/** Per-block timesteps, two bins, on whether or not they save work (as sph-blocks). */
const BINS = { timeBins: 2, timeBinsAlways: true };

/** An axisymmetric box of side `box` (R from 0 to box, z across it), ideal gas, from `init`. */
function ring(init: (R: number, z: number) => Prim, over: Partial<Problem> = {}): Problem {
  return {
    id: 'axisymmetric', label: 'Axisymmetric', blurb: '', eos: 'ideal', eosParams: { gamma: 1.4 },
    bcLo: [REFLECT, PERIODIC, PERIODIC], bcHi: [OUTFLOW, PERIODIC, PERIODIC], gravity: 'off', G: 0, box: 1, tEnd: 0.1, supports2d: true,
    geometry: 'cylindrical', init: () => (R, z) => init(R, z), ...over,
  };
}

/** Totals over the rings of a run: mass, z momentum, angular momentum R rho v_phi, total energy. */
async function totals(sim: Sim) {
  const { u1, u2 } = await sim.readState();
  const n = sim.cfg.n;
  const dx = sim.cfg.problem.box / n;
  let m = 0;
  let pz = 0;
  let l = 0;
  let e = 0;
  for (let j = 0; j < n; j++)
    for (let i = 0; i < n; i++) {
      const o = 4 * (j * n + i);
      const R = (i + 0.5) * dx;
      const dv = 2 * Math.PI * R * dx * dx;
      m += u1[o] * dv;
      pz += u1[o + 2] * dv;
      l += R * u1[o + 3] * dv;
      e += u2[o] * dv;
    }
  return { m, pz, l, e };
}

/**
 * The species test of a curved grid (cyl-species, sph-species): three species, the middle one
 * uniform at 0.2, from the fractions X0 and X1 before and after with the densities and cell
 * volumes of each. Adds its metrics to `m` under `tag`; whether they pass.
 */
export function judgeSpecies(m: Record<string, number>, tag: string, X0: Float32Array[], X1: Float32Array[], rho0: (q: number) => number, rho1: (q: number) => number, dv0: (q: number) => number, dv1: (q: number) => number): boolean {
  const mass = (X: Float32Array[], rho: (q: number) => number, dv: (q: number) => number) => X.map((x) => x.reduce((t, v, q) => t + v * rho(q) * dv(q), 0));
  const a = mass(X0, rho0, dv0);
  const b = mass(X1, rho1, dv1);
  let flat = 0;
  let sum = 0;
  let lo = Infinity;
  let hi = -Infinity;
  for (let q = 0; q < X1[0].length; q++) {
    flat = Math.max(flat, Math.abs(X1[1][q] - 0.2));
    sum = Math.max(sum, Math.abs(X1[0][q] + X1[1][q] + X1[2][q] - 1));
    for (const x of X1) {
      lo = Math.min(lo, x[q]);
      hi = Math.max(hi, x[q]);
    }
  }
  const drift = Math.max(...b.map((v, i) => Math.abs(v / a[i] - 1)));
  const gas = (rho: (q: number) => number, dv: (q: number) => number, count: number) => { let t = 0; for (let q = 0; q < count; q++) t += rho(q) * dv(q); return t; };
  m[`${tag}_gas_mass_drift`] = Math.abs(gas(rho1, dv1, X1[0].length) / gas(rho0, dv0, X0[0].length) - 1);
  b.forEach((v, i) => (m[`${tag}_species_${i}_mass_drift`] = v / a[i] - 1));
  Object.assign(m, { [`${tag}_uniform_species_error`]: flat, [`${tag}_sum_error`]: sum, [`${tag}_min`]: lo, [`${tag}_max`]: hi, [`${tag}_species_mass_drift`]: drift });
  return flat < 1e-4 && sum < 1e-5 && lo > -1e-4 && hi < 1 + 1e-4 && drift < 1e-5;
}

export const CYL_TESTS: TestDef[] = [
  {
    id: 'cyl-rest',
    name: 'Axisymmetric: uniform gas at rest stays at rest',
    criterion: 'Uniform gas in (R, z), 64^2, between the axis and a reflecting wall: after a sound crossing the largest Mach number is below 1e-5 (the radial faces’ pressure difference and the geometric source cancel to rounding)',
    async run(gpu) {
      const p = ring(() => ({ rho: 1, vx: 0, vy: 0, vz: 0, p: 1, s: 0 }), { bcHi: [REFLECT, PERIODIC, PERIODIC], tEnd: 1 });
      return withSim(gpu, p, 64, { ndim: 2 }, async (sim) => {
        await sim.runToEnd();
        const d = await sim.diagnostics();
        return { pass: d.maxMach < 1e-5, metrics: { max_mach: d.maxMach, mass: d.mass, mass_expected: Math.PI } };
      });
    },
  },
  {
    id: 'cyl-conserve',
    name: 'Axisymmetric: a swirling ring carried along z',
    criterion: 'A dense ring with swirl, carried along the periodic z axis (64^2, walls at the axis and at R = 1): mass, total energy, z momentum and angular momentum R rho v_phi are kept to 1e-5 of their scales over a box crossing',
    async run(gpu) {
      const p = ring((R, z) => {
        const r = Math.hypot(R - 0.5, z);
        const inside = r < 0.2;
        return { rho: inside ? 3 : 1, vx: 0, vy: 1, vz: inside ? 0.5 * (1 - r / 0.2) : 0, p: 1, s: inside ? 1 : 0 };
      }, { bcHi: [REFLECT, PERIODIC, PERIODIC], tEnd: 1 });
      return withSim(gpu, p, 64, { ndim: 2 }, async (sim) => {
        const a = await totals(sim);
        await sim.runToEnd();
        const b = await totals(sim);
        const m = {
          mass: Math.abs(b.m / a.m - 1),
          energy: Math.abs(b.e / a.e - 1),
          z_momentum: Math.abs(b.pz - a.pz) / a.m,
          angular_momentum: Math.abs(b.l / a.l - 1),
          angular_momentum_initial: a.l,
        };
        return { pass: m.mass < 1e-5 && m.energy < 1e-5 && m.z_momentum < 1e-5 && m.angular_momentum < 1e-5, metrics: m };
      });
    },
  },
  {
    id: 'cyl-sedov',
    name: 'Axisymmetric: a point blast is spherical',
    criterion: 'A Sedov blast on the axis (gamma 1.4, 128^2 in (R, z), E = 1 in a sphere of 3 cells): at t = 0.05 the shock radius along R and along z are each within 2% of the 3D similarity solution',
    async run(gpu) {
      const n = 128;
      const dx = 1 / n;
      const r0 = 3 * dx;
      // The energy's density from the rings it is in, so that their total is exactly E.
      let vol = 0;
      for (let j = 0; j < n; j++)
        for (let i = 0; i < n; i++) {
          const R = (i + 0.5) * dx;
          const z = (j + 0.5) * dx - 0.5;
          if (Math.hypot(R, z) < r0) vol += 2 * Math.PI * R * dx * dx;
        }
      const pIn = (0.4 * 1) / vol;
      const p = ring((R, z) => ({ rho: 1, vx: 0, vy: 0, vz: 0, p: Math.hypot(R, z) < r0 ? pIn : 1e-5, s: 0 }), {
        bcLo: [REFLECT, OUTFLOW, PERIODIC], bcHi: [OUTFLOW, OUTFLOW, PERIODIC], tEnd: 0.05,
      });
      return withSim(gpu, p, n, { ndim: 2 }, async (sim) => {
        await sim.runToEnd();
        const { u1 } = await sim.readState();
        const want = SEDOV_XI0['1.4'] * Math.pow(0.05 * 0.05, 0.2);
        // The shock: the outermost cell, along each ray, whose density is above 2.
        let rR = 0;
        for (let i = 0; i < n; i++) if (u1[4 * ((n / 2) * n + i)] > 2) rR = (i + 0.5) * dx;
        let rz = 0;
        for (let j = n / 2; j < n; j++) if (u1[4 * (j * n)] > 2) rz = (j + 0.5) * dx - 0.5;
        const m = { radius_R: rR, radius_z: rz, similarity: want, error_R: Math.abs(rR / want - 1), error_z: Math.abs(rz / want - 1) };
        return { pass: m.error_R < 0.02 && m.error_z < 0.02, metrics: m };
      });
    },
  },
  {
    id: 'cyl-sink',
    name: 'Axisymmetric: a sink on the axis against the same sink in 3D',
    criterion: 'A point mass with a sink in uniform gas at rest: what it takes in by t = 0.1 in (R, z) (32^2, R to 0.5) is within 5% of what it takes in a 3D Cartesian box of the same cell size (64^3), and the mass stays on the axis',
    async run(gpu) {
      const base: Problem = {
        id: 'sink', label: 'Sink', blurb: '', eos: 'ideal', eosParams: { gamma: 5 / 3 },
        bcLo: [OUTFLOW, OUTFLOW, OUTFLOW], bcHi: [OUTFLOW, OUTFLOW, OUTFLOW], gravity: 'off', G: 1, box: 1, tEnd: 0.1,
        init: () => () => ({ rho: 1, vx: 0, vy: 0, vz: 0, p: 0.1, s: 0 }),
        masses: () => [{ gm: 1, pos: [0, 0, 0], vel: [0, 0, 0], soft: 0.05, sinkRadius: 0.06 }],
      };
      const take = async (sim: Sim) => {
        await sim.runToEnd();
        const d = await sim.diagnostics();
        return { acc: d.masses[0].accreted, x: d.masses[0].pos[0], z: d.masses[0].pos[2] };
      };
      const cart = await withSim(gpu, base, 64, {}, take);
      const cyl = await withSim(gpu, { ...base, box: 0.5, geometry: 'cylindrical', bcLo: [REFLECT, OUTFLOW, PERIODIC], bcHi: [OUTFLOW, OUTFLOW, PERIODIC] }, 32, { ndim: 2 }, take);
      const m = { accreted_3d: cart.acc, accreted_axisymmetric: cyl.acc, relative_difference: Math.abs(cyl.acc / cart.acc - 1), off_axis: Math.hypot(cyl.x, cyl.z) };
      return { pass: m.relative_difference < 0.05 && m.off_axis === 0 && cart.acc > 0, metrics: m };
    },
  },
  {
    id: 'cyl-blocks',
    name: 'Axisymmetric: the swirling ring and the blast on blocks',
    criterion: 'On an adaptive mesh of two levels (128^2 finest), the swirling ring carried along z keeps mass, energy and angular momentum to 1e-5 through its re-meshing, and the point blast’s radius along R and along z are within 2% of the similarity solution; both with a single timestep and with per-block timesteps (two bins)',
    async run(gpu) {
      const ringTotals = async (sim: AmrSim) => {
        const c = await sim.readLeaves();
        let m = 0;
        let l = 0;
        let e = 0;
        for (let q = 0; q < c.count; q++) {
          const dv = 2 * Math.PI * c.x[q] * c.dx[q] * c.dx[q];
          m += c.u1[4 * q] * dv;
          l += c.x[q] * c.u1[4 * q + 3] * dv;
          e += c.u2[4 * q] * dv;
        }
        return { m, l, e };
      };
      const swirl = ring((R, z) => {
        const r = Math.hypot(R - 0.5, z);
        const inside = r < 0.2;
        return { rho: inside ? 3 : 1, vx: 0, vy: 1, vz: inside ? 0.5 * (1 - r / 0.2) : 0, p: 1, s: inside ? 1 : 0 };
      }, { bcHi: [REFLECT, PERIODIC, PERIODIC], tEnd: 0.5 });
      const conserve = (bins: boolean) =>
        withAmr(gpu, swirl, 128, { ndim: 2, amrLevels: 2, ...(bins ? BINS : {}) }, async (sim) => {
          const a = await ringTotals(sim);
          await sim.runToEnd();
          const b = await ringTotals(sim);
          const work = bins ? await sim.binWork() : null;
          return {
            mass: Math.abs(b.m / a.m - 1), energy: Math.abs(b.e / a.e - 1), angular_momentum: Math.abs(b.l / a.l - 1), regrids: sim.regrids,
            ...(work ? { work: work.updates / work.single } : {}),
          };
        });
      const cons = await conserve(false);
      const binned = await conserve(true);
      const n = 128;
      const dx = 1 / n;
      const r0 = 3 * dx;
      let vol = 0;
      for (let j = 0; j < n; j++)
        for (let i = 0; i < n; i++) {
          const R = (i + 0.5) * dx;
          const z = (j + 0.5) * dx - 0.5;
          if (Math.hypot(R, z) < r0) vol += 2 * Math.PI * R * dx * dx;
        }
      const blast = ring((R, z) => ({ rho: 1, vx: 0, vy: 0, vz: 0, p: Math.hypot(R, z) < r0 ? 0.4 / vol : 1e-5, s: 0 }), {
        bcLo: [REFLECT, OUTFLOW, PERIODIC], bcHi: [OUTFLOW, OUTFLOW, PERIODIC], tEnd: 0.05,
      });
      const blastRadii = (bins: boolean) => withAmr(gpu, blast, n, { ndim: 2, amrLevels: 2, ...(bins ? BINS : {}) }, async (sim) => {
        await sim.runToEnd();
        const c = await sim.readLeaves();
        let rR = 0;
        let rz = 0;
        for (let q = 0; q < c.count; q++) {
          if (!(c.u1[4 * q] > 2)) continue;
          if (Math.abs(c.y[q]) < c.dx[q]) rR = Math.max(rR, c.x[q]);
          if (c.x[q] < c.dx[q]) rz = Math.max(rz, c.y[q]);
        }
        return { rR, rz };
      });
      const radii = await blastRadii(false);
      const radiiBins = await blastRadii(true);
      const want = SEDOV_XI0['1.4'] * Math.pow(0.05 * 0.05, 0.2);
      const err = (r: number) => Math.abs(r / want - 1);
      const m = {
        mass: cons.mass, energy: cons.energy, angular_momentum: cons.angular_momentum, regrids: cons.regrids,
        radius_R: radii.rR, radius_z: radii.rz, similarity: want, error_R: err(radii.rR), error_z: err(radii.rz),
        bins_mass: binned.mass, bins_energy: binned.energy, bins_angular_momentum: binned.angular_momentum, bins_regrids: binned.regrids, bins_work: binned.work ?? 1,
        bins_error_R: err(radiiBins.rR), bins_error_z: err(radiiBins.rz),
      };
      const kept = (x: { mass: number; energy: number; angular_momentum: number }) => x.mass < 1e-5 && x.energy < 1e-5 && x.angular_momentum < 1e-5;
      const radiiOk = Math.max(m.error_R, m.error_z, m.bins_error_R, m.bins_error_z) < 0.02;
      return { pass: kept(cons) && kept(binned) && radiiOk && m.bins_work < 1, metrics: m };
    },
  },
  {
    id: 'cyl-sphere',
    name: 'Axisymmetric: the potential of a uniform sphere (self-gravity in (R, z))',
    criterion: 'A uniform sphere on the axis, solved for in (R, z) with isolated boundaries (64^2, the 2D multigrid weighing its radial neighbors by R): the potential is within 1% of the analytic one everywhere, as the 3D solve is',
    async run(gpu) {
      const n = 64;
      // The sphere's share of each ring cell, from 8 x 8 samples weighed by their radii (as the
      // 3D test's sphere is supersampled), so that its mass is the sphere's.
      const dx = 1 / n;
      const share = (R: number, z: number) => {
        let inside = 0;
        let all = 0;
        for (let b = 0; b < 8; b++)
          for (let a = 0; a < 8; a++) {
            const r = R + ((a + 0.5) / 8 - 0.5) * dx;
            const zz = z + ((b + 0.5) / 8 - 0.5) * dx;
            all += r;
            if (Math.hypot(r, zz) < SPHERE.R) inside += r;
          }
        return inside / all;
      };
      const p = ring((R, z) => ({ rho: 1e-6 + SPHERE.rho * share(R, z), vx: 0, vy: 0, vz: 0, p: 1e-4, s: 0 }), {
        bcLo: [REFLECT, OUTFLOW, PERIODIC], bcHi: [OUTFLOW, OUTFLOW, PERIODIC], gravity: 'isolated', G: SPHERE.G, tEnd: 0,
      });
      return withSim(gpu, p, n, { ndim: 2 }, async (sim) => {
        sim.solvePotential(10);
        const phi = await sim.readPotential();
        let err = 0;
        for (let j = 0; j < n; j++)
          for (let i = 0; i < n; i++) {
            const e = spherePotential(Math.hypot((i + 0.5) / n, (j + 0.5) / n - 0.5));
            err = Math.max(err, Math.abs(phi[j * n + i] - e) / Math.abs(e));
          }
        const d = await sim.diagnostics();
        return { pass: err < 0.01, metrics: { max_relative_error: err, mass: d.mass, mass_expected: (4 / 3) * Math.PI * SPHERE.R ** 3 * SPHERE.rho } };
      });
    },
  },
  {
    id: 'cyl-evrard',
    name: 'Axisymmetric: the Evrard collapse with self-gravity in (R, z)',
    criterion: 'The Evrard sphere (G = M = R = 1, u = 0.05) in (R, z) at 128^2 (R to 4, z across 4): through collapse and bounce (t <= 1.5) the total energy keeps to 0.1% and the thermal energy peaks between t = 0.9 and 1.3, as in 3D',
    async run(gpu) {
      const n = 128;
      // R to 4 and z across +-2, as the 3D test's box: the sphere and its bounce well inside.
      const box = 4;
      const dx = box / n;
      const p = ring((R, z) => {
        const r = Math.max(Math.hypot(R, z), 0.5 * dx);
        const rho = r < 1 ? 1 / (2 * Math.PI * r) : 1e-4;
        return { rho, vx: 0, vy: 0, vz: 0, p: (2 / 3) * rho * 0.05, s: r < 1 ? 1 : 0 };
      }, {
        box, eosParams: { gamma: 5 / 3 }, bcLo: [REFLECT, OUTFLOW, PERIODIC], bcHi: [OUTFLOW, OUTFLOW, PERIODIC],
        gravity: 'isolated', G: 1, tEnd: 0, rhoFloor: 1e-7, pFloor: 1e-12,
      });
      return withSim(gpu, p, n, { ndim: 2 }, async (sim) => {
        const d0 = await sim.diagnostics();
        let worst = 0;
        let peakT = 0;
        let peakU = 0;
        for (let i = 1; i <= 12; i++) {
          sim.cfg.tEnd = 0.125 * i;
          sim.writeParams();
          await sim.runToEnd();
          const d = await sim.diagnostics();
          worst = Math.max(worst, Math.abs(d.eTot - d0.eTot) / Math.abs(d0.eTot));
          if (d.eInt > peakU) [peakU, peakT] = [d.eInt, d.t];
        }
        return { pass: worst < 0.001 && peakT >= 0.9 && peakT <= 1.3, metrics: { energy_drift: worst, thermal_peak_time: peakT, e_total_initial: d0.eTot, mass: d0.mass } };
      });
    },
  },
  {
    id: 'cyl-sphere-blocks',
    name: 'Axisymmetric: the potential of a uniform sphere on blocks',
    criterion: 'The uniform sphere of cyl-sphere on an adaptive mesh of three levels (128^2 finest, its surface refined): the potential in every leaf cell is within 1% of the analytic one, as on the uniform grid; and left to fall in for 5% of its free-fall time, with a single timestep and with per-block timesteps (two bins), it keeps its mass to 1e-5, its potential still within 1% of the analytic one, the two runs’ potentials within 1e-3 of each other',
    async run(gpu) {
      const n = 128;
      const dx = 1 / n;
      // The sphere's share of each ring cell, from 8 x 8 samples of a finest cell weighed by
      // their radii (cyl-sphere); its surface is refined to the finest level.
      const share = (R: number, z: number) => {
        let inside = 0;
        let all = 0;
        for (let b = 0; b < 8; b++)
          for (let a = 0; a < 8; a++) {
            const r = R + ((a + 0.5) / 8 - 0.5) * dx;
            const zz = z + ((b + 0.5) / 8 - 0.5) * dx;
            all += r;
            if (Math.hypot(r, zz) < SPHERE.R) inside += r;
          }
        return inside / all;
      };
      const p = ring((R, z) => ({ rho: 1e-6 + SPHERE.rho * share(R, z), vx: 0, vy: 0, vz: 0, p: 1e-4, s: 0 }), {
        bcLo: [REFLECT, OUTFLOW, PERIODIC], bcHi: [OUTFLOW, OUTFLOW, PERIODIC], gravity: 'isolated', G: SPHERE.G, tEnd: Infinity,
      });
      const still = await withAmr(gpu, p, n, { ndim: 2, amrLevels: 2 }, async (sim) => {
        const c = await sim.readLeaves();
        const phi = await sim.readLeafPotential();
        let err = 0;
        let mass = 0;
        for (let q = 0; q < c.count; q++) {
          const e = spherePotential(Math.hypot(c.x[q], c.y[q]));
          err = Math.max(err, Math.abs(phi[q] - e) / Math.abs(e));
          mass += c.u1[4 * q] * 2 * Math.PI * c.x[q] * c.dx[q] ** 2;
        }
        const st = sim.tree.stats();
        const m = { max_relative_error: err, mass, mass_expected: (4 / 3) * Math.PI * SPHERE.R ** 3 * SPHERE.rho, leaf_blocks: st.leaves, deepest_level: st.deepest };
        return { pass: err < 0.01 && st.deepest === 2, metrics: m };
      });
      // Falling in: a single timestep and per-block timesteps, to the same time.
      const tff = Math.sqrt((3 * Math.PI) / (32 * SPHERE.G * SPHERE.rho));
      const fall = (bins: boolean) =>
        withAmr(gpu, { ...p, tEnd: 0.05 * tff }, n, { ndim: 2, amrLevels: 2, ...(bins ? BINS : {}) }, async (sim) => {
          const leafMass = async () => {
            const c = await sim.readLeaves();
            let s = 0;
            for (let q = 0; q < c.count; q++) s += c.u1[4 * q] * 2 * Math.PI * c.x[q] * c.dx[q] ** 2;
            return s;
          };
          const m0 = await leafMass();
          await sim.runToEnd();
          const m1 = await leafMass();
          const c = await sim.readLeaves();
          const phi = await sim.readLeafPotential();
          // Keyed by the leaf cell's place and size, to compare the two runs where their leaves agree.
          const at = new Map<string, number>();
          let e = 0;
          for (let q = 0; q < c.count; q++) {
            const want = spherePotential(Math.hypot(c.x[q], c.y[q]));
            e = Math.max(e, Math.abs(phi[q] - want) / Math.abs(want));
            at.set(`${c.x[q]},${c.y[q]},${c.dx[q]}`, phi[q]);
          }
          const work = bins ? await sim.binWork() : null;
          return { mass: Math.abs(m1 / m0 - 1), err: e, at, work: work ? work.updates / work.single : 1 };
        });
      const one = await fall(false);
      const binned = await fall(true);
      let diff = 0;
      let shared = 0;
      for (const [k, v] of binned.at) {
        const w = one.at.get(k);
        if (w === undefined) continue;
        shared++;
        diff = Math.max(diff, Math.abs(v - w) / Math.abs(w));
      }
      const m = {
        ...still.metrics, fall_time: 0.05 * tff, fall_mass: one.mass, fall_relative_error: one.err,
        bins_mass: binned.mass, bins_relative_error: binned.err, bins_against_single: diff, bins_shared_cells: shared, bins_work: binned.work,
      };
      const pass = still.pass && Math.max(one.mass, binned.mass) < 1e-5 && Math.max(one.err, binned.err) < 0.01 && diff < 1e-3 && shared > 0;
      return { pass, metrics: m };
    },
  },
  {
    id: 'cyl-evrard-blocks',
    name: 'Axisymmetric: the Evrard collapse on blocks',
    criterion: 'The Evrard sphere of cyl-evrard on an adaptive mesh of three levels (128^2 finest, R to 4 and z across 4), self-gravity solved on the blocks: through collapse and bounce (t <= 1.5) the total energy keeps to 2% and the thermal energy peaks between t = 0.9 and 1.3; with a single timestep and with per-block timesteps (two bins)',
    async run(gpu) {
      const n = 128;
      const box = 4;
      const dx = box / n;
      const p = ring((R, z) => {
        const r = Math.max(Math.hypot(R, z), 0.5 * dx);
        const rho = r < 1 ? 1 / (2 * Math.PI * r) : 1e-4;
        return { rho, vx: 0, vy: 0, vz: 0, p: (2 / 3) * rho * 0.05, s: r < 1 ? 1 : 0 };
      }, {
        box, eosParams: { gamma: 5 / 3 }, bcLo: [REFLECT, OUTFLOW, PERIODIC], bcHi: [OUTFLOW, OUTFLOW, PERIODIC],
        gravity: 'isolated', G: 1, tEnd: 0, rhoFloor: 1e-7, pFloor: 1e-12,
      });
      const collapse = (bins: boolean) => withAmr(gpu, p, n, { ndim: 2, amrLevels: 2, ...(bins ? BINS : {}) }, async (sim) => {
        const d0 = await sim.diagnostics();
        let worst = 0;
        let peakT = 0;
        let peakU = 0;
        let steps = 0;
        for (let i = 1; i <= 12; i++) {
          sim.cfg.tEnd = 0.125 * i;
          sim.writeParams();
          steps = await sim.runToEnd();
          const d = await sim.diagnostics();
          worst = Math.max(worst, Math.abs(d.eTot - d0.eTot) / Math.abs(d0.eTot));
          if (d.eInt > peakU) [peakU, peakT] = [d.eInt, d.t];
        }
        const st = sim.tree.stats();
        const work = bins ? await sim.binWork() : null;
        const d1 = await sim.diagnostics();
        return { energy_drift: worst, thermal_peak_time: peakT, e_total_initial: d0.eTot, mass: d0.mass, mass_change: Math.abs(d1.mass / d0.mass - 1), leaf_blocks: st.leaves, deepest_level: st.deepest, steps, work: work ? work.updates / work.single : 1 };
      });
      const one = await collapse(false);
      const binned = await collapse(true);
      const ok = (x: { energy_drift: number; thermal_peak_time: number }) => x.energy_drift < 0.02 && x.thermal_peak_time >= 0.9 && x.thermal_peak_time <= 1.3;
      const m = { ...one, bins_energy_drift: binned.energy_drift, bins_thermal_peak_time: binned.thermal_peak_time, bins_mass_change: binned.mass_change, bins_steps: binned.steps, bins_work: binned.work };
      return { pass: ok(one) && ok(binned), metrics: m };
    },
  },
  {
    id: 'cyl-mirror',
    name: 'Axisymmetric: mirrored across z = 0, against the whole run',
    criterion:
      'Each run computed above z = 0 only (the mirror) against the whole at the same cell size: a point blast (128 x 64 against 128^2) agrees in density to 1e-5 at every cell, with mass and energy unfolded to 1e-5; the Evrard sphere with isolated self-gravity has the same potential at the start to 1e-3 and, collapsing to t = 0.75, the same density (mass-weighted) to 2e-3 and total energy to 1e-4; a sink on the axis takes in the same mass to 1e-4; and the blast on blocks of two levels keeps mass and energy within 1e-4 of the whole run on blocks, with the same shock radii',
    async run(gpu) {
      const MIR: [boolean, boolean, boolean] = [false, true, false];
      const half = (p: Problem): Problem => ({ ...p, symmetry: { axes: MIR } });
      // A mirrored run's rows are the whole's upper half: (i, j) of n x n/2 against (i, j + n/2).
      const compare = (part: Float32Array, whole: Float32Array, n: number) => {
        let worst = 0;
        for (let j = 0; j < n / 2; j++)
          for (let i = 0; i < n; i++) {
            const a = part[4 * (j * n + i)];
            const b = whole[4 * ((j + n / 2) * n + i)];
            worst = Math.max(worst, Math.abs(a - b) / Math.max(Math.abs(b), 1e-30));
          }
        return worst;
      };
      const m: Record<string, number> = {};
      const rel = (a: number, b: number) => Math.abs(a / b - 1);

      // A point blast on the axis, as cyl-sedov.
      const n = 128;
      const dx = 1 / n;
      const r0 = 3 * dx;
      let vol = 0;
      for (let j = 0; j < n; j++)
        for (let i = 0; i < n; i++) if (Math.hypot((i + 0.5) * dx, (j + 0.5) * dx - 0.5) < r0) vol += 2 * Math.PI * (i + 0.5) * dx * dx * dx;
      const blast = ring((R, z) => ({ rho: 1, vx: 0, vy: 0, vz: 0, p: Math.hypot(R, z) < r0 ? 0.4 / vol : 1e-5, s: 0 }), {
        bcLo: [REFLECT, OUTFLOW, PERIODIC], bcHi: [OUTFLOW, OUTFLOW, PERIODIC], tEnd: 0.05,
      });
      const uniform = (p: Problem, size: number, mirror: boolean) =>
        withSim(gpu, p, size, { ndim: 2, ...(mirror ? { symmetry: MIR } : {}) }, async (sim) => {
          await sim.runToEnd();
          const d = await sim.diagnostics();
          return { u1: (await sim.readState()).u1, mass: d.mass, e: d.eTot };
        });
      const bw = await uniform(blast, n, false);
      const bh = await uniform(half(blast), n, true);
      m.blast_density_difference = compare(bh.u1, bw.u1, n);
      m.blast_mass = rel(bh.mass, bw.mass);
      m.blast_energy = rel(bh.e, bw.e);

      // The Evrard collapse with isolated self-gravity, as cyl-evrard, to t = 0.75.
      const box = 4;
      const ev = ring((R, z) => {
        const r = Math.max(Math.hypot(R, z), 0.5 * (box / n));
        const rho = r < 1 ? 1 / (2 * Math.PI * r) : 1e-4;
        return { rho, vx: 0, vy: 0, vz: 0, p: (2 / 3) * rho * 0.05, s: r < 1 ? 1 : 0 };
      }, { box, eosParams: { gamma: 5 / 3 }, bcLo: [REFLECT, OUTFLOW, PERIODIC], bcHi: [OUTFLOW, OUTFLOW, PERIODIC], gravity: 'isolated', G: 1, tEnd: 0.75, rhoFloor: 1e-7, pFloor: 1e-12 });
      // The potential at the start, the mirror's isolated boundary from its images' moments.
      const solve = (p: Problem, mirror: boolean) =>
        withSim(gpu, p, n, { ndim: 2, ...(mirror ? { symmetry: MIR } : {}) }, async (sim) => {
          sim.solvePotential(10);
          return sim.readPotential();
        });
      const pw = await solve(ev, false);
      const ph = await solve(half(ev), true);
      let worstPhi = 0;
      for (let j = 0; j < n / 2; j++)
        for (let i = 0; i < n; i++) worstPhi = Math.max(worstPhi, Math.abs(ph[j * n + i] / pw[(j + n / 2) * n + i] - 1));
      m.evrard_potential_difference = worstPhi;
      const ew = await uniform(ev, n, false);
      const eh = await uniform(half(ev), n, true);
      // (Through the collapse: the two grids' multigrid hierarchies differ, which a few near-empty
      // cells amplify; the mass-weighted difference is what the run's state shows.)
      let diff = 0;
      let sum = 0;
      for (let j = 0; j < n / 2; j++)
        for (let i = 0; i < n; i++) {
          const R = (i + 0.5) * (box / n);
          diff += Math.abs(eh.u1[4 * (j * n + i)] - ew.u1[4 * ((j + n / 2) * n + i)]) * R;
          sum += ew.u1[4 * ((j + n / 2) * n + i)] * R;
        }
      m.evrard_density_difference = diff / sum;
      m.evrard_energy = rel(eh.e, ew.e);
      m.evrard_mass = rel(eh.mass, ew.mass);

      // A sink on the axis at z = 0, as cyl-sink.
      const sink = ring(() => ({ rho: 1, vx: 0, vy: 0, vz: 0, p: 0.1, s: 0 }), {
        box: 0.5, eosParams: { gamma: 5 / 3 }, bcLo: [REFLECT, OUTFLOW, PERIODIC], bcHi: [OUTFLOW, OUTFLOW, PERIODIC], G: 1, tEnd: 0.1,
        masses: () => [{ gm: 1, pos: [0, 0, 0], vel: [0, 0, 0], soft: 0.05, sinkRadius: 0.06 }],
      });
      const take = (p: Problem, mirror: boolean) =>
        withSim(gpu, p, 32, { ndim: 2, ...(mirror ? { symmetry: MIR } : {}) }, async (sim) => {
          await sim.runToEnd();
          const d = await sim.diagnostics();
          return { acc: d.masses[0].accreted, z: d.masses[0].pos[1] };
        });
      const sw = await take(sink, false);
      const sh = await take(half(sink), true);
      m.sink_accreted_whole = sw.acc;
      m.sink_accreted_mirrored = sh.acc;
      m.sink_accreted = rel(sh.acc, sw.acc);
      m.sink_off_plane = Math.abs(sh.z);

      // The blast on blocks.
      const blocks = (p: Problem, mirror: boolean) =>
        withAmr(gpu, p, n, { ndim: 2, amrLevels: 2, ...(mirror ? { symmetry: MIR } : {}) }, async (sim) => {
          await sim.runToEnd();
          const d = await sim.diagnostics();
          const c = await sim.readLeaves();
          let rR = 0;
          let rz = 0;
          for (let q = 0; q < c.count; q++) {
            if (!(c.u1[4 * q] > 2)) continue;
            if (Math.abs(c.y[q]) < c.dx[q]) rR = Math.max(rR, c.x[q]);
            if (c.x[q] < c.dx[q]) rz = Math.max(rz, c.y[q]);
          }
          return { mass: d.mass, e: d.eTot, rR, rz };
        });
      const kw = await blocks(blast, false);
      const kh = await blocks(half(blast), true);
      m.blocks_mass = rel(kh.mass, kw.mass);
      m.blocks_energy = rel(kh.e, kw.e);
      m.blocks_radius_R = kh.rR;
      m.blocks_radius_R_whole = kw.rR;
      m.blocks_radius_z = kh.rz;
      m.blocks_radius_z_whole = kw.rz;

      const pass =
        m.blast_density_difference < 1e-5 && m.blast_mass < 1e-5 && m.blast_energy < 1e-5 &&
        m.evrard_potential_difference < 1e-3 && m.evrard_density_difference < 2e-3 && m.evrard_energy < 1e-4 && m.evrard_mass < 1e-5 &&
        m.sink_accreted < 1e-4 && sw.acc > 0 && m.sink_off_plane === 0 &&
        m.blocks_mass < 1e-4 && m.blocks_energy < 1e-4 && kh.rR === kw.rR && kh.rz === kw.rz;
      return { pass, metrics: m };
    },
  },
  {
    id: 'cyl-species',
    name: 'Axisymmetric: species carried by a point blast, on the uniform grid and on blocks',
    criterion:
      'The point blast of cyl-sedov (128^2; and on blocks of two levels, 128^2 finest) in gas of three nuclides that set its equation of state: helium, carbon at a uniform 0.2, and an oxygen blob off the axis. At t = 0.05 each species keeps its mass, summed over the rings, to 1e-5 (the species pass weighs each face by its area over the ring’s volume, as the hydro does; with other weights the rescaling to each cell’s density moves mass between species: 3e-3 of the oxygen’s), the carbon is still 0.2 to 1e-4 at every cell, and the fractions sum to 1 within 1e-5 and lie in [-1e-4, 1 + 1e-4]',
    async run(gpu) {
      const n = 128;
      const dx = 1 / n;
      const r0 = 3 * dx;
      let vol = 0;
      for (let j = 0; j < n; j++)
        for (let i = 0; i < n; i++) if (Math.hypot((i + 0.5) * dx, (j + 0.5) * dx - 0.5) < r0) vol += 2 * Math.PI * (i + 0.5) * dx * dx * dx;
      const blast = ring((R, z) => {
        const o = 0.5 * (1 - Math.tanh((Math.hypot(R - 0.2, z - 0.1) - 0.06) / 0.01));
        return { rho: 1, vx: 0, vy: 0, vz: 0, p: Math.hypot(R, z) < r0 ? 0.4 / vol : 1e-5, s: 0, X: [0.8 * (1 - o), 0.2, 0.8 * o] };
      }, { bcLo: [REFLECT, OUTFLOW, PERIODIC], bcHi: [OUTFLOW, OUTFLOW, PERIODIC], tEnd: 0.05, species: ['he4', 'c12', 'o16'] });
      const m: Record<string, number> = {};
      let pass = true;
      await withSim(gpu, blast, n, { ndim: 2 }, async (sim) => {
        const ringDv = (q: number) => 2 * Math.PI * ((q % n) + 0.5) * dx * dx * dx;
        const s0 = await sim.readState();
        const X0 = await sim.readSpecies();
        await sim.runToEnd();
        const s1 = await sim.readState();
        pass = judgeSpecies(m, 'uniform', X0, await sim.readSpecies(), (q) => s0.u1[4 * q], (q) => s1.u1[4 * q], ringDv, ringDv) && pass;
      });
      await withAmr(gpu, blast, n, { ndim: 2, amrLevels: 2 }, async (sim) => {
        const c0 = await sim.readLeaves();
        const X0 = await sim.readLeafSpecies();
        await sim.runToEnd();
        const c1 = await sim.readLeaves();
        const leaf = (c: typeof c0) => (q: number) => 2 * Math.PI * c.x[q] * c.dx[q] * c.dx[q];
        pass = judgeSpecies(m, 'blocks', X0, await sim.readLeafSpecies(), (q) => c0.u1[4 * q], (q) => c1.u1[4 * q], leaf(c0), leaf(c1)) && pass;
        m.blocks_levels = new Set(Array.from(c1.dx)).size;
      });
      pass &&= m.blocks_levels > 1;
      return { pass, metrics: m };
    },
  },
  {
    id: 'cyl-noh',
    name: 'Axisymmetric: the spherical Noh implosion',
    criterion: 'Cold gas (gamma = 5/3) falling at unit speed toward the origin from every direction, in (R, z) at 512^2 (R to 2, so that no gas measured came in through a boundary): at t = 0.6 the shock is at r = 0.2 and the post-shock density, 64 in the exact solution, averages within 5% of it over 0.06 < r < 0.17 away from the axis (R > 4 cells; the origin keeps the wall heating every code has there), and the pre-shock density at r = 0.3 is within 5% of (1 + t / r)^2 = 9',
    async run(gpu) {
      const n = 512;
      const box = 2;
      // The gas at r at time t started at r + t: within 1 of the origin, the box's nearest face.
      const p = ring((R, z) => {
        const r = Math.max(Math.hypot(R, z), 1e-9);
        return { rho: 1, vx: -R / r, vy: -z / r, vz: 0, p: 1e-6, s: 0 };
      }, { box, eosParams: { gamma: 5 / 3 }, bcLo: [REFLECT, OUTFLOW, PERIODIC], bcHi: [OUTFLOW, OUTFLOW, PERIODIC], tEnd: 0.6, pFloor: 1e-10 });
      return withSim(gpu, p, n, { ndim: 2 }, async (sim) => {
        await sim.runToEnd();
        const { u1 } = await sim.readState();
        const dx = box / n;
        let post = 0;
        let np = 0;
        let pre = 0;
        let nq = 0;
        for (let j = 0; j < n; j++)
          for (let i = 0; i < n; i++) {
            const R = (i + 0.5) * dx;
            const z = (j + 0.5) * dx - 0.5 * box;
            const r = Math.hypot(R, z);
            const rho = u1[4 * (j * n + i)];
            if (r > 0.06 && r < 0.17 && R > 4 * dx) {
              post += rho;
              np++;
            }
            if (Math.abs(r - 0.3) < 0.5 * dx) {
              pre += rho;
              nq++;
            }
          }
        const at = (R: number, z: number) => u1[4 * (Math.floor((z + 0.5 * box) / dx) * n + Math.floor(R / dx))];
        const m: Record<string, number> = { post_shock_density: post / np, post_expected: 64, pre_shock_density: pre / nq, pre_expected: 9, steps: (await sim.diagnostics()).steps };
        for (const r of [0.1, 0.18, 0.22, 0.26, 0.3, 0.4]) {
          m[`rho_diag_${r}`] = at(r / Math.SQRT2, r / Math.SQRT2);
          m[`rho_R_${r}`] = at(r, 0);
          m[`rho_z_${r}`] = at(dx, r);
        }
        return { pass: Math.abs(m.post_shock_density / 64 - 1) < 0.05 && Math.abs(m.pre_shock_density / 9 - 1) < 0.05, metrics: m };
      });
    },
  },
  {
    id: 'cyl-bondi',
    name: 'Axisymmetric: Bondi accretion onto a point mass on the axis',
    criterion: 'Isothermal gas (c = 1, density 1e-5 far away, so the mass barely grows) around a fixed point mass GM = 1 with a sink well inside the sonic point, in (R, z) at 256^2 (R to 16): the accretion rate from t = 10 to 20 is within 5% of Bondi’s, 4 pi lambda (GM)^2 rho / c^3 with lambda = e^1.5 / 4',
    async run(gpu) {
      const n = 256;
      const box = 16;
      const rho0 = 1e-5;
      const p = ring(() => ({ rho: rho0, vx: 0, vy: 0, vz: 0, p: rho0, s: 0 }), {
        box, eos: 'barotropic', eosParams: { gamma: 1, K: 1 }, G: 1, bcLo: [REFLECT, OUTFLOW, PERIODIC], bcHi: [OUTFLOW, OUTFLOW, PERIODIC], tEnd: 10,
        rhoFloor: 1e-12,
        masses: () => [{ gm: 1, pos: [0, 0, 0], vel: [0, 0, 0], soft: 0.125, sinkRadius: 0.25, fixed: true }],
      });
      const bondi = 4 * Math.PI * (Math.exp(1.5) / 4) * rho0;
      return withSim(gpu, p, n, { ndim: 2 }, async (sim) => {
        await sim.runToEnd();
        const a = await sim.diagnostics();
        sim.cfg.tEnd = 20;
        sim.writeParams();
        await sim.runToEnd();
        const b = await sim.diagnostics();
        const rate = (b.masses[0].accreted - a.masses[0].accreted) / (b.t - a.t);
        const m = { rate, bondi, relative_difference: Math.abs(rate / bondi - 1), mass_growth: b.masses[0].accreted, steps: b.steps };
        return { pass: m.relative_difference < 0.05, metrics: m };
      });
    },
  },
  {
    id: 'cyl-torus',
    name: 'Axisymmetric: a pressure-supported torus around a point mass',
    criterion: 'A polytropic torus of constant specific angular momentum (gamma = 5/3, pressure maximum at R = 1, inner edge 0.7) in equilibrium around a softened point mass on the axis, in (R, z) at 256^2 (R to 2.5, faces open for outflow only, so that gas the mass pulls in from outside the box cannot feed it): over five orbits at its center (t = 10 pi) its peak density, its mass and the radius of its center of mass stay within 1%',
    async run(gpu) {
      const n = 256;
      const box = 2.5;
      const eps = 0.05;
      const gamma = 5 / 3;
      const l2 = 1 / (1 + eps * eps) ** 1.5;
      const phi = (R: number, z: number) => -1 / Math.sqrt(R * R + z * z + eps * eps);
      const C = phi(0.7, 0) + l2 / (2 * 0.49);
      const h = (R: number, z: number) => C - phi(R, z) - l2 / (2 * R * R);
      const K = (h(1, 0) * (gamma - 1)) / gamma;
      const rhoAmb = 1e-5;
      const p = ring((R, z) => {
        const hh = h(R, z);
        if (hh <= 0) return { rho: rhoAmb, vx: 0, vy: 0, vz: 0, p: 1e-9, s: 0 };
        const rho = Math.max(rhoAmb, ((hh * (gamma - 1)) / (gamma * K)) ** (1 / (gamma - 1)));
        return { rho, vx: 0, vy: 0, vz: Math.sqrt(l2) / R, p: K * rho ** gamma, s: 1 };
      }, {
        box, eosParams: { gamma }, G: 1, bcLo: [REFLECT, OUTFLOW_ONLY, PERIODIC], bcHi: [OUTFLOW_ONLY, OUTFLOW_ONLY, PERIODIC], tEnd: 10 * Math.PI,
        rhoFloor: 1e-8, pFloor: 1e-12,
        masses: () => [{ gm: 1, pos: [0, 0, 0], vel: [0, 0, 0], soft: eps, sinkRadius: 0.15, fixed: true }],
      });
      const torus = async (sim: Sim) => {
        const { u1 } = await sim.readState();
        const dx = box / n;
        let peak = 0;
        let mass = 0;
        let mr = 0;
        for (let j = 0; j < n; j++)
          for (let i = 0; i < n; i++) {
            const rho = u1[4 * (j * n + i)];
            if (rho < 1e-3) continue;
            const R = (i + 0.5) * dx;
            const dm = rho * 2 * Math.PI * R * dx * dx;
            peak = Math.max(peak, rho);
            mass += dm;
            mr += dm * R;
          }
        return { peak, mass, R: mr / mass };
      };
      return withSim(gpu, p, n, { ndim: 2 }, async (sim) => {
        const a = await torus(sim);
        const track: Record<string, number> = {};
        for (const t of [0.5, 2, 2 * Math.PI, 3 * Math.PI, 4 * Math.PI, 5 * Math.PI, 6 * Math.PI, 8 * Math.PI, 10 * Math.PI]) {
          sim.cfg.tEnd = t;
          sim.writeParams();
          await sim.runToEnd();
          const x = await torus(sim);
          track[`peak_t${t.toFixed(1)}`] = x.peak;
          track[`mass_t${t.toFixed(1)}`] = x.mass;
          // A torus gone wrong (gas piling up at the mass takes ever shorter steps): stop.
          if (!(Math.abs(x.mass / a.mass - 1) < 0.1)) break;
        }
        const b = await torus(sim);
        const m = {
          peak_change: Math.abs(b.peak / a.peak - 1),
          mass_change: Math.abs(b.mass / a.mass - 1),
          center_change: Math.abs(b.R / a.R - 1),
          peak_initial: a.peak, center_initial: a.R, mass_initial: a.mass, steps: (await sim.diagnostics()).steps, ...track,
        };
        return { pass: m.peak_change < 0.01 && m.mass_change < 0.01 && m.center_change < 0.01, metrics: m };
      });
    },
  },
  {
    id: 'cyl-mhd',
    name: 'Axisymmetric: a magnetic field in (R, z)',
    criterion: 'A poloidal field loop (A_phi = 1e-3 (0.3 - d) within 0.3 of R = 0.5) carried once along the periodic z axis at unit speed (128^2): the divergence (weighed by the faces’ radii) stays at round-off (below 1e-5), the mass and total energy keep to 1e-5, and the magnetic energy it keeps is within 1% of what the same loop keeps carried across a Cartesian box. And uniform gas threaded by a uniform field along the axis, at rest between the axis and a wall, stays at rest (Mach below 1e-5)',
    async run(gpu) {
      const n = 128;
      const loop = (d: number) => (d < 0.3 ? 1e-3 * (0.3 - d) : 0);
      const m: Record<string, number> = {};
      // The loop in (R, z), centered at R = 0.5.
      const cylP = ring(() => ({ rho: 1, vx: 0, vy: 1, vz: 0, p: 1, s: 0 }), {
        eosParams: { gamma: 5 / 3 }, bcHi: [REFLECT, PERIODIC, PERIODIC], tEnd: 1,
        mhd: { potential: () => (R, z) => [0, 0, loop(Math.hypot(R - 0.5, z))] },
      });
      await withSim(gpu, cylP, n, { ndim: 2 }, async (sim) => {
        const d0 = await sim.diagnostics();
        await sim.runToEnd();
        const d1 = await sim.diagnostics();
        m.div_b = Math.max(d0.magnetic!.divB, d1.magnetic!.divB);
        m.mass_change = Math.abs(d1.mass / d0.mass - 1);
        m.energy_change = Math.abs(d1.eTot / d0.eTot - 1);
        m.kept_axisymmetric = d1.magnetic!.eMag / d0.magnetic!.eMag;
      });
      // The same loop across a Cartesian box, carried along y.
      const cart: Problem = {
        id: 'loop', label: 'Loop', blurb: '', eos: 'ideal', eosParams: { gamma: 5 / 3 }, bcLo: all(PERIODIC), bcHi: all(PERIODIC), gravity: 'off', G: 0, box: 1, tEnd: 1, supports2d: true,
        init: () => () => ({ rho: 1, vx: 0, vy: 1, vz: 0, p: 1, s: 0 }),
        mhd: { potential: () => (x, y) => [0, 0, loop(Math.hypot(x, y))] },
      };
      await withSim(gpu, cart, n, { ndim: 2 }, async (sim) => {
        const d0 = await sim.diagnostics();
        await sim.runToEnd();
        m.kept_cartesian = (await sim.diagnostics()).magnetic!.eMag / d0.magnetic!.eMag;
      });
      m.kept_difference = Math.abs(m.kept_axisymmetric / m.kept_cartesian - 1);
      // A uniform axial field: its pressure uniform, nothing to push the gas.
      const rest = ring(() => ({ rho: 1, vx: 0, vy: 0, vz: 0, p: 1, s: 0 }), {
        eosParams: { gamma: 5 / 3 }, bcHi: [REFLECT, PERIODIC, PERIODIC], tEnd: 1,
        mhd: { face: () => (axis) => (axis === 1 ? 0.5 : 0) },
      });
      await withSim(gpu, rest, 64, { ndim: 2 }, async (sim) => {
        await sim.runToEnd();
        m.rest_mach = (await sim.diagnostics()).maxMach;
      });
      const pass = m.div_b < 1e-5 && m.mass_change < 1e-5 && m.energy_change < 1e-5 && m.kept_difference < 0.01 && m.rest_mach < 1e-5;
      return { pass, metrics: m };
    },
  },
  {
    id: 'cyl-viscous',
    name: 'Axisymmetric: viscosity in (R, z)',
    criterion: 'A decaying vortex, v_phi = A R / s^2 exp(-R^2 / s) with s = s0 + 4 nu t (an exact solution of the azimuthal viscous equation, its stress R d(v_phi / R) / dR), 128^2, nu = 2e-3, s from 0.02 to 0.04: v_phi within 2% (L1, R < 0.5) of the solution and its angular momentum kept to 1e-5, on the uniform grid, with a weak axial field and on two levels of blocks; and a source flow, v_R = a / R (a = 0.01, nu = 0.01), on which the viscous force vanishes (the hoop stress -tau_phi_phi / R cancels the radial faces’ difference): over t = 0.05, its change against the same flow without viscosity, for R from 0.4 to 0.7, below 5% of the force it would feel without the hoop stress, 4 rho nu a / R^3',
    async run(gpu) {
      const n = 128;
      const nu = 2e-3;
      const s0 = 0.02;
      const A = 1e-4;
      const t1 = s0 / (4 * nu);
      const vphi = (R: number, s: number) => (A * R / (s * s)) * Math.exp(-R * R / s);
      // The pressure that holds the swirl: dp/dR = rho v_phi^2 / R, p = 1 at R = 1.
      const pres = (R: number) => 1 - (A * A / Math.pow(s0, 4)) * (s0 / 4) * (Math.exp(-2 * R * R / s0) - Math.exp(-2 / s0));
      const m: Record<string, number> = {};
      const vortex = (mhd: boolean) => ring((R) => ({ rho: 1, vx: 0, vy: 0, vz: vphi(R, s0), p: pres(R), s: 0 }), {
        eosParams: { gamma: 5 / 3 }, bcHi: [REFLECT, PERIODIC, PERIODIC], tEnd: t1, viscosity: nu,
        ...(mhd ? { mhd: { face: () => (axis: number) => (axis === 1 ? 1e-3 : 0) } } : {}),
      });
      const judge = (tag: string, cells: { R: number; dv: number; rho: number; mphi: number }[], l0: number) => {
        let err = 0;
        let norm = 0;
        let l = 0;
        for (const c of cells) {
          l += c.R * c.mphi * c.dv;
          if (c.R > 0.5) continue;
          const want = vphi(c.R, 2 * s0);
          err += Math.abs(c.mphi / c.rho - want) * c.dv;
          norm += Math.abs(want) * c.dv;
        }
        m[`${tag}_error`] = err / norm;
        m[`${tag}_angular_momentum`] = Math.abs(l / l0 - 1);
        return m[`${tag}_error`] < 0.02 && m[`${tag}_angular_momentum`] < 1e-5;
      };
      const gridCells = async (sim: Sim) => {
        const { u1 } = await sim.readState();
        const dx = 1 / n;
        const out = [];
        for (let j = 0; j < n; j++)
          for (let i = 0; i < n; i++) {
            const o = 4 * (j * n + i);
            const R = (i + 0.5) * dx;
            out.push({ R, dv: 2 * Math.PI * R * dx * dx, rho: u1[o], mphi: u1[o + 3] });
          }
        return out;
      };
      let pass = true;
      for (const mhd of [false, true]) {
        pass = (await withSim(gpu, vortex(mhd), n, { ndim: 2 }, async (sim) => {
          const a = await gridCells(sim);
          const l0 = a.reduce((t, c) => t + c.R * c.mphi * c.dv, 0);
          await sim.runToEnd();
          return judge(mhd ? 'mhd' : 'grid', await gridCells(sim), l0);
        })) && pass;
      }
      const leafCells = async (sim: AmrSim) => {
        const c = await sim.readLeaves();
        const out = [];
        for (let q = 0; q < c.count; q++) out.push({ R: c.x[q], dv: 2 * Math.PI * c.x[q] * c.dx[q] * c.dx[q], rho: c.u1[4 * q], mphi: c.u1[4 * q + 3] });
        return out;
      };
      pass = (await withAmr(gpu, vortex(false), n, { ndim: 2, amrLevels: 2 }, async (sim) => {
        const a = await leafCells(sim);
        const l0 = a.reduce((t, c) => t + c.R * c.mphi * c.dv, 0);
        await sim.runToEnd();
        return judge('blocks', await leafCells(sim), l0);
      })) && pass;
      // A source flow, v_R = a / R beyond R = 0.2: irrotational and without divergence, so the
      // viscous force on it vanishes, -tau_phi_phi / R cancelling the radial faces' difference
      // of R tau_R_R (tau_phi_phi = -tau_R_R = 2 rho nu a / R^2). Without the hoop stress it is
      // 4 rho nu a / R^3. Its change against the same flow without viscosity, in R from 0.4 to
      // 0.7, over that force's: what the regular core sends out (sound from the kink at R = 0.2,
      // carried by the viscous stress's jump) stays inside in t = 0.05.
      const a = 0.01;
      const th = 0.05;
      const nuS = 0.01;
      const source = (nuv: number) => ring((R) => ({ rho: 1, vx: R > 0.2 ? a / R : (a * R) / 0.04, vy: 0, vz: 0, p: 1, s: 0 }), {
        eosParams: { gamma: 5 / 3 }, bcHi: [OUTFLOW, PERIODIC, PERIODIC], tEnd: th, viscosity: nuv,
      });
      const radial = async (nuv: number) => withSim(gpu, source(nuv), n, { ndim: 2 }, async (sim) => {
        await sim.runToEnd();
        const { u1 } = await sim.readState();
        // Along the middle row (the flow is uniform along z).
        const j0 = n / 2;
        return Array.from({ length: n }, (_, i) => u1[4 * (j0 * n + i) + 1] / u1[4 * (j0 * n + i)]);
      });
      const vv = await radial(nuS);
      const v0 = await radial(0);
      let worst = 0;
      for (let i = 0; i < n; i++) {
        const R = (i + 0.5) / n;
        if (R < 0.4 || R > 0.7) continue;
        worst = Math.max(worst, Math.abs(vv[i] - v0[i]) / ((4 * nuS * a) / (R * R * R) * th));
      }
      m.source_flow_force = worst;
      pass = pass && m.source_flow_force < 0.05;
      return { pass, metrics: m };
    },
  },
  {
    id: 'cyl-resistive',
    name: 'Axisymmetric: resistivity in (R, z)',
    criterion: 'Two exact solutions of the resistive induction equation at once, in weak fields (beta about 1e6), 128^2, eta = 2e-3, s from 0.02 to 0.04 (s = s0 + 4 eta t): an axial field B_z = B0 (s0 / s) exp(-R^2 / s), which diffuses as heat does in the plane, and an azimuthal one B_phi = A R / s^2 exp(-R^2 / s), whose current J_z = (1/R) d(R B_phi) / dR takes the radius. Each within 2% (L1, R < 0.5) of the solution, the axial flux kept to 1e-5, the divergence at round-off (below 1e-5) and the total energy to 1e-6',
    async run(gpu) {
      const n = 128;
      const eta = 2e-3;
      const s0 = 0.02;
      const t1 = s0 / (4 * eta);
      const B0 = 1e-3;
      const A = 1e-5;
      const bz = (R: number, s: number) => B0 * (s0 / s) * Math.exp(-R * R / s);
      const bphi = (R: number, s: number) => (A * R / (s * s)) * Math.exp(-R * R / s);
      const p = ring(() => ({ rho: 1, vx: 0, vy: 0, vz: 0, p: 1, s: 0 }), {
        eosParams: { gamma: 5 / 3 }, bcHi: [REFLECT, PERIODIC, PERIODIC], tEnd: t1, resistivity: eta,
        mhd: { face: () => (axis: number, x: number) => (axis === 1 ? bz(x, s0) : axis === 2 ? bphi(x, s0) : 0) },
      });
      const m: Record<string, number> = {};
      await withSim(gpu, p, n, { ndim: 2 }, async (sim) => {
        const fx = n + 1;
        const flux = (f: Float32Array) => {
          let t = 0;
          for (let i = 0; i < n; i++) t += f[4 * ((n / 2) * fx + i) + 1] * 2 * Math.PI * (i + 0.5) / (n * n);
          return t;
        };
        const d0 = await sim.diagnostics();
        const f0 = flux(await sim.mhd!.readFaces(sim.cur));
        await sim.runToEnd();
        const d1 = await sim.diagnostics();
        const f = await sim.mhd!.readFaces(sim.cur);
        let ez = 0;
        let nz = 0;
        let ep = 0;
        let np = 0;
        for (let j = 0; j < n; j++)
          for (let i = 0; i < n / 2; i++) {
            const R = (i + 0.5) / n;
            const o = 4 * (j * fx + i);
            ez += Math.abs(f[o + 1] - bz(R, 2 * s0)) * R;
            nz += bz(R, 2 * s0) * R;
            ep += Math.abs(f[o + 2] - bphi(R, 2 * s0)) * R;
            np += bphi(R, 2 * s0) * R;
          }
        m.axial_error = ez / nz;
        m.azimuthal_error = ep / np;
        m.axial_flux_change = Math.abs(flux(f) / f0 - 1);
        m.div_b = Math.max(d0.magnetic!.divB, d1.magnetic!.divB);
        m.energy_change = Math.abs(d1.eTot / d0.eTot - 1);
        m.magnetic_energy_kept = d1.magnetic!.eMag / d0.magnetic!.eMag;
      });
      const pass = m.axial_error < 0.02 && m.azimuthal_error < 0.02 && m.axial_flux_change < 1e-5 && m.div_b < 1e-5 && m.energy_change < 1e-6;
      return { pass, metrics: m };
    },
  },
  {
    id: 'cyl-mhd-blocks',
    name: 'Axisymmetric: a magnetic field on blocks',
    criterion: 'On two levels of blocks (128^2 finest): the poloidal field loop of cyl-mhd, in a denser core (rho 2 within 0.2 of its center) whose edge the mesh refines and follows, carried once along z: the divergence (weighed by the faces’ radii) below 1e-5 through every re-mesh, mass and total energy kept to 1e-5, and the magnetic energy it keeps within 2% of what the same run keeps on the uniform grid; a uniform axial field at rest beside a dense ring stays at rest (Mach below 1e-5); and the two resistive solutions of cyl-resistive, beside a dense core at rest that the mesh refines, within 2% of the solution',
    async run(gpu) {
      const n = 128;
      const m: Record<string, number> = {};
      const loop = (d: number) => (d < 0.3 ? 1e-3 * (0.3 - d) : 0);
      const loopP = ring((R, z) => ({ rho: Math.hypot(R - 0.5, z) < 0.2 ? 2 : 1, vx: 0, vy: 1, vz: 0, p: 1, s: 0 }), {
        eosParams: { gamma: 5 / 3 }, bcHi: [REFLECT, PERIODIC, PERIODIC], tEnd: 1,
        mhd: { potential: () => (R, z) => [0, 0, loop(Math.hypot(R - 0.5, z))] },
      });
      await withSim(gpu, loopP, n, { ndim: 2 }, async (sim) => {
        const d0 = await sim.diagnostics();
        await sim.runToEnd();
        m.kept_uniform = (await sim.diagnostics()).magnetic!.eMag / d0.magnetic!.eMag;
      });
      await withAmr(gpu, loopP, n, { ndim: 2, amrLevels: 2 }, async (sim) => {
        const d0 = await sim.diagnostics();
        let div = d0.magnetic!.divB;
        let leaves = 0;
        for (let k = 1; k <= 8; k++) {
          sim.cfg.tEnd = (k / 8) * loopP.tEnd;
          await sim.runToEnd();
          const d = await sim.diagnostics();
          div = Math.max(div, d.magnetic!.divB);
          leaves = Math.max(leaves, (await sim.readLeaves()).dx.filter((h) => h < 1.5 / n).length);
        }
        const d1 = await sim.diagnostics();
        m.div_b = div;
        m.fine_cells = leaves;
        m.mass_change = Math.abs(d1.mass / d0.mass - 1);
        m.energy_change = Math.abs(d1.eTot / d0.eTot - 1);
        m.kept_blocks = d1.magnetic!.eMag / d0.magnetic!.eMag;
      });
      m.kept_difference = Math.abs(m.kept_blocks / m.kept_uniform - 1);
      const rest = ring((R) => ({ rho: Math.abs(R - 0.5) < 0.1 ? 3 : 1, vx: 0, vy: 0, vz: 0, p: 1, s: 0 }), {
        eosParams: { gamma: 5 / 3 }, bcHi: [REFLECT, PERIODIC, PERIODIC], tEnd: 1,
        mhd: { face: () => (axis: number) => (axis === 1 ? 0.5 : 0) },
      });
      await withAmr(gpu, rest, n, { ndim: 2, amrLevels: 2 }, async (sim) => {
        await sim.runToEnd();
        m.rest_mach = (await sim.diagnostics()).maxMach;
      });
      // The resistive solutions (cyl-resistive), beside a dense core at rest the mesh refines.
      const eta = 2e-3;
      const s0 = 0.02;
      const bz = (R: number, s: number) => 1e-3 * (s0 / s) * Math.exp(-R * R / s);
      const bphi = (R: number, s: number) => (1e-5 * R / (s * s)) * Math.exp(-R * R / s);
      const res = ring((R, z) => ({ rho: Math.hypot(R - 0.3, z) < 0.1 ? 2 : 1, vx: 0, vy: 0, vz: 0, p: 1, s: 0 }), {
        eosParams: { gamma: 5 / 3 }, bcHi: [REFLECT, PERIODIC, PERIODIC], tEnd: s0 / (4 * eta), resistivity: eta,
        mhd: { face: () => (axis: number, x: number) => (axis === 1 ? bz(x, s0) : axis === 2 ? bphi(x, s0) : 0) },
      });
      await withAmr(gpu, res, n, { ndim: 2, amrLevels: 2 }, async (sim) => {
        const d0 = await sim.diagnostics();
        await sim.runToEnd();
        const d1 = await sim.diagnostics();
        const c = await sim.readLeaves();
        const B = await sim.leafField();
        let ez = 0;
        let nz = 0;
        let ep = 0;
        let np = 0;
        for (let q = 0; q < c.count; q++) {
          const R = c.x[q];
          if (R > 0.5) continue;
          const dv = R * c.dx[q] * c.dx[q];
          ez += Math.abs(B[3 * q + 1] - bz(R, 2 * s0)) * dv;
          nz += bz(R, 2 * s0) * dv;
          ep += Math.abs(B[3 * q + 2] - bphi(R, 2 * s0)) * dv;
          np += bphi(R, 2 * s0) * dv;
        }
        m.resistive_axial_error = ez / nz;
        m.resistive_azimuthal_error = ep / np;
        m.resistive_div_b = Math.max(d0.magnetic!.divB, d1.magnetic!.divB);
      });
      const pass = m.div_b < 1e-5 && m.fine_cells > 0 && m.mass_change < 1e-5 && m.energy_change < 1e-5 && m.kept_difference < 0.02 && m.rest_mach < 1e-5 &&
        m.resistive_axial_error < 0.02 && m.resistive_azimuthal_error < 0.02 && m.resistive_div_b < 1e-5;
      return { pass, metrics: m };
    },
  },
  {
    id: 'cyl-column',
    name: 'Axisymmetric: a stratified column at rest under gravity along the axis',
    criterion: 'An isothermal column in discrete balance under a uniform field along z (32^2 in (R, z), 4 cells per scale height, walls all round): after a sound crossing the largest Mach number stays below 1e-4, as the Cartesian column does',
    async run(gpu) {
      // 32 cells, 4 per scale height: a density contrast of 4e-4 from bottom to top. On 64 cells
      // at the same steepness it was 1e-7, and rounding of order 1e-7, carried up the column by
      // waves that grow as rho^(-1/2), reached Mach 1e-4 by itself (about 1.7e-4 by
      // docs/numerics.md section 8): builds that differed only in rounding gave 7.5e-5, 1.0e-4
      // and 1.7e-4. Here that floor is about 3e-6, and the test sees the balance alone.
      const n = 32;
      const g = 8;
      const a = g / n / 2;
      const q = (1 - a) / (1 + a);
      const p = ring((_R, z) => {
        const pr = Math.pow(q, Math.round((z + 0.5) * n - 0.5));
        return { rho: pr, vx: 0, vy: 0, vz: 0, p: pr, s: 0 };
      }, { bcLo: [REFLECT, REFLECT, PERIODIC], bcHi: [REFLECT, REFLECT, PERIODIC], gext: () => [0, -g, 0], tEnd: 1 });
      return withSim(gpu, p, n, { ndim: 2 }, async (sim) => {
        await sim.runToEnd();
        const d = await sim.diagnostics();
        return { pass: d.maxMach < 1e-4, metrics: { max_mach: d.maxMach } };
      });
    },
  },
  {
    id: 'cyl-star',
    name: 'Axisymmetric: a star from a setup document, settled in (R, z)',
    criterion: 'An n = 1 polytrope (radius 0.2, gamma = 2) on the axis of a setup document, settled into the grid\u2019s balance with ring volumes (128^2, 25 cells in radius, and on blocks over a 128^2 root with one level of refinement): the settling converges, and to t = 2 (about three sound crossings) the central density stays within 3% (the 3D polytrope test allows 2.5%) and the mass within 1e-4 (the thin gas around it leaves through the outflow faces)',
    async run(gpu) {
      const doc: SetupSpec = {
        format: 'shaderous-setup', version: 1, name: 'cyl star',
        domain: { ndim: 2, n: 128, box: 1, geometry: 'cylindrical', supports2d: true, bc: { lo: [REFLECT, OUTFLOW, PERIODIC], hi: [OUTFLOW, OUTFLOW, PERIODIC] } },
        physics: { eos: 'ideal', eosParams: { gamma: 2 }, gravity: 'isolated', G: 1 },
        background: { rho: 1e-6, p: 1e-9 },
        parts: [{ kind: 'star', type: 'polytrope', n: 1, rhoc: 1, radius: 0.2 }],
        run: { tEnd: 2 },
      } as SetupSpec;
      const p = compileSetup(doc).problem;
      const m: Record<string, number> = {};
      const check = async (sim: Sim | AmrSim, tag: string) => {
        await sim.settled;
        m[`${tag}_settle_rounds`] = sim.settleLog.length;
        const d0 = await sim.diagnostics();
        await sim.runToEnd();
        const d = await sim.diagnostics();
        m[`${tag}_central_density_change`] = Math.abs(d.ranges[0][1] / d0.ranges[0][1] - 1);
        m[`${tag}_mass_change`] = Math.abs(d.mass / d0.mass - 1);
      };
      await withSim(gpu, p, 128, { ndim: 2 }, (sim) => check(sim, 'uniform'));
      await withAmr(gpu, p, 128, { ndim: 2, amrLevels: 1 }, (sim) => check(sim, 'blocks'));
      const pass = ['uniform', 'blocks'].every((t) => m[`${t}_settle_rounds`] < 30 && m[`${t}_central_density_change`] < 0.03 && m[`${t}_mass_change`] < 1e-4);
      return { pass, metrics: m };
    },
  },
  {
    id: 'cyl-swirl',
    name: 'Axisymmetric: a fast swirl reaching the axis',
    criterion: 'A dense cold blob (rho 28, sound speed 0.01 around it) swirling at v_phi = 0.65 right to the axis, on the uniform grid and on blocks: for 300 steps the values stay finite, no cell is floored, and the mass holds to 1e-5 (walls on every face). The timestep weighs the cells next to the axis by their outer faces and holds the centrifugal acceleration; without that the axis cells emptied in the first step',
    async run(gpu) {
      const doc = {
        format: 'shaderous-setup', version: 1, name: 'cyl-swirl',
        domain: { ndim: 2, n: 128, box: 1, geometry: 'cylindrical', supports2d: true, bc: { lo: [REFLECT, REFLECT, PERIODIC], hi: [REFLECT, REFLECT, PERIODIC] } },
        physics: { eos: 'ideal', eosParams: { gamma: 5 / 3 }, gravity: 'off', G: 0 },
        background: { rho: 1, p: 1e-4 },
        parts: [{ kind: 'region', shape: { type: 'sphere', center: [0, -0.15, 0], radius: 0.06 }, rho: 28, v: [0, 0, 0.65], s: 1 }],
        run: { tEnd: 10 },
      } as SetupSpec;
      const p = compileSetup(doc).problem;
      const m: Record<string, number> = {};
      const check = async (sim: Sim | AmrSim, tag: string) => {
        const d0 = await sim.diagnostics();
        for (let k = 0; k < 300; k++) sim.step();
        const d = await sim.diagnostics();
        m[`${tag}_mass_change`] = Math.abs(d.mass / d0.mass - 1);
        m[`${tag}_floored`] = d.floored;
        m[`${tag}_finite`] = Number.isFinite(d.eTot) && Number.isFinite(d.mass) ? 1 : 0;
        m[`${tag}_t`] = d.t;
      };
      await withSim(gpu, p, 128, { ndim: 2 }, (sim) => check(sim, 'uniform'));
      await withAmr(gpu, p, 128, { ndim: 2, amrLevels: 1 }, (sim) => check(sim, 'blocks'));
      const pass = ['uniform', 'blocks'].every((t) => m[`${t}_finite`] === 1 && m[`${t}_floored`] === 0 && m[`${t}_mass_change`] < 1e-5);
      return { pass, metrics: m };
    },
  },
];
