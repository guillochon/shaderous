// Validation tests for comoving coordinates (docs/numerics.md section 22).
// Registered through validation/frames.ts.
import { all, PERIODIC, type Problem } from '../problems/types';
import { cosmoG, edsScaleFactor, hubble, rk4, scaleFactor, timeOf, type Cosmology } from '../cosmo';
import { coolRate, defaultCoolingParams } from '../cooling/cooling';
import { defaultEosParams, makeEos } from '../eos/eos';
import type { Sim, SimConfig } from '../sim';
import type { AmrSim } from '../amr/amr_sim';
import { closed43, evolveWave, type Complex, type WaveSystem } from '../reference/comoving_waves';
import type { Gpu } from '../gpu/device';
import { withAmr, withSim, type TestDef } from './tests';

const EDS: Cosmology = { omegaM: 1, omegaL: 0, aStart: 0.01 };
const LCDM: Cosmology = { omegaM: 0.3, omegaL: 0.7, aStart: 0.01 };

/** A periodic box of ideal gas in an expanding background, from `init`, run to the scale factor aEnd. */
function universe(k: Cosmology, aEnd: number, init: Problem['init'], over: Partial<Problem> = {}): Problem {
  return {
    id: 'universe', label: 'Universe', blurb: '', eos: 'ideal', eosParams: { gamma: 5 / 3 },
    bcLo: all(PERIODIC), bcHi: all(PERIODIC), gravity: 'off', G: cosmoG(k), box: 1, tEnd: timeOf(k, aEnd), supports2d: true,
    cosmology: k, rhoFloor: 1e-12, pFloor: 1e-20, init, ...over,
  };
}

/** Steps to the scale factors in `as`, one stop each, calling `at` at each. */
async function through(sim: Sim | AmrSim, k: Cosmology, as: number[], at: (a: number) => Promise<void>) {
  for (const a of as) {
    sim.cfg.tEnd = timeOf(k, a);
    sim.writeParams();
    await sim.runToEnd();
    await at(a);
  }
}

/**
 * The Zel'dovich pancake in Einstein-de Sitter (Bryan et al. 1995, Zel'dovich 1970): one plane
 * wave of wavenumber k along x whose Lagrangian displacement reaches a caustic at a = aCaustic.
 * With D = a / aCaustic, gas from comoving q sits at x = q - D sin(kq) / k, with comoving
 * density 1 / (1 - D cos(kq)) and proper peculiar velocity -a H D sin(kq) / k.
 */
const pancake = (aCaustic: number) => {
  const k = (2 * Math.PI) / 1;
  const q = (x: number, D: number) => {
    // Solve x = q - D sin(kq) / k for q by Newton's method (D < 1 keeps it monotonic).
    let s = x;
    for (let i = 0; i < 50; i++) s -= (s - (D * Math.sin(k * s)) / k - x) / (1 - D * Math.cos(k * s));
    return s;
  };
  const exact = (x: number, a: number) => {
    const D = a / aCaustic;
    const s = q(x, D);
    const H = Math.pow(a, -1.5);
    return { rho: 1 / (1 - D * Math.cos(k * s)), v: (-a * H * D * Math.sin(k * s)) / k };
  };
  return { exact };
};

export const COSMO_TESTS: TestDef[] = [
  {
    id: 'cosmo-a',
    name: 'Comoving coordinates: the scale factor on the GPU',
    criterion: 'From a = 0.01 to 1, the scale factor the clock pass advances in float32 (one RK4 step a step, at most 1% each) is within 1e-5 of float64, for Einstein-de Sitter (against its closed form) and for a flat Lambda model',
    async run(gpu) {
      const m: Record<string, number> = {};
      for (const [name, k] of [['eds', EDS], ['lcdm', LCDM]] as const) {
        const p = universe(k, 1, () => () => ({ rho: 1, vx: 0, vy: 0, vz: 0, p: 1e-6, s: 0 }));
        await withSim(gpu, p, 16, { ndim: 2 }, async (sim) => {
          let worst = 0;
          await through(sim, k, [0.03, 0.1, 0.3, 1], async () => {
            const d = await sim.diagnostics();
            const want = name === 'eds' ? edsScaleFactor(k.aStart, d.t) : scaleFactor(k, d.t);
            worst = Math.max(worst, Math.abs(d.scale! / want - 1));
            m[`${name}_final_a`] = d.scale!;
            m[`${name}_steps`] = d.steps;
          });
          m[`${name}_max_error`] = worst;
        });
      }
      return { pass: m.eds_max_error < 1e-5 && m.lcdm_max_error < 1e-5 && Math.abs(m.eds_final_a - 1) < 1e-4, metrics: m };
    },
  },
  {
    id: 'cosmo-drift',
    name: 'Comoving coordinates: the expansion drag on uniform gas',
    criterion: 'Uniform gas moving at 0.01 in a periodic box (Einstein-de Sitter, a from 0.01 to 0.1): the peculiar velocity goes as 1/a and the comoving pressure as a^(3 - 3 gamma) to 1e-5, on the uniform grid and on blocks. (Its internal energy stays comparable to its kinetic energy: in much colder gas the dual-energy scheme takes it from E - KE, which float32 holds to some 1e-4 after a few hundred steps.)',
    async run(gpu) {
      const p0 = 1e-4;
      const v0 = 0.01;
      const p = universe(EDS, 0.1, () => () => ({ rho: 1, vx: v0, vy: 0, vz: 0, p: p0, s: 0 }));
      const m: Record<string, number> = {};
      const check = async (sim: Sim | AmrSim, tag: string) => {
        await sim.runToEnd();
        const d = await sim.diagnostics();
        const a = d.scale!;
        const v = d.momentum[0] / d.mass;
        m[`${tag}_velocity_error`] = Math.abs(v / ((v0 * EDS.aStart) / a) - 1);
        // The internal energy density rho e the state holds (E - KE, as the diagnostics sum it,
        // has lost the digits a gas this much colder than its motion needs): p = (gamma - 1) rho e.
        const u2 = tag === 'uniform' ? (await (sim as Sim).readState()).u2 : (await (sim as AmrSim).readLeaves()).u2;
        let ei = 0;
        for (let q = 0; q < u2.length; q += 4) ei += u2[q + 1];
        const pNow = (ei / (u2.length / 4)) * (2 / 3);
        m[`${tag}_pressure_error`] = Math.abs(pNow / (p0 * Math.pow(a / EDS.aStart, 3 - 5)) - 1);
        m[`${tag}_a`] = a;
      };
      await withSim(gpu, p, 16, { ndim: 2 }, (sim) => check(sim, 'uniform'));
      await withAmr(gpu, p, 32, { ndim: 2, amrLevels: 0 }, (sim) => check(sim, 'blocks'));
      const pass = ['uniform', 'blocks'].every((t) => m[`${t}_velocity_error`] < 1e-5 && m[`${t}_pressure_error`] < 1e-5);
      return { pass, metrics: m };
    },
  },
  {
    id: 'cosmo-cool',
    name: 'Comoving coordinates: uniform gas cooling as it expands',
    criterion: 'Uniform gas at rest (Einstein-de Sitter, a from 0.1 to 0.3) with power-law cooling at the proper density (Lambda T^0.5) and the expansion’s adiabatic cooling: its internal energy at the end is within 1e-3 of a float64 integration of d(rho e)/dt = -3 (gamma - 1) H rho e + a^3 Lambda(rho / a^3, T), on the uniform grid and on blocks',
    async run(gpu) {
      const k: Cosmology = { omegaM: 1, omegaL: 0, aStart: 0.1 };
      const coolParams = { ...defaultCoolingParams(), rate: 5e-4, alpha: 0.5, heat: 0, tFloor: 0 };
      const gamma = 5 / 3;
      const p0 = 1e-3;
      const p = universe(k, 0.3, () => () => ({ rho: 1, vx: 0, vy: 0, vz: 0, p: p0, s: 0 }), { cooling: 'power', coolParams, eosParams: { gamma } });
      // The float64 reference, in steps of a 1e-4 change in a.
      const eos = makeEos('ideal', { ...defaultEosParams(), gamma });
      let a = k.aStart;
      let e = p0 / (gamma - 1);
      let t = 0;
      const tEnd = timeOf(k, 0.3);
      const rate = (aa: number, ee: number) => -3 * (gamma - 1) * hubble(k, aa) * ee + aa ** 3 * coolRate('power', coolParams, 1 / aa ** 3, eos.temperature(1, ee));
      while (t < tEnd) {
        const h = Math.min(tEnd - t, 1e-4 / hubble(k, a));
        const ah = rk4(k, a, 0.5 * h);
        const a1 = rk4(k, a, h);
        const k1 = rate(a, e);
        const k2 = rate(ah, e + 0.5 * h * k1);
        const k3 = rate(ah, e + 0.5 * h * k2);
        const k4 = rate(a1, e + h * k3);
        e += (h / 6) * (k1 + 2 * k2 + 2 * k3 + k4);
        a = a1;
        t += h;
      }
      const m: Record<string, number> = { reference: e, adiabatic_only: (p0 / (gamma - 1)) * (k.aStart / 0.3) ** 2 };
      const check = async (sim: Sim | AmrSim, tag: string) => {
        await sim.runToEnd();
        const u2 = tag === 'uniform' ? (await (sim as Sim).readState()).u2 : (await (sim as AmrSim).readLeaves()).u2;
        let s = 0;
        for (let q = 0; q < u2.length; q += 4) s += u2[q + 1];
        m[tag] = s / (u2.length / 4);
        m[`${tag}_error`] = Math.abs(m[tag] / e - 1);
      };
      await withSim(gpu, p, 16, { ndim: 2 }, (sim) => check(sim, 'uniform'));
      await withAmr(gpu, p, 32, { ndim: 2, amrLevels: 0 }, (sim) => check(sim, 'blocks'));
      return { pass: m.uniform_error < 1e-3 && m.blocks_error < 1e-3, metrics: m };
    },
  },
  {
    id: 'cosmo-eos',
    name: 'Comoving coordinates: gas and radiation expanding',
    criterion: 'Uniform gas + radiation at rest (Einstein-de Sitter, a from 0.1 to 0.3, radiation pressure equal to the gas pressure at the start): its temperature at the end is within 1e-4 of a float64 integration of de = -p d(1/rho) at the proper density, on the uniform grid and on blocks',
    async run(gpu) {
      const k: Cosmology = { omegaM: 1, omegaL: 0, aStart: 0.1 };
      const gamma = 5 / 3;
      const R = 1;
      const arad = 3000;
      const T0 = 1;
      // Proper quantities at the start: density 1 / a^3 (the mean comoving density is 1).
      const eos = makeEos('gas_radiation', { ...defaultEosParams(), gamma, R, arad });
      const p0 = k.aStart ** 3 * (R * T0 / k.aStart ** 3 + (arad * T0 ** 4) / 3);
      const p = universe(k, 0.3, () => () => ({ rho: 1, vx: 0, vy: 0, vz: 0, p: p0, s: 0 }), { eos: 'gas_radiation', eosParams: { gamma, R, arad } });
      // The float64 reference: dT/da from de/da = -3 a^2 p with e = R T / (gamma - 1) + arad T^4 a^3
      // (per unit mass, at proper density 1 / a^3) and p = R T / a^3 + arad T^4 / 3.
      const dTda = (a: number, T: number) => {
        const pr = (R * T) / a ** 3 + (arad * T ** 4) / 3;
        return (-3 * a * a * pr - 3 * a * a * arad * T ** 4) / (R / (gamma - 1) + 4 * arad * T ** 3 * a ** 3);
      };
      const reference = (aEnd: number) => {
        let a = k.aStart;
        let T = T0;
        const n = 20000;
        const h = (aEnd - a) / n;
        for (let i = 0; i < n; i++) {
          const k1 = dTda(a, T);
          const k2 = dTda(a + h / 2, T + (h / 2) * k1);
          const k3 = dTda(a + h / 2, T + (h / 2) * k2);
          const k4 = dTda(a + h, T + h * k3);
          T += (h / 6) * (k1 + 2 * k2 + 2 * k3 + k4);
          a += h;
        }
        return T;
      };
      const m: Record<string, number> = {};
      const check = async (sim: Sim | AmrSim, tag: string) => {
        await sim.runToEnd();
        const a = (await sim.diagnostics()).scale!;
        const u2 = tag === 'uniform' ? (await (sim as Sim).readState()).u2 : (await (sim as AmrSim).readLeaves()).u2;
        let s = 0;
        for (let q = 0; q < u2.length; q += 4) s += u2[q + 1];
        const eint = s / (u2.length / 4);
        const T = eos.temperature(1 / a ** 3, eint / a ** 3);
        const want = reference(a);
        m[`${tag}_a`] = a;
        m[`${tag}_T`] = T;
        m[`${tag}_reference`] = want;
        m[`${tag}_error`] = Math.abs(T / want - 1);
      };
      await withSim(gpu, p, 16, { ndim: 2 }, (sim) => check(sim, 'uniform'));
      await withAmr(gpu, p, 32, { ndim: 2, amrLevels: 0 }, (sim) => check(sim, 'blocks'));
      // How far an ideal gas's scaling alone would be off: the test's power to tell them apart.
      m.gas_only_T = T0 * (k.aStart / m.uniform_a) ** 2;
      return { pass: m.uniform_error < 1e-4 && m.blocks_error < 1e-4, metrics: m };
    },
  },
  {
    id: 'cosmo-wave',
    name: 'Comoving coordinates: a sound wave in an expanding box',
    criterion: 'A traveling sound wave of 0.1% (gamma = 5/3, no gravity, Einstein-de Sitter, a from 0.1 to 0.3, 64 cells a wavelength): its comoving wavelength stays that of the box (99.9% of the density variance in the one mode) while its phase advances by the integral of k c_s / a dt, with the proper sound speed falling as 1/a, within 1% (it turns some 25 radians, so a gradient missing its 1/a would be off by tens of percent)',
    async run(gpu) {
      const k: Cosmology = { omegaM: 1, omegaL: 0, aStart: 0.1 };
      const gamma = 5 / 3;
      const c0 = 15;
      const A = 1e-3;
      const kw = 2 * Math.PI;
      const p0 = (c0 * c0) / gamma;
      // A wave moving toward +x: delta = A sin(kx - phi), v = c_s delta (proper, peculiar).
      const p = universe(k, 0.3, () => (x) => {
        const d = A * Math.sin(kw * x);
        return { rho: 1 + d, vx: c0 * d, vy: 0, vz: 0, p: p0 * (1 + gamma * d), s: 0 };
      }, { eosParams: { gamma } });
      // The phase the wave should have turned through by scale factor a: dphi/da = k c_s / (a^2 H).
      const phaseAt = (a1: number) => {
        const n = 20000;
        const h = (a1 - k.aStart) / n;
        const f = (a: number) => (kw * c0 * k.aStart) / a / (a * a * hubble(k, a));
        let s = 0;
        for (let i = 0; i < n; i++) {
          const a = k.aStart + i * h;
          s += (h / 6) * (f(a) + 4 * f(a + h / 2) + f(a + h));
        }
        return s;
      };
      const m: Record<string, number> = {};
      await withSim(gpu, p, 64, { ndim: 2 }, async (sim) => {
        const n = sim.cfg.n;
        let phase = 0;
        let last = 0;
        let fraction = 1;
        const stops: number[] = [];
        for (let i = 1; i <= 40; i++) stops.push(k.aStart + (0.3 - k.aStart) * (i / 40));
        await through(sim, k, stops, async () => {
          const u1 = (await sim.readState()).u1;
          // The density along x (row j = 0) and its one Fourier mode.
          let c = 0;
          let s = 0;
          let mean = 0;
          for (let i = 0; i < n; i++) mean += u1[4 * i] / n;
          let variance = 0;
          for (let i = 0; i < n; i++) {
            const d = u1[4 * i] - mean;
            const x = (i + 0.5) / n - 0.5; // the box is centered on the origin
            c += (d * Math.cos(kw * x) * 2) / n;
            s += (d * Math.sin(kw * x) * 2) / n;
            variance += (d * d) / n;
          }
          // delta = A sin(kx - phi) = A (sin kx cos phi - cos kx sin phi).
          const ph = Math.atan2(-c, s);
          let step = ph - last;
          while (step < -Math.PI) step += 2 * Math.PI;
          while (step > Math.PI) step -= 2 * Math.PI;
          phase += step;
          last = ph;
          fraction = Math.min(fraction, (0.5 * (c * c + s * s)) / variance);
        });
        const d = await sim.diagnostics();
        m.a = d.scale!;
        m.steps = d.steps;
        m.phase = phase;
        m.phase_expected = phaseAt(d.scale!);
        m.phase_error = Math.abs(phase / m.phase_expected - 1);
        m.one_mode_fraction = fraction;
      });
      return { pass: m.phase_error < 0.01 && m.one_mode_fraction > 0.999, metrics: m };
    },
  },
  {
    id: 'cosmo-growth',
    name: 'Comoving coordinates: linear growth of a density wave',
    criterion: 'A cold plane wave of 0.2% in density, on its growing mode (Einstein-de Sitter, self-gravity, 32^3): from a = 0.01 to 0.1 its amplitude grows as a, within 1%',
    async run(gpu) {
      const d0 = 0.002;
      const kx = 2 * Math.PI;
      const a0 = EDS.aStart;
      const H0 = Math.pow(a0, -1.5);
      const p = universe(EDS, 0.1, () => (x) => ({
        rho: 1 + d0 * Math.cos(kx * x), vx: (-a0 * H0 * d0 * Math.sin(kx * x)) / kx, vy: 0, vz: 0, p: 1e-10, s: 0,
      }), { gravity: 'periodic', supports2d: false });
      return withSim(gpu, p, 32, {}, async (sim) => {
        await sim.runToEnd();
        const d = await sim.diagnostics();
        const [lo, hi] = d.ranges[0];
        const amp = (hi - lo) / 2;
        const growth = amp / d0 / (d.scale! / a0);
        return { pass: Math.abs(growth - 1) < 0.01, metrics: { amplitude: amp, growth_over_linear: growth, a: d.scale!, steps: d.steps } };
      });
    },
  },
  {
    id: 'cosmo-pancake',
    name: 'Comoving coordinates: the Zel’dovich pancake',
    criterion: 'A plane wave that reaches its caustic at a = 0.1 (Einstein-de Sitter, self-gravity, cold gas, 64^3), started at a = 0.01 on the exact solution: at a = 0.05 the density is within 2% and the velocity within 2% of the largest of the exact solution at every cell, on the uniform grid and on two meshes of blocks (64^3 finest, one level): one refined as it runs, which splits the cold gas at the caustic into finer blocks after the first steps, and one fixed from the start with the caustic in its fine half, a quarter of the box from either level boundary. (The first was off by 6.5% at the caustic until a re-mesh built each new cell’s total energy from its own kinetic energy: interpolated on its own, it left E - KE many times the cold gas’s heat, which the dual-energy switch kept; docs/numerics.md section 17)',
    async run(gpu) {
      const aC = 0.1;
      const pc = pancake(aC);
      const wrap = (x: number) => ((((x + 0.5) % 1) + 1) % 1) - 0.5;
      // The caustic at x = shift.
      const setup = (shift: number) =>
        universe(EDS, 0.05, () => (x) => {
          const e = pc.exact(wrap(x - shift), EDS.aStart);
          return { rho: e.rho, vx: e.v, vy: 0, vz: 0, p: 1e-12, s: 0 };
        }, { gravity: 'periodic', supports2d: false });
      const m: Record<string, number> = {};
      const check = async (sim: Sim | AmrSim, tag: string, n: number, shift = 0) => {
        await sim.runToEnd();
        const d = await sim.diagnostics();
        const a = d.scale!;
        const vmax = Math.abs(pc.exact(0.25, a).v) * 1.5;
        let er = 0;
        let ev = 0;
        const at = (x: number, rho: number, mx: number) => {
          const e = pc.exact(wrap(x - shift), a);
          er = Math.max(er, Math.abs(rho / e.rho - 1));
          ev = Math.max(ev, Math.abs(mx / rho - e.v) / vmax);
        };
        if (tag === 'uniform') {
          const { u1 } = await (sim as Sim).readState();
          for (let i = 0; i < n; i++) at((i + 0.5) / n - 0.5, u1[4 * i], u1[4 * i + 1]);
        } else {
          const c = await (sim as AmrSim).readLeaves();
          for (let q = 0; q < c.count; q++) at(c.x[q], c.u1[4 * q], c.u1[4 * q + 1]);
          m[`${tag}_coarse_share`] = c.dx.filter((h) => h > 1.5 / n).length / c.count;
        }
        m[`${tag}_density_error`] = er;
        m[`${tag}_velocity_error`] = ev;
        m[`${tag}_a`] = a;
      };
      await withSim(gpu, setup(0), 64, {}, (sim) => check(sim, 'uniform', 64));
      await withAmr(gpu, setup(0), 64, { amrLevels: 1, jeansRefine: 0 } as Partial<SimConfig>, (sim) => check(sim, 'blocks', 64));
      // Refined where the gas is denser than 1.05 and nowhere else: the half of the box around the
      // caustic from the start (the two 32^3 root blocks along x split at x = 0).
      await withAmr(gpu, setup(0.25), 64, { amrLevels: 1, jeansRefine: 0, refineHi: 10, refineLo: 9, refineDense: 1.05 } as Partial<SimConfig>, (sim) => check(sim, 'mixed', 64, 0.25));
      const pass = ['uniform', 'blocks', 'mixed'].every((t) => m[`${t}_density_error`] < 0.02 && m[`${t}_velocity_error`] < 0.02) && m.mixed_coarse_share > 0.05;
      return { pass, metrics: m };
    },
  },
  {
    id: 'cosmo-jeans',
    name: 'Comoving coordinates: the Jeans floor, Jeans refinement and the Jeans diagnostic, in proper lengths',
    criterion:
      'In comoving coordinates the Jeans length is the proper one against the proper cell a dx, sqrt(a) times the standard formula of the comoving state (from a = 0.1, Einstein-de Sitter, periodic self-gravity). A wave of the box’s length in cold gas (16^3) grows from a0 to 4 a0 alike, to 1e-3 in its growth factor, from a0 = 0.1 and from 0.5 (more than twofold without the floor, not at all with it at 32 or 64 cells, where the floor’s Jeans length is twice the box or more), the comoving Jeans wavenumber being the same at every scale factor; a uniform box whose standard Jeans length is 20 coarse cells and proper one 6.3 is refined to the finest level where 16 cells are asked for and not at all where 4 are (blocks, 64^3 finest, 1 level); and a uniform box whose proper Jeans length is 2 cells (6.3 by the standard formula) counts every cell unresolved in the diagnostics',
    async run(gpu) {
      const k: Cosmology = { omegaM: 1, omegaL: 0, aStart: 0.1 };
      const G = cosmoG(k);
      const gamma = 5 / 3;
      // A uniform box at rest whose standard Jeans length is `cells` cells of side dx.
      const pFor = (cells: number, dx: number) => ((cells * dx) ** 2 * G) / (Math.PI * gamma);
      const box = (p: number, aEnd: number, over: Partial<Problem> = {}) =>
        universe(k, aEnd, () => () => ({ rho: 1, vx: 0, vy: 0, vz: 0, p, s: 0 }), { gravity: 'periodic', supports2d: false, ...over });
      const m: Record<string, number> = {};

      // The floor, by what it is for. With it the comoving Jeans wavenumber is the same at every
      // scale factor (proper rho = rho / a^3, proper cells a dx), so in Einstein-de Sitter a wave
      // of the box's length in cold gas grows alike from a0 to 4 a0 whatever a0: compared at
      // a0 = 0.1 and 0.5, where a floor off by a power of a would hold Jeans lengths sqrt(5)
      // apart. At 32 cells of a 16^3 grid and more the floor's Jeans length is twice the box or
      // more, and the wave oscillates instead of growing. (A floor that took the proper cell for
      // the comoving one grew as a^3 relative to this, and held only the later epoch's.) (It
      // raises the pressure the fluxes see, not the stored energy, which keeps the gas's own.)
      const wave = (cells: number, a0: number) => {
        const kk: Cosmology = { ...k, aStart: a0 };
        return withSim(gpu, universe(kk, 4 * a0, () => (x) => ({ rho: 1 + 0.01 * Math.cos(2 * Math.PI * (x + 0.5)), vx: 0, vy: 0, vz: 0, p: 1e-10, s: 0 }), {
          gravity: 'periodic', supports2d: false, ...(cells > 0 ? { jeansFloor: true, jeansCells: cells } : {}),
        }), 16, {}, async (sim) => {
          const amp = async () => {
            const { u1 } = await sim.readState();
            let sum = 0;
            for (let q = 0; q < 16 ** 3; q++) sum += (u1[4 * q] - 1) * Math.cos((2 * Math.PI * ((q % 16) + 0.5)) / 16);
            return sum / (16 ** 3 / 2);
          };
          const start = await amp();
          await sim.runToEnd();
          return (await amp()) / start;
        });
      };
      for (const cells of [0, 32, 64]) for (const a0 of [0.1, 0.5]) m[`wave_growth_${cells || 'nofloor'}_from_${String(a0).replace('.', '_')}`] = await wave(cells, a0);

      // Refinement: the standard length 20 coarse cells (dx 1/32), the proper one 20 sqrt(0.1).
      const refined = (cells: number) =>
        withAmr(gpu, box(pFor(20, 1 / 32), 0.115), 64, { amrLevels: 1, jeansRefine: cells, refineHi: 0.8 } as Partial<SimConfig>, async (sim) => {
          await sim.runToEnd();
          return sim.tree.stats();
        });
      const r16 = await refined(16);
      const r4 = await refined(4);
      m.refine_16_deepest = r16.deepest;
      m.refine_16_leaves = r16.leaves;
      m.refine_4_deepest = r4.deepest;
      m.refine_4_leaves = r4.leaves;

      // The diagnostic: the proper length 2 cells, the standard 6.3.
      await withSim(gpu, box(pFor(2 / Math.sqrt(0.1), 1 / 32), 0.1), 32, {}, async (sim) => {
        const d = await sim.diagnostics();
        m.unresolved_cells = d.jeansUnresolved;
        m.cells = 32 ** 3;
      });

      const pass =
        m.wave_growth_nofloor_from_0_1 > 2 && Math.abs(m.wave_growth_32_from_0_1) < 1 && Math.abs(m.wave_growth_64_from_0_1) < 1 &&
        [0, 32, 64].every((c) => Math.abs(m[`wave_growth_${c || 'nofloor'}_from_0_1`] - m[`wave_growth_${c || 'nofloor'}_from_0_5`]) < 1e-3) &&
        m.refine_16_deepest === 1 && m.refine_4_deepest === 0 && m.unresolved_cells === m.cells;
      return { pass, metrics: m };
    },
  },
];

// ---------------------------------------------------------------------------------------------
// Linear waves against the float64 reference (src/reference/comoving_waves.ts; Berlok 2022)

const KW = 2 * Math.PI;

/** A plane wave along x in a periodic box of comoving side 1, as Berlok's tests set it. */
interface WaveCase {
  cosmo: Cosmology;
  gamma: number;
  /** Omega_s = k Vs / H0, with Vs the proper sound speed at a = 1 */
  os: number;
  /** self-gravity (Omega_g^2 = 3 Omega_m / 2 follows) */
  gravity: boolean;
  /** delta at the start, and du / Vs there (Berlok's A_rho and A_u, scaled down together; complex: a sine part) */
  aRho: number;
  aU: number | Complex;
  aEnd: number;
  /** cells a side (3D with gravity; 2D without) */
  n: number;
  stops?: number;
  /** compare with the gamma = 4/3 closed form instead of the ODE (Einstein-de Sitter) */
  closed?: boolean;
}

const WAVE_A = 2e-3;
const waveCase = (over: Partial<WaveCase>): WaveCase => ({ cosmo: EDS, gamma: 5 / 3, os: 2, gravity: true, aRho: WAVE_A, aU: 5 * WAVE_A, aEnd: 1, n: 64, ...over });
const asComplex = (z: number | Complex): Complex => (typeof z === 'number' ? { re: z, im: 0 } : z);

const waveSystem = (c: WaveCase): WaveSystem => ({
  cosmo: c.cosmo, gamma: c.gamma, k: KW, vs: c.os / KW, vg2: c.gravity ? (4 * Math.PI * cosmoG(c.cosmo)) / (KW * KW) : 0,
});

/** The stops, equal in ln a from the start to aEnd. */
const waveStops = (c: WaveCase) => Array.from({ length: c.stops ?? 40 }, (_, j) => c.cosmo.aStart * Math.pow(c.aEnd / c.cosmo.aStart, (j + 1) / (c.stops ?? 40)));

function waveProblem(c: WaveCase): Problem {
  const vs = c.os / KW;
  const p0 = (vs * vs * Math.pow(c.cosmo.aStart, -3 * (c.gamma - 1))) / c.gamma;
  const u = asComplex(c.aU);
  return universe(c.cosmo, c.aEnd, () => (x) => {
    const d = c.aRho * Math.cos(KW * x);
    // v = Re[A_u Vs exp(i k x)]
    return { rho: 1 + d, vx: vs * (u.re * Math.cos(KW * x) - u.im * Math.sin(KW * x)), vy: 0, vz: 0, p: p0 * (1 + c.gamma * d), s: 0 };
  }, { eosParams: { gamma: c.gamma }, gravity: c.gravity ? 'periodic' : 'off', supports2d: !c.gravity });
}

/** The complex amplitudes of density and velocity in exp(i k x), from cells' positions along x. */
function waveFit(x: ArrayLike<number>, rho: ArrayLike<number>, mx: ArrayLike<number>, w: ArrayLike<number>, count: number) {
  let wsum = 0;
  let mean = 0;
  for (let q = 0; q < count; q++) {
    wsum += w[q];
    mean += w[q] * rho[q];
  }
  mean /= wsum;
  let dc = 0;
  let ds = 0;
  let vc = 0;
  let vs = 0;
  for (let q = 0; q < count; q++) {
    const cs = Math.cos(KW * x[q]);
    const sn = Math.sin(KW * x[q]);
    const d = rho[q] / mean - 1;
    const v = mx[q] / rho[q];
    dc += w[q] * d * cs;
    ds += w[q] * d * sn;
    vc += w[q] * v * cs;
    vs += w[q] * v * sn;
  }
  const f = 2 / wsum;
  // Re[(c - i s) exp(i k x)] = c cos kx + s sin kx
  return { delta: { re: dc * f, im: -ds * f } as Complex, v: { re: vc * f, im: -vs * f } as Complex };
}

interface WaveOut {
  delta_error: number;
  velocity_error: number;
  /** the amplitude's and the phase's errors apart (delta; the phase in radians) */
  amplitude_error: number;
  phase_error: number;
  final_a: number;
  steps: number;
  max_delta: number;
  end_delta: number;
}

/** Runs a wave case on the GPU and compares it with the reference at every stop. */
async function waveRun(gpu: Gpu, c: WaveCase, blocks = false): Promise<WaveOut> {
  const sys = waveSystem(c);
  const stops = waveStops(c);
  const u0 = asComplex(c.aU);
  const ref = c.closed
    ? stops.map((a) => {
        const f = closed43({ os: c.os, og: c.gravity ? Math.sqrt((3 * c.cosmo.omegaM) / 2) : 0, ai: c.cosmo.aStart, aRho: c.aRho, aU: u0 }, a);
        return { a, delta: f.delta, v: { re: f.u.re * sys.vs, im: f.u.im * sys.vs } };
      })
    : evolveWave(sys, c.cosmo.aStart, { re: c.aRho, im: 0 }, { re: u0.re * sys.vs, im: u0.im * sys.vs }, stops);
  const p = waveProblem(c);
  const dims: Partial<SimConfig> = c.gravity ? {} : { ndim: 2 };
  const mD = Math.max(...ref.map((r) => Math.hypot(r.delta.re, r.delta.im)));
  const mV = Math.max(...ref.map((r) => Math.hypot(r.v.re, r.v.im)));
  const o = { delta_error: 0, velocity_error: 0, amplitude_error: 0, phase_error: 0 } as WaveOut;
  const body = async (sim: Sim | AmrSim) => {
    let i = 0;
    await through(sim, c.cosmo, stops, async () => {
      let fit;
      if (blocks) {
        const l = await (sim as AmrSim).readLeaves();
        const w = Array.from(l.dx, (h) => h ** (c.gravity ? 3 : 2));
        const rho = new Float32Array(l.count);
        const mx = new Float32Array(l.count);
        for (let q = 0; q < l.count; q++) {
          rho[q] = l.u1[4 * q];
          mx[q] = l.u1[4 * q + 1];
        }
        fit = waveFit(l.x, rho, mx, w, l.count);
      } else {
        const { u1 } = await (sim as Sim).readState();
        const cells = u1.length / 4;
        const x = new Float64Array(cells);
        const rho = new Float64Array(cells);
        const mx = new Float64Array(cells);
        const w = new Float64Array(cells).fill(1);
        for (let q = 0; q < cells; q++) {
          x[q] = ((q % c.n) + 0.5) / c.n - 0.5;
          rho[q] = u1[4 * q];
          mx[q] = u1[4 * q + 1];
        }
        fit = waveFit(x, rho, mx, w, cells);
      }
      const r = ref[i++];
      // Re and Im apart (Berlok holds them apart: together they are amplitude and phase), against the largest amplitude
      o.delta_error = Math.max(o.delta_error, Math.abs(fit.delta.re - r.delta.re) / mD, Math.abs(fit.delta.im - r.delta.im) / mD);
      o.velocity_error = Math.max(o.velocity_error, Math.abs(fit.v.re - r.v.re) / mV, Math.abs(fit.v.im - r.v.im) / mV);
      const ra = Math.hypot(r.delta.re, r.delta.im);
      o.amplitude_error = Math.max(o.amplitude_error, Math.abs(Math.hypot(fit.delta.re, fit.delta.im) - ra) / mD);
      let dph = Math.atan2(fit.delta.im, fit.delta.re) - Math.atan2(r.delta.im, r.delta.re);
      while (dph > Math.PI) dph -= 2 * Math.PI;
      while (dph < -Math.PI) dph += 2 * Math.PI;
      o.phase_error = Math.max(o.phase_error, Math.abs(dph));
    });
    const d = await sim.diagnostics();
    o.final_a = d.scale!;
    o.steps = d.steps;
  };
  if (blocks) await withAmr(gpu, p, c.n, { ...dims, amrLevels: 0 }, body);
  else await withSim(gpu, p, c.n, dims, body);
  o.max_delta = mD / c.aRho;
  o.end_delta = Math.hypot(ref[ref.length - 1].delta.re, ref[ref.length - 1].delta.im) / c.aRho;
  return o;
}

/** Runs the named cases, records each one's errors, and passes when each is within its bound. */
async function waveSuite(gpu: Gpu, cases: [string, WaveCase, number, boolean?][], extra?: (m: Record<string, number>) => boolean) {
  const m: Record<string, number> = {};
  let pass = true;
  for (const [name, c, bound, blocks] of cases) {
    const r = await waveRun(gpu, c, blocks);
    for (const key of ['delta_error', 'velocity_error', 'amplitude_error', 'phase_error', 'steps', 'max_delta', 'end_delta'] as const) m[`${name}_${key}`] = r[key];
    pass = pass && Math.abs(r.final_a - c.aEnd) < 1e-3 && r.delta_error < bound && r.velocity_error < bound;
  }
  return { pass: pass && (extra?.(m) ?? true), metrics: m };
}

const WAVE_SETUP =
  'Einstein-de Sitter (unless said), periodic box, a plane wave of 0.2% (A_rho = 2e-3, du/Vs = 5 delta; 0.05% where it grows), a = 0.01 to 1, 40 stops equal in ln a, density and velocity projected on exp(ikx), Re and Im each within the bound of the float64 reference (src/reference/comoving_waves.ts, Berlok 2022) in units of the largest amplitude';

COSMO_TESTS.push(
  {
    id: 'cosmo-wave-53',
    name: 'Comoving coordinates: standing waves with pressure and gravity, gamma = 5/3',
    criterion: `${WAVE_SETUP}, gamma = 5/3 with self-gravity (64^3): oscillating through the Jeans scale (Omega_s = 1.5) within 2.5%, growing against the pressure (Omega_s = 0.8, amplitude up 1.75-fold) within 0.7%, and in a flat Lambda model (Omega_s = 1, Omega_m = 0.3) within 3%; the error at 32^3 is more than 3 times the 64^3 one (second order)`,
    run: (gpu) =>
      waveSuite(
        gpu,
        [
          ['osc', waveCase({ gamma: 5 / 3, os: 1.5 }), 0.025],
          ['osc_n32', waveCase({ gamma: 5 / 3, os: 1.5, n: 32 }), 0.09],
          ['grow', waveCase({ gamma: 5 / 3, os: 0.8, aRho: 5e-4, aU: 2.5e-3 }), 0.007],
          ['lcdm', waveCase({ cosmo: LCDM, gamma: 5 / 3, os: 1 }), 0.03],
        ],
        (m) => m.osc_n32_delta_error > 3 * m.osc_delta_error,
      ),
  },
  {
    id: 'cosmo-wave-43',
    name: 'Comoving coordinates: standing waves with pressure and gravity, gamma = 4/3',
    criterion: `${WAVE_SETUP}, gamma = 4/3 with self-gravity: oscillating (Omega_s = 4, 64^3) within 0.6%, growing 17-fold against the pressure (Omega_s = 0.8, 64^3) within 0.7%, and the oscillating one on blocks (32^3, one timestep for all) within 2%`,
    run: (gpu) =>
      waveSuite(gpu, [
        ['osc', waveCase({ gamma: 4 / 3, os: 4 }), 0.006],
        ['grow', waveCase({ gamma: 4 / 3, os: 0.8, aRho: 5e-4, aU: 2.5e-3 }), 0.007],
        ['blocks', waveCase({ gamma: 4 / 3, os: 4, n: 32 }), 0.02, true],
      ]),
  },
  {
    id: 'cosmo-wave-critical',
    name: 'Comoving coordinates: the critical standing wave, gamma = 4/3',
    criterion: `${WAVE_SETUP}, gamma = 4/3 at kappa = 0 (sigma = 1/4), where neither oscillation nor growth wins and the closed form is logarithmic, against it: with self-gravity (Omega_s = 5/4, 64^3) within 0.6%, without (Omega_s = 1/4, 128^2) within 0.04%`,
    run: (gpu) =>
      waveSuite(gpu, [
        ['gravity', waveCase({ gamma: 4 / 3, os: 1.25, closed: true }), 0.006],
        ['no_gravity', waveCase({ gamma: 4 / 3, os: 0.25, gravity: false, n: 128, closed: true }), 4e-4],
      ]),
  },
  {
    id: 'cosmo-wave-travel',
    name: 'Comoving coordinates: a traveling wave with pressure and gravity, gamma = 4/3',
    criterion: `${WAVE_SETUP}, but a traveling wave (the one mode exp(i psi), psi = kappa ln(a/a_i), kappa = 4.1) started at the a_i for which it makes exactly 3 periods by a = 1, against the closed form (gamma = 4/3, Omega_s = 4.19, self-gravity, 64^3): within 0.7% in Re and Im, so the phase to 0.02 rad and the amplitude (which falls to 31% of its start) to 0.1% of it`,
    run: (gpu) => {
      const os = 4.19;
      const og = Math.sqrt(1.5);
      const kappa = Math.sqrt(os * os - og * og - 1 / 16);
      const ai = Math.exp((-2 * Math.PI * 3) / kappa);
      const cosmo: Cosmology = { omegaM: 1, omegaL: 0, aStart: ai };
      // The one mode exp(i psi): A_u = -A_rho (kappa + i/4) / (Omega_s sqrt(a_i)).
      const f = -WAVE_A / (os * Math.sqrt(ai));
      return waveSuite(
        gpu,
        [['travel', waveCase({ cosmo, gamma: 4 / 3, os, aU: { re: f * kappa, im: f / 4 }, closed: true }), 0.007]],
        (m) => m.travel_phase_error < 0.02 && m.travel_amplitude_error < 1e-3,
      );
    },
  },
);
