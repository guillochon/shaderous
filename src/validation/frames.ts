// Validation tests for the non-inertial frames and coordinate systems (docs/numerics.md section 22):
// the rotating frame (Part A) and mirror symmetry (Part B). Registered in tests.ts after the others.
import { all, OUTFLOW, PERIODIC, REFLECT, type Problem } from '../problems/types';
import { toRotating } from '../problems/rotating';
import { problemById } from '../presets/index';
import { domainLo } from '../domain';
import type { Sim } from '../sim';
import type { AmrSim } from '../amr/amr_sim';
import { withAmr, withSim, type TestDef } from './tests';
import { SYM_TESTS } from './symmetry';
import { COSMO_TESTS } from './cosmo';
import { SHEAR_TESTS } from './shear';
import { CYL_TESTS } from './cyl';
import { SPH_TESTS } from './sph';
import { SPH3D_TESTS } from './sph3d';
import { EXACT_TESTS } from './exact';
import { SR_TESTS } from './sr';
import { GR_TESTS } from './gr';
import { RELMHD_TESTS } from './relmhd';
import { NR_TESTS, STAR_TESTS } from './nr';

const gas = (over: Partial<Problem>): Problem => ({
  id: 'frame-test', label: 'Frame test', blurb: '', eos: 'ideal', eosParams: { gamma: 5 / 3 },
  bcLo: all(PERIODIC), bcHi: all(PERIODIC), gravity: 'off', G: 1, box: 1, tEnd: 1, supports2d: true,
  init: () => () => ({ rho: 1, vx: 0, vy: 0, vz: 0, p: 1, s: 0 }),
  ...over,
});

/** Angle from a to b, in (-pi, pi]. */
const turn = (a: number, b: number) => Math.atan2(Math.sin(b - a), Math.cos(b - a));

/** Uniform gas moving at v0 along x in a periodic box, in an f-plane turning at omega about z. */
const inertial = (omega: number, v0: number, field = 0): Problem =>
  gas({
    id: 'rot-inertial', tEnd: Math.PI / (4 * omega),
    rotation: () => ({ omega: [0, 0, omega], centrifugal: false }),
    init: () => () => ({ rho: 1, vx: v0, vy: 0, vz: 0, p: 1, s: 0 }),
    ...(field ? { mhd: { face: () => (axis: number) => (axis === 2 ? field : 0) } } : {}),
  });

/** Checks a run of `inertial` at its end time: the velocity's phase and the kinetic energy. */
async function inertialCheck(sim: Sim | AmrSim, omega: number, tag: string, m: Record<string, number | string>) {
  const d0 = await sim.diagnostics();
  await sim.runToEnd();
  const d1 = await sim.diagnostics();
  const want = -2 * omega * d1.t;
  const got = Math.atan2(d1.momentum[1], d1.momentum[0]);
  m[`${tag}_phase_error`] = Math.abs(turn(want, got));
  m[`${tag}_kinetic_drift`] = Math.abs(d1.eKin / d0.eKin - 1);
  m[`${tag}_t`] = d1.t;
  if (d1.magnetic && d0.magnetic) m[`${tag}_field_drift`] = Math.abs(d1.magnetic.eMag / d0.magnetic.eMag - 1);
}

/** Isothermal gas at rest in the frame turning at omega about z, held by the centrifugal force. */
const balanced = (omega: number): Problem =>
  gas({
    id: 'rot-balance', box: 2, tEnd: 2, bcLo: all(REFLECT), bcHi: all(REFLECT),
    rotation: () => ({ omega: [0, 0, omega] }),
    init: () => (x, y) => {
      const rho = Math.exp((omega * omega * (x * x + y * y)) / 2);
      return { rho, vx: 0, vy: 0, vz: 0, p: rho, s: 0 };
    },
  });

/** Center of the gas the passive scalar marks, from a uniform run's state. */
async function scalarCenter(sim: Sim): Promise<[number, number]> {
  const { u2 } = await sim.readState();
  const n = sim.cfg.n;
  const dx = sim.cfg.problem.box / n;
  const lo = domainLo(sim.cfg);
  let s = 0;
  let sx = 0;
  let sy = 0;
  for (let j = 0; j < n; j++)
    for (let i = 0; i < n; i++) {
      const w = u2[4 * (j * n + i) + 2];
      if (!(w > 1e-3)) continue;
      s += w;
      sx += w * ((i + 0.5) * dx + lo[0]);
      sy += w * ((j + 0.5) * dx + lo[1]);
    }
  return [sx / s, sy / s];
}

/**
 * The star's mass-weighted extent along the rotation axis (z) over that across it, from the
 * second moments of the gas denser than `cut`: 1 for a sphere, below 1 for a star flattened at
 * its poles. Its densest cell, and the fastest its gas denser than `inner` moves in the frame
 * (its thin surface layers, which the grid resolves least, are left out).
 */
function flattening(count: number, pos: (q: number) => [number, number, number], vol: (q: number) => number, u1: Float32Array, cut: number, inner: number) {
  let rr = 0;
  let zz = 0;
  let peak = 0;
  let speed = 0;
  for (let q = 0; q < count; q++) {
    const rho = u1[4 * q];
    peak = Math.max(peak, rho);
    if (!(rho > cut)) continue;
    const [x, y, z] = pos(q);
    const m = rho * vol(q);
    rr += m * (x * x + y * y);
    zz += m * z * z;
    if (rho > inner) speed = Math.max(speed, Math.hypot(u1[4 * q + 1], u1[4 * q + 2], u1[4 * q + 3]) / rho);
  }
  // <x^2> and <y^2> are each half of <x^2 + y^2>.
  return { ratio: Math.sqrt(zz / (0.5 * rr)), peak, speed };
}

export const FRAME_TESTS: TestDef[] = [
  {
    id: 'rot-off',
    name: 'Rotating frame: a frame that does not turn changes nothing',
    criterion: 'A Kelvin-Helmholtz layer (2D, 64^2) with a rotation of zero ends in the same bits as without one',
    async run(gpu) {
      const kh = gas({
        id: 'rot-off', tEnd: 0.2,
        init: () => (_x, y) => {
          const inside = Math.abs(y) < 0.25;
          return { rho: inside ? 2 : 1, vx: inside ? 0.5 : -0.5, vy: 0.01 * Math.sin(4 * Math.PI * _x), vz: 0, p: 2.5, s: inside ? 1 : 0 };
        },
      });
      const run = (p: Problem) =>
        withSim(gpu, p, 64, { ndim: 2 }, async (sim) => {
          await sim.runToEnd();
          return sim.readState();
        });
      const a = await run(kh);
      const b = await run({ ...kh, rotation: () => ({ omega: [0, 0, 0] }) });
      let differ = 0;
      for (let i = 0; i < a.u1.length; i++) if (a.u1[i] !== b.u1[i] || a.u2[i] !== b.u2[i]) differ++;
      return { pass: differ === 0, metrics: { values_differing: differ } };
    },
  },
  {
    id: 'rot-inertial',
    name: 'Rotating frame: uniform flow turns at twice the frame rate (Coriolis only)',
    criterion:
      'Uniform gas moving at 0.1 in a periodic 2D box, in an f-plane turning at Omega = 1: after an eighth of a period of the inertial oscillation the velocity has turned by -2 Omega t to within 1e-4 rad and its kinetic energy is unchanged to 1e-5, on the uniform grid and on blocks',
    async run(gpu) {
      const omega = 1;
      const p = inertial(omega, 0.1);
      const m: Record<string, number | string> = {};
      await withSim(gpu, p, 32, { ndim: 2 }, (sim) => inertialCheck(sim, omega, 'uniform', m));
      await withAmr(gpu, p, 32, { ndim: 2, amrLevels: 0 }, (sim) => inertialCheck(sim, omega, 'blocks', m));
      const pass = ['uniform', 'blocks'].every((t) => (m[`${t}_phase_error`] as number) < 1e-4 && (m[`${t}_kinetic_drift`] as number) < 1e-5);
      return { pass, metrics: m };
    },
  },
  {
    id: 'rot-balance',
    name: 'Rotating frame: isothermal gas held by the centrifugal force stays at rest',
    criterion:
      'Isothermal gas (2D, 64^2, Omega = 1, density rising as exp(Omega^2 R^2 / 2 c^2) to the corners of a reflecting box) after more than a sound crossing: the largest Mach number stays below 1e-4 with the well-balanced reconstruction, at least a hundred times smaller than without it, on the uniform grid and on blocks',
    async run(gpu) {
      const p = balanced(1);
      const mach = async (wellBalanced: boolean, blocks: boolean) => {
        const go = async (sim: Sim | AmrSim) => {
          await sim.runToEnd();
          return (await sim.diagnostics()).maxMach;
        };
        const over = { ndim: 2 as const, wellBalanced };
        return blocks ? withAmr(gpu, p, 64, { ...over, amrLevels: 0 }, go) : withSim(gpu, p, 64, over, go);
      };
      const m = {
        max_mach: await mach(true, false),
        max_mach_plain: await mach(false, false),
        max_mach_blocks: await mach(true, true),
        max_mach_plain_blocks: await mach(false, true),
      };
      const pass = m.max_mach < 1e-4 && m.max_mach_blocks < 1e-4 && m.max_mach < 0.01 * m.max_mach_plain && m.max_mach_blocks < 0.01 * m.max_mach_plain_blocks;
      return { pass, metrics: m };
    },
  },
  {
    id: 'rot-blob',
    name: 'Rotating frame: gas moving straight in the inertial frame',
    criterion:
      'A dense blob carried by gas that moves uniformly in the inertial frame (2D, 192^2, box 12, Omega = 1, Coriolis and centrifugal forces): after a quarter turn the blob is centered on R(-Omega t)(x0 + v0 t) to within half a cell',
    async run(gpu) {
      const omega = 1;
      const x0 = [1, 0, 0];
      const v0 = [0, 0.5, 0];
      const t = Math.PI / (2 * omega);
      const p = gas({
        id: 'rot-blob', box: 12, tEnd: t, bcLo: all(OUTFLOW), bcHi: all(OUTFLOW),
        rotation: () => ({ omega: [0, 0, omega] }),
        init: () => (x, y) => {
          const v = toRotating(v0, [x, y, 0], [0, 0, omega]);
          const inside = Math.hypot(x - x0[0], y - x0[1]) < 0.3;
          return { rho: inside ? 10 : 1, vx: v[0], vy: v[1], vz: 0, p: 1, s: inside ? 1 : 0 };
        },
      });
      return withSim(gpu, p, 192, { ndim: 2 }, async (sim) => {
        await sim.runToEnd();
        const d = await sim.diagnostics();
        const [cx, cy] = await scalarCenter(sim);
        // Where the blob is in the inertial frame, then turned back by the frame's angle.
        const xi = x0[0] + v0[0] * d.t;
        const yi = x0[1] + v0[1] * d.t;
        const a = -omega * d.t;
        const want = [Math.cos(a) * xi - Math.sin(a) * yi, Math.sin(a) * xi + Math.cos(a) * yi];
        const off = Math.hypot(cx - want[0], cy - want[1]);
        const half = (0.5 * p.box) / 192;
        return { pass: off < half, metrics: { offset: off, half_cell: half, x: cx, y: cy, x_expected: want[0], y_expected: want[1], t: d.t } };
      });
    },
  },
  {
    id: 'rot-mass-flux',
    name: 'Rotating frame: the Coriolis force goes with the mass that moves',
    criterion:
      'A dense disk moving at Mach 5 through thin gas (2D, 128^2 and 256^2 finest, box 4, Omega = 0.01, Coriolis and centrifugal forces): the y momentum the Coriolis force gives is -2 Omega times the change of the first moment of the mass along x, to within 2e-5 on the uniform grid and on blocks, and 6e-5 on two levels of refinement, with one timestep and with per-block ones. (With the force on each cell from its own momentum the two differed by 4e-4 to 9e-4, for the mass moves by the fluxes: gravity/frame_flux.wgsl.) The same agreement keeps the angular momentum of the gas in the inertial frame',
    async run(gpu) {
      const omega = 0.01;
      const p = gas({
        id: 'rot-mass-flux', box: 4, tEnd: 0.5, bcLo: all(OUTFLOW), bcHi: all(OUTFLOW),
        rotation: () => ({ omega: [0, 0, omega] }),
        init: () => (x, y) => {
          const inside = Math.hypot(x + 0.4, y) < 0.3;
          return { rho: inside ? 1 : 0.1, vx: inside ? 1 : 0, vy: 0, vz: 0, p: 0.02, s: 0 };
        },
      });
      // Sums over the gas: its y momentum and its first moment along x.
      const sums = async (sim: Sim | AmrSim) => {
        let py = 0;
        let mx = 0;
        if ('readLeaves' in sim) {
          const c = await sim.readLeaves();
          for (let q = 0; q < c.count; q++) {
            py += c.dx[q] ** 2 * c.u1[4 * q + 2];
            mx += c.dx[q] ** 2 * c.u1[4 * q] * c.x[q];
          }
        } else {
          const { u1 } = await sim.readState();
          const n = sim.cfg.n;
          const dx = sim.cfg.problem.box / n;
          const lo = domainLo(sim.cfg)[0];
          for (let q = 0; q < n * n; q++) {
            py += dx * dx * u1[4 * q + 2];
            mx += dx * dx * u1[4 * q] * (((q % n) + 0.5) * dx + lo);
          }
        }
        return { py, mx };
      };
      const m: Record<string, number> = {};
      const go = (tag: string) => async (sim: Sim | AmrSim) => {
        const a = await sums(sim);
        await sim.runToEnd();
        const b = await sums(sim);
        const want = -2 * omega * (b.mx - a.mx);
        m[`${tag}_error`] = (b.py - a.py) / want - 1;
      };
      await withSim(gpu, p, 128, { ndim: 2 }, go('uniform'));
      await withAmr(gpu, p, 128, { ndim: 2, amrLevels: 0 }, go('blocks'));
      await withAmr(gpu, p, 256, { ndim: 2, amrLevels: 2, timeBins: 0 }, go('refined'));
      await withAmr(gpu, p, 256, { ndim: 2, amrLevels: 2, timeBins: 3, timeBinsAlways: true }, go('refined_bins'));
      const under = (t: string, x: number) => Math.abs(m[`${t}_error`]) < x;
      return { pass: under('uniform', 2e-5) && under('blocks', 2e-5) && under('refined', 6e-5) && under('refined_bins', 6e-5), metrics: m };
    },
  },
  {
    id: 'rot-binary',
    name: 'Rotating frame: a binary at rest in its corotating frame',
    criterion:
      'Two equal point masses on a circular orbit of separation 1, in a 2D frame turning at the softened orbital rate (Coriolis and centrifugal): over two orbits the separation stays within 1e-3 of 1 and each mass stays within 0.01 of where it started, on the uniform grid and on blocks',
    async run(gpu) {
      const soft = 0.25;
      const omega = Math.pow(1 + soft * soft, -0.75);
      const p = gas({
        id: 'rot-binary', box: 4, tEnd: (4 * Math.PI) / omega, bcLo: all(OUTFLOW), bcHi: all(OUTFLOW),
        rotation: () => ({ omega: [0, 0, omega] }),
        init: () => () => ({ rho: 1e-6, vx: 0, vy: 0, vz: 0, p: 1e-6, s: 0 }),
        masses: () => [
          { gm: 0.5, pos: [-0.5, 0, 0], vel: [0, 0, 0], soft, sinkRadius: 0 },
          { gm: 0.5, pos: [0.5, 0, 0], vel: [0, 0, 0], soft, sinkRadius: 0 },
        ],
      });
      const orbit = async (sim: Sim | AmrSim) => {
        const d0 = await sim.diagnostics();
        const softUsed = d0.masses[0].soft;
        let sep = 0;
        let drift = 0;
        const tEnd = sim.cfg.tEnd;
        for (let i = 1; i <= 16; i++) {
          sim.cfg.tEnd = (tEnd * i) / 16;
          sim.writeParams();
          await sim.runToEnd();
          const d = await sim.diagnostics();
          const [a, b] = d.masses;
          sep = Math.max(sep, Math.abs(Math.hypot(a.pos[0] - b.pos[0], a.pos[1] - b.pos[1]) - 1));
          drift = Math.max(drift, ...[0, 1].map((k) => Math.hypot(d.masses[k].pos[0] - d0.masses[k].pos[0], d.masses[k].pos[1] - d0.masses[k].pos[1])));
        }
        return { ok: softUsed === soft && sep < 1e-3 && drift < 0.01, sep, drift, softUsed };
      };
      const u = await withSim(gpu, p, 64, { ndim: 2 }, orbit);
      const b = await withAmr(gpu, p, 64, { ndim: 2, amrLevels: 0 }, orbit);
      return {
        pass: u.ok && b.ok,
        metrics: { separation_max_deviation: u.sep, position_drift: u.drift, blocks_separation_max_deviation: b.sep, blocks_position_drift: b.drift, softening: u.softUsed, omega },
      };
    },
  },
  {
    id: 'rot-follow',
    name: 'Rotating frame that follows a binary: it catches up with the orbit',
    criterion:
      'Two equal point masses on a circular orbit of separation 1, in a 2D frame started turning 10% slower than the orbit and set to follow it (Problem.rotation track): the line of centers comes back to where it started, critically damped (over the second of two orbits within 2 degrees, the tail of a 10% start; at the end within 0.3 degree), the frame turns at the orbit\'s rate to within 0.5%, and the separation stays within 2e-3 of 1 (the Euler force leaves the orbit as it was), on the uniform grid and on blocks',
    async run(gpu) {
      const soft = 0.25;
      const omega = Math.pow(1 + soft * soft, -0.75);
      const slow = 0.9 * omega;
      // On the circular orbit, as the slow frame sees it: turning at the difference.
      const v = 0.5 * (omega - slow);
      const p = gas({
        id: 'rot-follow', box: 4, tEnd: (4 * Math.PI) / omega, bcLo: all(OUTFLOW), bcHi: all(OUTFLOW),
        rotation: () => ({ omega: [0, 0, slow], track: { rhoMin: 3e38 } }),
        init: () => () => ({ rho: 1e-6, vx: 0, vy: 0, vz: 0, p: 1e-6, s: 0 }),
        masses: () => [
          { gm: 0.5, pos: [-0.5, 0, 0], vel: [0, -v, 0], soft, sinkRadius: 0 },
          { gm: 0.5, pos: [0.5, 0, 0], vel: [0, v, 0], soft, sinkRadius: 0 },
        ],
      });
      const follow = async (sim: Sim | AmrSim) => {
        let sep = 0;
        let angle = 0;
        let last = 0;
        let rate = 1;
        const tEnd = sim.cfg.tEnd;
        for (let i = 1; i <= 16; i++) {
          sim.cfg.tEnd = (tEnd * i) / 16;
          sim.writeParams();
          await sim.runToEnd();
          const d = await sim.diagnostics();
          const [a, b] = d.masses;
          sep = Math.max(sep, Math.abs(Math.hypot(a.pos[0] - b.pos[0], a.pos[1] - b.pos[1]) - 1));
          last = Math.abs(Math.atan2(b.pos[1] - a.pos[1], b.pos[0] - a.pos[0])) * (180 / Math.PI);
          if (i > 8) angle = Math.max(angle, last);
          rate = (d.frame?.omega ?? 0) / omega;
        }
        return { ok: sep < 2e-3 && angle < 2 && last < 0.3 && Math.abs(rate - 1) < 5e-3, sep, angle, last, rate };
      };
      const u = await withSim(gpu, p, 64, { ndim: 2 }, follow);
      const b = await withAmr(gpu, p, 64, { ndim: 2, amrLevels: 0 }, follow);
      return {
        pass: u.ok && b.ok,
        metrics: { separation_max_deviation: u.sep, angle_max_deg: u.angle, angle_end_deg: u.last, frame_rate_over_orbit: u.rate, blocks_separation_max_deviation: b.sep, blocks_angle_max_deg: b.angle, blocks_angle_end_deg: b.last, blocks_frame_rate_over_orbit: b.rate },
      };
    },
  },
  {
    id: 'rot-mhd',
    name: 'Rotating frame: a uniform field along Omega with uniform flow (MHD)',
    criterion:
      'As rot-inertial with a uniform field of 0.5 along the rotation axis: the velocity turns by -2 Omega t to within 1e-4 rad, the kinetic energy keeps to 1e-5 and the magnetic energy to 1e-6, on the uniform grid and on blocks',
    async run(gpu) {
      const omega = 1;
      const p = inertial(omega, 0.1, 0.5);
      const m: Record<string, number | string> = {};
      await withSim(gpu, p, 32, { ndim: 2 }, (sim) => inertialCheck(sim, omega, 'uniform', m));
      await withAmr(gpu, p, 32, { ndim: 2, amrLevels: 0 }, (sim) => inertialCheck(sim, omega, 'blocks', m));
      const pass = ['uniform', 'blocks'].every(
        (t) => (m[`${t}_phase_error`] as number) < 1e-4 && (m[`${t}_kinetic_drift`] as number) < 1e-5 && (m[`${t}_field_drift`] as number) < 1e-6,
      );
      return { pass, metrics: m };
    },
  },
  {
    id: 'rot-star',
    name: 'Rotating frame: a rigidly rotating polytrope at rest in the frame',
    criterion:
      'The rotating polytrope preset (n = 1, Omega = 0.4 about z), settled in the frame with the centrifugal potential on the uniform grid (128^3, on the CPU) and on blocks (128^3 finest, one level, on the GPU): it starts flattened (axis ratio below 0.92, the two settlings alike to 1e-3), and over 4 dynamical times its central density stays within 2% and its axis ratio within 0.005 of where they started, its gas denser than a tenth of the center slower than 0.01 in the frame (a thirtieth of its central sound speed); the same star settled without the spin changes its axis ratio at least ten times as much',
    async run(gpu) {
      const p = problemById('polytrope-rotating');
      const cut = 0.01;
      const inner = 0.1;
      const watch = async (sim: Sim | AmrSim) => {
        const shape = async () => {
          if ('readLeaves' in sim) {
            const c = await sim.readLeaves();
            return flattening(c.count, (q) => [c.x[q], c.y[q], c.z[q]], (q) => c.dx[q] ** 3, c.u1, cut, inner);
          }
          const { u1 } = await sim.readState();
          const n = sim.cfg.n;
          const dx = sim.cfg.problem.box / n;
          const lo = domainLo(sim.cfg);
          const at = (i: number, a: number) => (i + 0.5) * dx + lo[a];
          return flattening(u1.length / 4, (q) => [at(q % n, 0), at(Math.floor(q / n) % n, 1), at(Math.floor(q / (n * n)), 2)], () => dx ** 3, u1, cut, inner);
        };
        const s0 = await shape();
        let rhoDev = 0;
        let ratioDev = 0;
        let speed = 0;
        for (let t = 1; t <= 4; t++) {
          sim.cfg.tEnd = t;
          sim.writeParams();
          await sim.runToEnd();
          const s = await shape();
          rhoDev = Math.max(rhoDev, Math.abs(s.peak / s0.peak - 1));
          ratioDev = Math.max(ratioDev, Math.abs(s.ratio - s0.ratio));
          speed = Math.max(speed, s.speed);
        }
        return { ratio: s0.ratio, rhoDev, ratioDev, speed, ok: s0.ratio < 0.92 && rhoDev < 0.02 && ratioDev < 0.005 && speed < 0.01 };
      };
      // At 64^3 the equator's surface layers stir up to most of their sound speed within a
      // few dynamical times; at 128^3 they stay as still as a star that does not spin.
      const u = await withSim(gpu, p, 128, { tEnd: 0 }, watch);
      const b = await withAmr(gpu, p, 128, { tEnd: 0, amrLevels: 1 }, watch);
      // The same star in the same frame, settled as if it did not spin (a settling that names its
      // own Omega keeps it: problems/settle.ts, inFrame).
      const spinless: Problem = { ...p, settle: (params, eos) => ({ ...p.settle!(params, eos), omega: [0, 0, 0] }) };
      const c = await withSim(gpu, spinless, 128, { tEnd: 0 }, watch);
      const agree = Math.abs(u.ratio - b.ratio);
      return {
        pass: u.ok && b.ok && agree < 1e-3 && c.ratioDev > 10 * Math.max(u.ratioDev, b.ratioDev),
        metrics: {
          axis_ratio: u.ratio, central_density_deviation: u.rhoDev, axis_ratio_deviation: u.ratioDev, max_speed: u.speed,
          blocks_axis_ratio: b.ratio, blocks_central_density_deviation: b.rhoDev, blocks_axis_ratio_deviation: b.ratioDev, blocks_max_speed: b.speed,
          cpu_gpu_axis_ratio_difference: agree,
          spinless_axis_ratio: c.ratio, spinless_central_density_deviation: c.rhoDev, spinless_axis_ratio_deviation: c.ratioDev, spinless_max_speed: c.speed,
        },
      };
    },
  },
  ...SYM_TESTS,
  ...COSMO_TESTS,
  ...SHEAR_TESTS,
  ...CYL_TESTS,
  ...SPH_TESTS,
  ...SPH3D_TESTS,
  ...EXACT_TESTS,
  ...SR_TESTS,
  ...GR_TESTS,
  ...RELMHD_TESTS,
  ...NR_TESTS,
  ...STAR_TESTS,
];
