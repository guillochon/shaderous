// Sinks, sources and tracers that move with the gas (PointMass.withGas, the particles'
// PF_WITH_GAS; docs/numerics.md section 27): each is carried as a parcel of the gas is, by every
// force the gas feels where it is, with no drag on whatever velocity of its own it has.
import type { Gpu } from '../gpu/device';
import type { Simulation } from '../sim';
import { all, type PointMass, type Problem } from '../problems/types';
import { OUTFLOW, PERIODIC, REFLECT } from '../problems/boundaries';
import { problemById } from '../presets/index';
import { runTo, withRun, type TestDef } from './tests';

/** A massless point mass at `pos` (relative to the box center), moving with the gas or not. */
const tracer = (pos: number[], withGas: boolean, over: Partial<PointMass> = {}): PointMass => ({
  gm: 1e-9, pos, vel: [0, 0, 0], massless: true, sinkRadius: 0, sinkRate: 0, soft: 0.01, ...(withGas ? { withGas: true } : {}), ...over,
});

/** A light particle far from the action, so that the run has a particle set for its tool tracers. */
const spare = (at: number) => () => ({ pos: new Float32Array([at, at, 0]), vel: new Float32Array(3), mass: 0 });

/** Two of a tool's tracers, let go at `pos` (each a position): with the gas, and as gravity takes it. Their slots. */
async function toolTracers(sim: Simulation, withGas: number[], plain: number[]): Promise<[number, number]> {
  const p = sim.particles!;
  const a = await p.addTool(withGas);
  const b = await p.addTool(plain);
  if (a < 0 || b < 0) throw new Error('no room for the tool tracers');
  p.setToolFixed(a, false, true);
  p.setToolFixed(b, false, false);
  return [a, b];
}

const where = async (sim: Simulation, slot: number) => (await sim.particles!.readSlot(slot))!.pos;
const dist = (a: number[], b: number[]) => Math.hypot(a[0] - b[0], a[1] - b[1], (a[2] ?? 0) - (b[2] ?? 0));

/**
 * The n = 1 polytrope (hydrostatic, self-gravity) with tracers at half its radius, released at
 * rest: a point mass and a tool tracer that move with the gas, a point mass that does not, and a
 * fixed one. How far each moved over about half an oscillation through the center, in cells.
 */
async function inStar(gpu: Gpu, n: number, amrLevels: number) {
  const star = problemById('polytrope');
  const x0 = 0.15;
  const problem: Problem = {
    ...star,
    symmetry: undefined,
    masses: (): PointMass[] => [tracer([-x0, 0, 0], true), tracer([0, -x0, 0], false), tracer([0, 0, -x0], true, { fixed: true })],
    particles: spare(0.45 * star.box),
  };
  return withRun(gpu, problem, n, { ndim: 3, amrLevels, tEnd: 0 }, async (sim) => {
    const dx = sim.cfg.problem.box / (n << amrLevels);
    const [a, b] = await toolTracers(sim, [0, x0, 0], [0, 0, x0]);
    const m0 = (await sim.diagnostics()).masses.map((m) => [...m.pos]);
    const half = Math.PI / Math.sqrt((4 * Math.PI) / 3);
    let carried = 0;
    let light = 0;
    let fixed = 0;
    for (let i = 1; i <= 4; i++) {
      await runTo(sim, (half * i) / 4);
      const ms = (await sim.diagnostics()).masses;
      carried = Math.max(carried, dist(ms[0].pos, m0[0]) / dx);
      fixed = Math.max(fixed, dist(ms[2].pos, m0[2]) / dx);
      light = Math.max(light, dist(await where(sim, a), [0, x0, 0]) / dx);
    }
    const ms = (await sim.diagnostics()).masses;
    return { carried, light, fixed, falls: dist(ms[1].pos, m0[1]) / dx, lightFalls: dist(await where(sim, b), [0, 0, x0]) / dx };
  });
}

/** The Gresho vortex (pressure balances the turning; no gravity), Mach 0.1 at its fastest. */
const gresho = (): Problem => {
  const gamma = 1.4;
  const p0 = 1 / (gamma * 0.01);
  return {
    id: 'gresho', label: 'Gresho vortex', blurb: '', eos: 'ideal', eosParams: { gamma },
    bcLo: all(PERIODIC), bcHi: all(PERIODIC), gravity: 'off', G: 1, box: 1, tEnd: 1, supports2d: true,
    init: () => (x, y) => {
      const r = Math.hypot(x, y);
      let u = 0;
      let p = p0 - 2 + 4 * Math.log(2);
      if (r < 0.2) {
        u = 5 * r;
        p = p0 + 12.5 * r * r;
      } else if (r < 0.4) {
        u = 2 - 5 * r;
        p = p0 + 12.5 * r * r + 4 * (1 - 5 * r - Math.log(0.2) + Math.log(r));
      }
      const c = r > 0 ? [-y / r, x / r] : [0, 0];
      return { rho: 1, vx: u * c[0], vy: u * c[1], vz: 0, p, s: 0 };
    },
    particles: spare(0.45),
  };
};

/**
 * A point mass and a tool tracer placed at r = 0.15 in the Gresho vortex at the gas's speed
 * (the mass placed at rest relative to the gas; the tracer let go with it), and a point mass at
 * the gas's speed that does not move with it (only the gas's pull acts on it). Over half a turn:
 * how far each strays from the circle, in cells, and how far behind the gas's turn the first is.
 */
async function inVortex(gpu: Gpu, n: number, amrLevels: number) {
  const r0 = 0.15;
  const turn = 5; // the vortex's rigid core turns at 5 radians per unit time
  const t = Math.PI / turn;
  const problem: Problem = {
    ...gresho(),
    masses: () => [tracer([r0, 0, 0], true, { relGas: true }), tracer([-r0, 0, 0], false, { vel: [0, -turn * r0, 0] })],
  };
  return withRun(gpu, problem, n, { ndim: 2, amrLevels, tEnd: 0 }, async (sim) => {
    const dx = 1 / (n << amrLevels);
    const [a] = await toolTracers(sim, [0, r0, 0], [0.4, 0.4, 0]);
    let circle = 0;
    let light = 0;
    for (let i = 1; i <= 4; i++) {
      await runTo(sim, (t * i) / 4);
      const ms = (await sim.diagnostics()).masses;
      circle = Math.max(circle, Math.abs(Math.hypot(ms[0].pos[0], ms[0].pos[1]) - r0) / dx);
      const p = await where(sim, a);
      light = Math.max(light, Math.abs(Math.hypot(p[0], p[1]) - r0) / dx);
    }
    const ms = (await sim.diagnostics()).masses;
    const angle = Math.atan2(ms[0].pos[1], ms[0].pos[0]);
    return {
      circle, light,
      // Half a turn takes it to the far side (angle pi).
      lag: Math.abs(Math.abs(angle) - Math.PI),
      plain: Math.abs(Math.hypot(ms[1].pos[0], ms[1].pos[1]) - r0) / dx,
    };
  });
}

/**
 * Sod's shock tube along x (2D, 128 x 128): a point mass and a tool tracer on the discontinuity,
 * with the gas (at rest there at the start). The contact moves at 0.92745 (gamma 1.4): at t =
 * 0.2 it is at x = 0.18549. How far each is from it, in cells, and the plain tracer's distance.
 */
async function onContact(gpu: Gpu, n: number, amrLevels: number) {
  const problem: Problem = {
    id: 'sod-x', label: 'Sod', blurb: '', eos: 'ideal', eosParams: { gamma: 1.4 },
    bcLo: [OUTFLOW, PERIODIC, PERIODIC], bcHi: [OUTFLOW, PERIODIC, PERIODIC], gravity: 'off', G: 1, box: 1, tEnd: 0.2, supports2d: true,
    init: () => (x) => (x < 0 ? { rho: 1, vx: 0, vy: 0, vz: 0, p: 1, s: 0 } : { rho: 0.125, vx: 0, vy: 0, vz: 0, p: 0.1, s: 0 }),
    masses: () => [tracer([0, 0.1, 0], true, { relGas: true })],
    particles: spare(0.45),
  };
  return withRun(gpu, problem, n, { ndim: 2, amrLevels, tEnd: 0 }, async (sim) => {
    const dx = 1 / (n << amrLevels);
    const [a, b] = await toolTracers(sim, [0, -0.1, 0], [0, 0.2, 0]);
    await runTo(sim, 0.2);
    const xc = 0.92745 * 0.2;
    const m = (await sim.diagnostics()).masses[0];
    return { mass: Math.abs(m.pos[0] - xc) / dx, light: Math.abs((await where(sim, a))[0] - xc) / dx, plain: Math.abs((await where(sim, b))[0] - xc) / dx };
  });
}

/**
 * A layer held up by its magnetic field (2D, 64 x 64): uniform density and pressure in a uniform
 * gravity g down y, with a field along x whose pressure falls with height, B^2 / 2 = B0^2 / 2 -
 * g y, so that its gradient holds the gas up. A point mass and a tool tracer that move with the
 * gas, released at rest at the center, stay there; a tool tracer that does not, falls (g t^2 / 2).
 */
async function magneticLayer(gpu: Gpu) {
  const g = 0.5;
  const b2 = (y: number) => 2 - 2 * g * y;
  const problem: Problem = {
    id: 'magnetic-layer', label: 'Magnetic layer', blurb: '', eos: 'ideal', eosParams: { gamma: 5 / 3 },
    bcLo: [PERIODIC, REFLECT, PERIODIC], bcHi: [PERIODIC, REFLECT, PERIODIC], gravity: 'off', G: 1, box: 1, tEnd: 1, supports2d: true,
    gext: () => [0, -g, 0],
    init: () => () => ({ rho: 1, vx: 0, vy: 0, vz: 0, p: 1, s: 0 }),
    mhd: { face: () => (axis, _x, y) => (axis === 0 ? Math.sqrt(b2(y)) : 0) },
    masses: () => [tracer([0, 0, 0], true)],
    particles: spare(0.45),
  };
  const n = 64;
  return withRun(gpu, problem, n, { ndim: 2, tEnd: 0 }, async (sim) => {
    const dx = 1 / n;
    const [a, b] = await toolTracers(sim, [0.1, 0, 0], [-0.1, 0, 0]);
    const t = 0.5;
    await runTo(sim, t);
    const m = (await sim.diagnostics()).masses[0];
    return {
      mass: dist(m.pos, [0, 0, 0]) / dx, light: dist(await where(sim, a), [0.1, 0, 0]) / dx,
      falls: dist(await where(sim, b), [-0.1, 0, 0]) / dx, freeFall: (0.5 * g * t * t) / dx,
    };
  });
}

export const WITH_GAS_TESTS: TestDef[] = [
  {
    id: 'with-gas-star',
    name: 'Move w/ gas: tracers in a hydrostatic star stay put; without it they fall (64^3, and blocks)',
    criterion:
      'In the n = 1 polytrope (self-gravity, at rest in its own balance), over about half an oscillation through its center: a massless point mass and a tool tracer that move with the gas, released at rest at half its radius, stay within 1.5 cells of where they started, on the uniform grid and on blocks with one level; a fixed one does not move at all; one that does not move with the gas falls more than 10 cells',
    async run(gpu) {
      const a = await inStar(gpu, 64, 0);
      const b = await inStar(gpu, 64, 1);
      const pass = [a, b].every((r) => r.carried < 1.5 && r.light < 1.5 && r.fixed === 0 && r.falls > 10 && r.lightFalls > 10);
      return {
        pass,
        metrics: {
          moved_mass_uniform: a.carried, moved_tracer_uniform: a.light, moved_fixed_uniform: a.fixed, fell_uniform: a.falls, fell_tracer_uniform: a.lightFalls,
          moved_mass_blocks: b.carried, moved_tracer_blocks: b.light, moved_fixed_blocks: b.fixed, fell_blocks: b.falls, fell_tracer_blocks: b.lightFalls,
        },
      };
    },
  },
  {
    id: 'with-gas-vortex',
    name: 'Move w/ gas: carried round a pressure-supported vortex at the gas’s speed (2D, and blocks)',
    criterion:
      'In the Gresho vortex (no gravity: pressure holds the gas on its circles), over half a turn of its core: a point mass placed at r = 0.15 at rest relative to the gas, and a tool tracer let go there, stay within 1.5 cells of the circle, and the mass is within 0.1 radians of half a turn round (the gas of the coarser grid turns a little slower), on a 128^2 grid and on blocks with one level over 64^2; a point mass launched at the gas’s speed that does not move with it leaves the circle (more than 10 cells off it): the pressure that holds the gas on it does not hold the mass',
    async run(gpu) {
      const a = await inVortex(gpu, 128, 0);
      const b = await inVortex(gpu, 64, 1);
      const pass = [a, b].every((r) => r.circle < 1.5 && r.light < 1.5 && r.lag < 0.1 && r.plain > 10);
      return {
        pass,
        metrics: {
          off_circle_uniform: a.circle, off_circle_tracer_uniform: a.light, lag_uniform: a.lag, plain_off_circle_uniform: a.plain,
          off_circle_blocks: b.circle, off_circle_tracer_blocks: b.light, lag_blocks: b.lag, plain_off_circle_blocks: b.plain,
        },
      };
    },
  },
  {
    id: 'with-gas-contact',
    name: 'Move w/ gas: tracers on Sod’s contact discontinuity go with it (2D, and blocks)',
    criterion:
      'Sod’s shock tube along x: a point mass and a tool tracer that move with the gas, on the discontinuity at the start, are within 2 cells of the exact contact at t = 0.2 (x = 0.18549), on a 128^2 grid and on blocks with one level; a tool tracer that does not move with the gas stays where it was (more than 20 cells behind)',
    async run(gpu) {
      const a = await onContact(gpu, 128, 0);
      const b = await onContact(gpu, 64, 1);
      const pass = [a, b].every((r) => r.mass < 2 && r.light < 2 && r.plain > 20);
      return { pass, metrics: { from_contact_uniform: a.mass, tracer_from_contact_uniform: a.light, plain_uniform: a.plain, from_contact_blocks: b.mass, tracer_from_contact_blocks: b.light, plain_blocks: b.plain } };
    },
  },
  {
    id: 'with-gas-magnetic',
    name: 'Move w/ gas: tracers in a layer held up by its magnetic field stay put (2D MHD)',
    criterion:
      'A layer of uniform gas in a uniform gravity held up by the pressure of its field along x (64^2, beta about 1): over t = 0.5 a point mass and a tool tracer that move with the gas, released at rest, stay within 1 cell of where they started; a tool tracer that does not move with the gas falls freely, within 10% of g t^2 / 2 (4 cells)',
    async run(gpu) {
      const r = await magneticLayer(gpu);
      return { pass: r.mass < 1 && r.light < 1 && Math.abs(r.falls / r.freeFall - 1) < 0.1, metrics: { moved_mass: r.mass, moved_tracer: r.light, fell: r.falls, free_fall: r.freeFall } };
    },
  },
];
