// Validation tests of the ANEOS materials (eos/aneos.wgsl, eos/aneos.ts; plans/aneos-eos.md).
// Registered in tests.ts after the others.
import { assemble } from '../gpu/shaders';
import { bindGroup, computePipeline } from '../gpu/device';
import { configFor, PARAM_BYTES, Sim } from '../sim';
import { AmrSim } from '../amr/amr_sim';
import { preset, problemById } from '../presets/index';
import { impactDebris } from '../debris/impact';
import { ANEOS_MATERIALS, aneosFromT, aneosHugoniotAtUp, loadAneos, prepareAneos, type AneosMaterial } from '../eos/aneos';
import { all, OUTFLOW, PERIODIC, REFLECT, type Problem } from '../problems/types';
import { aneosKeyOf, defaultEosParams, EOS_MODULES, eosConstants1, eosConstants2, makeEos, physicalEosParams } from '../eos/eos';
import { compSlot } from '../species/mixture';
import { densityAt, PLANET_UNITS } from '../problems/planet';
import { unitOf } from '../units/units';
import { compileSetup } from '../setup/compile';
import { withRun, type TestDef } from './tests';
import type { Gpu } from '../gpu/device';

export const ANEOS_TESTS: TestDef[] = [
  {
    id: 'aneos-eos',
    name: 'ANEOS materials on the GPU',
    criterion:
      'Rock, iron alloy, water and forsterite, and rock mixed with iron at mass fractions 0.1 to 0.9: over densities 1e-4 to 30 g/cm^3 and temperatures 200 K to 1e5 K, the energy from the pressure and the pressure back from that energy agree with the float64 mirror, the round trip to 1e-3 at the 99th percentile and the energy and the sound speed to 1e-2, and the specific entropy of the view to 1e-2 (of itself plus 1 kJ/(kg K)) and its vapor fraction to 0.05 (single precision holds ln e and asinh p to about 2e-6, and the slopes of the table to about 1e-3)',
    async run(gpu) {
      const d = gpu.device;
      const metrics: Record<string, number> = {};
      let pass = true;
      const base = { ...defaultEosParams(), ...physicalEosParams(PLANET_UNITS) };
      const cases = [
        ...ANEOS_MATERIALS.map((m, i) => ({ label: m, aneosA: i, aneosB: -1, xs: [0] })),
        { label: 'pyrolite_fe85si15', aneosA: 0, aneosB: 1, xs: [0, 0.1, 0.25, 0.4, 0.75, 0.9, 1] },
      ];
      const rel = (a: number, b: number) => Math.abs(a - b) / Math.abs(b);
      const q = (a: number[], f: number) => a.slice().sort((x, y) => x - y)[Math.floor(f * (a.length - 1))];
      for (const c of cases) {
        const ep = { ...base, aneosA: c.aneosA, aneosB: c.aneosB };
        await prepareAneos(d, aneosKeyOf(ep));
        const pair = c.aneosB >= 0;
        // (rho, T) on a grid, as code density and the pressure the mirror gives there.
        const rows: number[][] = [];
        for (const xb of c.xs) {
          const eos = makeEos('aneos', ep, pair ? [1, xb, 0, 1] : undefined);
          for (let i = 0; i < 24; i++)
            for (let j = 0; j < 16; j++) {
              const rho = Math.fround((10 ** (-4 + (5.48 * i) / 23)) / ep.helmRho);
              const T = (200 * 10 ** ((2.7 * j) / 15)) / ep.helmT;
              const p = Math.fround(eos.pressure(rho, eos.eintFromT(rho, T)));
              // Where the pressure tells the temperature: not the cold end of the vapor dome.
              if (p * ep.helmRho * ep.helmE > 1e6) rows.push([rho, p, xb]);
            }
        }
        const inData = new Float32Array(rows.length * 4);
        rows.forEach((r, i) => inData.set(r, i * 4));
        const mk = (usage: number) => d.createBuffer({ size: inData.byteLength, usage });
        const inBuf = mk(GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST);
        const outBuf = mk(GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_SRC);
        const readBuf = mk(GPUBufferUsage.COPY_DST | GPUBufferUsage.MAP_READ);
        const params = d.createBuffer({ size: PARAM_BYTES, usage: GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST });
        d.queue.writeBuffer(inBuf, 0, inData);
        const pb = new Float32Array(PARAM_BYTES / 4);
        pb.set(eosConstants1('aneos', ep), 8);
        pb.set(eosConstants2('aneos', ep), 64);
        d.queue.writeBuffer(params, 0, pb);
        const slots: Record<string, string> = { eos: EOS_MODULES.aneos };
        if (pair) slots.comp = compSlot([[1, 0, 0, 1.5], [1, 1, 0, 1.5]], 1);
        const pipe = await computePipeline(d, assemble('eos/eos_test.wgsl', slots), `eos test aneos ${c.label}`);
        const enc = d.createCommandEncoder();
        const cp = enc.beginComputePass();
        cp.setPipeline(pipe);
        cp.setBindGroup(0, bindGroup(d, pipe, { 0: params, 1: inBuf, 2: outBuf }));
        cp.dispatchWorkgroups(Math.ceil(rows.length / 64));
        cp.end();
        enc.copyBufferToBuffer(outBuf, 0, readBuf, 0, inData.byteLength);
        d.queue.submit([enc.finish()]);
        await readBuf.mapAsync(GPUMapMode.READ);
        const out = new Float32Array(readBuf.getMappedRange().slice(0));
        readBuf.unmap();
        // The view's entropy and vapor fraction at those states' energies.
        const diagIn = new Float32Array(rows.length * 4);
        rows.forEach(([rho, , xb], i) => diagIn.set([rho, out[i * 4], xb, 0], i * 4));
        d.queue.writeBuffer(inBuf, 0, diagIn);
        const dpipe = await computePipeline(d, assemble('eos/eos_diag_test.wgsl', slots), `eos diag test aneos ${c.label}`);
        const enc2 = d.createCommandEncoder();
        const cp2 = enc2.beginComputePass();
        cp2.setPipeline(dpipe);
        cp2.setBindGroup(0, bindGroup(d, dpipe, { 0: params, 1: inBuf, 2: outBuf }));
        cp2.dispatchWorkgroups(Math.ceil(rows.length / 64));
        cp2.end();
        enc2.copyBufferToBuffer(outBuf, 0, readBuf, 0, diagIn.byteLength);
        d.queue.submit([enc2.finish()]);
        await readBuf.mapAsync(GPUMapMode.READ);
        const dout = new Float32Array(readBuf.getMappedRange().slice(0));
        readBuf.unmap();
        for (const b of [inBuf, outBuf, readBuf, params]) b.destroy();
        const dS: number[] = [];
        const dV: number[] = [];
        rows.forEach(([rho, , xb], i) => {
          const eos = makeEos('aneos', ep, pair ? [1, xb, 0, 1] : undefined);
          const m = eos.diagnostics!(rho, out[i * 4]);
          // Against the entropy plus a scale, 1 kJ/(kg K): its zero is arbitrary and it crosses it near the cold end.
          dS.push(Math.abs(dout[i * 4] - m.entropy) / (Math.abs(m.entropy) + 1e3));
          dV.push(Math.abs(dout[i * 4 + 1] - m.vapor));
        });
        const round: number[] = [];
        const de: number[] = [];
        const dc: number[] = [];
        rows.forEach(([rho, p, xb], i) => {
          const eos = makeEos('aneos', ep, pair ? [1, xb, 0, 1] : undefined);
          const [eint, pBack, cs] = out.subarray(i * 4, i * 4 + 3);
          round.push(rel(pBack, p));
          de.push(rel(eint, eos.eintFromP(rho, p)));
          dc.push(rel(cs, eos.soundSpeed(rho, p)));
        });
        metrics[`${c.label}_points`] = rows.length;
        metrics[`${c.label}_roundtrip_p99`] = q(round, 0.99);
        metrics[`${c.label}_eint_p99`] = q(de, 0.99);
        metrics[`${c.label}_cs_p99`] = q(dc, 0.99);
        metrics[`${c.label}_roundtrip_max`] = Math.max(...round);
        metrics[`${c.label}_entropy_p99`] = q(dS, 0.99);
        metrics[`${c.label}_vapor_p99`] = q(dV, 0.99);
        pass &&= Number.isFinite(Math.max(...round, ...de, ...dc, ...dS, ...dV)) && q(round, 0.99) < 1e-3 && q(de, 0.99) < 1e-2 && q(dc, 0.99) < 1e-2 && q(dS, 0.99) < 1e-2 && q(dV, 0.99) < 5e-2;
      }
      return { pass, metrics };
    },
  },
  {
    id: 'planet-rest',
    name: 'A planet at rest (iron-alloy core under a rock mantle, ANEOS)',
    criterion:
      'An Earth-mass planet with a 30% Fe85Si15 core under pyrolite, started on its integrated structure (not settled) at 16 cells to the radius, keeps its central density within 8% over four dynamical times (t <= 4), with its mass on the grid within 1% of an Earth mass and conserved to 1e-4, and total energy conserved to 1e-3',
    async run(gpu) {
      const sim = await Sim.create(gpu, configFor({ ...problemById('planet'), settle: undefined, startDamping: { rate: 0, time: 0 } }, 64, { tEnd: 0 }));
      try {
        const d0 = await sim.diagnostics();
        const rho0 = d0.ranges[0][1];
        let worst = 0;
        let last = d0;
        let steps = 0;
        for (let t = 0.5; t <= 4.01; t += 0.5) {
          sim.cfg.tEnd = t;
          sim.writeParams();
          steps = await sim.runToEnd();
          last = await sim.diagnostics();
          worst = Math.max(worst, Math.abs(last.ranges[0][1] - rho0) / rho0);
        }
        const drift = Math.abs(last.eTot - d0.eTot) / Math.abs(d0.eTot);
        const dm = Math.abs(last.mass - d0.mass) / d0.mass;
        const pass = worst < 0.08 && drift < 1e-3 && dm < 1e-4 && Math.abs(d0.mass - 1) < 0.01;
        // Code density is Earth masses per Earth radius cubed: 23.09 g/cm^3.
        return { pass, metrics: { mass: d0.mass, central_density_gcc: rho0 * 23.09, max_deviation: worst, energy_drift: drift, mass_drift: dm, kinetic_over_total: last.eKin / Math.abs(last.eTot), steps } };
      } finally {
        sim.destroy();
      }
    },
  },
  {
    id: 'planet-settled',
    name: 'A settled planet against one on its integrated structure (ANEOS)',
    criterion:
      'The planet preset at 16 cells to the radius, with no impactor, over four dynamical times (t <= 4), as it is shipped (settled in the grid’s own potential before the run, its layers along one pressure: problems/settle.ts; and with the start-up damping that takes out what the surface layer does as it settles on the grid) against the same planet on its integrated structure alone: its central density moves by under 40% as much, with its mass within 1% of an Earth mass',
    async run(gpu) {
      const base = problemById('planet');
      const none = { rate: 0, time: 0 };
      const one = async (tag: string, problem: typeof base) => {
        const sim = await Sim.create(gpu, configFor(problem, 64, { tEnd: 0 }));
        try {
          await sim.settled;
          const rounds = sim.settleLog.length;
          // The radius of a sphere of the planet's gas denser than 1 g/cm^3 (0.0433 code), from its volume.
          const radius = async () => {
            const { u1 } = await sim.readState();
            let v = 0;
            for (let o = 0; o < u1.length; o += 4) if (u1[o] > 0.0433) v += sim.dx ** 3;
            return Math.cbrt((3 * v) / (4 * Math.PI));
          };
          const d0 = await sim.diagnostics();
          const rho0 = d0.ranges[0][1];
          const r0 = await radius();
          let worst = 0;
          let worstR = 0;
          let last = d0;
          for (let t = 0.5; t <= 4.01; t += 0.5) {
            sim.cfg.tEnd = t;
            sim.writeParams();
            await sim.runToEnd();
            last = await sim.diagnostics();
            worst = Math.max(worst, Math.abs(last.ranges[0][1] - rho0) / rho0);
            worstR = Math.max(worstR, Math.abs((await radius()) - r0) / r0);
          }
          return { [`${tag}_settle_rounds`]: rounds, [`${tag}_central_density_gcc`]: rho0 * 23.09, [`${tag}_central_density_change`]: worst, [`${tag}_radius_change`]: worstR, [`${tag}_kinetic_over_total`]: last.eKin / Math.abs(last.eTot), [`${tag}_mass`]: d0.mass };
        } finally {
          sim.destroy();
        }
      };
      const raw = await one('integrated', { ...base, settle: undefined, startDamping: none });
      const settled = await one('settled', { ...base, startDamping: none });
      const shipped = await one('shipped', base);
      const metrics = { ...raw, ...settled, ...shipped };
      const pass =
        metrics.shipped_settle_rounds > 0 && metrics.integrated_settle_rounds === 0 &&
        metrics.shipped_central_density_change < 0.4 * metrics.integrated_central_density_change &&
        Math.abs(metrics.shipped_mass - 1) < 0.01;
      return { pass, metrics };
    },
  },
  {
    id: 'planet-jeans-floor',
    name: 'A planet at rest under the Jeans floor (ANEOS)',
    criterion:
      'The planet of planet-rest with the Jeans pressure floor on (8 cells to the Jeans length), to t = 1: every value finite, its mass conserved to 1e-3 (the floor’s pressure pushes the near-vacuum about the planet onto the density floor, which adds mass: measured 6e-4) and its central density within 8%. Before the fix the energy was NaN and the mass off by 19%. (The floor’s heat follows the gas’s own adiabat, e ~ rho^k with k = cs^2 rho / p; near the surface of condensed matter p is near zero or negative and k huge, and e went to infinity within a step: random test seed 32092. The adiabat now applies only where k is a gas’s, 0 < k < 10)',
    async run(gpu) {
      const sim = await Sim.create(gpu, configFor(problemById('planet'), 64, { tEnd: 1, jeansFloor: true, jeansCells: 8 }));
      try {
        const d0 = await sim.diagnostics();
        const rho0 = d0.ranges[0][1];
        const steps = await sim.runToEnd();
        const d = await sim.diagnostics();
        const dm = Math.abs(d.mass - d0.mass) / d0.mass;
        const dev = Math.abs(d.ranges[0][1] - rho0) / rho0;
        const pass = Number.isFinite(d.eTot) && Number.isFinite(d.mass) && dm < 1e-3 && dev < 0.08;
        return { pass, metrics: { mass_drift: dm, central_density_deviation: dev, energy: d.eTot, floored: d.floored, steps } };
      } finally {
        sim.destroy();
      }
    },
  },
  {
    id: 'giant-impact',
    name: 'The moon-forming impact, to two hours after contact (adaptive mesh, two materials)',
    criterion:
      'Theia (0.12 Earth masses) strikes the proto-Earth (0.9) at 45 degrees and the speed of its fall, both with 30% Fe85Si15 cores under pyrolite, on two levels at 8 finest cells to an Earth radius; at t = 12 (two hours after contact) mass is conserved to 1e-3 and total energy to 1%, and the Kepler sorting of the gas (debris/impact.ts) gives a planet of 0.93 to 1.01 Earth masses with the iron share it started with (0.28 to 0.32), a disk of 0.005 to 0.08 Earth masses that is mostly Theia’s (over half), and under 0.02 escaping',
    async run(gpu) {
      const sim = await AmrSim.create(gpu, configFor(problemById('moon-forming-impact'), 128, { amrLevels: 1, tEnd: 0 }));
      try {
        const d0 = await sim.diagnostics();
        sim.cfg.tEnd = 12;
        sim.writeParams();
        const steps = await sim.runToEnd();
        const d = await sim.diagnostics();
        const c = await sim.readLeaves();
        const X = await sim.readLeafSpecies();
        const iron = new Float32Array(c.count);
        const theia = new Float32Array(c.count);
        let peak = 0;
        for (let q = 0; q < c.count; q++) {
          const rho = c.u1[4 * q];
          peak = Math.max(peak, rho);
          iron[q] = X[1][q] / Math.max(X[0][q] + X[1][q], 1e-30);
          // The dye is 1 in the Earth and 0.5 in Theia.
          theia[q] = Math.min(1, Math.max(0, 2 * (1 - c.u2[4 * q + 2] / rho)));
        }
        const r = impactDebris(c, sim.cfg.G, 5.513 / 23.09, [iron, theia], 1e-7 * peak);
        const drift = Math.abs(d.eTot - d0.eTot) / Math.abs(d0.eTot);
        const dm = Math.abs(d.mass - d0.mass) / d0.mass;
        const metrics = {
          steps, energy_drift: drift, mass_drift: dm, planet: r.planet, disk: r.disk, escaping: r.escaping, moon_lunar_masses: r.moon / 0.0123,
          disk_iron: r.shares[1][0], disk_from_theia: r.shares[1][1], planet_iron: r.shares[0][0],
        };
        const pass = Number.isFinite(d.eTot) && dm < 1e-3 && drift < 1e-2 && r.planet > 0.93 && r.planet < 1.01 && r.shares[0][0] > 0.28 && r.shares[0][0] < 0.32 && r.disk > 0.005 && r.disk < 0.08 && r.shares[1][1] > 0.5 && r.escaping < 0.02;
        return { pass, metrics };
      } finally {
        sim.destroy();
      }
    },
  },
  {
    id: 'aneos-sliding-interface',
    name: 'Rock in water carried across the grid at one pressure (ANEOS, 2D)',
    criterion:
      'A disc of pyrolite in water (radius a quarter of the box, 64^2), both at 0.28 GPa and 156 K (the icy world’s core edge), carried once across the periodic box at (0.3, 0.15) Earth radii per code time (2.6 km/s, a third of the sound speed of rock): the pressure stays within 5% of the range it started in and the speed off the carrying velocity under 1% of the sound speed of water, as an interface moving at uniform pressure and velocity should keep them uniform. At rest, the pressure stays within 1e-3 of its starting range and speeds under 1e-4 of the sound speed of water. (Barely compressed rock has a bulk modulus some 300 times this pressure, so a mixed cell whose density and composition disagree by 0.3% reads a pressure off by its whole size. Before the fix it was written for (plans/aneos-mixed-cells.md), carried across, the pressure ranged from 0.21 to 11.9 of its own, with speeds a quarter of water’s sound speed; with it, both cases hold the pressure to 5e-5)',
    run: (gpu) => slidingDisc(gpu, false, [0]),
  },
  {
    id: 'aneos-sliding-interface-mhd',
    name: 'Rock in water carried across the grid at one pressure, magnetized (ANEOS, MHD, 2D)',
    criterion:
      'As aneos-sliding-interface, in a uniform magnetic field oblique to the motion and out of the plane (along (0.8, 0.5, 0.33), B^2 = p0: plasma beta 2), on the uniform grid and on blocks (one level above a 32^2 coarsest): carried across, the pressure stays within 5% of its starting range and the speed off the carrying velocity under 1% of the sound speed of water; at rest, the pressure within 1e-3 and speeds under 1e-4 of it. (Before the MHD passes had what the hydro has for two materials, docs/numerics.md section 12 (first order at a jump in composition, the species moved by the same rule, the new state read with the composition the step leaves), carried across, the pressure ranged from 5e-11 to 4.4 times its own on the uniform grid and to 6.5 on blocks, with speeds 7% and 9% of water’s sound speed; with them, 9.6e-5 and 1.7e-4. At rest it holds to 1.2e-4 with or without them, with any field strength: rounding of the internal energy)',
    run: (gpu) => slidingDisc(gpu, true, [0, 1]),
  },
  {
    id: 'aneos-moving-rock',
    name: 'A Pluto of cold rock carried across the grid (ANEOS, 3D)',
    criterion:
      'The icy world made of rock alone (150 K surface, Pluto’s mass, 128^3 in a box of 8 units, no start-up damping), moving at (0.9, 0.45, 0) code units (800 m/s, about its escape speed): by t = 1.5 its internal energy has grown by under 1% of the bulk motion’s kinetic energy, as a body that only translates should. (It gained 19% while the tenuous-gas limits rebuilt the total energy from the stored internal energy, which ANEOS holds at rock’s cold curve below its zero-pressure density, above the planets’ cap: hydro/fluff.wgsl tamed_total. plans/aneos-mixed-cells.md, "Carried across the grid")',
    async run(gpu) {
      const spec = JSON.parse(JSON.stringify(preset('icy-world').spec));
      spec.domain.box = 8;
      spec.physics = { ...(spec.physics ?? {}), startDamping: { rate: 0, time: 0 } };
      Object.assign(spec.parts[0], { material: 'pyrolite', coreMaterial: 'pyrolite', pos: [-1.8, -0.9, 0], vel: [0.9, 0.45, 0] });
      const c = compileSetup(spec);
      const sim = await Sim.create(gpu, configFor(c.problem, 128, { ndim: 3, tEnd: 1.5, ...c.overrides, amrLevels: 0 }));
      try {
        const d0 = await sim.diagnostics();
        const steps = await sim.runToEnd();
        const d = await sim.diagnostics();
        const gain = (d.eInt - d0.eInt) / d0.eKin;
        const metrics = {
          eint_gain_over_ekin0: gain,
          etot_gain_over_ekin0: (d.eTot - d0.eTot) / d0.eKin,
          ekin_gain_over_ekin0: (d.eKin - d0.eKin) / d0.eKin,
          egrav_gain_over_ekin0: (d.eGrav - d0.eGrav) / d0.eKin,
          mass_drift: Math.abs(d.mass - d0.mass) / d0.mass,
          steps,
        };
        return { pass: Number.isFinite(d.eTot) && gain < 0.01, metrics };
      } finally {
        sim.destroy();
      }
    },
  },
  {
    id: 'aneos-hugoniot',
    name: 'Rock and water shocked against a wall (ANEOS, 1D)',
    criterion:
      'Pyrolite (3.35 g/cm^3) driven at 2 and 6 km/s, and liquid water (1 g/cm^3) at 2 km/s, all from 298 K, into a reflecting wall, 512 cells: the shocked gas at rest against the wall has the density of the table’s principal Hugoniot for that particle speed (aneosHugoniotAtUp, src/eos/aneos.ts) to 1%, its pressure to 2% and speeds under 2% of the particle speed, and the shock has run out from the wall at us - up to 2% (the cells by the wall, which the reflection heats, are left out). The table’s Hugoniot is tested against ANEOS’s own and against the laboratory in tests/unit/aneos_hugoniot.test.ts',
    run: (gpu) => hugoniotPiston(gpu),
  },
];

/**
 * The sliding interface (aneos-sliding-interface): a disc of pyrolite in water at one pressure and
 * temperature, at rest and carried once across a periodic 64^2 box, on the uniform grid
 * (amrLevels 0) or on blocks (1); with `mhd`, in a uniform field of plasma beta 2.
 */
async function slidingDisc(gpu: Gpu, mhd: boolean, levels: number[]): Promise<{ pass: boolean; metrics: Record<string, number> }> {
  const p0 = 2.8e9;
  const T0 = 156;
  const t = await loadAneos('water+pyrolite');
  const rhoW = densityAt(t, 0, p0, T0);
  const rhoR = densityAt(t, 1, p0, T0);
  // Code units of density (g/cm^3) and pressure (dyn/cm^2), exactly: rounded, they make rock's
  // starting state unreachable (a density 0.01% high reads a pressure 4% high, at any temperature).
  const RU = unitOf(PLANET_UNITS, 'density') * 1e-3;
  const PU = unitOf(PLANET_UNITS, 'pressure') * 10;
  const cW = 0.5; // a lower bound on water's sound speed here, code units (about 4 km/s)
  // A uniform field, B^2 = p0 (beta 2), oblique to the motion and out of the plane too.
  const b = [0.8, 0.5, 0.33].map((x) => (x * Math.sqrt(p0 / PU)) / Math.hypot(0.8, 0.5, 0.33));
  const disc = (moving: boolean, tEnd: number): Problem => ({
    id: 'rock-in-water', label: 'Rock in water', blurb: '', eos: 'aneos', eosParams: { gamma: 5 / 3 },
    bcLo: all(PERIODIC), bcHi: all(PERIODIC), gravity: 'off', G: 1, box: 1, tEnd, supports2d: true,
    units: PLANET_UNITS, species: ['water', 'pyrolite'],
    ...(mhd ? { mhd: { face: () => (axis: number) => b[axis] } } : {}),
    init: () => (x, y) => {
      const rock = Math.hypot(x, y) < 0.25;
      return { rho: (rock ? rhoR : rhoW) / RU, vx: moving ? 0.3 : 0, vy: moving ? 0.15 : 0, vz: 0, p: p0 / PU, s: rock ? 1 : 0, X: rock ? [0, 1] : [1, 0] };
    },
  });
  const metrics: Record<string, number> = {};
  let pass = true;
  for (const amrLevels of levels)
    for (const moving of [false, true]) {
      const tEnd = moving ? 1 / 0.3 : 0.5;
      await withRun(gpu, disc(moving, tEnd), 64, { ndim: 2, amrLevels }, async (sim) => {
        const d0 = await sim.diagnostics();
        const steps = await sim.runToEnd();
        const d = await sim.diagnostics();
        const u1 = sim instanceof AmrSim ? (await sim.readLeaves()).u1 : (await (sim as Sim).readState()).u1;
        const v0 = moving ? [0.3, 0.15] : [0, 0];
        let dv = 0;
        for (let o = 0; o < u1.length; o += 4) dv = Math.max(dv, Math.hypot(u1[o + 1] / u1[o] - v0[0], u1[o + 2] / u1[o] - v0[1]));
        // How far the pressure left the range it started in, relative to p0.
        const [pLo, pHi] = d.ranges[3];
        const [qLo, qHi] = d0.ranges[3];
        const dp = (Math.max(qLo - pLo, pHi - qHi, 0) * PU) / p0;
        const tag = (amrLevels ? 'blocks_' : levels.length > 1 ? 'uniform_' : '') + (moving ? 'moving' : 'static');
        metrics[`${tag}_pressure_error`] = dp;
        metrics[`${tag}_pressure_lo_over_p0`] = (pLo * PU) / p0;
        metrics[`${tag}_pressure_hi_over_p0`] = (pHi * PU) / p0;
        metrics[`${tag}_speed_over_cw`] = dv / cW;
        metrics[`${tag}_temperature_lo`] = d.ranges[1][0];
        metrics[`${tag}_temperature_hi`] = d.ranges[1][1];
        metrics[`${tag}_steps`] = steps;
        metrics[`${tag}_initial_pressure_lo_over_p0`] = (qLo * PU) / p0;
        metrics[`${tag}_initial_pressure_hi_over_p0`] = (qHi * PU) / p0;
        metrics[`${tag}_initial_temperature_lo`] = d0.ranges[1][0];
        if (!Number.isFinite(d.eTot)) pass = false;
        if (moving) pass &&= dp < 0.05 && dv / cW < 0.01;
        else pass &&= dp < 1e-3 && dv / cW < 1e-4;
      });
    }
  return { pass, metrics };
}

/**
 * A shock driven into a wall (aneos-hugoniot): a material at rest at rho0 and 298 K, moving at
 * -up toward a reflecting wall at the box's low x, in 1D. The gas stopped against the wall is the
 * principal Hugoniot's state for that particle speed, and the shock runs away from the wall at
 * us - up. Against aneosHugoniotAtUp on the same table.
 */
async function hugoniotPiston(gpu: Gpu): Promise<{ pass: boolean; metrics: Record<string, number> }> {
  const T0 = 298;
  const n = 512;
  const RU = unitOf(PLANET_UNITS, 'density') * 1e-3; // g/cm^3 per code unit
  const PU = unitOf(PLANET_UNITS, 'pressure') * 10; // dyn/cm^2 per code unit
  const VU = unitOf(PLANET_UNITS, 'velocity') * 100; // cm/s per code unit
  const cases: { tag: string; mat: AneosMaterial; rho0: number; up: number }[] = [
    { tag: 'pyrolite_2kms', mat: 'pyrolite', rho0: 3.35, up: 2e5 },
    { tag: 'pyrolite_6kms', mat: 'pyrolite', rho0: 3.35, up: 6e5 },
    { tag: 'water_2kms', mat: 'water', rho0: 1, up: 2e5 },
  ];
  const metrics: Record<string, number> = {};
  let pass = true;
  for (const c of cases) {
    const tab = await loadAneos(c.mat);
    const s0 = aneosFromT(tab, c.rho0, T0);
    const h = aneosHugoniotAtUp(tab, c.rho0, T0, c.up);
    if (!h) throw new Error(`${c.tag}: no Hugoniot state at ${c.up / 1e5} km/s`);
    const run = (h.us - c.up) / VU; // the shock's speed away from the wall, code units
    const tEnd = 0.6 / run; // it crosses 60% of the box
    const aneosA = ANEOS_MATERIALS.indexOf(c.mat);
    const problem: Problem = {
      id: 'aneos-hugoniot', label: 'ANEOS shock against a wall', blurb: '', eos: 'aneos', eosParams: { gamma: 5 / 3, aneosA },
      bcLo: [REFLECT, PERIODIC, PERIODIC], bcHi: [OUTFLOW, PERIODIC, PERIODIC], gravity: 'off', G: 1, box: 1, tEnd,
      supports1d: true, supports2d: true, units: PLANET_UNITS,
      init: () => () => ({ rho: c.rho0 / RU, vx: -c.up / VU, vy: 0, vz: 0, p: s0.p / PU, s: 0 }),
    };
    await withRun(gpu, problem, n, { ndim: 1 }, async (sim) => {
      const steps = await sim.runToEnd();
      const { u1, u2 } = await (sim as Sim).readState();
      const eos = makeEos('aneos', { ...defaultEosParams(), ...physicalEosParams(PLANET_UNITS), aneosA });
      const rho = (i: number) => u1[4 * i];
      const v = (i: number) => u1[4 * i + 1] / u1[4 * i];
      const p = (i: number) => eos.pressure(rho(i), u2[4 * i] - (0.5 * u1[4 * i + 1] ** 2) / rho(i));
      // The shock: where the density last falls through halfway between the two states.
      const mid = (h.rho + c.rho0) / 2 / RU;
      let xs = NaN;
      for (let i = n - 1; i > 0; i--)
        if (rho(i - 1) >= mid && rho(i) < mid) {
          xs = (i - 1 + 0.5 + (rho(i - 1) - mid) / (rho(i - 1) - rho(i))) / n;
          break;
        }
      // The plateau: from 10% of the way to the shock (past the cells the reflection heats) to 10 cells short of it.
      const i0 = Math.ceil(0.1 * xs * n);
      const i1 = Math.floor(xs * n) - 10;
      let dRho = 0;
      let dP = 0;
      let dV = 0;
      for (let i = i0; i <= i1; i++) {
        dRho = Math.max(dRho, Math.abs((rho(i) * RU) / h.rho - 1));
        dP = Math.max(dP, Math.abs((p(i) * PU) / h.p - 1));
        dV = Math.max(dV, Math.abs((v(i) * VU) / c.up));
      }
      const dX = Math.abs(xs / (run * tEnd) - 1);
      Object.assign(metrics, {
        [`${c.tag}_hugoniot_rho`]: h.rho, [`${c.tag}_hugoniot_p_GPa`]: h.p / 1e10, [`${c.tag}_hugoniot_T`]: h.T, [`${c.tag}_us_kms`]: h.us / 1e5,
        [`${c.tag}_density_error`]: dRho, [`${c.tag}_pressure_error`]: dP, [`${c.tag}_speed_over_up`]: dV, [`${c.tag}_shock_position_error`]: dX,
        [`${c.tag}_plateau_cells`]: i1 - i0 + 1, [`${c.tag}_steps`]: steps,
      });
      pass &&= dRho < 0.01 && dP < 0.02 && dV < 0.02 && dX < 0.02 && i1 - i0 > 50;
    });
  }
  return { pass, metrics };
}
