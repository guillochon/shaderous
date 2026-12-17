// An evolving metric on the GPU, in vacuum, on a uniform grid (plans/evolving-metric.md stage 2;
// gr/z4c.ts): against the float32 reference it is generated from (reference/z4c.ts), the
// standard testbeds of Alcubierre et al. (2004) and Babiuc et al. (2008) for 1000 crossing
// times, and one black hole held for 1000 M. Registered through validation/frames.ts.
import type { Gpu } from '../gpu/device';
import { MetricGpu, type MetricConfig, type MetricNorms } from '../gr/z4c';
import { MetricBlocks } from '../gr/z4c_blocks';
import { PassProfile, type ProfileRow } from '../gr/profile';
import { Holes, angularMomentum, geometry, horizon, psi4, radiated, ringdown } from '../gr/z4c_holes';
import { BLOCK, ball, buildMesh, nestedCubes } from '../gr/z4c_mesh';
import { AL, AXX, BX, CHI, HXX, KH, NF, TH, Z4c, brillLindquist, conformal, gaugeWave, linearWave, noise, puncture, type Data, type Edge } from '../reference/z4c';
import { GasAndMetric, GasAndMetricBlocks, meshForGas } from '../gr/coupled';
import { conformallyFlat, type MetricField } from '../gr/stored';
import { OUTFLOW } from '../problems/boundaries';
import { all, type Problem } from '../problems/types';
import { bowenYork, type Puncture } from '../reference/bowen_york';
import { solvePuncturesOffThread } from '../gr/puncture_solve';
import { boostedStar, tov } from '../reference/tov';
import type { SimConfig } from '../sim';
import { withAmr, withSim, type TestDef } from './tests';

const PERIODIC: MetricConfig['edges'] = ['periodic', 'periodic', 'periodic', 'periodic', 'periodic', 'periodic'];
const OCTANT: MetricConfig['edges'] = ['mirror', 'outgoing', 'mirror', 'outgoing', 'mirror', 'outgoing'];
const EPS = 2 ** -24;

/**
 * The same data and steps on the GPU and in the float32 reference: the largest difference of any
 * field, in units of float32's rounding of the largest value any field takes (`units`), and of
 * that field's own largest value (`own`, of field `field`: large for a field that is itself only
 * rounding and truncation error, as Theta is).
 */
async function against(gpu: Gpu, cfg: MetricConfig, data: () => Data, dt: number, steps: number) {
  const ref = new Z4c({ ...cfg, float32: true, params: { ...cfg.params, order: 4, upwind: 0, koOrder: 4 } });
  ref.set(data());
  const m = await MetricGpu.create(gpu.device, cfg);
  m.set(data());
  const [nx, ny, nz] = cfg.n;
  const cells = nx * ny * nz;
  const compare = async () => {
    const got = await m.read();
    let all = 0;
    let worst = 0;
    let own = 0;
    let field = -1;
    for (let f = 0; f < NF; f++) {
      let scale = 0;
      let diff = 0;
      for (let k = 0; k < nz; k++) for (let j = 0; j < ny; j++) for (let i = 0; i < nx; i++) {
        const r = ref.get(f, i, j, k);
        scale = Math.max(scale, Math.abs(r));
        diff = Math.max(diff, Math.abs(got[f * cells + i + nx * (j + ny * k)] - r));
      }
      all = Math.max(all, scale);
      worst = Math.max(worst, diff);
      if (scale > 0 && diff / scale > own) {
        own = diff / scale;
        field = f;
      }
    }
    return { units: worst / (EPS * all), own: own / EPS, field };
  };
  const start = await compare();
  let one = start;
  for (let s = 0; s < steps; s++) {
    ref.step(dt);
    m.step(dt);
    if (s === 0) one = await compare();
  }
  const end = await compare();
  const norms = await m.norms(0);
  const refNorms = ref.norms(0);
  m.destroy();
  return { start: start.units, one: one.units, end: end.units, own: end.own, field: end.field, ham: norms.ham, hamRef: refNorms.ham, finite: norms.finite };
}

/** A testbed on n x 3 x 3 periodic cells of 1/n, run for `crossings` box lengths at dt = dx/2, looked at every `every`. */
async function testbed(gpu: Gpu, n: number, data: Data, params: MetricConfig['params'], crossings: number, every: number, look?: (m: MetricGpu, norms: MetricNorms) => Promise<void> | void) {
  const m = await MetricGpu.create(gpu.device, { n: [n, 3, 3], dx: 1 / n, origin: [0, 0, 0], edges: PERIODIC, params: { sigma: 0.02, ...params } });
  m.set(data);
  const dt = 0.5 / n;
  const per = Math.round(every / dt);
  let hamMax = 0;
  let last = await m.norms(0);
  const first = last;
  for (let t = 0; t < crossings - 1e-9 && last.finite; t += every) {
    // Submitted in pieces, each waited for, so that the queue holds a bounded amount of work.
    for (let done = 0; done < per; done += 500) {
      m.step(dt, Math.min(500, per - done));
      await m.flush();
    }
    last = await m.norms(0);
    hamMax = Math.max(hamMax, last.ham);
    await look?.(m, last);
  }
  return { m, first, last, hamMax };
}

/** The largest difference of field f along the line j = k = 1 from `exact`, over `scale`. */
async function lineError(m: MetricGpu, exact: Data, f: number, scale: number): Promise<number> {
  const [nx, ny, nz] = m.cfg.n;
  const got = await m.read();
  const ex = new Float64Array(NF);
  let e = 0;
  for (let i = 0; i < nx; i++) {
    ex.fill(0);
    exact(m.cfg.origin[0] + (i + 0.5) * m.cfg.dx, 0, 0, ex);
    e = Math.max(e, Math.abs(got[f * nx * ny * nz + i + nx * (1 + ny)] - ex[f]));
  }
  return e / scale;
}

/**
 * The mass of the apparent horizon of a hole at the origin, from the fields along the first row
 * of cells in x, taking the slice for spherical: where the outgoing light rays' expansion
 * changes sign, the areal radius R gives M = R / 2. Crude (one row, half a cell off the axis in
 * y and z); stage 3 measures the horizon properly.
 */
function horizonMass(fields: Float32Array, cfg: MetricConfig): number {
  const cells = cfg.n[0] * cfg.n[1] * cfg.n[2];
  return horizonMassRow((f, i) => fields[f * cells + i], cfg.n[0], cfg.dx, cfg.origin[0], cfg.origin[1] + 0.5 * cfg.dx);
}

/** The same from a row of nx cells along x: field f of cell i, the cells' size, where the row starts, and its distance from the axis in y and in z. */
function horizonMassRow(v: (f: number, i: number) => number, nx: number, dx: number, x0: number, off: number): number {
  const r: number[] = [];
  const R: number[] = [];
  for (let i = 0; i < nx; i++) {
    const x = x0 + (i + 0.5) * dx;
    r.push(Math.hypot(x, off, off));
    R.push(r[i] * Math.sqrt((1 + v(HXX + 3, i)) / (1 + v(CHI, i))));
  }
  let mass = NaN;
  let before = NaN;
  let Rb = NaN;
  for (let i = 1; i < nx - 1; i++) {
    const grr = (1 + v(HXX, i)) / (1 + v(CHI, i));
    const kth = v(AXX + 3, i) / (1 + v(HXX + 3, i)) + (v(KH, i) + 2 * v(TH, i)) / 3;
    const theta = (R[i + 1] - R[i - 1]) / (r[i + 1] - r[i - 1]) / Math.sqrt(grr) - R[i] * kth;
    if (before <= 0 && theta > 0) mass = (Rb + (-before / (theta - before)) * (R[i] - Rb)) / 2;
    before = theta;
    Rb = R[i];
  }
  return mass;
}

export const NR_TESTS: TestDef[] = [
  {
    id: 'nr-reference',
    name: 'Evolving metric: the GPU against the float32 reference',
    criterion: 'Z4c on the GPU and in the reference with every operation rounded to float32 (the shaders are generated from it), from the same data: a gauge wave of 0.01 on 32 x 3 x 3 periodic cells with harmonic slicing, noise of 0.001 in every field on 12 x 10 x 8 periodic cells with the full gauge, and a black hole in an octant of 16^3 cells of M/4 with mirror and outgoing edges. After 20 steps no field differs by more than 64 units of float32 rounding of the largest value any field takes (measured: 7 to 25; about 1 after one step), and the uploaded data, enforced, by 4',
    async run(gpu) {
      const wave = await against(gpu, { n: [32, 3, 3], dx: 1 / 32, origin: [0, 0, 0], edges: PERIODIC, params: { slicing: 1, shift: 0, sigma: 0.02 } }, () => gaugeWave(0.01, 1, 0), 0.25 / 32, 20);
      const rough = await against(gpu, { n: [12, 10, 8], dx: 0.1, origin: [-0.3, 0.2, 1], edges: PERIODIC, params: { sigma: 0.2 } }, () => noise(1e-3, 7), 0.025, 20);
      const hole = await against(gpu, { n: [16, 16, 16], dx: 0.25, origin: [0, 0, 0], edges: OCTANT, params: { sigma: 0.2 } }, () => puncture(1), 0.125, 20);
      return {
        pass: wave.finite && rough.finite && hole.finite && wave.end < 64 && rough.end < 64 && hole.end < 64 && Math.max(wave.start, rough.start, hole.start) < 4,
        metrics: {
          wave_units: wave.end, noise_units: rough.end, hole_units: hole.end,
          wave_one_step: wave.one, noise_one_step: rough.one, hole_one_step: hole.one,
          upload_units: Math.max(wave.start, rough.start, hole.start),
          wave_own: wave.own, wave_own_field: wave.field, noise_own: rough.own, noise_own_field: rough.field, hole_own: hole.own, hole_own_field: hole.field,
          wave_ham: wave.ham, wave_ham_reference: wave.hamRef, noise_ham: rough.ham, noise_ham_reference: rough.hamRef, hole_ham: hole.ham, hole_ham_reference: hole.hamRef,
        },
      };
    },
  },
  {
    id: 'nr-gauge-wave',
    name: 'Evolving metric: the gauge wave',
    criterion: 'The gauge wave of amplitude 0.01 (flat space in moving coordinates; harmonic slicing, no shift) on 50 x 3 x 3 periodic cells for 1000 crossing times: nothing fails, the wave keeps its size within 10%, and the Hamiltonian constraint stays under 0.01 (float64 and float32 references: 0.004 and 0.005). After one crossing the error against the exact wave falls more than tenfold from 25 to 50 cells (fourth order)',
    async run(gpu) {
      const amp = 0.01;
      const params = { slicing: 1, shift: 0 };
      const err: number[] = [];
      for (const n of [25, 50]) {
        const r = await testbed(gpu, n, gaugeWave(amp, 1, 0), params, 1, 1);
        err.push(await lineError(r.m, gaugeWave(amp, 1, 1), HXX, amp));
        r.m.destroy();
      }
      const r = await testbed(gpu, 50, gaugeWave(amp, 1, 0), params, 1000, 50);
      const size = r.last.largest / r.first.largest;
      r.m.destroy();
      return {
        pass: r.last.finite && r.hamMax < 0.01 && Math.abs(size - 1) < 0.1 && err[0] / err[1] > 10,
        metrics: { ham_max: r.hamMax, ham_end: r.last.ham, size_end: size, error_25: err[0], error_50: err[1], order: Math.log2(err[0] / err[1]), steps: r.m.steps },
      };
    },
  },
  {
    id: 'nr-linear-wave',
    name: 'Evolving metric: a weak gravitational wave',
    criterion: 'A plane gravitational wave of amplitude 1e-8 (lapse and shift held) on 50 x 3 x 3 periodic cells for 1000 crossing times: its error against the exact wave stays under 10% of the amplitude (references: 5%), and the Hamiltonian constraint under 1e-10 (float32 reference: 9e-12). The fields are stored as departures from flat space, without which float32 could not hold a wave this weak at all',
    async run(gpu) {
      const amp = 1e-8;
      const r = await testbed(gpu, 50, linearWave(amp, 1, 0), { slicing: 0, shift: 0 }, 1000, 50);
      const err = await lineError(r.m, linearWave(amp, 1, 1000), HXX + 3, amp);
      r.m.destroy();
      return { pass: r.last.finite && err < 0.1 && r.hamMax < 1e-10, metrics: { error: err, ham_max: r.hamMax, ham_end: r.last.ham, steps: r.m.steps } };
    },
  },
  {
    id: 'nr-robust',
    name: 'Evolving metric: noise on flat space',
    criterion: 'Robust stability: noise of 1e-10 in every field of flat space on 50 x 3 x 3 periodic cells, with the gauge the black-hole runs use, for 1000 crossing times: the Hamiltonian constraint ends under a thousandth of where it began, and no field passes 1e-7 (the references drift linearly to 1e-8, float64 and float32 alike)',
    async run(gpu) {
      const r = await testbed(gpu, 50, noise(1e-10), {}, 1000, 50);
      r.m.destroy();
      return { pass: r.last.finite && r.last.ham < 1e-3 * r.first.ham && r.last.largest < 1e-7, metrics: { ham_start: r.first.ham, ham_end: r.last.ham, largest_end: r.last.largest, steps: r.m.steps } };
    },
  },
  {
    id: 'nr-puncture',
    name: 'Evolving metric: one black hole for 1000 M',
    criterion: 'A black hole of mass M as a puncture in an octant of 32^3 cells of M/4 (mirrors through the hole, outgoing waves at 8 M), 1+log slicing and the Gamma driver, for 1000 M: nothing fails, the Hamiltonian constraint beyond 2 M stays under 0.02 (references: at most 0.013) and ends within 10% of the float32 reference (0.0108), the lapse at the hole ends within 10% of it (0.0351), and the horizon mass ends within 1% of it (0.999)',
    async run(gpu) {
      const cfg: MetricConfig = { n: [32, 32, 32], dx: 0.25, origin: [0, 0, 0], edges: OCTANT, params: { sigma: 0.2 } };
      const m = await MetricGpu.create(gpu.device, cfg);
      m.set(puncture(1));
      let hamMax = 0;
      let last = await m.norms(2);
      const t0 = performance.now();
      for (let t = 0; t < 1000 && last.finite; t += 10) {
        m.step(0.125, 80);
        last = await m.norms(2);
        hamMax = Math.max(hamMax, last.ham);
      }
      const seconds = (performance.now() - t0) / 1000;
      const fields = await m.read();
      const alpha0 = 1 + fields[AL * 32 ** 3];
      const mass = horizonMass(fields, cfg);
      m.destroy();
      return {
        pass: last.finite && m.t > 999 && hamMax < 0.02 && Math.abs(last.ham / 0.0108 - 1) < 0.1 && Math.abs(alpha0 / 0.0351 - 1) < 0.1 && Math.abs(mass / 0.999 - 1) < 0.01,
        metrics: { t_end: m.t, ham_max: hamMax, ham_end: last.ham, lapse_end: alpha0, horizon_mass: mass, steps: m.steps, cell_updates_per_s: (m.steps * 32 ** 3) / seconds },
      };
    },
  },
  {
    id: 'nr-speed',
    name: 'Evolving metric: speed and memory',
    criterion: 'A black hole in an octant of 64^3 and of 128^3 cells, 20 steps each: nothing fails, and more than a million cells are stepped a second at 128^3. Measured, for the plan: cells stepped a second, and the bytes held per cell',
    async run(gpu) {
      const metrics: Record<string, number> = { bytes_per_cell: MetricGpu.bytesPerCell };
      let ok = true;
      for (const n of [64, 128]) {
        const dx = 8 / n;
        const m = await MetricGpu.create(gpu.device, { n: [n, n, n], dx, origin: [0, 0, 0], edges: OCTANT as [Edge, Edge, Edge, Edge, Edge, Edge], params: { sigma: 0.2 } });
        m.set(puncture(1));
        m.step(0.25 * dx, 2);
        await m.flush();
        const t0 = performance.now();
        m.step(0.25 * dx, 20);
        await m.flush();
        const rate = (20 * n ** 3) / ((performance.now() - t0) / 1000);
        const norms = await m.norms(2);
        ok &&= norms.finite;
        metrics[`cell_updates_per_s_${n}`] = rate;
        metrics[`megabytes_${n}`] = (MetricGpu.bytesPerCell * n ** 3) / 2 ** 20;
        m.destroy();
      }
      return { pass: ok && metrics.cell_updates_per_s_128 > 1e6, metrics };
    },
  },
  {
    id: 'nr-blocks-uniform',
    name: 'Evolving metric on blocks: one level against the uniform grid',
    criterion: 'A black hole in an octant of 32^3 cells of M/4 as 8 blocks of one level, against the same on the uniform grid. The arithmetic of a cell is the same shader text and only the ghost cells are found differently, so a wrong ghost shows as a difference at the faces between blocks, of the size of the scheme\'s truncation error (thousands of units of float32 rounding of the largest value any field takes). After 1 step the largest difference in the three cell layers next to an inner face (the reach of its two ghost layers) is within 2 units, or twice the largest in cells 4 or more from one; after 20 steps no field differs by more than 64 units, and the Hamiltonian constraints agree to 1e-4. (They are not the same bits: Dawn compiles Metal shaders in relaxed math, and the two modules round the same text differently: on Chrome 159 and Apple metal-3, 80% of cells differ after 1 step, by under 1 unit, at every distance from a face alike; 8.3 units after 5 steps, 24.5 after 20.)',
    async run(gpu) {
      const cfg: MetricConfig = { n: [32, 32, 32], dx: 0.25, origin: [0, 0, 0], edges: OCTANT, params: { sigma: 0.2 } };
      const a = await MetricGpu.create(gpu.device, cfg);
      const b = await MetricBlocks.create(gpu.device, { dx0: 0.25, origin: [0, 0, 0], edges: OCTANT, params: { sigma: 0.2 }, capacity: 8 }, buildMesh([2, 2, 2], 0, () => false));
      a.set(puncture(1));
      b.set(puncture(1));
      // The largest difference, in units of float32 rounding of the largest value: overall, in the
      // three cell layers next to the faces between blocks (16 | 16 along each axis; the reach of two ghost layers), and 4 or more from them.
      const compare = async () => {
        const ua = await a.read();
        const ub = await b.read();
        let worst = 0, face = 0, far = 0, scale = 0;
        const B3 = BLOCK ** 3;
        b.mesh.leaves.forEach((leaf, slot) => {
          for (let f = 0; f < NF; f++) for (let k = 0; k < BLOCK; k++) for (let j = 0; j < BLOCK; j++) for (let i = 0; i < BLOCK; i++) {
            const X = leaf.x * BLOCK + i, Y = leaf.y * BLOCK + j, Z = leaf.z * BLOCK + k;
            const x = ua[f * 32 ** 3 + X + 32 * (Y + 32 * Z)];
            scale = Math.max(scale, Math.abs(x));
            const d = Math.abs(x - ub[(slot * NF + f) * B3 + i + BLOCK * (j + BLOCK * k)]);
            const to = Math.min(Math.abs(X - 15.5), Math.abs(Y - 15.5), Math.abs(Z - 15.5)) - 0.5;
            worst = Math.max(worst, d);
            if (to <= 2) face = Math.max(face, d);
            if (to >= 4) far = Math.max(far, d);
          }
        });
        const u = EPS * scale;
        return { units: worst / u, face: face / u, far: far / u };
      };
      a.step(0.125, 1);
      b.step(0.125, 1);
      const one = await compare();
      a.step(0.125, 19);
      b.step(0.125, 19);
      const twenty = await compare();
      const na = await a.norms(2);
      const nb = await b.norms(2);
      a.destroy();
      b.destroy();
      const facesOk = one.face <= Math.max(2, 2 * one.far);
      return {
        pass: nb.finite && facesOk && twenty.units < 64 && Math.abs(nb.ham / na.ham - 1) < 1e-4,
        metrics: { units_1: one.units, face_units_1: one.face, far_units_1: one.far, units: twenty.units, ham_uniform: na.ham, ham_blocks: nb.ham, alpha_min_uniform: na.alphaMin, alpha_min_blocks: nb.alphaMin },
      };
    },
  },
  {
    id: 'nr-blocks-convergence',
    name: 'Evolving metric on blocks: fourth order across a refinement boundary',
    criterion: 'The gauge wave of amplitude 0.1 along x (harmonic slicing, no shift) for one crossing time on a periodic box of 2^3 blocks, one of them split into eight, with blocks of 8, 12 and 16 cells a side (the same tree at three resolutions): the error of gamma~xx against the exact wave falls with the cell size at an order above 3.4 between each pair, and at 16 cells is no more than 1.5 times that of the same blocks left unsplit; the same again with the split block stepped twice for each step of the others (per-block timesteps, every block by a quarter of its cell)',
    async run(gpu) {
      const amp = 0.1;
      const metrics: Record<string, number | string> = {};
      const orders: number[] = [];
      const binOrders: number[] = [];
      const finest: number[] = [];
      for (const [name, refine, bins] of [['split', 1, false], ['unsplit', 0, false], ['split_bins', 1, true]] as const) {
        const err: number[] = [];
        for (const block of [8, 12, 16]) {
          const dx0 = 1 / (2 * block);
          // The same tree for each: 2^3 root blocks, one of them split.
          const mesh = buildMesh([2, 2, 2], refine, ball([0.25, 0.25, 0.25], 0.1, 1, dx0, [0, 0, 0], block), [true, true, true]);
          const m = await MetricBlocks.create(gpu.device, { dx0, origin: [0, 0, 0], edges: PERIODIC, params: { slicing: 1, shift: 0 }, capacity: mesh.leaves.length, block }, mesh);
          m.set(gaugeWave(amp, 1, 0));
          if (bins) {
            await m.enableBins(1, 1);
            m.stepBins(0.25 * m.dxFinest, 8 * block);
          } else m.step(0.25 * m.dxFinest, 8 * block * (1 + refine));
          const u = await m.read();
          const exact = gaugeWave(amp, 1, 1);
          const out = new Float64Array(NF);
          let sum = 0, vol = 0;
          const B3 = block ** 3;
          mesh.leaves.forEach((leaf, slot) => {
            const dx = dx0 / 2 ** leaf.level;
            for (let k = 0; k < block; k++) for (let j = 0; j < block; j++) for (let i = 0; i < block; i++) {
              exact((leaf.x * block + i + 0.5) * dx, (leaf.y * block + j + 0.5) * dx, (leaf.z * block + k + 0.5) * dx, out);
              const d = u[(slot * NF + HXX) * B3 + i + block * (j + block * k)] - out[HXX];
              sum += d * d * dx ** 3;
              vol += dx ** 3;
            }
          });
          err.push(Math.sqrt(sum / vol) / amp);
          m.destroy();
        }
        const o = [Math.log(err[0] / err[1]) / Math.log(1.5), Math.log(err[1] / err[2]) / Math.log(4 / 3)];
        if (refine && !bins) orders.push(...o);
        if (bins) binOrders.push(...o);
        finest.push(err[2]);
        metrics[`order_${name}`] = o.map((v) => v.toFixed(2)).join(', ');
        metrics[`error_${name}`] = err.map((v) => v.toExponential(3)).join(', ');
      }
      return { pass: orders.every((o) => o > 3.4) && finest[0] <= 1.5 * finest[1] && binOrders.every((o) => o > 3.4) && finest[2] <= 1.5 * finest[0], metrics };
    },
  },
  {
    id: 'nr-blocks-hole',
    name: 'Evolving metric on blocks: one black hole on six levels',
    criterion: 'A black hole (M = 1, a puncture with the lapse collapsed in advance) in an octant of side 128 M, on six levels of blocks nested about it (cells of 4 M at the edge, M/8 at the hole), for 200 M: every field stays finite; the Hamiltonian constraint beyond 2 M (weighed by volume) never above 1e-4 and at the end below 1e-5; the mass from the area of its horizon within 2% of 1 from 20 M on',
    async run(gpu) {
      const r = await oneHole(gpu, false);
      return { pass: r.finite && r.hamMax < 1e-4 && r.ham < 1e-5 && r.massWorst < 0.02, metrics: r.metrics };
    },
  },
  {
    id: 'nr-bins-hole',
    name: 'Evolving metric on blocks: one black hole, each level at its own timestep',
    criterion: 'The hole of nr-blocks-hole with every level stepped at its own pace (the finest by half its cell, the others by a quarter of theirs, none by more than 1/2: four paces on six levels; a ghost cell under a leaf of another pace is read from the state of that leaf brought to the time of the stage), against the same run with one timestep: every field finite, the same bounds on the Hamiltonian constraint and the mass of the horizon, the largest value of the constraint no more than 1.5 times and the final mass within 0.2% of the run with one timestep, and no more than 0.55 of its block-steps',
    async run(gpu) {
      const a = await oneHole(gpu, false);
      const b = await oneHole(gpu, true);
      const m: Record<string, string | number> = {};
      for (const [key, v] of Object.entries(a.metrics)) m[`${key} (one timestep)`] = v;
      return {
        pass: b.finite && b.hamMax < 1e-4 && b.ham < 1e-5 && b.massWorst < 0.02 && b.hamMax < 1.5 * a.hamMax && Math.abs(b.massEnd / a.massEnd - 1) < 2e-3 && b.blockSteps < 0.55 * a.blockSteps,
        metrics: { ...b.metrics, ...m, block_steps_ratio: a.blockSteps / b.blockSteps, seconds_ratio: a.seconds / b.seconds },
      };
    },
  },
  {
    id: 'nr-blocks-push',
    name: 'Evolving metric on blocks: a black hole pushed across the mesh',
    criterion: 'A black hole (M = 1) 0.03 M off the plane z = 0, where blocks of every level meet, on six levels that follow it, pushed through that plane by a shift of 0.4 that falls off within a few M of it (a hole moves at minus the shift), and the same hole not pushed, for 100 M: the pushed hole crosses the plane and the mesh is built again under it; its Hamiltonian constraint is within 5% of the other run’s at the end and from 10 M on never above twice the other’s largest; the masses from the horizons agree within 0.2%',
    async run(gpu) {
      const dx0 = 4;
      const origin: [number, number, number] = [0, 0, -64];
      const run = async (push: number) => {
        const at: [number, number, number][] = [[0, 0, 0.03]];
        const mesh = Holes.mesh([2, 2, 2], at, 5, 32, dx0, origin);
        const m = await MetricBlocks.create(gpu.device, { dx0, origin, edges: ['mirror', 'outgoing', 'mirror', 'outgoing', 'outgoing', 'outgoing'], params: { sigma: 0.2 }, capacity: mesh.leaves.length + 64 }, mesh);
        // The push: a shift along z that falls off within a few M of the hole (a uniform one reaches the box's edges).
        const hole = brillLindquist([{ m: 1, at: at[0] }]);
        m.set((x, y, z, out) => {
          hole(x, y, z, out);
          out[BX + 2] = push * Math.exp(-(x * x + y * y + (z - 0.03) ** 2) / 18);
        });
        const holes = new Holes(m, at, 5, 32);
        const dt = 0.5 * m.dxFinest;
        const series: string[] = [];
        let n = await m.norms(0);
        let hamMax = 0;
        let zMin = at[0][2];
        for (let t = 5; t <= 100 && n.finite; t += 5) {
          for (let q = 0; q < 10; q++) await holes.advance(dt, Math.round(0.5 / dt));
          n = await m.norms(0);
          if (t >= 10) hamMax = Math.max(hamMax, n.ham);
          zMin = Math.min(zMin, holes.at[0][2]);
          series.push(`${t}: ${holes.at[0][2].toFixed(3)} ${n.ham.toExponential(2)}`);
        }
        const h = await horizon(m, holes.at[0], 0.3, 2.5, m.dxFinest);
        const out = { z: holes.at[0][2], zMin, remeshes: holes.remeshes, ham: n.ham, hamMax, mass: h.mass, finite: n.finite, series: series.join('; ') };
        m.destroy();
        return out;
      };
      const a = await run(0);
      const b = await run(0.4);
      return {
        pass: a.finite && b.finite && b.zMin < -0.03 && b.remeshes >= 1 && Math.abs(b.ham / a.ham - 1) < 0.05 && b.hamMax < 2 * a.hamMax && Math.abs(b.mass / a.mass - 1) < 2e-3,
        metrics: { 't: z, ham (at rest)': a.series, 't: z, ham (pushed)': b.series, z_least_pushed: b.zMin, remeshes_rest: a.remeshes, remeshes_pushed: b.remeshes, ham_rest: a.ham, ham_pushed: b.ham, ham_max_rest: a.hamMax, ham_max_pushed: b.hamMax, mass_rest: a.mass, mass_pushed: b.mass },
      };
    },
  },
  {
    id: 'nr-head-on',
    name: 'Evolving metric on blocks: two black holes fall together from rest',
    criterion: 'Two black holes at rest 8.6 M apart (Brill-Lindquist data, total mass M = 1; model BL1 of Sperhake 2007) in an octant of side 128 M, on seven levels that follow the hole (cells of M/16 at it, M/2 within 44 M for the wave), for 220 M: the energy radiated in the l = 2, m = 0 part of psi4 at 40 M within 10% of the published 0.0553% of M; the ring-down fitted over 40 M from 6 M after the peak within 5% of M omega = 0.3737 and 10% of the decay 0.0890 of a Schwarzschild hole (M the mass left); each hole’s mass from its horizon at 10 M within 3% of 0.5145 and the merged hole’s at the end within 3% of what is left; the parts of psi4 that symmetry forbids (imaginary, m not 0) below 1e-3 and 1e-2 of the peak',
    async run(gpu) {
      return headOnAgainstPublished(await headOn(gpu, { dx0: 4, root: 2, levels: 6, reach: 32, z: 4.3, zone: 44, zoneLevel: 3, rEx: 40, tEnd: 220 }));
    },
  },
  {
    id: 'nr-bins-head-on',
    name: 'Evolving metric on blocks: two black holes fall together, each level at its own timestep',
    criterion: 'The collision of nr-head-on with every level stepped at its own pace (the finest by half its cell, the others by a quarter of theirs, none by more than 1/4; four paces on seven levels): the same criteria against the same published numbers',
    async run(gpu) {
      return headOnAgainstPublished(await headOn(gpu, { dx0: 4, root: 2, levels: 6, reach: 32, z: 4.3, zone: 44, zoneLevel: 3, rEx: 40, tEnd: 220, bins: true }));
    },
  },
  {
    id: 'nr-wave-convergence',
    name: 'Evolving metric on blocks: the wave of two black holes converges',
    criterion: 'Two black holes at rest 2.303 M apart (total mass 1), psi4 (l = 2, m = 0) at 20 M for 70 M, on one tree with blocks of 8, 12 and 16 cells a side (cells in the ratio 1 : 2/3 : 1/2; M/16, M/24, M/32 at the holes), the mesh held still: the three waves differ by less than 7% and 2% of the finest (root mean square), and the first difference is more than 3.3 times the second (fourth order would be 5.94, third 4.11, second 2.86); over the wave itself (t from 25 to 45) it is more than 5.94 times the second, and the finer two differ by less than 0.4%. (After t = 45, where the wave has decayed, the differences are noise of 1e-5 that trails it, and the ratio over all 70 M is that of the noise: plans/evolving-metric.md, the order of the wave of two holes.)',
    async run(gpu) {
      const runs: Awaited<ReturnType<typeof headOn>>[] = [];
      // The same tree for all three: blocks of 8, 12 and 16 cells a side.
      for (const block of [8, 12, 16]) runs.push(await headOn(gpu, { dx0: 16 / block, root: 4, levels: 5, reach: 4 * block, z: 1.1515, zone: 24, zoneLevel: 2, rEx: 20, tEnd: 70, block, fixed: true }));
      const [a, b, c] = runs.map((r) => r.psi.map((v) => v[0]));
      let ab = 0, bc = 0, size = 0;
      for (let i = 0; i < c.length; i++) {
        ab += (a[i] - b[i]) ** 2;
        bc += (b[i] - c[i]) ** 2;
        size += c[i] ** 2;
      }
      const ratio = Math.sqrt(ab / bc);
      // The same over a span of time: the wave itself, and what follows it.
      const span = (t0: number, t1: number) => {
        let ab = 0, bc = 0, size = 0;
        runs[2].t.forEach((tt, i) => {
          if (tt <= t0 || tt > t1) return;
          ab += (a[i] - b[i]) ** 2;
          bc += (b[i] - c[i]) ** 2;
          size += c[i] ** 2;
        });
        return { ratio: Math.sqrt(ab / bc), fine: Math.sqrt(bc / size), coarse: Math.sqrt(ab / size) };
      };
      const wave = span(25, 45), after = span(45, 70);
      const E = runs.map((r) => 100 * radiated(r.t, r.psi, 20).pop()!);
      return { pass: runs.every((r) => r.finite) && ratio > 3.3 && Math.sqrt(ab / size) < 0.07 && Math.sqrt(bc / size) < 0.02 && wave.ratio > 5.94 && wave.fine < 0.004, metrics: { ratio, ratio_wave: wave.ratio, difference_coarse_wave: wave.coarse, difference_fine_wave: wave.fine, ratio_after: after.ratio, difference_coarse_after: after.coarse, difference_fine_after: after.fine, fourth_order: 5.94, third_order: 4.11, second_order: 2.86, difference_coarse: Math.sqrt(ab / size), difference_fine: Math.sqrt(bc / size), radiated_percent: E.join(', '), seconds: runs.map((r) => r.seconds.toFixed(0)).join(', '), blocks: runs.map((r) => r.blocks).join(', ') } };
    },
  },
  {
    id: 'nr-spin',
    name: 'Evolving metric on blocks: a spinning black hole held, its spin measured',
    criterion: 'A puncture of mass parameter 0.8 with spin 0.4 along z (Bowen-York data, the conformal factor solved for in float64 on the CPU: reference/bowen_york.ts; total mass 0.8985), in the half z > 0 of a box of side 128, on eight levels (cells of 1/32 at the hole), each level at its own pace, for 100: every field finite; the angular momentum of the horizon (the integral of K_ij phi^i s^j over it) within 2% of 0.4 from t = 20 on, and of the opposite sign for the opposite spin; the same integral over the spheres of radius 1, 2, 4 and 8 within 1% of 0.4 at every sample; the mass of the hole, from its area and that angular momentum, within 1% of the total mass of the data; the Hamiltonian constraint beyond 2 at the end below 1e-4. (On six levels, cells of 1/8, the hole keeps only 84% of the spin: reported, not a criterion.)',
    async run(gpu) {
      const dx0 = 4;
      const origin: [number, number, number] = [-64, -64, 0];
      const run = async (S: number, tEnd: number, levels = 5) => {
        const by = bowenYork([{ m: 0.8, at: [0, 0, 0], s: [0, 0, S] }]);
        const mesh = buildMesh([2, 2, 1], levels, nestedCubes([[0, 0, 0]], 32, dx0, origin));
        const m = await MetricBlocks.create(gpu.device, { dx0, origin, edges: ['outgoing', 'outgoing', 'outgoing', 'outgoing', 'mirror', 'outgoing'], params: { sigma: 0.2 }, capacity: mesh.leaves.length }, mesh);
        m.set(by.data);
        await m.enableBins(0.5);
        const n0 = await m.norms(2);
        const dt = 0.5 * m.dxFinest;
        const series: string[] = [];
        const far: string[] = [];
        for (const r of [0.5, 1, 2, 4]) far.push(`0 ${r}: ${(await angularMomentum(m, [0, 0, 0], r))[2].toFixed(4)}`);
        let worstJ = 0, worstM = 0, worstFar = 0;
        let n = n0;
        let hamMax = 0;
        const t0 = performance.now();
        for (let t = 10; t <= tEnd && n.finite; t += 10) {
          m.stepBins(dt, Math.round(10 / m.binsDt(dt)));
          n = await m.norms(2);
          hamMax = Math.max(hamMax, n.ham);
          const h = await horizon(m, [0, 0, 0], 0.2, 2, m.dxFinest, 60, 8, 16);
          const J = h.spin[2];
          const mass = Math.sqrt(h.mass ** 2 + (J * J) / (4 * h.mass ** 2));
          if (t >= 20) {
            worstJ = Math.max(worstJ, Math.abs(J / S - 1));
            worstM = Math.max(worstM, Math.abs(mass / by.adm - 1));
          }
          series.push(`${t}: ${J.toFixed(4)} ${h.mass.toFixed(4)} ${mass.toFixed(4)} ${n.ham.toExponential(2)}`);
          if (t % 20 === 0) for (const r of [1, 2, 4, 8]) {
            const Jr = (await angularMomentum(m, [0, 0, 0], r))[2];
            worstFar = Math.max(worstFar, Math.abs(Jr / S - 1));
            far.push(`${t} ${r}: ${Jr.toFixed(4)}`);
          }
        }
        const out = { by, n0, n, hamMax, worstJ, worstM, worstFar, series, far, blocks: mesh.leaves.length, seconds: (performance.now() - t0) / 1000, J: Number(series[series.length - 1].split(' ')[1]) };
        m.destroy();
        return out;
      };
      const a = await run(0.4, 100, 7);
      const b = await run(-0.4, 20, 7);
      const c = await run(0.4, 20, 5);
      return {
        pass: a.n.finite && b.n.finite && a.worstJ < 0.02 && a.worstFar < 0.01 && a.worstM < 0.01 && Math.abs(b.J / -0.4 - 1) < 0.02 && a.n.ham < 1e-4,
        metrics: {
          total_mass: a.by.adm, puncture_mass: a.by.masses[0], solver_passes: a.by.passes, solver_points: a.by.n.join(' x '), blocks: a.blocks, seconds: a.seconds,
          ham0: a.n0.ham, ham_max: a.hamMax, ham_end: a.n.ham, spin_worst: a.worstJ, mass_worst: a.worstM, spin_given: 0.4, spin_of_the_opposite: b.J, spin_on_spheres_worst: a.worstFar, spin_at_20_cells_of_an_eighth: c.J,
          't: spin, areal mass, mass, ham': a.series.join('; '),
          't radius: angular momentum inside': a.far.join('; '),
        },
      };
    },
  },
  {
    id: 'nr-boost',
    name: 'Evolving metric on blocks: a black hole with momentum moves at the speed its momentum and mass give',
    criterion: 'A puncture of mass parameter 1 with momentum 0.3 along x (Bowen-York data; total mass 1.055), in a quarter of a box 128 long on six levels that follow it, each level at its own pace, for 120: every field finite; it moves forward throughout, across re-meshes; its speed in these coordinates, which starts at zero with the shift and rises as the shift grows, is over the last 20 within 25% of momentum over total mass, 0.284, and below it; the Hamiltonian constraint at the end no more than at t = 20; its horizon, found about the puncture as a surface of free shape every 5 from t = 20, has a mass constant within 1% and within 2% of the mass of the puncture in the data',
    async run(gpu) {
      const dx0 = 4;
      const P = 0.3;
      const origin: [number, number, number] = [-64, 0, 0];
      const by = bowenYork([{ m: 1, at: [0, 0, 0], p: [P, 0, 0] }]);
      const start: [number, number, number][] = [[0, 0, 0]];
      const mesh = Holes.mesh([2, 1, 1], start, 5, 32, dx0, origin);
      const m = await MetricBlocks.create(gpu.device, { dx0, origin, edges: ['outgoing', 'outgoing', 'mirror', 'outgoing', 'mirror', 'outgoing'], params: { sigma: 0.2 }, capacity: 2 * mesh.leaves.length }, mesh);
      m.set(by.data);
      await m.enableBins(0.25);
      const track = new Holes(m, start, 5, 32);
      track.bins = true;
      const dt = 0.5 * m.dxFinest;
      const series: string[] = [];
      const xs: number[] = [0];
      const hams: number[] = [];
      const masses: number[] = [];
      let guess: Float64Array | undefined;
      let n = await m.norms(0);
      for (let t = 5; t <= 120 && n.finite; t += 5) {
        for (let q = 0; q < 20; q++) await track.advance(dt, Math.round(0.25 / dt));
        n = await m.norms(0);
        xs.push(track.at[0][0]);
        hams.push(n.ham);
        // The horizon of a hole that moves is not a coordinate sphere about its puncture: its shape is found.
        const hz = await horizon(m, track.at[0], 0.2, 1.5, m.dxFinest, 40, 6, 12, guess ? { guess } : {});
        guess = hz.shape;
        if (t >= 20) masses.push(hz.converged ? hz.mass : NaN);
        series.push(`${t}: ${track.at[0][0].toFixed(3)} ${((xs[xs.length - 1] - xs[xs.length - 2]) / 5).toFixed(4)} ${n.ham.toExponential(2)} ${hz.mass.toFixed(4)} ${hz.converged ? hz.passes : 'no'}`);
      }
      const massLow = Math.min(...masses), massHigh = Math.max(...masses);
      const v = (xs[xs.length - 1] - xs[xs.length - 5]) / 20;
      const forward = xs.every((x, i) => i === 0 || x > xs[i - 1]);
      const expected = P / by.adm;
      m.destroy();
      return {
        pass: n.finite && forward && v < expected && v > 0.75 * expected && track.remeshes >= 4 && hams[hams.length - 1] <= hams[3] && massHigh - massLow < 0.01 * massLow && Math.abs(massLow / by.masses[0] - 1) < 0.02,
        metrics: { total_mass: by.adm, puncture_mass: by.masses[0], speed_expected: expected, speed_last_20: v, forward: String(forward), remeshes: track.remeshes, ham_at_20: hams[3], ham_end: hams[hams.length - 1], horizon_mass_least: massLow, horizon_mass_most: massHigh, 't: x, speed, ham, horizon mass, passes of the search': series.join('; ') },
      };
    },
  },
  {
    id: 'nr-half-turn',
    name: 'Evolving metric on blocks: two equal holes as one hole in half the space',
    criterion: "Two equal holes with opposite momenta are the same after half a turn about the axis between them, so the half y > 0 of the box holds all of it: its face y = 0 takes its ghost cells from the box itself, turned (gr/z4c_blocks.wgsl mb_src; the edge 'halfturn'). Holes of 0.5 at y = +-2 with momenta -+0.1 along x, five levels and a ball of finer cells, the half z > 0; run on the whole of x and y and on the half y > 0, to t = 3, with one timestep and with a pace for each level. The half has half the blocks; its mesh is the whole one's upper half; the fields at 300 points (the metric, the extrinsic curvature, the lapse and the shift; a third of the points below y = 0, where the half's are its own turned) agree within 2e-4 of 1 + their size; the Weyl tensor's psi4 on the sphere of radius 12 within 2% of its largest mode; the hole is at the same place within 1e-3; and the Hamiltonian constraint within 5%",
    async run(gpu) {
      const holes: Puncture[] = [
        { m: 0.5, at: [0, 2, 0], p: [-0.1, 0, 0] },
        { m: 0.5, at: [0, -2, 0], p: [0.1, 0, 0] },
      ];
      const by = bowenYork(holes, { h: 1 / 8 });
      const dx0 = 2, side = 32 * dx0, levels = 4;
      const zone = ball([0, 0, 0], 20, 2, dx0, [-side, -side, 0]);
      const zoneHalf = ball([0, 0, 0], 20, 2, dx0, [-side, 0, 0]);
      const metrics: Record<string, number | string> = {};
      let pass = true;
      for (const bins of [false, true]) {
        const runs: { m: MetricBlocks; track: Holes }[] = [];
        for (const half of [false, true]) {
          const origin: [number, number, number] = [-side, half ? 0 : -side, 0];
          const root: [number, number, number] = [4, half ? 2 : 4, 2];
          const at = (half ? [holes[0]] : holes).map((q) => [q.at[0], q.at[1], q.at[2]] as [number, number, number]);
          const mesh = Holes.mesh(root, at, levels, 16, dx0, origin, half ? zoneHalf : zone, 16, half ? 1 : -1);
          const m = await MetricBlocks.create(gpu.device, { dx0, origin, edges: ['outgoing', 'outgoing', half ? 'halfturn' : 'outgoing', 'outgoing', 'mirror', 'outgoing'], params: { sigma: 0.2 }, capacity: mesh.leaves.length + 40 }, mesh);
          m.set(by.data);
          const track = new Holes(m, at, levels, 16, half ? zoneHalf : zone);
          if (bins) {
            await m.enableBins(0.25);
            track.bins = true;
          }
          runs.push({ m, track });
        }
        const [whole, half] = runs;
        const blocks = `${whole.m.mesh.leaves.length} and ${half.m.mesh.leaves.length}`;
        // The half's mesh is the whole one's upper half.
        const shift = (l: number) => 2 << l;
        const key = (l: { level: number; x: number; y: number; z: number }, dy: number) => `${l.level},${l.x},${l.y + dy},${l.z}`;
        const upper = new Set(whole.m.mesh.leaves.filter((l) => l.y >= shift(l.level)).map((l) => key(l, 0)));
        const sameMeshes = upper.size === half.m.mesh.leaves.length && half.m.mesh.leaves.every((l) => upper.has(key(l, shift(l.level))));
        const dt = 0.5 * whole.m.dxFinest;
        for (const r of runs) for (let q = 0; q < 12; q++) await r.track.advance(dt, Math.round(0.25 / dt));
        const points: [number, number, number][] = [];
        for (let q = 0; q < 300; q++) {
          const r = q % 3 === 0 ? 3 : q % 3 === 1 ? 12 : 40;
          points.push([r * Math.sin(7.1 * q + 1), (q % 3 === 2 ? -1 : 1) * r * Math.abs(Math.sin(11.3 * q + 2)), r * Math.abs(Math.sin(13.7 * q + 3))]);
        }
        const [ga, gb] = await Promise.all(runs.map((r) => geometry(r.m, points)));
        let d = 0;
        for (const f of ['g', 'k', 'alpha', 'beta'] as const) for (let q = 0; q < ga[f].length; q++) d = Math.max(d, Math.abs(ga[f][q] - gb[f][q]) / (1 + Math.abs(ga[f][q])));
        const [pa, pb] = await Promise.all(runs.map((r) => psi4(r.m, 12)));
        const big = Math.max(...pa.map((c) => Math.hypot(c[0], c[1])));
        const dpsi = Math.max(...pa.map((c, q) => Math.hypot(c[0] - pb[q][0], c[1] - pb[q][1]))) / big;
        const [na, nb] = await Promise.all(runs.map((r) => r.m.norms(0)));
        const moved = Math.hypot(...[0, 1, 2].map((a) => whole.track.at[0][a] - half.track.at[0][a]));
        const name = bins ? 'a pace for each level' : 'one timestep';
        metrics[name] = `blocks ${blocks}; the half's mesh the whole's upper half: ${sameMeshes}; fields differ by ${d.toExponential(2)}; psi4 by ${dpsi.toExponential(2)} of ${big.toExponential(2)}; the hole at ${whole.track.at[0].map((v) => v.toFixed(4)).join(' ')} and ${half.track.at[0].map((v) => v.toFixed(4)).join(' ')}; Hamiltonian constraint ${na.ham.toExponential(3)} and ${nb.ham.toExponential(3)}`;
        pass &&= sameMeshes && d < 2e-4 && dpsi < 0.02 && moved < 1e-3 && Math.abs(nb.ham / na.ham - 1) < 0.05 && na.finite && nb.finite;
        for (const r of runs) r.m.destroy();
      }
      return { pass, metrics };
    },
  },
  {
    id: 'nr-puncture-worker',
    name: 'Evolving metric: black-hole data solved without holding the page',
    criterion: 'The conformal factor of punctures with momentum and spin is solved in a worker (gr/puncture_solve.ts). For one spinning hole the worker gives the numbers of the solve on the page exactly (the total mass, the mass of the hole, and the conformal factor at 50 points). For the two holes of nr-orbit, a minute of solving, the worker also samples the fields on the 1,480 blocks of nr-orbit: a timer of 20 ms on the page is never more than 250 ms late from the request until the blocks hold the data, the masses are the published 0.505 and 0.996 within 0.2%, and the Hamiltonian constraint on the blocks is below 1e-4',
    async run(gpu) {
      const one: Puncture[] = [{ m: 0.8, at: [0, 0, 0], s: [0, 0, 0.4] }];
      const here = bowenYork(one, { h: 1 / 8 });
      const there = await solvePuncturesOffThread(one, { h: 1 / 8 });
      let same = here.adm === there.adm && here.masses[0] === there.masses[0];
      for (let q = 0; q < 50; q++) {
        const x = 3 * Math.sin(7 * q + 1), y = 3 * Math.sin(11 * q + 2), z = 3 * Math.sin(13 * q + 3);
        same &&= here.psi(x, y, z) === there.psi(x, y, z);
      }
      const holes: Puncture[] = [
        { m: 0.483, at: [0, 3.257, 0], p: [-0.133, 0, 0] },
        { m: 0.483, at: [0, -3.257, 0], p: [0.133, 0, 0] },
      ];
      let last = performance.now(), late = 0, ticks = 0;
      const timer = setInterval(() => {
        const now = performance.now();
        late = Math.max(late, now - last - 20);
        last = now;
        ticks++;
      }, 20);
      const dx0 = 4, side = 48 * dx0;
      const origin: [number, number, number] = [-side, -side, 0];
      const mesh = Holes.mesh([6, 6, 3], holes.map((q) => [q.at[0], q.at[1], q.at[2]] as [number, number, number]), 7, 32, dx0, origin, ball([0, 0, 0], 48, 3, dx0, origin));
      const m = await MetricBlocks.create(gpu.device, { dx0, origin, edges: ['outgoing', 'outgoing', 'outgoing', 'outgoing', 'mirror', 'outgoing'], params: { sigma: 0.2 }, capacity: mesh.leaves.length }, mesh);
      const t0 = performance.now();
      const by = await solvePuncturesOffThread(holes, {}, m.layout);
      const solve = performance.now() - t0;
      const t1 = performance.now();
      const lateSolving = late;
      await m.setTexturesInParts(by.textures!);
      const written = performance.now() - t1;
      late = Math.max(late, performance.now() - last - 20);
      clearInterval(timer);
      const ham = (await m.norms(0)).ham;
      m.destroy();
      return {
        pass: same && late < 250 && ticks > 100 && ham < 1e-4 && Math.abs(by.masses[0] / 0.505 - 1) < 2e-3 && Math.abs(by.adm / 0.996 - 1) < 2e-3,
        metrics: { same_numbers_as_on_the_page: String(same), solve_and_sample_seconds: solve / 1000, hamiltonian_constraint_on_the_blocks: ham, timer_ticks: ticks, timer_latest_ms: late, timer_latest_before_the_data_came_back_ms: lateSolving, hole_mass: by.masses[0], total_mass: by.adm, blocks: mesh.leaves.length, data_handed_to_the_gpu_seconds: written / 1000 },
      };
    },
  },
  {
    id: 'nr-ghost-columns',
    name: 'Evolving metric on blocks: ghost cells under a coarser block, in two steps as directly',
    criterion: 'A ghost cell under a coarser leaf is formed in two steps (six coarse cells along the normal of the face summed for each column, then 6 x 6 columns: gr/z4c_blocks_pro.wgsl) and is the same number as formed from its 6^3 coarse cells directly, to rounding. On a periodic box with one block split (blocks of 8 and of 16 cells; a gauge wave), on the six levels about a hole in an octant, and on five levels about two holes off the block edges with a ball of finer cells around both (mirror below): every texel of every leaf with its ghost layers differs by less than 2e-5 of 1 + its size; after two steps the states differ by less than 1e-4 so measured; and the same for the two holes with a pace for each level. The ghost cells are held for a few layers of the atlas of blocks at a time (gr/z4c_blocks.ts window): with one layer at a time the states after the steps are the same numbers exactly as with every layer at once',
    async run(gpu) {
      const metrics: Record<string, number | string> = {};
      let worst = 0, worstStepped = 0, worstWindow = 0;
      const differ = (a: Float32Array, b: Float32Array) => {
        let d = 0;
        for (let q = 0; q < a.length; q++) {
          const e = Math.abs(a[q] - b[q]) / (1 + Math.max(Math.abs(a[q]), Math.abs(b[q])));
          if (!(e <= d)) d = e;
        }
        return d;
      };
      const cases: { name: string; cfg: Omit<Parameters<typeof MetricBlocks.create>[1], 'capacity'>; mesh: ReturnType<typeof buildMesh>; data: Data; dt: number; bins?: number }[] = [];
      for (const block of [8, 16]) {
        const dx0 = 1 / (2 * block);
        cases.push({ name: `periodic, blocks of ${block}`, cfg: { dx0, origin: [0, 0, 0], edges: PERIODIC, params: { slicing: 1, shift: 0 }, block }, mesh: buildMesh([2, 2, 2], 1, ball([0.25, 0.25, 0.25], 0.1, 1, dx0, [0, 0, 0], block), [true, true, true]), data: gaugeWave(0.1, 1, 0), dt: 0.125 * dx0 });
      }
      cases.push({ name: 'a hole in an octant', cfg: { dx0: 4, origin: [0, 0, 0], edges: OCTANT, params: { sigma: 0.2 } }, mesh: buildMesh([2, 2, 2], 5, nestedCubes([[0, 0, 0]], 32, 4, [0, 0, 0])), data: puncture(1), dt: 1 / 16 });
      {
        const at: [number, number, number][] = [[0.7, 3.3, 0], [-0.4, -3.1, 0]];
        const origin: [number, number, number] = [-96, -96, 0];
        const mesh = Holes.mesh([3, 3, 2], at, 5, 32, 4, origin, ball([1, 0, 0], 21, 3, 4, origin));
        const two = { cfg: { dx0: 4, origin, edges: ['outgoing', 'outgoing', 'outgoing', 'outgoing', 'mirror', 'outgoing'] as MetricConfig['edges'], params: { sigma: 0.2 } }, mesh, data: brillLindquist([{ m: 0.5, at: at[0] }, { m: 0.5, at: at[1] }]), dt: 1 / 16 };
        cases.push({ name: 'two holes', ...two }, { name: 'two holes, a pace for each level', ...two, bins: 0.25 });
      }
      for (const c of cases) {
        const made: MetricBlocks[] = [];
        // (The third: ghost cells held for one layer of the atlas's slots at a time, where the others hold every layer.)
        for (const [directGhosts, window] of [[false, 1000], [true, 1000], [false, 1]] as const) {
          const m = await MetricBlocks.create(gpu.device, { ...c.cfg, capacity: c.mesh.leaves.length, directGhosts, window }, c.mesh);
          m.set(c.data);
          if (c.bins) await m.enableBins(c.bins);
          made.push(m);
        }
        const [a, b, w] = made;
        let d = 0;
        if (!c.bins) {
          const ga = await a.readGhosted(), gb = await b.readGhosted();
          ga.forEach((t, q) => (d = Math.max(d, differ(t, gb[q]))));
          worst = Math.max(worst, d);
        }
        for (const m of made) {
          if (c.bins) m.stepBins(c.dt, 1);
          else m.step(c.dt, 2);
        }
        const e = differ(await a.read(), await b.read());
        const ew = differ(await a.read(), await w.read());
        worstWindow = Math.max(worstWindow, ew);
        worstStepped = Math.max(worstStepped, e);
        metrics[c.name] = `${c.mesh.leaves.length} blocks; ghost layers differ by ${c.bins ? 'not compared' : d.toExponential(2)}; states after the steps by ${e.toExponential(2)}; a window of one layer of ${w.window === a.window ? 'one' : a.window} differs by ${ew}`;
        for (const m of made) m.destroy();
      }
      return { pass: worst < 2e-5 && worstStepped < 1e-4 && worstWindow === 0, metrics: { ...metrics, worst, worst_after_steps: worstStepped, worst_between_windows: worstWindow } };
    },
  },
  {
    id: 'nr-profile',
    name: 'Evolving metric on blocks: where the time of a step goes',
    criterion: 'A measurement, not a check (it passes when the passes were timed and their times add up to between 0.5 and 2 times the time of the same steps untimed). GPU time by pass, each dispatch a timestamped pass of its own (gr/profile.ts), for: the hole of nr-blocks-hole with one timestep and with a pace for each level, and the start of nr-orbit (eight levels, a pace for each); for the orbit also what one unit of time costs beside the steps (the holes followed and the mesh rebuilt, the wave read, the constraints)',
    async run(gpu) {
      if (!gpu.device.features.has('timestamp-query')) return { pass: false, metrics: { note: 'this device has no timestamp queries' } };
      const metrics: Record<string, number | string> = {};
      let ok = true;
      const dx0 = 4;
      for (const bins of [false, true]) {
        const mesh = buildMesh([2, 2, 2], 5, nestedCubes([[0, 0, 0]], 32, dx0, [0, 0, 0]));
        const m = await MetricBlocks.create(gpu.device, { dx0, origin: [0, 0, 0], edges: OCTANT, params: { sigma: 0.2 }, capacity: mesh.leaves.length }, mesh);
        m.set(puncture(1));
        const dt = 0.5 * m.dxFinest;
        if (bins) await m.enableBins(0.5);
        const r = await profiled(gpu, m, () => (bins ? m.stepBins(dt, 8) : m.step(dt, 64)), 4);
        ok &&= r.ok;
        Object.assign(metrics, named(bins ? 'hole, a pace for each level' : 'hole, one timestep', r.metrics));
        m.destroy();
      }
      {
        const holes: Puncture[] = [
          { m: 0.483, at: [0, 3.257, 0], p: [-0.133, 0, 0] },
          { m: 0.483, at: [0, -3.257, 0], p: [0.133, 0, 0] },
        ];
        const by = bowenYork(holes);
        const side = 48 * dx0;
        const origin: [number, number, number] = [-side, -side, 0];
        const zone = ball([0, 0, 0], 48, 3, dx0, origin);
        const start: [number, number, number][] = holes.map((q) => [q.at[0], q.at[1], q.at[2]]);
        const mesh = Holes.mesh([6, 6, 3], start, 7, 32, dx0, origin, zone);
        const m = await MetricBlocks.create(gpu.device, { dx0, origin, edges: ['outgoing', 'outgoing', 'outgoing', 'outgoing', 'mirror', 'outgoing'], params: { sigma: 0.2 }, capacity: Math.ceil(1.25 * mesh.leaves.length) }, mesh);
        m.set(by.data);
        const track = new Holes(m, start, 7, 32, zone);
        const dt = 0.5 * m.dxFinest;
        await m.enableBins(0.25);
        track.bins = true;
        const perLevel: Record<number, number> = {};
        for (const l of mesh.leaves) perLevel[l.level] = (perLevel[l.level] ?? 0) + 1;
        const r = await profiled(gpu, m, () => m.stepBins(dt, 4), 1);
        ok &&= r.ok;
        Object.assign(metrics, named('orbit', r.metrics));
        metrics['orbit: blocks by level'] = Object.entries(perLevel).map(([l, c]) => `${l}: ${c}`).join(', ');
        // One unit of time as nr-orbit spends it: four advances of 1/4, the wave read twice, the lapse at the center twice.
        const done = () => gpu.device.queue.onSubmittedWorkDone();
        const wall = async (f: () => Promise<unknown>) => {
          await done();
          const t0 = performance.now();
          await f();
          await done();
          return performance.now() - t0;
        };
        const steps = await wall(async () => m.stepBins(dt, 4));
        const singly = await wall(async () => {
          for (let q = 0; q < 4; q++) {
            m.stepBins(dt, 1);
            await done();
          }
        });
        const advances = await wall(async () => {
          for (let q = 0; q < 4; q++) await track.advance(dt, Math.round(0.25 / dt));
        });
        const places = await wall(async () => {
          for (let q = 0; q < 8; q++) await geometry(m, track.at);
        });
        const rebuilt = await wall(async () => {
          for (let q = 0; q < 4; q++) Holes.mesh(m.mesh.root, track.at, 7, 32, dx0, origin, zone);
        });
        const wave = await wall(async () => {
          for (let q = 0; q < 2; q++) await psi4(m, 40);
        });
        const lapse = await wall(async () => {
          for (let q = 0; q < 2; q++) await geometry(m, [[0, 0, 0]]);
        });
        // A new mesh (the holes half a finest block on, and back), each with the step after it.
        const meshes = [0.5, 0, 0.5, 0].map((d) => Holes.mesh(m.mesh.root, track.at.map((q) => [q[0] + d, q[1], q[2]] as [number, number, number]), 7, 32, dx0, origin, zone));
        const moved: string[] = [];
        for (const next of meshes) {
          const g0 = m.bindGroups;
          const a = await wall(async () => m.remesh(next));
          const t0 = performance.now();
          m.stepBins(dt, 1);
          const encode = performance.now() - t0;
          await done();
          const b = performance.now() - t0;
          const c = await wall(async () => m.stepBins(dt, 1));
          moved.push(`${a.toFixed(0)} then a step of ${b.toFixed(0)} (${encode.toFixed(0)} to record it, ${m.bindGroups - g0} bind groups made, ${next.leaves.length} blocks) and one of ${c.toFixed(0)}`);
        }
        metrics['orbit, a new mesh four times (ms of wall time)'] = moved.join('; ');
        const norms = await wall(() => m.norms(0));
        const hz = await wall(() => horizon(m, track.at[0], 0.1, 1, m.dxFinest));
        metrics['orbit, a unit of time (ms of wall time)'] = `the steps alone ${steps.toFixed(0)} (${singly.toFixed(0)} waited for one at a time); the four advances ${advances.toFixed(0)} with ${track.remeshes} new meshes (${m.mesh.leaves.length} blocks after them), of which the holes' places read eight times ${places.toFixed(0)} and the mesh formed four times on the CPU ${rebuilt.toFixed(0)}; the wave read twice ${wave.toFixed(0)}; the lapse at the center twice ${lapse.toFixed(0)}; the constraints once (every ten) ${norms.toFixed(0)}; a horizon once (rarely) ${hz.toFixed(0)}`;
        m.destroy();
      }
      return { pass: ok, metrics };
    },
  },
  {
    id: 'nr-orbit',
    name: 'Evolving metric on blocks: two black holes orbit and merge',
    criterion: 'Two equal holes without spin in orbit, run R1 of Bruegmann et al. (2008): punctures of mass parameter 0.483 at y = +-3.257 with momenta -+0.133 along x (Bowen-York data from reference/bowen_york.ts: each hole 0.505, total mass 0.996 as published), the half z > 0 of a box of side 384, eight levels that follow the holes (cells of 1/32 at them) and cells of 1/2 out to 48, each level at its own pace, to t = 300: every field finite and the Hamiltonian constraint below 1e-4 throughout; each hole has its mass within 0.5% at t = 20; the holes turn between 1.7 and 2.2 times before the lapse at the center falls below 0.3 (published: about 1.8 orbits); the energy radiated in l = 2 through the sphere of radius 40 within 5% of the published 3.52% of the mass; the angular momentum left inside radius 8 within 2% of the published 0.634, and with the mass less the energy radiated a spin within 2% of the published 0.688; the spin the frequency of the ring-down gives within 4% of it; the horizon of the hole left is found at the end (a surface of free shape: gr/z4c_holes.ts horizon), its mass from area and angular momentum within 1% of the mass less the energy radiated and its spin within 1% of 0.688. The merger is late: |psi4_22| at 40 peaks no more than 16% after the published 203.9 (it peaks at 232.5 at this resolution: reported, and bounded, not matched)',
    async run(gpu) {
      const r = await orbit(gpu, { dx0: 4, levels: 7, tEnd: 300, bins: true });
      const spin = r.J8 / r.mf ** 2;
      return {
        pass: r.finite && r.hamMax < 1e-4 && Math.abs(r.mass0 / r.by.masses[0] - 1) < 5e-3 && r.orbitsAtLapse > 1.7 && r.orbitsAtLapse < 2.2
          && Math.abs((100 * r.E) / 3.52 - 1) < 0.05 && Math.abs(r.J8 / 0.634 - 1) < 0.02 && Math.abs(spin / 0.688 - 1) < 0.02 && Math.abs(r.jRing / 0.688 - 1) < 0.04
          && r.peakAt > 203.9 && r.peakAt < 1.16 * 203.9 && r.horizonFound && Math.abs(r.massEnd / r.mf - 1) < 0.01 && Math.abs(r.spin / 0.688 - 1) < 0.01,
        metrics: { ...r.metrics, final_spin_from_angular_momentum_inside_8: spin, published: 'orbits 1.8, peak of psi4_22 at 40 at 203.9, radiated 3.52%, J 0.634, spin 0.688' },
      };
    },
  },
  {
    id: 'nr-orbit-half',
    name: 'Evolving metric on blocks: the orbit and merger in half the space',
    criterion: "The run of nr-orbit on the half y > 0 of its box, the face y = 0 a half turn (nr-half-turn): half the blocks, and GPU memory below 2.5 GB (reported). Every field finite and the Hamiltonian constraint below 1e-4; and what nr-orbit measures the same as there, within its own bounds: between 1.7 and 2.2 orbits before the lapse at the center falls below 0.3, the energy radiated in l = 2 within 5% of 3.52% of the mass, the angular momentum inside radius 8 within 2% of 0.634, |psi4_22| at 40 peaking no more than 16% after 203.9, and the horizon of the hole left found, its spin within 1% of 0.688",
    async run(gpu) {
      const r = await orbit(gpu, { dx0: 4, levels: 7, tEnd: 300, bins: true, half: true });
      return {
        pass: r.finite && r.hamMax < 1e-4 && r.orbitsAtLapse > 1.7 && r.orbitsAtLapse < 2.2 && Math.abs(r.E / 0.0352 - 1) < 0.05 && Math.abs(r.J8 / 0.634 - 1) < 0.02
          && r.peakAt > 203.9 && r.peakAt < 1.16 * 203.9 && r.horizonFound && Math.abs(r.spin / 0.688 - 1) < 0.01 && (r.metrics.gpu_memory_gb as number) < 2.5,
        metrics: r.metrics,
      };
    },
  },
  {
    id: 'nr-orbit-fine',
    name: 'Evolving metric on blocks: the orbit of nr-orbit with cells half the size at the holes',
    criterion: 'The run of nr-orbit on nine levels (cells of 1/64 at the holes), to t = 280: every field finite, the Hamiltonian constraint (the punctures included) below 2e-3 throughout and below 1e-4 at the end; the holes turn between 1.7 and 2.0 times before the lapse at the center falls below 0.3, which it does within 10 of t = 160 (published: about 1.8 orbits, merger at roughly 160); |psi4_22| at 40 peaks after the published 203.9 by no more than 8% (at 217: 232.5 with cells twice the size, so the lateness of nr-orbit is resolution, and halves with the cell); the energy radiated in l = 2 within 2% of the published 3.52%; the angular momentum left inside radius 8 within 1% of the published 0.634, and the spin it gives with the mass less the energy radiated within 1% of 0.688; the spin from the frequency of the ring-down within 4%',
    async run(gpu) {
      const r = await orbit(gpu, { dx0: 4, levels: 8, tEnd: 280, bins: true });
      const spin = r.J8 / r.mf ** 2;
      return {
        pass: r.finite && r.hamMax < 2e-3 && Number(r.metrics.ham_end) < 1e-4 && r.orbitsAtLapse > 1.7 && r.orbitsAtLapse < 2.0 && Math.abs(r.tLapse - 160) < 10
          && r.peakAt > 203.9 && r.peakAt < 1.08 * 203.9 && Math.abs((100 * r.E) / 3.52 - 1) < 0.02 && Math.abs(r.J8 / 0.634 - 1) < 0.01 && Math.abs(spin / 0.688 - 1) < 0.01
          && Math.abs(r.jRing / 0.688 - 1) < 0.04,
        metrics: { ...r.metrics, final_spin_from_angular_momentum_inside_8: spin, published: 'orbits 1.8, merger at roughly 160, peak of psi4_22 at 40 at 203.9, radiated 3.52%, J 0.634, spin 0.688' },
      };
    },
  },
];

const named = (name: string, m: Record<string, number | string>) => Object.fromEntries(Object.entries(m).map(([k, v]) => [`${name}: ${k}`, v]));

/**
 * `run` (steps over `time` of the simulation) three times: to warm up, timed from the page,
 * and with each dispatch a timed pass of its own. The times by pass, by what the pass does
 * and by the bin stepped, in ms for a unit of the simulation's time.
 */
async function profiled(gpu: Gpu, m: MetricBlocks, run: () => void, time: number) {
  const done = () => gpu.device.queue.onSubmittedWorkDone();
  run();
  await done();
  const s0 = m.binSteps, n0 = m.steps;
  const t0 = performance.now();
  run();
  await done();
  const wall = performance.now() - t0;
  const blockSteps = m.binSteps > s0 ? m.binSteps - s0 : (m.steps - n0) * m.mesh.leaves.length;
  const prof = new PassProfile(gpu.device);
  m.profile = prof;
  const t1 = performance.now();
  run();
  await done();
  const split = performance.now() - t1;
  const r = await prof.report();
  m.profile = null;
  prof.destroy();
  const line = (x: { ms: number; passes: number; texels: number }) => `${(x.ms / time).toFixed(1)} ms (${((100 * x.ms) / r.ms).toFixed(1)}%), ${Math.round(x.passes / time)} passes, ${(x.texels ? (1e6 * x.ms) / x.texels : 0).toFixed(2)} ns a texel`;
  const group = (key: (row: ProfileRow) => string) => {
    const g = new Map<string, { ms: number; passes: number; texels: number }>();
    for (const row of r.rows) {
      const k = key(row);
      const e = g.get(k) ?? { ms: 0, passes: 0, texels: 0 };
      e.ms += row.ms;
      e.passes += row.passes;
      e.texels += row.texels;
      g.set(k, e);
    }
    return [...g.entries()].sort((a, b) => b[1].ms - a[1].ms).map(([k, e]) => `${k}: ${line(e)}`).join('; ');
  };
  const metrics: Record<string, number | string> = {
    blocks: m.mesh.leaves.length,
    'block-steps for a unit of time': blockSteps / time,
    'wall ms for a unit of time, untimed': wall / time,
    'wall ms for a unit of time, each dispatch its own pass': split / time,
    'GPU ms for a unit of time, the passes added': r.ms / time,
    'million cell updates a second (untimed)': (blockSteps * m.block ** 3) / wall / 1e3,
    'by what the pass does': group((row) => row.label.replace(/^.*: /, '')),
  };
  if (r.rows.some((row) => row.label.includes(': '))) {
    metrics['by the bin stepped'] = group((row) => row.label.replace(/: .*$/, ''));
    metrics['by pass'] = r.rows.map((row) => `${row.label}: ${line(row)}`).join('; ');
  }
  return { ok: r.ms > 0.5 * wall && r.ms < 2 * wall, metrics };
}

/**
 * The hole of nr-blocks-hole: M = 1 in an octant of side 128 on six levels, for 200. With
 * `bins` each level steps at its own pace, none by more than 1/2.
 */
async function oneHole(gpu: Gpu, bins: boolean, dtMax = 0.5, tEnd = 200) {
  const dx0 = 4;
  const mesh = buildMesh([2, 2, 2], 5, nestedCubes([[0, 0, 0]], 32, dx0, [0, 0, 0]));
  const m = await MetricBlocks.create(gpu.device, { dx0, origin: [0, 0, 0], edges: OCTANT, params: { sigma: 0.2 }, capacity: mesh.leaves.length }, mesh);
  m.set(puncture(1));
  const dt = 0.5 * m.dxFinest;
  if (bins) await m.enableBins(dtMax);
  let hamMax = 0;
  let last = await m.norms(2);
  let massWorst = 0, massEnd = NaN;
  const series: string[] = [];
  const t0 = performance.now();
  for (let t = 20; t <= tEnd && last.finite; t += 20) {
    if (bins) m.stepBins(dt, Math.round(20 / m.binsDt(dt)));
    else m.step(dt, Math.round(20 / dt));
    last = await m.norms(2);
    hamMax = Math.max(hamMax, last.ham);
    const h = await horizon(m, [0, 0, 0], 0.3, 2.5, m.dxFinest);
    massWorst = Math.max(massWorst, Math.abs(h.mass - 1));
    massEnd = h.mass;
    series.push(`${t}: ${last.ham.toExponential(2)} ${h.mass.toFixed(4)} ${h.radius.toFixed(3)}`);
  }
  const seconds = (performance.now() - t0) / 1000;
  const out = {
    finite: last.finite, hamMax, ham: last.ham, massWorst, massEnd, seconds, blockSteps: bins ? m.binSteps : m.steps * mesh.leaves.length,
    metrics: { blocks: mesh.leaves.length, levels: 6, ham_max: hamMax, ham_end: last.ham, horizon_mass_worst: massWorst, alpha_min: last.alphaMin, 't: ham, horizon mass, horizon radius': series.join('; '), t: m.t, steps: m.steps, seconds, slowest_step: bins ? m.binsDt(dt) : dt, block_steps: bins ? m.binSteps : m.steps * mesh.leaves.length, cell_updates_per_s: ((bins ? m.binSteps : m.steps * mesh.leaves.length) * m.block ** 3) / seconds },
  };
  m.destroy();
  return out;
}

/** nr-head-on's measures of a run of headOn, against Sperhake (2007) and the ring-down of a hole. */
function headOnAgainstPublished(r: Awaited<ReturnType<typeof headOn>>) {
  const energy = radiated(r.t, r.psi, 40);
  const E = energy[energy.length - 1];
  // The ring-down starts some 10 M after the peak of the wave.
  let peak = 0;
  r.psi.forEach((v, i) => Math.abs(v[0]) > Math.abs(r.psi[peak][0]) && (peak = i));
  const fit = ringdown(r.t, r.psi.map((v) => v[0]), r.t[peak] + 6, r.t[peak] + 46);
  const mf = 1 - E;
  const m = {
    radiated_percent: 100 * E, published_percent: 0.0553, ringdown_M_omega: fit.omega * mf, ringdown_M_decay: fit.decay * mf, ringdown_misfit: fit.residual, peak_t: r.t[peak], peak_psi4: r.psi[peak][0],
    hole_mass_start: r.mass0, final_mass: r.massEnd, final_mass_expected: mf, merged_at: r.merged, imaginary_max: r.imMax, m2_max: r.m2Max, ham_max: r.hamMax, ham_end: r.hamEnd, remeshes: r.remeshes, blocks: r.blocks, steps: r.steps, block_steps: r.blockSteps, seconds: r.seconds,
  };
  return { pass: r.finite && Math.abs(m.radiated_percent / 0.0553 - 1) < 0.1 && Math.abs(m.ringdown_M_omega / 0.3737 - 1) < 0.05 && Math.abs(m.ringdown_M_decay / 0.089 - 1) < 0.1 && Math.abs(m.final_mass / mf - 1) < 0.03 && Math.abs(m.hole_mass_start / 0.5145 - 1) < 0.03 && m.imaginary_max < 1e-3 * Math.abs(m.peak_psi4) && m.m2_max < 1e-2 * Math.abs(m.peak_psi4), metrics: m };
}

interface HeadOn { dx0: number; root: number; levels: number; reach: number; z: number; zone: number; zoneLevel: number; rEx: number; tEnd: number; block?: number; fixed?: boolean; bins?: boolean }
/**
 * Two black holes of mass parameter 1/2 at rest at z = o.z and z = -o.z (Brill-Lindquist data), in
 * the octant x, y, z > 0 of a box whose side is `root` blocks of cells of dx0, the mesh nested
 * about the hole as it falls (levels below the root, each reaching `reach` of its cells) and
 * cells of the root's over 2^zoneLevel within o.zone of the origin for the wave. psi4's l = 2,
 * m = 0 part at rEx every M/2.
 */
async function headOn(gpu: Gpu, o: HeadOn) {
  const origin: [number, number, number] = [0, 0, 0];
  const block = o.block ?? BLOCK;
  const zone = ball(origin, o.zone, o.zoneLevel, o.dx0, origin, block);
  const start: [number, number, number][] = [[0, 0, o.z]];
  const root: [number, number, number] = [o.root, o.root, o.root];
  const mesh = Holes.mesh(root, start, o.levels, o.reach, o.dx0, origin, zone, block);
  const m = await MetricBlocks.create(gpu.device, { dx0: o.dx0, origin, edges: OCTANT, params: { sigma: 0.2 }, capacity: Math.ceil(1.3 * mesh.leaves.length), block }, mesh);
  m.set(brillLindquist([{ m: 0.5, at: [0, 0, o.z] }, { m: 0.5, at: [0, 0, -o.z] }]));
  const holes = new Holes(m, start, o.levels, o.reach, zone);
  holes.fixed = !!o.fixed;
  const dt = 0.5 * m.dxFinest;
  if (o.bins) {
    await m.enableBins(0.25);
    holes.bins = true;
  }
  const t0 = performance.now();
  const t: number[] = [];
  const psi: [number, number][] = [];
  let imMax = 0, m2Max = 0, hamMax = 0, mass0 = NaN, merged = NaN;
  let n = await m.norms(0);
  for (let q = 1; q <= 2 * o.tEnd && n.finite; q++) {
    for (let h = 0; h < 2; h++) await holes.advance(dt, Math.round(0.25 / dt));
    const modes = await psi4(m, o.rEx);
    t.push(0.5 * q);
    psi.push(modes[2]);
    imMax = Math.max(imMax, Math.abs(modes[2][1]));
    m2Max = Math.max(m2Max, Math.hypot(...modes[0]), Math.hypot(...modes[1]), Math.hypot(...modes[3]), Math.hypot(...modes[4]));
    if (q % 20 === 0) {
      n = await m.norms(0);
      hamMax = Math.max(hamMax, n.ham);
      if (q === 20) mass0 = (await horizon(m, holes.at[0], 0.1, 1, m.dxFinest)).mass;
      // One horizon about both, once there is one.
      if (Number.isNaN(merged) && (await horizon(m, origin, 0.2, 2.5, m.dxFinest)).found > 0.99) merged = 0.5 * q;
      console.log(`head-on t ${0.5 * q} z ${holes.at[0][2].toFixed(3)} ham ${n.ham.toExponential(2)} blocks ${m.mesh.leaves.length} wall ${((performance.now() - t0) / 1000).toFixed(0)} s`);
    }
  }
  const massEnd = (await horizon(m, origin, 0.2, 2.5, m.dxFinest)).mass;
  const out = { t, psi, imMax, m2Max, hamMax, hamEnd: n.ham, mass0, massEnd, merged, finite: n.finite, remeshes: holes.remeshes, blocks: m.mesh.leaves.length, steps: m.steps, blockSteps: o.bins ? m.binSteps : m.steps * m.mesh.leaves.length, seconds: (performance.now() - t0) / 1000 };
  m.destroy();
  return out;
}

/**
 * Run R1 of Baker et al. (2006) as Bruegmann et al. (2008, section VI) ran it: two punctures of
 * mass parameter 0.483 at y = 3.257 and -3.257 with momenta -0.133 and 0.133 along x (Bowen-York
 * data; each hole 0.505, the total 0.996), in the half z > 0 of a box of side 96 dx0 about them:
 * cells of dx0 / 8 within 48 of the origin for the wave, and levels nested about each hole down
 * to dx0 / 2^levels. psi4's l = 2 parts at 40 every half.
 */
/** `half`: the half y > 0 of the box, its face y = 0 a half turn (the holes are equal). */
async function orbit(gpu: Gpu, o: { dx0: number; levels: number; tEnd: number; h?: number; bins?: boolean; half?: boolean }) {
  const holes: Puncture[] = [
    { m: 0.483, at: [0, 3.257, 0], p: [-0.133, 0, 0] },
    { m: 0.483, at: [0, -3.257, 0], p: [0.133, 0, 0] },
  ];
  const t00 = performance.now();
  const by = bowenYork(holes, { h: o.h ?? 1 / 16 });
  const solveSeconds = (performance.now() - t00) / 1000;
  const side = 48 * o.dx0;
  const origin: [number, number, number] = [-side, o.half ? 0 : -side, 0];
  const zone = ball([0, 0, 0], 48, 3, o.dx0, origin);
  const start: [number, number, number][] = (o.half ? [holes[0]] : holes).map((q) => [q.at[0], q.at[1], q.at[2]]);
  const root: [number, number, number] = [6, o.half ? 3 : 6, 3];
  const mesh = Holes.mesh(root, start, o.levels, 32, o.dx0, origin, zone, 16, o.half ? 1 : -1);
  // (The mesh grows by a ninth when the holes first move, and little after.)
  const capacity = Math.ceil(1.2 * mesh.leaves.length);
  const m = await MetricBlocks.create(gpu.device, { dx0: o.dx0, origin, edges: ['outgoing', 'outgoing', o.half ? 'halfturn' : 'outgoing', 'outgoing', 'mirror', 'outgoing'], params: { sigma: 0.2 }, capacity }, mesh);
  m.set(by.data);
  const track = new Holes(m, start, o.levels, 32, zone);
  const dt = 0.5 * m.dxFinest;
  if (o.bins) {
    // Each level at its own pace, none by more than 1/4 (half a cell of the wave's zone).
    await m.enableBins(0.25);
    track.bins = true;
  }
  const t0 = performance.now();
  const t: number[] = [];
  const psi: [number, number][][] = [];
  const path: string[] = [];
  const seen: string[] = [];
  let angle = Math.PI / 2, turned = 0;
  let merged = NaN, orbitsAtMerger = NaN, tLapse = NaN, orbitsAtLapse = NaN, hamMax = 0, mass0 = NaN;
  let n = await m.norms(0);
  let blocksMost = m.mesh.leaves.length;
  const ham0 = n.ham;
  const center: [number, number, number] = [0, 0, 0];
  for (let q = 1; q <= 2 * o.tEnd && n.finite; q++) {
    for (let h = 0; h < 2; h++) await track.advance(dt, Math.round(0.25 / dt));
    const modes = await psi4(m, 40);
    t.push(0.5 * q);
    psi.push(modes);
    const [x, y] = track.at[0];
    if (Number.isNaN(tLapse)) {
      const a = Math.atan2(y, x);
      let d = a - angle;
      // (In half the space the hole followed is whichever of the two is in it: half a turn apart.)
      const whole = o.half ? Math.PI : 2 * Math.PI;
      d -= whole * Math.round(d / whole);
      turned += d;
      angle = a;
    }
    if (Number.isNaN(tLapse) && (await geometry(m, [center])).alpha[0] < 0.3) {
      tLapse = 0.5 * q;
      orbitsAtLapse = turned / (2 * Math.PI);
    }
    if (q % 20 === 0) {
      n = await m.norms(0);
      hamMax = Math.max(hamMax, n.ham);
      blocksMost = Math.max(blocksMost, m.mesh.leaves.length);
      if (q === 40) mass0 = (await horizon(m, track.at[0], 0.1, 1, m.dxFinest)).mass;
      const sep = o.half ? 2 * Math.hypot(track.at[0][0], track.at[0][1]) : Math.hypot(track.at[0][0] - track.at[1][0], track.at[0][1] - track.at[1][1]);
      if (sep < 2.5) {
        const c = await horizon(m, center, 0.2, 2.5, m.dxFinest, 40, 8, 16);
        seen.push(`${0.5 * q}: ${c.found.toFixed(2)} ${c.radius.toFixed(3)} ${c.mass.toFixed(4)} ${c.spin[2].toFixed(4)}`);
        if (Number.isNaN(merged) && c.found > 0.99) {
          merged = 0.5 * q;
          orbitsAtMerger = turned / (2 * Math.PI);
        }
      }
      path.push(`${0.5 * q}: ${x.toFixed(2)} ${y.toFixed(2)} ${(turned / (2 * Math.PI)).toFixed(2)} ${n.ham.toExponential(1)}`);
      console.log(`orbit t ${0.5 * q} hole ${x.toFixed(3)} ${y.toFixed(3)} turns ${(turned / (2 * Math.PI)).toFixed(3)} ham ${n.ham.toExponential(2)} blocks ${m.mesh.leaves.length} wall ${((performance.now() - t0) / 1000).toFixed(0)} s`);
    }
  }
  const last = await horizon(m, center, 0.2, 2.5, m.dxFinest, 60, 8, 16);
  const J = last.spin[2];
  // The angular momentum inside coordinate spheres, at the end.
  const inside: string[] = [];
  let J8 = NaN;
  for (const r of [1.5, 2, 4, 8, 16, 30]) {
    const v = (await angularMomentum(m, center, r))[2];
    if (r === 8) J8 = v;
    inside.push(`${r}: ${v.toFixed(4)}`);
  }
  const massEnd = Math.sqrt(last.mass ** 2 + (J * J) / (4 * last.mass ** 2));
  // The wave: l = 2, m = 2 at 40.
  const p22 = psi.map((v) => v[4]);
  const amp = p22.map((v) => Math.hypot(v[0], v[1]));
  let peak = 0;
  // (The burst the data starts with is not the merger's: the peak is looked for after t = 80.)
  amp.forEach((v, i) => t[i] > 80 && v > amp[peak] && (peak = i));
  let E = 0;
  const each: number[] = [];
  for (let mm = 0; mm < 5; mm++) {
    const e = radiated(t, psi.map((v) => v[mm]), 40);
    each.push(e[e.length - 1]);
    E += e[e.length - 1];
  }
  const fit = ringdown(t, p22.map((v) => v[0]), t[peak] + 10, t[peak] + 50, [0.53, 0.08]);
  // Berti, Cardoso & Will (2006): M omega_22 = 1.5251 - 1.1568 (1 - j)^0.1292.
  const mf = by.adm - E;
  const jRing = 1 - ((1.5251 - fit.omega * mf) / 1.1568) ** (1 / 0.1292);
  const seconds = (performance.now() - t0) / 1000;
  const k = Math.max(1, Math.floor(t.length / 60));
  const metrics = {
    finite: String(n.finite), total_mass: by.adm, hole_mass_data: by.masses[0], solver_seconds: solveSeconds, solver_points: by.n.join(' x '), solver_passes: by.passes,
    finest_cell: m.dxFinest, blocks: m.mesh.leaves.length, blocks_most: blocksMost, capacity, gpu_memory_gb: MetricBlocks.bytes(capacity, !!o.bins) / 2 ** 30, steps: m.steps, seconds, block_steps: o.bins ? m.binSteps : m.steps * m.mesh.leaves.length, remeshes: track.remeshes,
    hole_mass_at_20: mass0, orbits_at_merger: orbitsAtMerger, common_horizon_at: merged, lapse_below_0_3_at: tLapse, orbits_by_then: orbitsAtLapse, peak_psi4_22_at: t[peak], peak_psi4_22: amp[peak],
    radiated_percent_l2: (100 * E) / by.adm, radiated_by_m: each.map((v) => ((100 * v) / by.adm).toFixed(4)).join(', '),
    final_areal_mass: last.mass, final_angular_momentum: J, final_mass: massEnd, final_spin: J / (massEnd * massEnd), final_mass_expected: mf,
    ringdown_M_omega: fit.omega * mf, ringdown_M_decay: fit.decay * mf, ringdown_misfit: fit.residual, final_spin_from_ringdown: jRing,
    final_horizon_found: last.found, final_horizon_radius: last.radius, 'radius: angular momentum inside at the end': inside.join('; '), angular_momentum_inside_8: J8,
    't: horizon about the center: found, radius, areal mass, angular momentum': seen.join('; '),
    ham0, ham_max: hamMax, ham_end: n.ham,
    't: x, y of one hole, turns, ham': path.join('; '),
    't: |psi4_22| at 40': t.map((tt, i) => `${tt}: ${amp[i].toExponential(2)}`).filter((_, i) => i % k === 0).join('; '),
  };
  m.destroy();
  return { metrics, t, psi, merged, orbitsAtMerger, tLapse, peakAt: t[peak], E: E / by.adm, spin: J / (massEnd * massEnd), massEnd, horizonFound: last.converged, finite: n.finite, jRing, J8, mf, orbitsAtLapse, hamMax, mass0, by };
}

/** G M_sun / c^3 in seconds: a frequency in the star's units (G = c = M_sun = 1) is this many hertz. */
const SUN_S = 4.925491e-6;

interface StarRun {
  /** Pressure as a fraction of the equilibrium's (below 1: the star is pushed inward). */
  pressure?: number;
  /** Gas where the lapse is below this is replaced by gas at the floors. */
  lapseFloor?: number;
  /** Steps between samples. */
  every?: number;
  /** The step over the cell size (0.25). */
  courant?: number;
  /** One octant, the star's center at the box's corner (`box` is then the octant's side). */
  octant?: boolean;
  /** Look for a horizon between these radii once the least lapse is below 0.15, every so many samples. */
  horizon?: { rMin: number; rMax: number; every: number };
}

/**
 * A star in equilibrium (reference/tov.ts: p = K rho^2) in isotropic coordinates, gas and
 * metric evolved together (gr/coupled.ts), in a box of side `box` with n cells a side, to time
 * t: the history of the central density and the lapse, the constraints, the rest mass.
 */
async function starRun(gpu: Parameters<TestDef['run']>[0], rhoC: number, n: number, box: number, t: number, o: StarRun = {}) {
  const K = 100;
  const star = tov(rhoC, K, 2);
  const air = 1e-8 * rhoC;
  const dx = box / n;
  const dt = (o.courant ?? 0.25) * dx;
  const pf = o.pressure ?? 1;
  const pr = {
    id: 'nr-star', label: 'nr-star', blurb: '', eos: 'ideal', eosParams: { gamma: 2 }, bcLo: all(OUTFLOW), bcHi: all(OUTFLOW), gravity: 'off', G: 0, box, tEnd: 1e30, supports2d: false,
    symmetry: { axes: [true, true, true] },
    init: () => (x: number, y: number, z: number) => {
      const q = star.at(Math.hypot(x, y, z));
      const rho = Math.max(q.rho, air);
      return { rho, vx: 0, vy: 0, vz: 0, p: pf * K * rho * rho };
    },
  } as unknown as Problem;
  const field: MetricField = (x, y, z) => {
    const q = star.at(Math.hypot(x, y, z));
    return conformallyFlat(q.alpha, q.psi);
  };
  const data: Data = (x, y, z, out) => {
    const q = star.at(Math.hypot(x, y, z));
    out[CHI] = q.psi ** -4 - 1;
    out[AL] = q.alpha - 1;
  };
  const cfg: Partial<SimConfig> = {
    relativity: 'general', metric: { mass: 0, stored: field, evolving: true, lapseFloor: o.lapseFloor ?? 0 }, dtMax: Math.fround(dt),
    ...(o.octant ? { symmetry: [true, true, true] as [boolean, boolean, boolean] } : {}),
    riemann: 'hllc', limiter: 'mc', cfl: 0.8, ndim: 3, rhoFloor: 1e-3 * air, pFloor: 1e-6 * K * air * air,
  };
  return withSim(gpu, pr, n, cfg, async (sim) => {
    if (Math.abs(sim.dx / dx - 1) > 1e-6) throw new Error(`nr-star: the gas has cells of ${sim.dx}, the metric of ${dx}`);
    const metric = await MetricGpu.create(gpu.device, o.octant
      ? { n: [n, n, n], dx, origin: [0, 0, 0], edges: ['mirror', 'outgoing', 'mirror', 'outgoing', 'mirror', 'outgoing'], matter: true }
      : { n: [n, n, n], dx, origin: [-box / 2, -box / 2, -box / 2], edges: ['outgoing', 'outgoing', 'outgoing', 'outgoing', 'outgoing', 'outgoing'], matter: true });
    metric.set(data);
    const run = await GasAndMetric.create(sim, metric, dt, 2);
    const psi6 = star.at(0).psi ** 6;
    const h = n / 2;
    const sample = async () => {
      const { u1 } = await sim.readState();
      // The eight cells about the center (an octant: the one at it): D = sqrt(gamma) rho W there (against the star's own sqrt(gamma)).
      let c = 0;
      for (let q = 0; q < 8; q++) c += o.octant ? u1[0] : u1[4 * (h - 1 + (q & 1) + n * (h - 1 + ((q >> 1) & 1) + n * (h - 1 + (q >> 2))))];
      let m = 0;
      for (let q = 0; q < n * n * n; q++) m += u1[4 * q];
      return { rho: c / 8 / psi6, m };
    };
    const first = await sample();
    const n0 = await metric.norms();
    const ts: number[] = [];
    const rc: number[] = [];
    const lapse: number[] = [];
    const ham: number[] = [];
    const holes: { t: number; mass: number; radius: number; found: number }[] = [];
    let mass = first.m;
    let finite = true;
    const every = o.every ?? 20;
    const t0 = performance.now();
    while (run.t < t && finite) {
      run.step(every);
      const q = await sample();
      const nn = await metric.norms();
      finite = nn.finite && Number.isFinite(q.rho);
      ts.push(run.t);
      rc.push(q.rho / first.rho - 1);
      lapse.push(nn.alphaMin);
      ham.push(nn.ham);
      mass = q.m;
      if (o.horizon && nn.alphaMin < 0.15 && ts.length % o.horizon.every === 0) {
        const hz = await horizon(await metric.snapshot(), [0, 0, 0], o.horizon.rMin, o.horizon.rMax, dx);
        holes.push({ t: run.t, mass: hz.mass, radius: hz.radius, found: hz.found });
      }
    }
    const seconds = (performance.now() - t0) / 1000;
    const d = await sim.diagnostics();
    metric.destroy();
    return { star, ts, rc, lapse, ham, holes, ham0: n0.ham, lapse0: n0.alphaMin, mass: mass / first.m - 1, finite, seconds, steps: run.steps, tGas: d.t, tRun: run.t, dx };
  });
}

/** The peaks of the least-squares spectrum of y(t), detrended, between angular frequencies w0 and w1: (w, amplitude), largest first. */
function spectrumPeaks(ts: number[], ys: number[], w0: number, w1: number, dw: number): [number, number][] {
  const mean = ys.reduce((a, b) => a + b, 0) / ys.length;
  const tm = ts.reduce((a, b) => a + b, 0) / ts.length;
  let slope = 0, den = 0;
  ts.forEach((tt, i) => { slope += (tt - tm) * (ys[i] - mean); den += (tt - tm) ** 2; });
  slope /= den;
  const y = ys.map((v, i) => v - mean - slope * (ts[i] - tm));
  const pw: [number, number][] = [];
  for (let w = w0; w < w1; w += dw) {
    let cs = 0, sn = 0;
    y.forEach((v, i) => { cs += v * Math.cos(w * ts[i]); sn += v * Math.sin(w * ts[i]); });
    pw.push([w, (2 * Math.hypot(cs, sn)) / y.length]);
  }
  return pw.filter((v, i) => i > 0 && i < pw.length - 1 && v[1] > pw[i - 1][1] && v[1] >= pw[i + 1][1]).sort((u, v) => v[1] - u[1]);
}

/** A star on the unstable branch (central density 8e-3; Font et al. 2002, their sections IV C and D), one octant of side 8, as it stands or pushed. */
async function unstable(gpu: Parameters<TestDef['run']>[0], n: number, t: number, pressure: number) {
  const r = await starRun(gpu, 8e-3, n, 8, t, { pressure, lapseFloor: 0.1, every: Math.round(n / 3.2), octant: true, horizon: { rMin: 0.2, rMax: 4, every: 1 } });
  const k = Math.max(1, Math.floor(r.ts.length / 30));
  const seen = r.holes.filter((v) => v.found > 0.99);
  return {
    r,
    seen,
    metrics: {
      finite: String(r.finite), steps: r.steps, seconds: r.seconds, t_gas: r.tGas, t_run: r.tRun, star_mass: r.star.mass, star_radius: r.star.radiusIso, cells_per_radius: r.star.radiusIso / r.dx,
      ham0: r.ham0, ham_max: Math.max(...r.ham), lapse_start: r.lapse0, lapse_end: r.lapse[r.lapse.length - 1],
      density_largest: Math.max(...r.rc) + 1, horizon_first_at: seen[0]?.t ?? -1, horizon_mass_first: seen[0]?.mass ?? 0, horizon_mass_largest: Math.max(0, ...seen.map((v) => v.mass)), horizon_mass_end: seen[seen.length - 1]?.mass ?? 0,
      't: horizon mass, radius, found': r.holes.filter((_, i) => i % 3 === 0).map((v) => `${v.t.toFixed(1)}: ${v.mass.toFixed(4)} ${v.radius.toFixed(3)} ${v.found.toFixed(2)}`).join('; '),
      't: central density, least lapse, ham': r.ts.map((tt, i) => `${tt.toFixed(1)}: ${(r.rc[i] + 1).toPrecision(4)} ${r.lapse[i].toFixed(4)} ${r.ham[i].toExponential(2)}`).filter((_, i) => i % k === k - 1).join('; '),
    } as Record<string, string | number>,
  };
}

/** A star at rest (central density 1.28e-3), one octant of side `side` with n cells, to time t, its pressure the equilibrium's times `pressure`: what the tests report of it. */
async function stable(gpu: Parameters<TestDef['run']>[0], n: number, side: number, t: number, pressure = 1) {
  const r = await starRun(gpu, 1.28e-3, n, side, t, { octant: true, pressure, every: Math.round(7.5 / ((0.25 * side) / n)) });
  const kHz = (w: number) => w / (2 * Math.PI) / SUN_S / 1000;
  const peaks = spectrumPeaks(r.ts, r.rc, 0.01, 0.25, 0.0002).slice(0, 4);
  const near = (f0: number) => peaks.map((v) => kHz(v[0])).sort((u, v) => Math.abs(u - f0) - Math.abs(v - f0))[0];
  const k = Math.max(1, Math.floor(r.ts.length / 30));
  return {
    r,
    F: near(1.45),
    drift: Math.max(...r.rc.map(Math.abs)),
    metrics: {
      finite: String(r.finite), steps: r.steps, seconds: r.seconds, t_gas: r.tGas, cells_per_radius: r.star.radiusIso / r.dx, ham0: r.ham0, ham_max: Math.max(...r.ham), ham_end: r.ham[r.ham.length - 1],
      drift: r.rc[r.rc.length - 1], drift_largest: Math.max(...r.rc.map(Math.abs)), mass: r.mass, F_kHz: near(1.45), F_published_kHz: 1.45,
      peaks_kHz_amplitude: peaks.map((v) => `${kHz(v[0]).toFixed(3)}: ${v[1].toExponential(2)}`).join(', '),
      't: central density - 1, least lapse, ham': r.ts.map((tt, i) => `${tt.toFixed(0)}: ${r.rc[i].toExponential(2)} ${r.lapse[i].toFixed(4)} ${r.ham[i].toExponential(2)}`).filter((_, i) => i % k === k - 1).join('; '),
    } as Record<string, string | number>,
  };
}

/**
 * The star of starRun with the gas on refined blocks (amr/amr_sim.ts) and the metric on its
 * own (gr/z4c_blocks.ts), the two together (gr/coupled.ts GasAndMetricBlocks): a box of side
 * `box` about the star, `n` cells a side at the finest of `levels` levels, the gas denser than
 * a thousandth of the central density kept at the finest.
 */
async function starBlocksRun(gpu: Parameters<TestDef['run']>[0], rhoC: number, n: number, levels: number, box: number, t: number, o: { pressure?: number; every?: number; dense?: number; velocity?: number; x0?: number } = {}) {
  const K = 100;
  const star = tov(rhoC, K, 2);
  const air = 1e-8 * rhoC;
  const dx = box / n;
  const dt = 0.25 * dx;
  const dense = (o.dense ?? 1e-3) * rhoC;
  const pf = o.pressure ?? 1;
  // (Moving along x at o.velocity from x0: reference/tov.ts boostedStar.)
  const v = o.velocity ?? 0;
  const x0 = o.x0 ?? 0;
  const moving = boostedStar(star, v);
  const pr = {
    id: 'nr-star-blocks', label: 'nr-star-blocks', blurb: '', eos: 'ideal', eosParams: { gamma: 2 }, bcLo: all(OUTFLOW), bcHi: all(OUTFLOW), gravity: 'off', G: 0, box, tEnd: 1e30, supports2d: false,
    refineDense: dense,
    init: () => (x: number, y: number, z: number) => {
      const q = moving.gas(x - x0, y, z);
      const rho = Math.max(q.rho, air);
      return { rho, vx: q.rho > air ? q.vx : 0, vy: 0, vz: 0, p: pf * K * rho * rho };
    },
  } as unknown as Problem;
  const field: MetricField = (x, y, z) => moving.field(x, y, z);
  const whole = conformal((x) => moving.slice(x));
  const data: Data = (x, y, z, out) => whole(x - x0, y, z, out);
  const cfg: Partial<SimConfig> = {
    relativity: 'general', metric: { mass: 0, pos: [x0, 0, 0], stored: field, evolving: true, air: { rho: air, p: K * air * air, under: 1e-6 * rhoC } }, dtMax: Math.fround(dt), amrLevels: levels, timeBins: 0,
    // (Only the dense gas asks for refinement: the star, wherever it is.)
    refineRho: dense, refineDense: dense, refineHi: 2, refineLo: 1,
    riemann: 'hllc', limiter: 'mc', cfl: 0.8, ndim: 3, rhoFloor: 1e-3 * air, pFloor: 1e-6 * K * air * air,
  };
  return withAmr(gpu, pr, n, cfg, async (sim) => {
    await sim.compiled;
    await sim.settled;
    sim.flush();
    const roots = sim.meshTables.roots;
    const mesh = meshForGas(sim.tree, roots, levels);
    const metric = await MetricBlocks.create(gpu.device, { dx0: box / (roots * 16), origin: [-box / 2, -box / 2, -box / 2], edges: ['outgoing', 'outgoing', 'outgoing', 'outgoing', 'outgoing', 'outgoing'], capacity: Math.max(64, 4 * mesh.leaves.length), matter: true }, mesh);
    metric.set(data);
    const run = await GasAndMetricBlocks.create(sim, metric, dt, 2, levels);
    const psi6 = star.at(0).psi ** 6;
    const sample = async () => {
      const c = await sim.readLeaves();
      let fine = Infinity;
      for (let q = 0; q < c.count; q++) fine = Math.min(fine, c.dx[q]);
      let sum = 0, cells = 0, m = 0, bad = 0, mx = 0, peak = 0, px = 0;
      for (let q = 0; q < c.count; q++) {
        const d = c.u1[4 * q];
        if (!Number.isFinite(d)) bad++;
        m += d * c.dx[q] ** 3;
        mx += d * c.dx[q] ** 3 * c.x[q];
        px += c.u1[4 * q + 1] * c.dx[q] ** 3;
        peak = Math.max(peak, d);
        if (Math.max(Math.abs(c.x[q]), Math.abs(c.y[q]), Math.abs(c.z[q])) < 0.6 * fine) {
          sum += d;
          cells++;
        }
      }
      return { rho: sum / Math.max(cells, 1) / psi6, m, bad, cells, fine, count: c.count, x: mx / m, peak, px };
    };
    const first = await sample();
    const n0 = await metric.norms();
    const ts: number[] = [];
    const rc: number[] = [];
    const lapse: number[] = [];
    const ham: number[] = [];
    const blocks: number[] = [];
    const xs: number[] = [];
    const peaks: number[] = [];
    const pxs: number[] = [];
    let last = first;
    let finite = true;
    const every = o.every ?? 40;
    const t0 = performance.now();
    while (run.t < t && finite) {
      await run.step(every);
      last = await sample();
      const nn = await metric.norms();
      finite = nn.finite && last.bad === 0 && Number.isFinite(last.rho);
      ts.push(run.t);
      rc.push(last.rho / first.rho - 1);
      lapse.push(nn.alphaMin);
      ham.push(nn.ham);
      blocks.push(last.count / 4096);
      xs.push(last.x);
      pxs.push(last.px / last.m);
      peaks.push(last.peak / first.peak - 1);
    }
    const seconds = (performance.now() - t0) / 1000;
    const d = await sim.diagnostics();
    const out = {
      star, ts, rc, lapse, ham, blocks, xs, peaks, pxs, px0: first.px / first.m, x0: first.x, ham0: n0.ham, lapse0: n0.alphaMin, mass: last.m / first.m - 1, finite, seconds, steps: run.steps, tGas: d.t, tRun: run.t, dx: first.fine,
      central: first.cells, gasCells: last.count, gasBlocks: last.count / 4096, metricBlocks: metric.mesh.leaves.length, regrids: sim.regrids, remeshes: run.remeshes,
    };
    metric.destroy();
    return out;
  });
}

export const STAR_TESTS: TestDef[] = [
  {
    id: 'nr-star',
    name: 'Gas and metric together: a star in equilibrium, and its radial mode',
    criterion: 'A star of 1.4 solar masses (p = 100 rho^2, central density 1.28e-3, G = c = solar mass = 1), gas and metric evolved together in one octant of side 24 (three radii) at 64^3, 21.7 cells a radius. At rest, for 300 (1.5 ms, some three dynamical times): the central density stays within 4% of its start, the rest mass within 0.1%, and the Hamiltonian constraint never exceeds its starting value and ends below half of it. With its pressure lowered by 1%, for 900 (6.4 periods of the mode): the central density rings within 3% of 1.450 kHz, the fundamental radial mode of this star in full general relativity (Font et al. 2002, table II; 2.696 kHz in a fixed metric)',
    async run(gpu) {
      const a = await stable(gpu, 64, 24, 300);
      const b = await stable(gpu, 64, 24, 900, 0.99);
      const metrics: Record<string, string | number> = {};
      for (const [key, v] of Object.entries(a.metrics)) metrics[`${key} (at rest)`] = v;
      for (const [key, v] of Object.entries(b.metrics)) metrics[`${key} (pressure 0.99)`] = v;
      const pass = a.r.finite && b.r.finite && a.drift < 0.04 && Math.abs(a.r.mass) < 1e-3 && Math.max(...a.r.ham) <= a.r.ham0 && a.r.ham[a.r.ham.length - 1] < 0.5 * a.r.ham0 && Math.abs(b.F / 1.45 - 1) < 0.03;
      return { pass, metrics };
    },
  },
  {
    id: 'nr-star-blocks',
    name: 'Gas and metric together on refined blocks: a star in equilibrium, and its radial mode',
    criterion: 'The star of nr-star with its pressure lowered by 1%, the gas on refined blocks and the metric on its own (two trees, each reading the other where its cells are), in a box of side 96 (the edge six radii away) with cells of 0.375 where the gas is denser than a thousandth of the central density, 0.75 and 1.5 beyond, for 700: every number finite, the central density within 8% of its start, the rest mass within 0.01%, the Hamiltonian constraint never above its starting value, and the fundamental radial mode within 3% of the published 1.450 kHz',
    async run(gpu) {
      const r = await starBlocksRun(gpu, 1.28e-3, 256, 2, 96, 700, { every: 40, pressure: 0.99 });
      const kHz = (w: number) => w / (2 * Math.PI) / SUN_S / 1000;
      const peaks = spectrumPeaks(r.ts, r.rc, 0.01, 0.25, 0.0002).slice(0, 4);
      const F = peaks.map((v) => kHz(v[0])).sort((u, v) => Math.abs(u - 1.45) - Math.abs(v - 1.45))[0];
      const k = Math.max(1, Math.floor(r.ts.length / 30));
      const drift = Math.max(...r.rc.map(Math.abs));
      return {
        pass: r.finite && drift < 0.08 && Math.abs(r.mass) < 1e-4 && Math.max(...r.ham) <= r.ham0 && Math.abs(F / 1.45 - 1) < 0.03,
        metrics: {
          finite: String(r.finite), steps: r.steps, seconds: r.seconds, t_gas: r.tGas, t_run: r.tRun, finest_cell: r.dx, central_cells: r.central, gas_blocks: r.gasBlocks, metric_blocks: r.metricBlocks, regrids: r.regrids, remeshes: r.remeshes,
          ham0: r.ham0, ham_max: Math.max(...r.ham), ham_end: r.ham[r.ham.length - 1], lapse0: r.lapse0, drift_largest: drift, mass: r.mass, F_kHz: F, F_published_kHz: 1.45,
          peaks_kHz_amplitude: peaks.map((v) => `${kHz(v[0]).toFixed(3)}: ${v[1].toExponential(2)}`).join(', '),
          't: central density - 1, least lapse, ham, blocks': r.ts.map((tt, i) => `${tt.toFixed(0)}: ${r.rc[i].toExponential(2)} ${r.lapse[i].toFixed(4)} ${r.ham[i].toExponential(2)} ${r.blocks[i]}`).filter((_, i) => i % k === k - 1).join('; '),
        },
      };
    },
  },
  {
    id: 'nr-star-moving',
    name: 'Gas and metric together on refined blocks: a star moving at 0.1',
    criterion: 'The star of nr-star boosted to 0.1 along x (the boost of its metric, with the extrinsic curvature that has), on the blocks of nr-star-blocks, which follow it, for 200: every number finite; its center moves forward at every sample and by more than 10 in all, across a re-mesh of the gas that the metric follows; the rest mass within 0.01%; the largest density within 8% of its start; the Hamiltonian constraint, which the boosted data starts at 4e-5 and the first steps raise, below 1e-3 throughout and lower at the end than at t = 20. (The speed in coordinates is 0.1 only at the start: the shift relaxes in a time 1/eta to the one its driver wants, and the coordinates are then not the boost\'s.)',
    async run(gpu) {
      const r = await starBlocksRun(gpu, 1.28e-3, 256, 2, 96, 200, { every: 40, velocity: 0.1, x0: -10 });
      const k = Math.max(1, Math.floor(r.ts.length / 30));
      const forward = r.xs.every((x, i) => x > (i ? r.xs[i - 1] : r.x0));
      const moved = r.xs[r.xs.length - 1] - r.x0;
      const peak = Math.max(...r.peaks.map(Math.abs));
      const at20 = r.ham[r.ts.findIndex((tt) => tt >= 20)];
      return {
        pass: r.finite && forward && moved > 10 && r.regrids >= 1 && r.remeshes >= 1 && Math.abs(r.mass) < 1e-4 && peak < 0.08 && Math.max(...r.ham) < 1e-3 && r.ham[r.ham.length - 1] < at20,
        metrics: {
          finite: String(r.finite), steps: r.steps, seconds: r.seconds, t_gas: r.tGas, t_run: r.tRun, finest_cell: r.dx, gas_blocks: r.gasBlocks, metric_blocks: r.metricBlocks, regrids: r.regrids, remeshes: r.remeshes,
          ham0: r.ham0, ham_max: Math.max(...r.ham), ham_at_20: at20, ham_end: r.ham[r.ham.length - 1], lapse0: r.lapse0, mass: r.mass, largest_density_change: peak, x_start: r.x0, x_end: r.xs[r.xs.length - 1], moved, forward: String(forward),
          speed_first_sample: (r.xs[0] - r.x0) / r.ts[0], speed_last: (r.xs[r.xs.length - 1] - r.xs[r.xs.length - 2]) / (r.ts[r.ts.length - 1] - r.ts[r.ts.length - 2]), speed_mean: moved / r.tRun,
          momentum_start: r.px0, momentum_end: r.pxs[r.pxs.length - 1],
          't: center, momentum over rest mass, largest density - 1, least lapse, ham, blocks': r.ts.map((tt, i) => `${tt.toFixed(0)}: ${r.xs[i].toFixed(3)} ${r.pxs[i].toFixed(4)} ${r.peaks[i].toExponential(2)} ${r.lapse[i].toFixed(4)} ${r.ham[i].toExponential(2)} ${r.blocks[i]}`).filter((_, i) => i % k === k - 1).join('; '),
        },
      };
    },
  },
  {
    id: 'nr-star-collapse',
    name: 'Gas and metric together: a star collapses to a black hole',
    criterion: 'A star on the unstable branch (p = 100 rho^2, central density 8e-3, mass 1.447; Font et al. 2002, section IV D) with its pressure lowered by 2%, one octant of side 8 at 64^3 (34 cells a radius), for 100: it collapses, a horizon is found, its largest mass is within 1% of the star\'s, the horizon is still found after 95 with a mass within 3% of the star\'s, the central lapse ends below 0.05 and every number is finite (gas where the lapse is below 0.1 is replaced by gas at the floors)',
    async run(gpu) {
      const a = await unstable(gpu, 64, 100, 0.98);
      const M = a.r.star.mass;
      const largest = Math.max(0, ...a.seen.map((v) => v.mass));
      const last = a.seen[a.seen.length - 1];
      const pass = a.r.finite && a.r.tRun >= 100 && a.seen.length > 0 && Math.abs(largest / M - 1) < 0.01 && last.t > 95 && Math.abs(last.mass / M - 1) < 0.03 && a.r.lapse[a.r.lapse.length - 1] < 0.05;
      return { pass, metrics: a.metrics };
    },
  },
  {
    id: 'nr-star-collapse-resolutions',
    name: 'Gas and metric together: the collapse at half the resolution',
    criterion: 'The collapse of nr-star-collapse at 32^3 (17 cells a radius; 64^3, 34, is that test): every field finite to t = 100; a horizon found, later than the 51.9 at which 64^3 first finds it (the coarser grid is slower to form it: 58.8 when measured); its mass at its largest within 1% of the mass of the star, 1.447, and within 2% at the end. (The horizon is looked for every 20 steps once the lapse is below 0.15, so the time is known to 1.25.) The run at 128^3 (68 cells a radius: a horizon at 50.6, mass at its largest 1.456, at the end 1.425; plans/evolving-metric.md) took about 1.8 hours on Apple metal-3 and is not run here; the grid must be a power of two for the multigrid, so none between',
    async run(gpu) {
      const metrics: Record<string, string | number> = {};
      let pass = true;
      for (const n of [32]) {
        const a = await unstable(gpu, n, 100, 0.98);
        const mm = a.metrics as Record<string, string | number>;
        for (const key of ['finite', 'seconds', 'cells_per_radius', 'ham_max', 'lapse_end', 'density_largest', 'horizon_first_at', 'horizon_mass_first', 'horizon_mass_largest', 'horizon_mass_end']) metrics[`${key} (${n}^3)`] = mm[key];
        const mass = Number(mm.star_mass);
        pass = pass && a.r.finite && a.seen.length > 0 && Math.abs(Number(mm.horizon_mass_largest) / mass - 1) < 0.01 && Math.abs(Number(mm.horizon_mass_end) / mass - 1) < 0.02;
        pass = pass && Number(mm.horizon_first_at) > 51.9;
      }
      return { pass, metrics };
    },
  },
];
