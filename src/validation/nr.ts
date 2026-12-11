// An evolving metric on the GPU, in vacuum, on a uniform grid (plans/evolving-metric.md stage 2;
// gr/z4c.ts): against the float32 reference it is generated from (reference/z4c.ts), the
// standard testbeds of Alcubierre et al. (2004) and Babiuc et al. (2008) for 1000 crossing
// times, and one black hole held for 1000 M. Registered through validation/frames.ts.
import type { Gpu } from '../gpu/device';
import { MetricGpu, type MetricConfig, type MetricNorms } from '../gr/z4c';
import { AL, AXX, CHI, HXX, KH, NF, TH, Z4c, gaugeWave, linearWave, noise, puncture, type Data, type Edge } from '../reference/z4c';
import type { TestDef } from './tests';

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
  const [nx, ny, nz] = cfg.n;
  const cells = nx * ny * nz;
  const v = (f: number, i: number) => fields[f * cells + i];
  const off = cfg.origin[1] + 0.5 * cfg.dx;
  const r: number[] = [];
  const R: number[] = [];
  for (let i = 0; i < nx; i++) {
    const x = cfg.origin[0] + (i + 0.5) * cfg.dx;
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
];
