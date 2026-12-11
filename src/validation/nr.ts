// An evolving metric on the GPU, in vacuum, on a uniform grid (plans/evolving-metric.md stage 2;
// gr/z4c.ts): against the float32 reference it is generated from (reference/z4c.ts), the
// standard testbeds of Alcubierre et al. (2004) and Babiuc et al. (2008) for 1000 crossing
// times, and one black hole held for 1000 M. Registered through validation/frames.ts.
import type { Gpu } from '../gpu/device';
import { MetricGpu, type MetricConfig, type MetricNorms } from '../gr/z4c';
import { MetricBlocks } from '../gr/z4c_blocks';
import { Holes, horizon, psi4, radiated, ringdown } from '../gr/z4c_holes';
import { BLOCK, ball, buildMesh, nestedCubes } from '../gr/z4c_mesh';
import { AL, AXX, BX, CHI, HXX, KH, NF, TH, Z4c, brillLindquist, gaugeWave, linearWave, noise, puncture, type Data, type Edge } from '../reference/z4c';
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
    criterion: 'A black hole in an octant of 32^3 cells of M/4 as 8 blocks of one level, against the same on the uniform grid: after 20 steps no field differs by more than 4 units of float32 rounding of the largest value any field takes (the arithmetic of a cell is the same shader text; only the ghost cells are found differently)',
    async run(gpu) {
      const cfg: MetricConfig = { n: [32, 32, 32], dx: 0.25, origin: [0, 0, 0], edges: OCTANT, params: { sigma: 0.2 } };
      const a = await MetricGpu.create(gpu.device, cfg);
      const b = await MetricBlocks.create(gpu.device, { dx0: 0.25, origin: [0, 0, 0], edges: OCTANT, params: { sigma: 0.2 }, capacity: 8 }, buildMesh([2, 2, 2], 0, () => false));
      a.set(puncture(1));
      b.set(puncture(1));
      a.step(0.125, 20);
      b.step(0.125, 20);
      const ua = await a.read();
      const ub = await b.read();
      let worst = 0;
      let scale = 0;
      const B3 = BLOCK ** 3;
      b.mesh.leaves.forEach((leaf, slot) => {
        for (let f = 0; f < NF; f++) for (let k = 0; k < BLOCK; k++) for (let j = 0; j < BLOCK; j++) for (let i = 0; i < BLOCK; i++) {
          const x = ua[f * 32 ** 3 + leaf.x * BLOCK + i + 32 * (leaf.y * BLOCK + j + 32 * (leaf.z * BLOCK + k))];
          scale = Math.max(scale, Math.abs(x));
          worst = Math.max(worst, Math.abs(x - ub[(slot * NF + f) * B3 + i + BLOCK * (j + BLOCK * k)]));
        }
      });
      const na = await a.norms(2);
      const nb = await b.norms(2);
      a.destroy();
      b.destroy();
      const units = worst / (EPS * scale);
      return { pass: nb.finite && units < 4 && Math.abs(nb.ham / na.ham - 1) < 1e-3, metrics: { units, ham_uniform: na.ham, ham_blocks: nb.ham, alpha_min_uniform: na.alphaMin, alpha_min_blocks: nb.alphaMin } };
    },
  },
  {
    id: 'nr-blocks-hole',
    name: 'Evolving metric on blocks: one black hole on six levels',
    criterion: 'A black hole (M = 1, a puncture with the lapse collapsed in advance) in an octant of side 128 M, on six levels of blocks nested about it (cells of 4 M at the edge, M/8 at the hole), for 200 M: every field stays finite; the Hamiltonian constraint beyond 2 M (weighed by volume) never above 1e-4 and at the end below 1e-5; the mass from the area of its horizon within 2% of 1 from 20 M on',
    async run(gpu) {
      const dx0 = 4;
      const mesh = buildMesh([2, 2, 2], 5, nestedCubes([[0, 0, 0]], 32, dx0, [0, 0, 0]));
      const m = await MetricBlocks.create(gpu.device, { dx0, origin: [0, 0, 0], edges: OCTANT, params: { sigma: 0.2 }, capacity: mesh.leaves.length }, mesh);
      m.set(puncture(1));
      const dt = 0.5 * m.dxFinest;
      let hamMax = 0;
      let last = await m.norms(2);
      let massWorst = 0;
      const series: string[] = [];
      const t0 = performance.now();
      for (let t = 20; t <= 200 && last.finite; t += 20) {
        m.step(dt, Math.round(20 / dt));
        last = await m.norms(2);
        hamMax = Math.max(hamMax, last.ham);
        const h = await horizon(m, [0, 0, 0], 0.3, 2.5, m.dxFinest);
        massWorst = Math.max(massWorst, Math.abs(h.mass - 1));
        series.push(`${t}: ${last.ham.toExponential(2)} ${h.mass.toFixed(4)} ${h.radius.toFixed(3)}`);
      }
      const seconds = (performance.now() - t0) / 1000;
      m.destroy();
      return {
        pass: last.finite && hamMax < 1e-4 && last.ham < 1e-5 && massWorst < 0.02,
        metrics: { blocks: mesh.leaves.length, levels: 6, ham_max: hamMax, ham_end: last.ham, horizon_mass_worst: massWorst, alpha_min: last.alphaMin, 't: ham, horizon mass, horizon radius': series.join('; '), steps: m.steps, cell_updates_per_s: (m.steps * m.cells) / seconds },
      };
    },
  },
  {
    id: 'nr-blocks-push',
    name: 'Evolving metric on blocks: a black hole pushed across the mesh',
    criterion: 'A black hole (M = 1) 0.03 M off the plane z = 0, where blocks of every level meet, on six levels that follow it, pushed through that plane by a shift of 0.4 that falls off within a few M of it (a hole moves at minus the shift), and the same hole not pushed, for 100 M: the pushed hole crosses the plane and the mesh is built again under it at least twice; its Hamiltonian constraint is within 5% of the other run’s at the end and from 10 M on never above twice the other’s largest; the masses from the horizons agree within 0.2%',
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
        pass: a.finite && b.finite && b.zMin < -0.03 && b.remeshes >= 2 && Math.abs(b.ham / a.ham - 1) < 0.05 && b.hamMax < 2 * a.hamMax && Math.abs(b.mass / a.mass - 1) < 2e-3,
        metrics: { 't: z, ham (at rest)': a.series, 't: z, ham (pushed)': b.series, z_least_pushed: b.zMin, remeshes_rest: a.remeshes, remeshes_pushed: b.remeshes, ham_rest: a.ham, ham_pushed: b.ham, ham_max_rest: a.hamMax, ham_max_pushed: b.hamMax, mass_rest: a.mass, mass_pushed: b.mass },
      };
    },
  },
  {
    id: 'nr-head-on',
    name: 'Evolving metric on blocks: two black holes fall together from rest',
    criterion: 'Two black holes at rest 8.6 M apart (Brill-Lindquist data, total mass M = 1; model BL1 of Sperhake 2007) in an octant of side 128 M, on seven levels that follow the hole (cells of M/16 at it, M/2 within 44 M for the wave), for 220 M: the energy radiated in the l = 2, m = 0 part of psi4 at 40 M within 10% of the published 0.0553% of M; the ring-down fitted over 40 M from 6 M after the peak within 5% of M omega = 0.3737 and 10% of the decay 0.0890 of a Schwarzschild hole (M the mass left); each hole’s mass from its horizon at 10 M within 3% of 0.5145 and the merged hole’s at the end within 3% of what is left; the parts of psi4 that symmetry forbids (imaginary, m not 0) below 1e-3 and 1e-2 of the peak',
    async run(gpu) {
      const r = await headOn(gpu, { dx0: 4, root: 2, levels: 6, reach: 32, z: 4.3, zone: 44, zoneLevel: 3, rEx: 40, tEnd: 220 });
      const energy = radiated(r.t, r.psi, 40);
      const E = energy[energy.length - 1];
      // The ring-down starts some 10 M after the peak of the wave.
      let peak = 0;
      r.psi.forEach((v, i) => Math.abs(v[0]) > Math.abs(r.psi[peak][0]) && (peak = i));
      const fit = ringdown(r.t, r.psi.map((v) => v[0]), r.t[peak] + 6, r.t[peak] + 46);
      const mf = 1 - E;
      const m = {
        radiated_percent: 100 * E, published_percent: 0.0553, ringdown_M_omega: fit.omega * mf, ringdown_M_decay: fit.decay * mf, ringdown_misfit: fit.residual, peak_t: r.t[peak], peak_psi4: r.psi[peak][0],
        hole_mass_start: r.mass0, final_mass: r.massEnd, final_mass_expected: mf, merged_at: r.merged, imaginary_max: r.imMax, m2_max: r.m2Max, ham_max: r.hamMax, ham_end: r.hamEnd, remeshes: r.remeshes, blocks: r.blocks, steps: r.steps, seconds: r.seconds,
      };
      return { pass: r.finite && Math.abs(m.radiated_percent / 0.0553 - 1) < 0.1 && Math.abs(m.ringdown_M_omega / 0.3737 - 1) < 0.05 && Math.abs(m.ringdown_M_decay / 0.089 - 1) < 0.1 && Math.abs(m.final_mass / mf - 1) < 0.03 && Math.abs(m.hole_mass_start / 0.5145 - 1) < 0.03 && m.imaginary_max < 1e-3 * Math.abs(m.peak_psi4) && m.m2_max < 1e-2 * Math.abs(m.peak_psi4), metrics: m };
    },
  },
  {
    id: 'nr-wave-convergence',
    name: 'Evolving metric on blocks: the wave of two black holes converges',
    criterion: 'Two black holes at rest 2.303 M apart (total mass 1), psi4 (l = 2, m = 0) at 20 M for 70 M, on meshes of the same shape with cells in the ratio 1 : 2/3 : 1/2 (M/16, M/24, M/32 at the holes): the three waves differ by less than 6% and 3% of the finest (root mean square), and the first difference is more than twice the second (fourth order would be 5.94, second 2.86: the order measured is about 1.5, see plans/evolving-metric.md section 6)',
    async run(gpu) {
      const runs = [];
      for (const root of [2, 3, 4]) runs.push(await headOn(gpu, { dx0: 4 / root, root, levels: 5, reach: 16 * root, z: 1.1515, zone: 24, zoneLevel: 2, rEx: 20, tEnd: 70 }));
      const [a, b, c] = runs.map((r) => r.psi.map((v) => v[0]));
      let ab = 0, bc = 0, size = 0;
      for (let i = 0; i < c.length; i++) {
        ab += (a[i] - b[i]) ** 2;
        bc += (b[i] - c[i]) ** 2;
        size += c[i] ** 2;
      }
      const ratio = Math.sqrt(ab / bc);
      const E = runs.map((r) => 100 * radiated(r.t, r.psi, 20).pop()!);
      return { pass: runs.every((r) => r.finite) && ratio > 2 && Math.sqrt(ab / size) < 0.06 && Math.sqrt(bc / size) < 0.03, metrics: { ratio, fourth_order: 5.94, second_order: 2.86, difference_coarse: Math.sqrt(ab / size), difference_fine: Math.sqrt(bc / size), radiated_percent: E.join(', '), seconds: runs.map((r) => r.seconds.toFixed(0)).join(', '), blocks: runs.map((r) => r.blocks).join(', ') } };
    },
  },
];

interface HeadOn { dx0: number; root: number; levels: number; reach: number; z: number; zone: number; zoneLevel: number; rEx: number; tEnd: number }
/**
 * Two black holes of mass parameter 1/2 at rest at z = o.z and z = -o.z (Brill-Lindquist data), in
 * the octant x, y, z > 0 of a box whose side is `root` blocks of cells of dx0, the mesh nested
 * about the hole as it falls (levels below the root, each reaching `reach` of its cells) and
 * cells of the root's over 2^zoneLevel within o.zone of the origin for the wave. psi4's l = 2,
 * m = 0 part at rEx every M/2.
 */
async function headOn(gpu: Gpu, o: HeadOn) {
  const origin: [number, number, number] = [0, 0, 0];
  const zone = ball(origin, o.zone, o.zoneLevel, o.dx0, origin);
  const start: [number, number, number][] = [[0, 0, o.z]];
  const root: [number, number, number] = [o.root, o.root, o.root];
  const mesh = Holes.mesh(root, start, o.levels, o.reach, o.dx0, origin, zone);
  const m = await MetricBlocks.create(gpu.device, { dx0: o.dx0, origin, edges: OCTANT, params: { sigma: 0.2 }, capacity: Math.ceil(1.3 * mesh.leaves.length) }, mesh);
  m.set(brillLindquist([{ m: 0.5, at: [0, 0, o.z] }, { m: 0.5, at: [0, 0, -o.z] }]));
  const holes = new Holes(m, start, o.levels, o.reach, zone);
  const dt = 0.5 * m.dxFinest;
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
  const out = { t, psi, imMax, m2Max, hamMax, hamEnd: n.ham, mass0, massEnd, merged, finite: n.finite, remeshes: holes.remeshes, blocks: m.mesh.leaves.length, steps: m.steps, seconds: (performance.now() - t0) / 1000 };
  m.destroy();
  return out;
}
