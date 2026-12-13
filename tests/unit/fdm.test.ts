import { describe, expect, it } from 'vitest';
import { fft3, RefFdm } from '../../src/reference/fdm';
import { fdmTimestep, mPerHbar } from '../../src/fdm/units';
import { presetSpec, problemById } from '../../src/presets/index';
import { checkSetup } from '../../src/setup/check';
import { attempt } from '../../src/setup/random';
import { configFor, refusal } from '../../src/sim';
import { solitonDensity } from '../../src/setup/parts/flows/soliton';

describe('fuzzy dark matter units', () => {
  it('m / hbar for m22 = 1 is 0.0522 per kpc km/s, as jaxion has it', () => {
    expect(mPerHbar(1)).toBeCloseTo(0.05216, 4);
    expect(mPerHbar(2)).toBeCloseTo(2 * mPerHbar(1), 12);
  });

  it('the soliton profile is half its central density at the core radius', () => {
    expect(solitonDensity(0.2, 0.2, 1) / solitonDensity(0, 0.2, 1)).toBeCloseTo(0.5, 2);
  });

  it('jaxion takes 1200 steps of the example at 32^3 (its dt is safety m dx^2 / (6 hbar))', () => {
    const dt = fdmTimestep(1, mPerHbar(1), 10 / 32);
    expect(Math.round(Math.round(1 / dt) / 100) * 100).toBe(1200);
  });
});

describe('float64 fuzzy dark matter reference', () => {
  it('the 3D FFT inverts itself', () => {
    const n = 8;
    const re = Float64Array.from({ length: n ** 3 }, (_, i) => Math.sin(i * 0.37) + 0.1 * i);
    const im = Float64Array.from({ length: n ** 3 }, (_, i) => Math.cos(i * 0.11));
    const [r0, i0] = [re.slice(), im.slice()];
    fft3(re, im, n, false);
    // The zero mode is the sum.
    expect(re[0]).toBeCloseTo(r0.reduce((a, b) => a + b, 0), 9);
    fft3(re, im, n, true);
    for (let o = 0; o < re.length; o++) {
      expect(re[o]).toBeCloseTo(r0[o], 10);
      expect(im[o]).toBeCloseTo(i0[o], 10);
    }
  });

  it('a free plane wave turns its phase at hbar k^2 / 2m exactly', () => {
    const n = 16;
    const box = 2;
    const m = 3;
    const ref = new RefFdm({ n, box, m, G: 0 });
    const k = [2 * Math.PI * (1 / box), 2 * Math.PI * (2 / box), 2 * Math.PI * (-3 / box)];
    ref.init((x, y, z) => {
      const ph = k[0] * x + k[1] * y + k[2] * z;
      return [Math.cos(ph), Math.sin(ph)];
    });
    const dt = 0.01;
    for (let i = 0; i < 10; i++) ref.step(dt);
    const w = (k[0] ** 2 + k[1] ** 2 + k[2] ** 2) / (2 * m);
    let err = 0;
    for (let c = 0, o = 0; c < n; c++)
      for (let b = 0; b < n; b++)
        for (let a = 0; a < n; a++, o++) {
          const x = [(a + 0.5) * ref.dx - box / 2, (b + 0.5) * ref.dx - box / 2, (c + 0.5) * ref.dx - box / 2];
          const ph = k[0] * x[0] + k[1] * x[1] + k[2] * x[2] - w * ref.t;
          err = Math.max(err, Math.hypot(ref.re[o] - Math.cos(ph), ref.im[o] - Math.sin(ph)));
        }
    expect(err).toBeLessThan(1e-12);
  });

  it('the soliton merger keeps its mass and energy', () => {
    const n = 16;
    const p = problemById('soliton-merger');
    const q = { ...Object.fromEntries(p.params!.map((x) => [x.id, x.value])), rc: 1, sep: 4 };
    const m = p.quantum!.mPerHbar(q);
    const ref = new RefFdm({ n, box: p.box, m, G: p.G });
    ref.init(p.quantum!.psi(n, q));
    const m0 = ref.mass();
    const e = () => {
      const { kinetic, potential } = ref.energies();
      return kinetic + potential;
    };
    const e0 = e();
    const dt = fdmTimestep(1, m, ref.dx);
    for (let i = 0; i < 40; i++) ref.step(dt);
    expect(Math.abs(ref.mass() / m0 - 1)).toBeLessThan(1e-12);
    expect(Math.abs(e() / e0 - 1)).toBeLessThan(1e-2);
  });
});

describe('fuzzy dark matter setup and refusal checks', () => {
  const errors = (spec: ReturnType<typeof presetSpec>) => checkSetup(spec!).filter((i) => i.level === 'error').map((i) => i.text);

  it('accepts the soliton-merger preset and rejects incompatible setup options', () => {
    const base = presetSpec('soliton-merger')!;
    expect(errors(base)).toEqual([]);
    expect(errors({ ...base, domain: { ...base.domain, amr: 1 } }).length).toBeGreaterThan(0);
    expect(errors({ ...base, domain: { ...base.domain, units: { length: { value: 1, unit: 'kpc' }, velocity: { value: 1, unit: 'km/s' } } } }).length).toBeGreaterThan(0);
    expect(errors({ ...base, physics: { ...base.physics, relativity: 'special' } }).length).toBeGreaterThan(0);
    expect(errors({ ...base, parts: [...(base.parts ?? []), { kind: 'mass', id: 'bh', gm: 1, soft: 0.1, pos: [0, 0, 0] }] }).length).toBeGreaterThan(0);
  });

  it('refuses unsupported grids, physics and gas restarts while allowing view-only loads', () => {
    const p = problemById('soliton-merger');
    const ok = configFor(p, 64, { ndim: 3, amrLevels: 0 });
    expect(refusal(ok)).toBeNull();
    expect(refusal(configFor(p, 48, { ndim: 3, amrLevels: 0 }))).toMatch(/power of two/);
    expect(refusal(configFor(p, 64, { ndim: 3, amrLevels: 1 }))).toMatch(/uniform 3D grid/);
    expect(refusal({ ...ok, gravity: 'isolated' })).toMatch(/periodic or off/);
    expect(refusal({ ...ok, bcLo: [1, 0, 0] })).toMatch(/periodic boundaries/);
    expect(refusal(ok, { maxStorageBufferBindingSize: 1024, maxBufferSize: 1024 } as GPUSupportedLimits)).toMatch(/more than this GPU binds/);
    expect(refusal({ ...ok, restart: { time: 0.1, steps: 5 } })).toMatch(/no wavefunction/);
    expect(refusal({ ...ok, restart: { time: 0.1, steps: 5, quantum: new Float32Array(2 * 32 ** 3) } })).toMatch(/32³/);
    expect(refusal({ ...ok, restart: { time: 0.1, steps: 5, quantum: new Float32Array(2 * 64 ** 3) } })).toBeNull();
    expect(refusal({ ...configFor(p, 64, { ndim: 3, amrLevels: 1 }), viewOnly: true, gravity: 'off' })).toBeNull();
  });

  it('random generator places flow:soliton-binary cleanly', () => {
    for (const r of attempt('flow:soliton-binary', [1, 2, 3, 4, 5])) expect(r.ok, r.why).toBe(true);
  });
});
