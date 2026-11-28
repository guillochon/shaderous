// A turbulent molecular cloud (plans/hybrid-particles.md section 9): a uniform sphere of cold gas
// in a thinner ambient medium, stirred by a random solenoidal velocity field with a power spectrum
// P(k) ∝ k^-4 (the steep spectrum of supersonic turbulence; Burgers-like), between wavenumbers kMin
// and kMax per cloud diameter, scaled to a virial parameter alpha = 5 sigma^2 R / (G M) (Bertoldi
// & McKee 1992; from memory, to check before quoting), with sigma the one-dimensional dispersion.
//
// The field is a sum of `modes` plane waves, each with its wavevector drawn log-uniformly in |k|
// and isotropically in direction, its amplitude perpendicular to the wavevector (so the field
// has no divergence), of size |k|^-1/2 so that log-uniform draws give an energy spectrum
// E(k) ∝ k^-2, and a random phase. It is summed once on a lattice of 96^3 points over the cloud's
// bounding cube and interpolated trilinearly in between: a mesh of tens of millions of cells then
// starts in a second, and the shortest wave (a sixteenth of the diameter) spans six lattice
// points. The mean velocity inside the cloud is taken off, and the rest scaled to the alpha asked.
import type { FlowDef } from '../flow';
import { seeded } from '../cluster';

const LATTICE = 96;

interface Cloud { mass: number; radius: number; ambient: number; alpha: number; cs: number; kMin: number; kMax: number; modes: number; seed: number }

/** The cloud's velocity field: sampled on a lattice over its bounding cube, to be interpolated (exported for tests). */
export function cloudVelocity(q: Cloud, G: number): (x: number, y: number, z: number) => [number, number, number] {
  const rnd = seeded(Math.round(q.seed) >>> 0);
  const R = q.radius;
  const D = 2 * R;
  const modes: { k: number[]; a: number[]; ph: number }[] = [];
  const lnMin = Math.log(q.kMin);
  const lnMax = Math.log(Math.max(q.kMax, q.kMin));
  for (let i = 0; i < Math.round(q.modes); i++) {
    const kk = Math.exp(lnMin + (lnMax - lnMin) * rnd());
    // A random direction, then a random amplitude direction perpendicular to it.
    const cz = 2 * rnd() - 1;
    const az = 2 * Math.PI * rnd();
    const sz = Math.sqrt(1 - cz * cz);
    const n = [sz * Math.cos(az), sz * Math.sin(az), cz];
    let a = [rnd() - 0.5, rnd() - 0.5, rnd() - 0.5];
    const dot = a[0] * n[0] + a[1] * n[1] + a[2] * n[2];
    a = a.map((v, j) => v - dot * n[j]);
    const len = Math.hypot(...a) || 1;
    const amp = kk ** -0.5 / len;
    modes.push({ k: n.map((v) => (v * 2 * Math.PI * kk) / D), a: a.map((v) => v * amp), ph: 2 * Math.PI * rnd() });
  }
  // The lattice over the cube [-R, R]^3 about the cloud's center. A plane wave factors along the
  // axes, e^{i k.x} = e^{i kx x} e^{i ky y} e^{i kz z}: each mode's factors are tabulated per axis,
  // and a point's sine is the imaginary part of their product (two multiplications, not a sine).
  const L = LATTICE;
  const field = new Float64Array(3 * L * L * L);
  const at = (i: number) => -R + (i * D) / (L - 1);
  const cx = new Float64Array(L), sxa = new Float64Array(L), cy = new Float64Array(L), sya = new Float64Array(L), cz = new Float64Array(L), sza = new Float64Array(L);
  for (const m of modes) {
    for (let i = 0; i < L; i++) {
      const t = at(i);
      cx[i] = Math.cos(m.k[0] * t); sxa[i] = Math.sin(m.k[0] * t);
      cy[i] = Math.cos(m.k[1] * t); sya[i] = Math.sin(m.k[1] * t);
      cz[i] = Math.cos(m.k[2] * t + m.ph); sza[i] = Math.sin(m.k[2] * t + m.ph);
    }
    const [ax, ay, az] = m.a;
    for (let k = 0; k < L; k++)
      for (let j = 0; j < L; j++) {
        // e^{i (ky y + kz z + phase)}
        const re = cy[j] * cz[k] - sya[j] * sza[k];
        const im = cy[j] * sza[k] + sya[j] * cz[k];
        let o = 3 * (k * L + j) * L;
        for (let i = 0; i < L; i++, o += 3) {
          const sn = sxa[i] * re + cx[i] * im;
          field[o] += ax * sn;
          field[o + 1] += ay * sn;
          field[o + 2] += az * sn;
        }
      }
  }
  let sx = 0, sy = 0, sz2 = 0, ss = 0, inside = 0;
  for (let k = 0; k < L; k++)
    for (let j = 0; j < L; j++)
      for (let i = 0; i < L; i++) {
        const x = at(i), y = at(j), z = at(k);
        if (x * x + y * y + z * z >= R * R) continue;
        const o = 3 * ((k * L + j) * L + i);
        const vx = field[o], vy = field[o + 1], vz = field[o + 2];
        sx += vx; sy += vy; sz2 += vz;
        ss += vx * vx + vy * vy + vz * vz;
        inside++;
      }
  // Take off the mean inside the cloud, and scale the rest to sigma_3D^2 = 3 alpha G M / (5 R).
  const mean = [sx / inside, sy / inside, sz2 / inside];
  const variance = ss / inside - (mean[0] ** 2 + mean[1] ** 2 + mean[2] ** 2);
  const scale = Math.sqrt((3 * q.alpha * G * q.mass) / (5 * R) / Math.max(variance, 1e-30));
  return (x, y, z) => {
    const f = [(x + R) / D, (y + R) / D, (z + R) / D].map((t) => Math.min(Math.max(t, 0), 1) * (L - 1));
    const i0 = f.map((t) => Math.min(Math.floor(t), L - 2));
    const w = f.map((t, a) => t - i0[a]);
    const out: [number, number, number] = [0, 0, 0];
    for (let c = 0; c < 8; c++) {
      const di = c & 1, dj = (c >> 1) & 1, dk = (c >> 2) & 1;
      const wt = (di ? w[0] : 1 - w[0]) * (dj ? w[1] : 1 - w[1]) * (dk ? w[2] : 1 - w[2]);
      const o = 3 * (((i0[2] + dk) * L + (i0[1] + dj)) * L + (i0[0] + di));
      for (let a = 0; a < 3; a++) out[a] += wt * field[o + a];
    }
    return [(out[0] - mean[0]) * scale, (out[1] - mean[1]) * scale, (out[2] - mean[2]) * scale];
  };
}

const molecularCloud: FlowDef<Cloud> = {
  name: 'molecular-cloud',
  label: 'Turbulent molecular cloud',
  tip: 'A uniform sphere of cold gas in a thinner ambient medium, stirred by a random solenoidal velocity field whose power falls as k^-4, scaled to a virial parameter. With self-gravity and sinks, it collapses into filaments and cores that become sink particles: a young star cluster forming',
  wholeBox: true,
  requires: [{ fact: 'domain.ndim', is: 3 }],
  fields: {
    mass: { label: 'Cloud mass', default: 4.3, min: 1e-12, max: 1e12, factor: 1.25, tip: 'Mass of the sphere, in code units (with the preset’s units, 232.5 solar masses each)' },
    radius: { label: 'Cloud radius', default: 2, min: 1e-6, max: 1e6, factor: 1.25, tip: 'Radius of the sphere, centered in the box' },
    ambient: { label: 'Ambient density', default: 0.01, min: 1e-6, max: 1, factor: 2, tip: 'Density of the gas around the cloud, as a fraction of the cloud’s' },
    alpha: { label: 'Virial parameter', default: 1, min: 0, max: 100, factor: 1.25, tip: 'alpha = 5 sigma^2 R / (G M), sigma the one-dimensional velocity dispersion: 1 is turbulence in balance with gravity; above about 2 the cloud is unbound' },
    cs: { label: 'Sound speed', default: 0.2, min: 0, max: 1e6, factor: 1.25, tip: 'The gas’s sound speed: its pressure is rho cs^2 (a barotropic gas takes its own, cs^2 = K)' },
    kMin: { label: 'Longest wave', default: 2, min: 1, max: 64, step: 1, tip: 'The longest waves of the stirring, as waves per cloud diameter' },
    kMax: { label: 'Shortest wave', default: 16, min: 1, max: 64, step: 1, tip: 'The shortest waves, as waves per cloud diameter (at most 16 is resolved by the lattice the field is summed on)' },
    modes: { label: 'Velocity modes', default: 128, min: 1, max: 1024, step: 1, tip: 'How many plane waves the velocity field is the sum of' },
    seed: { label: 'Random seed', default: 1, min: 1, max: 4294967295, step: 1, tip: 'Which velocity field: each seed gives another' },
  },
  init: (ctx, q) => {
    const R = q.radius;
    const rho = q.mass / ((4 / 3) * Math.PI * R ** 3);
    const v = cloudVelocity(q, ctx.G);
    const cs2 = q.cs * q.cs;
    return (x, y, z) => {
      const inside = x * x + y * y + z * z < R * R;
      const d = inside ? rho : q.ambient * rho;
      const u = inside ? v(x, y, z) : [0, 0, 0];
      return { rho: d, vx: u[0], vy: u[1], vz: u[2], p: d * cs2, s: inside ? 1 : 0 };
    };
  },
};

export const flows = [molecularCloud];
