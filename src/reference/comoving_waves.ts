// Float64 reference for linear waves in comoving coordinates (docs/numerics.md section 22):
// the two-variable system of Berlok (2022, MNRAS 515, 3492, doi:10.1093/mnras/stac1882) for a
// plane wave exp(i k x) of comoving wavenumber k in uniform gas, with pressure, a magnetic field
// along or across the wave (Va) and self-gravity, integrated with classical RK4 in ln a.
//
// Variables, in Shaderous's code units (time in 1/H0, mean comoving density 1):
//   delta  the relative perturbation of the comoving density (of B_c / B_c for an Alfven wave),
//   v      the proper peculiar velocity, w = a v,
//   d delta / dt = -(i k / a^2) w
//   d w / dt     = -i k [ Vs^2 a^(-3 (gamma - 1)) + (Va^2 - Vg^2) / a ] delta - damping(a) w
// where Vs is the proper sound speed at a = 1, Vg^2 = 4 pi G rhobar / k^2 (rhobar = 1) and
// Va^2 = B_c^2 / (4 pi rhobar) with B_c = a^2 B. That is Berlok's system with his velocity du
// equal to v (the Alfven wave, whose induction equation has the other sign, takes du = -v).
// Why an ODE and not his Bessel functions: his general-gamma solution needs Bessel functions of
// possibly imaginary order (his own tests note mpmath's are unreliable there); the ODE works for any
// gamma and any background (hubble in src/cosmo.ts), and the gamma = 4/3 closed form below checks it.

import { hubble, type Cosmology } from '../cosmo';

export interface Complex {
  re: number;
  im: number;
}

export interface WaveSystem {
  cosmo: Cosmology;
  gamma: number;
  /** comoving wavenumber */
  k: number;
  /** the proper sound speed at a = 1 */
  vs: number;
  /** Va^2 at a = 1: B_c^2 / (4 pi rhobar) */
  va2?: number;
  /** Vg^2 = 4 pi G rhobar / k^2 */
  vg2?: number;
  /** a damping rate of w (1/H0), as a function of a: nu k^2 / a^2 for a proper viscosity nu */
  damping?: (a: number) => number;
}

/** The dimensionless wave numbers Omega = k V / H0 of Berlok's solutions. */
export const omegaOf = (k: number, v: number): number => k * v;

export interface WaveState {
  a: number;
  delta: Complex;
  /** the proper peculiar velocity */
  v: Complex;
}

/**
 * Integrates the system from a0, where delta = delta0 and v = v0, to each of `stops` (increasing,
 * all >= a0), in steps of at most `dlna` in ln a (1e-3 holds 1e-10 for the parameters the tests use).
 */
export function evolveWave(s: WaveSystem, a0: number, delta0: Complex, v0: Complex, stops: number[], dlna = 1e-3): WaveState[] {
  const { k } = s;
  const va2 = s.va2 ?? 0;
  const vg2 = s.vg2 ?? 0;
  const gm = 3 * (s.gamma - 1);
  // y = (delta.re, delta.im, w.re, w.im); d/d ln a = (1 / H) d/dt.
  const f = (l: number, y: number[]): number[] => {
    const a = Math.exp(l);
    const H = hubble(s.cosmo, a);
    const c = s.vs * s.vs * Math.pow(a, -gm) + (va2 - vg2) / a;
    const g = s.damping ? s.damping(a) : 0;
    const q = k / (a * a * H);
    return [q * y[3], -q * y[2], (k * c * y[1] - g * y[2]) / H, (-k * c * y[0] - g * y[3]) / H];
  };
  const out: WaveState[] = [];
  let l = Math.log(a0);
  let y = [delta0.re, delta0.im, a0 * v0.re, a0 * v0.im];
  const emit = (a: number) => out.push({ a, delta: { re: y[0], im: y[1] }, v: { re: y[2] / a, im: y[3] / a } });
  for (const stop of stops) {
    const l1 = Math.log(stop);
    const n = Math.max(1, Math.ceil((l1 - l) / dlna - 1e-9));
    const h = (l1 - l) / n;
    for (let i = 0; i < n; i++) {
      const add = (u: number[], x: number[], c: number) => u.map((e, j) => e + c * x[j]);
      const k1 = f(l, y);
      const k2 = f(l + h / 2, add(y, k1, h / 2));
      const k3 = f(l + h / 2, add(y, k2, h / 2));
      const k4 = f(l + h, add(y, k3, h));
      y = y.map((e, j) => e + (h / 6) * (k1[j] + 2 * k2[j] + 2 * k3[j] + k4[j]));
      l += h;
    }
    emit(stop);
  }
  return out;
}

export interface Closed43 {
  /** Omega_s, Omega_A, Omega_g (k V / H0) */
  os: number;
  oa?: number;
  og?: number;
  /** the start of the integration */
  ai: number;
  /** A_rho: delta at ai. A_u: du / Vs at ai, with Vs the sound speed at a = 1 (complex for a traveling wave) */
  aRho: number;
  aU: number | Complex;
}

/** kappa^2 of the gamma = 4/3 solution: sigma^2 - 1/16, sigma^2 = Os^2 + OA^2 - Og^2. */
export const kappa2 = (c: Closed43): number => c.os * c.os + (c.oa ?? 0) ** 2 - (c.og ?? 0) ** 2 - 1 / 16;

/**
 * The closed form of Berlok (2022) for gamma = 4/3 in Einstein-de Sitter (H = a^-3/2): delta and
 * du / Vs at scale factor a. Real kappa oscillates in ln a, imaginary kappa grows, and kappa = 0
 * (sigma = 1/4) is logarithmic; sin(kappa L) / kappa is formed so that none divides by zero.
 */
export function closed43(c: Closed43, a: number): { delta: Complex; u: Complex } {
  const L = Math.log(a / c.ai);
  const k2 = kappa2(c);
  const kk = Math.sqrt(Math.abs(k2));
  // C = cos(kappa L), S = sin(kappa L) / kappa
  let C: number;
  let S: number;
  if (Math.abs(k2) < 1e-14) {
    C = 1;
    S = L;
  } else if (k2 > 0) {
    C = Math.cos(kk * L);
    S = Math.sin(kk * L) / kk;
  } else {
    C = Math.cosh(kk * L);
    S = Math.sinh(kk * L) / kk;
  }
  const rai = Math.sqrt(c.ai);
  const d4 = Math.pow(a / c.ai, -0.25);
  const u4 = Math.pow(a / c.ai, -0.75);
  const au = typeof c.aU === 'number' ? { re: c.aU, im: 0 } : c.aU;
  // delta = d4 [ A_rho C + (A_rho - 4 i Os rai A_u) S / 4 ]
  const delta = {
    re: d4 * (c.aRho * C + (c.aRho * S) / 4 + c.os * rai * au.im * S),
    im: d4 * (-c.os * rai * au.re * S),
  };
  // du/Vs = u4 [ A_u C - (A_u / 4 + i A_rho (1 + 16 kappa^2) / (16 rai Os)) S ]
  const u = {
    re: u4 * (au.re * C - (au.re * S) / 4),
    im: u4 * (au.im * C - (au.im * S) / 4 - ((c.aRho * (1 + 16 * k2)) / (16 * rai * c.os)) * S),
  };
  return { delta, u };
}
