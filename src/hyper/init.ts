// Initial states for a box on the D-dimensional solver, as a setup document gives them
// (domain.hyper.init; src/setup/spec.ts HyperSetup): gas at rest, a sound wave along the
// diagonal, or random velocity modes (decaying turbulence). Each is a function of the D
// coordinates of a cell's center, relative to the box center (HyperSpec.init).
import type { HyperSpec } from '../problems/types';

export interface HyperInitSetup {
  /** 'rest' (the default), 'wave' or 'modes'. */
  kind?: 'rest' | 'wave' | 'modes';
  /** wave: the relative amplitude of the density; modes: the rms Mach number. */
  amp?: number;
  /** modes: the shell of wavenumbers, in units of the box (default 1 to 2), and how many modes (default 12). */
  kMin?: number;
  kMax?: number;
  count?: number;
  seed?: number;
}

export interface HyperSetup {
  dims: number;
  nw?: number;
  /** 'f32' (the default) or 'f16': HyperSpec.precision. */
  precision?: 'f32' | 'f16';
  init?: HyperInitSetup;
}

/** A small deterministic generator (mulberry32). */
function rng(seed: number): () => number {
  let a = seed >>> 0;
  return () => {
    a = (a + 0x6d2b79f5) >>> 0;
    let t = a;
    t = Math.imul(t ^ (t >>> 15), t | 1);
    t ^= t + Math.imul(t ^ (t >>> 7), t | 61);
    return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
  };
}

/**
 * Integer wavevectors (one of each pair k, -k) with kMin <= |k| <= kMax in D dimensions, `count`
 * of them drawn at random (all where there are fewer).
 */
export function shellModes(D: number, kMin: number, kMax: number, count: number, rand: () => number): number[][] {
  const out: number[][] = [];
  const k = new Array<number>(D).fill(-kMax);
  for (;;) {
    const k2 = k.reduce((s, x) => s + x * x, 0);
    // The first nonzero component positive: one of each pair.
    const first = k.find((x) => x !== 0) ?? 0;
    if (first > 0 && k2 >= kMin * kMin && k2 <= kMax * kMax) out.push([...k]);
    let a = 0;
    while (a < D && k[a] === kMax) k[a++] = -kMax;
    if (a === D) break;
    k[a]++;
  }
  // A partial Fisher-Yates shuffle picks `count` of them.
  for (let i = 0; i < Math.min(count, out.length); i++) {
    const j = i + Math.floor(rand() * (out.length - i));
    [out[i], out[j]] = [out[j], out[i]];
  }
  return out.slice(0, count);
}

/**
 * The HyperSpec of a setup's domain.hyper: `rho0` and `p0` are the background's density and
 * pressure, `cs` the sound speed there, `box` the side along x, y and z; `n` and the cells' shape
 * give the others. (The pressure is that of a gas with energy; a barotropic gas's follows its
 * density.)
 */
export function hyperOfSetup(h: HyperSetup, ctx: { rho0: number; p0: number; cs: number; box: number }): HyperSpec {
  const D = h.dims;
  const init = h.init ?? {};
  const kind = init.kind ?? 'rest';
  const { rho0, p0, cs, box } = ctx;
  const spec: HyperSpec = { dims: D, ...(h.nw !== undefined ? { nw: h.nw } : {}), ...(h.precision !== undefined ? { precision: h.precision } : {}) };
  if (kind === 'rest') {
    spec.init = () => () => ({ rho: rho0, v: new Array(D).fill(0), p: p0 });
    return spec;
  }
  // (Wavevectors in units of 2 pi / box: the box must be as long along every axis, nw = n.)
  const w = (2 * Math.PI) / box;
  if (kind === 'wave') {
    const a = init.amp ?? 1e-6;
    // A sound wave travelling along (1, ..., 1): density, velocity and pressure in phase.
    const u = cs / Math.sqrt(D);
    spec.init = () => (x) => {
      const s = Math.sin(w * x.reduce((t, xi) => t + xi, 0));
      return { rho: rho0 * (1 + a * s), v: new Array(D).fill(a * u * s), p: p0 + cs * cs * rho0 * a * s };
    };
    return spec;
  }
  // Random velocity modes, each made transverse to its wavevector (solenoidal), scaled so that
  // the velocity's rms over the box is `amp` times the sound speed.
  const rand = rng(init.seed ?? 1);
  const modes = shellModes(D, init.kMin ?? 1, init.kMax ?? 2, init.count ?? 12, rand);
  const amps = modes.map((k) => {
    const k2 = k.reduce((s, x) => s + x * x, 0);
    const a = k.map(() => rand() * 2 - 1);
    const ak = a.reduce((s, x, i) => s + x * k[i], 0) / k2;
    return a.map((x, i) => x - ak * k[i]);
  });
  const phases = modes.map(() => 2 * Math.PI * rand());
  // The rms of a sum of cosines with distinct wavevectors: the root of half their squares' sum.
  const ms = amps.reduce((s, a) => s + a.reduce((t, x) => t + x * x, 0), 0) / 2;
  const scale = ms > 0 ? ((init.amp ?? 1) * cs) / Math.sqrt(ms) : 0;
  spec.init = () => (x) => {
    const v = new Array<number>(D).fill(0);
    for (let m = 0; m < modes.length; m++) {
      const k = modes[m];
      let ph = phases[m];
      for (let i = 0; i < D; i++) ph += w * k[i] * x[i];
      const c = Math.cos(ph) * scale;
      const a = amps[m];
      for (let i = 0; i < D; i++) v[i] += a[i] * c;
    }
    return { rho: rho0, v, p: p0 };
  };
  return spec;
}
