// Initial states for a box on the D-dimensional solver, as a setup document gives them
// (domain.hyper.init; src/setup/spec.ts HyperSetup): gas at rest, a sound wave along the
// diagonal, random velocity modes (decaying turbulence), shock tubes along the diagonal, a
// Kelvin-Helmholtz shear layer, a blast or a pulse of sound at the centre, Rayleigh-Taylor
// layers, or two rippled slabs colliding along one axis (branes). Each is a function of
// the D coordinates of a cell's center, relative to the box center (HyperSpec.init).
import type { HyperObstacle, HyperSpec } from '../problems/types';

export interface HyperInitSetup {
  /** 'rest' (the default: the background, moving at its velocity along x, y and z), 'wave', 'modes', 'tube', 'shear', 'blast', 'pulse', 'layers' or 'branes'. */
  kind?: 'rest' | 'wave' | 'modes' | 'tube' | 'shear' | 'blast' | 'pulse' | 'layers' | 'branes';
  /** wave: the relative amplitude of the density; modes: the rms Mach number. */
  amp?: number;
  /** modes: the shell of wavenumbers, in units of the box (default 1 to 2), and how many modes (default 12). */
  kMin?: number;
  kMax?: number;
  count?: number;
  seed?: number;
  /** tube: the two states, at rest (default Sod's: 1 and 1, 0.125 and 0.1). */
  rhoL?: number;
  pL?: number;
  rhoR?: number;
  pR?: number;
  /** shear: the slab's density and the gas's around it (default twice the background's, and the background's). */
  rhoIn?: number;
  rhoOut?: number;
  /** shear: the slab's speed relative to the gas around it (default 1), and its thickness (default 0.5). */
  shear?: number;
  width?: number;
  /** shear: the seeded mode's wavelengths across x in a length of 1 (default 2), the width of its layers (sigma, default 0.035), and how much it varies along each axis past y (default 0.2). blast, pulse: sigma is the Gaussian's width (default 0.025 and 0.04). */
  modes?: number;
  sigma?: number;
  zmod?: number;
  /** blast: the energy released (default 1). */
  energy?: number;
  /**
   * layers: heavy gas (rhoTop, default 2) over light (rhoBottom, default 1) in hydrostatic balance
   * with the uniform field (down: -z, or -y in two dimensions), the background's pressure at the
   * interface through the middle; the kick (amp, default 0.05) along the vertical,
   * -amp * prod over the other axes of (1 + cos(2 pi modes x)) / 2 * (1 + cos(2 pi h)) / 2, `modes`
   * wavelengths across (default 2), vanishing at the top and bottom of a unit box.
   */
  rhoTop?: number;
  rhoBottom?: number;
  /**
   * branes: two slabs of dense gas (rhoIn, default 10 times the background's), `width` thick
   * (default 0.1) along `axis` (default the last: w in four dimensions), their middles `gap` apart
   * (default 0.5) about the box center, each moving at `speed` (default 1) toward the other,
   * through the background at rest, at one pressure. Each slab's middle is moved along `axis` by
   * amp * prod over the other axes of cos(2 pi modes x) (amp default 0.02, modes default 2). The
   * second slab's ripple is shifted by a quarter wavelength along the first other axis (x, or y
   * when the slabs are thin along x), so that the two meet first in patches.
   */
  axis?: number;
  gap?: number;
  speed?: number;
}

export interface HyperSetup {
  dims: number;
  nw?: number;
  /** 'f32' (the default) or 'f16': HyperSpec.precision. */
  precision?: 'f32' | 'f16';
  init?: HyperInitSetup;
  /** The faces of the axes past z (w, v, u): HyperSpec.bc. */
  bc?: { lo: number[]; hi: number[] };
  /** Solid obstacles: HyperSpec.obstacles. */
  obstacles?: HyperObstacle[];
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
export function hyperOfSetup(h: HyperSetup, ctx: { rho0: number; p0: number; cs: number; box: number; v0?: readonly number[]; g?: readonly number[] }): HyperSpec {
  const D = h.dims;
  const init = h.init ?? {};
  const kind = init.kind ?? 'rest';
  const { rho0, p0, cs, box } = ctx;
  const spec: HyperSpec = {
    dims: D,
    ...(h.nw !== undefined ? { nw: h.nw } : {}),
    ...(h.precision !== undefined ? { precision: h.precision } : {}),
    ...(h.bc ? { bc: { lo: [...h.bc.lo], hi: [...h.bc.hi] } } : {}),
    ...(h.obstacles?.length ? { obstacles: h.obstacles.map((o) => ({ ...o })) } : {}),
  };
  if (kind === 'rest') {
    // (The background's velocity along x, y and z: a stream, past an obstacle say.)
    const v = [...Array(D).keys()].map((a) => (a < 3 ? (ctx.v0?.[a] ?? 0) : 0));
    spec.init = () => () => ({ rho: rho0, v, p: p0 });
    return spec;
  }
  if (kind === 'layers') {
    // The uniform grid's Rayleigh-Taylor (setup/parts/flows/rayleigh_taylor.ts) in D dimensions:
    // up is the last of x, y, z, and the kick's factor across is a product over every other axis.
    const up = Math.min(D, 3) - 1;
    const g = -(ctx.g?.[up] ?? 0);
    const top = init.rhoTop ?? 2;
    const bottom = init.rhoBottom ?? 1;
    const amp = init.amp ?? 0.05;
    const k = 2 * Math.round(init.modes ?? 2);
    spec.init = () => (x) => {
      const hgt = x[up];
      const rho = hgt > 0 ? top : bottom;
      let across = 1;
      for (let a = 0; a < D; a++) if (a !== up) across *= 0.5 * (1 + Math.cos(k * Math.PI * x[a]));
      const v = new Array<number>(D).fill(0);
      v[up] = -amp * across * 0.5 * (1 + Math.cos(2 * Math.PI * hgt));
      // Hydrostatic: dp/dh = -rho g, continuous across the interface.
      return { rho, v, p: p0 - g * rho * hgt };
    };
    return spec;
  }
  if (kind === 'branes') {
    // Two rippled slabs across one axis, closing on each other at the center.
    const ax = Math.min(D - 1, Math.max(0, Math.round(init.axis ?? D - 1)));
    const shifted = ax === 0 ? 1 : 0;
    const rhoIn = init.rhoIn ?? 10 * rho0;
    const half = 0.5 * (init.width ?? 0.1);
    const mid = 0.5 * (init.gap ?? 0.5);
    const speed = init.speed ?? 1;
    const amp = init.amp ?? 0.02;
    const k = 2 * Math.PI * (init.modes ?? 2);
    spec.init = () => (x) => {
      let r1 = amp;
      let r2 = amp;
      for (let a = 0; a < D; a++) {
        if (a === ax) continue;
        r1 *= Math.cos(k * x[a]);
        r2 *= a === shifted ? Math.sin(k * x[a]) : Math.cos(k * x[a]);
      }
      const s = x[ax];
      const v = new Array<number>(D).fill(0);
      if (Math.abs(s - (-mid + r1)) < half) {
        v[ax] = speed;
        return { rho: rhoIn, v, p: p0 };
      }
      if (Math.abs(s - (mid + r2)) < half) {
        v[ax] = -speed;
        return { rho: rhoIn, v, p: p0 };
      }
      return { rho: rho0, v, p: p0 };
    };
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
  if (kind === 'tube') {
    // Two shock tubes along (1, ..., 1), periodic: with s the sum of the coordinates, the left
    // state where s, wrapped into [0, 1), is below 1/2 and the right state above. The tube at
    // s = 1/2 has the left state on its lower side (Sod's way round), the one at s = 0 the other.
    // At a distance d from a tube along the diagonal, s moves by d sqrt(D): the two are
    // 1 / (2 sqrt(D)) apart. A cell centered on one (even D, even n) takes the two states' mean.
    const L = { rho: init.rhoL ?? 1, p: init.pL ?? 1 };
    const R = { rho: init.rhoR ?? 0.125, p: init.pR ?? 0.1 };
    const v = new Array(D).fill(0);
    spec.init = () => (x) => {
      const s = x.reduce((t, xi) => t + xi, 0);
      const u = s - Math.floor(s);
      const tie = Math.min(Math.abs(u - 0.5), u, 1 - u) < 1e-9;
      if (tie) return { rho: 0.5 * (L.rho + R.rho), v, p: 0.5 * (L.p + R.p) };
      return u < 0.5 ? { rho: L.rho, v, p: L.p } : { rho: R.rho, v, p: R.p };
    };
    return spec;
  }
  if (kind === 'blast') {
    // A point explosion: the energy `energy` added as heat to the gas at rest, in a Gaussian of
    // width sigma about the centre, so its total over the D-dimensional box is exact for any D
    // (to the grid's sampling). gamma from the background's sound speed, cs^2 = gamma p0 / rho0.
    const E = init.energy ?? 1;
    const sig = init.sigma ?? 0.025;
    const gamma = (cs * cs * rho0) / p0;
    const peak = ((gamma - 1) * E) / (2 * Math.PI * sig * sig) ** (D / 2);
    spec.init = () => (x) => {
      const r2 = x.reduce((t, xi) => t + xi * xi, 0);
      return { rho: rho0, v: new Array(D).fill(0), p: p0 + peak * Math.exp(-r2 / (2 * sig * sig)) };
    };
    return spec;
  }
  if (kind === 'pulse') {
    // A pulse of sound: the gas at rest, denser by amp times a Gaussian of width sigma at the
    // centre, its pressure raised to match (an adiabatic perturbation, cs^2 = dp / drho).
    const a = init.amp ?? 0.01;
    const sig = init.sigma ?? 0.04;
    spec.init = () => (x) => {
      const g = a * Math.exp(-x.reduce((t, xi) => t + xi * xi, 0) / (2 * sig * sig));
      return { rho: rho0 * (1 + g), v: new Array(D).fill(0), p: p0 + cs * cs * rho0 * g };
    };
    return spec;
  }
  if (kind === 'shear') {
    // The uniform grid's Kelvin-Helmholtz (setup/parts/flows/kelvin_helmholtz.ts), at D = 3 the
    // same cell for cell: a slab |y| < width / 2 moving at +shear / 2 along x through gas moving
    // at -shear / 2, at one pressure, with a kick along y of one mode in x, in Gaussian layers
    // at the slab's two edges, varying by zmod along each axis past y (z, w, v, u).
    const rhoIn = init.rhoIn ?? 2 * rho0;
    const rhoOut = init.rhoOut ?? rho0;
    const edge = 0.5 * (init.width ?? 0.5);
    const [vIn, vOut] = [0.5 * (init.shear ?? 1), -0.5 * (init.shear ?? 1)];
    const amp = init.amp ?? 0.1;
    const k = 2 * (init.modes ?? 2);
    const sig = init.sigma ?? 0.035;
    const zmod = init.zmod ?? 0.2;
    spec.init = () => (x) => {
      const y = x[1] ?? 0;
      const env = Math.exp(-((y - edge) ** 2) / (2 * sig * sig)) + Math.exp(-((y + edge) ** 2) / (2 * sig * sig));
      let mod = 1;
      for (let a = 2; a < D; a++) mod *= 1 + zmod * Math.cos(2 * Math.PI * x[a]);
      const inner = Math.abs(y) < edge;
      const v = new Array<number>(D).fill(0);
      v[0] = inner ? vIn : vOut;
      if (D > 1) v[1] = amp * Math.sin(k * Math.PI * x[0]) * mod * env;
      return { rho: inner ? rhoIn : rhoOut, v, p: p0 };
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
