// Turbulence driving in a box of D dimensions (src/hyper/sim_n.ts): the method of the 3D
// driving (hydro/drive.ts), Eswaran & Pope's (1988) Ornstein-Uhlenbeck modes in a band of
// wavenumbers with the solenoidal / compressive projection of Federrath et al. (2010), with
// D-dimensional wavevectors and amplitudes.
//
// The modes are every wavevector k_a = 2 pi n_a / L_a with integer n and kMin <= |n| <= kMax
// (one of each pair +-n), up to HYPER_DRIVE_MODES of them, shortest first. A shell holds about
// |n|^(D-1) of them: 44 for kMin = 1, kMax = 2 in 4D, 242 in 6D. The noise is scaled so that the
// acceleration's mean square over the box is accel^2 in the stationary state: the projection
// keeps zeta^2 (D - 1) + (1 - zeta)^2 of a vector's variance.
//
// The run's own buffer (not the device's shared 3D one), laid out for hyper/gen.ts:
//   n     (modes in use, 0 for none; steps so far, the random stream's counter; seed; D)
//   par   (correlation time tau, noise amplitude sigma, solenoidal weight zeta, 0)
//   mode  six vec4 per mode: k (components 0-3, 4-5), ar (the same), ai (the same), zeros
//         past D.
import type { DriveParams } from '../hydro/drive';

/** Most modes the shaders hold (hyper/gen.ts HYPER_DRIVE_MODES). */
export const HYPER_DRIVE_MODES = 256;
/** Size of the buffer: two vec4 of header, six vec4 per mode (within a uniform buffer's 64 KiB). */
export const HYPER_DRIVE_BYTES = 32 + HYPER_DRIVE_MODES * 96;

/** The driving is on: a force, a correlation time and a band that holds a wavevector. */
export const hyperDriveOn = (p: DriveParams): boolean => p.accel > 0 && p.tau > 0 && p.kMax >= p.kMin && p.kMax >= 1;

/**
 * The integer wavevectors of the band in D dimensions (one of each pair: the first nonzero
 * component positive), shortest first and then in lexical order, at most HYPER_DRIVE_MODES.
 */
export function hyperDriveModes(D: number, kMin: number, kMax: number): number[][] {
  // (Searched out to the band's edge, or to where the cube's corners are past it: a band too
  // wide for the cap is cut at the cap anyway.)
  const m = Math.min(Math.floor(kMax), Math.floor(Math.pow(4e6, 1 / D) / 2));
  const out: number[][] = [];
  const n = new Array<number>(D).fill(-m);
  for (;;) {
    const r = Math.hypot(...n);
    const first = n.find((c) => c !== 0) ?? 0;
    if (r >= kMin && r <= kMax && r > 0 && first > 0) out.push([...n]);
    let a = 0;
    while (a < D && n[a] === m) n[a++] = -m;
    if (a === D) break;
    n[a]++;
  }
  const lex = (p: number[], q: number[]) => {
    for (let a = 0; a < D; a++) if (p[a] !== q[a]) return p[a] - q[a];
    return 0;
  };
  out.sort((p, q) => Math.hypot(...p) - Math.hypot(...q) || lex(p, q));
  return out.slice(0, HYPER_DRIVE_MODES);
}

/** The noise amplitude sigma for an rms acceleration `accel` from `count` modes in D dimensions (hydro/drive.ts driveSigma). */
export function hyperDriveSigma(p: DriveParams, D: number, count: number): number {
  const kept = p.zeta * p.zeta * (D - 1) + (1 - p.zeta) * (1 - p.zeta);
  return count > 0 && kept > 0 ? p.accel / Math.sqrt(count * kept) : 0;
}

/** A small seeded generator (mulberry32) and unit normal deviates from it. */
function normals(seed: number): () => number {
  let s = (seed * 2654435761) >>> 0;
  const uniform = () => {
    s = (s + 0x6d2b79f5) >>> 0;
    let t = s;
    t = Math.imul(t ^ (t >>> 15), t | 1);
    t ^= t + Math.imul(t ^ (t >>> 7), t | 61);
    return (((t ^ (t >>> 14)) >>> 0) + 1) / 4294967297;
  };
  return () => Math.sqrt(-2 * Math.log(uniform())) * Math.cos(2 * Math.PI * uniform());
}

/** zeta times the part of g across k plus (1 - zeta) times the part along it. */
export function hyperProject(g: readonly number[], k: readonly number[], zeta: number): number[] {
  const kk = k.reduce((s, c) => s + c * c, 0);
  const along = g.reduce((s, c, a) => s + c * k[a], 0) / kk;
  return g.map((c, a) => zeta * (c - along * k[a]) + (1 - zeta) * along * k[a]);
}

/**
 * The buffer's contents for a run in a box of sides `lengths`: the modes' wavevectors and
 * amplitudes drawn from the stationary distribution (so that the driving is at full strength
 * from the start), or a header of no modes when the driving is off.
 */
export function packHyperDrive(p: DriveParams, lengths: readonly number[]): ArrayBuffer {
  const D = lengths.length;
  const buf = new ArrayBuffer(HYPER_DRIVE_BYTES);
  const u = new Uint32Array(buf);
  const f = new Float32Array(buf);
  const modes = hyperDriveOn(p) ? hyperDriveModes(D, p.kMin, p.kMax) : [];
  const sigma = hyperDriveSigma(p, D, modes.length);
  const seed = Math.max(0, Math.round(p.seed)) >>> 0;
  u.set([modes.length, 0, seed, D], 0);
  f.set([p.tau, sigma, p.zeta, 0], 4);
  const xi = normals(seed + 1);
  const pad8 = (v: readonly number[]) => [...v, ...new Array<number>(8 - v.length).fill(0)];
  modes.forEach((n, m) => {
    const k = n.map((c, a) => (2 * Math.PI * c) / lengths[a]);
    const amp = () => hyperProject([...Array(D).keys()].map(() => xi()), k, p.zeta).map((c) => sigma * c);
    const at = 8 + 24 * m;
    f.set(pad8(k), at);
    f.set(pad8(amp()), at + 8);
    f.set(pad8(amp()), at + 16);
  });
  return buf;
}
