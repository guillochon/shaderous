// A live stellar disk and bulge (plans/hybrid-particles.md G7.2): the galaxy part's Miyamoto-Nagai
// disk and Hernquist bulge as particles, which the run then moves and whose pull it solves for,
// in place of their static potential (the halo stays static: galaxyStatic).
//
// Positions are drawn from the two densities themselves, so the particles' potential is the
// static one they replace, to their noise and the mesh: the disk's from a table of its density on
// (R, z) out to rMax and zMax, the bulge's from its mass profile out to rMax; each particle carries
// its share of the mass inside those bounds (the Miyamoto-Nagai disk's heavy tail beyond them is
// left out). Velocities follow Hernquist's (1993, ApJS 86, 389) moment method, in the full
// potential (halo, disk, bulge and, with self-gravity, a galaxy-gas flow's gas):
//
// - the disk's vertical dispersion from the vertical Jeans equation at each (R, z),
//   sigma_z^2 = (1 / rho) int_z^zMax rho dPhi/dz' dz';
// - its radial dispersion with sigma_R^2 proportional to the surface density (as an isothermal
//   sheet's vertical one is), scaled to make Toomre's Q = sigma_R kappa / (3.36 G Sigma) `toomre`
//   at 8 (kpc in the galaxy presets), and held under 0.7 of the circular speed;
// - its azimuthal dispersion from the epicyclic ratio, sigma_phi^2 = sigma_R^2 kappa^2 / (4 Omega^2),
//   and its mean rotation from the asymmetric drift,
//   v_phi^2 = v_c^2 + sigma_R^2 (dln(Sigma sigma_R^2)/dln R + 1 - kappa^2 / (4 Omega^2));
// - the bulge isotropic, sigma^2(r) = (1 / rho) int_r^inf rho v_c^2 / r' dr' (the potential taken
//   as spherical, through the midplane's circular speed).
//
// Each velocity component is drawn from a Gaussian of its dispersion, from a seeded generator. In a
// rotating frame the velocities are the frame's (Omega x r less).
import type { ParticleData } from '../../particles/particles';
import { galaxyVc2, galaxyAccel, type GalaxySpec } from '../../gravity/galaxy';
import type { GalaxyPart, SetupSpec } from '../spec';
import { galaxyOf } from './galaxy';
import { gasPull } from './flows/galaxy';
import { seeded } from './cluster';

/** The disk's density table: radii and heights. */
const NR = 720;
const NZ = 640;

/** The galaxy part's live stars, with their defaults. */
export function liveOf(spec: SetupSpec): Required<NonNullable<GalaxyPart['live']>> | undefined {
  const g = (spec.parts ?? []).find((p): p is GalaxyPart => p.kind === 'galaxy');
  const l = g?.live;
  // (Live stars need self-gravity, in 3D: without it the static disk and bulge stay.)
  const selfGravity = !!spec.physics?.gravity && spec.physics.gravity !== 'off';
  if (!l || !(l.count > 0 || (l.bulgeCount ?? 0) > 0) || !selfGravity || (spec.domain?.ndim ?? 3) !== 3) return undefined;
  const half = 0.5 * (spec.domain?.box ?? 1);
  return {
    count: Math.round(l.count),
    bulgeCount: Math.round(l.bulgeCount ?? l.count / 4),
    toomre: l.toomre ?? 1.5,
    rMax: Math.min(l.rMax ?? 0.9 * half, 0.98 * half),
    zMax: Math.min(l.zMax ?? 0.2 * half, 0.98 * half),
    seed: l.seed ?? 1,
  };
}

/** How many particles the live stars take (0: none). */
export function liveCount(spec: SetupSpec): number {
  const l = liveOf(spec);
  if (!l) return 0;
  const g = galaxyOf(spec, 1);
  return (g?.disk ? l.count : 0) + (g?.bulge ? l.bulgeCount : 0);
}

/** The Miyamoto-Nagai disk's density (G M given: divided by G here). */
function mnDensity(d: NonNullable<GalaxySpec['disk']>, G: number, R: number, z: number): number {
  const { a, b } = d;
  const zeta = Math.sqrt(z * z + b * b);
  const w = a + zeta;
  return ((b * b * d.gm) / (4 * Math.PI * G)) * (a * R * R + (a + 3 * zeta) * w * w) / ((R * R + w * w) ** 2.5 * zeta ** 3);
}

/** The live disk and bulge as particles. */
export function buildLiveGalaxy(spec: SetupSpec, G: number, ndim: 1 | 2 | 3): ParticleData | null {
  const l = liveOf(spec);
  const g = galaxyOf(spec, G);
  if (!l || !g || ndim !== 3) return null;
  const rnd = seeded(Math.round(l.seed) >>> 0);
  const gauss = () => Math.sqrt(-2 * Math.log(1 - rnd())) * Math.cos(2 * Math.PI * rnd());
  const gas = gasPull(spec, G, ndim);
  const vc2 = (R: number) => galaxyVc2(g, R) + (gas ? gas.vc2(R) : 0);
  const omega = spec.physics?.rotation?.omega?.[2] ?? 0;
  const nDisk = g.disk ? l.count : 0;
  const nBulge = g.bulge ? l.bulgeCount : 0;
  const n = nDisk + nBulge;
  const pos = new Float32Array(3 * n);
  const vel = new Float32Array(3 * n);
  const mass = new Float32Array(n);
  let k = 0;
  const put = (x: number, y: number, z: number, vx: number, vy: number, vz: number, m: number) => {
    pos[3 * k] = x;
    pos[3 * k + 1] = y;
    pos[3 * k + 2] = z;
    // (In a rotating frame: the frame's velocity, Omega x r less.)
    vel[3 * k] = vx + omega * y;
    vel[3 * k + 1] = vy - omega * x;
    vel[3 * k + 2] = vz;
    mass[k] = m;
    k++;
  };

  if (nDisk > 0) {
    const d = g.disk!;
    const dR = l.rMax / NR;
    const dz = l.zMax / NZ;
    // The density on cell centers, and each cell's mass (both sides of the plane).
    const rho = new Float64Array(NR * NZ);
    const cdf = new Float64Array(NR * NZ);
    let total = 0;
    for (let i = 0; i < NR; i++) {
      const R = (i + 0.5) * dR;
      for (let j = 0; j < NZ; j++) {
        const r = mnDensity(d, G, R, (j + 0.5) * dz);
        rho[i * NZ + j] = r;
        total += 2 * r * 2 * Math.PI * R * dR * dz;
        cdf[i * NZ + j] = total;
      }
    }
    // The surface density, and the vertical dispersion from the Jeans equation, by columns.
    const sigma = new Float64Array(NR);
    const sz2 = new Float32Array(NR * NZ);
    for (let i = 0; i < NR; i++) {
      const R = (i + 0.5) * dR;
      let s = 0;
      for (let j = 0; j < NZ; j++) s += rho[i * NZ + j];
      sigma[i] = 2 * s * dz;
      // (The gas's vertical pull: its sheet's, 2 pi G Sigma tanh(z / h), h its scale height.)
      const gs = gas ? gas.sigma(R) : 0;
      const h = gas && gs > 0 ? Math.max(gas.cs2 / (Math.PI * G * gs), 0.02) : 1;
      let acc = 0;
      for (let j = NZ - 1; j >= 0; j--) {
        const z = (j + 0.5) * dz;
        const gz = -galaxyAccel(g, R, 0, z)[2] + 2 * Math.PI * G * gs * Math.tanh(z / h);
        acc += rho[i * NZ + j] * gz * dz;
        sz2[i * NZ + j] = rho[i * NZ + j] > 0 ? acc / rho[i * NZ + j] : 0;
      }
    }
    // kappa^2 = (1 / R^3) d(R^2 v_c^2)/dR, Omega^2 = v_c^2 / R^2.
    const kap2 = (R: number) => {
      const e = 1e-3 * Math.max(R, 0.01);
      return ((R + e) ** 2 * vc2(R + e) - (R - e) ** 2 * vc2(R - e)) / (2 * e * R ** 3);
    };
    const sigAt = (R: number) => {
      const f = Math.min(Math.max(R / dR - 0.5, 0), NR - 1.000001);
      const i = Math.floor(f);
      return sigma[i] + (sigma[i + 1] - sigma[i]) * (f - i);
    };
    // sigma_R^2 = C Sigma, C from Q at 8.
    const R0 = Math.min(8, 0.9 * l.rMax);
    const sR0 = (l.toomre * 3.36 * G * sigAt(R0)) / Math.sqrt(kap2(R0));
    const C = (sR0 * sR0) / sigAt(R0);
    const sR2 = (R: number) => Math.min(C * sigAt(R), 0.49 * vc2(R));
    const mDisk = total / nDisk;
    for (let p = 0; p < nDisk; p++) {
      // The cell, by bisection on the cumulative mass; uniform within it (in R^2 for area).
      const u = rnd() * total;
      let lo = 0;
      let hi = NR * NZ - 1;
      while (lo < hi) {
        const mid = (lo + hi) >> 1;
        if (cdf[mid] < u) lo = mid + 1;
        else hi = mid;
      }
      const i = Math.floor(lo / NZ);
      const j = lo % NZ;
      const R = Math.sqrt((i * dR) ** 2 + rnd() * (((i + 1) * dR) ** 2 - (i * dR) ** 2));
      const zAbs = (j + rnd()) * dz;
      const z = rnd() < 0.5 ? -zAbs : zAbs;
      const phi = 2 * Math.PI * rnd();
      const c = Math.cos(phi);
      const s = Math.sin(phi);
      // Its dispersions and mean rotation.
      const v2 = vc2(R);
      const k2 = kap2(R);
      const om2 = v2 / (R * R);
      const sr2 = sR2(R);
      const ratio = Math.min(k2 / (4 * Math.max(om2, 1e-30)), 1);
      const e = 1e-3 * Math.max(R, 0.01);
      const dln = (Math.log(sigAt(R + e) * sR2(R + e)) - Math.log(sigAt(Math.max(R - e, 1e-6)) * sR2(Math.max(R - e, 1e-6)))) / (Math.log(R + e) - Math.log(Math.max(R - e, 1e-6)));
      const vphi = Math.sqrt(Math.max(v2 + sr2 * (dln + 1 - ratio), 0));
      const vR = Math.sqrt(sr2) * gauss();
      const vp = vphi + Math.sqrt(sr2 * ratio) * gauss();
      const vz = Math.sqrt(Math.max(sz2[i * NZ + j], 0)) * gauss();
      put(R * c, R * s, z, vR * c - vp * s, vR * s + vp * c, vz, mDisk);
    }
  }

  if (nBulge > 0) {
    const b = g.bulge!;
    const M = b.gm / G;
    // Hernquist: M(<r) = M r^2 / (r + a)^2, so r = a sqrt(u) / (1 - sqrt(u)) for the share u.
    const uMax = (l.rMax / (l.rMax + b.a)) ** 2;
    const rhoB = (r: number) => (M * b.a) / (2 * Math.PI * r * (r + b.a) ** 3);
    // sigma^2(r) on a logarithmic table, the integral from the outside in (out to 100 rMax).
    const NB = 1200;
    const r0 = 1e-4 * b.a;
    const r1 = 100 * l.rMax;
    const q = Math.log(r1 / r0) / (NB - 1);
    const s2 = new Float64Array(NB);
    let acc = 0;
    for (let i = NB - 1; i >= 0; i--) {
      const r = r0 * Math.exp(i * q);
      const dr = r * q;
      acc += rhoB(r) * (vc2(r) / r) * dr;
      s2[i] = acc / rhoB(r);
    }
    const sAt = (r: number) => {
      const f = Math.min(Math.max(Math.log(r / r0) / q, 0), NB - 1.000001);
      const i = Math.floor(f);
      return s2[i] + (s2[i + 1] - s2[i]) * (f - i);
    };
    const mB = (M * uMax) / nBulge;
    for (let p = 0; p < nBulge; p++) {
      const su = Math.sqrt(rnd() * uMax);
      const r = (b.a * su) / (1 - su);
      const ct = 2 * rnd() - 1;
      const st = Math.sqrt(1 - ct * ct);
      const ph = 2 * Math.PI * rnd();
      const sg = Math.sqrt(Math.max(sAt(r), 0));
      put(r * st * Math.cos(ph), r * st * Math.sin(ph), r * ct, sg * gauss(), sg * gauss(), sg * gauss(), mB);
    }
  }
  return { pos, vel, mass };
}

/** Particle sets one after another (masses per particle). */
export function joinParticles(sets: ParticleData[]): ParticleData {
  const n = sets.reduce((s, d) => s + d.pos.length / 3, 0);
  const pos = new Float32Array(3 * n);
  const vel = new Float32Array(3 * n);
  const mass = new Float32Array(n);
  let flags: Uint32Array | undefined;
  let k = 0;
  for (const d of sets) {
    const m = d.pos.length / 3;
    pos.set(d.pos, 3 * k);
    if (d.vel) vel.set(d.vel, 3 * k);
    if (typeof d.mass === 'number') mass.fill(d.mass, k, k + m);
    else mass.set(d.mass, k);
    if (d.flags) {
      flags ??= new Uint32Array(n);
      flags.set(d.flags, k);
    }
    k += m;
  }
  return { pos, vel, mass, ...(flags ? { flags } : {}) };
}
