// A disk galaxy's ring diagnostics (plans/hybrid-particles.md G5.3), from the gas's cells: in
// annuli about the box's center, the surface density Sigma(R), the mass-weighted rotation speed
// and radial and azimuthal velocity dispersions, the gas's Toomre Q = cs kappa / (pi G Sigma)
// (kappa from the rotation curve), and the amplitudes of the surface density's azimuthal modes
// m = 1 to 6 over its mean (from Sigma in 64 azimuthal bins per annulus). On the CPU, from a
// readback of the state (or of the leaf cells on blocks).

export interface RingCells {
  count: number;
  x: (q: number) => number;
  y: (q: number) => number;
  /** the cell's volume (its area in 2D) */
  dv: (q: number) => number;
  /** (rho, rho v) of each cell, four floats each */
  u1: Float32Array;
}

export interface Ring {
  R: number;
  sigma: number;
  vphi: number;
  sigmaR: number;
  sigmaPhi: number;
  /** |a_m| / a_0 for m = 1..6 */
  modes: number[];
}

const AZIMUTHS = 64;
const MODES = 6;

/** Rings of width w from r0 to r1. */
export function diskRings(c: RingCells, r0: number, r1: number, w: number): Ring[] {
  const n = Math.max(1, Math.round((r1 - r0) / w));
  const mass = new Float64Array(n * AZIMUTHS);
  const sums = Array.from({ length: n }, () => ({ m: 0, vp: 0, vr: 0, vp2: 0, vr2: 0 }));
  for (let q = 0; q < c.count; q++) {
    const x = c.x(q);
    const y = c.y(q);
    const R = Math.hypot(x, y);
    const k = Math.floor((R - r0) / w);
    if (k < 0 || k >= n || R === 0) continue;
    const rho = c.u1[4 * q];
    if (!(rho > 0)) continue;
    const m = rho * c.dv(q);
    const vx = c.u1[4 * q + 1] / rho;
    const vy = c.u1[4 * q + 2] / rho;
    const vr = (x * vx + y * vy) / R;
    const vp = (x * vy - y * vx) / R;
    const s = sums[k];
    s.m += m;
    s.vp += m * vp;
    s.vr += m * vr;
    s.vp2 += m * vp * vp;
    s.vr2 += m * vr * vr;
    const a = Math.floor(((Math.atan2(y, x) + Math.PI) / (2 * Math.PI)) * AZIMUTHS) % AZIMUTHS;
    mass[k * AZIMUTHS + a] += m;
  }
  return sums.map((s, k) => {
    const R = r0 + (k + 0.5) * w;
    const area = Math.PI * ((R + w / 2) ** 2 - (R - w / 2) ** 2);
    const vp = s.m > 0 ? s.vp / s.m : 0;
    const vr = s.m > 0 ? s.vr / s.m : 0;
    const modes: number[] = [];
    let a0 = 0;
    for (let a = 0; a < AZIMUTHS; a++) a0 += mass[k * AZIMUTHS + a];
    for (let m = 1; m <= MODES; m++) {
      let re = 0;
      let im = 0;
      for (let a = 0; a < AZIMUTHS; a++) {
        const ph = (2 * Math.PI * m * (a + 0.5)) / AZIMUTHS;
        re += mass[k * AZIMUTHS + a] * Math.cos(ph);
        im += mass[k * AZIMUTHS + a] * Math.sin(ph);
      }
      modes.push(a0 > 0 ? Math.hypot(re, im) / a0 : 0);
    }
    return {
      R, sigma: s.m / area, vphi: vp,
      sigmaR: s.m > 0 ? Math.sqrt(Math.max(s.vr2 / s.m - vr * vr, 0)) : 0,
      sigmaPhi: s.m > 0 ? Math.sqrt(Math.max(s.vp2 / s.m - vp * vp, 0)) : 0,
      modes,
    };
  });
}

/** The gas's Toomre Q of each ring: cs kappa / (pi G Sigma), kappa^2 = (2 v / R)(v / R + dv/dR) from the rings' rotation. */
export function ringToomre(rings: Ring[], cs: number, G: number): number[] {
  return rings.map((r, k) => {
    const a = rings[Math.max(k - 1, 0)];
    const b = rings[Math.min(k + 1, rings.length - 1)];
    const dv = b.R > a.R ? (b.vphi - a.vphi) / (b.R - a.R) : 0;
    const k2 = ((2 * r.vphi) / r.R) * (r.vphi / r.R + dv);
    return r.sigma > 0 ? (cs * Math.sqrt(Math.max(k2, 0))) / (Math.PI * G * r.sigma) : Infinity;
  });
}
