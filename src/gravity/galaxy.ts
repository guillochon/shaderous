// A galaxy's static potential (gravity/galaxy.wgsl; plans/hybrid-particles.md G4): a logarithmic
// dark halo, a Miyamoto-Nagai stellar disk and a Hernquist bulge, about the box's center, in code
// units. The float64 mirror of the shader, for initial conditions and the tests, and the packing
// of P.gal.

export interface GalaxySpec {
  /** logarithmic halo, Phi = v0^2 / 2 ln(Rc^2 + R^2 + z^2 / q^2): its asymptotic circular speed, core radius and flattening */
  halo?: { v0: number; rc: number; q?: number };
  /** Miyamoto-Nagai disk, Phi = -G M / sqrt(R^2 + (a + sqrt(z^2 + b^2))^2): G M, scale length and scale height */
  disk?: { gm: number; a: number; b: number };
  /** Hernquist bulge, Phi = -G M / (r + a) */
  bulge?: { gm: number; a: number };
  /**
   * Logarithmic spiral arms, static in the frame turning with their pattern (gravity/galaxy.wgsl):
   * `arms` of pitch angle `pitch` (degrees), whose radial pull at the arms is `strength` of the
   * circular speed squared at r0 over R, tapered inside rIn, of scale height zs (0: none), ramped
   * up over `ramp` time units.
   */
  spiral?: { strength: number; arms: number; pitch: number; r0?: number; rIn?: number; zs?: number; ramp?: number };
}

/** The spiral's A0 = strength vc(r0)^2 tan(pitch) / arms (0 without one). */
export function spiralAmplitude(g: GalaxySpec): number {
  const s = g.spiral;
  if (!s || !(s.strength > 0) || !(s.arms > 0)) return 0;
  return (s.strength * galaxyVc2({ ...g, spiral: undefined }, s.r0 ?? 8) * Math.tan((s.pitch * Math.PI) / 180)) / s.arms;
}

/** The four vec4 of P.gal (hydro/common.wgsl): zeros without a galaxy. */
export function packGalaxy(g: GalaxySpec | undefined): number[] {
  const out = new Array<number>(16).fill(0);
  if (!g) return out;
  if (g.halo && g.halo.v0 > 0) out.splice(0, 3, g.halo.v0 ** 2, g.halo.rc ** 2, 1 / (g.halo.q ?? 1) ** 2);
  out[3] = 1;
  if (g.disk && g.disk.gm > 0) out.splice(4, 3, g.disk.gm, g.disk.a, g.disk.b);
  if (g.bulge && g.bulge.gm > 0) out.splice(8, 2, g.bulge.gm, g.bulge.a);
  const a0 = spiralAmplitude(g);
  if (a0 > 0) {
    const s = g.spiral!;
    out[7] = s.zs ?? 0;
    out[10] = s.ramp ?? 0;
    out[11] = s.rIn ?? 1;
    out[12] = a0;
    out[13] = s.arms;
    out[14] = 1 / Math.tan((s.pitch * Math.PI) / 180);
  }
  return out;
}

/** The potential at (x, y, z) from the center. */
export function galaxyPhi(g: GalaxySpec, x: number, y: number, z: number): number {
  let phi = 0;
  const R2 = x * x + y * y;
  if (g.halo && g.halo.v0 > 0) phi += 0.5 * g.halo.v0 ** 2 * Math.log(g.halo.rc ** 2 + R2 + (z * z) / (g.halo.q ?? 1) ** 2);
  if (g.disk && g.disk.gm > 0) {
    const w = g.disk.a + Math.sqrt(z * z + g.disk.b ** 2);
    phi -= g.disk.gm / Math.sqrt(R2 + w * w);
  }
  if (g.bulge && g.bulge.gm > 0) phi -= g.bulge.gm / (Math.sqrt(R2 + z * z) + g.bulge.a);
  return phi;
}

/** The acceleration at (x, y, z). */
export function galaxyAccel(g: GalaxySpec, x: number, y: number, z: number): [number, number, number] {
  const a: [number, number, number] = [0, 0, 0];
  const R2 = x * x + y * y;
  if (g.halo && g.halo.v0 > 0) {
    const iq2 = 1 / (g.halo.q ?? 1) ** 2;
    const q = g.halo.rc ** 2 + R2 + z * z * iq2;
    const f = g.halo.v0 ** 2 / q;
    a[0] -= f * x;
    a[1] -= f * y;
    a[2] -= f * z * iq2;
  }
  if (g.disk && g.disk.gm > 0) {
    const s = Math.sqrt(z * z + g.disk.b ** 2);
    const w = g.disk.a + s;
    const q = R2 + w * w;
    const f = g.disk.gm / (q * Math.sqrt(q));
    a[0] -= f * x;
    a[1] -= f * y;
    a[2] -= (f * z * w) / s;
  }
  if (g.bulge && g.bulge.gm > 0) {
    const r = Math.sqrt(R2 + z * z);
    if (r > 0) {
      const f = g.bulge.gm / (r * (r + g.bulge.a) ** 2);
      a[0] -= f * x;
      a[1] -= f * y;
      a[2] -= f * z;
    }
  }
  return a;
}

/** The circular speed squared in the midplane at radius R, R dPhi/dR. */
export function galaxyVc2(g: GalaxySpec, R: number): number {
  return -R * galaxyAccel(g, R, 0, 0)[0];
}

/** The epicyclic frequency squared at R, kappa^2 = R d(Omega^2)/dR + 4 Omega^2, by a centered difference. */
export function galaxyKappa2(g: GalaxySpec, R: number): number {
  const h = 1e-4 * R;
  const om2 = (r: number) => galaxyVc2(g, r) / (r * r);
  return (R * (om2(R + h) - om2(R - h))) / (2 * h) + 4 * om2(R);
}

/**
 * Phi(x + d) - Phi(x) as gravity/galaxy.wgsl forms it, from differences of each component's
 * quadratic form (no two large numbers subtracted), in float64: the tests hold it to the plain
 * difference, and the shader's float32 to this.
 */
export function galaxyDphi(g: GalaxySpec, x: readonly number[], d: readonly number[]): number {
  const y = [x[0] + d[0], x[1] + d[1], x[2] + d[2]];
  const dR2 = d[0] * (2 * x[0] + d[0]) + d[1] * (2 * x[1] + d[1]);
  const dz2 = d[2] * (2 * x[2] + d[2]);
  let s = 0;
  if (g.halo && g.halo.v0 > 0) {
    const iq2 = 1 / (g.halo.q ?? 1) ** 2;
    const q0 = g.halo.rc ** 2 + x[0] * x[0] + x[1] * x[1] + x[2] * x[2] * iq2;
    const dq = dR2 + dz2 * iq2;
    s += g.halo.v0 ** 2 * Math.atanh(dq / (2 * q0 + dq));
  }
  if (g.disk && g.disk.gm > 0) {
    const { gm, a, b } = g.disk;
    const s0 = Math.sqrt(x[2] * x[2] + b * b);
    const s1 = Math.sqrt(y[2] * y[2] + b * b);
    const ds = dz2 / (s0 + s1);
    const w0 = a + s0;
    const w1 = a + s1;
    const r0 = Math.sqrt(x[0] * x[0] + x[1] * x[1] + w0 * w0);
    const r1 = Math.sqrt(y[0] * y[0] + y[1] * y[1] + w1 * w1);
    s += (gm * (dR2 + ds * (w0 + w1))) / (r0 * r1 * (r0 + r1));
  }
  if (g.bulge && g.bulge.gm > 0) {
    const r0 = Math.hypot(x[0], x[1], x[2]);
    const r1 = Math.hypot(y[0], y[1], y[2]);
    const dr = r0 + r1 > 0 ? (dR2 + dz2) / (r0 + r1) : 0;
    s += (g.bulge.gm * dr) / ((r0 + g.bulge.a) * (r1 + g.bulge.a));
  }
  return s;
}

/** The spiral's potential at (x, y, z) at full strength (the ramp over), as gravity/galaxy.wgsl gal_sp_phi. */
export function spiralPhi(g: GalaxySpec, x: number, y: number, z: number): number {
  const a = spiralAmplitude(g);
  const R2 = x * x + y * y;
  if (!a || R2 <= 0) return 0;
  const s = g.spiral!;
  const rin = s.rIn ?? 1;
  const k = 1 / Math.tan((s.pitch * Math.PI) / 180);
  const psi = s.arms * (Math.atan2(y, x) - 0.5 * k * Math.log(R2));
  const S = s.zs ? 1 / Math.cosh(z / s.zs) : 1;
  return ((a * R2) / (R2 + rin * rin)) * S * Math.cos(psi);
}
