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

// ---- a razor-thin exponential disk's own pull (Freeman 1970), for a self-gravitating gas disk ----

/** Modified Bessel functions I0, I1, K0, K1 (Abramowitz & Stegun 9.8.1-9.8.8: relative error under 2e-7). */
export function besselI0(x: number): number {
  const ax = Math.abs(x);
  if (ax < 3.75) {
    const t = (x / 3.75) ** 2;
    return 1 + t * (3.5156229 + t * (3.0899424 + t * (1.2067492 + t * (0.2659732 + t * (0.0360768 + t * 0.0045813)))));
  }
  const t = 3.75 / ax;
  return (Math.exp(ax) / Math.sqrt(ax)) * (0.39894228 + t * (0.01328592 + t * (0.00225319 + t * (-0.00157565 + t * (0.00916281 + t * (-0.02057706 + t * (0.02635537 + t * (-0.01647633 + t * 0.00392377))))))));
}
export function besselI1(x: number): number {
  const ax = Math.abs(x);
  let v: number;
  if (ax < 3.75) {
    const t = (x / 3.75) ** 2;
    v = ax * (0.5 + t * (0.87890594 + t * (0.51498869 + t * (0.15084934 + t * (0.02658733 + t * (0.00301532 + t * 0.00032411))))));
  } else {
    const t = 3.75 / ax;
    v = (Math.exp(ax) / Math.sqrt(ax)) * (0.39894228 + t * (-0.03988024 + t * (-0.00362018 + t * (0.00163801 + t * (-0.01031555 + t * (0.02282967 + t * (-0.02895312 + t * (0.01787654 - t * 0.00420059))))))));
  }
  return x < 0 ? -v : v;
}
export function besselK0(x: number): number {
  if (x <= 2) {
    const t = (x * x) / 4;
    return -Math.log(x / 2) * besselI0(x) + (-0.57721566 + t * (0.4227842 + t * (0.23069756 + t * (0.0348859 + t * (0.00262698 + t * (0.0001075 + t * 0.0000074))))));
  }
  const t = 2 / x;
  return (Math.exp(-x) / Math.sqrt(x)) * (1.25331414 + t * (-0.07832358 + t * (0.02189568 + t * (-0.01062446 + t * (0.00587872 + t * (-0.0025154 + t * 0.00053208))))));
}
export function besselK1(x: number): number {
  if (x <= 2) {
    const t = (x * x) / 4;
    return Math.log(x / 2) * besselI1(x) + (1 / x) * (1 + t * (0.15443144 + t * (-0.67278579 + t * (-0.18156897 + t * (-0.01919402 + t * (-0.00110404 - t * 0.00004686))))));
  }
  const t = 2 / x;
  return (Math.exp(-x) / Math.sqrt(x)) * (1.25331414 + t * (0.23498619 + t * (-0.0365562 + t * (0.01504268 + t * (-0.00780353 + t * (0.00325614 - t * 0.00068245))))));
}

/**
 * The circular speed squared in the plane of a razor-thin exponential disk of central surface
 * density sigma0 and scale length rd (Freeman 1970): 4 pi G sigma0 rd y^2 (I0 K0 - I1 K1), y = R / 2 rd.
 */
export function expDiskVc2(G: number, sigma0: number, rd: number, R: number): number {
  if (!(R > 0)) return 0;
  const y = R / (2 * rd);
  // Far out the products' difference is a small part of each, which the approximations' rounding
  // spoils: there their asymptotic series, I0 K0 - I1 K1 = (1 + 9 / 8y^2) / 4y^3, the mass's
  // Keplerian pull and the disk's quadrupole (to 1e-4 at y = 12).
  if (y > 12) return ((G * 2 * Math.PI * sigma0 * rd * rd) / R) * (1 + 9 / (8 * y * y));
  return 4 * Math.PI * G * sigma0 * rd * y * y * (besselI0(y) * besselK0(y) - besselI1(y) * besselK1(y));
}
