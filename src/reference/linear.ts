// Float64 exact solutions for three verification tests (docs/numerics.md sections 21 and 24):
//
// - Linear waves of ideal MHD (Gardiner & Stone 2005, section 4.2): the speeds and right
//   eigenvectors of the fast, Alfven, slow and entropy waves, in the primitive variables along
//   the wave, from the analytic speeds and the null vector of A - lambda I.
// - A linear wave of radiation hydrodynamics with Shaderous's M1 equations (section 24) at f = 0,
//   where chi = 1/3: one Fourier mode evolved exactly by the matrix exponential of the 5 x 5
//   linear operator over (delta rho, delta u, delta T, delta E, delta F).
// - A steady radiative shock in the diffusion limit of the same equations, with the gas and the
//   radiation out of equilibrium (as Lowrie & Edwards 2008 solve grey nonequilibrium diffusion):
//   two ODEs for E and F, the gas from the conserved fluxes of mass, momentum and energy, the
//   embedded hydrodynamic shock where the trajectory from upstream meets the one from downstream.
//
// Units are Shaderous's: magnetic pressure B^2 / 2; an ideal gas with R = 1 (p = rho T,
// e = T / (gamma - 1)); opacities per unit mass; radiation momentum g = kappa_R rho F / c.

// ---------------------------------------------------------------------------------------------
// Linear waves of ideal MHD

export type MhdWaveKind = 'fast' | 'alfven' | 'slow' | 'entropy';

/** A uniform state, its field in the wave's frame: bn along the wave, bt1 and bt2 across it. */
export interface MhdBackground {
  rho: number;
  p: number;
  gamma: number;
  /** velocity along the wave (the others are 0) */
  vn: number;
  bn: number;
  bt1: number;
  bt2: number;
}

/** The characteristic speeds of a uniform state, relative to the gas. */
export function mhdWaveSpeeds(bg: MhdBackground): { fast: number; alfven: number; slow: number; sound: number } {
  const cs2 = (bg.gamma * bg.p) / bg.rho;
  const ca2 = (bg.bn * bg.bn) / bg.rho;
  const b2 = (bg.bn * bg.bn + bg.bt1 * bg.bt1 + bg.bt2 * bg.bt2) / bg.rho;
  const s = cs2 + b2;
  const d = Math.sqrt(Math.max(0, s * s - 4 * cs2 * ca2));
  return { fast: Math.sqrt(0.5 * (s + d)), alfven: Math.sqrt(ca2), slow: Math.sqrt(Math.max(0, 0.5 * (s - d))), sound: Math.sqrt(cs2) };
}

/**
 * The matrix A of the primitive equations along the wave, w_t + A w_n = 0, over
 * w = (rho, vn, vt1, vt2, p, bt1, bt2) (bn is constant).
 */
export function mhdPrimitiveMatrix(bg: MhdBackground): number[][] {
  const { rho, p, gamma, vn: v, bn, bt1, bt2 } = bg;
  return [
    [v, rho, 0, 0, 0, 0, 0],
    [0, v, 0, 0, 1 / rho, bt1 / rho, bt2 / rho],
    [0, 0, v, 0, 0, -bn / rho, 0],
    [0, 0, 0, v, 0, 0, -bn / rho],
    [0, gamma * p, 0, 0, v, 0, 0],
    [0, bt1, -bn, 0, 0, v, 0],
    [0, bt2, 0, -bn, 0, 0, v],
  ];
}

/**
 * A null vector of the square matrix M (rank n - 1), by Gaussian elimination with complete
 * pivoting: the column whose pivot is last (and smallest) is the free one.
 */
export function nullVector(M: number[][]): number[] {
  const n = M.length;
  const a = M.map((r) => [...r]);
  const col = [...Array(n).keys()];
  for (let k = 0; k < n - 1; k++) {
    let bi = k;
    let bj = k;
    for (let i = k; i < n; i++)
      for (let j = k; j < n; j++) if (Math.abs(a[i][j]) > Math.abs(a[bi][bj])) [bi, bj] = [i, j];
    [a[k], a[bi]] = [a[bi], a[k]];
    for (const r of a) [r[k], r[bj]] = [r[bj], r[k]];
    [col[k], col[bj]] = [col[bj], col[k]];
    for (let i = k + 1; i < n; i++) {
      const w = a[i][k] / a[k][k];
      for (let j = k; j < n; j++) a[i][j] -= w * a[k][j];
    }
  }
  // Free variable: the last column, set to 1; back-substitute the others.
  const y = new Array<number>(n).fill(0);
  y[n - 1] = 1;
  for (let i = n - 2; i >= 0; i--) {
    let s = 0;
    for (let j = i + 1; j < n; j++) s += a[i][j] * y[j];
    y[i] = -s / a[i][i];
  }
  const x = new Array<number>(n).fill(0);
  for (let k = 0; k < n; k++) x[col[k]] = y[k];
  return x;
}

/**
 * The right-moving wave of a kind (speed vn + c; the entropy wave moves with the gas): its speed
 * and right eigenvector over (rho, vn, vt1, vt2, p, bt1, bt2), scaled so its largest component
 * is 1 in size and its density (else its first nonzero component) positive.
 */
export function mhdEigenvector(bg: MhdBackground, kind: MhdWaveKind): { speed: number; w: number[] } {
  const s = mhdWaveSpeeds(bg);
  const speed = bg.vn + (kind === 'fast' ? s.fast : kind === 'alfven' ? s.alfven : kind === 'slow' ? s.slow : 0);
  // (The speeds are distinct for a field oblique to the wave, so each null space is a line.)
  const A = mhdPrimitiveMatrix(bg);
  const w = nullVector(A.map((r, i) => r.map((x, j) => x - (i === j ? speed : 0))));
  const big = Math.max(...w.map(Math.abs));
  const lead = Math.abs(w[0]) > 1e-12 * big ? w[0] : w.find((x) => Math.abs(x) > 1e-12 * big)!;
  const f = Math.sign(lead) / big;
  return { speed, w: w.map((x) => x * f) };
}

// ---------------------------------------------------------------------------------------------
// Small complex matrices

/** A complex n x n matrix, row-major. */
export interface CMat {
  n: number;
  re: Float64Array;
  im: Float64Array;
}

export const cmat = (n: number): CMat => ({ n, re: new Float64Array(n * n), im: new Float64Array(n * n) });

export function cmul(a: CMat, b: CMat): CMat {
  const n = a.n;
  const c = cmat(n);
  for (let i = 0; i < n; i++)
    for (let k = 0; k < n; k++) {
      const ar = a.re[i * n + k];
      const ai = a.im[i * n + k];
      if (ar === 0 && ai === 0) continue;
      for (let j = 0; j < n; j++) {
        c.re[i * n + j] += ar * b.re[k * n + j] - ai * b.im[k * n + j];
        c.im[i * n + j] += ar * b.im[k * n + j] + ai * b.re[k * n + j];
      }
    }
  return c;
}

const cnorm1 = (a: CMat) => {
  let m = 0;
  for (let j = 0; j < a.n; j++) {
    let s = 0;
    for (let i = 0; i < a.n; i++) s += Math.hypot(a.re[i * a.n + j], a.im[i * a.n + j]);
    m = Math.max(m, s);
  }
  return m;
};

/** exp(t L), by scaling and squaring of the Taylor series (to double precision). */
export function cexpm(L: CMat, t: number): CMat {
  const n = L.n;
  const s = Math.max(0, Math.ceil(Math.log2(Math.max(cnorm1(L) * Math.abs(t), 1e-300))) + 1);
  const h = t / 2 ** s;
  const B = cmat(n);
  for (let i = 0; i < n * n; i++) {
    B.re[i] = L.re[i] * h;
    B.im[i] = L.im[i] * h;
  }
  let E = cmat(n);
  let term = cmat(n);
  for (let i = 0; i < n; i++) {
    E.re[i * n + i] = 1;
    term.re[i * n + i] = 1;
  }
  for (let k = 1; k < 40; k++) {
    term = cmul(term, B);
    for (let i = 0; i < n * n; i++) {
      term.re[i] /= k;
      term.im[i] /= k;
      E.re[i] += term.re[i];
      E.im[i] += term.im[i];
    }
    if (cnorm1(term) < 1e-18) break;
  }
  for (let i = 0; i < s; i++) E = cmul(E, E);
  return E;
}

// ---------------------------------------------------------------------------------------------
// The linear radiation-hydro wave

/** A uniform gas at rest with its radiation in equilibrium (E = a T^4, F = 0). */
export interface RadLinearBackground {
  rho: number;
  T: number;
  gamma: number;
  /** radiation constant */
  a: number;
  /** speed of light (the reduced one is the same: r = 1) */
  c: number;
  /** absorption (Planck) and total (Rosseland) opacities per unit mass */
  kappaP: number;
  kappaR: number;
}

/**
 * The linear operator L of one Fourier mode exp(i k x), d q / dt = L q, over
 * q = (delta rho, delta u, delta T, delta E, delta F), from section 24's equations at r = 1:
 *
 *   rho_t + rho0 u_x = 0
 *   rho0 u_t + (T0 rho + rho0 T)_x = kappa_R rho0 F / c
 *   T_t + (gamma - 1) T0 u_x = (gamma - 1) c kappa_P (E - 4 a T0^3 T)
 *   E_t + (4/3) E0 u_x + F_x = c kappa_P rho0 (4 a T0^3 T - E)
 *   F_t + (c^2 / 3) E_x = -c kappa_R rho0 F
 *
 * (chi = 1/3 at f = 0, and the products of perturbations with F0 = 0 or a T0^4 - E0 = 0 drop out.)
 */
export function radLinearOperator(bg: RadLinearBackground, k: number): CMat {
  const { rho: r0, T: T0, gamma: g, a, c, kappaP: kp, kappaR: kr } = bg;
  const E0 = a * T0 ** 4;
  const aT3 = 4 * a * T0 ** 3;
  const L = cmat(5);
  const set = (i: number, j: number, re: number, im: number) => {
    L.re[i * 5 + j] = re;
    L.im[i * 5 + j] = im;
  };
  // d/dx -> i k
  set(0, 1, 0, -k * r0);
  set(1, 0, 0, -k * T0 / r0);
  set(1, 2, 0, -k);
  set(1, 4, kr / c, 0);
  set(2, 1, 0, -k * (g - 1) * T0);
  set(2, 2, -(g - 1) * c * kp * aT3, 0);
  set(2, 3, (g - 1) * c * kp, 0);
  set(3, 1, 0, -k * (4 / 3) * E0);
  set(3, 2, c * kp * r0 * aT3, 0);
  set(3, 3, -c * kp * r0, 0);
  set(3, 4, 0, -k);
  set(4, 3, 0, -k * c * c / 3);
  set(4, 4, -c * kr * r0, 0);
  return L;
}

/**
 * The mode's complex amplitudes at time t from those at 0: the perturbation at x is then
 * Re(q_j exp(i k x)).
 */
export function radLinearEvolve(bg: RadLinearBackground, k: number, q0: readonly { re: number; im: number }[], t: number): { re: number; im: number }[] {
  const M = cexpm(radLinearOperator(bg, k), t);
  return [0, 1, 2, 3, 4].map((i) => {
    let re = 0;
    let im = 0;
    for (let j = 0; j < 5; j++) {
      re += M.re[i * 5 + j] * q0[j].re - M.im[i * 5 + j] * q0[j].im;
      im += M.re[i * 5 + j] * q0[j].im + M.im[i * 5 + j] * q0[j].re;
    }
    return { re, im };
  });
}

// ---------------------------------------------------------------------------------------------
// The steady radiative shock

/** Upstream gas (in the shock's frame, flowing along +xi into the shock at xi = 0) and the physics. */
export interface RadShockSpec {
  rho0: number;
  T0: number;
  /** upstream speed in the shock's frame */
  u0: number;
  gamma: number;
  a: number;
  c: number;
  kappaP: number;
  kappaR: number;
}

export interface RadShockProfile {
  /** position relative to the embedded hydrodynamic shock (upstream at xi < 0) */
  xi: Float64Array;
  rho: Float64Array;
  u: Float64Array;
  T: Float64Array;
  E: Float64Array;
  F: Float64Array;
  /** the equilibrium state far downstream */
  down: { rho: number; u: number; T: number; E: number };
  /** the gas just behind the embedded shock: the top of the Zel'dovich spike */
  spike: { T: number; rho: number };
}

/**
 * The steady structure of a radiative shock in the diffusion limit (f << 1, chi = 1/3, the flux
 * F = -c / (3 kappa_R rho) dE/dxi), the gas and radiation each with its own temperature:
 *
 *   m = rho u,  M = rho u^2 + rho T + E / 3,  W = m (u^2 / 2 + gamma T / (gamma - 1)) + (4/3) u E + F
 *
 * constant, and
 *
 *   dE/dxi = -3 kappa_R rho F / c
 *   d/dxi[(4/3) u E + F] = c kappa_P rho (a T^4 - E) - u kappa_R rho F / c.
 *
 * Given E and F, the gas is a root of the quadratic in u that m, M and W make: the supersonic one
 * upstream of the embedded shock, the subsonic one behind it. The solution leaves the upstream
 * equilibrium along its unstable direction, and arrives at the downstream one along its stable
 * direction; the two trajectories meet at the embedded shock, a purely hydrodynamic jump
 * (Lowrie & Edwards 2008): E is continuous and so is the radiation's own energy flux
 * (4/3) u E + F, so the gas meets the Rankine-Hugoniot conditions of its own and the comoving F
 * jumps by -(4/3) E [u], the radiation's compression in the jump. (E rises monotonically through
 * the shock, so each trajectory is a graph in E.)
 * Throws if they do not meet (a shock with no embedded jump: choose a stronger one).
 */
export function radShockProfile(s: RadShockSpec): RadShockProfile {
  const g = s.gamma / (s.gamma - 1);
  const E0 = s.a * s.T0 ** 4;
  const m = s.rho0 * s.u0;
  const M = m * s.u0 + s.rho0 * s.T0 + E0 / 3;
  const W = m * (0.5 * s.u0 * s.u0 + g * s.T0) + (4 / 3) * s.u0 * E0;
  const qa = m * (0.5 - g);

  /** The gas at (E, F) on a branch, and du/dE, du/dF; null where there is no real root. */
  const gas = (E: number, F: number, sup: boolean) => {
    const qb = g * (M - E / 3) + (4 / 3) * E;
    const qc = F - W;
    const disc = qb * qb - 4 * qa * qc;
    if (disc < 0) return null;
    const sq = Math.sqrt(disc);
    // qa < 0: (-qb - sq) / (2 qa) is the larger root.
    const u = sup ? (-qb - sq) / (2 * qa) : (-qb + sq) / (2 * qa);
    if (!(u > 0)) return null;
    const T = (u * (M - E / 3 - m * u)) / m;
    if (!(T > 0)) return null;
    const dQdu = 2 * qa * u + qb;
    return { u, rho: m / u, T, uE: -((-g / 3 + 4 / 3) * u) / dQdu, uF: -1 / dQdu };
  };

  const rhs = (E: number, F: number, sup: boolean): [number, number] | null => {
    const q = gas(E, F, sup);
    if (!q) return null;
    const dE = (-3 * s.kappaR * q.rho * F) / s.c;
    const S = s.c * s.kappaP * q.rho * (s.a * q.T ** 4 - E) - (q.u * s.kappaR * q.rho * F) / s.c;
    const dF = (S - (4 / 3) * (q.u + E * q.uE) * dE) / (1 + (4 / 3) * E * q.uF);
    return [dE, dF];
  };

  // The downstream equilibrium: F = 0 and E = a T^4 on the subsonic branch, E above E0.
  const h = (E: number) => {
    const q = gas(E, 0, false);
    return q ? s.a * q.T ** 4 - E : NaN;
  };
  let lo = E0 * (1 + 1e-9);
  let hi = lo;
  let f0 = h(lo);
  for (let i = 0; i < 4000; i++) {
    hi = lo * 1.01;
    const f1 = h(hi);
    if (Number.isFinite(f0) && Number.isFinite(f1) && Math.sign(f1) !== Math.sign(f0)) break;
    lo = hi;
    f0 = f1;
  }
  for (let i = 0; i < 200; i++) {
    const mid = 0.5 * (lo + hi);
    if (Math.sign(h(mid)) === Math.sign(h(lo))) lo = mid;
    else hi = mid;
  }
  const E1 = 0.5 * (lo + hi);
  const q1 = gas(E1, 0, false)!;

  /** Leave a fixed point along the eigenvector of the 2 x 2 Jacobian whose eigenvalue has the sign. */
  const leave = (E: number, sup: boolean, sign: 1 | -1, eDir: 1 | -1) => {
    const d = 1e-7 * E;
    const f = (e: number, fl: number) => rhs(e, fl, sup)!;
    const fE1 = f(E + d, 0);
    const fE0 = f(E - d, 0);
    const fF1 = f(E, d);
    const fF0 = f(E, -d);
    const J = [
      [(fE1[0] - fE0[0]) / (2 * d), (fF1[0] - fF0[0]) / (2 * d)],
      [(fE1[1] - fE0[1]) / (2 * d), (fF1[1] - fF0[1]) / (2 * d)],
    ];
    const tr = J[0][0] + J[1][1];
    const det = J[0][0] * J[1][1] - J[0][1] * J[1][0];
    const disc = Math.sqrt(Math.max(0, (tr * tr) / 4 - det));
    const lam = tr / 2 + sign * disc;
    // (J - lam I) v = 0
    let v = [J[0][1], lam - J[0][0]];
    if (Math.hypot(v[0], v[1]) < 1e-300) v = [lam - J[1][1], J[1][0]];
    const nv = Math.hypot(v[0], v[1]);
    v = [(v[0] / nv) * Math.sign(v[0]) * eDir, (v[1] / nv) * Math.sign(v[0]) * eDir];
    return { lam, v };
  };

  /** Integrate from (E, F) along +xi (dir 1) or -xi (dir -1), adaptive RK4, while the branch lasts. */
  const trace = (Es: number, Fs: number, sup: boolean, dir: 1 | -1, lam: number, stopE: (E: number) => boolean) => {
    const xs = [0];
    const es = [Es];
    const fs = [Fs];
    let x = 0;
    let E = Es;
    let F = Fs;
    let hstep = 1e-3 / Math.abs(lam);
    const tol = 1e-10;
    const step = (E: number, F: number, hh: number): [number, number] | null => {
      const k1 = rhs(E, F, sup);
      if (!k1) return null;
      const k2 = rhs(E + 0.5 * hh * dir * k1[0], F + 0.5 * hh * dir * k1[1], sup);
      if (!k2) return null;
      const k3 = rhs(E + 0.5 * hh * dir * k2[0], F + 0.5 * hh * dir * k2[1], sup);
      if (!k3) return null;
      const k4 = rhs(E + hh * dir * k3[0], F + hh * dir * k3[1], sup);
      if (!k4) return null;
      return [E + (hh * dir * (k1[0] + 2 * k2[0] + 2 * k3[0] + k4[0])) / 6, F + (hh * dir * (k1[1] + 2 * k2[1] + 2 * k3[1] + k4[1])) / 6];
    };
    for (let it = 0; it < 2_000_000; it++) {
      const full = step(E, F, hstep);
      const half = step(E, F, hstep / 2);
      const two = half && step(half[0], half[1], hstep / 2);
      if (!full || !two) {
        hstep /= 4;
        if (hstep < 1e-14 / Math.abs(lam)) break;
        continue;
      }
      const scale = Math.max(Math.abs(E), Math.abs(F) * 3 / s.c, E0);
      const err = Math.max(Math.abs(two[0] - full[0]), (Math.abs(two[1] - full[1]) * 3) / s.c) / scale;
      if (err > tol) {
        hstep /= 2;
        continue;
      }
      x += dir * hstep;
      [E, F] = two;
      xs.push(x);
      es.push(E);
      fs.push(F);
      if (stopE(E)) break;
      if (err < tol / 32) hstep *= 2;
    }
    return { xs, es, fs };
  };

  const up0 = leave(E0, true, 1, 1);
  const upFrom = 1e-8 * E0;
  const up = trace(E0 + upFrom * up0.v[0], upFrom * up0.v[1], true, 1, up0.lam, (E) => E > E1);
  const dn0 = leave(E1, false, -1, -1);
  const dnFrom = 1e-8 * E1;
  const dn = trace(E1 + dnFrom * dn0.v[0], dnFrom * dn0.v[1], false, -1, dn0.lam, (E) => E < E0);

  // The meeting point: the radiation's energy flux (4/3) u E + F the same on both branches, the
  // downstream curve sampled in rising E.
  const dE = [...dn.es].reverse();
  const dF = [...dn.fs].reverse();
  const dX = [...dn.xs].reverse();
  const radFlux = (E: number, F: number, sup: boolean) => (4 / 3) * gas(E, F, sup)!.u * E + F;
  const uH = up.es.map((E, i) => radFlux(E, up.fs[i], true));
  const dH = dE.map((E, i) => radFlux(E, dF[i], false));
  const interpAt = (es: number[], ys: number[], E: number) => {
    let i = 1;
    while (i < es.length - 1 && es[i] < E) i++;
    const w = (E - es[i - 1]) / (es[i] - es[i - 1]);
    return ys[i - 1] * (1 - w) + ys[i] * w;
  };
  let shock = -1;
  for (let i = 1; i < up.es.length; i++) {
    const E = up.es[i];
    if (E < dE[0] || E > dE[dE.length - 1]) continue;
    const diff = uH[i] - interpAt(dE, dH, E);
    const Ep = up.es[i - 1];
    if (Ep < dE[0]) continue;
    const diffp = uH[i - 1] - interpAt(dE, dH, Ep);
    if (Math.sign(diff) !== Math.sign(diffp)) {
      const w = diffp / (diffp - diff);
      shock = Ep + w * (E - Ep);
      break;
    }
  }
  if (shock < 0) throw new Error('radShockProfile: the trajectories from upstream and downstream do not meet (no embedded shock)');
  const xUp = interpAt(up.es, up.xs, shock);
  const xDn = interpAt(dE, dX, shock);

  const xi: number[] = [];
  const Es: number[] = [];
  const Fs: number[] = [];
  const sup: boolean[] = [];
  for (let i = 0; i < up.es.length && up.es[i] < shock; i++) {
    xi.push(up.xs[i] - xUp);
    Es.push(up.es[i]);
    Fs.push(up.fs[i]);
    sup.push(true);
  }
  // The two sides of the jump themselves: the same E, each branch's own F.
  const Fdn = interpAt(dE, dF, shock);
  xi.push(-1e-12, 0);
  Es.push(shock, shock);
  Fs.push(interpAt(up.es, up.fs, shock), Fdn);
  sup.push(true, false);
  for (let i = 0; i < dE.length; i++) {
    if (dE[i] <= shock || dX[i] - xDn <= 0) continue;
    xi.push(dX[i] - xDn);
    Es.push(dE[i]);
    Fs.push(dF[i]);
    sup.push(false);
  }
  const n = xi.length;
  const out: RadShockProfile = {
    xi: new Float64Array(xi), E: new Float64Array(Es), F: new Float64Array(Fs),
    rho: new Float64Array(n), u: new Float64Array(n), T: new Float64Array(n),
    down: { rho: q1.rho, u: q1.u, T: q1.T, E: E1 },
    spike: { T: 0, rho: 0 },
  };
  for (let i = 0; i < n; i++) {
    const q = gas(Es[i], Fs[i], sup[i])!;
    out.rho[i] = q.rho;
    out.u[i] = q.u;
    out.T[i] = q.T;
  }
  const behind = gas(shock, Fdn, false)!;
  out.spike = { T: behind.T, rho: behind.rho };
  return out;
}

/** Linear interpolation of a profile's field at xi (clamped to its ends). */
export function profileAt(p: RadShockProfile, field: Float64Array, x: number): number {
  const xs = p.xi;
  if (x <= xs[0]) return field[0];
  if (x >= xs[xs.length - 1]) return field[xs.length - 1];
  let lo = 0;
  let hi = xs.length - 1;
  while (hi - lo > 1) {
    const mid = (lo + hi) >> 1;
    if (xs[mid] <= x) lo = mid;
    else hi = mid;
  }
  // Across the embedded shock at xi = 0 (a jump between two samples), the side x is on.
  if (xs[lo] < 0 && xs[hi] >= 0) return x < 0 ? field[lo] : field[hi];
  const w = (x - xs[lo]) / (xs[hi] - xs[lo]);
  return field[lo] * (1 - w) + field[hi] * w;
}
