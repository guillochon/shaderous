// A star in equilibrium in general relativity (Tolman, Oppenheimer and Volkoff), G = c = 1, in
// float64: a polytrope p = K rho^Gamma with internal energy p / (Gamma - 1), integrated in the
// areal radius and given in isotropic coordinates, where space is conformally flat:
//   ds^2 = -alpha^2 dt^2 + psi^4 (dx^2 + dy^2 + dz^2).
// The initial data of a star in its own metric (plans/evolving-metric.md stages 4 and 5).

export interface TovStar {
  /** Gravitational mass. */
  mass: number;
  /** The surface's areal radius and its isotropic one. */
  radius: number;
  radiusIso: number;
  /** At isotropic radius r: rest-mass density, pressure, lapse, conformal factor. */
  at(r: number): { rho: number; p: number; alpha: number; psi: number };
}

/**
 * The star of central rest-mass density rhoC. Steps of the areal radius of `h` (fourth-order
 * Runge-Kutta) out to where the pressure reaches 1e-12 of the central one.
 */
export function tov(rhoC: number, K: number, gamma: number, h = 1e-3): TovStar {
  const eps = (p: number) => {
    const rho = (Math.max(p, 0) / K) ** (1 / gamma);
    return rho + Math.max(p, 0) / (gamma - 1);
  };
  // y = (m, p, nu, ln(r / R)) as functions of the areal radius R; r is the isotropic radius.
  const rhs = (R: number, y: number[]): number[] => {
    const [m, p] = y;
    if (R === 0) return [0, 0, 0, 0];
    const e = eps(p);
    const f = (m + 4 * Math.PI * R ** 3 * p) / (R * (R - 2 * m));
    const root = Math.sqrt(1 - (2 * m) / R);
    return [4 * Math.PI * R * R * e, -(e + p) * f, f, (1 - root) / (R * root)];
  };
  const pC = K * rhoC ** gamma;
  const Rs = [0];
  const ys = [[0, pC, 0, 0]];
  let R = 0;
  let y = ys[0];
  while (y[1] > 1e-12 * pC && R < 1e3) {
    const k1 = rhs(R, y);
    const k2 = rhs(R + h / 2, y.map((v, i) => v + (h / 2) * k1[i]));
    const k3 = rhs(R + h / 2, y.map((v, i) => v + (h / 2) * k2[i]));
    const k4 = rhs(R + h, y.map((v, i) => v + h * k3[i]));
    const next = y.map((v, i) => v + (h / 6) * (k1[i] + 2 * k2[i] + 2 * k3[i] + k4[i]));
    if (!(next[1] > 0)) break;
    y = next;
    R += h;
    Rs.push(R);
    ys.push(y);
  }
  const mass = y[0];
  const radius = R;
  // Outside: Schwarzschild, r = (R - M + sqrt(R (R - 2M))) / 2 and alpha^2 = 1 - 2M / R. The
  // inside is matched to it at the surface.
  const iso = (Rv: number) => 0.5 * (Rv - mass + Math.sqrt(Rv * (Rv - 2 * mass)));
  const radiusIso = iso(radius);
  const lnScale = Math.log(radiusIso / radius) - y[3];
  const nuShift = 0.5 * Math.log(1 - (2 * mass) / radius) - y[2];
  const rIso = Rs.map((Rv, i) => Rv * Math.exp(ys[i][3] + lnScale));
  return {
    mass,
    radius,
    radiusIso,
    at(r: number) {
      if (r >= radiusIso) {
        const psi = 1 + mass / (2 * r);
        return { rho: 0, p: 0, alpha: (1 - mass / (2 * r)) / psi, psi };
      }
      // The table is even in R to within the last step: a search, then a line between its points.
      let lo = 0, hi = rIso.length - 1;
      while (hi - lo > 1) {
        const mid = (lo + hi) >> 1;
        if (rIso[mid] <= r) lo = mid;
        else hi = mid;
      }
      const f = (r - rIso[lo]) / (rIso[hi] - rIso[lo]);
      const mix = (k: number) => ys[lo][k] + f * (ys[hi][k] - ys[lo][k]);
      const p = Math.max(mix(1), 0);
      const Rv = Rs[lo] + f * (Rs[hi] - Rs[lo]);
      // psi^2 = R / r (at the center, the limit: exp(-ln(r / R) / 2)).
      const psi = Rv > 0 ? Math.sqrt(Rv / r) : Math.exp(-0.5 * (ys[0][3] + lnScale));
      return { rho: (p / K) ** (1 / gamma), p, alpha: Math.exp(mix(2) + nuShift), psi };
    },
  };
}

/**
 * A star moving along x at speed v, at the moment its center passes the origin: the star at
 * rest in coordinates (t', x') = gamma (t - v x, x - v t), a Lorentz boost of the isotropic
 * ones, which far from the star is the boost of flat space. In the coordinates (t, x):
 *   ds^2 = -alpha^2 gamma^2 (dt - v dx)^2 + psi^4 gamma^2 (dx - v dt)^2 + psi^4 (dy^2 + dz^2),
 * so the slice t = 0 has
 *   gamma_xx = gamma^2 (psi^4 - alpha^2 v^2),   beta_x = gamma^2 v (alpha^2 - psi^4),
 *   lapse^2 = alpha^2 psi^4 / gamma_xx,
 * and, every field being a function of x - v t, the extrinsic curvature
 *   K_ij = ((beta^k + v delta^k_x) d_k gamma_ij + gamma_kj d_i beta^k + gamma_ik d_j beta^k) / (2 lapse).
 * `slice` is what reference/z4c.ts conformal() takes; `field` what the gas reads (gr/stored.ts);
 * `gas` the density, the pressure's factor aside, and the velocity the observers of the slice
 * see, v^i = (u^i / u^t + beta^i) / lapse.
 */
export function boostedStar(star: TovStar, v: number) {
  const g2 = 1 / (1 - v * v);
  const g = Math.sqrt(g2);
  const base = (x: readonly number[]) => {
    const q = star.at(Math.hypot(g * x[0], x[1], x[2]));
    const p4 = q.psi ** 4;
    const a2 = q.alpha * q.alpha;
    const gxx = g2 * (p4 - a2 * v * v);
    const bx = (g2 * v * (a2 - p4)) / gxx;
    return { q, p4, gxx, bx, lapse: Math.sqrt((a2 * p4) / gxx) };
  };
  // (gamma_ij, row by row; beta^i.)
  const fields = (x: readonly number[]) => {
    const b = base(x);
    return [b.gxx, 0, 0, 0, b.p4, 0, 0, 0, b.p4, b.bx, 0, 0];
  };
  const d1 = (x: readonly number[], k: number, h = 2e-3) => {
    const at = (s: number) => {
      const y = [x[0], x[1], x[2]];
      y[k] += s * h;
      return fields(y);
    };
    const p1 = at(1), m1 = at(-1), p2 = at(2), m2 = at(-2);
    return p1.map((_, i) => (8 * (p1[i] - m1[i]) - (p2[i] - m2[i])) / (12 * h));
  };
  const slice = (x: readonly number[]) => {
    const b = base(x);
    const f = fields(x);
    const gam = f.slice(0, 9);
    const beta = f.slice(9, 12);
    const d = [d1(x, 0), d1(x, 1), d1(x, 2)];
    const K: number[] = [];
    for (let i = 0; i < 3; i++) {
      for (let j = 0; j < 3; j++) {
        let s = 0;
        for (let k = 0; k < 3; k++) s += (beta[k] + (k === 0 ? v : 0)) * d[k][i * 3 + j] + gam[k * 3 + j] * d[i][9 + k] + gam[i * 3 + k] * d[j][9 + k];
        K.push(s / (2 * b.lapse));
      }
    }
    return { gam, K, alpha: b.lapse, beta };
  };
  return {
    slice,
    field: (x: number, y: number, z: number) => {
      const b = base([x, y, z]);
      return { alpha1: b.lapse - 1, beta: [b.bx, 0, 0] as [number, number, number], gamma: [b.gxx - 1, 0, 0, b.p4 - 1, 0, b.p4 - 1] as [number, number, number, number, number, number] };
    },
    gas: (x: number, y: number, z: number) => {
      const b = base([x, y, z]);
      return { rho: b.q.rho, vx: (v + b.bx) / b.lapse };
    },
  };
}

/**
 * Several stars, each moving at its own constant velocity `v` (any direction) from `at`, on
 * one slice: the metric of flat space plus each star's own departure from it (boostedStar's,
 * about the direction n of its motion:
 *   gamma_ij = psi^4 delta_ij + (g_par - psi^4) n_i n_j,  g_par = (psi^4 - alpha^2 v^2) / (1 - v^2),
 *   beta^i = v (alpha^2 - psi^4) n_i / ((1 - v^2) g_par),  lapse^2 = alpha^2 psi^4 / g_par),
 * the lapse 1 plus each star's lapse less 1. Each star's fields being functions of
 * x - at - v t, the extrinsic curvature is
 *   K_ij = (sum over stars of v^k d_k gamma_ij(star) + beta^k d_k gamma_ij + gamma_kj d_i beta^k + gamma_ik d_j beta^k) / (2 lapse).
 * One star gives boostedStar's slice. Two are not a solution of the constraints: each star
 * sits in the other's field unanswered, an error of the order of the other's mass over the
 * distance between them, which the evolution damps (as its own differencing error).
 * `gas(k, ...)` is star k's density and the velocity the slice's observers see it at.
 */
export function boostedStars(list: readonly { star: TovStar; v: readonly number[]; at: readonly number[] }[]) {
  const stars = list.map(({ star, v, at }) => {
    const v2 = v[0] * v[0] + v[1] * v[1] + v[2] * v[2];
    const sp = Math.sqrt(v2);
    const n = sp > 0 ? [v[0] / sp, v[1] / sp, v[2] / sp] : [1, 0, 0];
    const g2 = 1 / (1 - v2);
    // (gamma_ij - delta_ij row by row, beta^i, the lapse less 1; and the density.)
    const fields = (x: readonly number[], out: number[]): number => {
      const r0 = x[0] - at[0], r1 = x[1] - at[1], r2 = x[2] - at[2];
      const par = r0 * n[0] + r1 * n[1] + r2 * n[2];
      const q = star.at(Math.sqrt(r0 * r0 + r1 * r1 + r2 * r2 + (g2 - 1) * par * par));
      const p4 = q.psi ** 4;
      const a2 = q.alpha * q.alpha;
      const gpar = g2 * (p4 - a2 * v2);
      const b = (g2 * sp * (a2 - p4)) / gpar;
      for (let i = 0; i < 3; i++) {
        for (let j = 0; j < 3; j++) out[i * 3 + j] = (i === j ? p4 - 1 : 0) + (gpar - p4) * n[i] * n[j];
        out[9 + i] = b * n[i];
      }
      out[12] = Math.sqrt((a2 * p4) / gpar) - 1;
      return q.rho;
    };
    return { v, fields };
  });
  const NQ = 13;
  /** The sum of the stars' fields at x. */
  const total = (x: readonly number[]): number[] => {
    const sum = new Array<number>(NQ).fill(0);
    const f = new Array<number>(NQ);
    for (const st of stars) {
      st.fields(x, f);
      for (let q = 0; q < NQ; q++) sum[q] += f[q];
    }
    return sum;
  };
  const gamOf = (t: number[]) => [1 + t[0], t[1], t[2], t[3], 1 + t[4], t[5], t[6], t[7], 1 + t[8]];
  const slice = (x: readonly number[], h = 2e-3) => {
    const t = total(x);
    const gam = gamOf(t);
    const beta = [t[9], t[10], t[11]];
    const alpha = 1 + t[12];
    // d[k][q]: the derivative along k of the summed fields; adv[q]: sum over stars of v^k d_k of the star's own.
    const d = [new Array<number>(NQ).fill(0), new Array<number>(NQ).fill(0), new Array<number>(NQ).fill(0)];
    const adv = new Array<number>(9).fill(0);
    const p1 = new Array<number>(NQ), m1 = new Array<number>(NQ), p2 = new Array<number>(NQ), m2 = new Array<number>(NQ);
    const y = [x[0], x[1], x[2]];
    for (const st of stars) {
      for (let k = 0; k < 3; k++) {
        y[k] = x[k] + h; st.fields(y, p1);
        y[k] = x[k] - h; st.fields(y, m1);
        y[k] = x[k] + 2 * h; st.fields(y, p2);
        y[k] = x[k] - 2 * h; st.fields(y, m2);
        y[k] = x[k];
        for (let q = 0; q < 12; q++) {
          const dq = (8 * (p1[q] - m1[q]) - (p2[q] - m2[q])) / (12 * h);
          d[k][q] += dq;
          if (q < 9) adv[q] += st.v[k] * dq;
        }
      }
    }
    const K: number[] = [];
    for (let i = 0; i < 3; i++) {
      for (let j = 0; j < 3; j++) {
        let s = adv[i * 3 + j];
        for (let k = 0; k < 3; k++) s += beta[k] * d[k][i * 3 + j] + gam[k * 3 + j] * d[i][9 + k] + gam[i * 3 + k] * d[j][9 + k];
        K.push(s / (2 * alpha));
      }
    }
    return { gam, K, alpha, beta };
  };
  return {
    slice,
    /** The metric alone (what conformal() differences). */
    gam: (x: readonly number[]) => gamOf(total(x)),
    field: (x: number, y: number, z: number) => {
      const t = total([x, y, z]);
      return { alpha1: t[12], beta: [t[9], t[10], t[11]] as [number, number, number], gamma: [t[0], t[1], t[2], t[4], t[5], t[8]] as [number, number, number, number, number, number] };
    },
    gas: (k: number, x: number, y: number, z: number) => {
      const p = [x, y, z];
      const t = total(p);
      const rho = stars[k].fields(p, new Array<number>(NQ));
      const v = stars[k].v;
      const a = 1 + t[12];
      return { rho, v: [(v[0] + t[9]) / a, (v[1] + t[10]) / a, (v[2] + t[11]) / a] as [number, number, number] };
    },
  };
}
