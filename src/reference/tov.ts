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
