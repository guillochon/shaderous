// Hydrogen and helium in chemical equilibrium among H2, H, H+, He, He+, He++ and electrons:
// the free energy the tabulated equation of state (eos/hhe.ts, eos/hhe.wgsl) is made from, in
// float64. tools/eos/make_hhe_table.mjs puts it on a grid; the tests check the table against
// it. This file imports nothing, so that Node runs it as it stands.
//
// An ideal mixture. Per atomic mass unit of gas and over k T, with y_s the number of species s
// per atomic mass unit and n_s = rho y_s / m_u its number density,
//   h = F m_u / (k T) = sum_s y_s [ ln(n_s / (nQ_s z_s)) - 1 + eps_s / (k T) + b_s phi(rho) ]
// nQ_s = (2 pi m_s k T / h^2)^(3/2), z_s the internal partition function, eps_s the energy of
// the species' ground state, and the last term the pressure ionization (below); the Coulomb term and the
// electrons' degeneracy (below) are added to it, which the first derivatives below leave out.
// The species numbers are those that minimize h at fixed nuclei, which gives the dissociation
// and Saha equations. Since h is at a minimum, its first derivatives need none of the
// composition's:
//   p / rho = (k T / m_u) dh/dln rho = (k T / m_u) sum_s y_s (1 + b_s phi)
//   e       = -(k T / m_u) dh/dln T  = (k T / m_u) sum_s y_s (3/2 + dln z_s/dln T + eps_s / (k T))
//
// The model is that of Tomida et al. (2013, ApJ 763, 6, appendix) and Vaytet et al. (2013),
// with their constants, and these differences:
//   - Masses are nucleon numbers times m_u (H 1, He 4), the convention of units/composition.ts,
//     and whatever is not hydrogen is counted as helium.
//   - Energies are counted from the ground states of H2 and He, so every one is positive and
//     the energy goes to zero with the temperature: eps = D/2 per H atom, D/2 + chi_H per
//     proton, chi_1 and chi_1 + chi_2 for He+ and He++. The vibration has no zero-point term,
//     and D is the dissociation energy from the ground state.
//   - Statistical weights are the textbook ones: nuclear spin 2 for each proton, electron spin
//     2 for H, 1 for H2's singlet ground state. With ortho and para hydrogen held at 3:1 the
//     rotation is z_rot = 4 z_para^(1/4) z_ortho^(3/4), the two forms' sums over even and odd
//     j (the odd one counted from j = 1), which includes the entropy of mixing them and goes
//     over to the equilibrium sum when hot. Tomida et al. have 2 x 3^(3/4) where this has 1,
//     which weights H2 4.6 times more: their dissociation sits about 6% hotter.
//   - Pressure ionization. Bare Saha equations recombine the gas at stellar-interior densities
//     (and turn it molecular above 0.1 g/cm^3, as Tomida et al. note). Each bound electron costs
//     k T phi, phi = rho / rhoPi, with weights b_s for the species' bound electrons (H2 2, H 1, He
//     HE_WEIGHT x 2, He+ HE_WEIGHT): an excluded-volume term, in h so that p and e stay
//     consistent. rhoPi = 0.5 g/cm^3 and HE_WEIGHT = 0.2 are fitted, with COULOMB_A, to the
//     CMS tables (Chabrier et al. 2019) at 1e-4 to 0.1 g/cm^3 and 5e3 to 3e5 K and to Model S
//     along the Sun (tools/eos/solar_compare.mjs, cms_compare.mjs); without it Model S's
//     pressure is 21% off. Helium's atoms are much smaller than hydrogen's (HE_WEIGHT).
//   - Coulomb interactions: the extended Debye-Hueckel free energy of the charged species,
//     h_C = -g(x) / (3 A^3), g = ln(1 + x) - x + x^2 / 2, x = kappa a, the ions' size a = A a_ws
//     tied to their spacing: Debye-Hueckel when weak, the ion-sphere energy (as rho^(1/3)) when
//     strong. It lowers the ionization energies (exp(Z^2 lam) on each species' activity, lam
//     from the charged species, by iteration) and the pressure by 1 to 2% in the Sun.
//   - Electrons are Fermi-Dirac (non-relativistic): n_e = (2 / lambda^3) F_1/2(eta) and
//     h_e = y_e (eta - F_3/2 / F_1/2), eta the chemical potential over k T that charge
//     neutrality fixes. Degeneracy sets in above 1 g/cm^3 for T below 1e6 K.
// Not in it: relativistic electrons and pairs (a few percent in p above 1e7 K and 100 g/cm^3),
// exchange and correlation of the electrons, excited states of the atoms, metals, dust. Cool
// gas denser than 0.1 g/cm^3 (below 1e5 K) is the liquid and metallic phase of hydrogen, which an
// ideal mixture with these corrections does not describe: there the pressure is off by tens of
// percent and need not rise with temperature (the shader floors c_s^2).

/** cgs */
export const HHE = {
  k: 1.380649e-16,
  mu: 1.6605390666e-24,
  me: 9.1093837015e-28,
  h: 6.62607015e-27,
  arad: 7.565723e-15,
  /** H2: rotational temperature (the levels are j (j + 1) thetaRot), vibrational temperature, dissociation energy over k */
  thetaRot: 85.32,
  thetaVib: 5984.48,
  tDis: (4.47807 * 1.602176634e-12) / 1.380649e-16,
  /** ionization energies over k: H, He, He+ */
  tH: (13.598434 * 1.602176634e-12) / 1.380649e-16,
  tHe1: (24.587387 * 1.602176634e-12) / 1.380649e-16,
  tHe2: (54.41776 * 1.602176634e-12) / 1.380649e-16,
  /** the density scale of pressure ionization, g/cm^3: m_u / (8 x 4 pi a0^3 / 3) */
  rhoPi: 0.5,
  /** the elementary charge in Gaussian units, esu */
  qe: 4.80320471e-10,
} as const;

export interface HheOptions {
  /** hydrogen's mass fraction; the rest is helium */
  X: number;
  /** ortho and para hydrogen in equilibrium at every temperature, instead of fixed at 3:1 */
  orthoParaEquilibrium?: boolean;
  /** the density scale of pressure ionization (HHE.rhoPi); Infinity for none */
  rhoPi?: number;
  /** multiplies the Coulomb (extended Debye-Hueckel) free energy; 0 for none, 1 by default */
  coulomb?: number;
  /** the weights of helium's and H2's bound electrons in pressure ionization (HE_WEIGHT, H2_WEIGHT by default) */
  heWeight?: number;
  h2Weight?: number;
  /** the ions' size in the Coulomb term, in ion-sphere radii (COULOMB_A by default) */
  coulombA?: number;
}

/** Default size of the Debye-Hueckel ions, in ion-sphere radii; fitted to Model S (tools/eos/solar_compare.mjs). */
export const COULOMB_A = 0.5;
/** The ion coupling Gamma at which the Coulomb term has faded to half (hhe_model.ts, fade). */
export const COULOMB_G0 = 1;
const CHARGE2 = [0, 0, 1, 0, 1, 4, 1];

/** The species, in the order of HheState.y. */
export const HHE_SPECIES = ['H2', 'H', 'H+', 'He', 'He+', 'He++', 'e'] as const;
/** bound electrons of each */
const BOUND0 = [2, 1, 0, 2, 1, 0, 0];
export const HE_WEIGHT = 0.2;
export const H2_WEIGHT = 1;

export interface HheState {
  /** species per atomic mass unit, in the order of HHE_SPECIES */
  y: number[];
  /** h = F m_u / (k T), per atomic mass unit */
  h: number;
  /** dh/dln rho at fixed T: p m_u / (rho k T) */
  hn: number;
  /** dh/dln T at fixed rho: -e m_u / (k T) */
  ht: number;
  /** p / rho and e, erg/g */
  pr: number;
  e: number;
}

const J_MAX = 200;

/** ln of H2's rotational partition function (nuclear spin included) and its slope in ln T. */
export function h2Rotation(T: number, equilibrium = false): [number, number] {
  const a = HHE.thetaRot / T;
  // Sums of (2j + 1) exp(-(j(j+1) - j0(j0+1)) a) over even and odd j, and of the exponents times them.
  const s = [0, 0];
  const d = [0, 0];
  for (let j = 0; j <= J_MAX; j++) {
    const par = j & 1;
    const x = (j * (j + 1) - (equilibrium ? 0 : 2 * par)) * a;
    if (x > 745) break;
    const w = (2 * j + 1) * Math.exp(-x);
    s[par] += w;
    d[par] += w * x;
  }
  if (equilibrium) {
    const z = s[0] + 3 * s[1];
    return [Math.log(z), (d[0] + 3 * d[1]) / z];
  }
  return [Math.log(4) + 0.25 * Math.log(s[0]) + 0.75 * Math.log(s[1]), 0.25 * (d[0] / s[0]) + 0.75 * (d[1] / s[1])];
}

/** ln of H2's vibrational partition function, counted from the ground state, and its slope in ln T. */
export function h2Vibration(T: number): [number, number] {
  const a = HHE.thetaVib / T;
  const q = Math.exp(-a);
  return [-Math.log1p(-q), (a * q) / (1 - q)];
}

const softplus = (x: number) => (x > 36 ? x : Math.log1p(Math.exp(x)));
/** ln(exp(a) + exp(b) + exp(c)) */
const lse3 = (a: number, b: number, c: number) => {
  const m = Math.max(a, b, c);
  return m + Math.log(Math.exp(a - m) + Math.exp(b - m) + Math.exp(c - m));
};

/** What depends on the temperature alone: ln nQ z of each species, the energies over k T, and u_s. */
function atT(T: number, o: HheOptions) {
  const lnq = (m: number) => 1.5 * Math.log((2 * Math.PI * m * HHE.k * T) / HHE.h ** 2);
  const [lr, dr] = h2Rotation(T, o.orthoParaEquilibrium);
  const [lv, dv] = h2Vibration(T);
  const { mu, me } = HHE;
  const L2 = Math.LN2;
  // ln(nQ_s z_s)
  const lz = [lnq(2 * mu) + lr + lv, lnq(mu) + 2 * L2, lnq(mu) + L2, lnq(4 * mu), lnq(4 * mu) + L2, lnq(4 * mu), lnq(me) + L2];
  const eps = [0, 0.5 * HHE.tDis, 0.5 * HHE.tDis + HHE.tH, 0, HHE.tHe1, HHE.tHe1 + HHE.tHe2, 0].map((t) => t / T);
  // 3/2 + dln z/dln T + eps / (k T)
  const u = eps.map((x, s) => 1.5 + x + (s === 0 ? dr + dv : 0));
  return { lz, eps, u };
}

/** The equilibrium at density rho (g/cm^3) and temperature T (K). */
export function hheState(rho: number, T: number, o: HheOptions): HheState {
  const { lz, eps, u } = atT(T, o);
  const phi = rho / (o.rhoPi ?? HHE.rhoPi);
  const BOUND = BOUND0.map((b, s) => b * (s === 0 ? (o.h2Weight ?? H2_WEIGHT) : s >= 3 && s <= 4 ? (o.heWeight ?? HE_WEIGHT) : 1));
  const lnNu = Math.log(rho / HHE.mu);
  const aH = o.X;
  const aHe = (1 - o.X) / 4;
  const lnNH = aH > 0 ? Math.log(aH) + lnNu : -Infinity;
  const lnNHe = aHe > 0 ? Math.log(aHe) + lnNu : -Infinity;
  // ln of each species' n / activity at unit activity: n_s = exp(a_s + mu_s / k T).
  const a = lz.map((l, s) => l - eps[s] - BOUND[s] * phi);
  const cc = o.coulomb ?? 1;
  const aC = o.coulombA ?? COULOMB_A;
  // Coulomb term: extended Debye-Hueckel with the ions' size tied to the spacing, a = A a_ws,
  // a_ws = (3 m_u / 4 pi rho)^(1/3). Per atomic mass unit h_C = -g(x) / (3 A^3), g = ln(1+x) - x
  // + x^2/2, x = kappa a, kappa^2 = 4 pi e^2 rho S / (m_u k T), S = sum_s y_s Z_s^2: weak
  // coupling is Debye-Hueckel, strong (x large) the ion-sphere energy, which goes as rho^(1/3).
  // Each species' activity is raised by exp(Z_s^2 lam), lam = x^3 / (6 A^3 S (1 + x)): the
  // lowering of the ionization energies. lam follows from the charged species, which follow from
  // lam: solved by iteration, damped.
  const kT = HHE.k * T;
  // x^2 = S k0
  const k0 = ((4 * Math.PI * HHE.qe ** 2 * ((3 * HHE.mu) / (4 * Math.PI * rho)) ** (2 / 3) * (rho / HHE.mu)) / kT) * aC * aC;
  const xOf = (S: number) => Math.sqrt(S * k0);
  const gOf = (x: number) => (x < 1e-3 ? ((x * x * x) / 3) * (1 - 0.75 * x) : Math.log1p(x) - x + 0.5 * x * x);
  // The term is faded out where the coupling is strong, which only the cool, dense gas outside
  // the model's range reaches (it would make the energy fall with rising temperature there):
  // w = 1 / (1 + (Gamma / COULOMB_G0)^4), Gamma = e^2 / (a_ws k T) from rho and T alone.
  const gamma = (HHE.qe ** 2 * (((4 * Math.PI) / 3) * (rho / HHE.mu)) ** (1 / 3)) / kT;
  const uw = (gamma / COULOMB_G0) ** 4;
  const w = 1 / (1 + uw);
  const dw = -4 * uw * w * w; // dw / dln Gamma
  const sumZ = (y: number[]) => {
    let sz = 0;
    for (let s = 0; s < 7; s++) if (y[s] > 0) sz += y[s] * CHARGE2[s];
    return sz;
  };
  const lamOf = (y: number[]): number => {
    if (!(cc > 0)) return 0;
    const S = sumZ(y);
    const x = xOf(S);
    return (cc * w * x * k0) / (6 * aC ** 3 * (1 + x));
  };
  // Everything in logarithms: at 10 K the electron density is exp(-8000) of the gas's.
  const solve = (lam: number, guess?: number) => {
    const ac = a.map((x, s) => x + CHARGE2[s] * lam);
    // n_H^2 / n_H2, and n_p / n_H, n_He+ / n_He, n_He++ / n_He+ each times exp(eta), eta = mu_e / k T
    const lnKD = 2 * ac[1] - ac[0];
    const lnKH = ac[2] - ac[1] + lam;
    const lnK1 = ac[4] - ac[3] + lam;
    const lnK2 = ac[5] - ac[4] + lam;
    const species = (eta: number): number[] => {
      const ln = new Array<number>(7).fill(-Infinity);
      const lne = lz[6] + lnF12(eta);
      ln[6] = lne;
      if (aH > 0) {
        const lr = lnKH - eta;
        const lu = -softplus(lr);                       // ln of 1 / (1 + n_p / n_H)
        const lq = Math.log(8) + lnNH + 2 * lu - lnKD;
        const root = lq > 700 ? 0.5 * lq : Math.log1p(Math.sqrt(1 + Math.exp(lq)));
        ln[1] = Math.log(2) + lnNH + lu - root;
        ln[2] = ln[1] + lr;
        ln[0] = 2 * ln[1] - lnKD;
      }
      if (aHe > 0) {
        const l1 = lnK1 - eta;
        const l2 = lnK2 - eta;
        ln[3] = lnNHe - lse3(0, l1, l1 + l2);
        ln[4] = ln[3] + l1;
        ln[5] = ln[4] + l2;
      }
      return ln;
    };
    // Charge neutrality, n_e = n_p + n_He+ + 2 n_He++: the right side falls as eta rises. A
    // bracket around the last solution if there is one (the Coulomb iteration moves it little).
    const target = lnNu + Math.log(aH + 2 * aHe);
    const above = (eta: number) => {
      const ln = species(eta);
      return lse3(ln[2], ln[4], ln[5] + Math.LN2) > ln[6];
    };
    let lo = -3e4;
    let hi = 1;
    if (guess !== undefined) {
      let w = 0.5;
      lo = guess - w;
      while (lo > -3e4 && above(lo) === false) lo = guess - (w *= 4);
      w = 0.5;
      hi = guess + w;
      while (hi < 1e12 && above(hi) === true) hi = guess + (w *= 4);
      lo = Math.max(lo, -3e4);
    } else {
      while (lz[6] + lnF12(hi) < target + 1 && hi < 1e12) hi *= 2;
    }
    for (let it = 0; it < 100 && hi - lo > 1e-13 * (1 + Math.abs(hi)); it++) {
      const mid = 0.5 * (lo + hi);
      if (above(mid)) lo = mid;
      else hi = mid;
    }
    return { ln: species(0.5 * (lo + hi)), eta: 0.5 * (lo + hi) };
  };
  let lam = 0;
  let sol = solve(0);
  if (cc > 0) {
    for (let it = 0; it < 60; it++) {
      const next = lamOf(sol.ln.map((l) => Math.exp(l - lnNu)));
      const nl = 0.5 * (lam + next);
      const done = Math.abs(next - lam) < 1e-10 * (1 + next);
      lam = nl;
      sol = solve(lam, sol.eta);
      if (done) break;
    }
  }
  const ln = sol.ln;
  const y = ln.map((l) => Math.exp(l - lnNu));
  // the Coulomb free energy and its derivatives at fixed composition
  let hc = 0;
  let hcn = 0;
  let hct = 0;
  if (cc > 0) {
    const x = xOf(sumZ(y));
    const c = cc / (3 * aC ** 3);
    const g = gOf(x);
    const gp = (x * x) / (1 + x);
    hc = -c * w * g;
    hcn = -c * (w * gp * (x / 6) + (g * dw) / 3);
    hct = c * (w * gp * (x / 2) + g * dw);
  }
  let h = hc;
  let hn = hcn;
  let ht = hct;
  // the electrons: Fermi-Dirac, h_e = y_e (eta - F_3/2 / F_1/2), p / n k T = F_3/2 / F_1/2 and
  // e / n k T = 3/2 of that
  const [f12, f32] = fermi(sol.eta);
  const re = f12 > 0 ? f32 / f12 : 1; // the ratio is 1 when exp(eta) underflows
  h += y[6] * (sol.eta - re);
  hn += y[6] * re;
  ht -= 1.5 * y[6] * re;
  for (let s = 0; s < 6; s++) {
    if (!(y[s] > 0)) continue;
    h += y[s] * (ln[s] - lz[s] - 1 + eps[s] + BOUND[s] * phi);
    hn += y[s] * (1 + BOUND[s] * phi);
    ht -= y[s] * u[s];
  }
  const kt = kT / HHE.mu;
  return { y, h, hn, ht, pr: kt * hn, e: -kt * ht };
}

/** Particles per atomic mass unit, 1 / mu. */
export const hheParticles = (s: HheState): number => s.y.reduce((t, x) => t + x, 0);

/**
 * Second derivatives of h by central differences of its exact first ones, and with them the
 * heat capacity, the adiabatic index and the sound speed (gas alone, no radiation).
 */
export function hheSecond(rho: number, T: number, o: HheOptions, step = 1e-4) {
  const s = hheState(rho, T, o);
  const tp = hheState(rho, T * Math.exp(step), o);
  const tm = hheState(rho, T * Math.exp(-step), o);
  const rp = hheState(rho * Math.exp(step), T, o);
  const rm = hheState(rho * Math.exp(-step), T, o);
  const hnt = (tp.hn - tm.hn) / (2 * step);
  const htt = (tp.ht - tm.ht) / (2 * step);
  const hnn = (rp.hn - rm.hn) / (2 * step);
  const kt = (HHE.k * T) / HHE.mu;
  const de = -kt * (s.ht + htt);       // de/dln T
  const dpr = kt * (s.hn + hnt);       // d(p / rho)/dln T
  const dprho = kt * (s.hn + hnn);     // dp/drho at fixed T
  const cs2 = dprho + (dpr * dpr) / de;
  return { ...s, hnn, hnt, htt, de, dpr, dprho, cs2, gamma1: cs2 / s.pr };
}

// ---- Fermi-Dirac electrons ----
// Complete Fermi-Dirac integrals of order 1/2 and 3/2 in float64, for the degenerate electrons
// of the hydrogen and helium model (hhe_model.ts). Normalized so that F_j(eta) -> exp(eta) when
// eta -> -infinity: F_j = (1 / Gamma(j + 1)) int_0^inf x^j / (exp(x - eta) + 1) dx. Then a
// non-relativistic electron gas of chemical potential eta k T has n = (2 / lambda^3) F_1/2 and
// p = n k T F_3/2 / F_1/2. This file imports nothing, so Node runs it as it stands.
//
// Between eta = -40 and 40 the integrals are tabulated at 0.02 (by quadrature, 1e-12) with their
// derivatives (F_j' = F_(j-1)), and interpolated by cubic Hermite: 1e-9. Outside, the series in
// exp(eta) and Sommerfeld's expansion.

const F_ETA0 = -40;
const F_ETA1 = 40;
const F_DE = 0.02;
const F_N = Math.round((F_ETA1 - F_ETA0) / F_DE) + 1;
const F_GAMMA = { m12: Math.sqrt(Math.PI), p12: Math.sqrt(Math.PI) / 2, p32: (3 * Math.sqrt(Math.PI)) / 4 };

// 16-point Gauss-Legendre nodes and weights on [-1, 1]
const F_GLX = [0.0950125098376374, 0.2816035507792589, 0.4580167776572274, 0.6178762444026438, 0.755404408355003, 0.8656312023878318, 0.9445750230732326, 0.9894009349916499];
const F_GLW = [0.1894506104550685, 0.1826034150449236, 0.1691565193950025, 0.1495959888165767, 0.1246289712555339, 0.0951585116824928, 0.0622535239386479, 0.0271524594117541];

/** int_0^inf x^j / (exp(x - eta) + 1) dx by quadrature in t = sqrt(x), j = -1/2, 1/2, 3/2. */
function fermiIntegral(j: number, eta: number): number {
  const tMax = Math.sqrt(Math.max(eta, 0) + 45);
  const panels = 96;
  let sum = 0;
  for (let p = 0; p < panels; p++) {
    const a = (tMax * p) / panels;
    const b = (tMax * (p + 1)) / panels;
    const c = 0.5 * (a + b);
    const hw = 0.5 * (b - a);
    for (let k = 0; k < 8; k++)
      for (const sgn of [-1, 1]) {
        const t = c + sgn * hw * F_GLX[k];
        const e = t * t - eta;
        // 2 t^(2j + 1) / (exp(t^2 - eta) + 1)
        sum += F_GLW[k] * hw * (2 * t ** (2 * j + 1)) / (e > 700 ? Infinity : Math.exp(e) + 1);
      }
  }
  return sum;
}

let fermiTab: Float64Array | null = null;
function buildFermi(): Float64Array {
  const t = new Float64Array(F_N * 3);
  for (let i = 0; i < F_N; i++) {
    const eta = F_ETA0 + i * F_DE;
    t[i * 3] = fermiIntegral(0.5, eta) / F_GAMMA.p12;
    t[i * 3 + 1] = fermiIntegral(1.5, eta) / F_GAMMA.p32;
    t[i * 3 + 2] = fermiIntegral(-0.5, eta) / F_GAMMA.m12;
  }
  return t;
}

/** F_1/2 and F_3/2 of eta. */
export function fermi(eta: number): [number, number] {
  if (eta < F_ETA0) {
    // alternating series in exp(eta)
    const q = Math.exp(eta);
    return [q * (1 - q / 2 ** 1.5), q * (1 - q / 2 ** 2.5)];
  }
  if (eta > F_ETA1) {
    const e2 = 1 / (eta * eta);
    const p2 = Math.PI * Math.PI;
    const f12 = ((4 / (3 * Math.sqrt(Math.PI))) * eta ** 1.5) * (1 + (p2 / 8) * e2 + ((7 * p2 * p2) / 640) * e2 * e2);
    const f32 = ((8 / (15 * Math.sqrt(Math.PI))) * eta ** 2.5) * (1 + ((5 * p2) / 8) * e2 - ((7 * p2 * p2) / 384) * e2 * e2);
    return [f12, f32];
  }
  fermiTab ??= buildFermi();
  const x = (eta - F_ETA0) / F_DE;
  const i = Math.min(Math.floor(x), F_N - 2);
  const u = x - i;
  const h00 = 2 * u ** 3 - 3 * u * u + 1;
  const h10 = u ** 3 - 2 * u * u + u;
  const h01 = -2 * u ** 3 + 3 * u * u;
  const h11 = u ** 3 - u * u;
  // F_j' = F_(j-1): F_1/2' = F_-1/2, F_3/2' = F_1/2
  const f12 = h00 * fermiTab[i * 3] + h10 * F_DE * fermiTab[i * 3 + 2] + h01 * fermiTab[(i + 1) * 3] + h11 * F_DE * fermiTab[(i + 1) * 3 + 2];
  const f32 = h00 * fermiTab[i * 3 + 1] + h10 * F_DE * fermiTab[i * 3] + h01 * fermiTab[(i + 1) * 3 + 1] + h11 * F_DE * fermiTab[(i + 1) * 3];
  return [f12, f32];
}

/** ln F_1/2 of eta, finite at any eta. */
export function lnF12(eta: number): number {
  if (eta < F_ETA0) return eta + Math.log1p(-Math.exp(eta) / 2 ** 1.5);
  return Math.log(fermi(eta)[0]);
}
