// Float64 CPU implementation of the fuzzy dark matter scheme the GPU runs (fdm/fdm_run.ts),
// which is jaxion's: the Schrodinger-Poisson equations
//   i hbar d(psi)/dt = -hbar^2 / (2 m) laplacian(psi) + m V psi,   laplacian(V) = 4 pi G (|psi|^2 - mean)
// on a periodic cube, stepped by spectral kick-drift-kick. A kick turns the phase by the
// potential, psi *= exp(-i (m / hbar) V tau); a drift turns each Fourier mode by its kinetic
// energy, psi_k *= exp(-i tau k^2 / (2 m / hbar)). Both are exact, so the only error is the
// splitting's, second order in dt. For tests on small grids.

/** In-place radix-2 FFT of one line (length a power of two). `sign` -1 forward, +1 inverse (unscaled). */
function fft1(re: Float64Array, im: Float64Array, sign: number) {
  const n = re.length;
  for (let i = 1, j = 0; i < n; i++) {
    let bit = n >> 1;
    for (; j & bit; bit >>= 1) j ^= bit;
    j ^= bit;
    if (i < j) {
      [re[i], re[j]] = [re[j], re[i]];
      [im[i], im[j]] = [im[j], im[i]];
    }
  }
  for (let len = 2; len <= n; len <<= 1) {
    const ang = (sign * 2 * Math.PI) / len;
    for (let i = 0; i < n; i += len) {
      for (let k = 0; k < len / 2; k++) {
        const wr = Math.cos(ang * k);
        const wi = Math.sin(ang * k);
        const a = i + k;
        const b = a + len / 2;
        const xr = re[b] * wr - im[b] * wi;
        const xi = re[b] * wi + im[b] * wr;
        re[b] = re[a] - xr;
        im[b] = im[a] - xi;
        re[a] += xr;
        im[a] += xi;
      }
    }
  }
}

/** 3D FFT of an n^3 complex field stored x fastest. The inverse is scaled by 1 / n^3. */
export function fft3(re: Float64Array, im: Float64Array, n: number, inverse: boolean) {
  const lr = new Float64Array(n);
  const li = new Float64Array(n);
  const strides = [1, n, n * n];
  for (const s of strides) {
    const [o1, o2] = strides.filter((t) => t !== s);
    for (let b = 0; b < n; b++)
      for (let a = 0; a < n; a++) {
        const base = a * o1 + b * o2;
        for (let i = 0; i < n; i++) {
          lr[i] = re[base + i * s];
          li[i] = im[base + i * s];
        }
        fft1(lr, li, inverse ? 1 : -1);
        for (let i = 0; i < n; i++) {
          re[base + i * s] = inverse ? lr[i] / n : lr[i];
          im[base + i * s] = inverse ? li[i] / n : li[i];
        }
      }
  }
}

/** Squared wavenumber of each cell of the transformed grid. */
function kSquared(n: number, box: number): Float64Array {
  const k = (i: number) => ((2 * Math.PI) / box) * (i < n / 2 ? i : i - n);
  const out = new Float64Array(n * n * n);
  for (let z = 0, o = 0; z < n; z++) for (let y = 0; y < n; y++) for (let x = 0; x < n; x++, o++) out[o] = k(x) ** 2 + k(y) ** 2 + k(z) ** 2;
  return out;
}

export interface RefFdmConfig {
  n: number;
  box: number;
  /** m / hbar */
  m: number;
  G: number;
}

export class RefFdm {
  readonly re: Float64Array;
  readonly im: Float64Array;
  /** the potential of the current density */
  readonly V: Float64Array;
  rhoMean = 0;
  t = 0;
  private k2: Float64Array;

  constructor(readonly cfg: RefFdmConfig) {
    const c = cfg.n ** 3;
    this.re = new Float64Array(c);
    this.im = new Float64Array(c);
    this.V = new Float64Array(c);
    this.k2 = kSquared(cfg.n, cfg.box);
  }

  get dx(): number {
    return this.cfg.box / this.cfg.n;
  }

  /** Set the wavefunction from a function of position relative to the box center. */
  init(psi: (x: number, y: number, z: number) => [number, number]) {
    const { n, box } = this.cfg;
    const dx = this.dx;
    let mass = 0;
    for (let k = 0, o = 0; k < n; k++)
      for (let j = 0; j < n; j++)
        for (let i = 0; i < n; i++, o++) {
          const [a, b] = psi((i + 0.5) * dx - box / 2, (j + 0.5) * dx - box / 2, (k + 0.5) * dx - box / 2);
          this.re[o] = a;
          this.im[o] = b;
          mass += a * a + b * b;
        }
    this.rhoMean = mass / n ** 3;
    this.t = 0;
    this.potential();
  }

  /** Solve laplacian(V) = 4 pi G (rho - mean) spectrally. */
  potential() {
    const c = this.re.length;
    const sr = new Float64Array(c);
    const si = new Float64Array(c);
    const g = 4 * Math.PI * this.cfg.G;
    for (let o = 0; o < c; o++) sr[o] = g * (this.re[o] ** 2 + this.im[o] ** 2 - this.rhoMean);
    fft3(sr, si, this.cfg.n, false);
    for (let o = 0; o < c; o++) {
      const f = this.k2[o] > 0 ? -1 / this.k2[o] : 0;
      sr[o] *= f;
      si[o] *= f;
    }
    fft3(sr, si, this.cfg.n, true);
    this.V.set(sr);
  }

  kick(tau: number) {
    for (let o = 0; o < this.re.length; o++) {
      const ph = -this.cfg.m * this.V[o] * tau;
      const [c, s] = [Math.cos(ph), Math.sin(ph)];
      const [a, b] = [this.re[o], this.im[o]];
      this.re[o] = a * c - b * s;
      this.im[o] = a * s + b * c;
    }
  }

  drift(tau: number) {
    fft3(this.re, this.im, this.cfg.n, false);
    for (let o = 0; o < this.re.length; o++) {
      const ph = (-tau * this.k2[o]) / (2 * this.cfg.m);
      const [c, s] = [Math.cos(ph), Math.sin(ph)];
      const [a, b] = [this.re[o], this.im[o]];
      this.re[o] = a * c - b * s;
      this.im[o] = a * s + b * c;
    }
    fft3(this.re, this.im, this.cfg.n, true);
  }

  /** One kick-drift-kick step. */
  step(dt: number) {
    this.kick(dt / 2);
    this.drift(dt);
    this.potential();
    this.kick(dt / 2);
    this.t += dt;
  }

  /** Total mass: sum of |psi|^2 dV. */
  mass(): number {
    let m = 0;
    for (let o = 0; o < this.re.length; o++) m += this.re[o] ** 2 + this.im[o] ** 2;
    return m * this.dx ** 3;
  }

  /**
   * Kinetic energy (hbar / m)^2 / 2 sum |grad psi|^2 dV, taken spectrally, and the potential
   * energy 1/2 sum (rho - mean) V dV.
   */
  energies(): { kinetic: number; potential: number } {
    const re = this.re.slice();
    const im = this.im.slice();
    const { n, m } = this.cfg;
    fft3(re, im, n, false);
    let k = 0;
    for (let o = 0; o < re.length; o++) k += this.k2[o] * (re[o] ** 2 + im[o] ** 2);
    // Parseval: sum |f|^2 = sum |f_k|^2 / n^3.
    const kinetic = (0.5 * k * this.dx ** 3) / (m * m * n ** 3);
    let w = 0;
    for (let o = 0; o < re.length; o++) w += (this.re[o] ** 2 + this.im[o] ** 2 - this.rhoMean) * this.V[o];
    return { kinetic, potential: 0.5 * w * this.dx ** 3 };
  }
}
