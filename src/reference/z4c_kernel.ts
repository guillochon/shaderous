// The arithmetic of an evolving metric in float64 (plans/evolving-metric.md stage 1): the
// right-hand sides of Z4c (Bernuzzi & Hilditch 2010) and, with `z4` off, of BSSN, the
// constraints, the gauge, Kreiss-Oliger dissipation, ghost cells and the Runge-Kutta sums, on a
// uniform Cartesian grid of cell centers with NG ghost layers.
//
// The stored fields are departures from flat space: chi - 1, gamma~_ij - delta_ij, alpha - 1;
// the others are zero in flat space as they are. Differences are taken of the departures.
//
// This file imports nothing and keeps to a convention, because z4c_kernel_f32.ts is made from
// it (npm run gen; tests/unit/round_f32.ts) by wrapping every +, -, * and / and every
// Math.sqrt and Math.cbrt in Math.fround, which is float32 arithmetic to the bit: integer
// arithmetic appears only inside [index] brackets, in the headers of for loops, or in an
// expression ending "| 0". Anything else is taken for a real number and rounded.

/** Fields, in order. Symmetric tensors as xx, xy, xz, yy, yz, zz. */
export const NF = 22;
export const CHI = 0;
export const HXX = 1;
export const KH = 7;
export const AXX = 8;
export const TH = 14;
export const GX = 15;
export const AL = 18;
export const BX = 19;
/** Ghost layers of the reference's arrays (the widest stencil offered; the GPU's blocks have 2). */
export const NG = 3;
/** The least chi the algebraic constraints leave (beside a puncture). */
export const CHI_FLOOR = 1e-5;

export interface Grid {
  nx: number;
  ny: number;
  nz: number;
  dx: number;
  /** The coordinates of the low corner of the interior. */
  x0: number;
  y0: number;
  z0: number;
  /** Faces x-, x+, y-, y+, z-, z+: 0 periodic, 1 a mirror, 2 outgoing waves. */
  bc: Int32Array;
}

export interface Params {
  /** Order of the centered differences: 2 or 4. */
  order: number;
  /** 1: lopsided fourth-order stencils for the advection by the shift (they reach 3 cells). */
  upwind: number;
  /** Kreiss-Oliger dissipation by the 4th derivative (reaches 2 cells) or the 6th (3 cells). */
  koOrder: number;
  sigma: number;
  kappa1: number;
  kappa2: number;
  /** The shift's damping. */
  eta: number;
  /** 1: Z4c. 0: BSSN (Theta held at zero, no damping). */
  z4: number;
  /** The lapse: 0 held, 1 harmonic, 2 "1+log". */
  slicing: number;
  /** The shift: 0 held, 1 the Gamma driver. */
  shift: number;
}

const SYM = new Int32Array([0, 1, 2, 1, 3, 4, 2, 4, 5]);
const NEED2 = new Int32Array([0, 1, 2, 3, 4, 5, 6, 18, 19, 20, 21]);
const ST = new Int32Array(3);
export const D1 = new Float64Array(NF * 3);
export const D2 = new Float64Array(NF * 9);
export const ADV = new Float64Array(NF);
export const G = new Float64Array(9);
export const GU = new Float64Array(9);
export const A = new Float64Array(9);
export const AM = new Float64Array(9);
export const AUP = new Float64Array(9);
const GL = new Float64Array(27);
export const GAM = new Float64Array(27);
export const GD = new Float64Array(3);
export const RIC = new Float64Array(9);
export const DDA = new Float64Array(9);
const XTF = new Float64Array(9);
/** The right-hand side of the cell `cell` last looked at. */
export const OUT = new Float64Array(NF);
/** Its constraints: Hamiltonian, momentum (3, lower index), Gamma~ - Gamma~(metric) (3), Theta. */
export const CON = new Float64Array(8);

/** Sets the strides the other functions index with, and returns the cells of one field's array. */
export function strides(g: Grid): number {
  const sx = (g.nx + 2 * NG) | 0;
  const sy = (g.ny + 2 * NG) | 0;
  const sz = (g.nz + 2 * NG) | 0;
  ST[0] = 1;
  ST[1] = sx;
  ST[2] = (sx * sy) | 0;
  return (sx * sy * sz) | 0;
}

/** The right-hand side (OUT) and the constraints (CON) of one cell, dissipation and edges apart. */
export function cell(u: Float64Array, N: number, idx: number, dx: number, p: Params): void {
  const o4 = p.order === 4;
  const i1 = o4 ? 1 / (12 * dx) : 1 / (2 * dx);
  const i2 = o4 ? 1 / (12 * dx * dx) : 1 / (dx * dx);
  const im = o4 ? 1 / (144 * dx * dx) : 1 / (4 * dx * dx);
  for (let f = 0; f < NF; f++) {
    const b = (f * N + idx) | 0;
    for (let a = 0; a < 3; a++) {
      const s = ST[a];
      D1[f * 3 + a] = o4 ? (8 * (u[b + s] - u[b - s]) - (u[b + 2 * s] - u[b - 2 * s])) * i1 : (u[b + s] - u[b - s]) * i1;
    }
  }
  for (let q = 0; q < NEED2.length; q++) {
    const f = NEED2[q];
    const b = (f * N + idx) | 0;
    const c0 = u[b];
    for (let a = 0; a < 3; a++) {
      const s = ST[a];
      D2[f * 9 + a * 3 + a] = o4 ? (16 * (u[b + s] + u[b - s]) - (u[b + 2 * s] + u[b - 2 * s]) - 30 * c0) * i2 : (u[b + s] + u[b - s] - 2 * c0) * i2;
      for (let c = a + 1; c < 3; c++) {
        const t = ST[c];
        let m = 0;
        if (o4) {
          const dp1 = 8 * (u[b + s + t] - u[b + s - t]) - (u[b + s + 2 * t] - u[b + s - 2 * t]);
          const dm1 = 8 * (u[b - s + t] - u[b - s - t]) - (u[b - s + 2 * t] - u[b - s - 2 * t]);
          const dp2 = 8 * (u[b + 2 * s + t] - u[b + 2 * s - t]) - (u[b + 2 * s + 2 * t] - u[b + 2 * s - 2 * t]);
          const dm2 = 8 * (u[b - 2 * s + t] - u[b - 2 * s - t]) - (u[b - 2 * s + 2 * t] - u[b - 2 * s - 2 * t]);
          m = (8 * (dp1 - dm1) - (dp2 - dm2)) * im;
        } else {
          m = (u[b + s + t] - u[b + s - t] - (u[b - s + t] - u[b - s - t])) * im;
        }
        D2[f * 9 + a * 3 + c] = m;
        D2[f * 9 + c * 3 + a] = m;
      }
    }
  }
  // Advection by the shift.
  for (let f = 0; f < NF; f++) {
    const b = (f * N + idx) | 0;
    let s = 0;
    for (let a = 0; a < 3; a++) {
      const be = u[(BX + a) * N + idx];
      const t = ST[a];
      let d = D1[f * 3 + a];
      if (p.upwind === 1 && o4) {
        if (be > 0) d = (-3 * u[b - t] - 10 * u[b] + 18 * u[b + t] - 6 * u[b + 2 * t] + u[b + 3 * t]) * i1;
        else d = (3 * u[b + t] + 10 * u[b] - 18 * u[b - t] + 6 * u[b - 2 * t] - u[b - 3 * t]) * i1;
      }
      s = s + be * d;
    }
    ADV[f] = s;
  }

  const chi = 1 + u[CHI * N + idx];
  const al = 1 + u[AL * N + idx];
  const Kh = u[KH * N + idx];
  const Th = u[TH * N + idx];
  const K = Kh + 2 * Th;
  for (let a = 0; a < 3; a++) {
    for (let b = 0; b < 3; b++) {
      G[a * 3 + b] = (a === b ? 1 : 0) + u[(HXX + SYM[a * 3 + b]) * N + idx];
      A[a * 3 + b] = u[(AXX + SYM[a * 3 + b]) * N + idx];
    }
  }
  const c00 = G[4] * G[8] - G[5] * G[5];
  const c01 = G[2] * G[5] - G[1] * G[8];
  const c02 = G[1] * G[5] - G[2] * G[4];
  const c11 = G[0] * G[8] - G[2] * G[2];
  const c12 = G[1] * G[2] - G[0] * G[5];
  const c22 = G[0] * G[4] - G[1] * G[1];
  const id = 1 / (G[0] * c00 + G[1] * c01 + G[2] * c02);
  GU[0] = c00 * id;
  GU[1] = c01 * id;
  GU[2] = c02 * id;
  GU[3] = GU[1];
  GU[4] = c11 * id;
  GU[5] = c12 * id;
  GU[6] = GU[2];
  GU[7] = GU[5];
  GU[8] = c22 * id;

  // Christoffel symbols of the conformal metric: GL[c, ab] with the first index down, GAM up.
  for (let c = 0; c < 3; c++) {
    for (let a = 0; a < 3; a++) {
      for (let b = 0; b < 3; b++) {
        GL[c * 9 + a * 3 + b] = 0.5 * (D1[(HXX + SYM[c * 3 + b]) * 3 + a] + D1[(HXX + SYM[c * 3 + a]) * 3 + b] - D1[(HXX + SYM[a * 3 + b]) * 3 + c]);
      }
    }
  }
  for (let c = 0; c < 3; c++) {
    for (let q = 0; q < 9; q++) {
      GAM[c * 9 + q] = GU[c * 3] * GL[q] + GU[c * 3 + 1] * GL[9 + q] + GU[c * 3 + 2] * GL[18 + q];
    }
    let s = 0;
    for (let q = 0; q < 9; q++) s = s + GU[q] * GAM[c * 9 + q];
    GD[c] = s;
  }
  // (GD is filled only after GAM's row c: the loop above does both in order.)

  const dchi0 = D1[CHI * 3];
  const dchi1 = D1[CHI * 3 + 1];
  const dchi2 = D1[CHI * 3 + 2];
  let lapchi = 0;
  let gradchi2 = 0;
  let chial = 0;
  for (let a = 0; a < 3; a++) {
    for (let b = 0; b < 3; b++) {
      const cov = D2[CHI * 9 + a * 3 + b] - (GAM[a * 3 + b] * dchi0 + GAM[9 + a * 3 + b] * dchi1 + GAM[18 + a * 3 + b] * dchi2);
      lapchi = lapchi + GU[a * 3 + b] * cov;
      gradchi2 = gradchi2 + GU[a * 3 + b] * D1[CHI * 3 + a] * D1[CHI * 3 + b];
      chial = chial + GU[a * 3 + b] * D1[CHI * 3 + a] * D1[AL * 3 + b];
    }
  }
  let Rsc = 0;
  let lapal = 0;
  for (let i = 0; i < 3; i++) {
    for (let j = i; j < 3; j++) {
      const hf = HXX + SYM[i * 3 + j];
      let r = 0;
      for (let q = 0; q < 9; q++) r = r - 0.5 * GU[q] * D2[hf * 9 + q];
      for (let k = 0; k < 3; k++) {
        r = r + 0.5 * (G[k * 3 + i] * D1[(GX + k) * 3 + j] + G[k * 3 + j] * D1[(GX + k) * 3 + i]);
        r = r + 0.5 * GD[k] * (GL[i * 9 + j * 3 + k] + GL[j * 9 + i * 3 + k]);
      }
      for (let l = 0; l < 3; l++) {
        for (let m = 0; m < 3; m++) {
          let s = 0;
          for (let k = 0; k < 3; k++) {
            s = s + GAM[k * 9 + l * 3 + i] * GL[j * 9 + k * 3 + m] + GAM[k * 9 + l * 3 + j] * GL[i * 9 + k * 3 + m] + GAM[k * 9 + i * 3 + m] * GL[k * 9 + l * 3 + j];
          }
          r = r + GU[l * 3 + m] * s;
        }
      }
      const cov = D2[CHI * 9 + i * 3 + j] - (GAM[i * 3 + j] * dchi0 + GAM[9 + i * 3 + j] * dchi1 + GAM[18 + i * 3 + j] * dchi2);
      r = r + (cov + G[i * 3 + j] * lapchi) / (2 * chi) - (D1[CHI * 3 + i] * D1[CHI * 3 + j] + 3 * G[i * 3 + j] * gradchi2) / (4 * chi * chi);
      RIC[i * 3 + j] = r;
      RIC[j * 3 + i] = r;
      const dda =
        D2[AL * 9 + i * 3 + j] -
        (GAM[i * 3 + j] * D1[AL * 3] + GAM[9 + i * 3 + j] * D1[AL * 3 + 1] + GAM[18 + i * 3 + j] * D1[AL * 3 + 2]) +
        (D1[CHI * 3 + i] * D1[AL * 3 + j] + D1[CHI * 3 + j] * D1[AL * 3 + i] - G[i * 3 + j] * chial) / (2 * chi);
      DDA[i * 3 + j] = dda;
      DDA[j * 3 + i] = dda;
    }
  }
  for (let q = 0; q < 9; q++) {
    Rsc = Rsc + GU[q] * RIC[q];
    lapal = lapal + GU[q] * DDA[q];
  }
  Rsc = chi * Rsc;
  lapal = chi * lapal;

  // A with one and with two indices up, and its square.
  for (let k = 0; k < 3; k++) {
    for (let j = 0; j < 3; j++) {
      AM[k * 3 + j] = GU[k * 3] * A[j] + GU[k * 3 + 1] * A[3 + j] + GU[k * 3 + 2] * A[6 + j];
    }
  }
  let AA = 0;
  for (let i = 0; i < 3; i++) {
    for (let j = 0; j < 3; j++) {
      AUP[i * 3 + j] = AM[i * 3] * GU[j] + AM[i * 3 + 1] * GU[3 + j] + AM[i * 3 + 2] * GU[6 + j];
    }
  }
  for (let q = 0; q < 9; q++) AA = AA + A[q] * AUP[q];

  const divb = D1[BX * 3] + D1[(BX + 1) * 3 + 1] + D1[(BX + 2) * 3 + 2];
  const k1 = p.z4 === 1 ? p.kappa1 : 0;

  OUT[CHI] = (2 / 3) * chi * (al * K - divb) + ADV[CHI];
  OUT[KH] = -lapal + al * (AA + (K * K) / 3) + al * k1 * (1 - p.kappa2) * Th + ADV[KH];
  OUT[TH] = p.z4 === 1 ? 0.5 * al * (Rsc - AA + (2 / 3) * K * K) - al * k1 * (2 + p.kappa2) * Th + ADV[TH] : 0;

  let trx = 0;
  for (let q = 0; q < 9; q++) {
    XTF[q] = al * RIC[q] - DDA[q];
    trx = trx + GU[q] * XTF[q];
  }
  for (let i = 0; i < 3; i++) {
    for (let j = i; j < 3; j++) {
      const q = i * 3 + j;
      let lg = -(2 / 3) * G[q] * divb;
      let la = -(2 / 3) * A[q] * divb;
      let aa = 0;
      for (let k = 0; k < 3; k++) {
        lg = lg + G[i * 3 + k] * D1[(BX + k) * 3 + j] + G[k * 3 + j] * D1[(BX + k) * 3 + i];
        la = la + A[i * 3 + k] * D1[(BX + k) * 3 + j] + A[k * 3 + j] * D1[(BX + k) * 3 + i];
        aa = aa + A[i * 3 + k] * AM[k * 3 + j];
      }
      OUT[HXX + SYM[q]] = -2 * al * A[q] + lg + ADV[HXX + SYM[q]];
      OUT[AXX + SYM[q]] = chi * (XTF[q] - (G[q] * trx) / 3) + al * (K * A[q] - 2 * aa) + la + ADV[AXX + SYM[q]];
    }
  }
  for (let i = 0; i < 3; i++) {
    let s = 0;
    for (let j = 0; j < 3; j++) {
      s = s - 2 * AUP[i * 3 + j] * D1[AL * 3 + j];
      s = s + 2 * al * (-1.5 * AUP[i * 3 + j] * (D1[CHI * 3 + j] / chi) - (GU[i * 3 + j] * (2 * D1[KH * 3 + j] + D1[TH * 3 + j])) / 3);
      let ddiv = 0;
      for (let k = 0; k < 3; k++) {
        s = s + 2 * al * GAM[i * 9 + j * 3 + k] * AUP[j * 3 + k];
        s = s + GU[j * 3 + k] * D2[(BX + i) * 9 + j * 3 + k];
        ddiv = ddiv + D2[(BX + k) * 9 + j * 3 + k];
      }
      s = s + (GU[i * 3 + j] * ddiv) / 3;
      s = s - GD[j] * D1[(BX + i) * 3 + j];
    }
    const z = u[(GX + i) * N + idx] - GD[i];
    OUT[GX + i] = s + (2 / 3) * GD[i] * divb - 2 * al * k1 * z + ADV[GX + i];
    CON[4 + i] = z;
    OUT[BX + i] = p.shift === 1 ? 0.75 * u[(GX + i) * N + idx] - p.eta * u[(BX + i) * N + idx] + ADV[BX + i] : 0;
  }
  OUT[AL] = p.slicing === 2 ? -2 * al * Kh + ADV[AL] : p.slicing === 1 ? -al * al * Kh + ADV[AL] : 0;

  CON[0] = Rsc - AA + (2 / 3) * K * K;
  CON[7] = Th;
  for (let i = 0; i < 3; i++) {
    let s = -(2 / 3) * (D1[KH * 3 + i] + 2 * D1[TH * 3 + i]);
    for (let j = 0; j < 3; j++) {
      s = s - 1.5 * AM[j * 3 + i] * (D1[CHI * 3 + j] / chi);
      for (let k = 0; k < 3; k++) {
        let d = D1[(AXX + SYM[k * 3 + i]) * 3 + j];
        for (let l = 0; l < 3; l++) d = d - GAM[l * 9 + j * 3 + k] * A[l * 3 + i] - GAM[l * 9 + j * 3 + i] * A[k * 3 + l];
        s = s + GU[j * 3 + k] * d;
      }
    }
    CON[1 + i] = s;
  }
}

/** The electric (0 to 5: xx, xy, xz, yy, yz, zz) and magnetic (6 to 11) parts of the Weyl tensor of the cell `weyl` was last called on. */
export const WEYL = new Float64Array(12);
const KD = new Float64Array(9);
const DK = new Float64Array(27);
const CURL = new Float64Array(9);

/**
 * The Weyl tensor of one cell in vacuum, into WEYL: E_ij = R_ij + K K_ij - K_ik K^k_j and
 * B_ij = eps_(i|^kl D_k K_l|j), with the physical metric. Gravitational waves are read from
 * these: psi4 = (E_ij - i B_ij) mbar^i mbar^j for a null vector mbar across the direction the
 * wave travels in.
 */
export function weyl(u: Float64Array, N: number, idx: number, dx: number, p: Params): void {
  cell(u, N, idx, dx, p);
  const chi = 1 + u[CHI * N + idx];
  const K = u[KH * N + idx] + 2 * u[TH * N + idx];
  for (let i = 0; i < 3; i++) {
    for (let j = 0; j < 3; j++) {
      const q = i * 3 + j;
      let aa = 0;
      for (let k = 0; k < 3; k++) aa = aa + A[i * 3 + k] * AM[k * 3 + j];
      KD[q] = (A[q] + (G[q] * K) / 3) / chi;
      if (j >= i) WEYL[SYM[q]] = RIC[q] + ((K * A[q]) / 3 + (2 / 9) * K * K * G[q] - aa) / chi;
    }
  }
  // D_k K_lj without the term that is symmetric in k and l (it drops out of the curl).
  for (let k = 0; k < 3; k++) {
    const dK = D1[KH * 3 + k] + 2 * D1[TH * 3 + k];
    for (let l = 0; l < 3; l++) {
      for (let j = 0; j < 3; j++) {
        const f = SYM[l * 3 + j];
        let d = (D1[(AXX + f) * 3 + k] + (D1[(HXX + f) * 3 + k] * K) / 3 + (G[l * 3 + j] * dK) / 3) / chi - (KD[l * 3 + j] * D1[CHI * 3 + k]) / chi;
        for (let m = 0; m < 3; m++) {
          let up = 0;
          for (let n = 0; n < 3; n++) up = up + GU[m * 3 + n] * D1[CHI * 3 + n];
          const gam = GAM[m * 9 + k * 3 + j] - ((m === k ? D1[CHI * 3 + j] : 0) + (m === j ? D1[CHI * 3 + k] : 0) - G[k * 3 + j] * up) / (2 * chi);
          d = d - gam * KD[l * 3 + m];
        }
        DK[k * 9 + l * 3 + j] = d;
      }
    }
  }
  for (let m = 0; m < 3; m++) {
    const k = ((m + 1) % 3) | 0;
    const l = ((m + 2) % 3) | 0;
    for (let j = 0; j < 3; j++) CURL[m * 3 + j] = DK[k * 9 + l * 3 + j] - DK[l * 9 + k * 3 + j];
  }
  // eps_i^kl = gamma_im [mkl] / sqrt(gamma), and sqrt(gamma) = chi^(-3/2), gamma_im = gamma~_im / chi.
  const rt = Math.sqrt(chi);
  for (let i = 0; i < 3; i++) {
    for (let j = i; j < 3; j++) {
      let s = 0;
      for (let m = 0; m < 3; m++) s = s + G[i * 3 + m] * CURL[m * 3 + j] + G[j * 3 + m] * CURL[m * 3 + i];
      WEYL[6 + SYM[i * 3 + j]] = 0.5 * rt * s;
    }
  }
}

/**
 * The whole rate of one cell into OUT: `cell`, then Kreiss-Oliger dissipation, or on an outgoing
 * edge (`edge`) the outgoing-wave condition instead: every departure falls as 1/r and leaves at
 * its speed. x, y, z are the cell's coordinates. (Both are formed and one is chosen, so that the
 * shader made from this function has no branch.)
 */
export function rate(u: Float64Array, N: number, idx: number, dx: number, p: Params, x: number, y: number, z: number, edge: boolean): void {
  cell(u, N, idx, dx, p);
  const ko = p.koOrder === 6 ? p.sigma / (64 * dx) : -p.sigma / (16 * dx);
  const r = Math.sqrt(x * x + y * y + z * z);
  for (let f = 0; f < NF; f++) {
    const b = (f * N + idx) | 0;
    let d = 0;
    for (let a = 0; a < 3; a++) {
      const s = ST[a];
      if (p.koOrder === 6) d = d + (u[b + 3 * s] + u[b - 3 * s] - 6 * (u[b + 2 * s] + u[b - 2 * s]) + 15 * (u[b + s] + u[b - s]) - 20 * u[b]);
      else d = d + (u[b + 2 * s] + u[b - 2 * s] - 4 * (u[b + s] + u[b - s]) + 6 * u[b]);
    }
    const v = f === AL ? Math.sqrt(2) : 1;
    OUT[f] = edge ? (-v * (x * D1[f * 3] + y * D1[f * 3 + 1] + z * D1[f * 3 + 2] + u[b])) / r : OUT[f] + ko * d;
  }
}

/** du = the right-hand side of u, whose ghost cells are filled. */
export function rhs(u: Float64Array, du: Float64Array, g: Grid, p: Params): void {
  const N = strides(g);
  const sx = ST[1];
  const sxy = ST[2];
  const dx = g.dx;
  for (let k = 0; k < g.nz; k++) {
    for (let j = 0; j < g.ny; j++) {
      for (let i = 0; i < g.nx; i++) {
        const idx = (i + NG + sx * (j + NG) + sxy * (k + NG)) | 0;
        const edge = (g.bc[1] === 2 && i === g.nx - 1) || (g.bc[3] === 2 && j === g.ny - 1) || (g.bc[5] === 2 && k === g.nz - 1) || (g.bc[0] === 2 && i === 0) || (g.bc[2] === 2 && j === 0) || (g.bc[4] === 2 && k === 0);
        rate(u, N, idx, dx, p, g.x0 + (i + 0.5) * dx, g.y0 + (j + 0.5) * dx, g.z0 + (k + 0.5) * dx, edge);
        for (let f = 0; f < NF; f++) du[f * N + idx] = OUT[f];
      }
    }
  }
}

/**
 * Sums over the interior of the squares of the constraints (out[0..7], as CON) and the cells
 * counted (out[8]), leaving out cells nearer the origin than rMin.
 */
export function constraints(u: Float64Array, g: Grid, p: Params, rMin: number, out: Float64Array): void {
  const N = strides(g);
  const sx = ST[1];
  const sxy = ST[2];
  for (let q = 0; q < 9; q++) out[q] = 0;
  for (let k = 0; k < g.nz; k++) {
    for (let j = 0; j < g.ny; j++) {
      for (let i = 0; i < g.nx; i++) {
        const x = g.x0 + (i + 0.5) * g.dx;
        const y = g.y0 + (j + 0.5) * g.dx;
        const z = g.z0 + (k + 0.5) * g.dx;
        if (x * x + y * y + z * z < rMin * rMin) continue;
        const idx = (i + NG + sx * (j + NG) + sxy * (k + NG)) | 0;
        cell(u, N, idx, g.dx, p);
        for (let q = 0; q < 8; q++) out[q] = out[q] + CON[q] * CON[q];
        out[8] = out[8] + 1;
      }
    }
  }
}

/** The algebraic constraints of one cell: det gamma~ = 1, A~ trace-free, Theta zero for BSSN. */
export function enforceCell(u: Float64Array, N: number, idx: number, p: Params): void {
  const hxx = u[HXX * N + idx];
  const hxy = u[(HXX + 1) * N + idx];
  const hxz = u[(HXX + 2) * N + idx];
  const hyy = u[(HXX + 3) * N + idx];
  const hyz = u[(HXX + 4) * N + idx];
  const hzz = u[(HXX + 5) * N + idx];
  // det - 1 in the departures: the trace, the second invariant and the determinant of h.
  const d =
    hxx + hyy + hzz + (hxx * hyy + hxx * hzz + hyy * hzz - hxy * hxy - hxz * hxz - hyz * hyz) + (hxx * (hyy * hzz - hyz * hyz) - hxy * (hxy * hzz - hyz * hxz) + hxz * (hxy * hyz - hyy * hxz));
  // det^(-1/3) - 1, without the cancellation of forming it from det^(-1/3).
  const c = Math.cbrt(1 + d);
  const ds = -d / (c * (1 + c + c * c));
  const xx = hxx + ds * (1 + hxx);
  const xy = hxy + ds * hxy;
  const xz = hxz + ds * hxz;
  const yy = hyy + ds * (1 + hyy);
  const yz = hyz + ds * hyz;
  const zz = hzz + ds * (1 + hzz);
  u[HXX * N + idx] = xx;
  u[(HXX + 1) * N + idx] = xy;
  u[(HXX + 2) * N + idx] = xz;
  u[(HXX + 3) * N + idx] = yy;
  u[(HXX + 4) * N + idx] = yz;
  u[(HXX + 5) * N + idx] = zz;
  const g00 = 1 + xx;
  const g11 = 1 + yy;
  const g22 = 1 + zz;
  // The inverse of a metric of unit determinant is its cofactors.
  const u00 = g11 * g22 - yz * yz;
  const u01 = xz * yz - xy * g22;
  const u02 = xy * yz - xz * g11;
  const u11 = g00 * g22 - xz * xz;
  const u12 = xy * xz - g00 * yz;
  const u22 = g00 * g11 - xy * xy;
  const tr =
    (u00 * u[AXX * N + idx] + u11 * u[(AXX + 3) * N + idx] + u22 * u[(AXX + 5) * N + idx] + 2 * (u01 * u[(AXX + 1) * N + idx] + u02 * u[(AXX + 2) * N + idx] + u12 * u[(AXX + 4) * N + idx])) / 3;
  u[AXX * N + idx] = u[AXX * N + idx] - tr * g00;
  u[(AXX + 1) * N + idx] = u[(AXX + 1) * N + idx] - tr * xy;
  u[(AXX + 2) * N + idx] = u[(AXX + 2) * N + idx] - tr * xz;
  u[(AXX + 3) * N + idx] = u[(AXX + 3) * N + idx] - tr * g11;
  u[(AXX + 4) * N + idx] = u[(AXX + 4) * N + idx] - tr * yz;
  u[(AXX + 5) * N + idx] = u[(AXX + 5) * N + idx] - tr * g22;
  u[TH * N + idx] = p.z4 === 1 ? u[TH * N + idx] : 0;
  // chi stays positive: beside a puncture, where it nears zero, an undershoot would change its
  // sign and the right-hand side divides by it.
  const chi = u[CHI * N + idx];
  u[CHI * N + idx] = chi < CHI_FLOOR - 1 ? CHI_FLOOR - 1 : chi;
}

/** The algebraic constraints on every interior cell. */
export function enforce(u: Float64Array, g: Grid, p: Params): void {
  const N = strides(g);
  const sx = ST[1];
  const sxy = ST[2];
  for (let k = 0; k < g.nz; k++) {
    for (let j = 0; j < g.ny; j++) {
      for (let i = 0; i < g.nx; i++) {
        enforceCell(u, N, (i + NG + sx * (j + NG) + sxy * (k + NG)) | 0, p);
      }
    }
  }
}

/** How each field changes sign in a mirror normal to x, y, z: +1 or -1. */
export const PAR = new Float64Array(NF * 3);
for (let f = 0; f < NF; f++) for (let a = 0; a < 3; a++) PAR[f * 3 + a] = 1;
for (let a = 0; a < 3; a++) {
  PAR[(GX + a) * 3 + a] = -1;
  PAR[(BX + a) * 3 + a] = -1;
}
for (let a = 0; a < 3; a++) {
  for (let b = a + 1; b < 3; b++) {
    PAR[(HXX + SYM[a * 3 + b]) * 3 + a] = -1;
    PAR[(HXX + SYM[a * 3 + b]) * 3 + b] = -1;
    PAR[(AXX + SYM[a * 3 + b]) * 3 + a] = -1;
    PAR[(AXX + SYM[a * 3 + b]) * 3 + b] = -1;
  }
}

/** Fills the ghost layers: periodic images, mirror images, or the nearest cell's value falling as 1/r. */
export function fill(u: Float64Array, g: Grid): void {
  const N = strides(g);
  const n = [g.nx, g.ny, g.nz];
  const s = [(g.nx + 2 * NG) | 0, (g.ny + 2 * NG) | 0, (g.nz + 2 * NG) | 0];
  const o = [g.x0, g.y0, g.z0];
  const c = [0, 0, 0];
  const pos = [0, 0, 0];
  for (let a = 0; a < 3; a++) {
    const b1 = ((a + 1) % 3) | 0;
    const b2 = ((a + 2) % 3) | 0;
    // Axes already filled are swept over their ghost cells too, so edges and corners are filled.
    const lo1 = b1 < a ? 0 : NG;
    const hi1 = b1 < a ? s[b1] : (NG + n[b1]) | 0;
    const lo2 = b2 < a ? 0 : NG;
    const hi2 = b2 < a ? s[b2] : (NG + n[b2]) | 0;
    for (let side = 0; side < 2; side++) {
      const kind = g.bc[2 * a + side];
      for (let q = 0; q < NG; q++) {
        const gh = side === 0 ? (NG - 1 - q) | 0 : (NG + n[a] + q) | 0;
        let src = 0;
        if (kind === 0) src = side === 0 ? (NG + ((((n[a] - 1 - q) % n[a]) + n[a]) % n[a])) | 0 : (NG + (q % n[a])) | 0;
        else if (kind === 1) src = side === 0 ? (NG + q) | 0 : (NG + n[a] - 1 - q) | 0;
        else src = side === 0 ? NG : (NG + n[a] - 1) | 0;
        for (let i1 = lo1; i1 < hi1; i1++) {
          for (let i2 = lo2; i2 < hi2; i2++) {
            c[a] = gh;
            c[b1] = i1;
            c[b2] = i2;
            const ig = (c[0] + ST[1] * c[1] + ST[2] * c[2]) | 0;
            let fall = 1;
            if (kind === 2) {
              pos[0] = o[0] + (c[0] - NG + 0.5) * g.dx;
              pos[1] = o[1] + (c[1] - NG + 0.5) * g.dx;
              pos[2] = o[2] + (c[2] - NG + 0.5) * g.dx;
              const rg = Math.sqrt(pos[0] * pos[0] + pos[1] * pos[1] + pos[2] * pos[2]);
              pos[a] = o[a] + (src - NG + 0.5) * g.dx;
              const ri = Math.sqrt(pos[0] * pos[0] + pos[1] * pos[1] + pos[2] * pos[2]);
              fall = ri / rg;
            }
            c[a] = src;
            const is = (c[0] + ST[1] * c[1] + ST[2] * c[2]) | 0;
            for (let f = 0; f < NF; f++) {
              u[f * N + ig] = kind === 1 ? PAR[f * 3 + a] * u[f * N + is] : kind === 2 ? fall * u[f * N + is] : u[f * N + is];
            }
          }
        }
      }
    }
  }
}

/** out = a + s b. */
export function axpy(out: Float64Array, a: Float64Array, s: number, b: Float64Array): void {
  for (let q = 0; q < out.length; q++) out[q] = a[q] + s * b[q];
}

/** u += s b, the bits each sum loses kept in `comp` and given back at the next (Kahan), if comp is given. */
export function advance(u: Float64Array, s: number, b: Float64Array, comp: Float64Array | null): void {
  if (comp === null) {
    for (let q = 0; q < u.length; q++) u[q] = u[q] + s * b[q];
    return;
  }
  for (let q = 0; q < u.length; q++) {
    const y = s * b[q] - comp[q];
    const t = u[q] + y;
    comp[q] = t - u[q] - y;
    u[q] = t;
  }
}
