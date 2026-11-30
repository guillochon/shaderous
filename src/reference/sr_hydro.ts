// Float64 special-relativistic MUSCL-Hancock step on small 1D and 2D grids (plans/special-
// relativity.md, stage 1): the scheme the shaders follow, with the relativistic pieces of
// reference/sr.ts. It decides the predictor (conserved form against the primitive Jacobian),
// and runs with the stored state rounded to single precision after each step to see whether
// the tests hold in f32.
//
// Each cell stores (D, S, tau) and e = rho eps, the recovered internal energy density; the
// primitives (rho, u, p) of every pass come from the closed form (sr.ts closedForm), the
// iterative recovery runs once per new state with the cell's last e as its guess.
import { closedForm, entropyOf, guessZ, hllcFlux, hlleFlux, primToCons, recover, recoverEntropy, SR_ETA, waveSpeeds, type SrCons, type SrPrim, type V3 } from './sr';

export type SrBc = 'periodic' | 'outflow' | 'reflect';

export interface RefSrConfig {
  nx: number;
  ny: number;
  dx: number;
  gamma: number;
  cfl: number;
  bc: [SrBc, SrBc];
  predictor: 'conserved' | 'primitive' | 'none';
  limiter: 'mc' | 'minmod' | 'vanleer';
  /** round the stored state to single precision after every step */
  f32?: boolean;
  rhoFloor?: number;
  pFloor?: number;
  wMax?: number;
  /** stage 3: the pressure from the advected entropy where the recovered heat is unresolved (hydro/sr.wgsl) */
  entropy?: boolean;
  /** the shock detector's pressure jump (SimConfig.shockThresh) */
  shockThresh?: number;
  /** the flux: HLLE, or HLLC blended toward HLLE next to flagged shocks (hydro/riemann/sr_hllc.wgsl) */
  riemann?: 'hlle' | 'hllc';
}

const LIM = {
  mc: (a: number, b: number) => (a * b > 0 ? Math.sign(a) * Math.min(2 * Math.abs(a), 2 * Math.abs(b), 0.5 * Math.abs(a + b)) : 0),
  minmod: (a: number, b: number) => (a * b > 0 ? Math.sign(a) * Math.min(Math.abs(a), Math.abs(b)) : 0),
  vanleer: (a: number, b: number) => (a * b > 0 ? (2 * a * b) / (a + b) : 0),
};

/** Primitive vector (rho, ux, uy, uz, p). */
type Wv = [number, number, number, number, number];
const toW = (q: SrPrim): Wv => [q.rho, q.u[0], q.u[1], q.u[2], q.p];
const fromW = (w: Wv): SrPrim => ({ rho: w[0], u: [w[1], w[2], w[3]], p: w[4] });
/** Conserved vector (D, Sx, Sy, Sz, tau). */
const consV = (q: SrPrim, g: number): number[] => {
  const c = primToCons(q, g);
  return [c.D, c.S[0], c.S[1], c.S[2], c.tau];
};
const fluxV = (q: SrPrim, g: number, n: number): number[] => {
  const c = primToCons(q, g);
  const W = Math.sqrt(1 + q.u[0] ** 2 + q.u[1] ** 2 + q.u[2] ** 2);
  const vn = q.u[n] / W;
  const f = [c.D * vn, c.S[0] * vn, c.S[1] * vn, c.S[2] * vn, c.S[n] - c.D * vn];
  f[1 + n] += q.p;
  return f;
};

/** Solve a 5x5 system by Gaussian elimination with partial pivoting. */
function solve5(A: number[][], b: number[]): number[] {
  const n = 5;
  const M = A.map((r, i) => [...r, b[i]]);
  for (let c = 0; c < n; c++) {
    let piv = c;
    for (let r = c + 1; r < n; r++) if (Math.abs(M[r][c]) > Math.abs(M[piv][c])) piv = r;
    [M[c], M[piv]] = [M[piv], M[c]];
    for (let r = c + 1; r < n; r++) {
      const f = M[r][c] / M[c][c];
      for (let k = c; k <= n; k++) M[r][k] -= f * M[c][k];
    }
  }
  const x = new Array(n).fill(0);
  for (let r = n - 1; r >= 0; r--) {
    let s = M[r][n];
    for (let k = r + 1; k < n; k++) s -= M[r][k] * x[k];
    x[r] = s / M[r][r];
  }
  return x;
}

export class RefSr {
  readonly c: RefSrConfig;
  /** stored state per cell: D, Sx, Sy, Sz, tau, e */
  U: Float64Array;
  t = 0;
  /** cells where a recovery floored or hit the speed limit, over the run */
  floored = 0;
  /** cells taken to first order by the predictor's checks, over the run */
  firstOrder = 0;
  /** cell updates whose pressure came from the entropy (stage 3), over the run */
  entropyCells = 0;

  constructor(c: RefSrConfig) {
    this.c = { rhoFloor: 1e-10, pFloor: 1e-12, shockThresh: 0.5, ...c };
    this.U = new Float64Array(c.nx * c.ny * 6);
  }

  get dims() {
    return this.c.ny > 1 ? 2 : 1;
  }

  init(f: (x: number, y: number) => SrPrim) {
    const { nx, ny, dx } = this.c;
    for (let j = 0; j < ny; j++)
      for (let i = 0; i < nx; i++) {
        const s = primToCons(f((i + 0.5) * dx, (j + 0.5) * dx), this.c.gamma);
        this.store(i, j, s, s.e);
      }
  }

  private store(i: number, j: number, s: SrCons, e: number) {
    const k = (j * this.c.nx + i) * 6;
    const r = this.c.f32 ? Math.fround : (x: number) => x;
    this.U[k] = r(s.D);
    this.U[k + 1] = r(s.S[0]);
    this.U[k + 2] = r(s.S[1]);
    this.U[k + 3] = r(s.S[2]);
    this.U[k + 4] = r(s.tau);
    this.U[k + 5] = r(e);
  }

  cons(i: number, j: number): SrCons & { e: number } {
    const k = (j * this.c.nx + i) * 6;
    const U = this.U;
    return { D: U[k], S: [U[k + 1], U[k + 2], U[k + 3]], tau: U[k + 4], e: U[k + 5] };
  }

  prim(i: number, j: number): SrPrim {
    const s = this.cons(i, j);
    return closedForm(s, s.e, this.c.gamma);
  }

  /** The cell a ghost index maps to, and whether the normal velocity is reflected. */
  private map(i: number, j: number): [number, number, number] {
    const { nx, ny, bc } = this.c;
    let refl = -1;
    const one = (k: number, n: number, b: SrBc, axis: number): number => {
      if (k >= 0 && k < n) return k;
      if (b === 'periodic') return ((k % n) + n) % n;
      if (b === 'outflow') return k < 0 ? 0 : n - 1;
      refl = axis;
      return k < 0 ? -1 - k : 2 * n - 1 - k;
    };
    const ii = one(i, nx, bc[0], 0);
    const jj = ny > 1 ? one(j, ny, bc[1], 1) : 0;
    return [ii, jj, refl];
  }

  private primAt(P: SrPrim[], i: number, j: number): SrPrim {
    const [ii, jj, refl] = this.map(i, j);
    const q = P[jj * this.c.nx + ii];
    if (refl < 0) return q;
    const u: V3 = [q.u[0], q.u[1], q.u[2]];
    u[refl] = -u[refl];
    return { rho: q.rho, u, p: q.p };
  }

  /** Largest stable step: CFL dx / max over cells of the sum over axes of the fastest wave. */
  timestep(): number {
    const { nx, ny, dx, cfl, gamma } = this.c;
    let rate = 0;
    for (let j = 0; j < ny; j++)
      for (let i = 0; i < nx; i++) {
        const q = this.prim(i, j);
        let r = 0;
        for (let n = 0; n < this.dims; n++) {
          const [a, b] = waveSpeeds(q, n, gamma);
          r += Math.max(Math.abs(a), Math.abs(b));
        }
        rate = Math.max(rate, r);
      }
    return (cfl * dx) / rate;
  }

  step(dt: number) {
    const { nx, ny, dx, gamma } = this.c;
    const nd = this.dims;
    const lim = LIM[this.c.limiter];
    const P: SrPrim[] = [];
    for (let j = 0; j < ny; j++) for (let i = 0; i < nx; i++) P.push(this.prim(i, j));
    const N = nx * ny;
    // The predictor's shock flag (hydro/predictor.wgsl): converging flow with a large pressure jump.
    const shock = new Uint8Array(N);
    for (let j = 0; j < ny; j++)
      for (let i = 0; i < nx; i++) {
        let conv = 0;
        let jump = 0;
        for (let n = 0; n < nd; n++) {
          const qm = this.primAt(P, i - (n === 0 ? 1 : 0), j - (n === 1 ? 1 : 0));
          const qp = this.primAt(P, i + (n === 0 ? 1 : 0), j + (n === 1 ? 1 : 0));
          conv += qp.u[n] - qm.u[n];
          jump = Math.max(jump, Math.abs(qp.p - qm.p) / Math.min(qp.p, qm.p));
        }
        shock[j * nx + i] = conv < 0 && jump > this.c.shockThresh! ? 1 : 0;
      }
    // Limited slopes per axis, and the half-step state.
    const slope: Wv[][] = [[], []];
    const half: SrPrim[] = new Array(N);
    const fo = new Uint8Array(N);
    const h = (0.5 * dt) / dx;
    for (let j = 0; j < ny; j++)
      for (let i = 0; i < nx; i++) {
        const id = j * nx + i;
        const w0 = toW(P[id]);
        for (let n = 0; n < nd; n++) {
          const wm = toW(this.primAt(P, i - (n === 0 ? 1 : 0), j - (n === 1 ? 1 : 0)));
          const wp = toW(this.primAt(P, i + (n === 0 ? 1 : 0), j + (n === 1 ? 1 : 0)));
          slope[n][id] = w0.map((x, k) => (this.c.predictor === 'none' ? 0 : lim(x - wm[k], wp[k] - x))) as Wv;
        }
        // Positivity of the face states.
        let ok = true;
        for (let n = 0; n < nd; n++)
          for (const s of [-0.5, 0.5]) {
            const f = w0.map((x, k) => x + s * slope[n][id][k]);
            if (!(f[0] > 0 && f[4] > 0)) ok = false;
          }
        if (!ok) {
          for (let n = 0; n < nd; n++) slope[n][id] = [0, 0, 0, 0, 0];
          fo[id] = 1;
          half[id] = P[id];
          continue;
        }
        if (this.c.predictor === 'none') {
          half[id] = P[id];
        } else if (this.c.predictor === 'conserved') {
          const U = consV(P[id], gamma);
          for (let n = 0; n < nd; n++) {
            const fp = fluxV(fromW(w0.map((x, k) => x + 0.5 * slope[n][id][k]) as Wv), gamma, n);
            const fm = fluxV(fromW(w0.map((x, k) => x - 0.5 * slope[n][id][k]) as Wv), gamma, n);
            for (let k = 0; k < 5; k++) U[k] -= h * (fp[k] - fm[k]);
          }
          const s = { D: U[0], S: [U[1], U[2], U[3]] as V3, tau: U[4] };
          const e = this.cons(i, j).e;
          let r = recover(s, gamma, { rhoFloor: this.c.rhoFloor, pFloor: this.c.pFloor, wMax: this.c.wMax, guess: guessZ(s, e, gamma), f32: this.c.f32 });
          // Stage 3: cold fast gas takes its half step's pressure from the entropy, carried half a
          // step along v with the differences of sigma across the cell's faces.
          const u2h = r.u[0] ** 2 + r.u[1] ** 2 + r.u[2] ** 2;
          if (this.c.entropy && !shock[id] && (r.floored || r.e / r.rho < SR_ETA * u2h)) {
            const q0 = P[id];
            const W0 = Math.sqrt(1 + q0.u[0] ** 2 + q0.u[1] ** 2 + q0.u[2] ** 2);
            let sig = entropyOf(q0.rho, q0.p, gamma);
            for (let n = 0; n < nd; n++) {
              const sl = slope[n][id];
              const dsig = entropyOf(q0.rho + 0.5 * sl[0], q0.p + 0.5 * sl[4], gamma) - entropyOf(q0.rho - 0.5 * sl[0], q0.p - 0.5 * sl[4], gamma);
              sig -= h * (q0.u[n] / W0) * dsig;
            }
            r = recoverEntropy(s, Math.max(sig, 0), gamma, { rhoFloor: this.c.rhoFloor, pFloor: this.c.pFloor, f32: this.c.f32, guess: guessZ(s, e, gamma) });
          }
          // As hydro/predictor.wgsl: first order where the recovery floored, or where a face of the
          // half step (its state plus half the slope) would not be positive.
          let fall = 0;
          let big = 0;
          for (let n = 0; n < nd; n++) {
            fall = Math.min(fall, -0.5 * Math.abs(slope[n][id][0]));
            big = Math.max(big, Math.abs(slope[n][id][4]));
          }
          if (r.floored || !(r.rho + fall > 0 && r.p - 0.5 * big > 0)) {
            for (let n = 0; n < nd; n++) slope[n][id] = [0, 0, 0, 0, 0];
            fo[id] = 1;
            half[id] = P[id];
          } else half[id] = r;
        } else {
          // Primitive form: dW/dt = -sum_d A_d dW/dx_d, A_d = (dU/dW)^-1 dF_d/dW, by central differences.
          const dWdt = [0, 0, 0, 0, 0];
          const jac = (fn: (q: SrPrim) => number[]) => {
            const cols: number[][] = [];
            for (let k = 0; k < 5; k++) {
              const d = 1e-6 * Math.max(Math.abs(w0[k]), k === 0 || k === 4 ? 1e-30 : 1e-3);
              const a = [...w0] as Wv;
              const b = [...w0] as Wv;
              a[k] += d;
              b[k] -= d;
              const fa = fn(fromW(a));
              const fb = fn(fromW(b));
              cols.push(fa.map((x, m) => (x - fb[m]) / (2 * d)));
            }
            return [0, 1, 2, 3, 4].map((r) => cols.map((c) => c[r]));
          };
          const dU = jac((q) => consV(q, gamma));
          for (let n = 0; n < nd; n++) {
            const dF = jac((q) => fluxV(q, gamma, n));
            const fs = dF.map((row) => row.reduce((acc, x, k) => acc + x * slope[n][id][k], 0));
            const x = solve5(dU, fs);
            for (let k = 0; k < 5; k++) dWdt[k] -= x[k];
          }
          const w = w0.map((x, k) => x + h * dWdt[k]) as Wv;
          if (!(w[0] > 0 && w[4] > 0)) {
            for (let n = 0; n < nd; n++) slope[n][id] = [0, 0, 0, 0, 0];
            fo[id] = 1;
            half[id] = P[id];
          } else half[id] = fromW(w);
        }
      }
    this.firstOrder += fo.reduce((a, b) => a + b, 0);
    // Face states from the half step and the slopes; reflecting ghosts mirror the normal velocity.
    const faceState = (i: number, j: number, n: number, sgn: number): SrPrim => {
      const [ii, jj, refl] = this.map(i, j);
      const id = jj * nx + ii;
      const q = half[id];
      const s = slope[n][id];
      // a mirrored ghost's face toward the boundary is the cell's own opposite face
      const sg = refl === n ? -sgn : sgn;
      const w = toW(q).map((x, k) => x + 0.5 * sg * s[k]) as Wv;
      if (refl >= 0) w[1 + refl] = -w[1 + refl];
      return fromW(w);
    };
    const dU = new Float64Array(N * 6);
    for (let n = 0; n < nd; n++) {
      const ex = n === 0 ? 1 : 0;
      const ey = n === 1 ? 1 : 0;
      for (let j = 0; j < ny; j++)
        for (let i = 0; i < nx; i++) {
          // Upper face of cell (i, j) along n; the lower face of the first cell too.
          const faces: [number, number, number][] = [[i, j, 1]];
          if ((n === 0 && i === 0) || (n === 1 && j === 0)) faces.push([i - ex, j - ey, 0]);
          for (const [a, b] of faces) {
            let l = faceState(a, b, n, 1);
            let r = faceState(a + ex, b + ey, n, -1);
            // As hydro/flux.wgsl face_flux: neither face state below half the smaller of the two
            // cells' half-step density and pressure.
            const hl = faceState(a, b, n, 0);
            const hr = faceState(a + ex, b + ey, n, 0);
            const lo = [0.5 * Math.min(hl.rho, hr.rho), 0.5 * Math.min(hl.p, hr.p)];
            l = { rho: Math.max(l.rho, lo[0]), u: l.u, p: Math.max(l.p, lo[1]) };
            r = { rho: Math.max(r.rho, lo[0]), u: r.u, p: Math.max(r.p, lo[1]) };
            // (HLLC takes HLLE where either cell is flagged as a shock, as the GPU blends it.)
            const [ia, ja] = this.map(a, b);
            const [ib, jb] = this.map(a + ex, b + ey);
            const w = Math.max(shock[ja * nx + ia], shock[jb * nx + ib]);
            const F = this.c.riemann === 'hllc' ? hllcFlux(l, r, gamma, n, w) : hlleFlux(l, r, gamma, n);
            // (and the entropy, D sigma, carried by the mass flux from its upwind side)
            const fv = [F.D, F.S[0], F.S[1], F.S[2], F.tau, F.D * (F.D >= 0 ? entropyOf(l.rho, l.p, gamma) : entropyOf(r.rho, r.p, gamma))];
            const idl = b >= 0 && a >= 0 ? b * nx + a : -1;
            const ir = a + ex;
            const jr = b + ey;
            const idr = ir < nx && jr < ny ? jr * nx + ir : -1;
            for (let k = 0; k < 6; k++) {
              if (idl >= 0 && a < nx && b < ny) dU[idl * 6 + k] -= fv[k];
              if (idr >= 0) dU[idr * 6 + k] += fv[k];
            }
          }
        }
    }
    const k0 = dt / dx;
    for (let j = 0; j < ny; j++)
      for (let i = 0; i < nx; i++) {
        const id = j * nx + i;
        const o = this.cons(i, j);
        const s: SrCons = {
          D: o.D + k0 * dU[id * 6],
          S: [o.S[0] + k0 * dU[id * 6 + 1], o.S[1] + k0 * dU[id * 6 + 2], o.S[2] + k0 * dU[id * 6 + 3]],
          tau: o.tau + k0 * dU[id * 6 + 4],
        };
        const opts = { rhoFloor: this.c.rhoFloor, pFloor: this.c.pFloor, wMax: this.c.wMax, guess: guessZ(s, o.e, gamma), f32: this.c.f32, e0: o.e };
        let r = recover(s, gamma, opts);
        if (this.c.entropy && !shock[id]) {
          // Stage 3: the entropy carried with D, from the cell's own sigma and the net flux.
          const q0 = P[id];
          const Ds = o.D * entropyOf(q0.rho, q0.p, gamma) + k0 * dU[id * 6 + 5];
          const u2 = r.u[0] ** 2 + r.u[1] ** 2 + r.u[2] ** 2;
          if (r.floored || r.e / r.rho < SR_ETA * u2) {
            r = recoverEntropy(s, Ds / Math.max(s.D, this.c.rhoFloor!), gamma, opts);
            this.entropyCells++;
            // (tau rebuilt from the primitives: the energy is not conserved in this cell.)
            this.store(i, j, primToCons(r, gamma), r.e);
            continue;
          }
        }
        if (r.floored) this.floored++;
        // A cell held by a floor or the limit stores the state its primitives give.
        const back = r.floored ? primToCons(r, gamma) : s;
        this.store(i, j, back, r.e);
      }
    this.t += dt;
  }

  /** Run to time t (landing on it exactly). */
  run(t: number, maxSteps = 1e6) {
    for (let n = 0; n < maxSteps && this.t < t - 1e-14; n++) this.step(Math.min(this.timestep(), t - this.t));
  }

  /** Totals of D, S and tau. */
  totals(): number[] {
    const out = [0, 0, 0, 0, 0];
    for (let k = 0; k < this.U.length; k += 6) for (let m = 0; m < 5; m++) out[m] += this.U[k + m];
    return out.map((x) => x * this.c.dx ** this.dims);
  }
}
