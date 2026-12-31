// The air's vertical motion where it is not in hydrostatic balance (AirSpec.vertical; docs/numerics.md section 33), on
// the CPU: the reference for src/sphere/air/rise*.wgsl. The layers keep their mass, which is the pressure that the air's weight
// alone would give (Laprise 1992), and each surface between two of them gets a speed up, w, and a potential of its own. That potential
// is kept as zeta, its departure from the one that hydrostatic balance gives. A layer that is thicker than in balance has less than the
// balanced pressure, and what differs across a surface speeds it up:
//   D phi / Dt = g w,   D w / Dt = g dp' / dpi.
// Sound crosses a layer in less than a step, so each column is solved implicitly for w. With zeta = 0 the push on
// the layers is the hydrostatic one to the bit.
import type { GlobeGrid } from '../sphere/grid';
import type { AirSpec } from '../sphere/air';
import { dropsWeight } from '../sphere/drops';
import type { GlobeWeights } from '../sphere/fit';

/** How much of the column's new pressure moves it, over the old one's: a half neither damps nor feeds its waves. */
export const RISE_NEW = 0.6;
/** Gravity in code units: how fast a potential grows at a speed of 1. */
export const riseGravity = (air: AirSpec): number => (air.gravity * 86400) / air.speed;

/** (1 + x)^a - 1. */
const grow = (x: number, a: number) => Math.expm1(a * Math.log1p(x));

/**
 * The share of a layer's upper surface in what zeta adds to the layer's potential, for Pi `e` over it, `e1` under it and `mid` in it. It is a
 * half in thin layers. In the top one, the thickest, only this share makes the push along the layer give back what the push on its
 * surfaces takes: with another, air at rest gains energy without end.
 */
const upper = (e: number, e1: number, mid: number, kappa: number) => ((kappa / (1 - kappa)) * mid * (1 - (mid / e1) ** (1 / kappa - 1))) / (e1 - e);

export class Rise {
  /** At the top surface of each layer: the speed up; zeta; the acceleration g dp'/dpi, less g; and the potential, less the standard column's. */
  w: Float64Array;
  zeta: Float64Array;
  private a: Float64Array;
  private phi: Float64Array;
  /** Each layer's dp'/dpi. */
  readonly lean: Float64Array;
  private old: Float64Array;
  private readonly g: number;
  constructor(readonly grid: GlobeGrid, readonly air: AirSpec, private weights: GlobeWeights) {
    const n = grid.cells * air.layers;
    this.w = new Float64Array(n);
    this.zeta = new Float64Array(n);
    this.a = new Float64Array(n);
    this.phi = new Float64Array(n);
    this.lean = new Float64Array(n);
    this.old = new Float64Array(n);
    this.g = riseGravity(air);
  }

  /** What zeta adds to the layers' potential and Pi, given their mass and heat; `surface` is each layer's top in balance, less the standard column's. */
  stand(m: ArrayLike<number>, stride: number, h: ArrayLike<number>, zeta: ArrayLike<number>, phi: Float64Array, pi: Float64Array, surface: ArrayLike<number>) {
    const { grid: G, air: A, a, lean } = this;
    const N = G.cells;
    const K = A.layers;
    const gamma = 1 / (1 - A.kappa);
    for (let c = 0; c < N; c++) {
      let [p, e, above, dAbove] = [0, 0, 0, 0];
      for (let k = 0; k < K; k++) {
        const q = N * k + c;
        const d = m[stride * q];
        const e1 = (p + d) ** A.kappa;
        const mid = ((p + d) * e1 - p * e) / ((A.kappa + 1) * d);
        const low = k < K - 1 ? zeta[q + N] : 0;
        const x = (zeta[q] - low) / (h[q] * (e1 - e));
        const more = mid ** (1 / A.kappa) * grow(x, -gamma);
        a[q] = (more - above) / (0.5 * (dAbove + d));
        phi[q] += low + upper(e, e1, mid, A.kappa) * (zeta[q] - low);
        pi[q] += mid * grow(x, -A.kappa * gamma);
        this.phi[q] = surface[q] + zeta[q];
        above = more;
        dAbove = d;
        p += d;
        e = e1;
      }
      for (let k = 0; k < K; k++) lean[N * k + c] = 0.5 * (a[N * k + c] + a[N * Math.min(k + 1, K - 1) + c]);
    }
  }

  /** The wind carries w and the surfaces' potential: `flux` is each layer's mass flux through its sides. Leaves both in w and phi. */
  carry(u: ArrayLike<number>, flux: Float64Array[], dt: number) {
    const { grid: G, air: A, w, phi, g } = this;
    const { grad, face } = this.weights;
    const N = G.cells;
    this.old.set(this.zeta);
    const ws = new Float64Array(6 * N);
    const ps = new Float64Array(6 * N);
    const [nextW, nextP] = [new Float64Array(w.length), new Float64Array(w.length)];
    const [x, y] = [new Float64Array(6), new Float64Array(6)];
    for (let k = 0; k < A.layers; k++) {
      const off = N * k;
      const up = k > 0 ? off - N : off;
      for (let c = 0; c < N; c++) {
        const q = off + c;
        const m = u[4 * q] + u[4 * (up + c)];
        const v = [1, 2, 3].map((i) => (u[4 * q + i] + u[4 * (up + c) + i]) / m);
        let [lo, hi, top, low, wAlong, pAlong] = [0, 0, 0, 0, 0, 0];
        x.fill(0);
        y.fill(0);
        for (let j = 0; j < 6; j++) {
          const b = G.nbr[6 * c + j];
          if (b < 0) continue;
          const dw = w[off + b] - w[q];
          const dp = phi[off + b] - phi[q];
          lo = Math.min(lo, dw);
          hi = Math.max(hi, dw);
          for (let e = 0; e < 6; e++) {
            x[e] += face[36 * c + 6 * e + j] * dw;
            y[e] += face[36 * c + 6 * e + j] * dp;
          }
          let along = 0;
          for (let i = 0; i < 3; i++) along += grad[18 * c + 3 * j + i] * v[i];
          wAlong += along * dw;
          pAlong += along * dp;
        }
        for (let e = 0; e < 6; e++) {
          top = Math.max(top, x[e]);
          low = Math.min(low, x[e]);
        }
        let l = 1;
        if (top > hi) l = hi / top;
        if (low < lo) l = Math.min(l, lo / low);
        const half = (-0.5 * dt) / A.radius;
        for (let e = 0; e < 6; e++) {
          const s = Math.min(hi, Math.max(lo, l * (x[e] + half * wAlong)));
          ws[6 * c + e] = w[q] + s;
          // (The surface rises too in that half step, there at another speed than in the cell's middle.)
          ps[6 * c + e] = phi[q] + y[e] + half * pAlong + 0.5 * dt * g * s;
        }
      }
      for (let c = 0; c < N; c++) {
        const q = off + c;
        // Half of what each of the two layers takes through a side, from the side it comes from.
        let [sm, sw, sp] = [0, 0, 0];
        for (const layer of k > 0 ? [k - 1, k] : [k]) for (let j = 0; j < 6; j++) {
          const e = G.cellEdge[6 * c + j];
          if (e < 0) continue;
          const out = G.edgeCell[2 * e] === c;
          const F = (out ? 0.5 : -0.5) * flux[layer][e];
          let o = 6 * c + j;
          if (F < 0) {
            const b = G.edgeCell[2 * e + (out ? 1 : 0)];
            let kb = 0;
            while (G.cellEdge[6 * b + kb] !== e) kb++;
            o = 6 * b + kb;
          }
          sm += F;
          sw += F * (ws[o] - w[q]);
          sp += F * (ps[o] - phi[q]);
        }
        const r = -dt / (G.area[c] * A.radius);
        const m = 0.5 * (u[4 * q] + (k > 0 ? u[4 * (up + c)] : 0));
        const after = Math.max(m + r * sm, 0.05 * m);
        nextW[q] = w[q] + (r * sw) / after;
        nextP[q] = phi[q] + (r * sp) / after;
      }
    }
    w.set(nextW);
    phi.set(nextP);
  }

  /** The columns' w and zeta a step on, from the layers' new mass and heat and their tops in balance, and what clouds and rain weigh on each surface (`old`: the masses that carry them). */
  solve(u: ArrayLike<number>, h: ArrayLike<number>, surface: ArrayLike<number>, dt: number, drops?: ArrayLike<number>, old: ArrayLike<number> = u) {
    const { grid: G, air: A, w, zeta, phi, a, g } = this;
    const N = G.cells;
    const K = A.layers;
    const gamma = 1 / (1 - A.kappa);
    const t = dt * g;
    const up = new Float64Array(K); // the elimination's coefficients
    const v = new Float64Array(K);
    for (let c = 0; c < N; c++) {
      let [p, e, P0, S0, d0] = [0, 0, 0, 0, 0];
      // Each surface's zeta were nothing to act on it but the carried speed.
      const z = (k: number) => (k < K ? phi[N * k + c] + t * w[N * k + c] - surface[N * k + c] : 0);
      for (let k = 0; k < K; k++) {
        const q = N * k + c;
        const d = u[4 * q];
        const e1 = (p + d) ** A.kappa;
        const mid = ((p + d) * e1 - p * e) / ((A.kappa + 1) * d);
        const thick = h[q] * (e1 - e);
        const x = Math.max((z(k) - z(k + 1)) / thick, -0.8);
        const full = mid ** (1 / A.kappa) * (1 + x) ** -gamma;
        const P = mid ** (1 / A.kappa) * grow(x, -gamma);
        const S = (-gamma * full * t * RISE_NEW) / (thick * (1 + x)); // dP for a change of w across the layer
        // w - w* = r [ (P + S (w_k - w_k+1)) - (P0 + S0 (w_k-1 - w_k)) ] + the old pressure's part, for w as a change
        const r = t / (0.5 * (d0 + d));
        const f = r * RISE_NEW * (P - P0) + (1 - RISE_NEW) * t * a[q] - (drops ? t * dropsWeight(old, drops, q, k ? N : 0) : 0);
        const lower = r * RISE_NEW * S0; // times w_k-1
        const upper = r * RISE_NEW * S; // times w_k+1
        const own = 1 - r * RISE_NEW * (S + S0);
        const den = own - lower * (k > 0 ? up[k - 1] : 0);
        up[k] = upper / den;
        v[k] = (f - lower * (k > 0 ? v[k - 1] : 0)) / den;
        [p, e, P0, S0, d0] = [p + d, e1, P, S, d];
      }
      for (let k = K - 1; k >= 0; k--) {
        const q = N * k + c;
        const dw = v[k] - up[k] * (k < K - 1 ? v[k + 1] : 0);
        v[k] = dw;
        zeta[q] = phi[q] + t * (w[q] + RISE_NEW * dw) - surface[q];
        w[q] += dw;
      }
    }
  }

  /** zeta between the step's start and its end. */
  between(share: number): Float64Array {
    return this.zeta.map((z, q) => this.old[q] + share * (z - this.old[q]));
  }

  /** One column's w and zeta on surfaces that lie `shift` lower (in pressure), by cubics held between the two values around each. */
  handOver(c: number, d: ArrayLike<number>, shift: ArrayLike<number>) {
    const N = this.grid.cells;
    const K = this.air.layers;
    for (const x of [this.w, this.zeta]) {
      const v = Array.from({ length: K + 1 }, (_, k) => (k < K ? x[N * k + c] : 0));
      for (let i = 1; i < K; i++) x[N * i + c] = between(v, d, i, shift[i], K);
    }
  }
}

/** The value `s` below point i of those `d` apart. */
function between(v: ArrayLike<number>, d: ArrayLike<number>, i: number, s: number, K: number): number {
  if (s === 0) return v[i];
  const j = s > 0 ? i : i - 1; // between points j and j + 1
  const y = s > 0 ? s : s + d[j]; // below point j
  const [l, r] = [v[j], v[j + 1]];
  const line = l + ((r - l) * y) / d[j];
  if (j < 1 || j > K - 2) return line;
  const [x0, x2, x3] = [-d[j - 1], d[j], d[j] + d[j + 1]];
  const cubic =
    (v[j - 1] * y * (y - x2) * (y - x3)) / (x0 * (x0 - x2) * (x0 - x3)) +
    (l * (y - x0) * (y - x2) * (y - x3)) / (-x0 * x2 * x3) +
    (r * (y - x0) * y * (y - x3)) / ((x2 - x0) * x2 * (x2 - x3)) +
    (v[j + 2] * (y - x0) * y * (y - x2)) / ((x3 - x0) * x3 * (x3 - x2));
  return Math.min(Math.max(l, r), Math.max(Math.min(l, r), cubic));
}
