// A stored metric for the gas (plans/evolving-metric.md stage 4; gr/metric.wgsl): the lapse, the
// shift and the spatial metric at the cell centers of the uniform grid, as their departures
// from flat space, in three textures every pass of the run reads. Filled once here from a
// function of position; stage 5 fills them from the evolved fields instead.
import { GR_RATE_BINDING, GR_STORED_BINDING } from '../gpu/shaders';
import { readTexture, setSharedBinding, tex3d, writeTexture } from '../gpu/device';
import { ksRadius, type BlackHole, type V3 } from '../reference/gr_metric';
export { storedPrim } from './stored_prim';

/** A metric at a point: alpha - 1, beta^i, and gamma_ij - delta_ij as (xx, xy, xz, yy, yz, zz). */
export interface StoredMetric {
  alpha1: number;
  beta: readonly [number, number, number];
  gamma: readonly [number, number, number, number, number, number];
}
/** The metric at a place given from the metric's center (SimConfig.metric.pos). */
export type MetricField = (x: number, y: number, z: number) => StoredMetric;

/** Kerr-Schild (gr/metric.wgsl's closed form), as a stored metric: section 31's runs again. */
export function kerrSchildStored(bh: BlackHole, rMin: number): MetricField {
  return (x, y, z) => {
    // (As the shader's gr_hl: the radius is held at its least, well inside the excised sphere.)
    const a = bh.spin;
    const r = Math.max(ksRadius(bh, [x, y, z]), rMin);
    const ra = r * r + a * a;
    const h2 = (2 * bh.mass * r * r * r) / (r * r * r * r + a * a * z * z);
    let l: V3 = [(r * x + a * y) / ra, (r * y - a * x) / ra, z / r];
    const n = Math.hypot(l[0], l[1], l[2]) || 1;
    l = [l[0] / n, l[1] / n, l[2] / n];
    const s = Math.sqrt(1 + h2);
    return {
      alpha1: -h2 / (s * (s + 1)),
      beta: [(h2 * l[0]) / (1 + h2), (h2 * l[1]) / (1 + h2), (h2 * l[2]) / (1 + h2)],
      gamma: [h2 * l[0] * l[0], h2 * l[0] * l[1], h2 * l[0] * l[2], h2 * l[1] * l[1], h2 * l[1] * l[2], h2 * l[2] * l[2]],
    };
  };
}

/** A conformally flat metric with no shift: gamma_ij = psi^4 delta_ij (a star in isotropic coordinates). */
export function conformallyFlat(alpha: number, psi: number): StoredMetric {
  const g = psi ** 4 - 1;
  return { alpha1: alpha - 1, beta: [0, 0, 0], gamma: [g, 0, 0, g, 0, g] };
}

const sym = (g: StoredMetric['gamma'], v: V3): V3 => [
  (1 + g[0]) * v[0] + g[1] * v[1] + g[2] * v[2],
  g[1] * v[0] + (1 + g[3]) * v[1] + g[4] * v[2],
  g[2] * v[0] + g[4] * v[1] + (1 + g[5]) * v[2],
];
/** sqrt(gamma). */
export function rootGamma(m: StoredMetric): number {
  const [a, b, c, d, e, f] = m.gamma;
  const A = 1 + a, D = 1 + d, F = 1 + f;
  return Math.sqrt(A * (D * F - e * e) - b * (b * F - e * c) + c * (b * e - D * c));
}

/**
 * The state the shaders keep on a stored metric (hydro/sr.wgsl sr_state), of the gas (rho, v, p)
 * whose velocity v is the normal observers': sqrt(-g) times (rho u^t, T^t_i, -T^t_t - rho u^t).
 * Throws where v is not below light.
 */
export function storedCons(rho: number, v: V3, p: number, m: StoredMetric, gamma: number): { D: number; S: V3; E: number } {
  const vl = sym(m.gamma, v);
  const v2 = v[0] * vl[0] + v[1] * vl[1] + v[2] * vl[2];
  if (!(v2 < 1)) throw new Error(`General relativity: gas moves at ${Math.sqrt(v2).toPrecision(4)} to the observers of the slicing, not below the speed of light`);
  const W = 1 / Math.sqrt(1 - v2);
  const u: V3 = [W * v[0], W * v[1], W * v[2]];
  const ul = sym(m.gamma, u);
  const u2 = u[0] * ul[0] + u[1] * ul[1] + u[2] * ul[2];
  const alpha = 1 + m.alpha1;
  const sg = alpha * rootGamma(m);
  const ut = W / alpha;
  const bu = m.beta[0] * ul[0] + m.beta[1] * ul[1] + m.beta[2] * ul[2];
  const en = alpha * W - bu;
  const en1 = (alpha * u2) / (W + 1) + m.alpha1 - bu;
  const e = p / (gamma - 1);
  const D = rho * ut;
  return { D: sg * D, S: [sg * (rho + e + p) * ut * ul[0], sg * (rho + e + p) * ut * ul[1], sg * (rho + e + p) * ut * ul[2]], E: sg * (D * en1 + (e + p) * ut * en - p) };
}

/** Each cell's metric from the three textures' numbers, cell o at 4 * o of each. */
export function storedCells(t0: Float32Array, t1: Float32Array, t2: Float32Array): (o: number) => StoredMetric {
  return (o) => ({
    alpha1: t0[4 * o],
    beta: [t0[4 * o + 1], t0[4 * o + 2], t0[4 * o + 3]],
    gamma: [t1[4 * o], t2[4 * o], t2[4 * o + 1], t1[4 * o + 1], t2[4 * o + 2], t1[4 * o + 2]],
  });
}

/** The textures of a run's stored metric, shared with every pass that reads the slot. */
export class StoredMetricTextures {
  private tex: GPUTexture[];
  /** With `evolving`: how fast each stored field changes (the same three layouts), zero until a metric that evolves writes them (gr/coupled.ts). */
  private rate: GPUTexture[] = [];
  /**
   * `field` at the centers of the nx * ny * nz cells of size dx whose lower corner is `lo`
   * from the metric's center.
   */
  constructor(private device: GPUDevice, field: MetricField, dims: [number, number, number], dx: number, lo: readonly [number, number, number], evolving = false) {
    const [nx, ny, nz] = dims;
    const data = [0, 1, 2].map(() => new Float32Array(4 * nx * ny * nz));
    let o = 0;
    for (let k = 0; k < nz; k++)
      for (let j = 0; j < ny; j++)
        for (let i = 0; i < nx; i++, o += 4) {
          const m = field((i + 0.5) * dx + lo[0], ny === 1 ? 0 : (j + 0.5) * dx + lo[1], nz === 1 ? 0 : (k + 0.5) * dx + lo[2]);
          data[0][o] = m.alpha1;
          data[0][o + 1] = m.beta[0];
          data[0][o + 2] = m.beta[1];
          data[0][o + 3] = m.beta[2];
          data[1][o] = m.gamma[0];
          data[1][o + 1] = m.gamma[3];
          data[1][o + 2] = m.gamma[5];
          data[2][o] = m.gamma[1];
          data[2][o + 1] = m.gamma[2];
          data[2][o + 2] = m.gamma[4];
        }
    this.tex = data.map((d, q) => {
      const t = tex3d(device, nx, 'rgba32float', `stored metric ${q}`, nz, ny);
      writeTexture(device, t, nx, 4, d, nz, ny);
      return t;
    });
    if (evolving) {
      this.rate = [0, 1, 2].map((q) => {
        const t = tex3d(device, nx, 'rgba32float', `stored metric rate ${q}`, nz, ny);
        writeTexture(device, t, nx, 4, new Float32Array(4 * nx * ny * nz), nz, ny);
        return t;
      });
    }
    this.share();
  }
  /**
   * For refined blocks (amr/amr_sim.ts): textures of the state's atlas, which a metric on
   * blocks fills (gr/coupled.ts), and nothing in them until it does.
   */
  static blank(device: GPUDevice, size: [number, number, number]): StoredMetricTextures {
    const m = Object.create(StoredMetricTextures.prototype) as StoredMetricTextures;
    m.device = device;
    const make = (label: string) => tex3d(device, size[0], 'rgba32float', label, size[2], size[1]);
    m.tex = [0, 1, 2].map((q) => make(`stored metric ${q} (blocks)`));
    m.rate = [0, 1, 2].map((q) => make(`stored metric rate ${q} (blocks)`));
    m.share();
    return m;
  }
  /** The metric of each cell as the textures hold it now (a uniform grid's; cell o of nx * ny * nz). */
  async read(dims: [number, number, number]): Promise<(o: number) => StoredMetric> {
    const [nx, ny, nz] = dims;
    const [t0, t1, t2] = await Promise.all(this.tex.map((t) => readTexture(this.device, t, nx, 4, nz, ny)));
    return storedCells(t0, t1, t2);
  }
  /** The fields' three textures (alpha - 1 and beta; gamma's diagonal; the rest of gamma), to read. */
  get fields(): readonly GPUTexture[] {
    return this.tex;
  }
  /** The six textures a metric that evolves writes: the fields' three, their rates' three. */
  get targets(): readonly GPUTexture[] {
    return (this.all ??= [...this.tex, ...this.rate]);
  }
  private all?: GPUTexture[];
  /** Make these the textures the passes built from now on bind. */
  share() {
    this.tex.forEach((t, q) => setSharedBinding(this.device, GR_STORED_BINDING + q, t.createView()));
    this.rate.forEach((t, q) => setSharedBinding(this.device, GR_RATE_BINDING + q, t.createView()));
  }
  destroy() {
    for (const t of [...this.tex, ...this.rate]) t.destroy();
  }
}
