// Light particles of a setup (ClusterPart, setup/spec.ts): a Plummer sphere or a uniform ball of
// them, drawn from a seeded generator so a document gives the same particles every time.
//
// A Plummer sphere of mass M and scale radius a has the cumulative mass M(r) = M r^3 / (r^2 + a^2)^(3/2),
// so a radius is drawn as r = a / sqrt(X^(-2/3) - 1) for X uniform in (0, 1), cut at ten scale
// radii (98.5% of the mass). Its equilibrium velocities ('virial'), after Aarseth, Henon &
// Wielen (1974, A&A 37, 183; the reference from memory, not found in OpenAlex): the speed is q
// times the escape speed sqrt(2 G M / sqrt(r^2 + a^2)), with q drawn from
// g(q) = q^2 (1 - q^2)^(7/2) by rejection, in a random direction.
import type { ParticleData } from '../../particles/particles';
import type { ClusterPart } from '../spec';

/** A small, fast, seeded generator (mulberry32): the same numbers for the same seed everywhere. */
export function seeded(seed: number): () => number {
  let a = seed >>> 0 || 1;
  return () => {
    a = (a + 0x6d2b79f5) >>> 0;
    let t = a;
    t = Math.imul(t ^ (t >>> 15), t | 1);
    t ^= t + Math.imul(t ^ (t >>> 7), t | 61);
    return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
  };
}

/** A unit vector in a random direction (in the plane z = 0 in 2D). */
function direction(rnd: () => number, ndim: 2 | 3): [number, number, number] {
  if (ndim === 2) {
    const a = 2 * Math.PI * rnd();
    return [Math.cos(a), Math.sin(a), 0];
  }
  const z = 2 * rnd() - 1;
  const a = 2 * Math.PI * rnd();
  const s = Math.sqrt(1 - z * z);
  return [s * Math.cos(a), s * Math.sin(a), z];
}

/** The cluster's particles: positions relative to the box center. */
export function buildCluster(part: ClusterPart, ctx: { G: number; ndim: 1 | 2 | 3 }): ParticleData {
  const ndim = ctx.ndim === 2 ? 2 : 3;
  const n = Math.max(0, Math.round(part.count));
  const rnd = seeded(part.seed ?? 1);
  const pos = new Float32Array(3 * n);
  const vel = new Float32Array(3 * n);
  const a = part.radius;
  const M = part.mass ?? 0;
  const c = part.pos ?? [0, 0, 0];
  const v0 = part.vel ?? [0, 0, 0];
  const plummer = (part.profile ?? 'plummer') === 'plummer';
  const virial = plummer && part.velocities === 'virial' && ndim === 3 && M > 0;
  for (let i = 0; i < n; i++) {
    let r: number;
    if (plummer) {
      do {
        const x = Math.max(rnd(), 1e-12);
        r = a / Math.sqrt(Math.pow(x, -2 / 3) - 1);
      } while (!(r < 10 * a));
    } else {
      r = a * Math.pow(rnd(), 1 / ndim);
    }
    const d = direction(rnd, ndim);
    for (let k = 0; k < 3; k++) pos[3 * i + k] = c[k] + r * d[k];
    let v: [number, number, number] = [0, 0, 0];
    if (virial) {
      let q: number;
      let g: number;
      do {
        q = rnd();
        g = 0.1 * rnd();
      } while (g > q * q * Math.pow(1 - q * q, 3.5));
      const ve = Math.sqrt((2 * ctx.G * M) / Math.sqrt(r * r + a * a));
      const u = direction(rnd, 3);
      v = [q * ve * u[0], q * ve * u[1], q * ve * u[2]];
    }
    for (let k = 0; k < 3; k++) vel[3 * i + k] = v0[k] + v[k];
  }
  // (The pull of the cluster itself takes G times its mass: the mass stored is the mass, as the gas's density is.)
  return { pos, vel, mass: n > 0 ? M / n : 0 };
}

/** Every cluster of a setup, one after another. */
export function buildClusters(parts: ClusterPart[], ctx: { G: number; ndim: 1 | 2 | 3 }): ParticleData {
  const all = parts.map((p) => buildCluster(p, ctx));
  const n = all.reduce((s, d) => s + d.pos.length / 3, 0);
  const pos = new Float32Array(3 * n);
  const vel = new Float32Array(3 * n);
  const mass = new Float32Array(n);
  let o = 0;
  for (const d of all) {
    const m = d.pos.length / 3;
    pos.set(d.pos, 3 * o);
    vel.set(d.vel!, 3 * o);
    mass.fill(typeof d.mass === 'number' ? d.mass : 0, o, o + m);
    if (typeof d.mass !== 'number') mass.set(d.mass, o);
    o += m;
  }
  return { pos, vel, mass };
}
