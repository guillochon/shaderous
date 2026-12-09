// Where the members of a group of sinks or sources go (the sink and source tools' Count,
// Spread and Random; docs/numerics.md section 27): offsets from the click point, in units of
// the spread (the radius of the circle, or ball, the group is placed in), along the box's axes.

/** A seeded generator (mulberry32): the same seed gives the same numbers in [0, 1). */
export function seeded(seed: number): () => number {
  let a = seed >>> 0;
  return () => {
    a = (a + 0x6d2b79f5) >>> 0;
    let t = a;
    t = Math.imul(t ^ (t >>> 15), t | 1);
    t ^= t + Math.imul(t ^ (t >>> 7), t | 61);
    return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
  };
}

/** The lattice points of spacing h and phase (0: one on the center; 0.5: centered between them) within radius 1. */
function lattice(h: number, phase: number, ndim: number): number[][] {
  const out: number[][] = [];
  const k = Math.ceil(1 / h) + 1;
  const r2 = 1 + 1e-9;
  const axis = (i: number) => (i + phase) * h;
  for (let i = -k; i <= k; i++) {
    const x = axis(i);
    if (x * x > r2) continue;
    for (let j = ndim > 1 ? -k : 0; j <= (ndim > 1 ? k : 0); j++) {
      const y = ndim > 1 ? axis(j) : 0;
      if (x * x + y * y > r2) continue;
      for (let l = ndim > 2 ? -k : 0; l <= (ndim > 2 ? k : 0); l++) {
        const z = ndim > 2 ? axis(l) : 0;
        if (x * x + y * y + z * z <= r2) out.push([x, y, z]);
      }
    }
  }
  return out;
}

/**
 * The regular layout: a square (2D) or cubic (3D) lattice centered on the click, clipped to the
 * circle, with the spacing found by bisection so that exactly `count` points fall inside it (of
 * the lattice with a point on the center, or the one centered between points, whichever does).
 * Where neither can, the fewest points at or above `count`, less those farthest out. 1D:
 * `count` points evenly across the span.
 */
const regulars = new Map<string, number[][]>();
function regular(count: number, ndim: number): number[][] {
  const k = `${count} ${ndim}`;
  let pts = regulars.get(k);
  if (!pts) regulars.set(k, (pts = regularOf(count, ndim)));
  return pts.map((p) => [...p]);
}
function regularOf(count: number, ndim: number): number[][] {
  if (ndim === 1) return Array.from({ length: count }, (_, i) => [count === 1 ? 0 : -1 + (2 * (i + 0.5)) / count, 0, 0]);
  let best: number[][] | null = null;
  for (const phase of [0, 0.5]) {
    // The count falls as the spacing grows: find where it drops below `count`.
    // About count points at the spacing that shares the volume among them: a third of it has many.
    let lo = groupSpacing(count, 1, ndim) / 3;
    let hi = 4; // at most one
    if (lattice(lo, phase, ndim).length < count) continue;
    if (lattice(hi, phase, ndim).length >= count) lo = hi;
    else {
      for (let it = 0; it < 60; it++) {
        const mid = 0.5 * (lo + hi);
        if (lattice(mid, phase, ndim).length >= count) lo = mid;
        else hi = mid;
      }
    }
    const pts = lattice(lo, phase, ndim);
    if (!best || pts.length < best.length) best = pts;
    if (pts.length === count) break;
  }
  const pts = best ?? [[0, 0, 0]];
  // The farthest out go first; ties keep the lattice's order, so the layout is the same every time.
  const r = (p: number[]) => p[0] * p[0] + p[1] * p[1] + p[2] * p[2];
  return pts
    .map((p, i) => ({ p, i }))
    .sort((a, b) => r(a.p) - r(b.p) || a.i - b.i)
    .slice(0, count)
    .map((q) => q.p);
}

/** `count` points drawn uniformly in the disk (2D), ball (3D) or span (1D) of radius 1. */
function scattered(count: number, ndim: number, seed: number): number[][] {
  const rand = seeded(seed);
  const out: number[][] = [];
  while (out.length < count) {
    const p = [0, 1, 2].map((a) => (a < ndim ? 2 * rand() - 1 : 0));
    if (p[0] * p[0] + p[1] * p[1] + p[2] * p[2] <= 1) out.push(p);
  }
  return out;
}

/**
 * The offsets of a group's `count` members from its center, in units of its spread: on the
 * regular lattice, or (`random`) drawn from `seed`. A count of 1 is the center alone.
 */
export function groupLayout(count: number, ndim: number, random: boolean, seed = 1): number[][] {
  const n = Math.max(1, Math.floor(count));
  if (n === 1) return [[0, 0, 0]];
  return random ? scattered(n, ndim, seed) : regular(n, ndim);
}

/** Roughly the mean spacing of `count` members spread over radius `spread` in `ndim` dimensions. */
export function groupSpacing(count: number, spread: number, ndim: number): number {
  const volume = ndim === 1 ? 2 : ndim === 2 ? Math.PI : (4 / 3) * Math.PI;
  return spread * (volume / Math.max(1, count)) ** (1 / ndim);
}
