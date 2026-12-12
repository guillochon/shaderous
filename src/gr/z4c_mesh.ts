// The mesh of an evolving metric on refined blocks (plans/evolving-metric.md stage 3;
// gr/z4c_blocks.ts, gr/z4c_blocks.wgsl): a tree of blocks of 16^3 cells over a grid of root
// blocks, built from a rule that says which blocks to split, and kept balanced: blocks that
// touch at a face, an edge or a corner differ by at most one level. No GPU here.
//
// It is the metric's own for now. The gas's tree (amr/tree.ts) balances across faces only and
// carries much that the metric does not need; stage 5 gives the gas's leaves to the metric in
// this form (leaves and the tree's table are all the shaders read).

/** The cells along a block's side, unless a run says (BlocksConfig.block). */
export const BLOCK = 16;

export interface Leaf {
  level: number;
  /** Block coordinates on its level. */
  x: number;
  y: number;
  z: number;
}

export interface MetricMesh {
  root: [number, number, number];
  maxLevel: number;
  /** In slot order: the finest level first. */
  leaves: Leaf[];
  /** An entry a root block, then eight a split block: below zero the leaf of slot -1 - entry, else a split block's number (gr/z4c_blocks.wgsl). */
  nodes: Int32Array;
}

export type Wants = (level: number, x: number, y: number, z: number) => boolean;

const key = (level: number, x: number, y: number, z: number) => `${level},${x},${y},${z}`;

/**
 * The balanced tree that splits every block `wants` asks for, down to maxLevel. `periodic` says
 * which axes wrap (their far sides then touch).
 */
export function buildMesh(root: [number, number, number], maxLevel: number, wants: Wants, periodic: [boolean, boolean, boolean] = [false, false, false]): MetricMesh {
  const split = new Set<string>();
  const grow = (level: number, x: number, y: number, z: number) => {
    if (level >= maxLevel || !wants(level, x, y, z)) return;
    split.add(key(level, x, y, z));
    for (let c = 0; c < 8; c++) grow(level + 1, 2 * x + (c & 1), 2 * y + ((c >> 1) & 1), 2 * z + (c >> 2));
  };
  for (let z = 0; z < root[2]; z++) for (let y = 0; y < root[1]; y++) for (let x = 0; x < root[0]; x++) grow(0, x, y, z);

  /** The leaf over block (x, y, z) of `level`. */
  const covering = (level: number, x: number, y: number, z: number): Leaf => {
    for (let l = 0; l < level; l++) {
      const s = level - l;
      if (!split.has(key(l, x >> s, y >> s, z >> s))) return { level: l, x: x >> s, y: y >> s, z: z >> s };
    }
    return { level, x, y, z };
  };
  const leaves = (): Leaf[] => {
    const out: Leaf[] = [];
    const walk = (level: number, x: number, y: number, z: number) => {
      if (!split.has(key(level, x, y, z))) {
        out.push({ level, x, y, z });
        return;
      }
      for (let c = 0; c < 8; c++) walk(level + 1, 2 * x + (c & 1), 2 * y + ((c >> 1) & 1), 2 * z + (c >> 2));
    };
    for (let z = 0; z < root[2]; z++) for (let y = 0; y < root[1]; y++) for (let x = 0; x < root[0]; x++) walk(0, x, y, z);
    return out;
  };

  // Balance: a leaf two or more levels coarser than a block that touches it is split, until none is.
  for (let changed = true; changed; ) {
    changed = false;
    for (const leaf of leaves()) {
      if (leaf.level < 2) continue;
      const n = [root[0] << leaf.level, root[1] << leaf.level, root[2] << leaf.level];
      for (let o = 0; o < 27; o++) {
        if (o === 13) continue;
        const q = [leaf.x + (o % 3) - 1, leaf.y + (Math.floor(o / 3) % 3) - 1, leaf.z + Math.floor(o / 9) - 1];
        let inside = true;
        for (let a = 0; a < 3; a++) {
          if (periodic[a]) q[a] = ((q[a] % n[a]) + n[a]) % n[a];
          else if (q[a] < 0 || q[a] >= n[a]) inside = false;
        }
        if (!inside) continue;
        const c = covering(leaf.level, q[0], q[1], q[2]);
        if (c.level < leaf.level - 1 && !split.has(key(c.level, c.x, c.y, c.z))) {
          split.add(key(c.level, c.x, c.y, c.z));
          changed = true;
        }
      }
    }
  }

  // Finest first: the leaves of one level are then slots in a row, and a pass over one level's
  // leaves (the metric's per-block timesteps, gr/z4c_blocks.ts) covers few others.
  const list = leaves().map((l, i) => ({ l, i })).sort((a, b) => b.l.level - a.l.level || a.i - b.i).map((v) => v.l);
  const slot = new Map<string, number>();
  list.forEach((l, s) => slot.set(key(l.level, l.x, l.y, l.z), s));
  const number = new Map<string, number>();
  for (const k of split) number.set(k, number.size);
  const roots = root[0] * root[1] * root[2];
  const nodes = new Int32Array(roots + 8 * split.size);
  const entry = (level: number, x: number, y: number, z: number) => {
    const k = key(level, x, y, z);
    return split.has(k) ? number.get(k)! : -1 - slot.get(k)!;
  };
  for (let z = 0; z < root[2]; z++) for (let y = 0; y < root[1]; y++) for (let x = 0; x < root[0]; x++) nodes[(z * root[1] + y) * root[0] + x] = entry(0, x, y, z);
  for (const [k, n] of number) {
    const [level, x, y, z] = k.split(',').map(Number);
    for (let c = 0; c < 8; c++) nodes[roots + 8 * n + c] = entry(level + 1, 2 * x + (c & 1), 2 * y + ((c >> 1) & 1), 2 * z + (c >> 2));
  }
  return { root, maxLevel, leaves: list, nodes };
}

/**
 * The rule for black holes: around each point, nested cubes, the cube of level l + 1 reaching
 * `reach` cells of level l + 1 from the point along each axis (so a hole's surroundings are
 * resolved alike at every level). dx0 is the root level's cell, origin the box's low corner.
 */
export function nestedCubes(points: readonly (readonly [number, number, number])[], reach: number, dx0: number, origin: readonly [number, number, number], block = BLOCK): Wants {
  return (level, x, y, z) => {
    const size = block * dx0 / 2 ** level;
    const half = reach * dx0 / 2 ** (level + 1);
    const lo = [origin[0] + x * size, origin[1] + y * size, origin[2] + z * size];
    return points.some((p) => [0, 1, 2].every((a) => p[a] + half > lo[a] && p[a] - half < lo[a] + size));
  };
}

/** The rule for a wave zone: cells of dx0 / 2^level or finer everywhere within `radius` of `center`. */
export function ball(center: readonly [number, number, number], radius: number, level: number, dx0: number, origin: readonly [number, number, number], block = BLOCK): Wants {
  return (l, x, y, z) => {
    if (l >= level) return false;
    const size = block * dx0 / 2 ** l;
    const b = [x, y, z];
    let d2 = 0;
    for (let a = 0; a < 3; a++) {
      const lo = origin[a] + b[a] * size;
      const d = Math.max(lo - center[a], 0, center[a] - lo - size);
      d2 += d * d;
    }
    return d2 < radius * radius;
  };
}

/** A block is split if any of the rules asks. */
export function anyOf(...rules: Wants[]): Wants {
  return (level, x, y, z) => rules.some((r) => r(level, x, y, z));
}

/** Whether two meshes have the same leaves in the same slots. */
export function sameMesh(a: MetricMesh, b: MetricMesh): boolean {
  return a.leaves.length === b.leaves.length && a.leaves.every((l, s) => l.level === b.leaves[s].level && l.x === b.leaves[s].x && l.y === b.leaves[s].y && l.z === b.leaves[s].z);
}

/** Where the leaves' cells are and how their fields are stored: all that sampling fields onto them needs, and plain (it crosses to a worker). */
export interface BlockLayout {
  leaves: Leaf[];
  /** Cells along a block's side. */
  block: number;
  /** Slots along x and y of the atlas, and layers of slots along z. */
  atlas: number;
  layers: number;
  dx0: number;
  origin: [number, number, number];
}

/**
 * A slice's fields (`fields` numbers a point, written by `data` into its last argument) at
 * every leaf's cell centers, as the state's textures hold them: field f of the cell in texture
 * f >> 2, channel f & 3, the leaf of slot s at (s % atlas, (s / atlas) % atlas, s / atlas^2)
 * blocks. Rounded to float32.
 */
export function fieldsOnLeaves(layout: BlockLayout, fields: number, data: (x: number, y: number, z: number, out: Float64Array) => void): Float32Array[] {
  const { atlas: A, layers: Lz, block: B, dx0, origin } = layout;
  const nx = A * B;
  const tex = Array.from({ length: Math.ceil(fields / 4) }, () => new Float32Array(4 * nx * nx * Lz * B));
  const out = new Float64Array(fields);
  layout.leaves.forEach((leaf, slot) => {
    const dx = dx0 / 2 ** leaf.level;
    const sx = slot % A, sy = Math.floor(slot / A) % A, sz = Math.floor(slot / (A * A));
    for (let k = 0; k < B; k++) for (let j = 0; j < B; j++) for (let i = 0; i < B; i++) {
      out.fill(0);
      data(origin[0] + (leaf.x * B + i + 0.5) * dx, origin[1] + (leaf.y * B + j + 0.5) * dx, origin[2] + (leaf.z * B + k + 0.5) * dx, out);
      const c = sx * B + i + nx * (sy * B + j + nx * (sz * B + k));
      for (let f = 0; f < fields; f++) tex[f >> 2][4 * c + (f & 3)] = out[f];
    }
  });
  return tex;
}
