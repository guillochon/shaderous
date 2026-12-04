// Where the live stream sends finer blocks (plans/live-stream.md, section 3): the run's mesh
// merged to a base level everywhere, and to a finer level inside the regions viewers look at,
// graded so that the mesh a viewer builds keeps 2:1 balance (amr/tree.ts: its builder refines
// neighbors to keep it, so a mesh without it would not be the one sent). Plain JavaScript, as
// stream/wire.js: the job grades the union of every viewer's regions, and the relay
// (tools/stream/relay.mjs) each viewer's own within what the job sent.

const key = (l, c) => `${l}/${c[0]}/${c[1]}/${c[2]}`;

/**
 * The level each of the mesh's leaves is merged to: `base`, or a region's level where the
 * block at that level meets the region, and finer wherever 2:1 balance across faces, edges and
 * corners (and around a periodic box) asks for it. Never finer than the leaf.
 */
export function regionCaps(m, base, regions) {
  const act = [0, 1, 2].filter((a) => m.blockSize[a] > 1);
  const roots = [0, 1, 2].map((a) => (act.includes(a) ? m.rootSize[a] / m.blockSize[a] : 1));
  const n = m.levels.length;
  // Every block of the run's tree that has children: only these can be split in what is sent.
  const inner = new Set();
  const anc = (b, l) => [0, 1, 2].map((a) => (act.includes(a) ? m.locations[3 * b + a] >> (m.levels[b] - l) : 0));
  for (let b = 0; b < n; b++) for (let l = 0; l < m.levels[b]; l++) inner.add(key(l, anc(b, l)));
  // A block's box meets a region wanting it split: the region's level is finer than the block's.
  const wants = (l, c) =>
    regions.some(
      (r) =>
        r.level > l &&
        act.every((a) => {
          const size = 1 / (roots[a] << l);
          // (A box flat on this axis, a slice's plane: the block it lies in, the last at 1.)
          if (r.hi[a] <= r.lo[a]) return c[a] * size <= r.lo[a] && (r.lo[a] < (c[a] + 1) * size || c[a] === (roots[a] << l) - 1);
          return c[a] * size < r.hi[a] && (c[a] + 1) * size > r.lo[a];
        }),
    );
  // Split in what is sent: blocks of the tree with children, coarser than base or wanted by a region.
  const split = new Set();
  for (const k of inner) {
    const [l, x, y, z] = k.split('/').map(Number);
    if (l < base || wants(l, [x, y, z])) split.add(k);
  }
  // (A block is split only if its parent is: drop those under one that is not.)
  const parentSplit = (l, c) => l === 0 || split.has(key(l - 1, c.map((v, a) => (act.includes(a) ? v >> 1 : 0))));
  for (let changed = true; changed; ) {
    changed = false;
    for (const k of [...split]) {
      const [l, x, y, z] = k.split('/').map(Number);
      if (!parentSplit(l, [x, y, z])) {
        split.delete(k);
        changed = true;
      }
    }
  }
  // Balance: a leaf of what is sent beside a block split twice more is split too.
  const offsets = [];
  for (let dz = -1; dz <= 1; dz++)
    for (let dy = -1; dy <= 1; dy++)
      for (let dx = -1; dx <= 1; dx++) {
        const d = [dx, dy, dz];
        if (d.every((v) => v === 0) || [0, 1, 2].some((a) => !act.includes(a) && d[a] !== 0)) continue;
        offsets.push(d);
      }
  // The children of the neighbor at offset d that touch the block: on an axis it is beside,
  // only the half nearer it.
  const touching = (c, d) => {
    const half = (a) => (!act.includes(a) ? [0] : d[a] > 0 ? [2 * c[a]] : d[a] < 0 ? [2 * c[a] + 1] : [2 * c[a], 2 * c[a] + 1]);
    const out = [];
    for (const z of half(2)) for (const y of half(1)) for (const x of half(0)) out.push([x, y, z]);
    return out;
  };
  for (let changed = true; changed; ) {
    changed = false;
    // The leaves of what is sent: unsplit blocks whose parent is split.
    const leaves = [];
    const seen = new Set();
    for (let b = 0; b < n; b++) {
      let l = 0;
      while (l < m.levels[b] && split.has(key(l, anc(b, l)))) l++;
      const c = anc(b, l);
      const k = key(l, c);
      if (!seen.has(k)) {
        seen.add(k);
        leaves.push([l, c]);
      }
    }
    for (const [l, c] of leaves) {
      if (!inner.has(key(l, c))) continue; // a leaf of the run itself: nothing finer to send
      const deeper = offsets.some((d) => {
        const nb = c.map((v, a) => {
          const side = roots[a] << l;
          return act.includes(a) ? (((v + d[a]) % side) + side) % side : 0;
        });
        return touching(nb, d).some((ch) => split.has(key(l + 1, ch)));
      });
      if (deeper) {
        split.add(key(l, c));
        changed = true;
      }
    }
  }
  const caps = new Int32Array(n);
  for (let b = 0; b < n; b++) {
    let l = 0;
    while (l < m.levels[b] && split.has(key(l, anc(b, l)))) l++;
    caps[b] = l;
  }
  return caps;
}

/**
 * The mesh `caps` make of `m`: each leaf merged to its cap, the same block once, in the order
 * their first leaf comes; and its tree blocks (with their ancestors), what a viewer's atlas holds.
 */
export function cappedMesh(m, caps) {
  const levels = [];
  const locations = [];
  const seen = new Set();
  const nodes = new Set();
  for (let b = 0; b < m.levels.length; b++) {
    const l = caps[b];
    const s = m.levels[b] - l;
    const c = [m.locations[3 * b] >> s, m.locations[3 * b + 1] >> s, m.locations[3 * b + 2] >> s];
    const k = key(l, c);
    if (seen.has(k)) continue;
    seen.add(k);
    levels.push(l);
    locations.push(c[0], c[1], c[2]);
    for (let a = l; a >= 0; a--) {
      const ak = key(a, c.map((v) => v >> (l - a)));
      if (nodes.has(ak)) break;
      nodes.add(ak);
    }
  }
  return { levels, locations, nodes: nodes.size };
}
