// The mesh of an evolving metric on refined blocks (src/gr/z4c_mesh.ts).
import { describe, expect, it } from 'vitest';
import { anyOf, ball, buildMesh, nestedCubes, sameMesh, type MetricMesh } from '../../src/gr/z4c_mesh';

/** The leaf over block (x, y, z) of `level` as the shaders find it (gr/z4c_blocks.wgsl mb_find): [entry, level found]. */
function find(m: MetricMesh, level: number, x: number, y: number, z: number): [number, number] {
  const roots = m.root[0] * m.root[1] * m.root[2];
  let e = m.nodes[((z >> level) * m.root[1] + (y >> level)) * m.root[0] + (x >> level)];
  let at = 0;
  while (e >= 0 && at < level) {
    at++;
    const s = level - at;
    e = m.nodes[roots + 8 * e + ((x >> s) & 1) + 2 * ((y >> s) & 1) + 4 * ((z >> s) & 1)];
  }
  return [e, at];
}

const holeMesh = (z: number) => {
  const origin: [number, number, number] = [0, 0, 0];
  return buildMesh([2, 2, 2], 6, anyOf(nestedCubes([[0, 0, z]], 32, 4, origin), ball(origin, 44, 3, 4, origin)));
};

describe('the metric mesh', () => {
  it('finds every leaf through the tree, and covers the box once', () => {
    const m = holeMesh(4.3);
    let volume = 0;
    m.leaves.forEach((l, slot) => {
      expect(find(m, l.level, l.x, l.y, l.z)).toEqual([-1 - slot, l.level]);
      volume += 8 ** -l.level;
    });
    expect(volume).toBeCloseTo(8, 12);
  });

  it('keeps blocks that touch, corners included, within one level', () => {
    const m = holeMesh(4.3);
    for (const l of m.leaves) {
      const n = 2 << l.level;
      for (let o = 0; o < 27; o++) {
        const q = [l.x + (o % 3) - 1, l.y + (Math.floor(o / 3) % 3) - 1, l.z + Math.floor(o / 9) - 1];
        if (q.some((v) => v < 0 || v >= n)) continue;
        const [e, at] = find(m, l.level, q[0], q[1], q[2]);
        if (e < 0) expect(l.level - at).toBeLessThanOrEqual(1);
      }
    }
  });

  it('follows a hole: the mesh changes as it moves, in a bounded time', () => {
    let last = holeMesh(4.3);
    let changes = 0;
    for (let z = 4.3; z > 0; z -= 0.1) {
      const m = holeMesh(z);
      if (!sameMesh(m, last)) changes++;
      expect(m.leaves.length).toBeLessThan(500);
      last = m;
    }
    expect(changes).toBeGreaterThan(1);
  });

  it('numbers the leaves finest first', () => {
    const mesh = buildMesh([2, 2, 2], 4, nestedCubes([[5, 3, 1]], 32, 1, [0, 0, 0]));
    for (let s = 1; s < mesh.leaves.length; s++) expect(mesh.leaves[s].level).toBeLessThanOrEqual(mesh.leaves[s - 1].level);
    expect(mesh.leaves[0].level).toBe(4);
  });
});
