import { describe, expect, it } from 'vitest';
import { usedBindings } from '../../src/gpu/reach';
import { assemble } from '../../src/gpu/shaders';

describe('usedBindings', () => {
  it('takes a /* inside a line comment for part of that comment', () => {
    // The pattern of hydro/common.wgsl ("cooling/*.wgsl") with a doc comment after it.
    const code = [
      'struct Params { x: f32, // the cooling function (cooling/*.wgsl)',
      '}',
      '@group(0) @binding(0) var<uniform> P: Params;',
      '/** a doc comment */',
      'fn f() -> f32 { return P.x; }',
      '@compute @workgroup_size(1) fn main() { let a = f(); }',
    ].join('\n');
    expect([...usedBindings(code, ['main'])]).toEqual([0]);
  });

  it('finds the uniform block in a particle pass that reaches it', () => {
    const code = assemble('particles/drift.wgsl');
    const all = [...code.matchAll(/@entry|@compute[^\n]*\n?\s*fn\s+(\w+)/g)].map((m) => m[1]).filter(Boolean);
    expect(all.length).toBeGreaterThan(0);
    expect(usedBindings(code, all).has(0)).toBe(true);
  });
});
