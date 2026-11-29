// A setup's galaxy part (GalaxyPart) as the potential the run has (gravity/galaxy.ts), in code units.
import type { GalaxySpec } from '../../gravity/galaxy';
import type { GalaxyPart, SetupSpec } from '../spec';

/** A setup's galaxy potential (its galaxy part, GalaxyPart) in code units, or undefined. */
export function galaxyOf(spec: SetupSpec, G: number): GalaxySpec | undefined {
  const g = (spec.parts ?? []).find((p): p is GalaxyPart => p.kind === 'galaxy');
  if (!g) return undefined;
  return {
    ...(g.halo ? { halo: { v0: g.halo.v0, rc: g.halo.rc, q: g.halo.q ?? 1 } } : {}),
    ...(g.disk ? { disk: { gm: G * g.disk.mass, a: g.disk.a, b: g.disk.b } } : {}),
    ...(g.bulge ? { bulge: { gm: G * g.bulge.mass, a: g.bulge.a } } : {}),
    ...(g.spiral ? { spiral: { ...g.spiral } } : {}),
  };
}

