// A setup's galaxy part (GalaxyPart) as the potential the run has (gravity/galaxy.ts), in code units.
import type { GalaxySpec } from '../../gravity/galaxy';
import type { GalaxyPart, SetupSpec } from '../spec';

/**
 * The static potential the run applies: the galaxy's, less the disk and bulge where they are live
 * stars (GalaxyPart.live: setup/parts/live_galaxy.ts), whose pull the particles then give.
 */
export function galaxyStatic(spec: SetupSpec, G: number): GalaxySpec | undefined {
  const g = galaxyOf(spec, G);
  const part = (spec.parts ?? []).find((p): p is GalaxyPart => p.kind === 'galaxy');
  const l = part?.live;
  const selfGravity = !!spec.physics?.gravity && spec.physics.gravity !== 'off';
  if (!g || !l || !(l.count > 0 || (l.bulgeCount ?? 0) > 0) || (spec.domain?.ndim ?? 3) !== 3 || !selfGravity) return g;
  const { disk: _d, bulge: _b, ...rest } = g;
  return rest;
}

/** A setup's galaxy potential (its galaxy part, GalaxyPart) in code units, or undefined: the whole model, live stars included. */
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

