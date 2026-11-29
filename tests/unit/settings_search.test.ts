import { describe, expect, it } from 'vitest';
import { searchSettings } from '../../src/ui/setup/settings_search';
import { emptySetup, type SetupSpec } from '../../src/setup/spec';

const base: SetupSpec = { ...emptySetup(), domain: { ndim: 3, n: 64 } };

describe('searchSettings', () => {
  it('finds nothing for an empty query', () => {
    expect(searchSettings(base, '  ')).toEqual([]);
  });

  it('finds an option by its name, closest first', () => {
    const hits = searchSettings(base, 'gamma');
    expect(hits[0].path).toBe('physics.eosParams.gamma');
    expect(hits[0].hits).toEqual([0, 1, 2, 3, 4]);
    expect(hits[0].page).toBe('gas');
  });

  it('forgives a typo', () => {
    expect(searchSettings(base, 'coolign').some((h) => h.path === 'physics.cooling')).toBe(true);
  });

  it('finds a part’s fields under the part', () => {
    const spec: SetupSpec = { ...base, parts: [{ kind: 'mass', id: 'bh', gm: 1, soft: 0.05 }] };
    const hit = searchSettings(spec, 'G M', (p) => (p === 'parts' ? 'Objects' : p)).find((h) => h.path === 'parts.0.gm');
    expect(hit).toBeDefined();
    expect(hit!.part).toBe(0);
    expect(hit!.prefix).toBe('parts.0.');
    expect(hit!.option.path).toBe('gm');
    expect(hit!.crumbs).toEqual(['Objects', 'Point mass bh']);
  });

  it('shows a field of a group that is off as the group', () => {
    // physics.toolScale is an optional group holding rho and v.
    const off = searchSettings(base, 'speed');
    const hit = off.find((h) => h.path === 'physics.toolScale');
    expect(hit?.inside).toBe('Speed');
    expect(off.some((h) => h.path === 'physics.toolScale.v')).toBe(false);
    const on = searchSettings({ ...base, physics: { toolScale: { rho: 1, v: 1 } } } as SetupSpec, 'speed');
    expect(on.some((h) => h.path === 'physics.toolScale.v' && !h.inside)).toBe(true);
  });

  it('leaves out a field of a group’s other shape', () => {
    const spec = { ...base, physics: { burn: { fuel: 'fuel', ash: 'ash', q: 1, ea: 1, k: 1 } } } as SetupSpec;
    const hits = searchSettings(spec, 'network');
    expect(hits.some((h) => h.path === 'physics.burn.network')).toBe(false);
    expect(searchSettings(spec, 'fuel').some((h) => h.path === 'physics.burn.fuel')).toBe(true);
  });
});
