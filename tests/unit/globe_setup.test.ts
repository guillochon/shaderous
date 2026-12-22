// The setup dialog on a layer of fluid on a planet: what it offers, finds and flags, and its preview.
import { describe, expect, it } from 'vitest';
import { PRESET_IDS, presetSpec } from '../../src/presets';
import { checkSetup } from '../../src/setup/check';
import { readSetup } from '../../src/setup/codec';
import { factsOf, hiddenOption, OPTIONS, worksOnGlobe } from '../../src/setup/options';
import { cloneSetup, featuredOf, featuredPaths, setPath, type SetupSpec } from '../../src/setup/spec';
import { GLOBE_FLOWS, globeFlow, globeForcing, type GlobeSetup } from '../../src/sphere/flows';
import { balancedDepth, heatingGoal, longestStep } from '../../src/sphere/forcing';
import { globePictures } from '../../src/ui/setup/globe_preview';
import { searchSettings } from '../../src/ui/setup/settings_search';

const planets = PRESET_IDS.filter((id) => presetSpec(id)?.domain?.globe);
const spec = (id: string): SetupSpec => cloneSetup(presetSpec(id)!);
const shown = (s: SetupSpec) => OPTIONS.filter((o) => !hiddenOption(o, o.path, factsOf(s)));

describe('planets at the ends of the settings', () => {
  it('start with a layer of some depth, weakening a wind that it could not hold', () => {
    for (const flow of ['jet', 'zonal', 'spot'] as const)
      for (const radius of [1000, 200000]) for (const day of [2, 5000]) for (const wave of [50, 5000]) {
        const { init, units } = globeFlow({ flow, radius, day, wave, peak: 200, spot: 300 });
        for (let i = 0; i <= 90; i++) {
          const lat = ((2 * i - 90) * Math.PI) / 180;
          const s = init(Math.cos(lat) * Math.cos(0.7), Math.cos(lat) * Math.sin(0.7), Math.sin(lat));
          expect(s.h, `${flow} ${radius} ${day} ${wave}`).toBeGreaterThan(0.04);
          expect(Math.hypot(...s.v) / Math.sqrt(units.g)).toBeLessThan(8);
        }
      }
  });

  it('start at the mean depth that the wave speed and the heating are set by', () => {
    const N = 400;
    const mean = (s: GlobeSetup) => { const f = globeFlow(s); let m = 0; for (let i = 0; i < N; i++) { const z = (2 * i + 1) / N - 1; m += f.init(Math.sqrt(1 - z * z) * Math.cos(2), Math.sqrt(1 - z * z) * Math.sin(2), z).h / N; } return m; };
    expect(mean({ flow: 'zonal', radius: 85000 })).toBeCloseTo(1, 4);
    expect(mean({ flow: 'jet', peak: 200, radius: 85000 })).toBeCloseTo(1, 2);
  });

  it('leaves the presets’ winds alone, and holds the heating above a dry layer', () => {
    const top = (s: GlobeSetup) => { const f = globeFlow(s); let v = 0; for (let i = 0; i < 180; i++) { const l = ((i - 90) * Math.PI) / 180; v = Math.max(v, Math.hypot(...f.init(Math.cos(l), 0, Math.sin(l)).v)); } return v / f.units.speed; };
    expect(top({ flow: 'jet', peak: 80 })).toBeCloseTo(80, 0);
    expect(top({ flow: 'zonal' })).toBeCloseTo((2 * Math.PI * 6371220) / (12 * 86400), 1);
    expect(top({ flow: 'zonal', radius: 200000 })).toBeLessThan(200);
    for (const heat of ['locked', 'sun', 'equator'] as const) {
      const f = globeFlow({ flow: 'rest', heat, contrast: 1.5 });
      for (const [x, z] of [[-1, 0], [0, 1], [1, 0]]) {
        const goal = balancedDepth(f.forcing, f.units.omega, 0, x, 0, z);
        expect(heatingGoal(goal, 0.01)).toBeGreaterThanOrEqual(0.01);
        expect(heatingGoal(goal, 0.05)).toBe(goal);
      }
    }
  });

  it('take steps that follow the spin, the heating and the drag', () => {
    const f = globeForcing({ heat: 'even', tRad: 0.01, tDrag: 5 });
    expect(longestStep(f, 1)).toBeCloseTo(0.01, 10);
    expect(longestStep(globeForcing({}), 10)).toBeCloseTo(0.05, 10);
  });
});

describe('the setup dialog on a planet', () => {
  it('offers only what the planet’s solver reads', () => {
    expect(planets.length).toBeGreaterThanOrEqual(5);
    const list = shown(spec('great-red-spot'));
    expect(new Set(list.map((o) => o.page))).toEqual(new Set(['domain', 'solver', 'run']));
    expect(list.filter((o) => o.page === 'domain').every((o) => o.path === 'domain.n' || o.path.startsWith('domain.globe.'))).toBe(true);
    // Every option the presets feature is among them.
    for (const id of planets) for (const f of spec(id).featured ?? []) expect(featuredPaths(featuredOf(f)).every(worksOnGlobe)).toBe(true);
  });

  it('leaves the other setups their options', () => {
    const list = shown(spec('kelvin-helmholtz'));
    expect(list.some((o) => o.path.startsWith('domain.globe.'))).toBe(false);
    for (const path of ['domain.box', 'domain.amr', 'physics.eos', 'physics.cfl', 'mesh.refineHi']) expect(list.some((o) => o.path === path)).toBe(true);
  });

  it('shows the size of the eddies only while they stir', () => {
    const has = (s: SetupSpec) => shown(s).some((o) => o.path === 'domain.globe.eddies');
    expect(has(spec('great-red-spot'))).toBe(false);
    expect(has(spec('jupiter-bands'))).toBe(true);
  });

  it('finds only those settings by search', () => {
    expect(searchSettings(spec('great-red-spot'), 'viscosity')).toEqual([]);
    expect(searchSettings(spec('great-red-spot'), 'jet speed')[0].path).toBe('domain.globe.peak');
    expect(searchSettings(spec('kelvin-helmholtz'), 'viscosity').length).toBeGreaterThan(0);
  });

  it('passes the presets, and says what does nothing or cannot be there', () => {
    for (const id of planets) expect(checkSetup(spec(id))).toEqual([]);
    const s = spec('great-red-spot');
    s.physics!.viscosity = 0.2;
    s.parts = [{ kind: 'region', shape: { type: 'sphere', center: [0, 0, 0], radius: 0.1 }, rho: 2 }] as never;
    const said = checkSetup(s).map((i) => `${i.level}: ${i.text}`).join('\n');
    expect(said).toContain('warning: These settings do nothing on a planet: Viscosity');
    expect(said).toContain('error: A layer of fluid on a planet takes no objects');
  });

  it('warns of eddies too small for the grid', () => {
    const s = spec('jupiter-bands');
    s.domain!.n = 32;
    expect(checkSetup(s).map((i) => `${i.level}: ${i.text}`)).toEqual(['warning: Eddies of 42 waves around the planet are too small for this grid, which holds at most 26: they stir single cells. A grid of 40,962 cells holds them']);
    s.domain!.n = 64;
    expect(checkSetup(s)).toEqual([]);
  });

  it('previews the wind it starts with and the heating', () => {
    const at = (a: Float32Array, n: number, i: number, j: number) => a[j * n + i];
    const jet = globePictures(spec('jet-stream'), 64);
    expect(jet.fastest).toBeGreaterThan(70);
    expect(jet.fastest).toBeLessThan(90);
    expect(jet.heat).toBeNull();
    expect(at(jet.wind, 64, 0, 0)).toBeNaN();
    // A locked star stands over the middle of the picture's equator, below its center.
    const hot = globePictures(spec('hot-jupiter-weather'), 64);
    expect(hot.fastest).toBe(0);
    expect(at(hot.heat!, 64, 32, 42)).toBeCloseTo(1.2, 1);
    expect(at(hot.heat!, 64, 32, 4)).toBeLessThan(1.05);
    // Air in many layers: the jets near 250 hPa, and the temperature near the ground in place of the heating.
    const air = globePictures(spec('storm-track'), 64);
    expect(air.fastest).toBeGreaterThan(20);
    expect(air.fastest).toBeLessThan(35);
    expect(air.kelvin![0]).toBeLessThan(265);
    expect(air.kelvin![1]).toBeGreaterThan(295);
    expect(air.kelvin![1]).toBeLessThan(312);
  });

  it('offers the air’s settings in place of the one layer’s, and says when the poles are held', () => {
    const paths = (id: string) => { const s = spec(id); return shown(s).filter((o) => !o.show || o.show.is.includes((s.domain!.globe as Record<string, unknown>)[o.show.path.split('.')[2]] as never)).map((o) => o.path); };
    const air = paths('storm-track');
    for (const p of ['layers', 'push', 'warm', 'cold']) expect(air).toContain(`domain.globe.${p}`);
    for (const p of ['wave', 'heat', 'contrast', 'stir', 'tDrag', 'peak']) expect(air).not.toContain(`domain.globe.${p}`);
    expect(paths('jet-stream')).not.toContain('domain.globe.layers');
    const spot = paths('great-red-spot-layers');
    for (const p of ['layers', 'peak', 'spot', 'deep']) expect(spot).toContain(`domain.globe.${p}`);
    for (const p of ['push', 'warm', 'cold', 'wave', 'heat']) expect(spot).not.toContain(`domain.globe.${p}`);
    expect(paths('great-red-spot')).not.toContain('domain.globe.deep');
    const s = spec('storm-track');
    s.domain!.globe!.cold = 150;
    expect(checkSetup(s).map((i) => i.text)).toEqual(['The poles are held at 190 K, 120 K below the equator']);
    s.domain!.globe!.cold = 320;
    expect(checkSetup(s)[0].text).toContain('warmer than the equator');
  });

  it('reads every kind of weather and each of its settings back from a file', () => {
    for (const flow of GLOBE_FLOWS) {
      const s = spec('storm-track');
      s.domain!.globe = { flow };
      for (const o of OPTIONS) {
        if (!o.path.startsWith('domain.globe.') || o.path === 'domain.globe.flow') continue;
        setPath(s, o.path, o.default);
      }
      s.view = { ...s.view, level: 5, atHeight: true, airVolume: true, airHeight: 60 };
      const { spec: back, report } = readSetup(JSON.parse(JSON.stringify(s)), (id) => presetSpec(id) ?? undefined);
      expect([report.error, report.notes], flow).toEqual([undefined, []]);
      expect(back!.domain!.globe).toEqual(s.domain!.globe);
      expect(back!.view).toEqual(s.view);
    }
  });
});
