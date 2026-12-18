// The checks of the setup dialog's issues list (src/setup/check.ts), the preview's point-mass
// integrator and the browser library of setups.
import { describe, expect, it } from 'vitest';
import { PRESET_IDS, presetSpec } from '../../src/presets/index';
import { buildSetupBodies, checkSetup, diskMass } from '../../src/setup/check';
import { formOf, OPTION_BY_PATH } from '../../src/setup/options';
import { FLOWS } from '../../src/setup/parts/flow';
import { emptySetup, type DiskPart, type Part, type SetupSpec } from '../../src/setup/spec';
import { getSetup, LIBRARY_KEY, listSetups, removeSetup, renameSetup, saveSetup, type SetupStore } from '../../src/ui/setup/library';
import { guessTime, integrateOrbits, orbitEnergy, sceneOf, type NBody } from '../../src/ui/setup/preview';

const setup = (over: Partial<SetupSpec>, parts: Part[] = []): SetupSpec => ({ ...emptySetup(), domain: { ndim: 3, n: 64, amr: 0, box: 4 }, ...over, parts });
/** A 3D box with isolated self-gravity: where stars may be. */
const stellar = (parts: Part[], over: Partial<SetupSpec> = {}): SetupSpec => setup({ physics: { gravity: 'isolated' }, ...over }, parts);
const star = (id: string, pos: [number, number, number], more: Partial<Extract<Part, { kind: 'star' }>> = {}): Part => ({ kind: 'star', id, type: 'polytrope', n: 1.5, mass: 1, radius: 0.5, pos, ...more });
const mass = (id: string, pos: [number, number, number] = [0, 0, 0], more: Partial<Extract<Part, { kind: 'mass' }>> = {}): Part => ({ kind: 'mass', id, gm: 1, soft: 0.2, pos, ...more });
const disk = (about: string[], more: Partial<DiskPart> = {}): Part => ({ kind: 'disk', id: 'disk', about, profile: 'thin', rIn: 0.5, rOut: 1.5, sigma0: 1e-4, cs: 0.1, floor: 1e-4, ...more });

const texts = (spec: SetupSpec, level: 'error' | 'warning', env?: Parameters<typeof checkSetup>[1]) => checkSetup(spec, env).filter((i) => i.level === level).map((i) => i.text);
const has = (list: string[], what: RegExp) => list.some((t) => what.test(t));

describe('checkSetup', () => {
  it('finds no error in any preset', () => {
    expect(PRESET_IDS.length).toBeGreaterThan(10);
    for (const id of PRESET_IDS) expect(texts(presetSpec(id)!, 'error'), id).toEqual([]);
    // (About 16 s alone, most of it the wind turbine's; beside the rest of the suite in parallel it passed 30.)
  }, 120_000);

  it('finds a flow without what its init needs (random test seeds 5015, 5019, 5022)', () => {
    const flow = (name: string, over: Partial<SetupSpec> = {}) => texts(setup(over, [{ kind: 'flow', name }]), 'error');
    expect(has(flow('first-core'), /needs physical units/i)).toBe(true);
    expect(has(flow('co-ignition'), /needs physical units/i)).toBe(true);
    expect(has(flow('helium-shell-ignition'), /needs a white dwarf/i)).toBe(true);
    // Seeds 40360, 40362: the X-point's field in the near-vacuum around a star (Alfven speed ~870, dt ~1e-6).
    const xp = texts(setup({ domain: { ndim: 3, n: 64 } }, [{ kind: 'star', id: 's', type: 'polytrope', mass: 1, radius: 0.3, n: 3 }, { kind: 'flow', name: 'x-point' }]), 'error');
    expect(has(xp, /test of its own/i)).toBe(true);
    // The link of a random setup that never advanced: the shell on a polytrope (dt ~ 1e-12).
    const onPolytrope = texts(setup({ domain: { ndim: 3, n: 64, units: { length: { unit: 'Rearth', value: 1 }, mass: { unit: 'Mearth', value: 1 } } }, physics: { eos: 'helmholtz', species: 'aprox13' } }, [{ kind: 'star', id: 's', type: 'polytrope', mass: 0.185, radius: 0.0859, n: 1.5 }, { kind: 'flow', name: 'helium-shell-ignition' }]), 'error');
    expect(has(onPolytrope, /needs a white dwarf/i)).toBe(true);
    expect(has(flow('shearing-noise'), /needs a shearing box/i)).toBe(true);
    expect(has(flow('zeldovich'), /needs comoving coordinates/i)).toBe(true);
    // Seed 10747: a field given on the faces is divergence-free in Cartesian coordinates only.
    const axisym = (name: string) => texts(setup({ domain: { ndim: 2, n: 64, geometry: 'cylindrical', supports2d: true, bc: { lo: [2, 1, 0], hi: [1, 1, 0] } } }, [{ kind: 'flow', name }]), 'error');
    expect(has(axisym('alfven-packets'), /divergence-free in Cartesian coordinates only/)).toBe(true);
    expect(has(axisym('field-loop'), /divergence-free in Cartesian coordinates only/)).toBe(false);
    // Seeds 10442, 10803: the carbon-oxygen ignition is white dwarf matter, for the Helmholtz gas.
    expect(has(flow('co-ignition', { physics: { eos: 'ideal', species: 'aprox13' } }), /needs equation of state: white dwarf matter/i)).toBe(true);
    // Seed 10803: and units in which white dwarf matter's numbers do not fit 32 bits.
    const ign = (units: NonNullable<NonNullable<SetupSpec['domain']>['units']>) => texts(setup({ domain: { ndim: 3, n: 64, units }, physics: { eos: 'helmholtz', species: 'aprox13' } }, [{ kind: 'flow', name: 'co-ignition' }]), 'error');
    expect(has(ign({ length: { unit: 'pc', value: 1 }, density: { unit: 'g/cm3', value: 1e-20 }, velocity: { unit: 'km/s', value: 1 } }), /too far from 1 for the GPU’s|too far from 1 for the GPU's/)).toBe(true);
    expect(has(ign({ length: { unit: 'm', value: 1e7 }, mass: { unit: 'Msun', value: 1 } }), /too far from 1/)).toBe(false);
    // Seed 10601: network burning in comoving coordinates.
    expect(has(texts(setup({ domain: { ndim: 3, n: 64, bc: { lo: [0, 0, 0], hi: [0, 0, 0] } }, physics: { species: 'aprox13', burn: { network: 'aprox13' }, cosmology: { zStart: 10, boxMpc: 100 } } }), 'error'), /not with comoving coordinates/i)).toBe(true);
    // (Seed 10159: the ZND detonation burns fuel into ash.)
    expect(has(flow('znd-detonation'), /needs the species fuel and ash/i)).toBe(true);
    expect(has(flow('znd-detonation', { physics: { species: ['fuel', 'ash'] } }), /needs the species fuel and ash/i)).toBe(false);
    expect(has(flow('first-core', { domain: { ndim: 3, n: 64, units: { length: { unit: 'au', value: 1 }, mass: { unit: 'Msun', value: 1 } } } }), /needs physical units/i)).toBe(false);
  });

  it('finds a random field’s sphere cut by a periodic face (random test seeds 20118, 20167)', () => {
    const doc = (radius: number, bc: number) => setup({ domain: { ndim: 3, n: 64, amr: 0, box: 1, bc: { lo: [bc, bc, bc], hi: [bc, bc, bc] } } }, [{ kind: 'flow', name: 'cloud-field', radius }]);
    expect(has(texts(doc(3, 0), 'error'), /reaches past a periodic face/)).toBe(true);
    expect(has(texts(doc(0.45, 0), 'error'), /reaches past a periodic face/)).toBe(false);
    expect(has(texts(doc(3, 1), 'error'), /reaches past a periodic face/)).toBe(false);
  });

  it('takes a unit given without its value as one of it (random test seed 20380)', () => {
    const units = { name: 'custom', length: { value: 1, unit: 'Rsun' }, density: { value: 1, unit: 'g/cm3' }, velocity: { value: 1, unit: 'km/s' }, mass: { unit: 'g' } };
    const doc = setup({ domain: { ndim: 3, n: 128, amr: 0, box: 1, bc: { lo: [2, 2, 2], hi: [1, 2, 2] }, units: units as never }, physics: { eos: 'helmholtz', gravity: 'off', G: 0, composition: 'carbonOxygen', species: 'aprox13' } }, [{ kind: 'flow', name: 'co-ignition' }]);
    // A gram per cubic solar radius: white dwarf matter is some 1e36 code units, which the flow says.
    expect(has(texts(doc, 'error'), /too far from 1 for the GPU/)).toBe(true);
    const { mass: _m, ...flow } = units;
    expect(has(texts({ ...doc, domain: { ...doc.domain, units: flow as never } }, 'error'), /too far from 1/)).toBe(false);
  });

  it('finds gas at or above the speed of light under special relativity (random test seeds 30102 to 30231)', () => {
    const sr = { eos: 'ideal', gravity: 'off', G: 0, relativity: 'special' } as const;
    // Gas moving at 1.2 c along x, in Cartesian 2D and in 3D spherical coordinates (where the setup's Cartesian velocity is turned to (v_r, v_theta, v_phi)).
    const fast = setup({ domain: { ndim: 2, n: 64, amr: 0, box: 1 }, physics: sr }, [{ kind: 'region', id: 'r', shape: { type: 'sphere', radius: 0.2 }, v: [1.2, 0, 0] } as Part]);
    expect(has(texts(fast, 'error'), /moves at 1\.2, not below the speed of light/)).toBe(true);
    const sph = setup({ domain: { ndim: 3, n: 32, amr: 0, box: 1, geometry: 'spherical', rMin: 0.05, thetaCut: 10, bc: { lo: [2, 2, 2], hi: [1, 2, 2] } }, physics: sr }, [{ kind: 'region', id: 'r', shape: { type: 'sphere', radius: 0.3 }, v: [1.2, 0, 0] } as Part]);
    expect(has(texts(sph, 'error'), /not below the speed of light/)).toBe(true);
    // At 0.9 c it is fine.
    const ok = setup({ domain: { ndim: 2, n: 64, amr: 0, box: 1 }, physics: sr }, [{ kind: 'region', id: 'r', shape: { type: 'sphere', radius: 0.2 }, v: [0.9, 0, 0] } as Part]);
    expect(has(texts(ok, 'error'), /speed of light/)).toBe(false);
  });

  it('finds a degeneracy or ionization scale set by hand in a setup with physical units (random test seed 32058)', () => {
    const units = { name: 'galaxy', length: { unit: 'kpc', value: 1 }, mass: { unit: 'Msun', value: 2.325e7 } };
    // The degeneracy density alone set to 1 against the physical pressure scale: pressures of 1e34 in galactic units.
    const deg = setup({ domain: { ndim: 3, n: 64, amr: 0, box: 30, units: units as never }, physics: { eos: 'degenerate', eosParams: { gamma: 5 / 3, degRho: 1 }, gravity: 'off', G: 0 } });
    expect(has(texts(deg, 'error'), /set from physical constants/i)).toBe(true);
    const ion = setup({ domain: { ndim: 3, n: 64, amr: 0, box: 30, units: units as never }, physics: { eos: 'ionizing', eosParams: { gamma: 5 / 3, ionT: 2 }, gravity: 'off', G: 0 } });
    expect(has(texts(ion, 'error'), /set from physical constants/i)).toBe(true);
    // In code units they are the user's to set.
    const code = setup({ domain: { ndim: 3, n: 64, amr: 0, box: 30 }, physics: { eos: 'degenerate', eosParams: { gamma: 5 / 3, degRho: 1 }, gravity: 'off', G: 0 } });
    expect(has(texts(code, 'error'), /set from physical constants/i)).toBe(false);
  });

  it('finds white dwarf matter too far from 1 in units that follow a part, with self-gravity (random test seed 32110)', () => {
    // 0.01 pc and 1e5 solar masses per point mass: the fuel at 7e18 code units, its self-gravity's energy past 32-bit numbers.
    const doc = setup(
      { domain: { ndim: 3, n: 128, amr: 0, box: 12, units: { name: 'binary', length: { unit: 'pc', value: 0.01 }, mass: { unit: 'Msun', value: 1e5, per: 'a.mass' } } as never }, physics: { eos: 'helmholtz', species: 'aprox13', gravity: 'isolated', G: 1 } },
      [{ kind: 'mass', id: 'a', gm: 0.5, soft: 0.1 } as Part, { kind: 'flow', name: 'co-ignition' } as Part],
    );
    expect(has(texts(doc, 'error'), /self-gravity's energy .* too far from 1/)).toBe(true);
  });

  it('finds a flow whose gas all starts below the density floor, where asked (random test seed 32147)', () => {
    // A first core of 1e-10.8 g/cm3 in units of 1 g/cm3, under the floor of 1e-10.
    const units = { length: { unit: 'pc', value: 1 }, density: { unit: 'g/cm3', value: 1 }, velocity: { unit: 'km/s', value: 1 } };
    const doc = setup({ domain: { ndim: 3, n: 64, amr: 0, box: 1, units: units as never }, physics: { eos: 'ideal', eosParams: { gamma: 1.1 }, gravity: 'isolated' } }, [{ kind: 'flow', name: 'first-core', logrhoc: -10.8 } as Part]);
    expect(has(texts(doc, 'error', { sampleFloor: true }), /All the gas starts at or below the density floor/)).toBe(true);
    // Not on the page's own check, which does not build the state; nor for an empty box, which has no flow.
    expect(has(texts(doc, 'error'), /density floor/)).toBe(false);
    expect(has(texts(presetSpec('empty')!, 'error', { sampleFloor: true }), /density floor/)).toBe(false);
  });

  it('finds Rayleigh-Taylor layers whose pressure goes negative in the box (random test seed 60191)', () => {
    const rt = (box: number) => setup({ domain: { ndim: 3, n: 64, amr: 0, box } }, [{ kind: 'flow', name: 'rayleigh-taylor', p0: 3.91 } as Part]);
    expect(has(texts(rt(160), 'error'), /pressure falls to/)).toBe(true);
    expect(has(texts(rt(1), 'error'), /pressure falls to/)).toBe(false);
  });

  it('finds gas moving faster than light to the observers of a hole’s slicing (random test seed 60220)', () => {
    // A region moving at 0.71 beside a spinning hole: past light in the metric's norm within r = 1.8 M,
    // outside the excised sphere (r = 1), which the page threw on as it built the state.
    const near = (v: number[]) => setup(
      { domain: { ndim: 3, n: 128, amr: 0, box: 48 }, physics: { eos: 'ideal', eosParams: { gamma: 4 / 3 }, gravity: 'off', relativity: 'general', metric: { mass: 1, spin: 0.9375, excise: 1 } } as never },
      [{ kind: 'flow', name: 'gr-torus', rIn: 5, peak: 1.8 } as Part, { kind: 'region', shape: { type: 'half', normal: [0, 0, 1], at: -0.223 }, rho: 18.8, v } as Part],
    );
    expect(has(texts(near([0.0228, -0.505, 0.498]), 'error'), /General relativity: the gas .* moves at/)).toBe(true);
    expect(has(texts(near([0, -0.05, 0.05]), 'error'), /General relativity: the gas/)).toBe(false);
  });

  it('finds a field too strong for relativistic gas (random test seed 61046)', () => {
    const tube = (bx: number, relativity: string) => setup({ domain: { ndim: 3, n: 64, amr: 0, box: 1, bc: { lo: [2, 2, 2], hi: [2, 2, 2] } }, physics: { eos: 'ideal', eosParams: { gamma: 1.4 }, relativity } as never }, [{ kind: 'flow', name: 'brio-wu', bx } as Part]);
    expect(has(texts(tube(71.7, 'special'), 'error'), /field is too strong for its gas/)).toBe(true);
    expect(has(texts(tube(0.75, 'special'), 'error'), /field is too strong/)).toBe(false);
    // (Newtonian MHD has no such limit.)
    expect(has(texts(tube(71.7, 'off'), 'error'), /field is too strong/)).toBe(false);
    for (const id of ['gr-torus-field', 'gr-torus-field-rz', 'gr-torus-field-amr']) expect(has(texts(presetSpec(id)!, 'error'), /field is too strong/)).toBe(false);
  });

  it('finds a first core without self-gravity (random test seed 60153)', () => {
    // A relativistic star's preset (gravity off, G = 0) given a first core: no pressure, every cell on the floor.
    const units = { length: { unit: 'au', value: 1 }, mass: { unit: 'Msun', value: 1 } };
    const core = (gravity: string) => setup({ domain: { ndim: 3, n: 64, amr: 0, box: 8, units: units as never }, physics: { eos: 'ideal', eosParams: { gamma: 2 }, gravity } as never }, [{ kind: 'flow', name: 'first-core', logrhoc: -9.25 } as Part]);
    expect(has(texts(core('off'), 'error'), /self-gravity/i)).toBe(true);
    expect(has(texts(core('isolated'), 'error'), /self-gravity/i)).toBe(false);
  });

  it('finds units that put white dwarf matter of density 1 past its table (random test seed 32455)', () => {
    // 100 km and a solar mass: a density of 1 is 2e12 g/cm3, past the table's 1e11; 1e4 km is 2e6.
    const doc = (km: number) => setup({ domain: { ndim: 3, n: 64, amr: 0, box: 1, units: { length: { unit: 'km', value: km }, mass: { unit: 'Msun', value: 1 } } as never }, physics: { eos: 'helmholtz', gravity: 'off', G: 0, composition: 'carbonOxygen' } });
    expect(has(texts(doc(100), 'error'), /far outside what white dwarf matter covers/)).toBe(true);
    expect(has(texts(doc(1e4), 'error'), /white dwarf matter/)).toBe(false);
  });

  it('finds an obstacle in a shearing box (random test seed 20151)', () => {
    const band: Part = { kind: 'obstacle', id: 'o', shape: { type: 'half', normal: [0, 1, 0], at: -0.333 } };
    const doc = (shear: boolean) => setup({ domain: { ndim: 2, n: 128, amr: 0, box: 1 }, physics: { eos: 'ideal', ...(shear ? { shear: { omega: 1, q: 1.5 } } : {}) } }, [band]);
    expect(has(texts(doc(true), 'error'), /not in a shearing box/i)).toBe(true);
    expect(has(texts(doc(false), 'error'), /not in a shearing box/i)).toBe(false);
  });

  it('finds a planet whose core is not among the run’s materials (random test seed 10031)', () => {
    const units = { length: { unit: 'Rearth', value: 1 }, mass: { unit: 'Mearth', value: 1 } };
    const planet: Part = { kind: 'star', id: 'p', type: 'planet', mass: 1, material: 'pyrolite', coreMaterial: 'fe85si15' };
    const doc = (species?: string[]) => stellar([planet], { domain: { ndim: 3, n: 64, box: 4, units }, physics: { eos: 'aneos', gravity: 'isolated', G: 'units', ...(species ? { species } : {}) } });
    expect(has(texts(doc(), 'error'), /fe85si15, is not among the run’s materials/)).toBe(true);
    expect(has(texts(doc(['pyrolite', 'fe85si15']), 'error'), /not among the run’s materials/)).toBe(false);
  });

  it('finds a gamma of 1 where the species set the gas (random test seed 10062)', () => {
    const doc = (gamma: number, species: string[] | 'aprox13') => texts(setup({ physics: { eosParams: { gamma }, species } }), 'error');
    expect(has(doc(1, 'aprox13'), /each needs a gamma above 1/)).toBe(true);
    expect(has(doc(1, ['he4', 'c12']), /each needs a gamma above 1/)).toBe(true);
    expect(has(doc(1, ['fuel', 'ash']), /each needs a gamma above 1/)).toBe(false);
    expect(has(doc(5 / 3, 'aprox13'), /gamma above 1/)).toBe(false);
    // Seed 10759: units that put the degenerate gas's constants past 32-bit numbers.
    const scaled = (mass: string) => texts(setup({ domain: { ndim: 2, n: 64, supports2d: true, units: { length: { unit: 'Rsun', value: 1 }, mass: { unit: mass, value: 1 } } }, physics: { eos: 'degenerate' } }), 'error');
    expect(has(scaled('kg'), /past what the GPU’s 32-bit numbers hold/)).toBe(true);
    expect(has(scaled('Msun'), /32-bit/)).toBe(false);
    // Seeds 10828, 10830: and a table's scale gone to zero (the first core's units with grams for solar masses).
    const core = (unit: string) => texts(setup({ domain: { ndim: 2, n: 64, supports2d: true, units: { length: { unit: 'au', value: 1 }, mass: { unit, value: 0.01 } } }, physics: { eos: 'hhe', composition: 'solar' } }), 'error');
    expect(has(core('g'), /helmRho .* 32-bit/)).toBe(true);
    expect(has(core('Msun'), /32-bit/)).toBe(false);
    // Seed 10624: the degenerate gas (and its kin) at gamma 1.
    // (And seed 10872: the ideal gas, whose pressure gamma 1 makes zero.)
    const gas = (eos: 'degenerate' | 'gas_radiation' | 'ionizing' | 'ideal' | 'barotropic', gamma: number) => texts(setup({ physics: { eos, eosParams: { gamma } } }), 'error');
    for (const eos of ['degenerate', 'gas_radiation', 'ionizing', 'ideal'] as const) expect(has(gas(eos, 1), /needs a gamma above 1/)).toBe(true);
    expect(has(gas('barotropic', 1), /gamma above 1/)).toBe(false);
    expect(has(gas('degenerate', 5 / 3), /gamma above 1/)).toBe(false);
  });

  it('finds a star without gravity, a liquid far from its density, and the Helmholtz gas without units (seeds 10028, 10006, 10025)', () => {
    expect(has(texts(stellar([star('a', [0, 0, 0])], { physics: { gravity: 'isolated', G: 0 } }), 'error'), /a star needs gravity/)).toBe(true);
    expect(has(texts(stellar([star('a', [0, 0, 0])]), 'error'), /a star needs gravity/)).toBe(false);
    const blob = (rho: number): Part => ({ kind: 'region', shape: { type: 'sphere', radius: 0.1 }, rho });
    const tunnel = (rho: number) => texts(setup({}, [{ kind: 'tunnel', mach: 0.1 }, { kind: 'obstacle', shape: { type: 'sphere', radius: 0.1 } }, blob(rho)]), 'error');
    expect(has(tunnel(0.16), /must start within 10%/)).toBe(true);
    expect(has(tunnel(1.05), /must start within 10%/)).toBe(false);
    expect(has(texts(setup({ physics: { eos: 'liquid', eosParams: { liqRho: 2 } } }, [blob(1)]), 'error'), /must start within 10%/)).toBe(true);
    expect(has(texts(setup({ physics: { eos: 'helmholtz' } }), 'error'), /needs physical units/i)).toBe(true);
    // Seed 10601: comoving coordinates have units only from their box size in Mpc/h.
    const units = { length: { unit: 'au', value: 1 }, mass: { unit: 'Msun', value: 1 } };
    const cosmo = (boxMpc?: number) => texts(setup({ domain: { ndim: 3, n: 64, units, bc: { lo: [0, 0, 0], hi: [0, 0, 0] } }, physics: { cosmology: { zStart: 10, ...(boxMpc ? { boxMpc } : {}) } } }, [{ kind: 'flow', name: 'co-ignition' }]), 'error');
    expect(has(cosmo(), /needs physical units/i)).toBe(true);
    // Seed 10713: but a flow is given the document's units, which comoving coordinates set aside.
    expect(has(cosmo(10), /needs physical units of its own/i)).toBe(true);
  });

  it('finds a uniform field across the rings of an (R, z) run, and white dwarf matter in units far from its densities (seeds 20114, 20160, 20101)', () => {
    const axisym = (b: [number, number, number], geometry: 'cylindrical' | 'spherical' = 'cylindrical') =>
      texts(setup({ domain: { ndim: 2, n: 64, geometry, supports2d: true, bc: { lo: [2, 1, 0], hi: [1, 1, 0] } } }, [{ kind: 'field', b }]), 'error');
    expect(has(axisym([0.1, 0, 0]), /along R is not free of divergence/)).toBe(true);
    expect(axisym([0, 0.1, 0])).toEqual([]);
    expect(has(axisym([0, 0.1, 0], 'spherical'), /along r or theta/)).toBe(true);
    expect(axisym([0, 0, 0.1], 'spherical')).toEqual([]);
    const wd = (length: string, mass: string) =>
      texts(stellar([star('s', [0, 0, 0], { radius: 0.3 })], { domain: { ndim: 3, n: 64, amr: 0, box: 2, units: { length: { unit: length, value: 1 }, mass: { unit: mass, value: 1 } } }, physics: { gravity: 'isolated', G: 'units', eos: 'helmholtz' } }), 'error');
    expect(has(wd('km', 'Msun'), /far outside what white dwarf matter covers/)).toBe(true);
    expect(has(wd('Rearth', 'g'), /far outside what white dwarf matter covers/)).toBe(true);
    expect(has(wd('Rsun', 'Msun'), /far outside what white dwarf matter covers/)).toBe(false);
    // Seed 20427: ANEOS in Earth radii and grams.
    const rock = (mass: string) =>
      texts(setup({ domain: { ndim: 2, n: 64, units: { length: { unit: 'Rearth', value: 1 }, mass: { unit: mass, value: 1 } } }, physics: { eos: 'aneos' } }), 'error');
    expect(has(rock('g'), /far outside what ANEOS covers/)).toBe(true);
    expect(has(rock('Mearth'), /far outside what ANEOS covers/)).toBe(false);
  });

  it('takes a wind tunnel’s gas for the run’s (random test seed 10012)', () => {
    const tunnel = (mach: number) => texts(setup({}, [{ kind: 'tunnel', mach }, { kind: 'obstacle', shape: { type: 'sphere', radius: 0.1 } }, { kind: 'flow', name: 'first-core' }]), 'error');
    expect(has(tunnel(0.1), /equation of state with an energy/i)).toBe(true);
    expect(has(tunnel(2), /equation of state with an energy/i)).toBe(false);
    // Seed 10207: the Rayleigh-Taylor flow's two densities in the tunnel's liquid; the flows made for the liquid stay offered.
    const flowIn = (name: string) => texts(setup({}, [{ kind: 'tunnel', mach: 0.1 }, { kind: 'obstacle', shape: { type: 'sphere', radius: 0.1 } }, { kind: 'flow', name }]), 'error');
    expect(has(flowIn('rayleigh-taylor'), /not for the liquid/i)).toBe(true);
    expect(has(flowIn('taylor-green'), /not for the liquid/i)).toBe(false);
    // Seed 10227: the tunnel's liquid is solved with implicit pressure, which takes no per-block timesteps.
    const binned = (mach: number) => texts(setup({ domain: { ndim: 3, n: 128, amr: 1 }, mesh: { timeBins: 1 } }, [{ kind: 'tunnel', mach }, { kind: 'obstacle', shape: { type: 'sphere', radius: 0.1 } }]), 'error');
    expect(has(binned(0.1), /not with implicit pressure/i)).toBe(true);
    expect(has(binned(2), /not with implicit pressure/i)).toBe(false);
  });

  it('finds nothing wrong with an empty box or a well-made binary', () => {
    expect(checkSetup(setup({}))).toEqual([]);
    const binary = setup({}, [mass('a', [0, 0, 0], { gm: 0.5 }), mass('b', [0, 0, 0], { gm: 0.5 }), { kind: 'orbit', of: ['a', 'b'], type: 'binary', separation: 1 }, disk(['a', 'b'], { rIn: 1, rOut: 1.8 })]);
    expect(checkSetup(binary)).toEqual([]);
  });

  it('finds stars that overlap, and a star that leaves the box', () => {
    const errors = texts(stellar([star('a', [0, 0, 0]), star('b', [0.6, 0, 0])]), 'error');
    expect(has(errors, /"a" and "b" overlap/)).toBe(true);
    const out = checkSetup(stellar([star('a', [1.8, 0, 0])]));
    const leaves = out.find((i) => /leaves the box/.test(i.text));
    expect(leaves?.level).toBe('error');
    expect(leaves?.path).toBe('parts.0');
    expect(texts(stellar([star('a', [-1, 0, 0]), star('b', [1, 0, 0])]), 'error')).toEqual([]);
  });

  it('finds point masses that overlap or start outside the box', () => {
    expect(has(texts(setup({}, [mass('a'), mass('b')]), 'error'), /same place/)).toBe(true);
    expect(has(texts(setup({}, [mass('a'), mass('b', [0.1, 0, 0])]), 'warning'), /overlap/)).toBe(true);
    expect(has(texts(setup({}, [mass('a', [3, 0, 0])]), 'warning'), /outside the box/)).toBe(true);
  });

  it('warns of a softening under two cells', () => {
    const out = checkSetup(setup({}, [mass('a', [0, 0, 0], { soft: 0.01 })]));
    const soft = out.find((i) => /softening/.test(i.text));
    expect(soft?.level).toBe('warning');
    expect(soft?.path).toBe('parts.0.soft');
    // Without a resolution there are no cells to measure against.
    expect(checkSetup(setup({ domain: { box: 4 } }, [mass('a', [0, 0, 0], { soft: 0.01 })]))).toEqual([]);
  });

  it('warns of a disk heavier than a tenth of what it orbits', () => {
    const heavy = setup({}, [mass('a'), disk(['a'], { sigma0: 0.1 })]);
    expect(has(texts(heavy, 'warning'), /of what it orbits/)).toBe(true);
    expect(texts(setup({}, [mass('a'), disk(['a'])]), 'warning')).toEqual([]);
    // A uniform annulus, to check the integral: the tapers take a little off pi (rOut^2 - rIn^2) sigma.
    const m = diskMass(disk(['a'], { rIn: 0.5, rOut: 1.5, sigma0: 1 }) as DiskPart, 1, 2, 4);
    expect(m).toBeGreaterThan(0.75 * Math.PI * 2);
    expect(m).toBeLessThan(1.1 * Math.PI * 2);
  });

  it('warns of a polytrope the gas cannot hold stable', () => {
    const soft = stellar([star('a', [0, 0, 0], { n: 3 })], { physics: { gravity: 'isolated', eosParams: { gamma: 1.2 } } });
    const found = checkSetup(soft).find((i) => /convection/.test(i.text));
    expect(found?.level).toBe('warning');
    expect(found?.path).toBe('parts.0.n');
    // n = 1.5 in gas of gamma 5/3 is marginal, and fine.
    expect(has(texts(stellar([star('a', [0, 0, 0])]), 'warning'), /convection/)).toBe(false);
  });

  it('finds an orbit that names a body that is not there, or of the wrong kind', () => {
    const missing = setup({}, [mass('a'), { kind: 'orbit', of: ['a', 'nobody'], type: 'binary' }]);
    const found = checkSetup(missing).find((i) => /"nobody", which is not there/.test(i.text));
    expect(found?.level).toBe('error');
    expect(found?.path).toBe('parts.1.of');
    const wrong = stellar([star('s', [0, 0, 0]), mass('m', [1.5, 0, 0]), { kind: 'orbit', of: ['s', 'm'], type: 'collision' }]);
    expect(has(texts(wrong, 'error'), /second body must be a star/)).toBe(true);
    const region: Part = { kind: 'region', id: 'r', shape: { type: 'sphere', center: [0, 0, 0], radius: 0.1 }, rho: 1 };
    const notBody = stellar([star('s', [0, 0, 0]), region, { kind: 'orbit', of: ['s', 'r'], type: 'binary' }]);
    expect(has(texts(notBody, 'error'), /must be a point mass or a star/)).toBe(true);
    const unset = setup({}, [mass('a'), mass('b', [1, 0, 0]), { kind: 'orbit', of: ['', ''], type: 'binary' }]);
    expect(has(texts(unset, 'error'), /not chosen/)).toBe(true);
  });

  it('checks a binary with a star: its frame, its tilt and how full its star is of its Roche lobe', () => {
    const orbit = (more: Partial<Extract<Part, { kind: 'orbit' }>> = {}): Part => ({ kind: 'orbit', of: ['s', 'm'], type: 'binary', separation: 1.6, ...more });
    const binary = (more: Partial<Extract<Part, { kind: 'orbit' }>> = {}, over: Partial<SetupSpec> = {}) => stellar([star('s', [0, 0, 0]), mass('m', [0, 0, 0], { gm: 0.5, soft: 0.15 }), orbit(more)], over);
    expect(checkSetup(binary())).toEqual([]);
    expect(checkSetup(binary({ corotating: true }))).toEqual([]);
    // A star of radius 0.5 and mass 1 beside half its mass fills its lobe at a = 0.5 / 0.4406 = 1.135.
    expect(checkSetup(binary({ separation: undefined, fill: 1 }))).toEqual([]);
    const over = checkSetup(binary({ separation: 1.05 })).find((i) => /Roche lobe/.test(i.text));
    expect(over?.level).toBe('warning');
    expect(over?.text).toMatch(/star "s" is 1\.0\d times the size of its Roche lobe/);
    expect(has(texts(binary({ corotating: true, ecc: 0.2 }), 'error'), /only a circular orbit/)).toBe(true);
    expect(has(texts(binary({ corotating: true }, { physics: { gravity: 'isolated', rotation: { omega: [0, 0, 1] } } }), 'error'), /rotating frame of its own/)).toBe(true);
    expect(has(texts(binary({ incl: 30 }), 'error'), /x-y plane/)).toBe(true);
    const fillOfMass = stellar([mass('m', [0, 0, 0], { gm: 0.5 }), star('s', [0, 0, 0]), { kind: 'orbit', of: ['m', 's'], type: 'binary', fill: 1 }]);
    expect(has(texts(fillOfMass, 'error'), /fill is of its first body/)).toBe(true);
  });

  it('finds a disk that orbits nothing', () => {
    const found = checkSetup(setup({}, [mass('a'), disk([])])).find((i) => /orbits nothing/.test(i.text));
    expect(found?.level).toBe('error');
    expect(found?.path).toBe('parts.1.about');
    expect(has(texts(setup({}, [mass('a'), disk(['ghost'])]), 'error'), /"ghost", which is not there/)).toBe(true);
  });

  it('finds more than one flow that fills the box', () => {
    const whole = Object.values(FLOWS).filter((f) => f.wholeBox).map((f) => f.name);
    expect(whole.length).toBeGreaterThan(1);
    const two = setup({}, [{ kind: 'flow', name: whole[0] }, { kind: 'flow', name: whole[1] }]);
    expect(has(texts(two, 'error'), /only one/i)).toBe(true);
    expect(has(texts(setup({}, [{ kind: 'flow', name: whole[0] }]), 'error'), /only one/i)).toBe(false);
  });

  it('finds a shape without what its kind needs', () => {
    const open = setup({}, [{ kind: 'region', shape: { type: 'box' } as never, rho: 2 }, { kind: 'obstacle', shape: { type: 'half', normal: [0, 0, 0] } }]);
    const errors = checkSetup(open).filter((i) => i.level === 'error');
    expect(errors.map((i) => i.path)).toEqual(['parts.0.shape.type', 'parts.1.shape.type']);
    expect(checkSetup(setup({}, [{ kind: 'region', shape: { type: 'box', min: [-1, -1, -1], max: [0, 1, 1] }, rho: 2 }]))).toEqual([]);
  });

  it('holds the grid to the memory budget', () => {
    const found = checkSetup(setup({}), { memory: { need: 3 * 2 ** 30, budget: 2 ** 30 } }).find((i) => /GPU memory/.test(i.text));
    expect(found?.level).toBe('error');
    expect(found?.text).toMatch(/3\.0 GB.*1\.0 GB/);
    expect(checkSetup(setup({}), { memory: { need: 2 ** 20, budget: 2 ** 30 } })).toEqual([]);
    expect(checkSetup(setup({}), { memory: null })).toEqual([]);
  });

  it('reports what the compiler throws, and never throws itself', () => {
    const twins = setup({}, [mass('a'), mass('a', [1, 0, 0])]);
    expect(has(texts(twins, 'error'), /same id/)).toBe(true);
    const hostile = [
      { ...emptySetup(), parts: [{ kind: 'bogus' }] },
      { ...emptySetup(), parts: [{ kind: 'orbit' }, { kind: 'disk' }, { kind: 'star' }, { kind: 'region' }] },
      { ...emptySetup(), domain: { units: { length: { unit: 'furlong', value: 1 } } }, physics: { G: 'units', composition: 'cheese' } },
      { ...emptySetup(), parts: [{ kind: 'flow', name: 'no such flow' }] },
    ] as unknown as SetupSpec[];
    for (const doc of hostile) {
      const out = checkSetup(doc);
      expect(out.some((i) => i.level === 'error'), JSON.stringify(doc)).toBe(true);
    }
  });

  it('builds what it can when a part cannot be built', () => {
    // A white dwarf's structure needs its equation of state's scales; the mass beside it does not.
    const spec = stellar([{ kind: 'star', id: 'wd', type: 'white-dwarf', mass: 0.6 }, mass('m', [1, 0, 0])]);
    const built = buildSetupBodies(spec);
    expect(built.bodies?.massIds).toEqual(['m']);
    const orphan = buildSetupBodies(setup({}, [mass('a'), { kind: 'orbit', of: ['a', 'gone'], type: 'binary' }]));
    expect(orphan.skipped).toEqual([1]);
    expect(orphan.bodies?.masses.length).toBe(1);
  });
});

describe('the preview', () => {
  const pair = (): NBody[] => [
    { gm: 0.5, pos: [-0.5, 0, 0], vel: [0, -0.5, 0] },
    { gm: 0.5, pos: [0.5, 0, 0], vel: [0, 0.5, 0] },
  ];

  it('closes a circular two-body orbit to a percent over one period', () => {
    const start = pair();
    const out = integrateOrbits(start, 2 * Math.PI);
    for (let i = 0; i < 2; i++) expect(Math.hypot(...out.bodies[i].pos.map((x, k) => x - start[i].pos[k]))).toBeLessThan(0.01);
    // The path is the circle: every sample half the separation from the center.
    expect(out.paths[0].length).toBeGreaterThan(100);
    for (const p of out.paths[0]) expect(Math.hypot(...p)).toBeCloseTo(0.5, 3);
    // The bodies given are left where they were.
    expect(start[0].pos).toEqual([-0.5, 0, 0]);
  });

  it('conserves energy, on an eccentric orbit too', () => {
    const e0 = orbitEnergy(pair());
    expect(e0).toBeCloseTo(-0.125, 12);
    expect(Math.abs(orbitEnergy(integrateOrbits(pair(), 2 * Math.PI).bodies) / e0 - 1)).toBeLessThan(1e-4);
    // Eccentricity 0.6 from apocenter: the step shortens toward pericenter.
    const v = 0.5 * Math.sqrt((1 - 0.6) / (1 + 0.6) / 1);
    const ecc: NBody[] = [{ gm: 0.5, pos: [-0.8, 0, 0], vel: [0, -v, 0] }, { gm: 0.5, pos: [0.8, 0, 0], vel: [0, v, 0] }];
    const e1 = orbitEnergy(ecc);
    expect(Math.abs(orbitEnergy(integrateOrbits(ecc, 2 * Math.PI).bodies) / e1 - 1)).toBeLessThan(1e-3);
  });

  it('holds a fixed body still and lets a massless one pull on nothing', () => {
    const out = integrateOrbits([{ gm: 1, pos: [0, 0, 0], vel: [0, 0, 0], fixed: true }, { gm: 1, pos: [1, 0, 0], vel: [0, 1, 0], massless: true }], 2 * Math.PI);
    expect(out.bodies[0].pos).toEqual([0, 0, 0]);
    expect(Math.hypot(...out.bodies[1].pos)).toBeCloseTo(1, 3);
    expect(integrateOrbits([], 1).paths).toEqual([]);
    expect(integrateOrbits(pair(), 0).steps).toBe(0);
  });

  it('draws its scene from the document alone', () => {
    const scene = sceneOf(setup({ domain: { ndim: 3, n: 64, box: 4, bc: { lo: [0, 1, 2], hi: [0, 1, 3] } } }, [
      mass('a', [0, 0, 0], { gm: 0.5 }), mass('b', [0, 0, 0], { gm: 0.5 }), mass('c', [1.5, 0, 0], { gm: 1e-3 }),
      { kind: 'orbit', of: ['a', 'b'], type: 'binary', separation: 1 }, disk(['a', 'b']),
      { kind: 'region', shape: { type: 'sphere', radius: 0.2 }, rho: 2 },
    ]));
    expect(scene.faces).toEqual({ lo: [0, 1, 2], hi: [0, 1, 3] });
    expect(scene.bodies.map((b) => [b.id, b.part, b.draggable])).toEqual([['a', 0, false], ['b', 1, false], ['c', 2, true]]);
    // The orbit placed the pair half a separation either side of the center.
    expect(scene.bodies[0].pos[0]).toBeCloseTo(-0.5, 12);
    expect(scene.bodies[1].soft).toBe(0.2);
    expect(scene.disks[0].gm).toBeCloseTo(1, 12);
    expect(scene.shapes.length).toBe(1);
    // With no dynamical time given: about the period of an orbit as wide as the bodies are apart.
    expect(guessTime(scene)).toBeGreaterThan(2 * Math.PI);
    expect(sceneOf({ ...emptySetup(), parts: [{ kind: 'bogus' }] } as unknown as SetupSpec).bodies).toEqual([]);
  });
});

describe('the library of setups', () => {
  function fake(initial?: string): SetupStore & { data: Map<string, string> } {
    const data = new Map<string, string>();
    if (initial !== undefined) data.set(LIBRARY_KEY, initial);
    return { data, getItem: (k) => data.get(k) ?? null, setItem: (k, v) => void data.set(k, v) };
  }
  const doc = setup({ name: 'Mine', physics: { viscosity: 0.01 } }, [mass('a')]);

  it('saves, lists, reads back, renames and removes', () => {
    const store = fake();
    expect(listSetups(store)).toEqual([]);
    expect(saveSetup('  My   binary ', doc, { store })).toBe('My binary');
    expect(saveSetup('Other', doc, { store })).toBe('Other');
    expect(listSetups(store)).toEqual(['My binary', 'Other']);
    const got = getSetup('My binary', store)!;
    expect(got.notes).toEqual([]);
    expect(got.spec).toEqual({ ...doc, name: 'My binary' });
    // A name that is taken gets a number, unless the entry is to be replaced.
    expect(saveSetup('Other', doc, { store })).toBe('Other (2)');
    expect(saveSetup('Other', setup({}), { store, replace: true })).toBe('Other');
    expect(getSetup('Other', store)!.spec.parts).toEqual([]);
    expect(saveSetup('', doc, { store })).toBe('Untitled setup');
    expect(renameSetup('My binary', 'Renamed', store)).toBe('Renamed');
    expect(listSetups(store)).toEqual(['Renamed', 'Other', 'Other (2)', 'Untitled setup']);
    expect(getSetup('Renamed', store)!.spec.name).toBe('Renamed');
    expect(renameSetup('Renamed', 'Other', store)).toBe('Other (3)');
    expect(renameSetup('nothing', 'x', store)).toBeNull();
    expect(removeSetup('Other', store)).toBe(true);
    expect(removeSetup('Other', store)).toBe(false);
    expect(listSetups(store)).toEqual(['Other (3)', 'Other (2)', 'Untitled setup']);
    expect(getSetup('Other', store)).toBeNull();
  });

  it('reads documents back through the codec', () => {
    const store = fake(JSON.stringify({ odd: { ...doc, surprise: 1, physics: { cfl: 7 } }, broken: { format: 'something else' }, text: 'not a document' }));
    expect(listSetups(store)).toEqual(['odd', 'broken']);
    const got = getSetup('odd', store)!;
    expect(got.spec.physics?.cfl).toBe(1);
    expect(got.notes.length).toBe(2);
    expect(getSetup('broken', store)).toBeNull();
  });

  it('survives a corrupt store, a missing one, and one that throws', () => {
    for (const bad of ['{not json', '[1, 2]', '"text"', 'null', '']) {
      const store = fake(bad);
      expect(listSetups(store), bad).toEqual([]);
      expect(getSetup('x', store)).toBeNull();
      expect(removeSetup('x', store)).toBe(false);
      // Saving starts the library again.
      expect(saveSetup('Mine', doc, { store })).toBe('Mine');
      expect(listSetups(store)).toEqual(['Mine']);
    }
    expect(listSetups(null)).toEqual([]);
    expect(saveSetup('Mine', doc, { store: null })).toBeNull();
    const refuses: SetupStore = {
      getItem: () => {
        throw new Error('storage is off');
      },
      setItem: () => {
        throw new Error('storage is full');
      },
    };
    expect(listSetups(refuses)).toEqual([]);
    expect(getSetup('Mine', refuses)).toBeNull();
    expect(saveSetup('Mine', doc, { store: refuses })).toBeNull();
    expect(renameSetup('a', 'b', refuses)).toBeNull();
    expect(removeSetup('a', refuses)).toBe(false);
    // No browser here at all: the default store is none.
    expect(listSetups()).toEqual([]);
  });
});

describe('shapes of a group', () => {
  const forms = (path: string) => {
    const c = OPTION_BY_PATH[path].control;
    if (c.type !== 'group' || !c.forms) throw new Error(`${path} has no shapes`);
    return c.forms;
  };

  it('tells units by mass from units by density and velocity', () => {
    expect(formOf(forms('domain.units'), presetSpec('detonation-co')!.domain!.units).value).toBe('flow');
    expect(formOf(forms('domain.units'), presetSpec('polytrope')!.domain!.units).value).toBe('mass');
    expect(formOf(forms('domain.units'), undefined).value).toBe('mass');
  });

  it('asks the network, not fuel to ash burning, for its 13 species and physical units', () => {
    const arrhenius = setup({ physics: { eos: 'ideal', species: ['fuel', 'ash'], burn: { fuel: 'fuel', ash: 'ash', q: 50, ea: 25, k: 1 } } });
    expect(texts(arrhenius, 'error')).toEqual([]);
    const network = setup({ physics: { eos: 'ideal', species: ['fuel', 'ash'], burn: { network: 'aprox13' } } });
    expect(has(texts(network, 'error'), /Network \(aprox13\): needs The 13 species/)).toBe(true);
  });

  it('refuses fuel to ash burning where the species are nuclides that set the equation of state', () => {
    const spec = setup({ physics: { eos: 'ideal', species: ['he4', 'c12'], burn: { fuel: 'he4', ash: 'c12', q: 50, ea: 25, k: 1 } } });
    expect(has(texts(spec, 'error'), /Fuel to ash \(Arrhenius\): not available where every species is a nuclide/)).toBe(true);
  });

  it('wants fuel to ash burning to name species the gas carries', () => {
    const spec = setup({ physics: { eos: 'ideal', species: ['he4'], burn: { fuel: 'fuel', ash: 'ash', q: 50, ea: 25, k: 1 } } });
    const errors = texts(spec, 'error');
    expect(has(errors, /its fuel, "fuel", is not a species/)).toBe(true);
    expect(has(errors, /its ash, "ash", is not a species/)).toBe(true);
  });

  it('greys the refinement menu under a reference state, and says why', () => {
    const spec = setup({ physics: { eos: 'ideal', reference: 'column' } });
    const o = OPTION_BY_PATH['domain.amr'];
    expect(o.excludes?.some((r) => r.fact === 'physics.reference')).toBe(true);
    expect(has(texts({ ...spec, domain: { ...spec.domain, amr: 2 } }, 'error'), /Refinement: not with a reference state/)).toBe(true);
    expect(has(texts({ ...spec, domain: { ...spec.domain, amr: 0 } }, 'error'), /Refinement: not with a reference state/)).toBe(false);
  });
});
