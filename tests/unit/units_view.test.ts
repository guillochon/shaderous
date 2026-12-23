import { describe, expect, it } from 'vitest';
import { FIELD_MENU, FIELDS, MASS_FRACTION_FIELD } from '../../src/problems/types';
import { airMeasure, fieldMeasure, readout } from '../../src/ui/units_view';
import { TDE_UNITS } from '../../src/presets/names';
import { COMPOSITIONS, meanMolecularWeight } from '../../src/units/composition';
import { displayLabel, kelvinPerCodeT, unitOf } from '../../src/units/units';

describe('unit readouts', () => {
  it('assigns a measure to every view field', () => {
    expect(FIELDS.length).toBe(58);
    // The height of the level that a planet's air is cut at, in km (of its pressure, hPa): the air's own measures.
    expect(airMeasure(55, false)).toEqual({ unit: 'km', scale: 1 });
    expect(airMeasure(55, true)).toEqual({ unit: 'hPa', scale: 1000 });
    expect(airMeasure(4, false)).toBe('velocity');
    // Moist air's vapor and rain.
    expect(airMeasure(56, false)).toEqual({ unit: 'g/kg', scale: 1 });
    expect(airMeasure(57, false)).toEqual({ unit: 'mm/day', scale: 1 });
    // A globe's potential vorticity, a rate over a depth in units of the mean.
    expect(fieldMeasure(54, 2)).toBe('rate');
    // A box past three dimensions: the velocity along w, v, u.
    for (const f of [50, 51, 52]) expect(fieldMeasure(f, 5 / 3)).toBe('velocity');
    // Fuzzy dark matter's phase, in radians.
    expect(fieldMeasure(53, 5 / 3)).toBeNull();
    // An evolving metric's fields, in units of G = c = 1.
    for (const f of [43, 44, 45, 46, 47, 48, 49]) expect(fieldMeasure(f, 5 / 3)).toBeNull();
    // Relativity's magnetization, energy and angular momentum, in units of c = 1.
    for (const f of [40, 41, 42]) expect(fieldMeasure(f, 5 / 3)).toBeNull();
    // The Lorentz factor, a pure number.
    expect(fieldMeasure(37, 5 / 3)).toBeNull();
    // Burning's heating rate, per unit volume as the cooling's.
    expect(fieldMeasure(30, 5 / 3)).toBe('powerDensity');
    // The MRI quality factors are pure numbers.
    expect(fieldMeasure(28, 5 / 3)).toBeNull();
    expect(fieldMeasure(29, 5 / 3)).toBeNull();
    expect(fieldMeasure(21, 5 / 3)).toBeNull();
    expect(fieldMeasure(25, 5 / 3)).toBeNull();
    expect(fieldMeasure(18, 5 / 3)).toBe('time');
    expect(fieldMeasure(0, 5 / 3)).toBe('density');
    expect(fieldMeasure(1, 5 / 3)).toBe('temperature');
    expect(fieldMeasure(17, 5 / 3)).toBeNull();
    // Entropy p / rho^gamma: for gamma = 1 it is a specific energy.
    expect(fieldMeasure(9, 1)).toEqual([0, 2, -2]);
  });

  it('lists every field exactly once in the grouped menu', () => {
    // The mass fraction is listed per species, in a group of its own.
    const listed = FIELD_MENU.flatMap((g) => g.fields).sort((a, b) => a - b);
    expect(listed).toEqual(FIELDS.map((_, i) => i).filter((i) => i !== MASS_FRACTION_FIELD));
  });

  it('shows code values unchanged without units or in code', () => {
    const r = readout(undefined, undefined, 'cgs');
    expect(r.physical).toBe(false);
    expect(r.fmt(2, 'density')).toBe('2.00');
    expect(readout(TDE_UNITS, COMPOSITIONS.solar, 'code').label('density')).toBe('');
  });

  it('converts with the problem units', () => {
    const r = readout(TDE_UNITS, COMPOSITIONS.solar, 'cgs');
    expect(r.scale('density')).toBeCloseTo(unitOf(TDE_UNITS, 'density') * 1e-3, 12);
    expect(r.label('density')).toBe('g/cm³');
    expect(r.scale('temperature')).toBeCloseTo(kelvinPerCodeT(TDE_UNITS, meanMolecularWeight(COMPOSITIONS.solar)), 3);
    expect(r.label('temperature')).toBe('K');
    expect(r.scale(null)).toBe(1);
    expect(r.fmt(1, 'time')).toMatch(/ s$/);
  });

  it('labels a bare dimension from its exponents', () => {
    expect(displayLabel(TDE_UNITS, [1, -4, 0], 'si')).toBe('kg m⁻⁴');
    expect(displayLabel(TDE_UNITS, [-2 / 3, 4, -2], 'cgs')).toBe('g⁻⁰·⁶⁷ cm⁴ s⁻²');
  });
});
