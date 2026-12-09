// Two slabs of an ANEOS material (the run's own) meeting head on at x = 0, each at the impact
// speed: the symmetric impact, as in a flyer-plate experiment on a sample of the flyer's own
// material, which is a shock driven into a wall at that speed. Two shocks run out from the
// middle at u_s - u_p, and the material between them is at rest, in the state of the principal
// Hugoniot from the starting state for particle speed u_p (src/eos/aneos.ts aneosHugoniot; GPU
// test aneos-hugoniot runs the same against a wall). Physical units: the speed in km/s, the
// starting density in g/cm^3 and temperature in kelvin, made code units by the setup's own.
import { toCode } from '../../../units/units';
import type { FlowDef } from '../flow';

interface Params {
  speed: number;
  rho0: number;
  T0: number;
}

const shock: FlowDef<Params> = {
  name: 'aneos-shock',
  label: 'Planar impact of a material on itself',
  tip: 'Two slabs of the run’s ANEOS material meeting head on at x = 0, each at the impact speed, from one density and temperature: two shocks run out from the middle, and the material between them is at rest at the pressure of its Hugoniot (a flyer-plate experiment on a sample of the flyer’s own material). Needs physical units and the ANEOS equation of state. A run of two materials is the first of them',
  wholeBox: true,
  requires: [{ fact: 'units.own' }, { fact: 'physics.eos', is: 'aneos', reason: 'The material is an ANEOS table' }],
  fields: {
    speed: { label: 'Impact speed (km/s)', default: 4, min: 0.1, max: 40, factor: 1.25, tip: 'The speed of each slab toward the middle, in km/s: the particle speed behind the shocks. Rock is shock-melted from about 5 km/s and vaporized in part above about 10' },
    rho0: { label: 'Density (g/cm³)', default: 3.35, min: 0.5, max: 20, factor: 1.1, tip: 'Density of the material at the start, in g/cm^3: pyrolite’s reference solid is 3.35, forsterite’s 3.22, the iron alloy’s 7.51 and water’s liquid 1' },
    T0: { label: 'Temperature (K)', default: 298, min: 60, max: 5000, factor: 1.25, tip: 'Temperature of the material at the start, in kelvin' },
  },
  // Rock at GPa, in units far from these, can be past the GPU's 32-bit numbers.
  issues: (ctx, p) => {
    if (!ctx.units) return null;
    const rho = toCode(ctx.units, 'density', p.rho0 * 1e3);
    const v = toCode(ctx.units, 'velocity', p.speed * 1e3);
    const worst = Math.max(rho, 1 / rho, v, 1 / v, rho * v * v, 1 / (rho * v * v));
    return worst > 1e15 ? `in these units the material's density is ${rho.toPrecision(2)} and its speed ${v.toPrecision(2)} code units: too far from 1 for the GPU's 32-bit numbers: choose units nearer the material's (1000 km and 1.5e22 kg give densities near 1 and speeds in km/s)` : null;
  },
  init: (ctx, p) => {
    const units = ctx.units;
    if (!units) throw new Error('the planar impact needs physical units (domain.units)');
    const eos = ctx.eos;
    if (eos.kind !== 'aneos') throw new Error('the planar impact needs the ANEOS equation of state');
    const rho = toCode(units, 'density', p.rho0 * 1e3);
    const v = toCode(units, 'velocity', p.speed * 1e3);
    const pressure = eos.pressure(rho, eos.eintFromT(rho, p.T0 / eos.params.helmT));
    const left = { rho, vx: v, vy: 0, vz: 0, p: pressure, s: 1 };
    const right = { ...left, vx: -v, s: 0 };
    return (x) => (x < 0 ? left : right);
  },
};

export const flows = [shock];
