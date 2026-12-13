// Two fuzzy dark matter solitons, at rest, merging under their own gravity: the
// soliton_binary_merger example of jaxion (examples/soliton_binary_merger), in its units
// (kpc, km/s, Msun). Each soliton has the profile Schive et al. (2014) fit to the cores of
// their cosmological halos,
//   rho(r) = 1.9e7 m22^-2 rc^-4 / (1 + 0.091 (r / rc)^2)^8   Msun / kpc^3, rc in kpc,
// and the wavefunction is the square root of their summed density, with a phase that jumps
// by `phase` across the plane between them (jaxion flips its sign: a phase of pi). Out of
// phase, the solitons cannot pass through one another's middle: a node stays between them.
import { mPerHbar } from '../../../fdm/units';
import type { FlowDef } from '../flow';

/** Density of a soliton of core radius rc (kpc) at radius r (kpc), in Msun / kpc^3. */
export const solitonDensity = (r: number, rc: number, m22: number): number =>
  1.9e7 / (m22 * m22 * rc ** 4) / (1 + 0.091 * (r / rc) ** 2) ** 8;

interface SolitonPair {
  m22: number;
  rc: number;
  sep: number;
  phase: number;
}

/** The initial wavefunction (real, imaginary) at a point relative to the box center. */
export function solitonPair(q: SolitonPair) {
  const half = 0.5 * q.sep;
  const ph = Math.PI * q.phase;
  const [c, s] = [Math.cos(ph), Math.sin(ph)];
  return (x: number, y: number, z: number): [number, number] => {
    const yz = y * y + z * z;
    const rho = solitonDensity(Math.sqrt((x + half) ** 2 + yz), q.rc, q.m22) + solitonDensity(Math.sqrt((x - half) ** 2 + yz), q.rc, q.m22);
    const a = Math.sqrt(rho);
    // The left half carries the phase; the right half is real and positive.
    return x > 0 ? [a, 0] : [a * c, a * s];
  };
}

const solitonBinary: FlowDef<SolitonPair> = {
  name: 'soliton-binary',
  label: 'Soliton binary (fuzzy dark matter)',
  tip: 'Two solitons of ultralight bosons at rest along x, with the core profile of Schive et al. (2014) and a phase jump between them. The run evolves their wavefunction under the Schrödinger-Poisson equations (fdm/fdm_run.ts) in the units of jaxion: kpc, km/s and solar masses, with G = 4.30241e-6.',
  wholeBox: true,
  requires: [
    { fact: 'domain.ndim', is: 3, reason: 'The wavefunction is evolved on a 3D grid' },
    { fact: 'physics.gravity', is: 'periodic', reason: 'The potential is solved by FFT: periodic self-gravity' },
  ],
  excludes: [
    { fact: 'mesh.adaptive', reason: 'The spectral solver needs a uniform grid' },
    { fact: 'quantum.blocked', reason: 'Fuzzy dark matter evolves a wavefunction alone on a periodic Cartesian cube, in jaxion’s units (no gas physics, units, mirrors or other parts)' },
  ],
  fields: {
    m22: { label: 'Boson mass m22', default: 1, min: 0.1, max: 10, factor: 2, tip: 'Mass of the boson in units of 1e-22 eV. Waves and solitons shrink as it grows' },
    rc: { label: 'Core radius (kpc)', default: 0.2, min: 0.05, max: 2, factor: 1.25, tip: 'Core radius of each soliton, where its density is half the central value. The mass of a soliton goes as 1 / (m22² rc)' },
    sep: { label: 'Separation (kpc)', default: 3, min: 0, max: 8, step: 0.5, tip: 'Distance between the centers of the solitons, along x' },
    phase: { label: 'Phase (π)', default: 1, min: 0, max: 2, step: 0.25, tip: 'Phase difference between the halves of the box, in units of π. 1 (jaxion’s choice) puts the solitons out of phase; 0 lets them merge into one' },
  },
  // As gas: the density at rest. The run itself evolves the wavefunction.
  init: (_ctx, q) => {
    const psi = solitonPair(q);
    return (x, y, z) => {
      const [re, im] = psi(x, y, z);
      return { rho: re * re + im * im, vx: 0, vy: 0, vz: 0, p: 0, s: 0 };
    };
  },
  quantum: (_ctx, q) => ({ mPerHbar: mPerHbar(q.m22), psi: solitonPair(q) }),
};

export const flows = [solitonBinary];
