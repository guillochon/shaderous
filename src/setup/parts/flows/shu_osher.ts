// Shu & Osher's shock-entropy wave interaction (1989, problem 8): a Mach 3 shock running into
// gas whose density varies as a sine at a uniform pressure. Behind the shock the density wave is
// compressed into short waves and the shock is wrinkled by them, so the run shows how many cells
// a scheme needs to keep the short waves that a diffusive one smears flat.
//
// The state behind the shock is the Rankine-Hugoniot state of a shock at Mach `mach` running
// into gas at rest at (rho, p) = (1, 1). At Mach 3 and gamma 1.4 it is the problem's usual
// (3.857143, 2.629369, 10.33333).
import type { FlowDef } from '../flow';

/** The gas behind a shock at Mach `mach` running toward +x into gas at rest at (rho, p) = (1, 1). */
export function shuOsherPostShock(mach: number, gamma: number): { rho: number; u: number; p: number } {
  const m2 = mach * mach;
  const c = Math.sqrt(gamma);
  const rho = ((gamma + 1) * m2) / ((gamma - 1) * m2 + 2);
  const p = (2 * gamma * m2 - (gamma - 1)) / (gamma + 1);
  // The shock runs at mach * c; in its frame the mass flux is the same on both sides.
  const u = mach * c * (1 - 1 / rho);
  return { rho, u, p };
}

const shuOsher: FlowDef<{ mach: number; amp: number; k: number; at: number }> = {
  name: 'shu-osher',
  label: 'Shock meeting a density wave',
  tip: 'A shock running toward +x from x = at into gas at rest at pressure 1 whose density is 1 + amp sin(k x) (Shu & Osher 1989). The gas behind the shock is the Rankine-Hugoniot state for the shock’s Mach number and the gas’s gamma. The passive scalar marks the shocked gas.',
  wholeBox: true,
  requires: [{ fact: 'physics.eos', is: 'ideal', reason: 'The state behind the shock is that of an ideal gas' }],
  fields: {
    mach: { label: 'Shock Mach number', default: 3, min: 1.01, max: 100, factor: 1.1, tip: 'Mach number of the shock against the gas ahead of it at density 1 and pressure 1' },
    amp: { label: 'Wave amplitude', default: 0.2, min: 0, max: 0.9, step: 0.05, tip: 'Amplitude of the sine in density ahead of the shock, a fraction of the mean density 1' },
    k: { label: 'Wavenumber', default: 5, min: 0.1, max: 100, factor: 1.25, tip: 'Wavenumber of the sine, in radians per code length: a wavelength of 2 pi / k' },
    at: { label: 'Shock position', default: -4, min: -1e6, max: 1e6, step: 0.5, tip: 'Where the shock starts along x, in code lengths from the box’s center' },
  },
  init: (ctx, q) => {
    const behind = shuOsherPostShock(q.mach, ctx.eos.params.gamma);
    return (x) =>
      x < q.at
        ? { rho: behind.rho, vx: behind.u, vy: 0, vz: 0, p: behind.p, s: 1 }
        : { rho: 1 + q.amp * Math.sin(q.k * x), vx: 0, vy: 0, vz: 0, p: 1, s: 0 };
  },
};

export const flows = [shuOsher];
