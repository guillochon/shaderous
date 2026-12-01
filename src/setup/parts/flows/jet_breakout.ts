// A relativistic jet breaking out of a star (plans/special-relativity.md, "Spherical runs"): a
// 2D spherical (r, theta) run with special relativity, as such runs are usually made (Zhang,
// Woosley & MacFadyen 2003; Mizuta et al. 2006; Morsony, Lazzati & Begelman 2007). A star at rest
// of radius R with density rho_s (r / R)^-n (1 - r / R)^m, cold (p = f rho), in a thin cold medium;
// a hot jet held at its base in a cone of half-opening theta_0 about the z axis (both poles when
// bipolar), moving out along r at Lorentz factor W_0 with specific enthalpy h_0, so that it can
// reach W_0 h_0 once its heat has turned into motion. No gravity: the jet is far above escape
// speed, and Newtonian gravity with relativistic gas is not consistent.
// Positions come as (R, z) and velocities go out as (v_R, v_z, v_phi), as for every part of a
// spherical run (setup/spec.ts DomainSpec.geometry). In a 3D spherical run (plans/spherical-3d.md)
// they are Cartesian (x, y, z), and the jet goes along +x, on the grid's equator, its poles cut out. A run with species named jet, star or medium
// gets each where it starts (passive tracers, which mix in the cocoon).
import type { FlowDef } from '../flow';

interface Breakout {
  rStar: number;
  rhoStar: number;
  slope: number;
  edge: number;
  pStar: number;
  rhoOut: number;
  thetaJet: number;
  rJet: number;
  lorentz: number;
  enthalpy: number;
  rhoJet: number;
  bipolar: boolean;
}

const breakout: FlowDef<Breakout & Record<string, number | boolean>> = {
  name: 'jet-breakout',
  label: 'Relativistic jet breaking out of a star',
  tip: 'For a spherical (r, theta) run with special relativity: a cold star at rest, its density falling as a power of r and to nothing at its surface, in thin gas; a hot relativistic jet held in a cone about the z axis at the star’s center, which bores through the star, inflates a cocoon and breaks out of its surface. With species named jet, star and medium, each marks the gas that starts there.',
  wholeBox: true,
  requires: [
    { fact: 'domain.geometry', is: 'spherical', reason: 'A jet from a star’s center: for a spherical (r, theta) run' },
    { fact: 'physics.relativity', is: 'special', reason: 'The jet is relativistic: turn on special relativity' },
  ],
  fields: {
    rStar: { label: 'Star radius', default: 1, min: 1e-3, max: 1e6, factor: 1.25, tip: 'Radius of the star (c = 1: in light-seconds if the time unit is a second)' },
    rhoStar: { label: 'Star density at its radius scale', default: 1, min: 1e-12, max: 1e12, factor: 2, tip: 'rho_s in rho = rho_s (r / R)^-n (1 - r / R)^m' },
    slope: { label: 'Density slope n', default: 2, min: 0, max: 3, step: 0.25, tip: 'The power the density falls with inside the star, rho ~ r^-n (n = 2 to 2.5 for the stripped cores of long gamma-ray bursts’ progenitors)' },
    edge: { label: 'Edge power m', default: 3, min: 0, max: 6, step: 0.5, tip: 'How the density goes to nothing at the surface, (1 - r / R)^m' },
    pStar: { label: 'Star pressure / density', default: 1e-3, min: 1e-8, max: 1, factor: 2, tip: 'The star is cold: p = this times rho (a sound speed of about its square root)' },
    rhoOut: { label: 'Density outside', default: 1e-6, min: 1e-14, max: 1, factor: 2, tip: 'Density of the medium around the star, and the least the star’s profile is given (its pressure the same fraction of it as the star’s)' },
    thetaJet: { label: 'Opening half-angle (degrees)', default: 10, min: 1, max: 45, step: 1, tip: 'Half-opening of the cone the jet is held in at the base' },
    rJet: { label: 'Nozzle radius', default: 0.05, min: 1e-4, max: 0.5, factor: 1.25, tip: 'The jet is held in the cone out to this radius (keep it a few cells past the inner radius)' },
    lorentz: { label: 'Lorentz factor at the base', default: 5, min: 1.01, max: 49, step: 0.5, tip: 'W_0 of the jet as it is held (the speed limit is 50)' },
    enthalpy: { label: 'Specific enthalpy at the base', default: 5, min: 1, max: 100, step: 0.5, tip: 'h_0 = 1 + Gamma / (Gamma - 1) p / rho: the heat the jet carries per rest mass, which accelerates it as it expands, toward W_0 h_0 (capped at 50 by the speed limit)' },
    rhoJet: { label: 'Jet density', default: 1, min: 1e-12, max: 1e6, factor: 2, tip: 'Proper density of the jet as it is held: with W_0 and h_0 it sets its power, 2 pi (1 - cos theta_0) r^2 rho h W^2 v per pole' },
    bipolar: { label: 'Both poles', default: true, tip: 'A jet along -z as well as along +z' },
  },
  init: (ctx, q) => {
    const gamma = ctx.eos.params.gamma;
    // Mass fractions of the species jet, star and medium, where the run has them (others 0).
    const names = ctx.species ?? [];
    const tracers = ['jet', 'star', 'medium'].some((k) => names.includes(k));
    const X = (which: string) => (tracers ? names.map((k) => (k === which ? 1 : 0)) : undefined);
    const th0 = (q.thetaJet * Math.PI) / 180;
    const W0 = q.lorentz;
    const v0 = Math.sqrt(1 - 1 / (W0 * W0));
    // p from h: h = 1 + gamma / (gamma - 1) p / rho
    const pJet = ((q.enthalpy - 1) * q.rhoJet * (gamma - 1)) / gamma;
    const star = (r: number) => {
      const inside = r < q.rStar ? q.rhoStar * Math.pow(Math.max(r, 1e-12) / q.rStar, -q.slope) * Math.pow(1 - r / q.rStar, q.edge) : 0;
      return Math.max(inside, q.rhoOut);
    };
    // 3D: the jet along +x, its velocity along r as in 2D (the grid holds only x > 0: one jet).
    if (ctx.ndim === 3)
      return (x, y, z) => {
        const r = Math.hypot(x, y, z);
        const th = Math.atan2(Math.hypot(y, z), x);
        if (th < th0 && r <= q.rJet) {
          const k = v0 / Math.max(r, 1e-30);
          return { rho: q.rhoJet, vx: k * x, vy: k * y, vz: k * z, p: pJet, s: 1, fixed: true, X: X('jet') };
        }
        const rho = star(r);
        return { rho, vx: 0, vy: 0, vz: 0, p: q.pStar * rho, s: 0, X: X(r < q.rStar ? 'star' : 'medium') };
      };
    return (R, z) => {
      const r = Math.hypot(R, z);
      // angle from the +z axis
      const th = Math.atan2(R, z);
      const inCone = th < th0 || (q.bipolar && th > Math.PI - th0);
      if (inCone && r <= q.rJet) {
        const s = Math.sin(th);
        const c = Math.cos(th);
        return { rho: q.rhoJet, vx: v0 * s, vy: v0 * c, vz: 0, p: pJet, s: 1, fixed: true, X: X('jet') };
      }
      const rho = star(r);
      return { rho, vx: 0, vy: 0, vz: 0, p: q.pStar * rho, s: 0, X: X(r < q.rStar ? 'star' : 'medium') };
    };
  },
};

export const flows = [breakout];
