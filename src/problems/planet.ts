// Planets: layered bodies of ANEOS materials (eos/aneos.ts) in hydrostatic balance, for giant
// impacts. A planet is given by its mass, its layers from the center out (a material and its
// share of the mass each) and the temperature of its surface. Each layer lies along its own
// adiabat, as a convecting mantle or core does and as the published impact calculations start
// theirs (Kegerreis et al. 2019; Ruiz-Bonilla et al. 2021): the adiabat of the tables as the
// hydro reads them, de = p / rho^2 drho, so a layer displaced whole stays on it. Where two
// layers meet, the pressure and the temperature are continuous and the density jumps.
//
// The structure is integrated inward from the surface, where the pressure is 1 GPa or a
// hundredth of the central pressure if that is less, for a trial radius; the radius is the one
// at which the mass runs out exactly at the center.
import { ASTRO, SI } from '../units/constants';
import { gravityUnits } from '../units/units';
import { ANEOS_RHO_MAX, aneosFromE, aneosFromP, aneosFromT, type AneosTable } from '../eos/aneos';
import type { Barotrope } from './settle';

/** Earth's mass (kg) and radius (m), the units a planetary setup is written in. */
export const EARTH = { mass: ASTRO.Mearth, radius: ASTRO.Rearth };
/** Code units of the planetary presets: Earth radii and Earth masses, with G = 1 (805.5 s, 7.91 km/s, 23.1 g/cm^3). */
export const PLANET_UNITS = gravityUnits('Earth', EARTH.radius, EARTH.mass);

/** A layer: which of the table's materials (its mass fraction of the second: 0 or 1), and its share of the planet's mass. */
export interface PlanetLayer {
  xb: number;
  fraction: number;
}

/** A planet's structure, cgs, from the center out. */
export interface Planet {
  /** radius (cm), mass (g) and central density (g/cm^3) */
  R: number;
  M: number;
  rhoc: number;
  /** samples from the center out: radius, density, pressure, temperature, and which layer */
  r: Float64Array;
  rho: Float64Array;
  p: Float64Array;
  T: Float64Array;
  layer: Int32Array;
  /** the pressure at which the structure starts, at its surface (dyn/cm^2) */
  pSurface: number;
  /** density, pressure and layer at a radius (zero density outside) */
  at(r: number): { rho: number; p: number; T: number; layer: number };
}

const G = SI.G * 1e3; // cm^3 / (g s^2)
/**
 * Pressure at which the integration starts, dyn/cm^2, at most: 1 GPa, some 30 km down in the
 * Earth. The table's cell that holds a material's edge (from its vapor dome into the condensed
 * phase) is soft, the pressure rising from nothing across it, and a structure started there would
 * be integrating the table's interpolation.
 *
 * In a small body 1 GPa is much of the weight: Pluto's center is at about 1.3 GPa. The structure
 * then sits under a load that nothing on the grid holds up, and the settled planet came out far
 * from it (the rock core of the icy world at the pressure of its edge throughout, six times the
 * ice's above it). So the start is also at most P_SURFACE_SHARE of the central pressure.
 */
const P_SURFACE = 1e10;
const P_SURFACE_SHARE = 0.01;

/** The density at which a material has pressure p at temperature T: its condensed branch, by bisection. */
export function densityAt(t: AneosTable, xb: number, p: number, T: number, lo = 0.3, hi = 60): number {
  for (let k = 0; k < 70; k++) {
    const mid = Math.sqrt(lo * hi);
    if (aneosFromT(t, mid, T, xb).p > p) hi = mid;
    else lo = mid;
  }
  return Math.sqrt(lo * hi);
}

interface Trial {
  /** mass left at the center (positive: the radius is too small), or minus the radius at which it ran out */
  left: number;
  r: number[];
  rho: number[];
  p: number[];
  T: number[];
  layer: number[];
}

function integrate(t: AneosTable, layers: readonly PlanetLayer[], M: number, Ts: number, R: number, steps: number, pS: number): Trial {
  const out: Trial = { left: 0, r: [], rho: [], p: [], T: [], layer: [] };
  // Mass inside each layer's outer edge, from the outermost in.
  const edges: number[] = [];
  let acc = 0;
  for (const l of layers) edges.push((acc += l.fraction * M));
  let li = layers.length - 1;
  let xb = layers[li].xb;
  let rho = densityAt(t, xb, pS, Ts);
  let e = aneosFromT(t, rho, Ts, xb).e;
  let m = M;
  let r = R;
  const h = R / steps;
  // d(m, rho, e)/dr along the adiabat: drho/dr = (dp/dr) / (dp/drho)_s, de/dr = (p / rho^2) drho/dr.
  // The pressure's slope along the adiabat is taken from the table by differences along it, not
  // from the equation of state's sound speed: that is the thermodynamic one, which differs from
  // the slope of the table's own adiabat by a few percent where ANEOS is not consistent with a
  // free energy, and a structure integrated with it is not in balance with the pressures the
  // hydro reads (a Mars-mass body's center came out a quarter too slack).
  const rhs = (r_: number, m_: number, rho_: number, e_: number): [number, number, number] => {
    const s = aneosFromE(t, rho_, e_, xb);
    const h = 1e-4;
    const de = (s.p / rho_) * h;
    const slope = (aneosFromE(t, rho_ * (1 + h), e_ + de, xb).p - aneosFromE(t, rho_ * (1 - h), e_ - de, xb).p) / (2 * h * rho_);
    const dr = (-G * Math.max(m_, 0) * rho_) / (r_ * r_ * Math.max(slope, 1e8));
    return [4 * Math.PI * r_ * r_ * rho_, dr, (s.p / (rho_ * rho_)) * dr];
  };
  const push = () => {
    const s = aneosFromE(t, rho, e, xb);
    out.r.push(r);
    out.rho.push(rho);
    out.p.push(s.p);
    out.T.push(s.T);
    out.layer.push(li);
  };
  push();
  for (let k = 0; k < steps - 1; k++) {
    // RK4, inward.
    const k1 = rhs(r, m, rho, e);
    const k2 = rhs(r - h / 2, m - (h / 2) * k1[0], rho - (h / 2) * k1[1], e - (h / 2) * k1[2]);
    const k3 = rhs(r - h / 2, m - (h / 2) * k2[0], rho - (h / 2) * k2[1], e - (h / 2) * k2[2]);
    const k4 = rhs(r - h, m - h * k3[0], rho - h * k3[1], e - h * k3[2]);
    m -= (h / 6) * (k1[0] + 2 * k2[0] + 2 * k3[0] + k4[0]);
    rho -= (h / 6) * (k1[1] + 2 * k2[1] + 2 * k3[1] + k4[1]);
    e -= (h / 6) * (k1[2] + 2 * k2[2] + 2 * k3[2] + k4[2]);
    r -= h;
    // Pressed past anything the tables hold: the radius is far too small, and the mass left at
    // this depth is being crushed by its own weight.
    if (!(rho < 0.5 * ANEOS_RHO_MAX)) {
      out.left = Math.max(m, 1);
      return out;
    }
    if (!(m > 0)) {
      out.left = -r;
      return out;
    }
    // Into the next layer down: the same pressure and temperature in its material.
    while (li > 0 && m < edges[li - 1]) {
      const s = aneosFromE(t, rho, e, xb);
      li--;
      xb = layers[li].xb;
      rho = densityAt(t, xb, s.p, s.T);
      e = aneosFromT(t, rho, s.T, xb).e;
    }
    push();
  }
  out.left = m;
  return out;
}

/**
 * The planet of mass M (g) with the given layers, from the center out, whose surface is at
 * temperature Ts (K), in the materials of table `t`.
 */
export function buildPlanet(t: AneosTable, layers: readonly PlanetLayer[], M: number, Ts: number, steps = 2000): Planet {
  const total = layers.reduce((s, l) => s + l.fraction, 0);
  const ls = layers.map((l) => ({ xb: l.xb, fraction: l.fraction / total }));
  const solve = (pS: number): Trial => {
    // Between a body as dense throughout as its surface, and one thirty times denser.
    const rhoS = densityAt(t, ls[ls.length - 1].xb, pS, Ts);
    let hi = Math.cbrt((3 * M) / (4 * Math.PI * rhoS));
    let lo = hi / Math.cbrt(30);
    let best: Trial | null = null;
    for (let k = 0; k < 50; k++) {
      const R = 0.5 * (lo + hi);
      const tr = integrate(t, ls, M, Ts, R, steps, pS);
      if (tr.left > 0) {
        // Mass left over at the center: too small. The nearest such trial is the planet.
        lo = R;
        best = tr;
      } else hi = R;
      if (hi - lo < 1e-9 * hi) break;
    }
    if (!best) throw new Error('planet: no radius holds this mass');
    return best;
  };
  // From 1 GPa; in a body whose center that is a large share of, again from that share of the
  // center's pressure (twice: the first center was pressed by the load).
  let pSurface = P_SURFACE;
  let best = solve(pSurface);
  for (let k = 0; k < 2; k++) {
    const want = P_SURFACE_SHARE * best.p[best.p.length - 1];
    if (!(want < 0.9 * pSurface)) break;
    pSurface = want;
    best = solve(pSurface);
  }
  const n = best.r.length;
  const r = new Float64Array(n + 1);
  const rho = new Float64Array(n + 1);
  const p = new Float64Array(n + 1);
  const T = new Float64Array(n + 1);
  const layer = new Int32Array(n + 1);
  // From the center out; the center takes the innermost sample's values.
  for (let i = 0; i < n; i++) {
    const s = n - 1 - i;
    r[i + 1] = best.r[s];
    rho[i + 1] = best.rho[s];
    p[i + 1] = best.p[s];
    T[i + 1] = best.T[s];
    layer[i + 1] = best.layer[s];
  }
  rho[0] = rho[1];
  p[0] = p[1];
  T[0] = T[1];
  layer[0] = layer[1];
  const R = r[n];
  const at = (x: number) => {
    if (!(x < R)) return { rho: 0, p: 0, T: 0, layer: ls.length - 1 };
    // Samples are evenly spaced from r[1] to R.
    const f = Math.max(0, ((x - r[1]) / (R - r[1])) * (n - 1));
    const i = Math.min(Math.floor(f), n - 2) + 1;
    const w = f - (i - 1);
    // Across a layer's edge the density jumps: take the sample on this side of it.
    if (layer[i] !== layer[i + 1]) {
      const k = w < 0.5 ? i : i + 1;
      return { rho: rho[k], p: p[k], T: T[k], layer: layer[k] };
    }
    return { rho: rho[i] + w * (rho[i + 1] - rho[i]), p: p[i] + w * (p[i + 1] - p[i]), T: T[i] + w * (T[i + 1] - T[i]), layer: layer[i] };
  };
  return { R, M, rhoc: rho[0], r, rho, p, T, layer, pSurface, at };
}

/**
 * The gas of a planet for settling (problems/settle.ts, Barotrope.layered), in code units: the
 * planet's own structure as one pressure p(h) of the enthalpy h = integral of dp / rho through
 * its layers, from the surface in; and for each layer its density at a pressure, so that a
 * cell of a layer settles to that layer's density at the pressure the grid's potential gives it.
 * Above the structure's surface (Planet.pSurface) the outermost layer goes on along the
 * isotherm of the surface's temperature, down to nothing: the way the planet's edge is built.
 * `cr`: g/cm^3 per code density, `ce`: erg/g per code specific energy.
 */
export function layeredGas(t: AneosTable, pl: Planet, layers: readonly PlanetLayer[], Ts: number, cr: number, ce: number, labelAt: (r: number) => number): NonNullable<Barotrope['layered']> {
  const n = pl.r.length;
  const top = layers.length - 1;
  // Per layer: (p, rho) by increasing p, cgs.
  const tab = layers.map(() => ({ p: [] as number[], rho: [] as number[] }));
  const all = { p: [] as number[], rho: [] as number[] };
  const add = (l: number, p: number, rho: number) => {
    for (const tb of [tab[l], all]) {
      const k = tb.p.length - 1;
      if (k >= 0 && (tb === tab[l] ? !(p > tb.p[k]) : p < tb.p[k])) continue;
      tb.p.push(p);
      tb.rho.push(rho);
    }
  };
  // The outermost layer's isotherm below the structure's surface, from nearly nothing up.
  const ms = layers[top].xb;
  for (let k = 24; k >= 1; k--) {
    const p = pl.pSurface * 10 ** (-0.25 * k);
    add(top, p, densityAt(t, ms, p, Ts));
  }
  // The structure from the surface in; p rises along it.
  for (let i = n - 1; i >= 1; i--) add(pl.layer[i], pl.p[i], pl.rho[i]);
  // Each inner layer goes on below its own top's pressure along the isotherm of its top's
  // temperature, as the outermost does above the surface. The grid's potential is not quite the
  // structure's, and a cell of a layer that settles at a lower pressure than the structure gave
  // that layer must still get its material's density there: read off the end of its table, every
  // such cell took the density, and the pressure, of the layer's top (the icy world's rock core
  // was at its edge's pressure throughout, six times the ice's above it).
  for (let l = 0; l < top; l++) {
    let i = -1;
    for (let j = n - 1; j >= 1 && i < 0; j--) if (pl.layer[j] === l) i = j;
    if (i < 0 || !tab[l].p.length) continue;
    const ext = { p: [] as number[], rho: [] as number[] };
    for (let k = 32; k >= 1; k--) {
      const p = tab[l].p[0] * 10 ** (-0.25 * k);
      const rho = densityAt(t, layers[l].xb, p, pl.T[i]);
      if (rho < tab[l].rho[0] && (!ext.rho.length || rho > ext.rho[ext.rho.length - 1])) {
        ext.p.push(p);
        ext.rho.push(rho);
      }
    }
    tab[l].p.unshift(...ext.p);
    tab[l].rho.unshift(...ext.rho);
  }
  // H(p), cgs: the enthalpy above the lowest pressure.
  const H = new Float64Array(all.p.length);
  for (let k = 1; k < H.length; k++) H[k] = H[k - 1] + (all.p[k] - all.p[k - 1]) * 0.5 * (1 / all.rho[k] + 1 / all.rho[k - 1]);
  const find = (a: ArrayLike<number>, x: number): number => {
    let lo = 0;
    let hi = a.length - 1;
    while (hi - lo > 1) {
      const m = (lo + hi) >> 1;
      if (a[m] <= x) lo = m;
      else hi = m;
    }
    return lo;
  };
  const lerp = (xs: ArrayLike<number>, ys: ArrayLike<number>, x: number): number => {
    if (x <= xs[0]) return ys[0];
    if (x >= xs[xs.length - 1]) return ys[ys.length - 1];
    const k = find(xs, x);
    const w = (x - xs[k]) / (xs[k + 1] - xs[k]);
    return ys[k] + w * (ys[k + 1] - ys[k]);
  };
  const pOfH = (h: number): number => lerp(H, all.p, h);
  return {
    labelAt: (dx, dy, dz) => labelAt(Math.hypot(dx, dy, dz)),
    rhoOfH: (h, label) => (h > 0 ? lerp(tab[label].p, tab[label].rho, pOfH(h * ce)) / cr : 0),
    eint: (rho, label) => {
      const rc = rho * cr;
      const p = lerp(tab[label].rho, tab[label].p, rc);
      return (rho * aneosFromP(t, rc, p, layers[label].xb).e) / ce;
    },
  };
}
