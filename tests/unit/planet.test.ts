import { beforeAll, describe, expect, it } from 'vitest';
import { aneosFromE, loadAneos, type AneosTable } from '../../src/eos/aneos';
import { buildPlanet, densityAt, EARTH, layeredGas } from '../../src/problems/planet';

let pair: AneosTable;
let icy: AneosTable;
beforeAll(async () => {
  pair = await loadAneos('pyrolite+fe85si15');
  icy = await loadAneos('water+pyrolite');
}, 120000);

describe('planets', () => {
  it('an Earth of 30% iron alloy under pyrolite has about the radius of the Earth', () => {
    const M = EARTH.mass * 1e3;
    const pl = buildPlanet(pair, [{ xb: 1, fraction: 0.3 }, { xb: 0, fraction: 0.7 }], M, 2000);
    const R = pl.R / (EARTH.radius * 100);
    console.log('Earth: R', R.toFixed(4), 'rhoc', pl.rhoc.toFixed(2), 'pc GPa', (pl.p[0] / 1e10).toFixed(1), 'Tc', pl.T[0].toFixed(0));
    expect(R).toBeGreaterThan(0.93);
    expect(R).toBeLessThan(1.07);
    // The center: near 360 GPa in the Earth, and denser than 10 g/cm^3.
    expect(pl.p[0] / 1e10).toBeGreaterThan(280);
    expect(pl.p[0] / 1e10).toBeLessThan(450);
    expect(pl.rhoc).toBeGreaterThan(10);
    // The mass adds up, and the core is the inner 30% of it.
    let m = 0;
    let core = 0;
    for (let i = 1; i < pl.r.length; i++) {
      const dm = (4 / 3) * Math.PI * (pl.r[i] ** 3 - pl.r[i - 1] ** 3) * 0.5 * (pl.rho[i] + pl.rho[i - 1]);
      m += dm;
      if (pl.layer[i] === 0) core += dm;
    }
    expect(Math.abs(m / M - 1)).toBeLessThan(0.01);
    expect(Math.abs(core / M - 0.3)).toBeLessThan(0.01);
    // The pressure is the weight above, by differences.
    for (const i of [200, 800, 1500]) {
      let mi = 0;
      for (let k = 1; k <= i; k++) mi += (4 / 3) * Math.PI * (pl.r[k] ** 3 - pl.r[k - 1] ** 3) * 0.5 * (pl.rho[k] + pl.rho[k - 1]);
      const dpdr = (pl.p[i + 1] - pl.p[i - 1]) / (pl.r[i + 1] - pl.r[i - 1]);
      const want = (-6.6743e-8 * mi * pl.rho[i]) / pl.r[i] ** 2;
      if (pl.layer[i - 1] === pl.layer[i + 1]) expect(Math.abs(dpdr / want - 1)).toBeLessThan(0.02);
    }
  });

  it('a Mars-mass impactor is smaller and less pressed', () => {
    const pl = buildPlanet(pair, [{ xb: 1, fraction: 0.3 }, { xb: 0, fraction: 0.7 }], 0.12 * EARTH.mass * 1e3, 2000);
    const R = pl.R / (EARTH.radius * 100);
    console.log('Theia: R', R.toFixed(4), 'rhoc', pl.rhoc.toFixed(2), 'pc GPa', (pl.p[0] / 1e10).toFixed(1));
    expect(R).toBeGreaterThan(0.45);
    expect(R).toBeLessThan(0.62);
  });

  it('a Pluto-mass body of a third ice over rock is smaller than Pluto by what the dense solid predicts', () => {
    // Pluto: 0.0022 Earth masses, 1188 km (0.1865 Earth radii), about 70% rock by mass. The
    // water model has one solid, 1.25 g/cm^3 at 150 K where ice Ih is 0.92 (plans/aneos-eos.md):
    // the ice mantle, a third of the radius by volume, is a third too dense, so the body comes out
    // smaller than the real one: 7% (it was a fifth when the structure started under 1 GPa).
    const M = 0.0022 * EARTH.mass * 1e3;
    const pl = buildPlanet(icy, [{ xb: 1, fraction: 0.7 }, { xb: 0, fraction: 0.3 }], M, 150, 2000);
    const R = pl.R / (EARTH.radius * 100);
    console.log('Pluto: R', R.toFixed(4), 'rhoc', pl.rhoc.toFixed(2), 'pc GPa', (pl.p[0] / 1e10).toFixed(1));
    expect(R).toBeGreaterThan(0.78 * 0.1865);
    expect(R).toBeLessThan(0.97 * 0.1865);
    // The rock under the ice: denser, and the pressure continuous across the edge.
    expect(pl.rhoc).toBeGreaterThan(3);
    let edge = -1;
    for (let i = 1; i < pl.layer.length - 1; i++) if (pl.layer[i] !== pl.layer[i + 1]) edge = i;
    expect(edge).toBeGreaterThan(0);
    expect(Math.abs(pl.p[edge + 1] / pl.p[edge] - 1)).toBeLessThan(0.05);
    expect(pl.rho[edge]).toBeGreaterThan(1.5 * pl.rho[edge + 1]);
    // Its structure starts at a hundredth of the central pressure, not under 1 GPa of load: the
    // pressure at the rock's edge is the ice's weight, about 0.26 GPa (it was 1.26 under the load).
    const pc = pl.p[1];
    expect(pl.pSurface).toBeLessThan(0.011 * pc);
    expect(pl.p[edge] / 1e10).toBeGreaterThan(0.15);
    expect(pl.p[edge] / 1e10).toBeLessThan(0.4);
  });

  it('a large planet still starts its structure at 1 GPa', () => {
    const pl = buildPlanet(pair, [{ xb: 1, fraction: 0.3 }, { xb: 0, fraction: 0.7 }], EARTH.mass * 1e3, 2000);
    expect(pl.pSurface).toBe(1e10);
  });

  it('a settled inner layer below its structure’s pressure has its own material’s density, not its top’s', () => {
    // The icy world's rock core settled at the pressure of its edge throughout when the grid's
    // potential put it below the structure's: its table ended there (problems/planet.ts layeredGas).
    const M = 0.0022 * EARTH.mass * 1e3;
    const layers = [{ xb: 1, fraction: 0.7 }, { xb: 0, fraction: 0.3 }];
    const pl = buildPlanet(icy, layers, M, 150, 2000);
    let edge = -1;
    for (let i = 1; i < pl.layer.length - 1; i++) if (pl.layer[i] !== pl.layer[i + 1]) edge = i;
    const gas = layeredGas(icy, pl, layers, 150, 1, 1, (r) => pl.at(r).layer);
    // In cgs (cr = ce = 1): rock at a tenth of its edge's pressure is less dense than at the edge,
    // and its energy gives back that pressure, not the edge's.
    const pLow = 0.1 * pl.p[edge];
    const rhoLow = densityAt(icy, 1, pLow, pl.T[edge]);
    expect(rhoLow).toBeLessThan(pl.rho[edge]);
    const e = gas.eint(rhoLow, 0) / rhoLow;
    const back = aneosFromE(icy, rhoLow, e, 1).p;
    expect(Math.abs(back / pLow - 1)).toBeLessThan(0.05);
  });
});
