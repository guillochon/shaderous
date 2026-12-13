// The fuzzy dark matter preset in the page (fdm/fdm_run.ts): it steps a wavefunction to a time,
// keeps its mass, offers its phase, and hides what only a gas has.
import { expect, test, type Page } from './fixtures';

/** Call window.shaderous[name](...args) in the page. */
const call = (page: Page, name: string, ...args: unknown[]) =>
  page.evaluate(([n, a]) => (window as any).shaderous[n as string](...(a as unknown[])), [name, args] as const);

test('the soliton merger steps to a time, keeps its mass and hides the gas tools', async ({ page }) => {
  await page.goto('/?headless=1');
  await page.evaluate(() => (window as any).shaderous.ready);
  const s0 = await call(page, 'load', { problem: 'soliton-merger', n: 64 });
  expect(s0).toMatchObject({ problem: 'soliton-merger', ndim: 3, n: 64, t: 0, steps: 0 });
  // It opens on its own view: isosurfaces over fog, the camera close in.
  expect(await call(page, 'view')).toMatchObject({ mode: 'volume', contours: true, nContours: 3, fog: true, dist: 1.6, minRho: 0.4, opacity: 60, surfaceOpacity: 0.25 });
  const d0 = await call(page, 'diagnostics');
  // Initial preview dt comes from jaxion's spectral step, not the gas CFL.
  const s1 = await call(page, 'step', 1);
  expect(d0.dt).toBeCloseTo(s1.dt, 6);
  expect((await call(page, 'diagnostics')).t).toBeCloseTo(d0.dt, 6);

  // Phase field (50) renders arg(psi) rather than zero: the binary starts with delta = pi on the left and 0 on the right.
  const prof = await call(page, 'profile', { from: [0.1, 0.5, 0.5], to: [0.9, 0.5, 0.5], field: 50, n: 17 });
  expect(Math.abs(prof.values[0])).toBeGreaterThan(2.5);
  expect(Math.abs(prof.values[prof.values.length - 1])).toBeLessThan(0.2);

  // Live G changes immediately update the spectral Poisson potential, and gas tools are refused.
  expect(d0.eGrav).toBeLessThan(0);
  await call(page, 'control', 'G', 0);
  expect((await call(page, 'diagnostics')).eGrav).toBe(0);
  await call(page, 'control', 'G', 4.30241e-6);
  expect((await call(page, 'diagnostics')).eGrav / d0.eGrav).toBeCloseTo(1, 3);
  await expect(call(page, 'tool', 'mass', { x: 0.5, y: 0.5 })).rejects.toThrow(/fuzzy dark matter/i);

  expect(await call(page, 'step', 19)).toMatchObject({ steps: 20, taken: 19 });
  const r = await call(page, 'runTo', 0.05);
  expect(r.stopped).toBe('time');
  expect(r.t).toBeCloseTo(0.05, 6);
  // Asked again for the time it is at, it takes no step and returns; at tEnd, diagnostics().dt stays 0.
  const r2 = await call(page, 'runTo', 0.05);
  expect(r2).toMatchObject({ taken: 0, stopped: 'time' });
  expect(r2.t).toBeCloseTo(0.05, 6);
  await call(page, 'control', 'tend', 0.05);
  expect((await call(page, 'diagnostics')).dt).toBe(0);
  const d1 = await call(page, 'diagnostics');
  expect(Math.abs(d1.mass / d0.mass - 1)).toBeLessThan(1e-5);

  // Exported .athdf snapshots carry ShaderousWavefunction and continue the run identically.
  const saved = await call(page, 'athdf');
  await call(page, 'control', 'tend', 1);
  await call(page, 'step', 5);
  const dAfter = await call(page, 'diagnostics');
  await call(page, 'loadAthdf', saved.base64);
  await call(page, 'control', 'tend', 1);
  await call(page, 'step', 5);
  const dReloaded = await call(page, 'diagnostics');
  expect(dReloaded.steps).toBe(dAfter.steps);
  expect(dReloaded.t).toBeCloseTo(dAfter.t, 6);
  expect(dReloaded.eTot / dAfter.eTot).toBeCloseTo(1, 5);

  // The phase is on offer and a gas's temperature is not; of the tools, only those that read.
  const hidden = (sel: string) => page.evaluate((s) => (document.querySelector(s) as HTMLElement | null)?.hidden ?? null, sel);
  expect(await hidden('#field option[value="50"]')).toBe(false);
  expect(await hidden('#field option[value="1"]')).toBe(true);
  expect(await hidden('#field option[value="20"]')).toBe(true);
  expect(await hidden('#tool-mass')).toBe(true);
  expect(await hidden('#tool-query')).toBe(false);
  await call(page, 'view', { field: 50 });

  // Switching to a gas preset restores gas field options cleanly without leaving visible disabled ones.
  await call(page, 'load', { problem: 'sod-x', n: 64 });
  const leakedDisabled = await page.evaluate(() =>
    [...document.querySelectorAll<HTMLOptionElement>('#field option')].filter((o) => !o.hidden && o.disabled).map((o) => o.value),
  );
  expect(leakedDisabled).toEqual([]);
  expect(await hidden('#field option[value="50"]')).toBe(true);
  expect(await call(page, 'errors')).toEqual([]);
});
