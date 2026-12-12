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

  expect(await call(page, 'step', 20)).toMatchObject({ steps: 20, taken: 20 });
  const r = await call(page, 'runTo', 0.05);
  expect(r.stopped).toBe('time');
  expect(r.t).toBeCloseTo(0.05, 6);
  // Asked again for the time it is at, it takes no step and returns.
  expect(await call(page, 'runTo', 0.05)).toMatchObject({ taken: 0, stopped: 'time' });
  const d1 = await call(page, 'diagnostics');
  expect(Math.abs(d1.mass / d0.mass - 1)).toBeLessThan(1e-5);

  // The phase is on offer and a gas's temperature is not; of the tools, only those that read.
  const hidden = (sel: string) => page.evaluate((s) => (document.querySelector(s) as HTMLElement | null)?.hidden ?? null, sel);
  expect(await hidden('#field option[value="50"]')).toBe(false);
  expect(await hidden('#field option[value="1"]')).toBe(true);
  expect(await hidden('#tool-mass')).toBe(true);
  expect(await hidden('#tool-query')).toBe(false);
  await call(page, 'view', { field: 50 });
  expect(await call(page, 'errors')).toEqual([]);
});
