// A browser with WebGPU but no adapter (Firefox on some systems, Remote Desktop): the page shows
// the no-adapter message and nothing else, however it is used afterwards. Needs no GPU: the
// adapter request is stubbed to come back empty.
import { expect, test } from './fixtures';

test('no adapter: one error, and hovering or clicking the page adds none', async ({ page }) => {
  await page.addInitScript(() => {
    const gpu = { requestAdapter: async () => null, getPreferredCanvasFormat: () => 'bgra8unorm', wgslLanguageFeatures: new Set() };
    Object.defineProperty(Navigator.prototype, 'gpu', { get: () => gpu, configurable: true });
  });
  const errors: string[] = [];
  page.on('pageerror', (e) => errors.push(e.message.split('\n')[0]));
  await page.goto('/');
  await expect.poll(() => errors.length, { timeout: 30_000 }).toBeGreaterThan(0);

  // Every diagnostic's number and sparkline opens its whole-run plot on hover (a user report:
  // with no run built, that read the run's units and threw).
  const cells = page.locator('#diag dd, #diag canvas.spark');
  for (let i = 0; i < (await cells.count()); i++) {
    const c = cells.nth(i);
    if (await c.isVisible()) await c.hover({ force: true });
  }
  // And every visible control clicked once (none that saves or opens a file, nor the error
  // box's Reload, which loads the page again and so reports the adapter again).
  const controls = page.locator('button:visible, select:visible, input[type=checkbox]:visible');
  for (let i = 0; i < (await controls.count()); i++) {
    const c = controls.nth(i);
    if (/^(share|export|export-diag|save-log|import|view-file|shot|err-reload)$/.test((await c.getAttribute('id')) ?? '')) continue;
    await c.click({ timeout: 500, force: true }).catch(() => {});
    await page.keyboard.press('Escape');
  }
  await page.waitForTimeout(300);
  expect(errors).toEqual(['No WebGPU adapter found.']);
});
