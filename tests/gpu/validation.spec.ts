// Runs the in-page validation suite (src/validation/tests.ts) on a real GPU.
import { expect, test } from './fixtures';

const TESTS = [
  'sod-axes', 'sod-diagonal', 'strong-shock', 'sedov', 'kelvin-helmholtz', 'low-mach', 'well-balanced', 'advection', 'species', 'species-eos', 'shock-bubble', 'detonation', 'advection-accuracy', 'flux-determinism', 'stored-primitives', 'cold-wall-vacuum', 'mhd-cold-rock',
  'reflecting-box', 'two-dimensional', 'rayleigh-taylor', 'amr-unrefined', 'amr-shock-tube', 'amr-species', 'amr-species-eos', 'amr-detonation', 'amr-sedov', 'amr-seven-levels', 'amr-gravity-depth', 'amr-gravity-in-order', 'amr-gravity-torque', 'amr-instabilities', 'amr-gravity-static', 'amr-gravity-dynamic', 'amr-tidal-disruption', 'amr-time-bins', 'amr-time-bins-32', 'amr-split-cycles', 'snapshot-roundtrip', 'cooling', 'viscosity', 'conduction', 'driving', 'point-mass-sink', 'point-mass-many', 'orbit-preview', 'binary-orbit', 'point-mass-encounter', 'gpu-vs-cpu', 'burn-network', 'burn-network-batched', 'burn-network-speed', 'burn-hybrid', 'burn-watch', 'eos', 'sphere-potential', 'jeans', 'polytrope', 'white-dwarf', 'evrard', 'tidal-disruption',
  'mhd-brio-wu', 'mhd-orszag-tang', 'mhd-field-loop', 'mhd-alfven-wave', 'mhd-linear-waves', 'mhd-blast-3d', 'mhd-slabs', 'mhd-gpu-vs-cpu', 'mhd-restart', 'mhd-replaced', 'mhd-near-vacuum', 'mhd-near-vacuum-bins', 'mhd-field-brush', 'mhd-amr-unrefined', 'mhd-amr-refined', 'mhd-amr-chunks', 'mhd-amr-moving', 'mhd-amr-bins', 'mhd-gravity', 'mhd-gravity-blocks', 'mhd-star-fields', 'mhd-species', 'mhd-amr-species-eos', 'mhd-diffusion', 'mhd-resistivity', 'mhd-line-tied', 'moving-wall', 'mhd-tidal-disruption', 'mhd-disk',
  'rot-off', 'rot-inertial', 'rot-balance', 'rot-blob', 'rot-mass-flux', 'rot-binary', 'rot-follow', 'rot-mhd', 'rot-star',
  'sym-flux', 'sym-sedov', 'sym-half', 'sym-sphere', 'sym-ellipsoid', 'sym-polytrope', 'sym-evrard', 'sym-mhd', 'sym-stars', 'sym-mass',
  'cosmo-gasrad-range', 'cosmo-a', 'cosmo-drift', 'cosmo-cool', 'cosmo-eos', 'cosmo-wave', 'cosmo-growth', 'cosmo-pancake', 'cosmo-layzer-irvine', 'cosmo-pancake-radiation', 'cosmo-jeans', 'cosmo-wave-53', 'cosmo-wave-43', 'cosmo-wave-critical', 'cosmo-wave-travel', 'cosmo-wave-alfven', 'cosmo-wave-mhd', 'cosmo-wave-viscous', 
  'shear-steady', 'shear-clock', 'shear-mass', 'shear-wave', 'shear-flux', 'shear-mri', 'shear-epicycle',
  'cyl-rest', 'cyl-conserve', 'cyl-sedov', 'cyl-sink', 'cyl-blocks', 'cyl-sphere', 'cyl-evrard', 'cyl-sphere-blocks', 'cyl-evrard-blocks', 'cyl-mirror', 'cyl-species', 'cyl-noh', 'cyl-bondi', 'cyl-torus', 'cyl-mhd', 'cyl-viscous', 'cyl-resistive', 'cyl-mhd-blocks', 'cyl-column', 'cyl-star', 'cyl-swirl',
  'sph-rest', 'sph-conserve', 'sph-sedov', 'sph-species', 'sph-polytrope', 'sph-order', 'sph-bondi', 'sph-blocks', 'sph-polytrope-blocks', 'sph-restart', 'sph-swirl', 'sph-second-collapse', 'sph3d-rest', 'sph3d-blast', 'sph3d-offcenter', 'sph3d-blocks', 'sph3d-sr-blast', 'sph3d-jet-breakout',
  'exact-riemann', 'exact-noh', 'exact-noh-cartesian', 'exact-uniform-collapse', 'exact-coggeshall', 'exact-detonation',
  'sr-recovery', 'sr-sod', 'sr-blast-1', 'sr-blast-2', 'sr-diagonal', 'sr-transverse', 'sr-newtonian', 'sr-advection', 'sr-conservation', 'sr-reference', 'sr-blast-2d', 'sr-cold-beam', 'sr-hllc', 'sr-cooling', 'sr-amr-unrefined', 'sr-amr-blast', 'sr-amr-bins', 'sr-amr-conservation', 'sr-amr-blast-2d', 'sr-sph-rest', 'sr-sph-blast', 'sr-jet-axisymmetric', 'sr-jet-breakout-cooling', 'sr-jet-breakout', 'sr-sph-amr-blast', 'sr-jet-breakout-amr', 'sr-wall', 'sr-wall-obstacle', 'sr-wave', 'sr-species', 'sr-cyl-rest', 'sr-cyl-blast', 'sr-cyl-swirl', 'sr-cyl-balance',
  'gr-bondi', 'gr-rz-bondi', 'gr-rz-torus', 'gr-amr-bondi', 'grmhd-amr-bondi', 'grmhd-amr-bins', 'gr-hllc', 'gr-cooling', 'gr-rz-floors', 'grmhd-hlld', 'grmhd-rz-bondi', 'grmhd-rz-torus', 'grmhd-rz-mri', 'grmhd-bondi', 'grmhd-torus', 'gr-torus', 'gr-stored-bondi', 'gr-stored-torus', 'gr-tov', 'srmhd-rz-pinch', 'srmhd-balsara-1', 'srmhd-alfven', 'srmhd-amr-alfven', 'srmhd-cooling', 'srmhd-orszag-tang', 'srmhd-amr-bins', 'srmhd-hlld',
  'nr-reference', 'nr-gauge-wave', 'nr-linear-wave', 'nr-robust', 'nr-puncture', 'nr-speed', 'nr-blocks-uniform', 'nr-blocks-convergence', 'nr-blocks-hole', 'nr-bins-hole', 'nr-blocks-push', 'nr-head-on', 'nr-bins-head-on', 'nr-wave-convergence', 'nr-spin', 'nr-boost', 'nr-half-turn', 'nr-puncture-worker', 'nr-ghost-columns', 'nr-profile', 'nr-orbit', 'nr-orbit-fine', 'nr-star', 'nr-star-blocks', 'nr-star-moving', 'nr-star-collapse', 'nr-star-collapse-resolutions',
  'liquid-eos', 'liquid-gresho', 'liquid-taylor-green', 'liquid-cavity', 'liquid-amr',
  'aneos-eos', 'planet-rest', 'planet-settled', 'planet-jeans-floor', 'giant-impact', 'aneos-sliding-interface', 'aneos-sliding-interface-mhd', 'aneos-moving-rock', 'aneos-hugoniot',
  'psplit-solver', 'psplit-gresho', 'psplit-2d-3d', 'psplit-taylor-green', 'psplit-cavity', 'psplit-obstacle', 'psplit-balance', 'psplit-acoustic', 'psplit-amr-unrefined', 'psplit-amr-gresho', 'psplit-amr-regrid', 'psplit-amr-3d', 'psplit-amr-shear', 'psplit-gas-gresho', 'psplit-amr-gas', 'psplit-sod', 'psplit-amr-sod', 'psplit-moving-jump', 'psplit-amr-balance', 'psplit-amr-field', 'psplit-species', 'psplit-species-eos', 'psplit-gas-balance', 'psplit-gas-polytrope', 'psplit-gas-star-vacuum', 'psplit-gas-star-moving', 'psplit-amr-polytrope', 'psplit-masses', 'psplit-amr-wake',
  'thin-plate-blocks', 'turbine-blocks', 'force-balance', 'force-balance-moving', 'cylinder-forces', 'sphere-drag', 'piston', 'galilean-drag', 'mesh-vs-shape', 'rotor-frame',
  'cut-rest', 'cut-balance', 'cut-galilean-rest', 'cut-airfoil', 'cut-cylinder-re40', 'cut-sphere-re100', 'cut-turbine', 'cut-turbine-span', 'cut-turbine-sense', 'cut-sections-check', 'cut-sections', 'cut-sections-box', 'cut-sections-dt',
  'rad-restart', 'rad-off', 'rad-equilibrium', 'rad-hhe-equilibrium', 'rad-f32', 'rad-streaming', 'rad-diffusion', 'rad-shadow', 'rad-advect', 'rad-implicit', 'rad-marshak', 'rad-star', 'rad-shock', 'rad-cooling-sphere', 'rad-mhd', 'rad-blocks-diffusion', 'rad-blocks-advect', 'rad-blocks-cooling-sphere', 'rad-blocks-star', 'rad-flux-match', 'rad-blocks-refine', 'rad-blocks-restart', 'rad-linear-wave', 'rad-shock-profile',
  'tracer-orbit', 'tracer-faces', 'tracer-in-star', 'particles-two-body', 'particles-plummer', 'particles-heavy-light', 'particles-momentum', 'particles-blocks', 'particles-self-force', 'particles-restart', 'sink-collapse', 'sink-luminosity', 'cloud-sfe', 'galaxy-field', 'galaxy-hold', 'galaxy-shocks', 'galaxy-sg-hold', 'galaxy-toomre', 'sf-uniform', 'galaxy-live', 'sf-delay', 'sn-return',
  'fdm-free-waves', 'fdm-vs-cpu', 'fdm-soliton',
  'with-gas-star', 'with-gas-vortex', 'with-gas-contact', 'with-gas-magnetic',
  'hyper-vs-sim', 'hyper-higher', 'hyper-driving', 'hyper-energy', 'hyper-half', 'hyper-convergence', 'hyper-shock-tube', 'hyper-walls', 'hyper-tools', 'hyper-hypervolume', 'hyper-pdf-mach',
  'globe-flat-vortex', 'globe-gpu-reference', 'globe-rest', 'globe-zonal', 'globe-ground-reference', 'globe-mountain', 'globe-jet-hill', 'globe-jet', 'globe-rossby-haurwitz', 'globe-forced-reference', 'globe-hot-jupiter', 'globe-advect', 'globe-dye', 'globe-extremes', 'globe-storm',
  'air-gpu-reference', 'air-water-reference', 'air-clouds-reference', 'air-rise-reference', 'air-rise-wave', 'air-rise-bubble', 'air-zoom', 'air-restart', 'air-cyclone', 'air-moist-climate', 'air-drive-reference', 'air-rest', 'air-mountains', 'air-balance', 'air-spot', 'air-climate', 'air-earth', 'air-hot-jupiter', 'air-storm', 'air-storm-published', 'air-views', 'air-depth', 'air-sky',
];

// One worker (playwright.config.ts), in order; a failure does not skip the tests after it.
test.describe.configure({ mode: 'default' });

/** Benchmarks the page lists that this suite leaves out: they measure, and pass or fail nothing. */
const BENCHMARKS = ['particles-throughput'];

test('the page lists the same tests as this file', async ({ page }) => {
  await page.goto('/validate.html');
  await page.evaluate(() => window.shaderous.ready);
  const listed: string[] = await page.evaluate(() => window.shaderous.tests);
  expect(listed.filter((id) => !BENCHMARKS.includes(id))).toEqual(TESTS);
});

/**
 * Tests that take longer than the suite's five minutes a test, and how long they may take (minutes).
 * (mhd-near-vacuum, its time bins and rad-blocks-star take about a minute on a desktop but are bound
 * by the CPU, not the GPU: on a cluster node's slower cores, 3 to 5 minutes, at 10% GPU use.)
 */
const SLOW: Record<string, number> = { 'nr-star': 40, 'nr-star-collapse': 40, 'nr-star-collapse-resolutions': 10, 'nr-star-blocks': 40, 'nr-star-moving': 40, 'nr-head-on': 15, 'nr-bins-head-on': 15, 'nr-orbit': 40, 'nr-orbit-fine': 60, 'nr-spin': 30, 'nr-boost': 20, 'nr-bins-hole': 15, 'nr-wave-convergence': 30, 'mhd-near-vacuum': 15, 'mhd-near-vacuum-bins': 15, 'rad-blocks-star': 15, 'cylinder-forces': 20, 'sphere-drag': 30, 'cut-airfoil': 30, 'cut-cylinder-re40': 30, 'cut-sphere-re100': 60, 'cut-turbine-span': 30, 'cut-turbine': 10, 'cut-turbine-sense': 30, 'cut-sections-check': 30, 'cut-sections': 40, 'cut-sections-box': 60, 'cut-sections-dt': 25, 'hyper-half': 10, 'hyper-convergence': 10, 'hyper-pdf-mach': 15 };

/**
 * Tests that fail until the fix they were written for lands (each with its plan), run as expected
 * failures: one that starts to pass is reported, to be moved out of here.
 */
const KNOWN_FAILING = new Set<string>([
  // Moving bodies on the staircase: the wall jumps a cell at a time, so the moving cylinder's drag is
  // not the resting one's; the cure is cut cells for moving bodies (plans/wind-tunnel.md 6.7, 8.1).
  'galilean-drag',
]);

for (const id of TESTS) {
  test(id, async ({ page }) => {
    if (SLOW[id]) test.setTimeout(SLOW[id] * 60_000);
    test.fail(KNOWN_FAILING.has(id), 'a known failure: see KNOWN_FAILING');
    // What a test logs (details of a failure) goes to the report.
    page.on('console', (m) => m.type() === 'log' && console.log(m.text()));
    await page.goto('/validate.html');
    await page.evaluate(() => window.shaderous.ready);
    const r = await page.evaluate((t) => window.shaderous.run(t), id);
    console.log(`${id}: ${r.pass ? 'pass' : 'FAIL'} in ${r.seconds.toFixed(1)} s\n` + JSON.stringify(r.metrics, null, 1));
    // Close the page before judging, within the test's own timeout and for at most 30 s: a failure
    // then leaves Playwright no page to snapshot or close in its failure handling, which runs
    // after the test body, where a page stuck on the GPU once held a run for hours.
    await Promise.race([page.close(), new Promise((resolve) => setTimeout(resolve, 30_000))]);
    expect(r.pass, `${r.criterion}\n${JSON.stringify(r.metrics, null, 1)}`).toBe(true);
  });
}

test('the simulator page steps and renders', async ({ page }) => {
  const errors: string[] = [];
  page.on('console', (m) => m.type() === 'error' && errors.push(m.text()));
  page.on('pageerror', (e) => errors.push(e.message));
  await page.goto('/?problem=sedov&n=64');
  await page.waitForFunction(() => (window as any).shaderousApp?.diag?.steps > 20, undefined, { timeout: 60_000 });
  const d = await page.evaluate(() => (window as any).shaderousApp.diag);
  expect(d.mass).toBeCloseTo(1, 4);
  expect(d.eTot).toBeCloseTo(1, 2);
  expect(errors).toEqual([]);
});

test('controls rebuild pipelines and switch physics without errors', async ({ page }) => {
  const errors: string[] = [];
  page.on('console', (m) => m.type() === 'error' && errors.push(m.text()));
  page.on('pageerror', (e) => errors.push(e.message));
  const steps = () => page.evaluate(() => (window as any).shaderousApp.diag?.steps ?? 0);
  // Wait until the step counter has moved twice, or the run has reached its end time (small
  // grids finish a preset within a second). A reset restarts the counter from zero, so compare
  // for change rather than for growth past the old value.
  const advance = async () => {
    for (let i = 0; i < 2; i++) {
      const before = await steps();
      await page.waitForFunction(
        (b) => {
          const d = (window as any).shaderousApp.diag;
          return d && (d.steps !== b || (d.dt === 0 && d.steps > 0));
        },
        before,
        { timeout: 60_000 },
      );
    }
  };

  // A setting of the Setup dialog, set as a script sets it (ui/api.ts control): the page does
  // what the dialog's Apply does. A script's change leaves the run held, so play it again.
  const set = async (id: string, value: string | number | boolean) => {
    await page.evaluate(([i, v]) => (window as any).shaderous.control(i, v), [id, value] as const);
    await page.evaluate(() => (window as any).shaderous.play());
  };
  const cfgNow = () => page.evaluate(() => {
    const c = (window as any).shaderousApp.cfg;
    return { id: c.problem.id, ndim: c.ndim, n: c.n, amr: c.amrLevels, riemann: c.riemann, limiter: c.limiter, gravity: c.gravity, eos: c.eos, viscosity: c.viscosity, conductivity: c.conductivity };
  });

  await page.goto('/?problem=polytrope&n=32');
  await page.evaluate(() => (window as any).shaderous.ready);
  await page.evaluate(() => document.querySelectorAll('details').forEach((d) => (d.open = true)));
  await page.fill('#tend', '');
  await page.dispatchEvent('#tend', 'change'); // no end time: run until told otherwise
  await advance();
  await set('riemann', 'hll');
  await set('limiter', 'minmod');
  expect(await cfgNow()).toMatchObject({ riemann: 'hll', limiter: 'minmod' });
  await advance();
  await set('gravity', 'off');
  await advance();
  await set('gravity', 'isolated');
  await page.selectOption('#mode', 'slice');
  await page.selectOption('#field', '1');
  await advance();
  await set('eos', 'gas_radiation');
  expect((await cfgNow()).eos).toBe('gas_radiation');
  await advance();
  await page.selectOption('#problem', 'isothermal-collapse');
  await page.waitForFunction(() => (window as any).shaderousApp.cfg.problem.id === 'isothermal-collapse');
  await advance();
  await set('res', 64);
  await page.waitForFunction(() => (window as any).shaderousApp.sim?.n === 64);
  await advance();
  const d = await page.evaluate(() => (window as any).shaderousApp.diag);
  expect(Number.isFinite(d.eTot)).toBe(true);
  expect(d.mass).toBeCloseTo(1, 3);

  // 2D and 1D: only where the setup supports them (the page's first problem supports both), and
  // 2D switches the grid to one layer.
  const dims = await page.evaluate(() => (window as any).shaderous.controls().then((c: any[]) => c.find((x) => x.id === 'dim')));
  expect(dims.options.map((o: any) => o.value)).toEqual([6, 5, 4, 3, 2, 1]);
  await page.selectOption('#problem', 'rayleigh-taylor');
  await page.waitForFunction(() => (window as any).shaderousApp.cfg.problem.id === 'rayleigh-taylor');
  await set('dim', 2);
  await page.waitForFunction(() => (window as any).shaderousApp.sim?.nz === 1);
  await advance();
  const d2 = await page.evaluate(() => (window as any).shaderousApp.diag);
  expect(d2.mass).toBeCloseTo(1.5, 3);
  expect(await page.locator('#mode').isVisible()).toBe(false);

  // Viscosity and conduction: switching them on rebuilds the passes, and the run carries on
  // (onto the adaptive mesh below, too).
  await set('visc', 0.001);
  await set('cond', 0.001);
  expect(await cfgNow()).toMatchObject({ viscosity: 0.001, conductivity: 0.001 });
  await advance();
  expect((await page.evaluate(() => (window as any).shaderousApp.diag)).mass).toBeCloseTo(1.5, 3);

  // Adaptive mesh: switches the grid, keeps the physics chosen, keeps running, and conserves mass.
  await set('levels', 2);
  await page.waitForFunction(() => (window as any).shaderousApp.sim?.tree !== undefined);
  expect(await cfgNow()).toMatchObject({ viscosity: 0.001, amr: 2 });
  await advance();
  const d3 = await page.evaluate(() => (window as any).shaderousApp.diag);
  expect(d3.mass).toBeCloseTo(1.5, 5);
  expect(await page.evaluate(() => (window as any).shaderousApp.sim.status())).toMatch(/blocks/);
  // Self-gravity runs adaptively too.
  await page.selectOption('#problem', 'polytrope');
  await page.waitForFunction(() => (window as any).shaderousApp.cfg.problem.id === 'polytrope' && (window as any).shaderousApp.sim);
  await set('res', 64);
  await set('levels', 1);
  await page.waitForFunction(() => (window as any).shaderousApp.sim?.tree !== undefined && (window as any).shaderousApp.cfg.amrLevels === 1, undefined, { timeout: 60_000 });
  await advance();
  const d4 = await page.evaluate(() => (window as any).shaderousApp.diag);
  expect(d4.eGrav).toBeLessThan(0);
  expect(Number.isFinite(d4.eTot)).toBe(true);
  expect(errors).toEqual([]);
});

test('a state exported from the page can be imported again', async ({ page }) => {
  const errors: string[] = [];
  page.on('console', (m) => m.type() === 'error' && errors.push(m.text()));
  page.on('pageerror', (e) => errors.push(e.message));
  const app = <T>(f: string) => page.evaluate(`(() => { const a = window.shaderousApp; return ${f}; })()`) as Promise<T>;

  await page.goto('/?problem=sedov&dim=3&n=32&cfl=0.5');
  await page.waitForFunction(() => (window as any).shaderousApp?.diag?.steps > 10, undefined, { timeout: 60_000 });
  const [download] = await Promise.all([page.waitForEvent('download'), page.click('#export')]);
  expect(download.suggestedFilename()).toMatch(/^shaderous-sedov-3d-32-t.*\.athdf$/);
  const file = await download.path();

  // Move to something else entirely, then load the file: preset, grid, settings and time return.
  await page.selectOption('#problem', 'kelvin-helmholtz');
  await page.waitForFunction(() => (window as any).shaderousApp.cfg.problem.id === 'kelvin-helmholtz' && (window as any).shaderousApp.sim);
  await page.setInputFiles('#import-file', file);
  await page.waitForFunction(
    () => {
      const a = (window as any).shaderousApp;
      return a.cfg.restart && a.sim && a.diag && a.diag.t === a.cfg.restart.time;
    },
    undefined,
    { timeout: 60_000 },
  );
  expect(await app('[a.cfg.problem.id, a.cfg.ndim, a.cfg.n, a.cfg.cfl]')).toEqual(['sedov', 3, 32, 0.5]);
  expect(await app<number>('a.cfg.restart.time')).toBeGreaterThan(0);
  expect(await app<number>('a.cfg.restart.steps')).toBeGreaterThan(10);
  expect(await page.textContent('#run')).toBe('Run'); // a loaded state waits
  expect(await app<number>('a.diag.mass')).toBeCloseTo(1, 4);
  expect(errors).toEqual([]);
});
