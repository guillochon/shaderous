import { execSync } from 'node:child_process';
import { readFileSync } from 'node:fs';
import { defineConfig } from 'vitest/config';

// Shown in the page footer and in error reports, so a stale cached page is recognizable.
function build(): string {
  try {
    const hash = execSync('git rev-parse --short HEAD', { stdio: ['ignore', 'pipe', 'ignore'] }).toString().trim();
    const date = execSync('git log -1 --format=%cs', { stdio: ['ignore', 'pipe', 'ignore'] }).toString().trim();
    return `${hash} (${date})`;
  } catch {
    return 'unknown';
  }
}

/**
 * The shaders of a build, without their comments and indentation: half of what a visitor would
 * otherwise download. The workers assemble none, so theirs is a text that fails to assemble.
 */
const shaderText = (inWorker: boolean) => ({
  name: 'shader-text',
  apply: 'build' as const,
  enforce: 'pre' as const,
  load(id: string) {
    if (!id.endsWith('.wgsl?raw')) return;
    const text = inWorker ? '#include <none in a worker (vite.config.ts)>' : readFileSync(id.slice(0, -4), 'utf8').replace(/\/\/.*|\/\*[\s\S]*?\*\//g, '').replace(/\s*\n\s*/g, '\n');
    return `export default ${JSON.stringify(text)}`;
  },
});

export default defineConfig({
  plugins: [shaderText(false)],
  worker: { plugins: () => [shaderText(true)] },
  define: { __BUILD__: JSON.stringify(build()) },
  base: './', // relative asset paths, so the build works under a GitHub Pages subpath
  server: {
    port: 5183,
    strictPort: true,
    // Python environments, training logs and the paper are not the app's: watching them (tens
    // of thousands of files under tools/burn alone) held a fresh server's first page for 50 s.
    watch: { ignored: ['**/.venv/**', '**/tools/**', '**/paper/**', '**/.claude/**', '**/test-results/**', '**/dist/**'] },
  },
  // The app's own pages only: by default Vite crawls every .html under the root for imports,
  // including those inside Python environments' packages.
  optimizeDeps: { entries: ['index.html', 'validate.html'] },
  build: {
    target: 'es2022',
    rolldownOptions: { input: { main: 'index.html', validate: 'validate.html' } },
  },
  test: {
    include: ['tests/unit/**/*.test.ts'],
    // A few synchronous tests (a 1024^3 starting mesh, the random tidal-disruption preset) take
    // 5 to 7 s. Vitest 2 never timed out a synchronous test; from Vitest 4 the default 5 s applies.
    testTimeout: 30_000,
  },
});
