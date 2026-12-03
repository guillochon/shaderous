// "Surprise me" (src/setup/surprise.ts): a draw is legal (the page's check passes) and fits the
// GPU memory budget it was drawn for, is the same for the same seed and budget, and its summary
// says what the setup is.
import { describe, expect, it } from 'vitest';
import { gridBytes } from '../../src/create';
import { errorsOf } from '../../src/setup/random';
import { presetSpec } from '../../src/presets';
import { cloneSetup } from '../../src/setup/spec';
import { HEADROOM, needBytes, summarize, surprise } from '../../src/setup/surprise';

const GB = 2 ** 30;
const env = (globalThis as { process?: { env: Record<string, string | undefined> } }).process?.env ?? {};
const SEEDS = Number(env.SURPRISE_SEEDS ?? 40);

describe('surprise me', () => {
  for (const gb of [1, 2.5, 8]) {
    it(`draws legal setups that fit ${gb} GB`, () => {
      const bad: string[] = [];
      for (let s = 1; s <= SEEDS; s++) {
        const r = surprise(s * 7919, gb * GB);
        const d = r.doc.domain ?? {};
        const need = needBytes(r.doc);
        const errs = errorsOf(r.doc, { need: gridBytes(d.n ?? 128, d.ndim ?? 3, d.amr ?? 0), budget: gb * GB });
        if (errs.length) bad.push(`${s}: ${errs[0].text}`);
        else if (need > gb * GB * HEADROOM) bad.push(`${s}: needs ${need} bytes`);
        else if (!r.doc.name?.includes(String(r.seed))) bad.push(`${s}: the seed is not in the name`);
      }
      expect(bad).toEqual([]);
    }, 300_000);
  }

  it('is the same for the same seed and budget, and differs between seeds', () => {
    const a = surprise(4242, 2.5 * GB);
    expect(JSON.stringify(surprise(4242, 2.5 * GB).doc)).toBe(JSON.stringify(a.doc));
    const names = new Set([1, 2, 3, 4, 5, 6].map((s) => JSON.stringify(surprise(s, 2.5 * GB).doc)));
    expect(names.size).toBe(6);
  });

  it('draws different kinds of setup', () => {
    const titles = new Set(Array.from({ length: 12 }, (_, i) => surprise(100 + i, 2.5 * GB).summary.title));
    expect(titles.size).toBeGreaterThan(6);
  });

  it('summarizes fixed seeds', () => {
    for (const seed of [11, 12, 13, 14, 15, 16]) {
      const r = surprise(seed, 2.5 * GB);
      const d = r.doc.domain ?? {};
      const { summary, doc } = r;
      expect(summary.lines.map((l) => l.label)).toEqual(['In the box', 'Grid', 'GPU memory']);
      expect(summary.text.startsWith(summary.title)).toBe(true);
      expect(summary.text).toContain(`${d.ndim ?? 3}D`);
      expect(summary.text).toContain(`Seed ${seed}`);
      expect(summary.lines[1].text).toContain(`${d.n}`);
      expect(summary.lines[2].text).toMatch(/of 2\.5 GB$/);
      const g = doc.physics?.gravity;
      expect(summary.chips.includes('self-gravity')).toBe(g === 'isolated' || g === 'periodic');
      if (r.preset) expect(summary.title).toBe(presetSpec(r.preset)!.name);
      for (const p of doc.parts ?? []) if (p.kind === 'star') expect(summary.text).toMatch(/star/);
      expect(summary.chips.length).toBeGreaterThan(0);
    }
  });

  it('describes a document in words', () => {
    const doc = cloneSetup(presetSpec('kelvin-helmholtz')!);
    doc.domain = { ...doc.domain, ndim: 2, n: 512, amr: 3 };
    const s = summarize(doc, { seed: 7, preset: 'kelvin-helmholtz', need: 300 * 2 ** 20, budget: 2.5 * GB });
    expect(s.title).toBe(presetSpec('kelvin-helmholtz')!.name);
    expect(s.lines[1]).toEqual({ label: 'Grid', text: '2D 64² root cells, 3 levels of refinement (finest 512²)' });
    expect(s.lines[2]).toEqual({ label: 'GPU memory', text: '300 MB of 2.5 GB' });
    expect(s.chips).toContain('ideal gas (γ = 1.4)');
    expect(s.text).toContain('Seed 7');
  });
});
