// Every preset's long description (`about`) follows the rules in CLAUDE.md: three paragraphs,
// no math in the first, the further reading in its labelled groups, links to https pages, and
// TeX that KaTeX draws.
import { describe, expect, it } from 'vitest';
import katex from 'katex';
import { MARK } from '../../src/ui/about';

const presets = Object.values(import.meta.glob('../../src/presets/*.json', { eager: true, import: 'default' }) as Record<string, { id: string; about?: string[] }>);

describe('preset descriptions', () => {
  for (const p of presets.filter((q) => q.about !== undefined)) {
    it(p.id, () => {
      const about = p.about!;
      expect(about, 'three paragraphs').toHaveLength(3);
      const [overview, setup, reading] = about;
      expect(overview.match(/(?<!\\)\$/), 'no math in the overview').toBeNull();
      expect(setup.length, 'a technical paragraph').toBeGreaterThan(200);
      // The further reading: its groups, labelled, in their order.
      expect(reading.startsWith('**Physics:**'), 'reading starts with **Physics:**').toBe(true);
      const labels = [...reading.matchAll(/\*\*([^*]+)\*\*/g)].map((m) => m[1]);
      expect(labels.filter((l) => ['Physics:', 'Numerics and code:', 'Research:'].includes(l)), 'the groups in order').toEqual(
        ['Physics:', 'Numerics and code:', 'Research:'].filter((l) => labels.includes(l)),
      );
      expect(labels).toContain('Numerics and code:');
      for (const text of about) {
        // The setup reader's limit on a piece of text (setup/codec.ts).
        expect(text.length, 'a paragraph under 4000 characters').toBeLessThanOrEqual(4000);
        // Unicode look-alikes for symbols belong in TeX.
        expect(text.replace(/\[[^\]]*\]\([^)]*\)/g, ''), 'Greek letters in TeX').not.toMatch(/[Α-ω₀-₉⁰-⁹]/);
        for (const m of text.matchAll(MARK)) {
          const tex = m[1] ?? m[2];
          if (tex !== undefined) {
            expect(() => katex.renderToString(tex, { displayMode: m[1] !== undefined, throwOnError: true, trust: false, strict: 'ignore' }), tex).not.toThrow();
          }
          if (m[4] !== undefined) expect(m[4], 'links are https').toMatch(/^https:\/\//);
        }
        // A dollar sign left over (not matched as math, not escaped) is a broken formula.
        const rest = text.replace(MARK, '').replace(/\\\$/g, '');
        expect(rest, 'an unmatched $').not.toContain('$');
      }
    });
  }
});
