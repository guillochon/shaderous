// Every preset's long description (`about`) follows the rules in CLAUDE.md: three parts, no math
// in the first, the further reading in its labeled groups, links to https pages, TeX that KaTeX
// draws, and the mechanical part of the writing style (paper/.cursor/rules/writing-style.mdc):
// paragraphs of at most 200 words, American spelling, no banned words, no gendered pronouns.
import { describe, expect, it } from 'vitest';
import katex from 'katex';
import { MARK, paragraphs } from '../../src/ui/about';

// The longest paragraph, in words, that the dialog shows (CLAUDE.md, writing style rule 8).
const MAX_WORDS = 200;
// As paper/util/check_style.py: common British spellings, words that mark machine-written prose,
// and gendered pronouns (authors are "they").
const BRITISH = new RegExp(
  '\\b(' +
    '(?:col|behavi|fav|flav|hon|harb|lab|neighb|vap|rum|hum)our(?:s|ed|ing|ful|able)?' +
    '|(?:normal|parametr|parameter|minim|maxim|optim|character|organ|real|recogn|util|standard|general|summar' +
    '|emphas|categor|local|special|stabil|initial|visual|polar|synchron|random|regular|linear|marginal|discret' +
    '|quant|vectori|ional|symmetr|homogen|central|neutral|ion|digit|penal|capital|criti|theor|apolog)is(?:e|ed|es|ing|ation|ations)' +
    '|analys(?:e|ed|ing)|paralys(?:e|ed|ing)|catalys(?:e|ed|ing)' +
    '|(?:cent|met|fib|lit|theat|calib)re[sd]?' +
    '|(?:model|label|travel|signal|cancel|fuel|tunnel|channel|total|level)l(?:ed|ing|er|ers)' +
    '|grey|aluminium|sulphur\\w*|programme[sd]?|whilst|amongst|focuss(?:ed|ing|es)|defence|offence|licence|judgement' +
    ')\\b',
  'i',
);
const BANNED = /\b(honestly|honest|trap|traps|trapped|trapping|delve|delves|tapestry|crucially|notably|seamlessly|groundbreaking|game-changing)\b/i;
const PRONOUN = /\b(he|she|his|her|hers|him|himself|herself)\b|\b(She|His|Hers|Him|Himself|Herself)\b/; // not He or Her: helium, Hercules
// Titles of cited works that are not links, which keep their own spelling.
const TITLES = ['Radiative shock solutions with grey nonequilibrium diffusion'];
/** The prose of a paragraph: link targets, link text and cited titles (they keep their spelling) and formulas taken out. */
const prose = (t: string) => TITLES.reduce((s, title) => s.split(title).join(' '), t).replace(/\[[^\]]*\]\([^)]*\)/g, ' ').replace(/\$\$[\s\S]+?\$\$|(?<!\\)\$[^$\n]+?(?<!\\)\$/g, ' x ');

const presets = Object.values(import.meta.glob('../../src/presets/*.json', { eager: true, import: 'default' }) as Record<string, { id: string; about?: string[] }>);

describe('preset descriptions', () => {
  for (const p of presets.filter((q) => q.about !== undefined)) {
    it(p.id, () => {
      const about = p.about!;
      expect(about, 'three parts').toHaveLength(3);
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
      for (const para of about.flatMap(paragraphs)) {
        const words = para.replace(/\]\([^)]*\)/g, ']').replace(/\$\$[\s\S]+?\$\$/g, ' x ').split(/\s+/).filter(Boolean).length;
        expect(words, `a paragraph of at most ${MAX_WORDS} words: "${para.slice(0, 60)}…"`).toBeLessThanOrEqual(MAX_WORDS);
        const text = prose(para);
        expect(text.match(BRITISH)?.[0], 'American spelling').toBeUndefined();
        expect(text.match(BANNED)?.[0], 'a banned word').toBeUndefined();
        expect(text.match(PRONOUN)?.[0], 'a gendered pronoun (authors are "they")').toBeUndefined();
      }
      for (const text of about) {
        // The setup reader's limit on a piece of text (setup/codec.ts).
        expect(text.length, 'a part under 4000 characters').toBeLessThanOrEqual(4000);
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
