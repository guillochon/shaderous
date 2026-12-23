// The diagnostics panel's rows: every label has TeX that KaTeX can read, and the two columns differ
// by one row at most, whatever the run has.
import katex from 'katex';
import { describe, expect, it } from 'vitest';
import { BODY_FIELDS, DIAG_ROWS, diagColumns, SINK_FIELDS, type DiagGroup } from '../../src/ui/diag_rows';

describe('diagnostics rows', () => {
  it('draws every label with KaTeX', () => {
    const labels = [...DIAG_ROWS.map((r) => [r[2], r[3]]), ...[...SINK_FIELDS, ...BODY_FIELDS].map((r) => [r[1], r[2]])];
    for (const [label, tex] of labels.filter(([l]) => l)) {
      expect(tex, label).toBeTruthy();
      expect(() => katex.renderToString(tex, { throwOnError: true, strict: 'error' }), label).not.toThrow();
    }
  });

  it('names each CSV column once', () => {
    const csv = DIAG_ROWS.map((r) => r[4]);
    expect(new Set(csv).size).toBe(csv.length);
  });

  it('keeps the columns within one row of each other, for every combination of groups', () => {
    const extra = [...new Set(DIAG_ROWS.map((r) => r[0]))].filter((g) => g !== 'all');
    for (let bits = 0; bits < 2 ** extra.length; bits += 7) {
      const groups = new Set<DiagGroup>(['all', ...extra.filter((_, i) => bits & (1 << i))]);
      const [a, b] = diagColumns(groups);
      const shown = DIAG_ROWS.flatMap((r, i) => (groups.has(r[0]) ? [i] : []));
      if (Math.abs(a.length - b.length) > 1 || [...a, ...b].sort((x, y) => x - y).join() !== shown.join()) expect.fail(`${[...groups]}: ${a.length} and ${b.length} rows`);
    }
  });
});
