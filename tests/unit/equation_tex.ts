// The query readout's equations must be TeX KaTeX can read: each one, built as the readout
// builds it, is drawn here with the readout's options, and any part KaTeX cannot read fails.
import katex from 'katex';
import { EQUATION_KATEX, lhsTex, termTex, type Equation } from '../../src/ui/terms';

/** Draw every equation of `list` as the readout does; throws on TeX KaTeX cannot read. Returns `list`. */
export function texChecked<T extends Equation[] | null | undefined>(list: T): T {
  for (const e of list ?? []) {
    const tex = `${lhsTex(e)} ${e.terms.map((_, i) => termTex(e, i)).join(' ')}`;
    const html = katex.renderToString(tex, { ...EQUATION_KATEX, throwOnError: true });
    if (html.includes('katex-error')) throw new Error(`KaTeX could not read the ${e.id} equation: ${tex}`);
    // Each term is marked for its color and the hover.
    for (const t of e.terms) if (!html.includes(`data-term="${t.id}"`)) throw new Error(`the ${e.id} equation's term ${t.id} lost its mark: ${tex}`);
  }
  return list;
}
