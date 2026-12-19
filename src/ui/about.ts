// A setup's long description (SetupSpec.about): parts of plain text, each one or more paragraphs
// split by a blank line, in which links are
// written [text](https://...), labels **text**, and math in TeX: $...$ in the line, $$...$$ on a
// line of its own (\$ is a dollar sign). Built as DOM nodes, never as HTML, so a shared document
// cannot put markup in the page; KaTeX draws the math, loaded only when a description opens. It
// is read in a dialog of its own, opened from the "Click for more" beside a short description.

export const MARK = /\$\$([\s\S]+?)\$\$|(?<!\\)\$([^$\n]+?)(?<!\\)\$|\[([^\]]+)\]\((https?:\/\/[^)\s]+)\)|\*\*([^*]+)\*\*/g;

/** Plain text, with \$ as a dollar sign. */
const plain = (t: string) => t.replace(/\\\$/g, '$');

/** One paragraph as nodes: its text, each link an anchor that opens in a new tab, each label bold, each formula a placeholder for KaTeX. */
function paragraph(text: string): HTMLParagraphElement {
  const p = document.createElement('p');
  let at = 0;
  for (const m of text.matchAll(MARK)) {
    if (m.index! > at) p.append(plain(text.slice(at, m.index)));
    if (m[1] !== undefined || m[2] !== undefined) {
      // The TeX until KaTeX draws it (or if it cannot).
      const tex = document.createElement('span');
      tex.className = m[1] !== undefined ? 'tex tex-display' : 'tex';
      tex.textContent = (m[1] ?? m[2]).trim();
      p.append(tex);
    } else if (m[5] !== undefined) {
      const b = document.createElement('strong');
      b.textContent = m[5];
      p.append(b);
    } else {
      const a = document.createElement('a');
      a.href = m[4];
      a.target = '_blank';
      a.rel = 'noopener';
      a.textContent = m[3];
      p.append(a);
    }
    at = m.index! + m[0].length;
  }
  if (at < text.length) p.append(plain(text.slice(at)));
  return p;
}

/** Draw the formulas under `root` with KaTeX, loaded the first time. A formula it cannot read stays as its TeX. */
export async function renderMath(root: HTMLElement) {
  const spans = [...root.querySelectorAll<HTMLElement>('.tex')];
  if (!spans.length) return;
  const { default: katex } = await import('./katex');
  for (const el of spans) {
    const tex = el.textContent ?? '';
    try {
      katex.render(tex, el, { displayMode: el.classList.contains('tex-display'), throwOnError: true, trust: false, strict: 'ignore' });
      el.classList.remove('tex-bad');
    } catch {
      el.textContent = tex;
      el.classList.add('tex-bad');
    }
  }
}

/** A blank line splits a part into paragraphs, unless it only sets off a formula on a line of its own. */
const BREAK = /(?<!\$\$[ \t]*)\n[ \t]*\n(?![ \t]*\$\$)/;

/** A part's paragraphs, as text. */
export const paragraphs = (part: string): string[] => part.split(BREAK).map((t) => t.trim()).filter(Boolean);

/** The description's paragraphs, ready to put in an element. Those of the last part (the further reading) are marked. */
export function aboutNodes(about: readonly string[] | undefined): HTMLParagraphElement[] {
  const parts = (about ?? []).filter((t) => t.trim());
  return parts.flatMap((part, i) => paragraphs(part).map((t) => {
    const p = paragraph(t);
    if (i === parts.length - 1 && parts.length > 1) p.className = 'about-reading';
    return p;
  }));
}

/** Whether a setup has a long description to open. */
export const hasAbout = (about: readonly string[] | undefined): boolean => aboutNodes(about).length > 0;

let dialog: { el: HTMLDialogElement; title: HTMLElement; body: HTMLElement } | null = null;

function build() {
  const el = document.createElement('dialog');
  el.className = 'about-dlg';
  el.setAttribute('aria-labelledby', 'about-dlg-title');
  const head = document.createElement('header');
  const title = document.createElement('h2');
  title.id = 'about-dlg-title';
  const close = document.createElement('button');
  close.type = 'button';
  close.className = 'about-dlg-x';
  close.textContent = '×';
  close.title = 'Close (Esc)';
  close.setAttribute('aria-label', 'Close');
  close.addEventListener('click', () => el.close());
  head.append(title, close);
  const body = document.createElement('div');
  body.className = 'about-dlg-body';
  el.append(head, body);
  // A click on the backdrop closes it: both the press and the release outside the box.
  let downOutside = false;
  const outside = (e: MouseEvent) => {
    const r = el.getBoundingClientRect();
    return e.clientX < r.left || e.clientX > r.right || e.clientY < r.top || e.clientY > r.bottom;
  };
  el.addEventListener('pointerdown', (e) => { downOutside = e.target === el && outside(e); });
  el.addEventListener('click', (e) => { if (downOutside && e.target === el && outside(e)) el.close(); downOutside = false; });
  document.body.append(el);
  return { el, title, body };
}

/** Open the description of a setup, `title` its name, in its dialog over whatever is open. */
export function openAbout(title: string, about: readonly string[] | undefined) {
  dialog ??= build();
  dialog.title.textContent = title;
  dialog.body.replaceChildren(...aboutNodes(about));
  if (!dialog.el.open) dialog.el.showModal();
  dialog.body.scrollTop = 0;
  void renderMath(dialog.body);
}

/** The "Click for more" that opens a description: a button, styled as a link. */
export function moreButton(onClick: () => void): HTMLButtonElement {
  const b = document.createElement('button');
  b.type = 'button';
  b.className = 'about-more';
  b.textContent = 'Click for more';
  b.title = 'Read the full description: what this setup is, how it is set up, and further reading';
  b.addEventListener('click', (e) => { e.stopPropagation(); onClick(); });
  return b;
}
