# Project rules

## Presets

Every new preset (a file in `src/presets/`, every variant included) gets an `about`: the long
description, three parts in this order (docs/setups.md says where it shows). A part is one
string in the JSON and may hold several paragraphs, split by a blank line (`\n\n`):

1. **Overview, for anyone.** What the setup is, what happens when it runs, and where the
   phenomenon is seen in nature or engineering. No equations, no jargon a curious non-physicist
   would not know.
2. **Technical setup and assumptions.** The box and its boundaries, the gas (equation of state,
   composition), the initial state with its numbers, the perturbation or seed, which physics is
   on and which is left out (viscosity, cooling, gravity, fields...), and what that means for
   the result (convergence, what the run can and cannot show). Every number must match the
   preset file and the code that builds it: read them, do not recall them.
3. **Further reading**, in labeled groups, in this order: **Physics** (what the phenomenon is),
   **Numerics and code** (how a code like this one solves it, and codes that set the same
   problem up), **Research** (the papers the setup comes from; two or three at most). Each
   group starts with its label in bold (`**Physics:**`). Links are written `[text](https://...)`;
   a paper is `Author (year), [title](https://...)`.

Math is TeX, drawn by KaTeX: `$...$` in the line for a symbol or a short relation
(`$\gamma = 1.4$`, `$|y| < 0.25$`), `$$...$$` on a line of its own for anything with a fraction,
root, sum or integral, or longer than a short relation. Symbols in the text are TeX too, not
Unicode look-alikes (`$\rho_1$`, not ρ₁). In the JSON every backslash is doubled
(`"$\\rho_1$"`); `\$` is a literal dollar sign. No math in the first part. Open the
description in the page and check that every formula draws: one KaTeX cannot read is shown as
gray TeX.

A variant that changes the preset it extends needs its own `about`: it is not inherited.

### Writing style

The `blurb` and every part of the `about` follow the manuscript writing style in
[paper/.cursor/rules/writing-style.mdc](paper/.cursor/rules/writing-style.mdc): its readability
rules 1 to 8, American spelling, singular "they" for authors, and its words to avoid. Read that
file before you write or edit a description, and apply it to every sentence. In short:

1. Only people get the human verbs. A flow, solver, test, star or gas does not ask, want, see,
   hear, know, forgive, buy or care. Make a named author the subject, or use a plain verb for
   what the thing does: drives, sets, limits, requires, is sensitive to.
2. Keep the optional "that": "the gas that the jet pushes aside", "they showed that the rate is
   low".
3. Keep subject, verb and object close. Move a long clause, parenthetical or list of numbers to
   the end of the sentence or to a sentence of its own. Do not split related clauses only
   because a colon or a semicolon joins them.
4. At most two nouns in a modifier chain, hyphenated compounds included: "the shock that the
   jet drives into the cloud", not "the jet-driven cloud shock front".
5. Prefer the phrase that most people in the field would write. A metaphor only where it
   explains something.
6. Do not turn nouns into verbs on the fly ("we footnote"); established jargon (fold, bin,
   detrend) is fine.
7. Do not compress to fit the 4000-character limit of a part: cut a side point instead.
8. No paragraph longer than 200 words, and fewer with display math (the dialog is about 15 words
   wide; the unit test enforces the 200). Break a long technical setup where its topic shifts:
   the box and the gas, then the seed or perturbation, then the physics left out and what that
   means for the result. Break the further reading before a group label when it runs long.
   Where the new paragraph would open with "it" or "this", name the subject again.

Spell the American way ("color", "modeling", "labeled", "center", "gray"), except in the title
of a cited work. Never "honestly" or "trap" and their variants, and none of the words that mark
machine-written prose ("delve", "tapestry", "crucially", "notably", "seamlessly",
"groundbreaking"). Do not call a setup or a result "novel" or "first" without a source.
Reread each paragraph that you touched for rules 1, 2 and 4. `tests/unit/preset_about.test.ts`
checks the mechanical part: paragraph length, spelling, the banned words and pronouns.

### Sources for the further reading

- **Public.** Every source must be free to read online: open lecture notes and books, course
  pages, documentation, public code, arXiv. No paywalled-only articles, no print-only books.
  Link papers to their arXiv abstract page.
- **Papers through bibctl.** To find or read a paper, search the shared library first, and add the
  ones that are missing, as [paper/.cursor/rules/research-sources.mdc](paper/.cursor/rules/research-sources.mdc)
  says. Keep no PDFs in the repository. The check below still applies.
- **Verified, each one, every time.** A paper: look it up in SciX (the scix skill) or OpenAlex
  (the science tools) and check that the title, authors, year and arXiv id match what is cited.
  A web page: fetch it and check its title and that it covers what is cited. Status codes are
  not enough: an unknown GitHub wiki page answers 200 with the wiki's Home page, and Medium and
  publishers' DOI pages refuse scripts (link the author's code repository or arXiv instead).
- **Educational first.** Prefer a tutorial, lecture notes or a worked code example that explains
  the physics or the method over a research paper; cite research papers for where the setup
  itself comes from.
- **Deep links.** Link to the section, not the front page: an HTML page's own anchor, or for a
  PDF served as `application/pdf`, `#page=N` with N the PDF's page (not the printed number),
  checked against the PDF's text. Where a viewer cannot jump to a page (a PDF on github.com),
  give the section and printed page in the text.

Places to look first (all checked 2026-12-17):

- Zingale, [Introduction to Computational Astrophysical Hydrodynamics](https://open-astrophysics-bookshelf.github.io/numerical_exercises/CompHydroTutorial.pdf)
  (PDF, Open Astrophysics Bookshelf): advection, Riemann problems, Godunov methods,
  reconstruction, multigrid, diffusion, low Mach. Chapter 8 (numerical methods for the Euler
  equations) starts at `#page=137`; its test problems (shock tubes, Sedov, 2D Riemann) at
  `#page=160`. Printed page + 22 = PDF page. Its source is the
  [numerical_exercises](https://github.com/Open-Astrophysics-Bookshelf/numerical_exercises)
  repository: one folder of LaTeX per chapter (Euler, multigrid, diffusion, reactive_flow,
  low_mach, incompressible...), and the PDF is rebuilt from it on every change, so page numbers
  can move: check them against the current PDF. Link the PDF for reading, not the LaTeX. Some
  folders are drafts the PDF leaves out (instabilities, gravity, radiation on 2026-12-17): cite
  only chapters the PDF has (its 15 chapters run from Simulation Overview to Low Mach Number
  Methods).
- [hydro_examples](https://github.com/python-hydro/hydro_examples) (the notes' companion code):
  short standalone 1-d solvers in Python, one folder per method (advection, burgers,
  compressible, diffusion, multigrid, multiphysics...), to link for "how is this coded".
- Zingale, [Computational Astrophysics](https://zingale.github.io/computational_astrophysics/intro.html)
  (course pages, HTML): Euler equations, Riemann problem, a second-order Euler solver, ODEs and
  reaction networks, multigrid, diffusion, FFTs.
- [pyro](https://python-hydro.github.io/pyro2/) (Zingale's teaching code): its problem setups,
  e.g. `pyro/compressible/problems/*.py` on GitHub (`python-hydro/pyro2`).
- Heyl, [Astrophysical Processes](https://github.com/Open-Astrophysics-Bookshelf/astrophysical_processes_notes/blob/master/astrophysical_processes_notes.pdf)
  (Open Astrophysics Bookshelf): radiative processes and fluids, with the instabilities. On
  github.com: give the section and printed page.
- Krumholz, star formation notes, and Brown, stellar physics notes: listed on the
  [Open Astrophysics Bookshelf](https://open-astrophysics-bookshelf.github.io/); their PDF links
  there did not answer on 2026-12-17, so find a working copy before citing.
- Philip Mocz's [tutorial codes](https://github.com/pmocz): short, commented Python simulations
  (finite volume Kelvin-Helmholtz, SPH, N-body, PIC and more), each with a write-up.
- [Dedalus examples](https://dedalus-project.readthedocs.io/en/latest/pages/tutorials.html#cartesian-examples):
  spectral solutions of fluid problems (shear flow, convection) with explicit diffusion.
- [Clawpack's Riemann Problems and Jupyter Solutions](https://www.clawpack.org/riemann_book/html/Index.html):
  Riemann problems for the Euler equations and other systems, worked in notebooks.
- [Athena++ wiki](https://github.com/PrincetonUniversity/athena/wiki) and its problem generators
  (`src/pgen/` on GitHub): how a production code sets up the standard tests.
- [Frank Timmes's code pages](https://cococubed.com/code_pages/codes.shtml): equations of state,
  an exact Riemann solver and other verification solutions.
- Wikipedia, for the plain-language physics.
