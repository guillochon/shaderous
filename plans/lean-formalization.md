# Plan: formalizing Shaderous in Lean

Status (2026-12-08): notes only, nothing built. This records how a Lean formalization would
fit a WebGPU hydro code, and which parts are worth doing first.

"Formalizing a hydro code" covers three different jobs, and they are not equally hard here.

## 1. Prove things about the scheme (works well)

Most of the current Lean work on hydro codes is at this level. You state the discrete method
over the reals, or the rationals, and prove properties such as:

- **Conservation:** the fluxes telescope, so total mass, momentum and energy change only
  through the boundaries.
- **Positivity:** HLL or HLLC under a given CFL keeps rho and p positive, and the limiter keeps
  the reconstruction inside the neighboring values.
- **Consistency and TVD or entropy properties** of reconstruction plus Riemann solver.

None of this involves WebGPU: the proofs are about the method, not about WGSL. The most
valuable targets for Shaderous are where the scheme is complicated, not textbook PLM/HLLC:

- **AMR refluxing at coarse-fine faces, combined with time bins.** Conservation is easy to
  state there and easy to break. Bugs like the tbins=5 movie bug show the subtle failures
  live in this bookkeeping.
- **Prolongation and restriction:** restriction conserves, and prolongation conserves and
  does not overshoot.
- **Self-gravity coupling:** the multigrid solve's energy source term is consistent with the
  potential update.

## 2. Connect the proof to the code that runs (hard here)

CPU codes in Fortran or C++ can lean on existing tools. WGSL has none:

- **No semantics to prove against.** WGSL has no formal semantics in Lean, and the spec
  leaves a lot to the implementation:
  - f32 rounding is not required to be correctly rounded for many built-in functions.
  - FMA contraction is up to the driver.
  - Denormals may be flushed to zero.
  - Implementations may assume NaN and Inf never occur.

  So bit-exact proofs are off the table. The best available is a proof over the reals plus a
  separate error-bound argument with explicit assumptions ("each operation within k ulp, no
  flush to zero in this range").
- **Keeping a Lean spec and a WGSL kernel in agreement**, cheapest first:
  1. **Differential testing against an executable spec.** Lean compiles to native code. Run
     the formal scheme in Float64, or in exact rationals on tiny grids, and compare it step
     by step with the GPU output. This catches porting mistakes without proving anything
     about WGSL, and it fits the existing headless runner and random-test machinery.
  2. **Generate the kernel from Lean.** Write the core per-cell update (reconstruction,
     Riemann solver, update) in a small Lean DSL that emits WGSL. A small proven generator
     gives the proof a real hold on the shipped code. It costs the most to build, and it
     fights the hand tuning the kernels get: workgroup tiling, no run-time-indexed arrays,
     register pressure.
  3. **Translation validation.** Parse the existing WGSL for one function into a Lean term
     and check it equals the spec. Doable for straight-line arithmetic like a Riemann
     solver; painful for anything with loops and shared memory.

## 3. Check the parallel structure and the orchestration (underrated)

On a GPU code, more real bugs are expected here than in the floating-point math:

- **Race-freedom of each kernel's index map:** no two invocations write the same cell, and
  ghost-cell and prolongation writes do not overlap. These are integer and index proofs,
  which Lean handles well, and they do not touch floating point.
- **Barrier discipline** in kernels that use workgroup shared memory.
- **The host-side dispatch schedule:** ping-pong buffers, `writeBuffer` ordering, the
  pipelined re-mesh check, time-bin substeps. Model it as a state machine of buffer versions
  in Lean, or in TLA+ (a better fit for this part), and prove every kernel reads the version
  it expects. Several past bugs were of exactly this kind.

## Order of work

1. Formalize **conservation under AMR and time bins** at the scheme level. It is the most
   valuable proof and nobody gets it for free.
2. Prove **race-freedom of the index maps** for the AMR kernels (ghost fill, prolongation,
   reflux).
3. Use the Lean spec as an **executable reference** for differential tests on small grids,
   so the WGSL stays honest without a semantics for WGSL.
4. Skip end-to-end verified codegen unless the formalization is meant as a research
   contribution. It would be a novel one (no verified GPU hydro kernel is known to exist),
   and it would slow everything else down.

In short: Lean can show that the method meant to be implemented is correct, and that the
parallel plumbing does not race. It cannot easily show that the f32 numbers a given driver
produces are correct; differential testing against the formal spec is the practical
substitute for that gap.
