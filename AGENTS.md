# AGENTS.md — MultiscaleFilterBanks.jl

This file guides AI agents (and human contributors) through the repository
structure and the conventions that are *specific to this package*. General Julia
practice is not repeated here.

## What this package is

The shared core of a package family:

```
MultiscaleFilterBanks.jl   ← this package
        ├── Contourlets.jl   (2-D CT / NSCT)
        ├── Surfacelets.jl   (3-D nonsubsampled + decimated surfacelet transform)
        └── Shearlets.jl     (2-D and 3-D shearlets)
```

The downstream packages depend on this one; none depends on another. Each also
implements the transform interface of AbstractMultiscaleTransforms.jl; this package
does not depend on it. Nothing
here may be dimension-specific — if a change only makes sense for matrices or only
for volumes, it belongs downstream.

## Commit Rules

- **Commit Message Formatting**: "Conventional Commits" — `type(scope): subject`,
  then a blank line and a detailed description. End with an
  `Assisted-by: <agent name and version> <email>` trailer, not `Co-Authored-By:`.
- **Committing Changes**: ONLY commit code upon explicit instruction from the user.

## Invariants

- **Nothing is exported.** The API is declared with `@compat public` in
  `src/MultiscaleFilterBanks.jl` (Compat makes it a no-op on Julia 1.10), so a
  bare `using MultiscaleFilterBanks` cannot clash with other packages.
  Downstream packages import what they use by name and re-export only the filter
  types.  A new public name needs a docstring and an entry in `docs/src/api.md`
  (`checkdocs = :public`).

- **Dependencies only where the downstream packages need them.** Adding a dep
  here adds it to all of them. `Polyester` (the task runner of `foreach_chunk`),
  `NestedThreading` (`with_fftw_threads`), `FastBroadcast` (the engine's
  same-size products) and `GPUArraysCore` (`is_device_array`) qualify; `FFTW` deliberately stays
  downstream — the engine takes its FFT plans from the caller.
- **The mask-bank engine (`mask_bank.jl`) is dimension-agnostic.** It knows
  nothing of coefficient containers: downstream packages add `mask_bank_subband` (and,
  if the lowpass is not a `coarse` field, `mask_bank_coarse`; if the subbands are the
  slices of one array, `mask_bank_storage`) methods. Its bank paths are
  broadcast + FFT only and allocate nothing on the device, so a transform built on
  the engine can be captured as a CUDA graph. The chunked paths (an engine built
  with a `planner`, and a `forward_planner` for the synthesis; for devices)
  follow the same rule: their stacks and plans are built with the engine. The
  chunked synthesis sums a chunk's masked spectra in one broadcast
  (`_masked_column_sum!`), never a matrix-vector product with a vector of ones
  (GEMV), which allocates a device scalar on every call.
- **`@batch` only where `_batch_safe()`.** Polyester's workers are pinned to
  threads 2…nthreads(): from a task of a caller's threaded loop it ran ~100×
  slower than `Threads.@threads`, and a busy second interactive thread stalls it.
  `foreach_chunk` falls back to `Threads.@threads` there; a new threaded loop
  should go through it rather than call `@batch`.
- **No `@batch` body may throw.** An exception escaping one leaves Polyester's
  workers unusable, and every later `@batch` in the process runs serially without
  a warning. `foreach_chunk` catches and rethrows.
- **Element types: real filters, real-or-complex data.** `FilterPair` is
  `Tf <: AbstractFloat`; data may be complex (`Td <: Number`). Downstream threads
  the two independently — `Td = data_eltype(x)`, `Tf = filter_eltype(Td) = real(float(Td))`
  — so a complex image is filtered as complex·real, never complex·complex. The
  transforms built on this are real-linear. Where complex data runs as two real
  channels (the engine's `split_complex`; Surfacelets, Shearlets),
  `T(x + i·y) == T(x) + i·T(y)` holds bit for bit and those test suites assert it
  with `==`; Contourlets' direct-convolution paths hold it to rounding. Any
  change to `data_eltype` / `filter_eltype` breaks that invariant silently.
- **`clamp_idx` takes the boundary mode as `Val{B}`**, never a runtime `Symbol`;
  the callers rely on full specialization with no per-sample dispatch.
- **`nsp_atrous_filters` carries the `0.5` synthesis rescale.** The biorthogonal
  synthesis `g` has DC gain 2 to compensate the ×2 upsampling of the *decimated*
  Laplacian pyramid; the nonsubsampled pyramid does no decimation, so `g` is
  rescaled per axis. Both the 2-D and the 3-D pyramid call this and depend on the
  rescale being applied exactly once. It is the only helper here with real
  behavioral coupling to downstream numerics — changing it changes reconstruction
  in both packages.
- **Formatting.** Runic is mandatory — run `runic src/` before committing, then
  ReLint:
  ```bash
  runic src/
  JULIA_LOAD_PATH="@relint:@stdlib" julia --startup-file=no scripts/relint.jl src/
  ```

## Testing Conventions

- All tests are self-contained `@testitem` blocks (TestItemRunner): each block
  imports everything it needs except `MultiscaleFilterBanks` and `Test`.
- Tags: `:filters`, `:primitives`, `:pyramid`, `:quality`, `:jet`, `:docs`, `:gpu`.
- The downstream packages import internals by name (their
  `using MultiscaleFilterBanks:` block). After changing an internal or the
  engine, run their test suites against this checkout.
- Run: `julia --project=test test/runtests.jl`, optionally with a comma-separated
  tag/name filter (`julia --project=test test/runtests.jl :filters`).
- Docs: `julia --project=docs docs/make.jl` builds the manual and runs its doctests.
