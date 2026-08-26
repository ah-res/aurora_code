# Data Interpretation Notes

This file records provenance details that affect how saved results should be
interpreted. Read this file before drawing conclusions from existing result
artifacts, timing histories, or generated figures.

## MKCT Autocutoff Timing Provenance

The current source code supports incremental/no-restart cutoff scans in
`cfmkct_autocutoff()` through `CFMKCT.ensure_jacobi_cutoff()`. This was added in
commit `616d9bf7` (`no N_cutoff restart. Last frame only`) on
`2026-08-21 06:10:41 +0100`.

Artifacts generated before that commit should not be interpreted as incremental
cutoff-extension timings, even if the current source code would now run them
that way.

In particular, the molecule-aware electronic IRL artifacts under
`result/electronic_irl_mkct_nqs_molaware_suite/*/electronic_irl_molaware/` for
the following molecules were generated on `2026-08-20`, before the no-restart
autocutoff change:

- `H2_1`
- `H2_2`
- `H2_3`
- `H2O`
- `H2S`
- `NH3`
- `N2`
- `C2`
- `O2`
- `C6H6`
- `C10H8`

For these saved timing histories, each `history` entry should be interpreted as
a full candidate calculation at that tested `N_cutoff`, not as the incremental
cost of extending from the previous cutoff. Therefore:

- `candidate_elapsed_s` or `history[*].elapsed_s` means the runtime of the full
  candidate calculation at that cutoff.
- `sum(history[*].elapsed_s)` or the reported MKCT scan time means the total
  cost of evaluating the full sequence of candidate cutoffs.
- The final selected candidate time should not be used as the incremental cost
  of adding only the last block of iterations.

The C10H8 iteration-scaling artifacts derived from this old data, including
`C10H8_sto3g_10_10_pyscf_MKCT_NQS_IRL_iteration_scaling.*`, therefore measure
old full-candidate scaling against `N_cutoff`, not no-restart incremental
extension scaling.

## Current No-Restart Behavior

For new runs produced after commit `616d9bf7`, `cfmkct_autocutoff()` can reuse
the Lanczos/Jacobi recurrence across increasing `N_cutoff` checks when
`CFMKCT._supports_incremental_jacobi()` returns true. At the time this note was
written, that requires:

- `UCMC=False`
- `moment_alpha=False`

When this path is active, logs include:

```text
CF-MKCT cutoff scan: reusing Lanczos/Jacobi recurrence across increasing N_cutoff checks.
```

Only runs with this log message, or runs known to have been produced after the
incremental scan commit with compatible options, should be interpreted as
no-restart cutoff-extension runs.
